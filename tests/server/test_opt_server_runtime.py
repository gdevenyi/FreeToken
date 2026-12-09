from __future__ import annotations

import json
import types

import pytest
import torch
from freetoken.env import ENV
from freetoken.tokenizer.tokenize import (
    PrefixCache,
    SegmentPrefixCache,
    TokenizeManager,
)
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast


def _make_fast_chat_tokenizer(*, normalized: bool = False) -> PreTrainedTokenizerFast:
    def _tok(tid: int, content: str) -> dict:
        return {
            "id": tid,
            "content": content,
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": normalized,
        }

    raw = {
        "version": "1.0",
        "added_tokens": [
            _tok(11, "<|im_end|>"),
            _tok(12, "<|im_start|>"),
        ],
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {
            "type": "BPE",
            "ignore_merges": False,
            "vocab": {
                "a": 0,
                "b": 1,
                "ab": 2,
                "c": 3,
                "d": 4,
                "x": 5,
                "y": 6,
                "é": 7,
                "中": 8,
                "user": 9,
                "assistant": 10,
            },
            "merges": [["a", "b"]],
        },
    }
    backend = Tokenizer.from_str(json.dumps(raw))
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def test_prefix_cache_bit_exact_multiturn_and_unicode(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    tok = _make_fast_chat_tokenizer()
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)
    assert cache.active
    assert len(cache.safe_barriers) == 2

    sys_part = "ab c d " * 25 + "<|im_end|><|im_start|>user é中 ab "
    t1 = f"{sys_part}x y<|im_end|><|im_start|>assistant a b"
    t2 = f"{t1}<|im_end|><|im_start|>user c d é中 ab"
    t3 = f"{sys_part}x y<|im_end|><|im_start|>user d c ab"

    for turn in (t1, t1, t2, t3):
        cached = cache.encode(turn)
        assert cached is not None
        ref = tok.backend_tokenizer.encode(turn, add_special_tokens=False).ids
        assert cached.tolist() == ref

    assert cache.misses == 1
    assert cache.exact_hits == 1
    assert cache.prefix_hits == 2


def test_prefix_cache_env_toggle_off(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "0")
    assert ENV.TOKENIZE_PREFIX_CACHE.current() is False
    tok = _make_fast_chat_tokenizer()
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)
    text = "ab c d " * 20 + "<|im_end|><|im_start|>user a b"
    assert cache.encode(text) is None


def test_prefix_cache_skips_normalized_barriers():
    tok = _make_fast_chat_tokenizer(normalized=True)
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)
    assert not cache.active
    assert cache.encode("ab c d " * 20 + "<|im_end|>a b") is None


def test_prefix_cache_inplace_slot_replacement(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    tok = _make_fast_chat_tokenizer()
    cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32, max_entries=2)
    base = "ab c d " * 30 + "<|im_end|><|im_start|>user "
    t1 = base + "x y<|im_end|><|im_start|>assistant a b"
    t2 = t1 + "<|im_end|><|im_start|>user c d"
    t3 = t2 + "<|im_end|><|im_start|>assistant x y"
    for p in (t1, t2, t3):
        ids = cache.encode(p)
        assert ids is not None
        assert (
            ids.tolist()
            == tok.backend_tokenizer.encode(p, add_special_tokens=False).ids
        )
    # Same conversation updates in place instead of filling all LRU slots.
    assert len(cache._entries) == 1


def test_segment_prefix_cache_bit_exact(monkeypatch):
    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    calls: list[tuple[str, bool]] = []

    class _DummySeg:
        def __init__(self, text: str, allow_special: bool):
            self.text = text
            self.allow_special = allow_special

    class _DummyQwen4Enc:
        def encode_segment(self, text: str, *, allow_special: bool) -> list[int]:
            calls.append((text, allow_special))
            base = 1000 if allow_special else 0
            return [base + ord(ch) for ch in text]

        def to_tokens(self, segments):
            out = []
            for s in segments:
                if s.text:
                    out.extend(
                        self.encode_segment(s.text, allow_special=s.allow_special)
                    )
            return torch.tensor(out, dtype=torch.int32)

    enc = _DummyQwen4Enc()
    cache = SegmentPrefixCache(min_cache_chars=16)
    s1 = [_DummySeg("<|im_start|>system\n", True), _DummySeg("hello world " * 5, False)]
    s2 = [*s1, _DummySeg("<|im_end|>\n", True), _DummySeg("next turn", False)]

    r1 = cache.encode_segments(enc, s1)
    assert len(calls) == 2
    r2 = cache.encode_segments(enc, s2)
    # Only the 2 new segments were encoded on turn 2.
    assert len(calls) == 4
    assert cache.prefix_hits == 1
    # Exact match re-encodes 0 segments.
    r2_exact = cache.encode_segments(enc, s2)
    assert len(calls) == 4
    assert cache.exact_hits == 1

    # Bit-identical to uncached full encode.
    assert torch.equal(r1, enc.to_tokens(s1))
    assert torch.equal(r2, enc.to_tokens(s2))
    assert torch.equal(r2_exact, r2)


def test_tokenize_manager_uses_prefix_cache_toggle(monkeypatch):
    tok = _make_fast_chat_tokenizer()
    mgr = TokenizeManager(tok)
    mgr._prefix_cache = PrefixCache(tok, min_cache_chars=64, min_prefix_chars=32)

    from freetoken.core import SamplingParams
    from freetoken.message import TokenizeMsg

    base = "ab c d " * 25 + "<|im_end|><|im_start|>user "
    p1 = base + "x y<|im_end|><|im_start|>assistant a b"
    p2 = p1 + "<|im_end|><|im_start|>user c d"

    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "1")
    u1 = mgr.tokenize(
        [
            TokenizeMsg(
                uid=1,
                text=p1,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )[0]
    u2 = mgr.tokenize(
        [
            TokenizeMsg(
                uid=2,
                text=p2,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )[0]
    assert mgr._prefix_cache.prefix_hits == 1

    monkeypatch.setenv("FREETOKEN_TOKENIZE_PREFIX_CACHE", "0")
    u2_off = mgr.tokenize(
        [
            TokenizeMsg(
                uid=3,
                text=p2,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )[0]
    assert torch.equal(u2.input_ids, u2_off.input_ids)
    assert torch.equal(
        u1.input_ids,
        torch.tensor(
            tok.backend_tokenizer.encode(p1, add_special_tokens=False).ids,
            dtype=torch.int32,
        ),
    )
    _ = types  # keep import check clean if needed


# --------------------------------------------------------------------------- #
# P0 #9b — UVA Grammar Bitmask Pool, Fast CPU Filtering & Window Rep Penalty
# --------------------------------------------------------------------------- #


class _FakeGrammarMatcher:
    """Minimal deterministic matcher allowing a fixed set of tokens per step."""

    def __init__(self, allowed_by_step: list[set[int]], vocab_size: int) -> None:
        self._steps = allowed_by_step
        self._vocab = vocab_size
        self._idx = 0
        self.stop_token_accepted = False

    def fill_next_token_bitmask(self, bitmask: torch.Tensor, row: int) -> None:
        allowed = self._steps[min(self._idx, len(self._steps) - 1)]
        words = (self._vocab + 31) // 32
        row_words = [0] * words
        for tid in allowed:
            row_words[tid >> 5] |= 1 << (tid & 31)
        for w, val in enumerate(row_words):
            if val >= 0x80000000:
                val -= 0x100000000
            bitmask[row, w] = val

    def accept_token(self, token_id: int) -> bool:
        allowed = self._steps[min(self._idx, len(self._steps) - 1)]
        if token_id in allowed:
            self._idx += 1
            return True
        return False

    def rollback(self, count: int) -> None:
        self._idx = max(0, self._idx - count)


def test_uva_bitmask_pool_round_robin_and_fallback(monkeypatch):
    from freetoken.engine.sample import UvaBitmaskPool, _BitmaskSlot

    monkeypatch.setenv("FREETOKEN_GRAMMAR_UVA", "1")
    pool = UvaBitmaskPool(torch.device("cpu"), vocab_size=128, max_concurrency=3)
    slot0, view0 = pool.acquire(2)
    slot1, view1 = pool.acquire(2)
    slot2, view2 = pool.acquire(2)
    assert slot0 is not slot1 and slot1 is not slot2
    assert view0.shape == (2, 4)
    assert torch.all(view0 == -1)

    # Simulated UVA tensor view: when FREETOKEN_GRAMMAR_UVA=1, device_tensor returns the UVA view directly.
    fake_uva = torch.zeros_like(slot0.cpu)
    slot_with_uva = _BitmaskSlot(cpu=slot0.cpu, np_view=slot0.np_view, uva=fake_uva)
    dev_on = slot_with_uva.device_tensor(2, torch.device("cpu"))
    assert dev_on.data_ptr() == fake_uva.data_ptr()

    monkeypatch.setenv("FREETOKEN_GRAMMAR_UVA", "0")
    dev_off = slot_with_uva.device_tensor(2, torch.device("cpu"))
    assert dev_off.data_ptr() != fake_uva.data_ptr()
    assert torch.equal(dev_off, slot0.cpu[:2])


def test_fast_cpu_grammar_filter_and_verify_bitmask(monkeypatch):
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.engine.sample import (
        Sampler,
        _clear_bitmask_token,
        filter_grammar_candidates_topk,
    )

    monkeypatch.setenv("FREETOKEN_GRAMMAR_FAST_FILTER", "1")
    vocab = 96
    # Verify bit-31 sign handling in numpy fast clear path.
    bm = torch.full((1, 3), -1, dtype=torch.int32)
    _clear_bitmask_token(bm, 0, 31, vocab)
    assert (int(bm[0, 0].item()) >> 31) & 1 == 0
    assert (int(bm[0, 0].item()) >> 30) & 1 == 1

    # Verify descending logit-chunk filter matches brute-force masked top-k exactly.
    torch.manual_seed(7)
    logits = torch.randn(vocab)
    allowed = {3, 17, 31, 42, 63, 77, 90}
    mask_row = torch.zeros(3, dtype=torch.int32)
    for tid in allowed:
        val = (int(mask_row[tid >> 5].item()) & 0xFFFFFFFF) | (1 << (tid & 31))
        if val >= 0x80000000:
            val -= 0x100000000
        mask_row[tid >> 5] = val
    got_ids, got_vals = filter_grammar_candidates_topk(logits, mask_row, 4, vocab)
    masked = torch.full_like(logits, float("-inf"))
    for tid in allowed:
        masked[tid] = logits[tid]
    ref_vals, ref_ids = torch.topk(masked, k=4)
    assert got_ids == ref_ids.tolist()
    assert got_vals == pytest.approx(ref_vals.tolist(), rel=1e-6)

    # Verify attach_verify_grammar uses cached rows_host and .tolist() cleanly.
    sampler = Sampler(torch.device("cpu"), vocab_size=vocab)
    req = Req(
        input_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=8,
        uid=1,
        sampling_params=SamplingParams(temperature=0.0, min_p=0.1),
        cache_handle=None,  # type: ignore[arg-type]
    )
    req.grammar_matcher = _FakeGrammarMatcher([{5, 6}, {7, 8}, {9}], vocab)
    req.grammar_ban_token_id = 6
    batch = Batch(reqs=[req], phase="verify", rows_per_req=3)
    args = sampler.prepare(batch)
    assert args.plan is not None and args.plan.rows_host == [0]
    drafts = torch.tensor([[5, 7]], dtype=torch.int32)
    sampler.attach_verify_grammar(batch, args, drafts)
    assert args.plan.grammar_per_verify_row is True
    assert args.plan.grammar_bitmask is not None
    assert args.plan.grammar_bitmask.shape == (3, 3)
    # Slot 0 allows only 5 (6 was banned), slot 1 allows {7, 8}, slot 2 allows {9}.
    assert (int(args.plan.grammar_bitmask[0, 0].item()) >> 5) & 1 == 1
    assert (int(args.plan.grammar_bitmask[0, 0].item()) >> 6) & 1 == 0
    assert (int(args.plan.grammar_bitmask[1, 0].item()) >> 7) & 1 == 1
    assert (int(args.plan.grammar_bitmask[2, 0].item()) >> 9) & 1 == 1
    # Matcher rolled back cleanly to step 0.
    assert req.grammar_matcher._idx == 0


def test_window_repetition_penalty_decode_and_verify_parity(monkeypatch):
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.engine.sample import (
        Sampler,
        append_rep_window_tokens,
        apply_penalties,
    )

    vocab = 32
    sampler = Sampler(torch.device("cpu"), vocab_size=vocab)
    # Prompt has tokens [1, 2, 3, 4, 5, 5]; with window=4 only [3, 4, 5] should be penalized!
    monkeypatch.setenv("FREETOKEN_REP_PENALTY_WINDOW", "4")
    req = Req(
        input_ids=torch.tensor([1, 2, 3, 4, 5, 5], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=8,
        uid=10,
        sampling_params=SamplingParams(temperature=0.0, repetition_penalty=2.0),
        cache_handle=None,  # type: ignore[arg-type]
    )
    batch = Batch(reqs=[req], phase="decode")
    args = sampler.prepare(batch)
    assert req.prompt_token_mask is None  # did not allocate full-vocab prompt mask
    raw = torch.linspace(-4.0, 4.0, vocab).unsqueeze(0)
    pen = apply_penalties(raw, args)
    # Tokens 1 and 2 fell outside the window of 4 -> untouched!
    assert pen[0, 1].item() == pytest.approx(raw[0, 1].item())
    assert pen[0, 2].item() == pytest.approx(raw[0, 2].item())
    # Tokens 3, 4, 5 are inside the window (5 duplicated -> penalized ONCE, not twice!).
    for tid in (3, 4, 5):
        v = raw[0, tid].item()
        expected = v / 2.0 if v > 0 else v * 2.0
        assert pen[0, tid].item() == pytest.approx(expected)

    # Verify step parity with decode when drafts=[6, 7] advance the 4-token window!
    drafts = torch.tensor([[6, 7]], dtype=torch.int32)
    verify_logits = raw.repeat(3, 1)
    v_pen = sampler._penalize_rows(verify_logits, args, drafts)
    # Row 0: window [3, 4, 5, 5] -> matches pen[0]
    assert torch.allclose(v_pen[0], pen[0])
    # Row 1: after draft 6, oldest token (3) drops out -> window [4, 5, 5, 6]
    assert v_pen[1, 3].item() == pytest.approx(raw[0, 3].item())
    v6 = raw[0, 6].item()
    assert v_pen[1, 6].item() == pytest.approx(v6 / 2.0 if v6 > 0 else v6 * 2.0)
    # Row 2: after drafts 6, 7, oldest tokens (3, 4) drop out -> window [5, 5, 6, 7]
    assert v_pen[2, 4].item() == pytest.approx(raw[0, 4].item())
    v7 = raw[0, 7].item()
    assert v_pen[2, 7].item() == pytest.approx(v7 / 2.0 if v7 > 0 else v7 * 2.0)

    # Committing [6, 7] via append_rep_window_tokens matches verify row 2 exactly!
    append_rep_window_tokens(req, torch.tensor([6, 7], dtype=torch.int32), 2)
    args_after = sampler.prepare(batch)
    pen_after = apply_penalties(raw, args_after)
    assert torch.allclose(pen_after[0], v_pen[2])


# --------------------------------------------------------------------------- #
# P0 #9c — Idle prefill_ahead + Startup warm_start Static Prefix Pin
# --------------------------------------------------------------------------- #


def test_prefill_ahead_idle_enqueue_and_preempt(monkeypatch):
    from collections import deque

    from freetoken.core import Req, SamplingParams
    from freetoken.message import UserMsg
    from freetoken.scheduler.scheduler import (
        _PREFILL_AHEAD_UID_START,
        Scheduler,
        is_prefill_ahead_uid,
    )

    stub = object.__new__(Scheduler)
    stub._prefill_ahead_queue = deque(maxlen=4)
    stub._prefill_ahead_uid_seq = _PREFILL_AHEAD_UID_START
    stub._pending_rebuild = None
    stub._pending_flush = None
    stub.engine = types.SimpleNamespace(max_seq_len=2048)
    stub.config = types.SimpleNamespace(logprob_read_isolate=False)
    stub.prefill_budget = 512

    added: list[UserMsg] = []

    class _FakePrefill:
        def add_one_req(self, msg: UserMsg) -> None:
            added.append(msg)

        def schedule_next_batch(self, budget: int):
            return ("batch", added[-1].uid, int(added[-1].input_ids.numel()))

    stub.prefill_manager = _FakePrefill()
    stub.cache_manager = types.SimpleNamespace(
        page_size=16,
        prefix_cache=types.SimpleNamespace(
            match_prefix=lambda ids: types.SimpleNamespace(cached_len=0)
        ),
    )

    req = Req(
        input_ids=torch.arange(40, dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=30,
        uid=7,
        sampling_params=SamplingParams(max_tokens=30, temperature=0.0),
        cache_handle=None,  # type: ignore[arg-type]
        prompt_len=16,
    )

    # Default OFF: does not enqueue.
    monkeypatch.setenv("FREETOKEN_PREFILL_AHEAD", "0")
    stub._maybe_enqueue_prefill_ahead(req)
    assert len(stub._prefill_ahead_queue) == 0

    # Opt-in ON: enqueues completed assistant turn and pops during idle tick.
    monkeypatch.setenv("FREETOKEN_PREFILL_AHEAD", "1")
    stub._maybe_enqueue_prefill_ahead(req)
    assert len(stub._prefill_ahead_queue) == 1
    assert stub._has_idle_prefill_ahead() is True
    out = stub._pop_idle_prefill_ahead()
    assert out is not None
    assert is_prefill_ahead_uid(out[1])
    assert out[2] == 40
    assert added[-1].sampling_params.max_tokens == 1

    # Synthetic UIDs are suppressed from PromptAdmittedMsg reporting.
    sent: list = []
    stub.send_result = sent.append
    fake_batch = types.SimpleNamespace(
        is_prefill=True, prompt_admissions=[(out[1], 40, 0), (5, 10, 0)]
    )
    stub._report_prompt_admissions(fake_batch)  # type: ignore[arg-type]
    assert len(sent) == 1 and [m.uid for m in sent[0]] == [5]


def test_warm_start_prefix_load_and_preempt(tmp_path):
    import asyncio
    import threading

    from freetoken.message import UserReply
    from freetoken.server.api_server import (
        load_warm_start_spec,
        run_warm_start_prefixes,
    )

    txt_file = tmp_path / "sys.txt"
    txt_file.write_text("You are a helpful hospital assistant.", encoding="utf-8")
    json_file = tmp_path / "chat.json"
    json_file.write_text(
        json.dumps(
            {
                "messages": [{"role": "system", "content": "Static tools prompt"}],
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
            }
        ),
        encoding="utf-8",
    )

    s_txt = load_warm_start_spec(str(txt_file))
    assert s_txt["text"] == "You are a helpful hospital assistant."
    assert s_txt["tools"] is None
    s_json = load_warm_start_spec(str(json_file))
    assert isinstance(s_json["text"], list) and len(s_json["tools"]) == 1

    sent_msgs: list = []

    class _FakeState:
        def __init__(self):
            self.config = types.SimpleNamespace(warm_start_prefix=())
            self._warm_stop = threading.Event()
            self._uid = 0

        def new_user(self, *, _internal_warm: bool = False) -> int:
            if not _internal_warm:
                self._warm_stop.set()
            uid = self._uid
            self._uid += 1
            return uid

        async def send_one(self, msg):
            sent_msgs.append(msg)

        async def wait_for_ack(self, uid: int):
            yield UserReply(uid=uid, incremental_output="", finished=True)

        async def abort_user(self, uid: int):
            pass

        def forget_unsent_user(self, uid: int):
            pass

    state = _FakeState()
    n = asyncio.run(run_warm_start_prefixes(state, [str(txt_file), str(json_file)]))
    assert n == 2
    assert len(sent_msgs) == 2

    # Preemption: once an interactive request arrives (new_user()), warm_start stops immediately.
    state2 = _FakeState()
    state2.new_user()  # sets _warm_stop
    n2 = asyncio.run(run_warm_start_prefixes(state2, [str(txt_file)]))
    assert n2 == 0
