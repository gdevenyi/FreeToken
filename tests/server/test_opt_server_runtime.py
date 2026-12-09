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


# --------------------------------------------------------------------------- #
# P0 #11b — Memory & Backpressure Hygiene Pack
# --------------------------------------------------------------------------- #


def test_prefill_arena_bucketing(monkeypatch):
    from freetoken.engine.engine import (
        prefill_arena_bucket_for,
        prefill_arena_bytes_for,
    )

    mib = 1 << 20
    floor_ws = 24 * mib
    prefill_floor_ws = 554 * mib
    buckets = {
        0: 16 * mib,
        32: 20 * mib,
        64: 48 * mib,
        512: 180 * mib,
        2048: 554 * mib,
    }
    assert prefill_arena_bucket_for(20) == 32
    assert prefill_arena_bucket_for(64) == 64
    assert prefill_arena_bucket_for(513) == 1024

    monkeypatch.setenv("FREETOKEN_PREFILL_ARENA_BUCKET", "1")
    # 20-token prompt fits in bucket 32 (20 MiB <= 24 MiB floor) -> 0 extra arena!
    assert (
        prefill_arena_bytes_for(
            floor_ws, prefill_floor_ws, buckets, places=1, max_rows=20
        )
        == 0
    )
    # 62-token prompt uses bucket 64 -> 48 - 24 = 24 MiB instead of 530 MiB!
    assert (
        prefill_arena_bytes_for(
            floor_ws, prefill_floor_ws, buckets, places=1, max_rows=62
        )
        == 24 * mib
    )
    # places >= 2 or max_rows is None preserves worst-case sizing.
    assert (
        prefill_arena_bytes_for(
            floor_ws, prefill_floor_ws, buckets, places=2, max_rows=20
        )
        == 530 * mib
    )
    assert (
        prefill_arena_bytes_for(
            floor_ws, prefill_floor_ws, buckets, places=1, max_rows=None
        )
        == 530 * mib
    )

    monkeypatch.setenv("FREETOKEN_PREFILL_ARENA_BUCKET", "0")
    assert (
        prefill_arena_bytes_for(
            floor_ws, prefill_floor_ws, buckets, places=1, max_rows=20
        )
        == 530 * mib
    )


def test_offpath_gpu_mem_probe(monkeypatch):
    from freetoken.scheduler.scheduler import Scheduler

    stub = object.__new__(Scheduler)
    stub.device = torch.device("cuda", 0)
    stub.gpu_mem_reserved = 1024
    stub.gpu_mem_read_at = float("-inf")
    stub._mem_holdings_gen = 1
    stub._mem_holdings_read_gen = 0

    calls: list[int] = []
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda dev=None: (calls.append(1), 4096)[1],
    )

    # Off-path ON: critical-path _gpu_mem_bytes() returns cached value with 0 CUDA queries.
    monkeypatch.setenv("FREETOKEN_OFFPATH_MEM_INFO", "1")
    assert stub._gpu_mem_bytes() == 1024
    assert len(calls) == 0
    # Off-path refresh updates the reading once when holdings changed.
    assert stub._refresh_gpu_mem_offpath(force=False) == 4096
    assert len(calls) == 1
    assert stub._gpu_mem_bytes() == 4096
    # Calling off-path refresh again with unchanged holdings_gen does not re-query.
    stub.gpu_mem_read_at = float("-inf")
    assert stub._refresh_gpu_mem_offpath(force=False) == 4096
    assert len(calls) == 1
    # force=True (at idle) queries even with unchanged holdings_gen.
    assert stub._refresh_gpu_mem_offpath(force=True) == 4096
    assert len(calls) == 2

    # Off-path OFF: legacy critical-path query runs directly in _gpu_mem_bytes().
    monkeypatch.setenv("FREETOKEN_OFFPATH_MEM_INFO", "0")
    stub.gpu_mem_read_at = float("-inf")
    assert stub._gpu_mem_bytes() == 4096
    assert len(calls) == 3


def test_fadvise_dontneed_and_cudart_error_drain(monkeypatch, tmp_path):
    from freetoken.engine.engine import drain_cuda_last_error, drop_weight_page_cache

    shard1 = tmp_path / "model-00001.safetensors"
    shard2 = tmp_path / "model-00002.gguf"
    readme = tmp_path / "README.md"
    shard1.write_bytes(b"weights1")
    shard2.write_bytes(b"weights2")
    readme.write_text("docs", encoding="utf-8")

    monkeypatch.setenv("FREETOKEN_FADVISE_DONTNEED", "0")
    assert drop_weight_page_cache(str(tmp_path)) == 0
    monkeypatch.setenv("FREETOKEN_FADVISE_DONTNEED", "1")
    assert drop_weight_page_cache(str(tmp_path)) == 2
    assert drop_weight_page_cache(str(shard1)) == 1

    # Sticky CUDA error drain helper drains non-zero error codes when enabled.
    fake_api = types.SimpleNamespace(
        cudaGetLastError=lambda: types.SimpleNamespace(value=2)
    )
    monkeypatch.setenv("FREETOKEN_CUDART_ERROR_DRAIN", "0")
    assert drain_cuda_last_error(fake_api) == 0
    monkeypatch.setenv("FREETOKEN_CUDART_ERROR_DRAIN", "1")
    assert drain_cuda_last_error(fake_api) >= 1


def test_skip_redundant_d2h_on_host_restored_kv_pages(monkeypatch):
    from freetoken.scheduler.cache import CacheManager

    cm = object.__new__(CacheManager)
    cm.page_size = 4
    cm._restored_kv_origin = {2: 10, 3: 11}
    cm._restored_host_to_dev = {10: 2, 11: 3}
    cm._skipped_restored_kv_d2h = 0

    copied: list[tuple[list[int], list[int]]] = []
    cm.kv_host = types.SimpleNamespace(
        pages_to_host=lambda dev, host: copied.append((list(dev), list(host)))
    )

    # Demote page 2->10 (restored cleanly, should skip!), page 3->11 (restored cleanly, skip!),
    # and page 5->12 (fresh/dirty, MUST copy!).
    demoted = [
        (
            torch.tensor(
                [8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23], dtype=torch.int32
            ),
            torch.tensor(
                [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51], dtype=torch.int32
            ),
        )
    ]
    monkeypatch.setenv("FREETOKEN_SKIP_RESTORED_KV_D2H", "1")
    cm._copy_kv_to_host(demoted)
    assert cm._skipped_restored_kv_d2h == 2
    assert copied == [([5], [12])]

    # Toggle OFF: copies every page including previously restored origins.
    copied.clear()
    cm._restored_kv_origin = {2: 10}
    cm._restored_host_to_dev = {10: 2}
    monkeypatch.setenv("FREETOKEN_SKIP_RESTORED_KV_D2H", "0")
    cm._copy_kv_to_host(
        [
            (
                torch.tensor([8, 9, 10, 11], dtype=torch.int32),
                torch.tensor([40, 41, 42, 43], dtype=torch.int32),
            )
        ]
    )
    assert copied == [([2], [10])]


def test_kv_decode_headroom_backpressure(monkeypatch):
    from freetoken.scheduler.cache import kv_admission_fits
    from freetoken.scheduler.scheduler import Scheduler

    # Single request (active_count=0) NEVER deadlocks even if prompt fills entire pool.
    assert kv_admission_fits(0, 0, 1000, 32, 1000) is True
    # Concurrent admission defers when active + job + headroom exceeds pool.
    assert kv_admission_fits(1, 500 + 32, 450, 32, 1000) is False
    assert kv_admission_fits(1, 500 + 32, 436, 32, 1000) is True

    stub = object.__new__(Scheduler)
    stub._kv_defer_last_log_at = float("-inf")
    stub.decode_manager = types.SimpleNamespace(runnable=True, running_reqs={object()})
    front_req = types.SimpleNamespace(input_len=450 * 64, chunked_req=None)
    stub.prefill_manager = types.SimpleNamespace(
        runnable=True, pending_list=[front_req]
    )
    stub.cache_manager = types.SimpleNamespace(
        page_size=64, page_usage=lambda: (500, 1000)
    )

    monkeypatch.setenv("FREETOKEN_KV_DECODE_HEADROOM_PAGES", "32")
    assert stub._kv_backpressure_defers_prefill() is True

    # Already-admitted continuation chunk is never deferred.
    front_req.chunked_req = object()
    assert stub._kv_backpressure_defers_prefill() is False
    front_req.chunked_req = None

    # Disabling via env=0 permits admission immediately.
    monkeypatch.setenv("FREETOKEN_KV_DECODE_HEADROOM_PAGES", "0")
    assert stub._kv_backpressure_defers_prefill() is False


# --------------------------------------------------------------------------- #
# P0 #11b/c — Clean SSE Disconnect Drain + Pre-Decode Vision Patch Cache
# --------------------------------------------------------------------------- #


def test_sse_disconnect_drain_cleans_up_pending_and_generator(monkeypatch):
    import asyncio

    from freetoken.server.api_server import FrontendManager

    monkeypatch.setenv("FREETOKEN_SSE_DISCONNECT_DRAIN", "1")
    cleaned = {"gen_closed": False, "aborted": False}

    async def _slow_gen():
        try:
            yield b"data: hello\n\n"
            await asyncio.sleep(10)
            yield b"data: never\n\n"
        finally:
            cleaned["gen_closed"] = True

    class _FakeReq:
        def __init__(self):
            self.checks = 0

        async def is_disconnected(self):
            self.checks += 1
            return self.checks >= 2

    state = object.__new__(FrontendManager)

    async def _fake_abort(uid: int):
        cleaned["aborted"] = True

    state.abort_user = _fake_abort  # type: ignore[assignment]

    async def _run():
        import freetoken.server.api_server as api_mod

        monkeypatch.setattr(api_mod, "STREAM_KEEPALIVE_SECONDS", 0.01)
        out = []
        with pytest.raises(asyncio.CancelledError):
            async for chunk in state.stream_with_cancellation(
                _slow_gen(),
                _FakeReq(),
                uid=42,  # type: ignore[arg-type]
            ):
                out.append(chunk)
        return out

    chunks = asyncio.run(_run())
    assert chunks == [b"data: hello\n\n"]
    assert cleaned["gen_closed"] is True
    assert cleaned["aborted"] is True


def test_mm_predecode_vision_patch_cache(monkeypatch):
    import io

    from freetoken.message import MMItem
    from freetoken.mm.config import MultimodalConfig
    from freetoken.mm.processor import (
        MMProcessor,
        PromptReplacement,
        VisionPatchCache,
        content_hash,
    )
    from PIL import Image

    def _png_bytes(color: tuple[int, int, int]) -> bytes:
        img = Image.new("RGB", (8, 8), color=color)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    img1 = _png_bytes((255, 0, 0))
    img2 = _png_bytes((0, 255, 0))
    process_calls = 0

    class _TestMMProcessor(MMProcessor):
        placeholder = [99]

        def process(self, images):
            nonlocal process_calls
            process_calls += len(images)
            out = []
            for pil in images:
                r, g, b = pil.getpixel((0, 0))
                feat = torch.tensor([float(r), float(g), float(b)], dtype=torch.float32)
                h = content_hash(feat)
                out.append(
                    MMItem(
                        modality="image",
                        hash=h,
                        pad_value=10_000 + (h % 1000),
                        offsets=[],
                        feature=feat,
                    )
                )
            return out

        def prompt_replacement(self, item: MMItem) -> PromptReplacement:
            return PromptReplacement(full=[item.pad_value, item.pad_value])

        def dummy_items(self, dtype, device):
            return []

    monkeypatch.setenv("FREETOKEN_MM_PATCH_CACHE", "1")
    proc = _TestMMProcessor("dummy-model", MultimodalConfig())
    ids1 = torch.tensor([1, 99, 2], dtype=torch.int32)
    res1 = proc.apply(ids1, [img1])
    assert process_calls == 1
    assert proc._patch_cache.misses == 1
    assert proc._patch_cache.hits == 0

    # Multi-turn follow-up re-sending img1 + new img2: ONLY img2 is decoded/processed!
    ids2 = torch.tensor([1, 99, 2, 3, 99, 4], dtype=torch.int32)
    res2 = proc.apply(ids2, [img1, img2])
    assert process_calls == 2  # skipped PIL decode + process for img1!
    assert proc._patch_cache.hits == 1
    assert torch.equal(res2.mm_items[0].feature, res1.mm_items[0].feature)
    # Offsets are independent per request (no shared mutable alias!).
    assert res1.mm_items[0].offsets == [[1, 3]]
    assert res2.mm_items[0].offsets == [[1, 3]]
    assert res2.mm_items[1].offsets == [[5, 7]]

    # Oversized entry follows put_if_fits (served uncached, never raises) and LRU evicts oldest.
    tiny = VisionPatchCache(cap_bytes=24)
    a = MMItem(
        modality="image",
        hash=1,
        pad_value=10,
        offsets=[],
        feature=torch.zeros(3, dtype=torch.float32),
    )  # 12B
    b = MMItem(
        modality="image",
        hash=2,
        pad_value=11,
        offsets=[],
        feature=torch.zeros(3, dtype=torch.float32),
    )  # 12B
    c = MMItem(
        modality="image",
        hash=3,
        pad_value=12,
        offsets=[],
        feature=torch.zeros(3, dtype=torch.float32),
    )  # 12B
    huge = MMItem(
        modality="image",
        hash=4,
        pad_value=13,
        offsets=[],
        feature=torch.zeros(100, dtype=torch.float32),
    )  # 400B
    tiny.insert(b"k1", a)
    tiny.insert(b"k2", b)
    assert tiny.get(b"k1") is not None  # refresh k1
    tiny.insert(b"k3", c)  # evicts k2 (LRU), keeps k1 + k3
    assert tiny.get(b"k2") is None
    assert tiny.get(b"k1") is not None
    assert tiny.get(b"k3") is not None
    tiny.insert(b"k4", huge)
    assert tiny.get(b"k4") is None

    # Toggle OFF re-runs full decode/process.
    monkeypatch.setenv("FREETOKEN_MM_PATCH_CACHE", "0")
    proc.apply(ids1, [img1])
    assert process_calls == 3


# --------------------------------------------------------------------------- #
# P0 #11c — Opt-in Agentic UX Guards (tool_loop_guard, thinking_temperature,
#           --thinking-max-codeblocks)
# --------------------------------------------------------------------------- #


def test_tool_loop_guard_period1_and_cycle2_and_default_off():
    from freetoken.core import SamplingParams
    from freetoken.server.generation import (
        GenSpec,
        ToolLoop,
        apply_tool_loop_guard,
        detect_trailing_tool_loop,
        tool_loop_guard_fires,
    )

    assert ENV.TOOL_LOOP_GUARD.default_value is False
    assert tool_loop_guard_fires(ToolLoop(period=1, repeats=2, steps=2)) is False
    assert tool_loop_guard_fires(ToolLoop(period=1, repeats=3, steps=3)) is True
    assert tool_loop_guard_fires(ToolLoop(period=1, repeats=4, steps=4)) is False
    assert tool_loop_guard_fires(ToolLoop(period=1, repeats=6, steps=6)) is True
    assert tool_loop_guard_fires(ToolLoop(period=1, repeats=12, steps=12)) is True
    assert tool_loop_guard_fires(ToolLoop(period=2, repeats=3, steps=6)) is True
    assert tool_loop_guard_fires(ToolLoop(period=2, repeats=3, steps=7)) is False

    # Build a 3-repeat period-1 loop with differing JSON key order/spacing (canonicalized!).
    msgs = [{"role": "user", "content": "fix bug"}]
    for i, args in enumerate(['{"b": 2, "a": 1}', '{"a":1,"b":2}', '{"b":2, "a": 1}']):
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "read", "arguments": args},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ENOENT"})

    loop, last_res = detect_trailing_tool_loop(msgs)
    assert loop == ToolLoop(period=1, repeats=3, steps=3)
    assert last_res == len(msgs) - 1

    orig_last_content = msgs[-1]["content"]
    spec = GenSpec(messages=msgs, sampling_params=SamplingParams(presence_penalty=0.0))
    guarded, fired = apply_tool_loop_guard(spec)
    assert fired == loop
    assert (
        "[Note: this same tool call has now returned this same result 3 times"
        in guarded.messages[-1]["content"]
    )
    assert guarded.sampling_params.presence_penalty == pytest.approx(0.5)
    assert guarded.chat_template_kwargs.get("enable_thinking") is True
    # Original list was not mutated in place.
    assert msgs[-1]["content"] == orig_last_content

    # Period-2 cycle repeating 3 times (6 steps).
    cyc = [{"role": "user", "content": "search"}]
    for i in range(6):
        name = "ls" if i % 2 == 0 else "cat"
        cyc.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"t{i}",
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                ],
            }
        )
        cyc.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"res-{name}"})
    cyc_loop, _ = detect_trailing_tool_loop(cyc)
    assert cyc_loop == ToolLoop(period=2, repeats=3, steps=6)
    assert tool_loop_guard_fires(cyc_loop) is True


def test_thinking_temperature_two_pass_and_codeblock_guard(monkeypatch):
    import asyncio

    from freetoken.core import SamplingParams
    from freetoken.message import UserReply
    from freetoken.server.api_models import ChatCompletionRequest
    from freetoken.server.generation import (
        CodeblockFenceCounter,
        GenSpec,
        generate_full,
        submit_generation,
    )
    from freetoken.server.openai_api import chat_request_to_genspec

    # Default OFF checks.
    assert ENV.THINKING_TEMPERATURE.default_value == ""
    assert ENV.THINKING_MAX_CODEBLOCKS.default_value == 0

    # CodeblockFenceCounter handles triple backticks split across token boundaries.
    ctr = CodeblockFenceCounter()
    for tok in ["draft `", "``python\nx=1\n``", "` more text ``", "`sh\nls\n```"]:
        ctr.feed(tok)
    assert ctr.completed_blocks == 2

    # OpenAI request accepts per-request thinking_temperature and rejects invalid values.
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.6,
        thinking_temperature=0.0,
    )
    gs = chat_request_to_genspec(req, {}, reasoning_parser="qwen3")
    assert gs.thinking_temperature == 0.0
    assert gs.sampling_params.temperature == 0.6

    bad_req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        thinking_temperature=-0.5,
    )
    with pytest.raises(ValueError, match="thinking_temperature"):
        chat_request_to_genspec(bad_req, {}, reasoning_parser="qwen3")

    # End-to-end two-pass thinking_temperature test (Phase 1 at temp=0.0 -> </think> -> Phase 2 at temp=0.8).
    submitted: list = []

    class _TwoPassState:
        def __init__(self, script):
            self.config = types.SimpleNamespace(
                reasoning_parser="qwen3",
                tool_call_parser="qwen3_coder",
                thinking="auto",
                tool_loop_guard=False,
                thinking_temperature=None,
                thinking_max_codeblocks=0,
            )
            self._script = script
            self._uid = 0
            self.aborted: list[int] = []

        def new_user(self) -> int:
            u = self._uid
            self._uid += 1
            return u

        async def send_one(self, msg):
            submitted.append(msg)

        async def wait_for_ack(self, uid: int):
            for rep in self._script[uid]:
                yield rep

        async def abort_user(self, uid: int):
            self.aborted.append(uid)

    script_temp = {
        0: [
            UserReply(
                uid=0,
                incremental_output="step 1 ",
                finished=False,
                prompt_tokens_delta=10,
                completion_tokens_delta=2,
                reasoning_tokens=2,
            ),
            UserReply(
                uid=0,
                incremental_output="</think>",
                finished=True,
                completion_tokens_delta=1,
                reasoning_tokens=3,
                finish_reason="stop",
                matched_stop="</think>",
            ),
        ],
        1: [
            UserReply(
                uid=1,
                incremental_output="Final answer!",
                finished=True,
                prompt_tokens_delta=13,
                completion_tokens_delta=3,
                finish_reason="stop",
            ),
        ],
    }
    state_t = _TwoPassState(script_temp)
    spec_t = GenSpec(
        messages=[{"role": "user", "content": "solve"}],
        sampling_params=SamplingParams(temperature=0.8, max_tokens=20),
        thinking_temperature=0.0,
    )

    async def _run_temp():
        uid = await submit_generation(spec_t, state_t)
        return await generate_full(uid, spec_t, state_t)

    res = asyncio.run(_run_temp())
    assert len(submitted) == 2
    assert submitted[0].sampling_params.temperature == 0.0
    assert "</think>" in submitted[0].sampling_params.stop_strs
    assert submitted[1].sampling_params.temperature == 0.8
    assert submitted[1].chat_template_kwargs.get("continue_final_message") is True
    assert res.reasoning == "step 1"
    assert res.content == "Final answer!"
    assert res.prompt_tokens == 10  # Phase 2 prompt_tokens_delta suppressed
    assert res.completion_tokens == 6

    # End-to-end --thinking-max-codeblocks=1 aborts runaway reasoning and enters Phase 2!
    submitted.clear()
    script_cb = {
        0: [
            UserReply(
                uid=0,
                incremental_output="```py\nx=1\n",
                finished=False,
                prompt_tokens_delta=12,
                completion_tokens_delta=4,
                reasoning_tokens=4,
            ),
            UserReply(
                uid=0,
                incremental_output="``` extra",
                finished=False,
                completion_tokens_delta=2,
                reasoning_tokens=6,
            ),
            UserReply(
                uid=0,
                incremental_output="never reached",
                finished=True,
                completion_tokens_delta=5,
            ),
        ],
        1: [
            UserReply(
                uid=1,
                incremental_output="Concise answer.",
                finished=True,
                prompt_tokens_delta=18,
                completion_tokens_delta=3,
                finish_reason="stop",
            ),
        ],
    }
    state_cb = _TwoPassState(script_cb)
    state_cb.config.thinking_max_codeblocks = 1
    spec_cb = GenSpec(
        messages=[{"role": "user", "content": "code"}],
        sampling_params=SamplingParams(temperature=0.6, max_tokens=50),
    )

    async def _run_cb():
        uid = await submit_generation(spec_cb, state_cb)
        return await generate_full(uid, spec_cb, state_cb)

    res_cb = asyncio.run(_run_cb())
    assert state_cb.aborted == [0]
    assert len(submitted) == 2
    assert "Concise answer." in res_cb.content
    assert res_cb.prompt_tokens == 12
    assert res_cb.completion_tokens == 9


def test_server_args_opt_server_runtime_cli_flags(monkeypatch, tmp_path):
    from freetoken.server.args import ServerArgs, parse_args

    # Defaults are cleanly OFF / empty.
    assert ServerArgs.warm_start_prefix == ()
    assert ServerArgs.tool_loop_guard is False
    assert ServerArgs.thinking_temperature is None
    assert ServerArgs.thinking_max_codeblocks == 0

    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    prefix_file = tmp_path / "sys.txt"
    prefix_file.write_text("static prompt", encoding="utf-8")

    # Clear env overrides so defaults are tested cleanly.
    for key in (
        "FREETOKEN_WARM_START_PREFIX",
        "FREETOKEN_TOOL_LOOP_GUARD",
        "FREETOKEN_THINKING_TEMPERATURE",
        "FREETOKEN_THINKING_MAX_CODEBLOCKS",
    ):
        monkeypatch.delenv(key, raising=False)

    args_default, _ = parse_args(["--model-path", str(model_dir)])
    assert args_default.warm_start_prefix == ()
    assert args_default.tool_loop_guard is False
    assert args_default.thinking_temperature is None
    assert args_default.thinking_max_codeblocks == 0

    args_on, _ = parse_args(
        [
            "--model-path",
            str(model_dir),
            "--warm-start-prefix",
            str(prefix_file),
            "--tool-loop-guard",
            "--thinking-temperature",
            "0.2",
            "--thinking-max-codeblocks",
            "3",
        ]
    )
    assert args_on.warm_start_prefix == (str(prefix_file),)
    assert args_on.tool_loop_guard is True
    assert args_on.thinking_temperature == pytest.approx(0.2)
    assert args_on.thinking_max_codeblocks == 3
