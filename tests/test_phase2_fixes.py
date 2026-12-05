"""Regression tests for Phase 2 accuracy, grammar, tool-calling, and host/API fixes."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import torch

# --------------------------------------------------------------------------- #
# 1. GDN FP32 prefix-cache track checkpoint (sglang #44195)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gdn_track_checkpoint_saves_fp32_without_bf16_truncation():
    """Chunked prefill tracking must write live FP32 registers directly into the
    state pool rather than round-tripping through BF16 h."""
    from freetoken.kernel.fla.chunk import CHUNK_SIZE, chunk_gated_delta_rule

    device = torch.device("cuda")
    torch.manual_seed(42)
    T = (
        2 * CHUNK_SIZE + 17
    )  # crosses chunk 1 and chunk 2; track boundary at chunk 2 (128)
    Hg, H, K, V = 2, 4, 64, 64
    q = torch.randn(1, T, Hg, K, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, T, Hg, K, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, V, device=device, dtype=torch.bfloat16)
    g = -torch.rand(1, T, H, device=device, dtype=torch.float32) * 0.2
    beta = torch.sigmoid(torch.randn(1, T, H, device=device, dtype=torch.float32))

    # Reference: run ONLY the first 2 chunks (128 tokens) into FP32 state slot 0.
    ref_state = torch.zeros(4, H, V, K, device=device, dtype=torch.float32)
    cu_ref = torch.tensor([0, 2 * CHUNK_SIZE], dtype=torch.int64, device=device)
    idx_ref = torch.tensor([0], dtype=torch.int32, device=device)
    chunk_gated_delta_rule(
        q[:, : 2 * CHUNK_SIZE],
        k[:, : 2 * CHUNK_SIZE],
        v[:, : 2 * CHUNK_SIZE],
        g[:, : 2 * CHUNK_SIZE],
        beta[:, : 2 * CHUNK_SIZE],
        scale=K**-0.5,
        initial_state=ref_state,
        initial_state_indices=idx_ref,
        cu_seqlens=cu_ref,
        use_qk_l2norm_in_kernel=True,
    )

    # Tracked full run: live slot 1, snapshot slot 2 at chunk index 2 (after 2*CHUNK_SIZE tokens).
    tracked_state = torch.zeros(4, H, V, K, device=device, dtype=torch.float32)
    cu_full = torch.tensor([0, T], dtype=torch.int64, device=device)
    idx_full = torch.tensor([1], dtype=torch.int32, device=device)
    track_chunk = torch.tensor([2], dtype=torch.int32, device=device)
    track_dst = torch.tensor([2], dtype=torch.int32, device=device)
    _, _, h = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=K**-0.5,
        initial_state=tracked_state,
        initial_state_indices=idx_full,
        cu_seqlens=cu_full,
        use_qk_l2norm_in_kernel=True,
        track_chunk_indices=track_chunk,
        track_dst_indices=track_dst,
    )
    torch.cuda.synchronize()

    # Exact FP32 checkpoint must match reference state (whereas BF16 h[0, 2] loses precision).
    fp32_diff = (tracked_state[2] - ref_state[0]).abs().max().item()
    bf16_diff = (h[0, 2].float() - ref_state[0]).abs().max().item()
    assert fp32_diff < 1e-5, (
        f"expected exact FP32 track snapshot, got max diff {fp32_diff}"
    )
    assert bf16_diff > fp32_diff, (
        "test inputs should exercise BF16 vs FP32 precision gap"
    )


# --------------------------------------------------------------------------- #
# 2. Greedy temperature=0 ignores inherited repetition_penalty (basalt e3a420f5)
# --------------------------------------------------------------------------- #


def test_greedy_strips_inherited_repetition_penalty_but_keeps_explicit():
    from freetoken.server.generation import resolve_sampling

    defaults = {"temperature": 0.7, "repetition_penalty": 1.08}
    base = {
        "top_k": None,
        "top_p": None,
        "max_tokens": 64,
        "ignore_eos": False,
        "model_sampling": defaults,
    }
    greedy_default = resolve_sampling(temperature=0.0, **base)
    assert greedy_default.temperature == 0.0
    assert greedy_default.repetition_penalty == 1.0

    greedy_explicit = resolve_sampling(temperature=0.0, repetition_penalty=1.15, **base)
    assert greedy_explicit.repetition_penalty == pytest.approx(1.15)

    sampled = resolve_sampling(temperature=0.6, **base)
    assert sampled.repetition_penalty == pytest.approx(1.08)


# --------------------------------------------------------------------------- #
# 3. Sampler double-buffered grammar bitmask + think-tag bit ban
# --------------------------------------------------------------------------- #


def test_sampler_grammar_host_buf_double_buffers_and_clears_ban_bit():
    from freetoken.engine.sample import Sampler, _clear_bitmask_token

    sampler = Sampler(device=torch.device("cpu"), vocab_size=128)
    buf0 = sampler._get_grammar_host_buf(2)
    buf1 = sampler._get_grammar_host_buf(2)
    assert buf0.data_ptr() != buf1.data_ptr()
    buf2 = sampler._get_grammar_host_buf(2)
    assert buf2.data_ptr() == buf0.data_ptr()

    # Test clearing both ordinary bits and bit 31 (sign bit of int32).
    for tid in (0, 7, 31, 63, 95):
        bm = sampler._get_grammar_host_buf(1)
        _clear_bitmask_token(bm, 0, tid, 128)
        word = int(bm[0, tid >> 5].item()) & 0xFFFFFFFF
        assert (word & (1 << (tid & 31))) == 0
        # Adjacent bits stay 1.
        other = (tid + 1) & 31
        assert (word & (1 << other)) != 0


# --------------------------------------------------------------------------- #
# 4. GrammarCompiler in-flight dedup, byte-bounded LRU, $defs, qwen3_coder
# --------------------------------------------------------------------------- #


def test_grammar_compiler_dedups_concurrent_async_and_evicts_by_bytes():
    from freetoken.core import StructuredOutputSpec
    from freetoken.grammar.backend import (
        GrammarBackend,
        GrammarCompiler,
        GrammarMatcher,
    )

    calls = 0

    class _FakeCompiled:
        def __init__(self, nbytes: int, tag: str) -> None:
            self.memory_size_bytes = nbytes
            self.tag = tag

    class _FakeBackend(GrammarBackend):
        name = "fake"

        def compile(self, spec: StructuredOutputSpec):
            nonlocal calls
            calls += 1
            time.sleep(0.05)
            return _FakeCompiled(60, spec.payload)

        def create_matcher(
            self, compiled, *, max_rollback_tokens: int = 32
        ) -> GrammarMatcher:
            raise NotImplementedError

    compiler = GrammarCompiler(
        tokenizer=None,
        vocab_size=64,
        backend=_FakeBackend(),
        cache_size=16,
        cache_max_bytes=100,
    )
    try:
        spec_a = StructuredOutputSpec(kind="regex", payload="a+")
        futs = [compiler.compile_async(spec_a) for _ in range(4)]
        results = [f.result(timeout=5.0) for f in futs]
        assert calls == 1
        assert len({id(r) for r in results}) == 1

        # Second 60-byte entry exceeds 100-byte ceiling -> evicts spec_a.
        spec_b = StructuredOutputSpec(kind="regex", payload="b+")
        compiler.compile(spec_b)
        assert len(compiler._cache) == 1
        assert compiler._cache_bytes == 60
    finally:
        compiler.shutdown()


def test_defs_hoisting_allof_strict_and_qwen3_coder_prose_and_ban_think():
    from freetoken.grammar.backend import GrammarCompiler, is_xgrammar_installed
    from freetoken.grammar.schema import (
        build_structured_output_spec,
        validate_json_schema,
    )

    # Strict allOf root validates cleanly.
    allof_schema = {
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
                "additionalProperties": False,
            }
        },
        "allOf": [{"$ref": "#/$defs/Item"}],
    }
    validate_json_schema(allof_schema, strict=True)

    # Thinking-off sets ban_tag to "<think>" for qwen3 reasoning parser.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "strict": True,
                "parameters": {
                    "$defs": {
                        "Coord": {
                            "type": "object",
                            "properties": {"x": {"type": "integer"}},
                            "required": ["x"],
                            "additionalProperties": False,
                        }
                    },
                    "type": "object",
                    "properties": {"pos": {"$ref": "#/$defs/Coord"}},
                    "required": ["pos"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    spec_qwen3 = build_structured_output_spec(
        tools=tools,
        tool_choice_mode="auto",
        tool_call_parser="qwen3_coder",
        reasoning_parser="qwen3",
        chat_template_kwargs={"enable_thinking": False},
    )
    assert spec_qwen3 is not None
    assert spec_qwen3.ban_tag == "<think>"

    # JSON envelope tool with $defs must compile without dangling $ref error.
    spec_json = build_structured_output_spec(
        tools=tools,
        tool_choice_mode="required",
        tool_call_parser="qwen25",
    )
    assert spec_json is not None

    if not is_xgrammar_installed():
        pytest.skip("xgrammar not installed")

    # Verify prose mentioning bare <tool_call> is NOT hijacked in qwen3_coder auto mode.
    class _MiniTok:
        def __init__(self) -> None:
            self._tokens = [
                "<eos>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "\n",
            ] + [chr(i) for i in range(32, 127)]
            self._tok2id = {t: i for i, t in enumerate(self._tokens)}
            self.eos_token_id = 0
            self.unk_token_id = -1

        def __len__(self) -> int:
            return len(self._tokens)

        def get_vocab(self) -> dict[str, int]:
            return dict(self._tok2id)

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._tok2id.get(tok, -1)

        def encode(self, text: str, add_special_tokens: bool = False):
            del add_special_tokens
            ids: list[int] = []
            i = 0
            for_special = (
                "<eos>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            )
            while i < len(text):
                for sp in for_special:
                    if text.startswith(sp, i):
                        ids.append(self._tok2id[sp])
                        i += len(sp)
                        break
                else:
                    ids.append(self._tok2id[text[i]])
                    i += 1
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(self._tokens[int(t)] for t in ids)

    tok = _MiniTok()
    compiler = GrammarCompiler(tok, vocab_size=len(tok), stop_token_ids=[0])
    try:
        m = compiler.create_matcher(compiler.compile(spec_qwen3))
        prose = "The format uses <tool_call> tags in prose."
        for tid in tok.encode(prose):
            assert m.accept_token(tid), f"prose rejected at {tok.decode([tid])!r}"
        assert m.accept_token(0)

        # JSON tool with hoisted $defs compiles & accepts valid call.
        m_json = compiler.create_matcher(compiler.compile(spec_json))
        call = (
            '<tool_call>\n{"name":"lookup","arguments":{"pos":{"x":7}}}\n</tool_call>'
        )
        for tid in tok.encode(call):
            assert m_json.accept_token(tid), (
                f"json $defs call rejected at {tok.decode([tid])!r}"
            )
        assert m_json.accept_token(0)
    finally:
        compiler.shutdown()


# --------------------------------------------------------------------------- #
# 5. Tool parser bool whitespace + stop strings inside open tool calls
# --------------------------------------------------------------------------- #


def test_tool_parser_bool_whitespace_and_stop_in_open_tool_call():
    from freetoken.scheduler.scheduler import Scheduler
    from freetoken.server.function_call_parser import (
        Qwen3CoderDetector,
        _parse_loose_json_value,
    )

    det = Qwen3CoderDetector()
    cfg = {"flag": {"type": "boolean"}}
    assert det._convert_param_value(" True ", "flag", cfg, "fn") is True
    assert det._convert_param_value(" False ", "flag", cfg, "fn") is False
    assert _parse_loose_json_value(" True ") is True
    assert _parse_loose_json_value(" False ") is False

    sched = object.__new__(Scheduler)
    assert sched._in_open_tool_call("hi <tool_call>\n<function=edit>\nSTOP") is True
    assert (
        sched._in_open_tool_call(
            "<tool_call>\n<function=edit></function>\n</tool_call>\nSTOP"
        )
        is False
    )


# --------------------------------------------------------------------------- #
# 6. THP defrag guard (basalt ba634d8c) + /v1/models metadata (warp34 8f40789)
# --------------------------------------------------------------------------- #


def test_thp_defrag_guard_withholds_on_sync_compaction(tmp_path, monkeypatch):
    from freetoken.kvcache.qsa_pool import _thp_defrag_allows_madvise

    monkeypatch.delenv("FREETOKEN_THP_FORCE", raising=False)
    p = tmp_path / "defrag"
    for bad in (
        "always defer defer+madvise [madvise] never\n",
        "[always] defer defer+madvise madvise never\n",
        "always defer [defer+madvise] madvise never\n",
    ):
        p.write_text(bad, encoding="utf-8")
        assert _thp_defrag_allows_madvise(str(p)) is False

    for good in (
        "always [defer] defer+madvise madvise never\n",
        "always defer defer+madvise madvise [never]\n",
    ):
        p.write_text(good, encoding="utf-8")
        assert _thp_defrag_allows_madvise(str(p)) is True


def test_model_card_exposes_architecture_and_meta_n_ctx():
    import asyncio

    from freetoken.server.openai_api import _build_model_card

    state = SimpleNamespace(
        config=SimpleNamespace(
            served_model_name="qwen38-test",
            model_path="/models/qwen38",
            max_seq_len=262144,
            served_modalities=("text", "image"),
            mm="auto",
            decode_rows_per_req=5,
            model_config=SimpleNamespace(is_multimodal=True),
        ),
        frontend_tokenizer=None,
    )
    card = asyncio.run(_build_model_card(state))
    assert card.architecture == {"input_modalities": ["text", "image"]}
    assert card.meta == {"n_ctx": 262144}
