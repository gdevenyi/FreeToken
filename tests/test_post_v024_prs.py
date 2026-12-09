"""Regression tests for post-v0.2.4 upstream PRs (#922, #926, #986, #940, #966, #881, #862)
and deploy-next adaptations (cache_budget min_slots floor, send_new_request BaseException cleanup)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from freetoken.core import SamplingParams
from freetoken.engine.cache_budget import plan_cache_budget
from freetoken.engine.config import prefill_tail
from freetoken.message import TokenizeMsg, UserReply
from freetoken.scheduler.config import SchedulerConfig
from freetoken.scheduler.scheduler import _prefill_tail_tokens
from freetoken.server import anthropic_api as A
from freetoken.server import request_ring
from freetoken.server.anthropic_api import register_anthropic_routes
from freetoken.server.function_call_parser import FunctionCallParser
from freetoken.server.generation import (
    ContentDelta,
    GenDone,
    GenSpec,
    generate_events,
    generate_full,
    send_new_request,
)
from freetoken.server.openai_api import register_openai_routes
from freetoken.tokenizer.pieces import _PIECE_PATTERNS, encode_pieces, piece_encoder
from freetoken.tokenizer.tokenize import TokenizeManager, resolve_thinking_mode


# --------------------------------------------------------------------------- #
# Local fix from #905 review: min_slots preserved when overlap drops
# --------------------------------------------------------------------------- #
def test_cache_budget_preserves_min_slots_when_overlap_drops():
    moe_slots, num_pages, overlap = plan_cache_budget(
        budget_bytes=12 * 1024,
        per_expert_bytes=1024,
        total_experts=32,
        num_experts=8,
        cache_per_page=1024,
        page_size=16,
        kv_reserve_pages=2,
        prefill_overlap=True,
        max_slots=32,
        min_slots=10,
    )
    assert overlap is False
    assert moe_slots == 10
    assert num_pages == 2


# --------------------------------------------------------------------------- #
# PR #922: prefill tail absorption & max_forward_len
# --------------------------------------------------------------------------- #
def test_prefill_tail_and_max_forward_len():
    assert [prefill_tail(n) for n in (64, 4096, 8192, 32768)] == [0, 32, 63, 63]
    cfg = object.__new__(SchedulerConfig)
    for chunk in (64, 4096, 8192):
        object.__setattr__(cfg, "max_extend_tokens", chunk)
        assert cfg.prefill_tail_tokens == prefill_tail(chunk)
        assert cfg.max_forward_len == chunk + prefill_tail(chunk)

    assert (
        _prefill_tail_tokens(
            SimpleNamespace(prefill_tail_tokens=63),
            SimpleNamespace(prefill_chunk_budget=None, swa_paged=False),
        )
        == 63
    )
    assert (
        _prefill_tail_tokens(
            SimpleNamespace(prefill_tail_tokens=63),
            SimpleNamespace(prefill_chunk_budget=4096, swa_paged=False),
        )
        == 0
    )
    assert (
        _prefill_tail_tokens(
            SimpleNamespace(prefill_tail_tokens=63),
            SimpleNamespace(prefill_chunk_budget=None, swa_paged=True),
        )
        == 0
    )


def test_gdn_prefill_workspace_uses_max_forward_len():
    from freetoken.kvcache.linear_state_pool import gdn_prefill_workspace_bytes
    from freetoken.models.config import LinearGatedDeltaGroupConfig

    group = LinearGatedDeltaGroupConfig(
        name="gdn",
        layer_ids=(0,),
        num_key_heads=4,
        num_value_heads=8,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_dim=4,
        output_gate="silu",
    )
    mc = SimpleNamespace(linear_attention_group=lambda: group)
    cfg_plain = SimpleNamespace(
        model_config=mc,
        max_extend_tokens=8192,
        max_forward_len=8192,
        max_seq_len=32768,
        tp_info=SimpleNamespace(size=1),
        dtype=torch.bfloat16,
    )
    cfg_tail = SimpleNamespace(
        model_config=mc,
        max_extend_tokens=8192,
        max_forward_len=8255,
        max_seq_len=32768,
        tp_info=SimpleNamespace(size=1),
        dtype=torch.bfloat16,
    )
    assert gdn_prefill_workspace_bytes(cfg_tail) > gdn_prefill_workspace_bytes(
        cfg_plain
    )


# --------------------------------------------------------------------------- #
# PR #926: parallel long-prompt tokenization in pieces
# --------------------------------------------------------------------------- #
def _build_qwen_split_tokenizer():
    from tokenizers import (
        Regex,
        Tokenizer,
        models,
        normalizers,
        pre_tokenizers,
        trainers,
    )
    from transformers import PreTrainedTokenizerFast

    pattern = max(_PIECE_PATTERNS, key=len)  # Qwen3.6 / Qwen3.8 pattern
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    corpus = [
        "one line\nTwo lines\nthree 'quoted' lines\n  indented\n123 numbers",
        "the quick brown fox jumps over the lazy dog's back\n",
    ] * 8
    trainer = trainers.BpeTrainer(
        vocab_size=500,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer)
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok)
    fast.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "<|im_start|>assistant\n"
    )
    return fast


def test_pieces_parallel_encode_exact_and_honors_add_special(monkeypatch):

    tokenizer = _build_qwen_split_tokenizer()
    backend = piece_encoder(tokenizer)
    assert backend is not None

    long_body = "\n".join(
        f"Line {i}: the quick brown fox jumps over the lazy dog's back."
        for i in range(120)
    )
    prompt = f"<|im_start|>user\n{long_body}<|im_end|>\n<|im_start|>assistant\n"
    ids = encode_pieces(backend, prompt)
    assert ids is not None and ids.dtype == torch.int32
    assert ids.tolist() == tokenizer.encode(prompt, add_special_tokens=False)

    manager = TokenizeManager(tokenizer)
    batches: list[int] = []
    orig_encode_batch = manager._pieces.encode_batch
    monkeypatch.setattr(
        manager,
        "_pieces",
        type(
            "Spy",
            (),
            {
                "encode_batch": lambda self, texts, **kw: (
                    batches.append(len(texts)) or orig_encode_batch(texts, **kw)
                )
            },
        )(),
    )
    # Templated chat prompt (add_special=False) uses parallel pieces
    msg_chat = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": long_body}],
        sampling_params=SamplingParams(),
    )
    (out_chat,) = manager.tokenize([msg_chat])
    assert batches and batches[0] > 1
    assert out_chat.input_ids.tolist() == tokenizer.encode(
        manager.render_prompt(msg_chat), add_special_tokens=False
    )

    # Raw string with explicit add_special_tokens=False also uses parallel pieces
    batches.clear()
    (out_raw_nospec,) = manager.tokenize(
        [
            TokenizeMsg(
                uid=2,
                text=long_body,
                sampling_params=SamplingParams(),
                add_special_tokens=False,
            )
        ]
    )
    assert batches and batches[0] > 1
    assert out_raw_nospec.input_ids.tolist() == tokenizer.encode(
        long_body, add_special_tokens=False
    )

    # Raw string with add_special_tokens=True stays on whole-text encode
    batches.clear()
    (out_raw_spec,) = manager.tokenize(
        [
            TokenizeMsg(
                uid=3,
                text=long_body,
                sampling_params=SamplingParams(),
                add_special_tokens=True,
            )
        ]
    )
    assert not batches
    assert out_raw_spec.input_ids.tolist() == tokenizer.encode(
        long_body, add_special_tokens=True
    )


# --------------------------------------------------------------------------- #
# PR #986: thinking_mode dialect translation + broken template guard
# --------------------------------------------------------------------------- #
class _ValidatingThinkingTokenizer:
    def __init__(self, *, always_fail: bool = False) -> None:
        self.chat_template = "declares thinking_mode"
        self._always_fail = always_fail

    def apply_chat_template(self, messages, **kwargs):
        if self._always_fail:
            raise ValueError("unrelated template error")
        mode = kwargs.get("thinking_mode")
        if mode is None:
            mode = "thinking" if kwargs.get("enable_thinking") else "chat"
        if mode not in ("chat", "thinking"):
            raise ValueError(f"Invalid thinking_mode `{mode}`")
        return f"mode={mode}"


def test_thinking_mode_dialect_translation_and_broken_template_guard():
    assert resolve_thinking_mode({"thinking_mode": "enabled"}, None) == "thinking"
    assert resolve_thinking_mode({"thinking_mode": "disabled"}, None) == "chat"

    mgr = TokenizeManager(_ValidatingThinkingTokenizer())
    msg_on = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "hi"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"enable_thinking": True, "thinking_mode": "enabled"},
    )
    msg_off = TokenizeMsg(
        uid=2,
        text=[{"role": "user", "content": "hi"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"enable_thinking": False, "thinking_mode": "disabled"},
    )
    assert mgr.render_prompt(msg_on) == "mode=thinking"
    assert mgr.render_prompt(msg_off) == "mode=chat"
    assert mgr._template_rejects_thinking_dialect() is True

    broken = TokenizeManager(_ValidatingThinkingTokenizer(always_fail=True))
    assert broken._template_rejects_thinking_dialect() is False


# --------------------------------------------------------------------------- #
# PR #940 & #918 guard: cached_tokens in request_ring + BaseException cleanup
# --------------------------------------------------------------------------- #
class _FakeGenState:
    def __init__(self, replies):
        self._replies = list(replies)
        self.config = SimpleNamespace(
            reasoning_parser=None,
            tool_call_parser="qwen3_coder",
            enable_timings_report=False,
        )

    async def wait_for_ack(self, uid):
        for r in self._replies:
            yield r


def test_request_ring_records_cached_tokens_stream_and_nonstream():
    request_ring.reset()
    spec = GenSpec(
        messages=[{"role": "user", "content": "hi"}], sampling_params=SamplingParams()
    )
    replies = [
        UserReply(
            uid=1,
            incremental_output="ok",
            finished=True,
            prompt_tokens_delta=100,
            completion_tokens_delta=5,
            cached_tokens=80,
            finish_reason="stop",
        )
    ]
    asyncio.run(
        generate_full(1, spec, _FakeGenState(replies), source="/v1/chat/completions")
    )
    rows, _ = request_ring.requests_since(0, 10)
    assert rows[-1]["cached_tokens"] == 80

    async def _drain():
        async for _ in generate_events(
            2, spec, _FakeGenState(replies), source="/v1/messages"
        ):
            pass

    asyncio.run(_drain())
    rows, _ = request_ring.requests_since(0, 10)
    assert rows[-1]["cached_tokens"] == 80


def test_send_new_request_cleans_up_on_base_exception():
    forgotten: list[int] = []

    class _BoomState:
        async def send_one(self, msg):
            raise asyncio.CancelledError()

        def forget_unsent_user(self, uid):
            forgotten.append(uid)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            send_new_request(
                _BoomState(),
                77,
                TokenizeMsg(uid=77, text="hi", sampling_params=SamplingParams()),
            )
        )
    assert forgotten == [77]


# --------------------------------------------------------------------------- #
# PR #966: Anthropic timings block (stream + non-stream preserving nullable stop)
# --------------------------------------------------------------------------- #
def test_anthropic_timings_stream_and_nonstream():
    raw_timings = {
        "queue_ms": 1.0,
        "cache_n": 2,
        "prompt_n": 5,
        "prompt_ms": 100.0,
        "predicted_n": 3,
        "predicted_ms": 150.0,
        "draft_n": 0,
        "draft_n_accepted": 0,
    }
    state = SimpleNamespace(config=SimpleNamespace(enable_timings_report=True))

    async def _aiter(items):
        for it in items:
            yield it

    async def _collect():
        frames = []
        async for frame in A.anthropic_event_stream(
            _aiter([ContentDelta("hi"), GenDone("stop", 4, 2, timings=raw_timings)]),
            "claude-x",
            1,
            state=state,
        ):
            etype = data = None
            for line in frame.split("\n"):
                if line.startswith("event: "):
                    etype = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
            frames.append((etype, data))
        return frames

    collected = asyncio.run(_collect())
    md = next(d for et, d in collected if et == "message_delta")
    assert md["timings"]["predicted_n"] == 3
    assert md["delta"]["stop_sequence"] is None


# --------------------------------------------------------------------------- #
# PR #881: literal "null" / "NULL" preserved on explicit string tool params
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "parser_name, template",
    [
        (
            "qwen3_coder",
            "<tool_call><function=get_weather><parameter=city>{value}</parameter></function></tool_call>",
        ),
        (
            "glm47",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>{value}</arg_value></tool_call>",
        ),
        (
            "minimax",
            '<minimax:tool_call><invoke name="get_weather"><parameter name="city">{value}</parameter></invoke></minimax:tool_call>',
        ),
    ],
)
def test_tool_param_string_null_and_nullable_string(parser_name, template):
    def _parse(schema, value):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": schema}},
                },
            }
        ]
        res = FunctionCallParser(tools, tool_call_parser=parser_name).parse_non_stream(
            template.format(value=value)
        )
        return json.loads("".join(c.parameters for c in res.calls))["city"]

    assert _parse({"type": "string"}, "null") == "null"
    assert _parse({"type": "string"}, "NULL") == "NULL"
    assert _parse({"type": ["string", "null"]}, "null") is None
    assert _parse({"type": ["string", "null"]}, "NULL") == "NULL"
    assert _parse({}, "null") is None


# --------------------------------------------------------------------------- #
# PR #862: non-finite floats return HTTP 422 JSON (never HTTP 500)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "field", ["temperature", "top_p", "presence_penalty", "frequency_penalty"]
)
@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e9999"])
@pytest.mark.parametrize("with_anthropic", [False, True])
def test_non_finite_sampling_fields_return_422_json(field, value, with_anthropic):
    state = SimpleNamespace(
        maintenance_state="serving",
        config=SimpleNamespace(model_path="test"),
    )
    app = FastAPI()
    register_openai_routes(app, lambda: state, dict)
    if with_anthropic:
        register_anthropic_routes(app, lambda: state, dict)

    resp = TestClient(app, raise_server_exceptions=False).post(
        "/v1/chat/completions",
        content=f'{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}], "{field}": {value}}}',
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422
    err = resp.json()["detail"][0]
    assert err["loc"] == ["body", field]
    assert err["type"] == "finite_number"


# --------------------------------------------------------------------------- #
# PR #925 (adapted): GDN in_proj_ba fold enables under INT8_DENSE + TP=2
# --------------------------------------------------------------------------- #
def test_gdn_ba_fold_gate_allows_int8_dense_and_tp2(monkeypatch):
    from freetoken.layers.linear_attn import gdn
    from freetoken.layers.quantization.linear.unquantized import TorchLinearKernel

    monkeypatch.setattr(gdn, "_BA_IN_KERNEL", True)
    op = object.__new__(gdn.GatedDeltaNet)
    op._split_in_proj = False
    op._dynamic_fp8 = False
    op._int8_dense = True
    op.num_v_heads = 48
    op._local_num_v_heads = 24
    # Pretend tensor is on CUDA? On CPU we expect ONLY the cpu-device rejection, NOT split/shape rejection!
    op.in_proj_ba = SimpleNamespace(
        weight=torch.zeros(48, 2560, dtype=torch.bfloat16),
        bias=None,
        quant_method=SimpleNamespace(kernel=TorchLinearKernel()),
    )
    op._ba_weight = False
    op._ba_off = None
    assert op._ba_weight_off(2560) == "the b|a weight is on cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdn_ba_fold_tp2_cuda_exact_and_graph():
    from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update as fused
    from freetoken.layers.linear_attn import gdn
    from freetoken.layers.quantization.linear.unquantized import TorchLinearKernel

    dev = torch.device("cuda")
    h, hv, dim, hidden, bs, steps = 8, 24, 128, 2560, 2, 5
    tokens = bs * steps
    gen = torch.Generator(device=dev).manual_seed(17)
    x = (
        torch.randint(-8, 9, (tokens, hidden), device=dev, generator=gen) * 2.0**-4
    ).to(torch.bfloat16)
    w = (
        torch.randint(-8, 9, (2 * hv, hidden), device=dev, generator=gen) * 2.0**-6
    ).to(torch.bfloat16)
    ba_ref = (x.double() @ w.double().t()).float().to(torch.bfloat16)

    op = object.__new__(gdn.GatedDeltaNet)
    op._split_in_proj = False
    op._dynamic_fp8 = False
    op._int8_dense = True
    op.num_v_heads = 48
    op._local_num_v_heads = hv
    op.in_proj_ba = SimpleNamespace(
        weight=w,
        bias=None,
        quant_method=SimpleNamespace(kernel=TorchLinearKernel()),
    )
    op._ba_weight = False
    op._ba_off = None
    assert op._ba_weight_off(hidden) is None
    assert op._ba_weight_in_kernel(x) is w

    q = (torch.randn(1, tokens, h, dim, device=dev, generator=gen) * 0.5).to(
        torch.bfloat16
    )
    k = (torch.randn(1, tokens, h, dim, device=dev, generator=gen) * 0.5).to(
        torch.bfloat16
    )
    v = (torch.randn(1, tokens, hv, dim, device=dev, generator=gen) * 0.5).to(
        torch.bfloat16
    )
    a_log = torch.randn(hv, device=dev, generator=gen) * 0.1
    dt_bias = torch.randn(hv, device=dev, generator=gen) * 0.1
    state0 = torch.randn(bs + 1, hv, dim, dim, device=dev, generator=gen) * 0.1
    idx = torch.arange(bs, dtype=torch.int32, device=dev)
    cu = torch.arange(bs + 1, dtype=torch.int32, device=dev) * steps

    s_ref = state0.clone()
    out_ref = fused(
        A_log=a_log,
        a=ba_ref[:, hv:],
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=ba_ref[:, :hv],
        initial_state_source=s_ref,
        initial_state_indices=idx,
        scale=dim**-0.5,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        disable_state_update=True,
    )
    s_fold = state0.clone()
    used = torch.empty(tokens, 2 * hv, dtype=torch.bfloat16, device=dev)
    out_fold = fused(
        A_log=a_log,
        a=None,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=None,
        initial_state_source=s_fold,
        initial_state_indices=idx,
        scale=dim**-0.5,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        disable_state_update=True,
        ba_fold=(x, w, used),
    )
    assert torch.equal(used, ba_ref)
    assert torch.equal(out_fold, out_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qsa_mqa_paged_rows_strided_grid_matches_default(monkeypatch):
    from freetoken.kernel.triton.qsa import (
        qsa_mqa_paged_rows,
        qsa_score_tile_map,
        score,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(99)
    bs, rows_per_req, pages_per_req, cmp_page = 2, 5, 32, 16
    rows = bs * rows_per_req
    columns = pages_per_req * cmp_page
    q = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device=dev, generator=gen)
    k_cache = torch.randn(
        bs * pages_per_req,
        cmp_page,
        1,
        128,
        dtype=torch.bfloat16,
        device=dev,
        generator=gen,
    )
    page_table = torch.arange(bs * pages_per_req, dtype=torch.int32, device=dev).view(
        bs, pages_per_req
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(bs, dtype=torch.int32, device=dev), rows_per_req
    )
    seq_lens = torch.tensor([1600, 1900], dtype=torch.int32, device=dev)
    q_pos = torch.cat(
        [
            torch.arange(1595, 1600, dtype=torch.int32, device=dev),
            torch.arange(1895, 1900, dtype=torch.int32, device=dev),
        ]
    )
    qo_indptr = torch.tensor([0, rows_per_req, rows], dtype=torch.int32)
    tmap = qsa_score_tile_map(qo_indptr, 0, rows, 16, dev)

    logits_def = torch.full(
        (rows, columns), float("nan"), dtype=torch.float32, device=dev
    )
    vis_def = torch.empty(rows, dtype=torch.int32, device=dev)
    qsa_mqa_paged_rows(
        q,
        k_cache,
        page_table,
        tmap,
        token_to_req,
        q_pos,
        seq_lens,
        4,
        logits_def,
        vis_def,
    )

    monkeypatch.setattr(score, "_PROGRAMS_PER_SM", 1)
    logits_str = torch.full(
        (rows, columns), float("nan"), dtype=torch.float32, device=dev
    )
    vis_str = torch.empty(rows, dtype=torch.int32, device=dev)
    qsa_mqa_paged_rows(
        q,
        k_cache,
        page_table,
        tmap,
        token_to_req,
        q_pos,
        seq_lens,
        4,
        logits_str,
        vis_str,
    )
    assert torch.equal(vis_def, vis_str)
    written = torch.arange(columns, device=dev) < vis_def.unsqueeze(1)
    assert not logits_str[written].isnan().any()
    assert torch.equal(logits_def[written], logits_str[written])


# --------------------------------------------------------------------------- #
# PR #998 (adapted): side-stream CUDA graph overlap & TP=2 single-allreduce
# --------------------------------------------------------------------------- #
def test_side_stream_kill_switch(monkeypatch):
    from freetoken.models.qwen4_exp.moe import side_stream_enabled

    monkeypatch.delenv("FREETOKEN_SIDE_STREAM", raising=False)
    assert side_stream_enabled() is True
    monkeypatch.setenv("FREETOKEN_SIDE_STREAM", "0")
    assert side_stream_enabled() is False
    monkeypatch.setenv("FREETOKEN_SIDE_STREAM", "1")
    assert side_stream_enabled() is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_side_stream_moe_tp2_single_allreduce_graph_parity(monkeypatch):
    from freetoken import core
    from freetoken.layers import LinearRowParallel
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.models.qwen4_exp import moe as moe_mod
    from freetoken.models.qwen4_exp.moe import (
        Qwen4ExpMoE,
        side_stream,
        warm_side_stream,
    )

    monkeypatch.delenv("FREETOKEN_SIDE_STREAM", raising=False)
    dev = torch.device("cuda")
    warm_side_stream(dev)
    gen = torch.Generator(device=dev).manual_seed(42)

    t, h, inter = 4, 64, 32
    w_gu = (torch.randn(2 * inter, h, device=dev, generator=gen) * 0.1).to(
        torch.bfloat16
    )
    w_dn = (torch.randn(h, inter, device=dev, generator=gen) * 0.1).to(torch.bfloat16)
    w_gate = (torch.randn(1, h, device=dev, generator=gen) * 0.1).to(torch.bfloat16)
    w_rt = (torch.randn(h, h, device=dev, generator=gen) * 0.1).to(torch.bfloat16)

    class _FakeDown(LinearRowParallel):
        def __init__(self):
            self.quant_method = SimpleNamespace(apply=lambda _layer, x: x @ w_dn.t())

    class _FakeOffload(OffloadMoELayer):
        def __init__(self):
            pass

        def decode_forward(self, hidden_states, router_logits):
            out = hidden_states @ w_rt.t() + router_logits.sum(dim=-1, keepdim=True)
            # Mutate input in place to verify routed_input.clone() protects the side stream.
            hidden_states.fill_(999.0)
            return out

    ar_streams: list[int] = []

    class _SpyComm:
        def all_reduce(self, x):
            ar_streams.append(torch.cuda.current_stream(dev).cuda_stream)
            return x * 2.0

    op = object.__new__(Qwen4ExpMoE)
    op._tp_size = 2
    op._comm = _SpyComm()
    op._fp32_router = False
    op.gate = SimpleNamespace(forward=lambda x: x[:, :4])
    op.shared_expert_gate = SimpleNamespace(weight=w_gate)
    op.shared_expert = SimpleNamespace(
        gate_up_proj=SimpleNamespace(forward=lambda x: x @ w_gu.t()),
        down_proj=_FakeDown(),
    )
    op.experts = _FakeOffload()

    ctx = core.Context(page_size=64)
    ctx._batch = SimpleNamespace(is_prefill=False)
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    x_in = (torch.randn(t, h, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    eager = op.forward_parts(x_in.clone())

    buf_x = x_in.clone()
    ar_streams.clear()
    cap_stream = torch.cuda.Stream(device=dev)
    side = side_stream(dev)
    with torch.cuda.stream(cap_stream):
        _ = op.forward_parts(buf_x.clone())
    cap_stream.synchronize()
    ar_streams.clear()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        buf_y = op.forward_parts(buf_x)
    # Exactly one all_reduce, and it ran on the capture (main) stream, never on side.
    assert ar_streams == [cap_stream.cuda_stream]
    assert cap_stream.cuda_stream != side.cuda_stream

    buf_x.copy_(x_in)
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.allclose(buf_y, eager, atol=1e-2, rtol=1e-2)
    # Input buffer must stay uncorrupted after graph replay (routed mutated its clone only).
    assert torch.equal(buf_x, x_in)
    assert moe_mod.side_stream(dev) is side


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_side_stream_qsa_select_attend_graph_parity(monkeypatch):
    from freetoken import core
    from freetoken.models.qwen4_exp.attention import Qwen4ExpAttention
    from freetoken.models.qwen4_exp.moe import side_stream, warm_side_stream

    monkeypatch.delenv("FREETOKEN_SIDE_STREAM", raising=False)
    dev = torch.device("cuda")
    warm_side_stream(dev)
    gen = torch.Generator(device=dev).manual_seed(7)

    t, nq, nkv, hd = 4, 2, 1, 16
    qkv_out = (nq * 2 + nkv * 2) * hd
    w_qkv = (torch.randn(qkv_out, 32, device=dev, generator=gen) * 0.1).to(
        torch.bfloat16
    )
    w_o = (torch.randn(32, nq * hd, device=dev, generator=gen) * 0.1).to(torch.bfloat16)

    seen_streams: dict[str, int] = {}

    class _FakeBackend:
        supports_fused_output_gate = True

        def __init__(self) -> None:
            self._last_index = None

        def qsa_plan(self, layer_id, batch):
            seen_streams["plan"] = torch.cuda.current_stream(dev).cuda_stream

        def qsa_prepare(self, attn_in, index, layer_id, batch):
            seen_streams["prepare"] = torch.cuda.current_stream(dev).cuda_stream
            self._last_index = index
            qg = attn_in.qkv[:, : nq * hd * 2].view(-1, nq, hd * 2)
            q = qg[..., :hd].contiguous()
            gate = qg[..., hd:].reshape(-1, nq * hd).contiguous()
            return q, gate

        def qsa_select(self, layer_id, batch):
            seen_streams["select"] = torch.cuda.current_stream(dev).cuda_stream
            return (self._last_index * 2.0).to(torch.int32)

        def qsa_attend(self, q, indices, layer_id, batch, *, output_gate=None):
            seen_streams["attend"] = torch.cuda.current_stream(dev).cuda_stream
            assert output_gate is not None
            return (q + indices.to(q.dtype).unsqueeze(-1)) * torch.sigmoid(output_gate)

    def _indexer_forward(x):
        seen_streams["indexer"] = torch.cuda.current_stream(dev).cuda_stream
        return x[:, :nq]

    attn = object.__new__(Qwen4ExpAttention)
    attn.layer_id = 3
    attn._local_num_q = nq
    attn._local_num_kv = nkv
    attn.head_dim = hd
    attn._local_qo_dim = nq * hd
    attn._local_kv_dim = nkv * hd
    attn._qkv_split = [nq * hd * 2, nkv * hd, nkv * hd]
    attn.qkv_proj = SimpleNamespace(forward=lambda x: x @ w_qkv.t())
    attn.o_proj = SimpleNamespace(forward=lambda x: x @ w_o.t())
    attn.q_norm = SimpleNamespace(weight=torch.zeros(hd, device=dev), eps=1e-6)
    attn.k_norm = SimpleNamespace(weight=torch.zeros(hd, device=dev), eps=1e-6)
    attn.indexer = SimpleNamespace(forward=_indexer_forward)

    batch = SimpleNamespace(get_attn_positions=lambda: torch.arange(t, device=dev))
    ctx = core.Context(page_size=64)
    ctx.attn_backend = _FakeBackend()
    monkeypatch.setattr(core, "_GLOBAL_CTX", ctx)
    x = (torch.randn(t, 32, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    eager = attn.forward(x, batch)

    buf_x = x.clone()
    cap_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(cap_stream):
        _ = attn.forward(buf_x, batch)
    cap_stream.synchronize()
    seen_streams.clear()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        buf_y = attn.forward(buf_x, batch)
    assert seen_streams["indexer"] == side_stream(dev).cuda_stream
    assert seen_streams["attend"] == cap_stream.cuda_stream

    buf_x.copy_(x)
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.allclose(buf_y, eager, atol=1e-2, rtol=1e-2)
