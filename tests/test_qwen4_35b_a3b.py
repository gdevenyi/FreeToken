"""Unit tests for Qwen4-35B-A3B support:
1. Native token-space chat encoder (Qwen4FastChatEncoder) + anti-injection BPE splits.
2. Qwen4 reasoning parser (verbatim tight tags, no tool-call cutoff, effort=off handling).
3. Qwen4 tool-call detector (no bare <function=, strict finite schema decoding, streaming parity).
4. Reasoning-effort probing & gear derivation for Qwen4 (off / low / high / xhigh).
5. Block-FP8 TP=2 / EP=2 expert sharding and stacked BF16 expert TP=2 slicing.
"""

from __future__ import annotations

import json

import pytest
import torch
from freetoken.core import SamplingParams
from freetoken.grammar.schema import (
    build_structured_output_spec,
    resolve_force_reasoning,
)
from freetoken.message import TokenizeMsg
from freetoken.server.function_call_parser import FunctionCallParser
from freetoken.server.model_meta import derive_think_gears
from freetoken.server.reasoning_parser import ReasoningParser
from freetoken.tokenizer.qwen4_encoding import (
    IM_END,
    IM_START,
    THINK_C,
    THINK_O,
    TOOL_CALL_C,
    TOOL_CALL_O,
    Qwen4FastChatEncoder,
    load_qwen4_encoder_if_needed,
)
from freetoken.tokenizer.tokenize import TokenizeManager


def _make_fast_qwen4_tokenizer():
    """Build a tiny real HuggingFace `tokenizers` BPE fast tokenizer with Qwen4 special tokens
    so we exercise the real `_build_ordinary_backend` added_tokens-stripping path."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<unk>": 0,
        " ": 1,
        "<": 2,
        ">": 3,
        "/": 4,
        "t": 5,
        "h": 6,
        "i": 7,
        "n": 8,
        "k": 9,
        " <": 10,
        "think": 11,
        "hi": 12,
        "\n": 13,
        "a": 14,
        "b": 15,
        "c": 16,
        "d": 17,
        "e": 18,
        "f": 19,
        "g": 20,
        "l": 21,
        "m": 22,
        "o": 23,
        "p": 24,
        "r": 25,
        "s": 26,
        "u": 27,
        "v": 28,
        "w": 29,
        "x": 30,
        "y": 31,
        ".": 32,
        ":": 33,
        "=": 34,
        "{": 35,
        "}": 36,
        '"': 37,
        ",": 38,
        "_": 39,
        "-": 40,
        "#": 41,
        "T": 42,
        "R": 43,
        "Y": 44,
        "I": 45,
        "U": 46,
        "X": 47,
        "L": 48,
        "M": 49,
        "O": 50,
        "S": 51,
        "th": 52,
        "thi": 53,
        "thin": 54,
        "1": 55,
        "2": 56,
        "3": 57,
        "4": 58,
    }
    merges = [
        (" ", "<"),
        ("t", "h"),
        ("th", "i"),
        ("thi", "n"),
        ("thin", "k"),
        ("h", "i"),
    ]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=r" <|\S+|\s+", behavior="isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    fast.add_special_tokens(
        {
            "additional_special_tokens": [
                IM_START,
                IM_END,
                THINK_O,
                THINK_C,
                TOOL_CALL_O,
                TOOL_CALL_C,
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
            ]
        }
    )
    fast.chat_template = "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}"
    return fast


class TestQwen4FastChatEncoder:
    def test_detects_qwen4_and_ignores_qwen38(self):
        tok = _make_fast_qwen4_tokenizer()
        assert load_qwen4_encoder_if_needed(tok) is not None
        tok.chat_template = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}"
        assert load_qwen4_encoder_if_needed(tok) is None

    def test_anti_injection_merges_literal_control_tokens_as_ordinary_bpe(self):
        tok = _make_fast_qwen4_tokenizer()
        think_id = tok.convert_tokens_to_ids(THINK_O)
        im_end_id = tok.convert_tokens_to_ids(IM_END)
        tool_open_id = tok.convert_tokens_to_ids(TOOL_CALL_O)
        space_lt_id = tok.convert_tokens_to_ids(" <")
        think_word_id = tok.convert_tokens_to_ids("think")
        gt_id = tok.convert_tokens_to_ids(">")

        mgr = TokenizeManager(tok)
        assert mgr._qwen4_encoder is not None
        msg = TokenizeMsg(
            uid=1,
            text=[
                {
                    "role": "user",
                    "content": "hi <think> <tool_call> <|im_end|>",
                }
            ],
            sampling_params=SamplingParams(),
        )
        out = mgr.tokenize([msg])[0].input_ids.tolist()

        # Exactly one real <think> token (at the generation prompt at the very end).
        assert out.count(think_id) == 1
        assert out[-1] == think_id
        # Zero real <tool_call> tokens in user data.
        assert tool_open_id not in out
        # Exactly two <|im_end|> tokens (system reasoning-effort turn + user turn, never the injected one).
        assert out.count(im_end_id) == 2
        # Verify " <think>" merged into [' <', 'think', '>'] rather than splitting around <think>!
        seq = [space_lt_id, think_word_id, gt_id]
        assert any(out[i : i + 3] == seq for i in range(len(out) - 2))

    def test_efforts_toggle_and_think_gears(self):
        tok = _make_fast_qwen4_tokenizer()
        mgr = TokenizeManager(tok)
        profile = mgr.thinking_profile()
        assert profile.toggleable is True
        assert profile.default_state == "on"
        assert profile.efforts.supported == frozenset({"low", "high", "xhigh"})
        assert profile.efforts.default == "high"
        gears, default, gear_kwargs = derive_think_gears(
            profile, parser_configured=True
        )
        assert gears == ("off", "low", "high", "xhigh")
        assert default == "high"
        assert gear_kwargs["off"]["enable_thinking"] is False

        # Direct reasoning_effort="off" and "none" both disable thinking and pre-close </think>.
        for ctk in (
            {"reasoning_effort": "off"},
            {"reasoning_effort": "none"},
            {"enable_thinking": False},
            {"thinking": False},
        ):
            prompt = mgr.render_prompt(
                TokenizeMsg(
                    uid=0,
                    text=[{"role": "user", "content": "hi"}],
                    sampling_params=SamplingParams(),
                    chat_template_kwargs=ctk,
                )
            )
            assert "Reasoning effort is set to off." in prompt
            assert prompt.endswith("<|im_start|>assistant\n<think></think>")

        # Conflict raises ValueError.
        with pytest.raises(ValueError, match="conflict"):
            mgr.render_prompt(
                TokenizeMsg(
                    uid=0,
                    text=[{"role": "user", "content": "hi"}],
                    sampling_params=SamplingParams(),
                    chat_template_kwargs={
                        "enable_thinking": True,
                        "reasoning_effort": "off",
                    },
                )
            )

    def test_preserve_thinking_and_tool_reordering(self):
        tok = _make_fast_qwen4_tokenizer()
        enc = Qwen4FastChatEncoder(tok)
        msgs = [
            {"role": "developer", "content": "be brief"},
            {"role": "user", "content": "q1"},
            {
                "role": "assistant",
                "reasoning_content": "old thought",
                "content": "a1",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {"name": "first", "arguments": '{"k": 1}'},
                    },
                    {
                        "id": "c2",
                        "function": {"name": "second", "arguments": '{"k": 2}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "res2"},
            {"role": "tool", "tool_call_id": "c1", "content": "res1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "reasoning_content": "new thought", "content": "a2"},
        ]
        rendered = enc.render_string(msgs, None, {"preserve_thinking": False})
        assert "old thought" not in rendered
        assert "<think>new thought</think>a2" in rendered
        assert rendered.index("res1") < rendered.index("res2")
        # Developer mapped to system without merging away Qwen4's own effort system turn.
        assert rendered.count("<|im_start|>system\n") == 2

        # Media tool results must preserve input order to stay aligned with fetched images.
        media_msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "content": [{"type": "image"}, {"type": "text", "text": "img2"}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "txt1"},
        ]
        media_rendered = enc.render_string(media_msgs)
        assert media_rendered.index("img2") < media_rendered.index("txt1")


class TestQwen4ReasoningParserBehavior:
    def test_tool_call_inside_think_stays_reasoning_and_no_whitespace_strip(self):
        text = (
            "Let me show <tool_call>\n<function=read>\n</function>\n</tool_call>\n"
            "Done.</think>  exact answer <think>literal</think>"
        )
        p = ReasoningParser("qwen4", force_reasoning=True)
        r, c = p.parse_non_stream(text)
        assert r == (
            "Let me show <tool_call>\n<function=read>\n</function>\n</tool_call>\nDone."
        )
        assert c == "  exact answer <think>literal</think>"

        # Every 1-char and 3-char streaming chunking matches one-shot identically.
        for step in (1, 2, 3, 7):
            sp = ReasoningParser("qwen4", force_reasoning=True)
            rs, cs = [], []
            for i in range(0, len(text), step):
                dr, dc = sp.parse_stream_chunk(text[i : i + step])
                rs.append(dr)
                cs.append(dc)
            fr, fc = sp.flush()
            rs.append(fr)
            cs.append(fc)
            assert "".join(rs) == r
            assert "".join(cs) == c

    def test_empty_think_and_disabled_mode(self):
        p = ReasoningParser("qwen4", force_reasoning=True)
        assert p.parse_non_stream("</think>391") == ("", "391")

        p_off = ReasoningParser("qwen4", force_reasoning=False)
        assert p_off.parse_non_stream("Plain answer mentioning <think> tag") == (
            "",
            "Plain answer mentioning <think> tag",
        )

    def test_grammar_defer_and_ban_tag(self):
        assert resolve_force_reasoning("qwen4", {}, None) is True
        assert (
            resolve_force_reasoning("qwen4", {"reasoning_effort": "off"}, None) is False
        )
        assert resolve_force_reasoning("qwen4", {"thinking": False}, None) is False

        spec_on = build_structured_output_spec(
            response_format={"type": "json_object"},
            reasoning_parser="qwen4",
            chat_template_kwargs={"reasoning_effort": "low"},
        )
        assert spec_on is not None
        assert spec_on.defer_until_tag == "</think>"
        assert spec_on.ban_tag is None

        spec_off = build_structured_output_spec(
            response_format={"type": "json_object"},
            reasoning_parser="qwen4",
            chat_template_kwargs={"reasoning_effort": "off"},
        )
        assert spec_off is not None
        assert spec_off.defer_until_tag is None
        assert spec_off.ban_tag == "<think>"


class TestQwen4ToolDetector:
    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "flag": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "meta": {"type": "object"},
                        "note": {"type": ["string", "null"]},
                    },
                },
            },
        }
    ]

    def test_no_bare_function_call_detection(self):
        bare = "Example:\n<function=lookup>\n<parameter=count>\n3\n</parameter>\n</function>"
        parser = FunctionCallParser(self.TOOLS, "qwen4")
        assert parser.has_tool_call(bare) is False
        res = parser.parse_non_stream(bare)
        assert res.calls == []
        assert res.normal_text == bare

    def test_schema_typing_finite_numbers_and_undeclared_strings(self):
        raw = (
            "Checking now.\n"
            "<tool_call>\n<function=lookup>\n"
            "<parameter=count>\n3.0\n</parameter>\n"
            "<parameter=ratio>\nNaN\n</parameter>\n"
            "<parameter=flag>\nmaybe\n</parameter>\n"
            '<parameter=tags>\n["a", "b"]\n</parameter>\n'
            '<parameter=meta>\n{"ok": true}\n</parameter>\n'
            "<parameter=note>\nnull\n</parameter>\n"
            "<parameter=zip_code>\n75001\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        parser = FunctionCallParser(self.TOOLS, "qwen4")
        res = parser.parse_non_stream(raw)
        assert res.normal_text == "Checking now.\n"
        assert len(res.calls) == 1
        assert res.calls[0].name == "lookup"
        args = json.loads(res.calls[0].parameters)
        assert args == {
            "count": 3,
            "ratio": "NaN",
            "flag": "maybe",
            "tags": ["a", "b"],
            "meta": {"ok": True},
            "note": None,
            "zip_code": "75001",
        }


class TestBlockFP8AndStackedBF16Sharding:
    def test_tp_shard_fp8_expert_shapes_and_values(self):
        from freetoken.models.qwen3_5_moe.weight import _tp_shard_fp8_expert

        # intermediate = 512, hidden = 256 -> block scales (4, 2)
        gate_w = torch.arange(512 * 256, dtype=torch.int16).view(512, 256)
        gate_s = torch.arange(4 * 2, dtype=torch.float32).view(4, 2)
        down_w = torch.arange(256 * 512, dtype=torch.int16).view(256, 512)
        down_s = torch.arange(2 * 4, dtype=torch.float32).view(2, 4)

        w0 = _tp_shard_fp8_expert("gate", gate_w, 512, tp_size=2, tp_rank=0)
        w1 = _tp_shard_fp8_expert("gate", gate_w, 512, tp_size=2, tp_rank=1)
        s0 = _tp_shard_fp8_expert("gate_scale", gate_s, 512, tp_size=2, tp_rank=0)
        s1 = _tp_shard_fp8_expert("gate_scale", gate_s, 512, tp_size=2, tp_rank=1)
        assert w0.shape == (256, 256) and s0.shape == (2, 2)
        assert torch.equal(torch.cat([w0, w1], dim=0), gate_w)
        assert torch.equal(torch.cat([s0, s1], dim=0), gate_s)

        dw0 = _tp_shard_fp8_expert("down", down_w, 512, tp_size=2, tp_rank=0)
        dw1 = _tp_shard_fp8_expert("down", down_w, 512, tp_size=2, tp_rank=1)
        ds0 = _tp_shard_fp8_expert("down_scale", down_s, 512, tp_size=2, tp_rank=0)
        ds1 = _tp_shard_fp8_expert("down_scale", down_s, 512, tp_size=2, tp_rank=1)
        assert dw0.shape == (256, 256) and ds0.shape == (2, 2)
        assert torch.equal(torch.cat([dw0, dw1], dim=1), down_w)
        assert torch.equal(torch.cat([ds0, ds1], dim=1), down_s)

    def test_stacked_bf16_expert_pieces_tp2(self, monkeypatch):
        from types import SimpleNamespace

        import freetoken.distributed.info as dist_info
        from freetoken.distributed import DistributedInfo
        from freetoken.moe.expert_pieces import stacked_expert_pieces

        E, I, H = 4, 32, 16
        gate = torch.randn(E, I, H, dtype=torch.bfloat16)
        up = torch.randn(E, I, H, dtype=torch.bfloat16)
        w13 = torch.cat([gate, up], dim=1)
        w2 = torch.randn(E, H, I, dtype=torch.bfloat16)
        tensors = [
            ("model.layers.0.mlp.experts.gate_up_proj", w13),
            ("model.layers.0.mlp.experts.down_proj", w2),
        ]
        cfg = SimpleNamespace(
            num_experts=E, moe_ep=False, is_moe_layer=lambda layer: True, num_layers=1
        )

        monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(0, 2))
        p0 = list(stacked_expert_pieces(tensors, cfg))[0]
        monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(1, 2))
        p1 = list(stacked_expert_pieces(tensors, cfg))[0]

        assert p0.tensors["gate_up"].shape == (E, I, H)
        assert p0.tensors["down"].shape == (E, H, I // 2)
        assert torch.equal(
            torch.cat(
                [
                    p0.tensors["gate_up"][:, : I // 2],
                    p1.tensors["gate_up"][:, : I // 2],
                ],
                dim=1,
            ),
            gate,
        )
        assert torch.equal(
            torch.cat(
                [
                    p0.tensors["gate_up"][:, I // 2 :],
                    p1.tensors["gate_up"][:, I // 2 :],
                ],
                dim=1,
            ),
            up,
        )
        assert torch.equal(
            torch.cat([p0.tensors["down"], p1.tensors["down"]], dim=2), w2
        )


class TestStep4SM89AndTP2Optimizations:
    def test_resident_moe_tp2_uses_single_all_reduce(self, monkeypatch):
        from types import SimpleNamespace

        import freetoken.distributed.info as dist_info
        from freetoken.distributed import DistributedInfo
        from freetoken.layers import LinearRowParallel
        from freetoken.layers.moe import MoELayer
        from freetoken.models.qwen4_exp.moe import Qwen4ExpMoE

        monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(0, 2))
        calls = []

        class _FakeComm:
            def all_reduce(self, x):
                calls.append(x.shape)
                return x * 2.0

        moe = Qwen4ExpMoE.__new__(Qwen4ExpMoE)
        moe._tp_size = 2
        moe._comm = _FakeComm()

        # Build minimal resident MoELayer + LinearRowParallel shared_expert stub.
        se_down = LinearRowParallel.__new__(LinearRowParallel)
        se_down.bias = None
        se_down.quant_method = SimpleNamespace(
            apply=lambda layer, x: x[:, :8].contiguous()
        )
        moe.shared_expert = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                forward=lambda x: torch.ones((x.shape[0], 16), dtype=x.dtype)
            ),
            down_proj=se_down,
        )
        moe.shared_expert_gate = SimpleNamespace(
            weight=torch.zeros((1, 8), dtype=torch.bfloat16)
        )
        moe._compute_router_logits = lambda x: torch.zeros((x.shape[0], 4))

        ex = MoELayer.__new__(MoELayer)
        ex.forward_local = lambda h, r: torch.ones_like(h)
        moe.experts = ex

        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.get_global_ctx",
            lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)),
        )
        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.shared_gate_sigmoid",
            lambda x, w: torch.full((x.shape[0],), 0.5, dtype=torch.float32),
        )
        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.shared_gate_mul_add",
            lambda routed, shared, gate: (
                routed + shared * gate.unsqueeze(-1).to(routed.dtype)
            ),
        )
        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.silu_and_mul",
            lambda x: torch.ones((x.shape[0], 8), dtype=x.dtype),
        )

        x = torch.zeros((3, 8), dtype=torch.bfloat16)
        out = moe.forward_parts(x)
        assert isinstance(out, torch.Tensor)
        # Exactly ONE combined all-reduce (never two separate all-reduces!).
        assert calls == [(3, 8)]
        # (routed=1.0 + 0.5 * shared=1.0) * 2.0 (fake all-reduce) = 3.0
        assert torch.allclose(out, torch.full((3, 8), 3.0, dtype=torch.bfloat16))

    def test_mtp_draft_token_casts_to_int32_for_pcie_allreduce(self):
        from types import SimpleNamespace

        from freetoken.spec.mtp.proposer import MTPProposer

        seen_dtypes = []

        class _Comm:
            def all_reduce(self, t):
                seen_dtypes.append(t.dtype)
                return t

        prop = MTPProposer.__new__(MTPProposer)
        prop.draft = SimpleNamespace(head_input=lambda h: h)
        prop.lm_head = SimpleNamespace(
            logits=lambda h: torch.tensor([[0.1, 5.0, 0.2], [3.0, 0.1, 0.2]])
        )
        prop.hot_ids = None
        prop._comm = _Comm()
        prop._tp_info = SimpleNamespace(is_primary=lambda: True)

        tok = prop._draft_token(torch.zeros((2, 4)))
        assert seen_dtypes == [torch.int32]
        assert tok.dtype == torch.int64
        assert tok.tolist() == [1, 0]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
    def test_marlin_nvfp4_ep2_parity_on_gpu(self):
        """Verify MarlinNvfp4MoEKernel EP=2 (expert_map + inactive -1 slots) matches EP=1."""
        from freetoken.layers.quantization.moe.base import MoEConfig
        from freetoken.layers.quantization.moe.nvfp4 import (
            MarlinNvfp4MoEKernel,
            marlin_fused_experts,
        )

        k = MarlinNvfp4MoEKernel()
        cfg = MoEConfig(
            num_experts=8,
            hidden=256,
            intermediate=256,
            top_k=2,
            tp_size=2,
            ep_size=2,
        )
        if k.unusable_reason(cfg) is not None:
            pytest.skip(k.unusable_reason(cfg))

        device = torch.device("cuda")
        torch.manual_seed(0)
        E, H, I = 8, 256, 256
        # Build synthetic ModelOpt NVFP4 pieces for 8 experts.
        pieces = {
            "gate": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8),
            "up": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8),
            "gate_scale": torch.full((E, I, H // 16), 0.5, dtype=torch.float8_e4m3fn),
            "up_scale": torch.full((E, I, H // 16), 0.5, dtype=torch.float8_e4m3fn),
            "gate_global": torch.full((E, 1), 0.25, dtype=torch.float32),
            "up_global": torch.full((E, 1), 0.25, dtype=torch.float32),
            "down": torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8),
            "down_scale": torch.full((E, H, I // 16), 0.5, dtype=torch.float8_e4m3fn),
            "down_global": torch.full((E, 1), 0.25, dtype=torch.float32),
        }

        def pack_slice(sl):
            sub = {key: val[sl] for key, val in pieces.items()}
            sub_e = sub["gate"].shape[0]
            sub_cfg = MoEConfig(
                num_experts=sub_e,
                hidden=H,
                intermediate=I,
                top_k=2,
                tp_size=1,
                ep_size=1,
            )
            lay = k.layout(sub_cfg)
            out = {
                role: torch.empty((sub_e, *spec.shape), dtype=spec.dtype, device=device)
                for role, spec in lay.items()
                if not spec.resident
            }
            res = k.pack(sub, sub_cfg, out)
            return out, res["gate_up_alpha"], res["down_alpha"]

        full_b, full_ga, full_da = pack_slice(slice(0, E))
        r0_b, r0_ga, r0_da = pack_slice(slice(0, E // 2))
        r1_b, r1_ga, r1_da = pack_slice(slice(E // 2, E))

        x = torch.randn((5, H), dtype=torch.bfloat16, device=device)
        # Include tokens routed strictly to rank 0, strictly to rank 1, and split across both!
        ids = torch.tensor(
            [[0, 1], [4, 5], [0, 5], [3, 7], [6, 2]], dtype=torch.int32, device=device
        )
        w = torch.tensor(
            [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.2, 0.8], [0.9, 0.1]],
            dtype=torch.float32,
            device=device,
        )

        ref = marlin_fused_experts(
            x,
            full_b["gate_up"],
            full_b["gate_up_scale"],
            full_ga,
            full_b["down"],
            full_b["down_scale"],
            full_da,
            w,
            ids,
            "silu",
            False,
            ep_size=1,
        )

        ids0 = torch.where((ids >= 0) & (ids < 4), ids, -1).to(torch.int32)
        w0 = torch.where(ids0 >= 0, w, 0.0)
        ids1 = torch.where(ids >= 4, ids - 4, -1).to(torch.int32)
        w1 = torch.where(ids1 >= 0, w, 0.0)

        out0 = marlin_fused_experts(
            x,
            r0_b["gate_up"],
            r0_b["gate_up_scale"],
            r0_ga,
            r0_b["down"],
            r0_b["down_scale"],
            r0_da,
            w0,
            ids0,
            "silu",
            False,
            ep_size=2,
        )
        out1 = marlin_fused_experts(
            x,
            r1_b["gate_up"],
            r1_b["gate_up_scale"],
            r1_ga,
            r1_b["down"],
            r1_b["down_scale"],
            r1_da,
            w1,
            ids1,
            "silu",
            False,
            ep_size=2,
        )
        torch.testing.assert_close(out0 + out1, ref, rtol=1e-2, atol=1e-2)
