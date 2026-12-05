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

        w0, s0 = _tp_shard_fp8_expert(gate_w, gate_s, "gate", tp_rank=0, tp_size=2)
        w1, s1 = _tp_shard_fp8_expert(gate_w, gate_s, "gate", tp_rank=1, tp_size=2)
        assert w0.shape == (256, 256) and s0.shape == (2, 2)
        assert torch.equal(torch.cat([w0, w1], dim=0), gate_w)
        assert torch.equal(torch.cat([s0, s1], dim=0), gate_s)

        dw0, ds0 = _tp_shard_fp8_expert(down_w, down_s, "down", tp_rank=0, tp_size=2)
        dw1, ds1 = _tp_shard_fp8_expert(down_w, down_s, "down", tp_rank=1, tp_size=2)
        assert dw0.shape == (256, 256) and ds0.shape == (2, 2)
        assert torch.equal(torch.cat([dw0, dw1], dim=1), down_w)
        assert torch.equal(torch.cat([ds0, ds1], dim=1), down_s)

    def test_stacked_bf16_expert_pieces_tp2(self):
        from freetoken.moe.expert_pieces import stacked_expert_pieces

        E, I, H = 4, 32, 16
        gate = torch.randn(E, I, H, dtype=torch.bfloat16)
        up = torch.randn(E, I, H, dtype=torch.bfloat16)
        w13 = torch.cat([gate, up], dim=1)
        w2 = torch.randn(E, H, I, dtype=torch.bfloat16)
        src = {"p.experts.gate_up_proj": w13, "p.experts.down_proj": w2}

        p0 = dict(
            stacked_expert_pieces(
                src, "p.experts", E, ep_rank=0, ep_size=1, tp_rank=0, tp_size=2
            )
        )
        p1 = dict(
            stacked_expert_pieces(
                src, "p.experts", E, ep_rank=0, ep_size=1, tp_rank=1, tp_size=2
            )
        )
        for e in range(E):
            assert torch.equal(
                torch.cat([p0[(e, "gate")], p1[(e, "gate")]], dim=0), gate[e]
            )
            assert torch.equal(torch.cat([p0[(e, "up")], p1[(e, "up")]], dim=0), up[e])
            assert torch.equal(
                torch.cat([p0[(e, "down")], p1[(e, "down")]], dim=1), w2[e]
            )
