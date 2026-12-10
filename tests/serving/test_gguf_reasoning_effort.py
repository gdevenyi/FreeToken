"""Unsloth GGUF ``reasoning_effort="off"`` and multi-gear chat template handling.

Covers the Dec 9 failure where ``unsloth/Qwen4-35B-A3B-GGUF`` ignored ``reasoning_effort="off"``
and emitted ``<think>`` prose into ``content``:
1. GGUF-loaded ``PreTrainedTokenizerFast`` stores ``<|im_start|>`` / ``<think>`` / ``</think>``
   in ``added_tokens_decoder`` rather than ``all_special_tokens``, which prevented
   ``_is_qwen4_tokenizer`` from activating ``Qwen4FastChatEncoder``.
2. ``_is_qwen4_tokenizer`` must NOT false-positive on Qwen3.8 templates, which also contain the
   prose substring ``"Reasoning effort is set to "`` under ``resolved_reasoning_effort``.
3. ``TokenizeManager._sanitize_effort`` must translate ``reasoning_effort="off"`` / ``"none"`` on
   toggleable Jinja templates (both Unsloth Qwen4 raw-Jinja fallback and Unsloth/safetensors
   Qwen3.8) into thinking-off kwargs instead of dropping the key to the template default.
4. ``resolve_force_reasoning`` and ``build_structured_output_spec`` must agree with the encode
   side for both ``qwen4`` and ``qwen3`` reasoning parsers.
"""

from __future__ import annotations

import asyncio
import pathlib
from types import SimpleNamespace

import pytest
from freetoken.core import SamplingParams
from freetoken.grammar.schema import (
    build_structured_output_spec,
    resolve_force_reasoning,
)
from freetoken.message import TokenizeMsg, UserReply
from freetoken.server.model_meta import effort_toggle_kwargs
from freetoken.server.openai_api import ChatCompletionRequest, handle_chat_completion
from freetoken.server.reasoning_parser import ReasoningParser
from freetoken.tokenizer.qwen4_encoding import _is_qwen4_tokenizer
from freetoken.tokenizer.tokenize import TokenizeManager
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

_META_ROOT = pathlib.Path("/var/tmp/dec10_ckpt_meta")

# Self-contained mirrors of the exact Unsloth Qwen4 & Qwen3.8 GGUF Jinja templates so every test
# runs identically even without /var/tmp/dec10_ckpt_meta on disk.
_FALLBACK_UNSLOTH_Q4_TEMPLATE = """\
{%- set effective_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high' -%}
{%- set eff_thinking = thinking if thinking is defined and thinking is not none else (enable_thinking if enable_thinking is defined and enable_thinking is not none else none) -%}
{%- if eff_thinking is sameas false -%}
    {%- set effective_effort = 'off' -%}
{%- endif -%}
{%- if effective_effort not in ['off', 'low', 'high', 'xhigh'] -%}
    {{ raise_exception('Invalid reasoning_effort: ' + effective_effort) }}
{%- endif -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effective_effort + '.<|im_end|>\\n' -}}
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
    {%- if effective_effort == 'off' -%}
        {{- '<think></think>' -}}
    {%- else -%}
        {{- '<think>' -}}
    {%- endif -%}
{%- endif -%}
"""

_FALLBACK_UNSLOTH_Q38_TEMPLATE = """\
{%- set resolved_reasoning_effort = 'xhigh' -%}
{%- if reasoning_effort is defined and reasoning_effort is not none -%}
    {%- set re_lower = reasoning_effort | string | lower -%}
    {%- if re_lower in ['low', 'medium', 'high', 'xhigh'] -%}
        {%- set resolved_reasoning_effort = re_lower -%}
    {%- endif -%}
{%- endif -%}
{%- set eff_think = enable_thinking if enable_thinking is defined else true -%}
{%- if eff_think is sameas true and resolved_reasoning_effort in ['low', 'high', 'xhigh'] -%}
    {%- if resolved_reasoning_effort == 'low' -%}
        {{- '<|im_start|>system\\nReasoning effort is set to low. Keep your thinking brief and focused.<|im_end|>\\n' -}}
    {%- else -%}
        {{- '<|im_start|>system\\nReasoning effort is set to xhigh. Please think carefully through the task.<|im_end|>\\n' -}}
    {%- endif -%}
{%- endif -%}
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
    {%- if eff_think is sameas false -%}
        {{- '<think>\\n\\n</think>\\n\\n' -}}
    {%- else -%}
        {{- '<think>\\n' -}}
    {%- endif -%}
{%- endif -%}
"""

_INKLING_NONE_EFFORT_TEMPLATE = """\
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'medium' -%}
{%- if eff not in ['none', 'low', 'medium', 'high'] -%}
    {{ raise_exception('bad effort') }}
{%- endif -%}
{{- '<|im_start|>system\\neffort=' + eff + '<|im_end|>\\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}
"""


def _load_template(filename: str, fallback: str) -> str:
    path = _META_ROOT / filename
    return path.read_text(encoding="utf-8") if path.is_file() else fallback


def _make_gguf_tokenizer(
    chat_template: str, *, populate_all_special: bool = False
) -> PreTrainedTokenizerFast:
    """Build a PreTrainedTokenizerFast mimicking ``load_gguf_tokenizer``: special/control tokens
    live in the Rust backend's ``added_tokens_decoder`` while ``all_special_tokens`` only carries
    ``<|im_end|>`` unless ``populate_all_special=True`` (safetensors behavior)."""
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<tool_call>": 5,
        "</tool_call>": 6,
        "<tool_response>": 7,
        "</tool_response>": 8,
        "Hello": 9,
        "user": 10,
        "assistant": 11,
        "system": 12,
        "Reasoning": 13,
        "effort": 14,
        "is": 15,
        "set": 16,
        "to": 17,
        "off.": 18,
        "low.": 19,
        "high.": 20,
        "xhigh.": 21,
        "\n": 22,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = Whitespace()
    specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ]
    tok.add_special_tokens(specials)
    kwargs = {"tokenizer_object": tok, "eos_token": "<|im_end|>", "bos_token": None}
    if populate_all_special:
        kwargs["additional_special_tokens"] = specials
    fast = PreTrainedTokenizerFast(**kwargs)
    fast.chat_template = chat_template
    return fast


def _render_via_manager(
    tm: TokenizeManager,
    *,
    req_effort: str | None = None,
    ctk: dict | None = None,
) -> str:
    merged = effort_toggle_kwargs(req_effort, ctk)
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "Hello"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs=merged,
    )
    return tm.render_prompt(msg)


# --------------------------------------------------------------------------- #
# 1. _is_qwen4_tokenizer detection (GGUF + safetensors, no Qwen3.8 false hit)
# --------------------------------------------------------------------------- #
def test_is_qwen4_tokenizer_detects_gguf_qwen4_and_rejects_qwen38():
    q4_tpl = _load_template(
        "unsloth_q4_chat_template.jinja", _FALLBACK_UNSLOTH_Q4_TEMPLATE
    )
    q38_tpl = _load_template(
        "unsloth_q38_chat_template.jinja", _FALLBACK_UNSLOTH_Q38_TEMPLATE
    )

    tok_q4_gguf = _make_gguf_tokenizer(q4_tpl, populate_all_special=False)
    assert tok_q4_gguf.all_special_tokens == ["<|im_end|>"]
    assert _is_qwen4_tokenizer(tok_q4_gguf) is True
    assert TokenizeManager(tok_q4_gguf)._qwen4_encoder is not None

    tok_q4_st = _make_gguf_tokenizer(q4_tpl, populate_all_special=True)
    assert _is_qwen4_tokenizer(tok_q4_st) is True

    # Qwen3.8 templates also contain "Reasoning effort is set to " prose; must NOT trigger Qwen4 encoder
    tok_q38_gguf = _make_gguf_tokenizer(q38_tpl, populate_all_special=False)
    assert _is_qwen4_tokenizer(tok_q38_gguf) is False
    assert TokenizeManager(tok_q38_gguf)._qwen4_encoder is None

    st_q38_path = _META_ROOT / "local_inference_lab_q38_nvfp4" / "chat_template.jinja"
    if st_q38_path.is_file():
        tok_q38_st = _make_gguf_tokenizer(
            st_q38_path.read_text(encoding="utf-8"), populate_all_special=True
        )
        assert _is_qwen4_tokenizer(tok_q38_st) is False


# --------------------------------------------------------------------------- #
# 2. Unsloth Qwen4 GGUF: off / none / low / medium / high / xhigh
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "use_raw_jinja", [False, True], ids=["qwen4_fast_encoder", "raw_jinja_fallback"]
)
@pytest.mark.parametrize(
    "req_effort,ctk",
    [
        ("off", {"reasoning_effort": "off"}),  # exact speed_kld.py payload
        ("off", None),
        ("none", None),
        (None, {"reasoning_effort": "off"}),
        (None, {"reasoning_effort": "none"}),
        (None, {"enable_thinking": False}),
    ],
)
def test_unsloth_qwen4_gguf_reasoning_effort_off(use_raw_jinja, req_effort, ctk):
    q4_tpl = _load_template(
        "unsloth_q4_chat_template.jinja", _FALLBACK_UNSLOTH_Q4_TEMPLATE
    )
    tm = TokenizeManager(_make_gguf_tokenizer(q4_tpl, populate_all_special=False))
    if use_raw_jinja:
        tm._qwen4_encoder = None
    rendered = _render_via_manager(tm, req_effort=req_effort, ctk=ctk)
    assert "Reasoning effort is set to off." in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think></think>")


@pytest.mark.parametrize(
    "effort,expected_gear",
    [("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh")],
)
def test_unsloth_qwen4_gguf_reasoning_effort_gears(effort, expected_gear):
    q4_tpl = _load_template(
        "unsloth_q4_chat_template.jinja", _FALLBACK_UNSLOTH_Q4_TEMPLATE
    )
    tm = TokenizeManager(_make_gguf_tokenizer(q4_tpl, populate_all_special=False))
    rendered = _render_via_manager(tm, req_effort=effort)
    assert f"Reasoning effort is set to {expected_gear}." in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>")


# --------------------------------------------------------------------------- #
# 3. Unsloth Qwen3.8 GGUF: off / none / low / medium / high / xhigh
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "req_effort,ctk",
    [
        ("off", {"reasoning_effort": "off"}),  # exact speed_kld.py payload
        ("off", None),
        ("none", None),
        (None, {"reasoning_effort": "off"}),
        (None, {"reasoning_effort": "none"}),
        (None, {"enable_thinking": False}),
    ],
)
def test_unsloth_qwen38_gguf_reasoning_effort_off(req_effort, ctk):
    q38_tpl = _load_template(
        "unsloth_q38_chat_template.jinja", _FALLBACK_UNSLOTH_Q38_TEMPLATE
    )
    tm = TokenizeManager(_make_gguf_tokenizer(q38_tpl, populate_all_special=False))
    rendered = _render_via_manager(tm, req_effort=req_effort, ctk=ctk)
    assert "Reasoning effort is set to" not in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_unsloth_qwen38_gguf_reasoning_effort_gears():
    q38_tpl = _load_template(
        "unsloth_q38_chat_template.jinja", _FALLBACK_UNSLOTH_Q38_TEMPLATE
    )
    tm = TokenizeManager(_make_gguf_tokenizer(q38_tpl, populate_all_special=False))

    out_low = _render_via_manager(tm, req_effort="low")
    assert "Reasoning effort is set to low." in out_low
    assert out_low.endswith("<|im_start|>assistant\n<think>\n")

    out_med = _render_via_manager(tm, req_effort="medium")
    assert "Reasoning effort is set to" not in out_med
    assert out_med.endswith("<|im_start|>assistant\n<think>\n")

    for high_effort in ("high", "xhigh"):
        out_hi = _render_via_manager(tm, req_effort=high_effort)
        assert "Reasoning effort is set to xhigh." in out_hi
        assert out_hi.endswith("<|im_start|>assistant\n<think>\n")


def test_explicit_enable_thinking_true_overrides_effort_off_on_qwen38():
    q38_tpl = _load_template(
        "unsloth_q38_chat_template.jinja", _FALLBACK_UNSLOTH_Q38_TEMPLATE
    )
    tm = TokenizeManager(_make_gguf_tokenizer(q38_tpl, populate_all_special=False))
    rendered = _render_via_manager(
        tm, ctk={"enable_thinking": True, "reasoning_effort": "off"}
    )
    assert rendered.endswith("<|im_start|>assistant\n<think>\n")
    assert (
        resolve_force_reasoning(
            "qwen3", {"enable_thinking": True, "reasoning_effort": "off"}, None
        )
        is True
    )


def test_non_toggleable_none_effort_template_maps_off_to_none():
    tm = TokenizeManager(
        _make_gguf_tokenizer(_INKLING_NONE_EFFORT_TEMPLATE, populate_all_special=True)
    )
    rendered = _render_via_manager(tm, ctk={"reasoning_effort": "off"})
    assert "effort=none" in rendered


# --------------------------------------------------------------------------- #
# 4. End-to-end OpenAI API + resolve_force_reasoning + grammar + ReasoningParser
# --------------------------------------------------------------------------- #
class _StubState:
    def __init__(self, reasoning_parser: str) -> None:
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()),
            model_path="/models/unsloth-gguf",
            served_model_name="unsloth-gguf",
            tool_call_parser="qwen3_coder",
            reasoning_parser=reasoning_parser,
        )
        self.sent: TokenizeMsg | None = None

    def new_user(self) -> int:
        return 7

    async def send_one(self, msg: TokenizeMsg) -> None:
        self.sent = msg

    async def wait_for_ack(self, uid: int):
        yield UserReply(
            uid=uid, incremental_output="4", finished=True, finish_reason="stop"
        )


@pytest.mark.parametrize(
    "template_file,fallback,parser_name,expected_tail",
    [
        (
            "unsloth_q4_chat_template.jinja",
            _FALLBACK_UNSLOTH_Q4_TEMPLATE,
            "qwen4",
            "<think></think>",
        ),
        (
            "unsloth_q38_chat_template.jinja",
            _FALLBACK_UNSLOTH_Q38_TEMPLATE,
            "qwen3",
            "<think>\n\n</think>\n\n",
        ),
    ],
)
def test_openai_chat_completion_and_parser_parity_for_gguf_effort_off(
    template_file, fallback, parser_name, expected_tail
):
    tpl = _load_template(template_file, fallback)
    tm = TokenizeManager(_make_gguf_tokenizer(tpl, populate_all_special=False))
    state = _StubState(parser_name)

    # Exact speed_kld.py payload: top-level reasoning_effort="off" AND chat_template_kwargs
    req = ChatCompletionRequest(
        model="unsloth-gguf",
        messages=[{"role": "user", "content": "Hello"}],
        reasoning_effort="off",
        chat_template_kwargs={"reasoning_effort": "off"},
    )
    resp = asyncio.run(handle_chat_completion(req, tm, state, {}))
    assert resp.status_code == 200 if hasattr(resp, "status_code") else True
    assert state.sent is not None

    rendered = tm.render_prompt(state.sent)
    assert rendered.endswith(expected_tail)

    # force_reasoning and structured-output ban_tag both see thinking as OFF
    assert (
        resolve_force_reasoning(parser_name, state.sent.chat_template_kwargs, None)
        is False
    )
    spec = build_structured_output_spec(
        response_format={"type": "json_object"},
        tools=None,
        tool_choice_mode=None,
        reasoning_parser=parser_name,
        chat_template_kwargs=state.sent.chat_template_kwargs,
    )
    assert spec is not None and spec.ban_tag == "<think>"

    # With force_reasoning=False, non-thinking output stays in content with empty reasoning
    parser = ReasoningParser(parser_name, force_reasoning=False)
    reasoning, content = parser.parse_non_stream("4")
    assert reasoning == "" and content == "4"
