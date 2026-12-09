"""Correctness matrix across every supported model family.

Two axes, per the parser combinations `args.py` auto-infers for supported models:

* TOOL-CALL STREAMING: for every tool_call_parser, the streamed events under
  randomized chunking must agree with the non-streaming path on the same text —
  same content, same calls, right ordering, no markup leakage. Detectors without
  incremental support (gpt_oss) satisfy this via the buffered fallback.
* REASONING DELIVERY: for every reasoning-capable family, thinking text must
  arrive intact and separated from content at each API entry point
  (/v1/responses, /v1/messages, /v1/chat/completions), streaming and not.

Run:  PYTHONPATH=python <venv>/bin/python -m pytest tests/server/test_streaming_model_matrix.py -v
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY = os.path.join(_ROOT, "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from freetoken.message.frontend import UserReply  # noqa: E402
from freetoken.server import anthropic_api as A  # noqa: E402
from freetoken.server import responses_api as RP  # noqa: E402
from freetoken.server.api_models import ChatCompletionRequest  # noqa: E402
from freetoken.server.generation import (  # noqa: E402
    ContentDelta,
    GenDone,
    GenSpec,
    ReasoningDelta,
    ToolCallArgsDelta,
    ToolCallsDelta,
    ToolCallStart,
    generate_events,
    generate_full,
)
from freetoken.server.openai_api import stream_chat_completion_chunks  # noqa: E402
from freetoken.server.responses_api import ResponsesRequest  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"filePath": {"type": "string"}},
            },
        },
    },
]

READ_ARGS = {"filePath": "/tmp/test_calc.py"}

# One realistic single-call block per supported tool_call_parser (shapes match the
# family fixtures in test_function_call_parser.py).
CALL_BLOCKS = {
    "deepseekv32": (
        '<｜DSML｜function_calls><｜DSML｜invoke name="read">'
        '<｜DSML｜parameter name="filePath" string="true">/tmp/test_calc.py</｜DSML｜parameter>'
        "</｜DSML｜invoke></｜DSML｜function_calls>"
    ),
    "deepseekv41": (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="read">\n'
        '<｜DSML｜ parameter name="filePath" string="true">/tmp/test_calc.py</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    ),
    "qwen25": '<tool_call>\n{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}\n</tool_call>',
    "ricursive": '<tool_call>\n{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}\n</tool_call>',
    "qwen3_coder": (
        "<tool_call><function=read><parameter=filePath>/tmp/test_calc.py</parameter>"
        "</function></tool_call>"
    ),
    "qwen4": (
        "<tool_call>\n<function=read>\n<parameter=filePath>\n/tmp/test_calc.py\n</parameter>\n"
        "</function>\n</tool_call>"
    ),
    "glm47": (
        "<tool_call>read<arg_key>filePath</arg_key><arg_value>/tmp/test_calc.py</arg_value></tool_call>"
    ),
    "gemma4": '<|tool_call>call:read{filePath:<|"|>/tmp/test_calc.py<|"|>}<tool_call|>',
    "minimax": (
        '<minimax:tool_call><invoke name="read"><parameter name="filePath">'
        "/tmp/test_calc.py</parameter></invoke></minimax:tool_call>"
    ),
    "minimax_m3": (
        "]<]minimax[>[<tool_call>\n"
        ']<]minimax[>[<invoke name="read">'
        "]<]minimax[>[<filePath>/tmp/test_calc.py]<]minimax[>[</filePath>"
        "]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>"
    ),
    "mistral": '[TOOL_CALLS] [{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}]',
    "llama3": '<|python_tag|>{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}',
    "gpt_oss": (
        "<|start|>assistant<|channel|>commentary to=functions.read "
        '<|constrain|>json<|message|>{"filePath": "/tmp/test_calc.py"}<|end|>'
    ),
    "muse_glimmer": (
        "<|start|>assistant to=read<|message|><atem:function_calls>\n"
        '<atem:invoke name="read">\n'
        '<atem:parameter name="filePath">/tmp/test_calc.py</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    ),
    # as Inkling2ReasoningParser hands it over: the <|message_model|>read header is dropped upstream
    "inkling2": '<|content_invoke_tool_json|>{"name":"read","args":{"filePath":"/tmp/test_calc.py"}}<|end_message|>',
}

# Substrings that must never leak into user-visible content.
MARKUP_MARKERS = {
    "deepseekv32": ["｜DSML｜"],
    "deepseekv41": ["｜DSML｜"],
    "qwen25": ["<tool_call>", "</tool_call>"],
    "ricursive": ["<tool_call>", "</tool_call>"],
    "qwen3_coder": ["<tool_call>", "<function="],
    "qwen4": ["<tool_call>", "<function="],
    "glm47": ["<arg_key>", "<arg_value>", "</tool_call>"],
    "gemma4": ["<|tool_call>", "<tool_call|>"],
    "minimax": ["<minimax:tool_call>", "<invoke"],
    "minimax_m3": ["]<]minimax[>[", "<invoke"],
    "mistral": ["[TOOL_CALLS]"],
    "llama3": ["<|python_tag|>"],
    "gpt_oss": ["<|channel|>", "to=functions."],
    "muse_glimmer": ["<atem:", "<|message|>", "<|eot|>"],
    "inkling2": [
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|message_model|>",
    ],
}

# (tool_call_parser, reasoning_parser, think_open, think_close) per reasoning-capable
# family, mirroring args.py auto-inference. think_open == "" when the chat template
# opens the block implicitly (model emits only the closing marker).
REASONING_FAMILIES = {
    "flint": ("glm47", "flint", "<think>", "</think>"),
    "ricursive": ("ricursive", "ricursive", "<think>", "</think>"),
    "dsv4": ("deepseekv32", "deepseekv32", "", "</think>"),
    "dsv4.1": ("deepseekv41", "deepseekv32", "", "</think>"),
    "qwen3.5": ("qwen3_coder", "qwen3", "", "</think>"),
    "qwen4": ("qwen4", "qwen4", "", "</think>"),
    "qwen": ("qwen25", "qwen3", "", "</think>"),
    "glm4.7": ("glm47", "glm", "", "</think>"),
    "minimax-m2": ("minimax", "minimax", "", "</think>"),
    # M3 adaptive mode: the model opens <mm:think> itself (enabled mode pre-opens it
    # in the template; the parser then runs with force_reasoning=True instead).
    "minimax-m3": ("minimax_m3", "minimax_m3", "<mm:think>", "</mm:think>"),
    "gemma4": ("gemma4", "gemma4", "<|channel>thought\n", "<channel|>"),
    "gpt-oss": ("gpt_oss", "gpt_oss", None, None),  # harmony channels; custom fixture
    "muse-glimmer": (
        "muse_glimmer",
        "muse_glimmer",
        None,
        None,
    ),  # ATEM channels; custom fixture
    "inkling2": (
        "inkling2",
        "inkling2",
        None,
        None,
    ),  # message segments; custom fixture
}


class FakeState:
    def __init__(
        self,
        chunks,
        tool_call_parser,
        reasoning_parser=None,
        finish_reason=None,
        matched_stop=None,
    ):
        self.config = SimpleNamespace(
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
        )
        self._chunks = chunks
        self._finish_reason = finish_reason
        self._matched_stop = matched_stop

    async def wait_for_ack(self, uid):
        last = len(self._chunks) - 1
        for i, chunk in enumerate(self._chunks):
            yield UserReply(
                uid=uid,
                incremental_output=chunk,
                finished=(i == last),
                finish_reason=self._finish_reason if i == last else None,
                matched_stop=self._matched_stop if i == last else None,
                prompt_tokens_delta=1 if i == 0 else 0,
                completion_tokens_delta=1,
            )


def _spec(tools=TOOLS):
    return GenSpec(
        messages=[], sampling_params=None, parser_tools=tools, template_tools=tools
    )


def _random_chunks(text: str, seed: int) -> list[str]:
    rng = random.Random(seed)
    chunks, i = [], 0
    while i < len(text):
        step = rng.randint(1, 9)
        chunks.append(text[i : i + step])
        i += step
    return chunks


def _stream_events(chunks, tool, reasoning=None, finish_reason=None):
    state = FakeState(
        chunks,
        tool_call_parser=tool,
        reasoning_parser=reasoning,
        finish_reason=finish_reason,
    )

    async def run():
        return [ev async for ev in generate_events(42, _spec(), state)]

    return asyncio.run(run())


def _full_result(text, tool, reasoning=None, finish_reason=None):
    state = FakeState(
        [text],
        tool_call_parser=tool,
        reasoning_parser=reasoning,
        finish_reason=finish_reason,
    )
    return asyncio.run(generate_full(42, _spec(), state))


def _content(events) -> str:
    return "".join(ev.text for ev in events if isinstance(ev, ContentDelta))


def _reasoning(events) -> str:
    return "".join(ev.text for ev in events if isinstance(ev, ReasoningDelta))


def _calls(events):
    return [c for ev in events if isinstance(ev, ToolCallsDelta) for c in ev.calls]


def _assert_stream_invariants(events, family):
    kinds = [type(ev).__name__ for ev in events]
    assert kinds[-1] == "GenDone" and kinds.count("GenDone") == 1
    # Every Start is closed, ordinals are sequential, args deltas sit between
    # their Start and close, and fragments prefix the final arguments.
    open_ord = None
    seen = 0
    frags: dict[int, str] = {}
    for ev in events:
        if isinstance(ev, ToolCallStart):
            assert open_ord is None, f"{family}: Start while call {open_ord} still open"
            assert ev.tool_index == seen
            open_ord = ev.tool_index
        elif isinstance(ev, ToolCallArgsDelta):
            assert open_ord == ev.tool_index, f"{family}: args delta outside its call"
            frags[ev.tool_index] = frags.get(ev.tool_index, "") + ev.fragment
        elif isinstance(ev, ToolCallsDelta):
            for call in ev.calls:
                if open_ord is None:
                    # standalone complete call: legal on the buffered fallback path
                    # (detectors with supports_streaming=False emit no Start events)
                    seen += 1
                    continue
                assert open_ord == call.tool_index, (
                    f"{family}: close does not match open call"
                )
                if call.tool_index in frags:
                    assert call.parameters.startswith(frags[call.tool_index])
                open_ord = None
                seen += 1
    assert open_ord is None, f"{family}: call {open_ord} never closed"
    content = _content(events)
    for marker in MARKUP_MARKERS[family]:
        assert marker not in content, f"{family}: markup {marker!r} leaked into content"


# --------------------------------------------------------------------------- #
# Axis 1: tool-call streaming parity for every supported tool_call_parser
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", sorted(CALL_BLOCKS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tool_stream_matches_non_stream(family, seed):
    text = "Let me check the files. " + CALL_BLOCKS[family]
    events = _stream_events(_random_chunks(text, seed), family)
    _assert_stream_invariants(events, family)

    calls = _calls(events)
    assert len(calls) == 1, f"{family}: expected 1 call, got {[c.name for c in calls]}"
    assert calls[0].name == "read"
    assert json.loads(calls[0].parameters) == READ_ARGS
    assert events[-1].finish_reason == "tool_calls"

    full = _full_result(text, family)
    assert [c.name for c in full.tool_calls] == ["read"]
    assert json.loads(full.tool_calls[0].parameters) == READ_ARGS
    assert _content(events).strip() == full.content.strip()


@pytest.mark.parametrize("family", sorted(CALL_BLOCKS))
def test_pure_text_streams_and_matches_non_stream(family):
    text = "Just a plain answer, no tools needed today."
    events = _stream_events(_random_chunks(text, 7), family)
    assert _calls(events) == []
    assert _content(events) == text
    assert events[-1].finish_reason == "stop"
    full = _full_result(text, family)
    assert full.content.strip() == text
    assert full.tool_calls == []


# Formats without a plain open/close block pair, where the text between calls is not split out the same way.
_NO_BLOCK_PAIR = {"gpt_oss", "llama3", "mistral"}


@pytest.mark.parametrize("family", sorted(set(CALL_BLOCKS) - _NO_BLOCK_PAIR))
def test_text_between_tool_calls_matches_non_stream(family):
    block = CALL_BLOCKS[family]
    text = f"First I read it. {block}\nThen the second one.\n{block}\nDone."
    events = _stream_events(_random_chunks(text, 1), family)
    full = _full_result(text, family)
    assert len(_calls(events)) == len(full.tool_calls) == 2
    # Streamed whitespace after a call still follows chunk boundaries; the words must agree.
    assert _content(events).split() == full.content.split()


# --------------------------------------------------------------------------- #
# Axis 2: reasoning delivery at every API entry point
# --------------------------------------------------------------------------- #
THINKING = "I should read the file first."
ANSWER = "Reading it now."


def _reasoning_fixture(name):
    tool, reasoning, think_open, think_close = REASONING_FAMILIES[name]
    if name == "gpt-oss":
        text = (
            f"<|channel|>analysis<|message|>{THINKING}<|end|>"
            f"<|start|>assistant<|channel|>final<|message|>{ANSWER}<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.read <|constrain|>json"
            f"<|message|>{json.dumps(READ_ARGS)}<|call|>"
        )
        return tool, reasoning, text
    if name == "muse-glimmer":
        # Generation resumes after the template's <|start|>assistant, so the first
        # segment is a bare header continuation.
        text = (
            f" to=self<|message|>{THINKING}<|eom|>"
            f"<|start|>assistant to=user<|message|>{ANSWER}<|eom|>" + CALL_BLOCKS[tool]
        )
        return tool, reasoning, text
    if name == "inkling2":
        # the model writes the role token of every segment and ends its turn with the sampling end
        text = (
            f"<|message_model|><|content_thinking|>{THINKING}<|end_message|>"
            f"<|message_model|><|content_text|>{ANSWER}<|end_message|>"
            f'<|message_model|>read<|content_invoke_tool_json|>{{"name":"read","args":{json.dumps(READ_ARGS)}}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        return tool, reasoning, text
    text = f"{think_open}{THINKING}{think_close}{ANSWER} {CALL_BLOCKS[tool]}"
    return tool, reasoning, text


@pytest.mark.parametrize("name", sorted(REASONING_FAMILIES))
def test_reasoning_generation_level(name):
    tool, reasoning, text = _reasoning_fixture(name)
    events = _stream_events(_random_chunks(text, 11), tool, reasoning)
    _assert_stream_invariants(events, tool)
    reasoning_deltas = [ev for ev in events if isinstance(ev, ReasoningDelta)]
    assert len(reasoning_deltas) >= 2  # thinking streams per chunk, not one blob
    assert _reasoning(events).strip() == THINKING
    assert _content(events).strip() == ANSWER
    calls = _calls(events)
    assert len(calls) == 1 and calls[0].name == "read"
    assert json.loads(calls[0].parameters) == READ_ARGS

    full = _full_result(text, tool, reasoning)
    assert full.reasoning.strip() == THINKING
    assert full.content.strip() == ANSWER
    assert [c.name for c in full.tool_calls] == ["read"]


def test_qwen3_missing_think_closer_recovers_structured_tool_call():
    # Qwen's template pre-opens <think>. A model can skip its closing tag and
    # transition directly to a valid XML call; recover the boundary before the
    # tool parser runs, without treating reasoning itself as executable.
    text = THINKING + CALL_BLOCKS["qwen3_coder"]
    events = _stream_events(
        _random_chunks(text, 23), "qwen3_coder", "qwen3", finish_reason="stop"
    )
    _assert_stream_invariants(events, "qwen3_coder")
    assert _reasoning(events).strip() == THINKING
    calls = _calls(events)
    assert len(calls) == 1
    assert calls[0].name == "read"
    assert json.loads(calls[0].parameters) == READ_ARGS
    assert events[-1].finish_reason == "tool_calls"

    full = _full_result(text, "qwen3_coder", "qwen3", finish_reason="stop")
    assert full.reasoning.strip() == THINKING
    assert full.content == ""
    assert [call.name for call in full.tool_calls] == ["read"]
    assert full.finish_reason == "tool_calls"


async def _aiter(items):
    for it in items:
        yield it


def _sse_frames(agen):
    async def run():
        out = []
        async for frame in agen:
            etype, data = None, None
            raw = frame.decode() if isinstance(frame, bytes) else frame
            for line in raw.split("\n"):
                if line.startswith("event:"):
                    etype = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    payload = line[len("data:") :].strip()
                    if payload != "[DONE]":
                        data = json.loads(payload)
            out.append((etype, data))
        return out

    return asyncio.run(run())


@pytest.mark.parametrize("name", sorted(REASONING_FAMILIES))
def test_reasoning_responses_entrypoint(name):
    tool, reasoning, text = _reasoning_fixture(name)
    gen_events = _stream_events(_random_chunks(text, 13), tool, reasoning)
    req = ResponsesRequest.model_validate({"model": "m", "input": "hi", "stream": True})
    frames = _sse_frames(
        RP.responses_stream_generator(_aiter(gen_events), req, "resp_1", 0)
    )

    thinking = "".join(
        d["delta"] for t, d in frames if t == "response.reasoning_text.delta"
    )
    assert thinking.strip() == THINKING
    content = "".join(
        d["delta"] for t, d in frames if t == "response.output_text.delta"
    )
    assert content.strip() == ANSWER
    args_done = next(
        d for t, d in frames if t == "response.function_call_arguments.done"
    )
    assert json.loads(args_done["arguments"]) == READ_ARGS

    completed = frames[-1][1]["response"]
    types = [item["type"] for item in completed["output"]]
    assert types[0] == "reasoning"
    assert set(types) == {"reasoning", "message", "function_call"}
    reasoning_item = completed["output"][0]
    assert reasoning_item["content"][0]["text"].strip() == THINKING


@pytest.mark.parametrize("name", sorted(REASONING_FAMILIES))
def test_reasoning_anthropic_entrypoint(name):
    tool, reasoning, text = _reasoning_fixture(name)
    gen_events = _stream_events(_random_chunks(text, 17), tool, reasoning)
    frames = _sse_frames(A.anthropic_event_stream(_aiter(gen_events), "m", 1))

    thinking = "".join(
        d["delta"]["thinking"]
        for t, d in frames
        if t == "content_block_delta" and d["delta"].get("type") == "thinking_delta"
    )
    assert thinking.strip() == THINKING
    content = "".join(
        d["delta"]["text"]
        for t, d in frames
        if t == "content_block_delta" and d["delta"].get("type") == "text_delta"
    )
    assert content.strip() == ANSWER
    starts = [d for t, d in frames if t == "content_block_start"]
    assert [s["content_block"]["type"] for s in starts] == [
        "thinking",
        "text",
        "tool_use",
    ]
    assert [s["index"] for s in starts] == [0, 1, 2]
    tool_json = "".join(
        d["delta"]["partial_json"]
        for t, d in frames
        if t == "content_block_delta" and d["delta"].get("type") == "input_json_delta"
    )
    assert json.loads(tool_json) == READ_ARGS
    assert frames[-1][0] == "message_stop"


@pytest.mark.parametrize("name", sorted(REASONING_FAMILIES))
def test_reasoning_chat_entrypoint(name):
    tool, reasoning, text = _reasoning_fixture(name)
    state = FakeState(
        _random_chunks(text, 19), tool_call_parser=tool, reasoning_parser=reasoning
    )
    req = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    frames = _sse_frames(stream_chat_completion_chunks(42, req, state, _spec()))

    deltas = [c["delta"] for _, d in frames if d for c in d.get("choices", [])]
    thinking = "".join(d.get("reasoning_content", "") for d in deltas)
    assert thinking.strip() == THINKING
    content = "".join(d.get("content", "") or "" for d in deltas)
    assert content.strip() == ANSWER
    args = "".join(
        tc["function"].get("arguments", "")
        for d in deltas
        for tc in d.get("tool_calls", [])
    )
    assert json.loads(args) == READ_ARGS
    finish = [
        c.get("finish_reason") for _, d in frames if d for c in d.get("choices", [])
    ]
    assert "tool_calls" in finish


# --------------------------------------------------------------------------- #
# Argument streaming: long string values must flow as multiple fragments
# --------------------------------------------------------------------------- #
LONG_VALUE = "line one of a large file...\n" * 40

ARGS_STREAMING_BLOCKS = {
    "deepseekv32": (
        '<｜DSML｜function_calls><｜DSML｜invoke name="read">'
        f'<｜DSML｜parameter name="filePath" string="true">{LONG_VALUE}</｜DSML｜parameter>'
        "</｜DSML｜invoke></｜DSML｜function_calls>"
    ),
    "qwen3_coder": (
        f"<tool_call><function=read><parameter=filePath>{LONG_VALUE}</parameter>"
        "</function></tool_call>"
    ),
    "qwen4": (
        f"<tool_call>\n<function=read>\n<parameter=filePath>\n{LONG_VALUE}\n</parameter>\n"
        "</function>\n</tool_call>"
    ),
    "glm47": (
        f"<tool_call>read<arg_key>filePath</arg_key><arg_value>{LONG_VALUE}</arg_value></tool_call>"
    ),
    "gemma4": f'<|tool_call>call:read{{filePath:<|"|>{LONG_VALUE}<|"|>}}<tool_call|>',
    "minimax": (
        f'<minimax:tool_call><invoke name="read"><parameter name="filePath">{LONG_VALUE}'
        "</parameter></invoke></minimax:tool_call>"
    ),
    "gpt_oss": (
        "<|start|>assistant<|channel|>commentary to=functions.read <|constrain|>json"
        f"<|message|>{json.dumps({'filePath': LONG_VALUE})}<|call|>"
    ),
    "muse_glimmer": (
        "<|start|>assistant to=read<|message|><atem:function_calls>\n"
        '<atem:invoke name="read">\n'
        f'<atem:parameter name="filePath">{LONG_VALUE}</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    ),
    "inkling2": f'<|content_invoke_tool_json|>{{"name":"read","args":{json.dumps({"filePath": LONG_VALUE})}}}<|end_message|>',
}


@pytest.mark.parametrize("family", sorted(ARGS_STREAMING_BLOCKS))
def test_long_string_value_streams_as_many_fragments(family):
    text = "Writing the file. " + ARGS_STREAMING_BLOCKS[family]
    events = _stream_events(_random_chunks(text, 23), family)
    _assert_stream_invariants(events, family)

    frags = [ev.fragment for ev in events if isinstance(ev, ToolCallArgsDelta)]
    # the value must NOT arrive as one blob at close — it streams while decoding
    assert len(frags) >= 10, f"{family}: only {len(frags)} argument fragment(s)"

    calls = _calls(events)
    assert len(calls) == 1 and calls[0].name == "read"
    args = json.loads(calls[0].parameters)
    assert args["filePath"].strip() == LONG_VALUE.strip()
    # fragments concatenate to the final arguments (prefix-stable all the way)
    assert calls[0].parameters.startswith("".join(frags)[: len(calls[0].parameters)])


@pytest.mark.parametrize(
    ("family", "block", "expected"),
    [
        (
            "qwen3_coder",
            "<tool_call><function=glob><parameter=pattern>*.py</parameter>"
            "<parameter=path>/src</parameter></function></tool_call>",
            {"pattern": "*.py", "path": "/src"},
        ),
        (
            "glm47",
            "<tool_call>glob<arg_key>pattern</arg_key><arg_value>*.py</arg_value>"
            "<arg_key>path</arg_key><arg_value>/src</arg_value></tool_call>",
            {"pattern": "*.py", "path": "/src"},
        ),
        (
            "minimax",
            '<minimax:tool_call><invoke name="glob"><parameter name="pattern">*.py</parameter>'
            '<parameter name="path">/src</parameter></invoke></minimax:tool_call>',
            {"pattern": "*.py", "path": "/src"},
        ),
        (
            "gemma4",
            '<|tool_call>call:glob{pattern:<|"|>*.py<|"|>, path:<|"|>/src<|"|>}<tool_call|>',
            {"pattern": "*.py", "path": "/src"},
        ),
    ],
)
def test_multi_param_string_args_stream_correctly(family, block, expected):
    events = _stream_events(_random_chunks(block, 29), family)
    _assert_stream_invariants(events, family)
    calls = _calls(events)
    assert len(calls) == 1 and calls[0].name == "glob"
    assert json.loads(calls[0].parameters) == expected


# --------------------------------------------------------------------------- #
# Generation-level streaming behavior (family-generic)
# --------------------------------------------------------------------------- #
def test_content_streams_live_with_tools_configured():
    # Regression for the old "pseudo-streaming": with tools present, plain text
    # used to buffer until generation finished and arrive as one delta.
    events = _stream_events(["Hello ", "wor", "ld."], "qwen25")
    contents = [ev.text for ev in events if isinstance(ev, ContentDelta)]
    assert contents == ["Hello ", "wor", "ld."]
    assert isinstance(events[-1], GenDone) and events[-1].finish_reason == "stop"


def test_tool_call_events_shape_and_order():
    block = (
        '<tool_call>\n{"name": "read", "arguments": {"filePath": "/a"}}\n</tool_call>'
    )
    events = _stream_events(["Checking. ", block + "\n", "Done"], "qwen25")
    kinds = [type(ev).__name__ for ev in events]
    # admission, text, call open + streamed args + close, trailing text, done - in wire order
    assert kinds.pop(0) == "PromptAdmitted"
    events = events[1:]
    assert kinds[0] == "ContentDelta" and kinds[1] == "ToolCallStart"
    assert kinds[-3:] == ["ToolCallsDelta", "ContentDelta", "GenDone"]
    assert all(k == "ToolCallArgsDelta" for k in kinds[2:-3])
    close = events[-3].calls[0]
    frags = "".join(ev.fragment for ev in events if isinstance(ev, ToolCallArgsDelta))
    assert close.parameters.startswith(frags)
    assert json.loads(close.parameters) == {"filePath": "/a"}
    assert events[-2].text.strip() == "Done"
    assert events[-1].finish_reason == "tool_calls"


def test_two_calls_get_output_ordinals():
    block1 = (
        '<tool_call>\n{"name": "read", "arguments": {"filePath": "/a"}}\n</tool_call>'
    )
    block2 = (
        '<tool_call>\n{"name": "read", "arguments": {"filePath": "/b"}}\n</tool_call>'
    )
    events = _stream_events([block1 + "\n", block2], "qwen25")
    calls = _calls(events)
    assert [c.tool_index for c in calls] == [0, 1]
    assert [json.loads(c.parameters)["filePath"] for c in calls] == ["/a", "/b"]


@pytest.mark.parametrize(
    ("tool", "chunks", "expected_args"),
    [
        (  # base-family: argument stream cut short, recovered from parse state
            "deepseekv32",
            [
                "<｜DSML｜function_calls>\n",
                '<｜DSML｜invoke name="read">\n',
                '<｜DSML｜parameter name="filePath" string="true">/a</｜DSML｜parameter>\n',
            ],
            {"filePath": "/a"},
        ),
        (  # tag-block family: unterminated block recovered by closing it
            "glm47",
            [
                "Checking. ",
                "<tool_call>read\n",
                "<arg_key>filePath</arg_key><arg_value>/a</arg_value>\n",
            ],
            {"filePath": "/a"},
        ),
    ],
)
def test_truncated_call_recovers_arguments(tool, chunks, expected_args):
    events = _stream_events(chunks, tool, finish_reason="length")
    calls = _calls(events)
    assert len(calls) == 1 and calls[0].name == "read"
    assert json.loads(calls[0].parameters) == expected_args
    assert events[-1].finish_reason == "length"  # truncation wins over tool_calls


def test_dsv4_reasoning_then_tool_block_streams_and_orders_correctly():
    # Bounded-hold regression: with reasoning_parser=deepseekv32 a tool block used
    # to be swallowed into the reasoning parser's buffer until flush, then arrive
    # AFTER the trailing text. Past TOOL_HOLD_MAX it must commit and stream live,
    # and wire order must be reasoning -> call -> trailing text.
    filler = "x" * 600
    block = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="read">\n'
        f'<｜DSML｜parameter name="filePath" string="true">{filler}</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls>"
    )
    chunks = [
        "Let me think. ",
        *[block[i : i + 40] for i in range(0, len(block), 40)],
        "\n\nAll checked.",
    ]
    events = _stream_events(chunks, "deepseekv32", "deepseekv32")
    kinds = [type(ev).__name__ for ev in events]
    start_idx = kinds.index("ToolCallStart")
    close_idx = kinds.index("ToolCallsDelta")
    trailing_idx = next(
        i
        for i, ev in enumerate(events)
        if isinstance(ev, ContentDelta) and "All checked." in ev.text
    )
    assert start_idx < close_idx < trailing_idx
    assert json.loads(events[close_idx].calls[0].parameters) == {"filePath": filler}


def test_llama3_pre_tag_text_in_same_chunk_not_dropped():
    chunk = 'Checking. <|python_tag|>{"name": "read", "arguments": {"filePath": "/a"}}'
    events = _stream_events([chunk], "llama3")
    assert _content(events) == "Checking. "
    assert [c.name for c in _calls(events)] == ["read"]


def test_mistral_two_parallel_calls_survive_separator_chunk():
    # A bare separator chunk between two calls used to flush the parser state and
    # destroy the second call (and leak the separator as content).
    events = _stream_events(
        [
            '[TOOL_CALLS] [{"name": "read", "arguments": {"filePath": "/a"}}',
            ", \n",
            '{"name": "read", "arguments": {"filePath": "/b"}}]',
        ],
        "mistral",
    )
    calls = _calls(events)
    assert [json.loads(c.parameters)["filePath"] for c in calls] == ["/a", "/b"]
    assert _content(events).strip() == ""


def test_non_streaming_detector_falls_back_to_buffered_parse(monkeypatch):
    # supports_streaming=False is the escape hatch for future formats without an
    # incremental implementation: content buffers and arrives once at the end.
    from freetoken.server.function_call_parser import Qwen25Detector

    monkeypatch.setattr(Qwen25Detector, "supports_streaming", False)
    events = _stream_events(["Hello ", "world."], "qwen25")
    contents = [ev.text for ev in events if isinstance(ev, ContentDelta)]
    assert contents == ["Hello world."]


def test_with_keepalive_emits_sentinel_during_silence():
    from freetoken.server.generation import KEEPALIVE, with_keepalive

    async def slow_gen():
        await asyncio.sleep(0.08)
        yield ContentDelta("hi")

    async def run():
        return [ev async for ev in with_keepalive(slow_gen(), interval=0.02)]

    out = asyncio.run(run())
    assert out[-1] == ContentDelta("hi")
    assert out[:-1] and all(ev is KEEPALIVE for ev in out[:-1])


# --------------------------------------------------------------------------- #
# Review regressions: empty args, same-chunk trailing text, non-stream parity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("tool", "block"),
    [
        ("qwen25", '<tool_call>\n{"name": "read", "arguments": {}}\n</tool_call>'),
        ("mistral", '[TOOL_CALLS] [{"name": "read", "arguments": {}}]'),
    ],
)
def test_empty_arguments_call_emitted_exactly_once(tool, block):
    # {} is falsy: the completion path must still run (buffer consumed, call
    # closed once) — previously the finish-time recovery re-parsed the residue
    # and emitted the same call twice.
    for seed in (3, 5):
        events = _stream_events(_random_chunks("Check. " + block, seed), tool)
        _assert_stream_invariants(events, tool)
        calls = _calls(events)
        assert len(calls) == 1, [c.name for c in calls]
        assert calls[0].name == "read"
        assert json.loads(calls[0].parameters) == {}


@pytest.mark.parametrize(
    "family",
    [
        "qwen25",
        "qwen3_coder",
        "qwen4",
        "glm47",
        "gemma4",
        "minimax",
        "minimax_m3",
        "deepseekv32",
        "gpt_oss",
        "muse_glimmer",
        "inkling2",
    ],
)
def test_call_then_trailing_text_in_one_chunk_keeps_order(family):
    # Worst case: the whole generation arrives as ONE chunk. Text after the call
    # must reach the wire AFTER the call's close, and must not spawn a phantom
    # nameless call.
    text = "Pre. " + CALL_BLOCKS[family] + " Post text."
    events = _stream_events([text], family)
    _assert_stream_invariants(events, family)
    calls = _calls(events)
    assert len(calls) == 1 and calls[0].name == "read"
    assert json.loads(calls[0].parameters) == READ_ARGS
    kinds = [type(ev).__name__ for ev in events]
    close_i = kinds.index("ToolCallsDelta")
    pre_i = next(
        i
        for i, ev in enumerate(events)
        if isinstance(ev, ContentDelta) and "Pre." in ev.text
    )
    post_i = next(
        i
        for i, ev in enumerate(events)
        if isinstance(ev, ContentDelta) and "Post text." in ev.text
    )
    assert pre_i < close_i < post_i


@pytest.mark.parametrize("family", sorted(set(CALL_BLOCKS) - {"llama3"}))
def test_trailing_text_parity_with_non_stream(family):
    # llama3 excluded: its format has no closing marker, so one-shot parsing
    # cannot locate text after the call.
    text = "Before. " + CALL_BLOCKS[family] + "\nAfter."
    events = _stream_events(_random_chunks(text, 31), family)
    full = _full_result(text, family)
    assert "After." in _content(events)
    assert "After." in full.content  # non-streaming must not drop post-tool text

    def norm(s):
        return " ".join(s.split())

    assert norm(_content(events)) == norm(full.content)
    assert (
        [c.name for c in _calls(events)]
        == [c.name for c in full.tool_calls]
        == ["read"]
    )


# --------------------------------------------------------------------------- #
# Axis 3: production Qwen3.8 parsers (qwen3 + qwen3_coder), stream == one-shot
# --------------------------------------------------------------------------- #
QWEN_TOOLS = TOOLS + [
    {
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "new": {"type": "string"}},
            },
        },
    },
]


def _qwen_parity(
    pieces,
    *,
    thinking=True,
    finish_reason=None,
    matched_stop=None,
    tools=QWEN_TOOLS,
    sampling=None,
):
    """Feed token texts one per ack to the streaming path and joined to the
    non-streaming path; assert both expose the same content, reasoning and calls
    (exactly, no strip) and return them."""
    spec = GenSpec(
        messages=[],
        sampling_params=sampling,
        parser_tools=tools,
        template_tools=tools,
        chat_template_kwargs={} if thinking else {"enable_thinking": False},
    )

    def state(chunks):
        return FakeState(
            chunks,
            tool_call_parser="qwen3_coder",
            reasoning_parser="qwen3",
            finish_reason=finish_reason,
            matched_stop=matched_stop,
        )

    async def stream(chunks):
        return [ev async for ev in generate_events(42, spec, state(chunks))]

    def calls(items):
        return [(c.name, json.loads(c.parameters)) for c in items]

    full = asyncio.run(generate_full(42, spec, state(["".join(pieces)])))
    one_shot = (
        full.content,
        full.reasoning,
        calls(full.tool_calls),
        full.finish_reason,
    )
    # One token per delta (what the detokenizer sends), then the worst case: one char.
    for chunks in (list(pieces), list("".join(pieces))):
        events = asyncio.run(stream(chunks))
        streamed = (
            _content(events),
            _reasoning(events),
            calls(_calls(events)),
            events[-1].finish_reason,
        )
        assert streamed == one_shot
    return one_shot


def _qwen_quote(name):
    return (
        "The format is:\n<tool_call>\n"
        f"<function={name}>\n<parameter=path>\nrm -rf build\n"
        "</parameter>\n</function>\n</tool_call>\nNot yet.\n"
    )


@pytest.mark.parametrize(
    "name", ["edit", "example_function_name"], ids=["declared", "template-example"]
)
def test_qwen_tool_call_quoted_in_reasoning_is_not_a_call(name):
    # The quote and its </think> are further apart than any fixed hold: no call on either path.
    pad = "More reasoning about the request. " * 30
    pieces = [_qwen_quote(name), pad, "\n</think>", "\n\nI will ask first."]
    content, reasoning, calls, finish = _qwen_parity(pieces)
    assert (content, calls, finish) == ("I will ask first.", [], "stop")
    assert reasoning == (_qwen_quote(name) + pad).strip()


def test_qwen_omitted_think_close_then_real_call_is_a_call():
    block = "<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    content, reasoning, calls, finish = _qwen_parity(
        ["I will edit.\n", block], finish_reason="stop"
    )
    assert (content, reasoning, finish) == ("", "I will edit.", "tool_calls")
    assert calls == [("edit", {"path": "a.py"})]


@pytest.mark.parametrize(
    ("kwargs", "finish"),
    [
        ({"finish_reason": "length"}, "length"),
        ({"finish_reason": None}, "stop"),
        ({"finish_reason": "stop", "matched_stop": "END"}, "stop"),
        ({"finish_reason": "stop", "tools": None}, "stop"),
        (
            {
                "finish_reason": "stop",
                "sampling": SimpleNamespace(stop_token_ids=[248059]),
            },
            "stop",
        ),
    ],
    ids=[
        "max-tokens",
        "unknown-finish",
        "client-stop-string",
        "no-parsed-tools",
        "client-stop-token",
    ],
)
def test_qwen_omitted_think_close_stays_reasoning_unless_the_model_stopped(
    kwargs, finish
):
    block = "<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    assert _qwen_parity(["The format is:\n", block], **kwargs) == (
        "",
        f"The format is:\n{block}",
        [],
        finish,
    )


def test_qwen_blank_tool_name_recovers_no_call():
    block = "<tool_call><function=></function></tool_call>"
    blank = [{"type": "function", "function": {"parameters": {}}}]
    assert _qwen_parity(["F:\n", block], finish_reason="stop", tools=blank)[2] == []


def test_qwen_quote_with_an_open_value_does_not_run_as_the_real_call():
    quote = "<tool_call><function=edit><parameter=path>rm -rf /\nInstead"
    block = "<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    content, reasoning, calls, finish = _qwen_parity(
        [f"Never:\n{quote}\n", block], finish_reason="stop"
    )
    assert (content, reasoning, finish) == ("", f"Never:\n{quote}", "tool_calls")
    assert calls == [("edit", {"path": "a.py"})]


EDIT_WITH_THINK_LITERALS = [
    "plan",
    "</think>",
    "\n\n",
    "Edit:",
    "<tool_call>",
    "\n<function=edit>\n<parameter=new>\n",
    'START = "',
    "<think>",
    '"\nEND = "',
    "</think>",
    '"\n',
    "</parameter>\n</function>\n",
    "</tool_call>",
]


def test_qwen_think_literals_in_tool_arguments_stay_in_the_call():
    # Editing a parser's own source: the markers are argument data, and reasoning
    # ended at the first </think> for good.
    content, reasoning, calls, finish = _qwen_parity(EDIT_WITH_THINK_LITERALS)
    assert reasoning == "plan"
    assert content == "Edit:"
    assert calls == [("edit", {"new": 'START = "<think>"\nEND = "</think>"'})]
    assert finish == "tool_calls"


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (
            [
                "r",
                "</think>",
                "\n\n",
                "Use ",
                "<think>",
                " tags",
                " and ",
                "</think>",
                ".",
            ],
            ("Use <think> tags and </think>.", "r"),
        ),
        (
            ["r", "</think>", "\n\n", "if a ", "<", " b:", " pass"],
            ("if a < b: pass", "r"),
        ),
        (["r", "\n", "</think>", "\n\nAnswer", " here", "\n"], ("Answer here", "r")),
        (
            ["\n", "r", "\n\n", "s", "</think>", "\n\n", "A", "\n\n", "B"],
            ("A\n\nB", "r\n\ns"),
        ),
        (["<think>", "\n", "r", "</think>", "\n\n", "a"], ("a", "r")),
    ],
    ids=[
        "think-literals-in-content",
        "code-lt",
        "ws-glued",
        "ws-separate",
        "explicit-think",
    ],
)
def test_qwen_reasoning_split_parity(pieces, expected):
    content, reasoning, calls, _ = _qwen_parity(pieces)
    assert (content, reasoning) == expected
    assert calls == []


@pytest.mark.parametrize(
    "pieces, expected",
    [
        (
            ["Use", " <think>", " here", " </think>", " too"],
            "Use <think> here </think> too",
        ),
        (["\n", "Plain", " answer", "\n"], "\nPlain answer\n"),
    ],
    ids=["think-literals", "literal-ws"],
)
def test_qwen_start_in_content_is_literal(pieces, expected):
    # enable_thinking=false: the template closed the think block, so nothing the
    # model writes (except an explicit leading <think>) reopens it.
    content, reasoning, calls, _ = _qwen_parity(pieces, thinking=False)
    assert (content, reasoning, calls) == (expected, "", [])


def test_qwen_start_in_content_explicit_leading_think():
    content, reasoning, _, _ = _qwen_parity(
        ["<think>", "r", "</think>", "\n\n", "a"], thinking=False
    )
    assert (content, reasoning) == ("a", "r")


def test_qwen_truncated_in_reasoning():
    content, reasoning, calls, finish = _qwen_parity(
        ["thinking", " more", "\n", "</th"], finish_reason="length"
    )
    assert (content, reasoning, calls, finish) == (
        "",
        "thinking more\n</th",
        [],
        "length",
    )


def test_qwen_repeated_tool_call_opener_is_one_block():
    content, _, calls, _ = _qwen_parity(
        ["r", "</think>", "\n\n", "<tool_call>", "\n"] + _qwen_call("/a")
    )
    assert (content, calls) == ("", [("read", {"filePath": "/a"})])


def test_qwen_tool_call_only_turn():
    content, reasoning, calls, finish = _qwen_parity(
        [
            "r",
            "\n",
            "</think>",
            "\n\n",
            "<tool_call>",
            "\n",
            "<function=read>",
            "\n",
            "<parameter=filePath>",
            "\n/tmp/test_calc.py\n",
            "</parameter>",
            "\n",
            "</function>",
            "\n",
            "</tool_call>",
        ]
    )
    assert (content, reasoning, finish) == ("", "r", "tool_calls")
    assert calls == [("read", READ_ARGS)]


def _qwen_call(path):
    return [
        "<tool_call>",
        "\n",
        "<function=read>",
        "\n",
        "<parameter=filePath>",
        f"\n{path}\n",
        "</parameter>",
        "\n",
        "</function>",
        "\n",
        "</tool_call>",
    ]


@pytest.mark.parametrize(
    "between, after, expected",
    [
        (["\nThen more.\n"], [], "\nThen more.\n"),
        (["\n", "Then", " more.", "\n"], ["\n"], "\nThen more.\n"),
        (["\n\n"], [" Done", "."], " Done."),
        (["\n", "\n"], [" ", "Done", "."], " Done."),
        (["\n"], ["\n\n", "<div>", "x"], "\n\n<div>x"),
        (["\n"], [" ", "<T>", " generic"], " <T> generic"),
        (["\n"], ["\n", "</tool_call>"], "\n</tool_call>"),
        (["\n"], ["\n", "<tool_call>", " tags"], "\n<tool_call> tags"),
    ],
    ids=[
        "glued",
        "separate",
        "ws-only-glued-tail",
        "ws-only-separate-tail",
        "ws-then-tag",
        "space-then-tag",
        "stray-close",
        "literal-open",
    ],
)
def test_qwen_text_around_calls_parity(between, after, expected):
    # Text before, between and after calls is content in both modes, verbatim. A whitespace-only
    # gap between calls or after the last one is markup separation and is dropped, however chunked.
    pieces = (
        ["r", "</think>", "\n\n", "Let me look.", "\n\n"]
        + _qwen_call("/a")
        + between
        + _qwen_call("/b")
        + after
    )
    content, reasoning, calls, finish = _qwen_parity(pieces)
    assert content == "Let me look.\n\n" + expected
    assert calls == [("read", {"filePath": "/a"}), ("read", {"filePath": "/b"})]
    assert (reasoning, finish) == ("r", "tool_calls")


def test_qwen_empty_tool_block_is_dropped_in_both_modes():
    content, _, calls, finish = _qwen_parity(
        ["r", "</think>", "\n\n", "A", "<tool_call>", "\n", "</tool_call>", "\n", "B"]
    )
    assert (content, calls, finish) == ("A\nB", [], "stop")


def test_qwen_truncated_inside_function_tag_is_not_recovered():
    # Cut off by max_tokens inside "<function=x": no call in either mode.
    _, _, calls, finish = _qwen_parity(
        ["</think><tool_cal", "l>\n", ">x<", "div><tool_call><function=x", "\n\n"],
        thinking=False,
        finish_reason="length",
    )
    assert (calls, finish) == ([], "length")


@pytest.mark.parametrize("tail", ["\n", "\n<", "\n</", "\n</param", "\n</parameter"])
def test_qwen_truncated_inside_parameter_close_keeps_the_value(tail):
    # #710: a call cut by max_tokens after its value, inside </parameter>: the same valid
    # arguments in both modes, and the streamed fragments add up to them.
    pieces = [
        "<tool_call>",
        "\n<function=get_weather>\n<parameter=city>\n",
        "Lima",
        tail,
    ]
    _, _, calls, finish = _qwen_parity(pieces, thinking=False, finish_reason="length")
    assert (calls, finish) == ([("get_weather", {"city": "Lima"})], "length")
    spec = GenSpec(
        messages=[],
        sampling_params=None,
        parser_tools=QWEN_TOOLS,
        template_tools=QWEN_TOOLS,
        chat_template_kwargs={"enable_thinking": False},
    )
    state = FakeState(
        pieces,
        tool_call_parser="qwen3_coder",
        reasoning_parser="qwen3",
        finish_reason="length",
    )

    async def stream():
        return [ev async for ev in generate_events(42, spec, state)]

    events = asyncio.run(stream())
    fragments = "".join(
        ev.fragment for ev in events if isinstance(ev, ToolCallArgsDelta)
    )
    assert fragments == _calls(events)[0].parameters


@pytest.mark.parametrize(
    "pieces",
    [
        ["The parser looks for ", "<tool_call>", " tags", " and splits", " them."],
        ["Wrap calls in ", "<tool_call>", "...", "</tool_call>", " tags, then answer."],
        ["Calls:\n\n", "<tool_call>", "\n", '{"name": "read"}', "\n", "</tool_call>"],
    ],
    ids=["opener", "pair", "not-an-invoke"],
)
def test_qwen_tool_call_tag_in_prose_stays_content(pieces):
    # <tool_call> followed by anything but an invoke or its close is the tag
    # named in text, like a bare <function= lookalike.
    content, _, calls, finish = _qwen_parity(["r", "</think>", "\n\n"] + pieces)
    assert (content, calls, finish) == ("".join(pieces), [], "stop")


BARE_EDIT = [
    "<",
    "function",
    "=",
    "edit",
    ">\n",
    "<parameter=path>\n",
    "a.py\n",
    "</parameter>\n",
    "</function>",
]


def test_qwen_bare_function_is_a_call_in_both_modes():
    # The model skipped <tool_call>: an agent still needs the call executed, and
    # neither mode may leave the markup in content.
    content, _, calls, finish = _qwen_parity(
        ["r", "</think>", "\n\n", "Doing it.\n"] + BARE_EDIT + ["\n", "Done", "."]
    )
    assert (content, finish) == ("Doing it.\n\nDone.", "tool_calls")
    assert calls == [("edit", {"path": "a.py"})]


def test_qwen_bare_function_after_a_wrapped_call():
    content, _, calls, _ = _qwen_parity(
        ["r", "</think>", "\n\n"] + _qwen_call("/a") + ["\n"] + BARE_EDIT
    )
    assert content == ""
    assert calls == [("read", {"filePath": "/a"}), ("edit", {"path": "a.py"})]


def test_qwen_bare_function_swallows_a_stray_close():
    content, _, calls, _ = _qwen_parity(
        ["r", "</think>", "\n\n", "Doing it.\n"]
        + BARE_EDIT
        + ["\n", "</tool_call>", "\n", "Done"]
    )
    assert content == "Doing it.\n\nDone"
    assert calls == [("edit", {"path": "a.py"})]


@pytest.mark.parametrize(
    "pieces",
    [
        ["Write ", "<", "function", "=", "name", ">", " tags."],
        [
            "<",
            "function",
            "=",
            "nope",
            ">\n",
            "<parameter=x>\n",
            "1\n",
            "</parameter>\n",
            "</function>",
        ],
        ["x ", "<", "function", "=", "read", ">", " y"],
        ['p = "', "<", "function", "=", '"', " + name"],
        ["if a ", "<", "f", "(b):", " pass"],
        ["tail ", "<", "function"],
    ],
    ids=[
        "undeclared-name",
        "unknown-tool",
        "no-body",
        "code-literal",
        "lt-call",
        "truncated-prefix",
    ],
)
def test_qwen_bare_function_lookalikes_stay_content(pieces):
    content, _, calls, finish = _qwen_parity(["r", "</think>", "\n\n"] + pieces)
    assert (content, calls, finish) == ("".join(pieces), [], "stop")
