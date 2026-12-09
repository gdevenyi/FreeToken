from __future__ import annotations

import json

import pytest
from freetoken.server.function_call_parser import (
    SUPPORTED_TOOL_CALL_PARSERS,
    FunctionCallParser,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]

OPENCODE_TOOLS = [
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
    {
        "type": "function",
        "function": {
            "name": "glob",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
            },
        },
    },
]


@pytest.mark.parametrize("parser_name", SUPPORTED_TOOL_CALL_PARSERS)
def test_supported_parser_names_instantiate(parser_name):
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream("plain text")

    assert result.normal_text == "plain text"
    assert result.calls == []


def test_mistral_parser_accepts_tool_calls_tag():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")

    result = parser.parse_non_stream(
        '[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Paris"}}]'
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize(
    ("parser_name", "text"),
    [
        (
            "mistral",
            '[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Paris"}}]',
        ),
        (
            "qwen25",
            '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
        ),
        (
            "llama3",
            '<|python_tag|>{"name":"get_weather","arguments":{"city":"Paris"}}',
        ),
    ],
)
def test_base_json_parsers_use_declared_tool_index(parser_name, text):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "other_tool",
                "parameters": {"type": "object"},
            },
        },
        TOOLS[0],
    ]
    parser = FunctionCallParser(tools, tool_call_parser=parser_name)

    result = parser.parse_non_stream(text)

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert result.calls[0].tool_index == 1


def test_base_json_parsers_forward_unknown_tools_by_default():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")

    result = parser.parse_non_stream(
        '[TOOL_CALLS] [{"name":"not_declared","arguments":{"city":"Paris"}}]'
    )

    assert len(result.calls) == 1
    assert result.calls[0].tool_index == -1
    assert result.calls[0].name == "not_declared"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
    ],
)
def test_parser_accepts_common_tagged_tool_call_shapes(text):
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")

    result = parser.parse_non_stream(text)

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


def test_gemma4_parser_accepts_compact_tool_call_shape():
    parser = FunctionCallParser(TOOLS, tool_call_parser="gemma4")

    result = parser.parse_non_stream(
        '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
    )

    assert len(result.calls) == 1
    assert result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


def test_gemma4_parser_accepts_namespaced_tool_name():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "superpowers:using_superpowers",
                "parameters": {"type": "object"},
            },
        }
    ]
    parser = FunctionCallParser(tools, tool_call_parser="gemma4")

    result = parser.parse_non_stream(
        "<|tool_call>call:superpowers:using_superpowers{}<tool_call|>"
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "superpowers:using_superpowers"
    assert json.loads(result.calls[0].parameters) == {}


def test_gemma4_parser_forwards_namespaced_skill_without_declared_tool():
    parser = FunctionCallParser(TOOLS, tool_call_parser="gemma4")

    result = parser.parse_non_stream(
        "<|tool_call>call:superpowers:using_superpowers{}<tool_call|>"
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "superpowers:using_superpowers"
    assert json.loads(result.calls[0].parameters) == {}


def test_gpt_oss_parser_accepts_namespaced_tool_name():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "superpowers:using_superpowers",
                "parameters": {"type": "object"},
            },
        }
    ]
    parser = FunctionCallParser(tools, tool_call_parser="gpt_oss")

    result = parser.parse_non_stream(
        "<|start|>assistant<|channel|>commentary "
        "to=functions.superpowers:using_superpowers <|constrain|>json<|message|>{}<|end|>"
    )

    assert result.normal_text == ""
    assert len(result.calls) == 1
    assert result.calls[0].name == "superpowers:using_superpowers"
    assert json.loads(result.calls[0].parameters) == {}


@pytest.mark.parametrize(
    ("parser_name", "text", "expected_name", "expected_args"),
    [
        (
            "qwen3_coder",
            "<tool_call><function=read><parameter=filePath>/tmp/test_calc.py</parameter></function></tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "glm47",
            "<tool_call>read<arg_key>filePath</arg_key><arg_value>/tmp/test_calc.py</arg_value></tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "minimax",
            '<minimax:tool_call><invoke name="read"><parameter name="filePath">'
            "/tmp/test_calc.py</parameter></invoke></minimax:tool_call>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "gpt_oss",
            "<|channel|>analysis<|message|>Need files.<|end|><|start|>assistant"
            "<|channel|>commentary to=functions.glob <|constrain|>json<|message|>"
            '{"pattern":"**/*.py","path":"/tmp/ws"}',
            "glob",
            {"pattern": "**/*.py", "path": "/tmp/ws"},
        ),
        (
            "deepseekv32",
            '<｜DSML｜function_calls><｜DSML｜invoke name="read">'
            '<｜DSML｜parameter name="filePath" string="true">/tmp/test_calc.py</｜DSML｜parameter>'
            "</｜DSML｜invoke></｜DSML｜function_calls>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
        (
            "deepseekv32",
            '<｜DSML｜tool_calls><｜DSML｜invoke name="read">'
            '<｜DSML｜parameter name="filePath">/tmp/test_calc.py</｜DSML｜parameter>'
            "</｜DSML｜invoke></｜DSML｜tool_calls>",
            "read",
            {"filePath": "/tmp/test_calc.py"},
        ),
    ],
)
def test_parser_accepts_family_specific_tool_call_shapes(
    parser_name, text, expected_name, expected_args
):
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream(text)

    assert result.normal_text in ("", "Need files.")
    assert len(result.calls) == 1
    assert result.calls[0].name == expected_name
    assert json.loads(result.calls[0].parameters) == expected_args


@pytest.mark.parametrize("parser_name", SUPPORTED_TOOL_CALL_PARSERS)
@pytest.mark.parametrize(
    "param_schema",
    [
        pytest.param(None, id="undeclared"),
        pytest.param({"type": "number"}, id="number"),
        pytest.param({"type": "array"}, id="array"),
        pytest.param({"type": "object"}, id="object"),
        pytest.param(
            {"anyOf": [{"type": "number"}, {"type": "string"}]}, id="number-or-string"
        ),
    ],
)
@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e9999"])
@pytest.mark.parametrize("streaming", [False, True])
def test_non_finite_argument_text_stays_a_string(
    parser_name, param_schema, raw, streaming
):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"x": param_schema} if param_schema else {},
                },
            },
        }
    ]
    blocks = {
        "glm47": "<tool_call>get_weather<arg_key>x</arg_key><arg_value>VALUE</arg_value></tool_call>",
        "qwen3_coder": "<tool_call><function=get_weather><parameter=x>VALUE</parameter></function></tool_call>",
        "qwen4": "<tool_call><function=get_weather><parameter=x>VALUE</parameter></function></tool_call>",
        "minimax": (
            '<minimax:tool_call><invoke name="get_weather"><parameter name="x">'
            "VALUE</parameter></invoke></minimax:tool_call>"
        ),
        "minimax_m3": (
            ']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="get_weather">'
            "]<]minimax[>[<x>VALUE]<]minimax[>[</x>"
            "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>"
        ),
        "deepseekv32": (
            '<｜DSML｜function_calls><｜DSML｜invoke name="get_weather">'
            '<｜DSML｜parameter name="x" string="false">VALUE</｜DSML｜parameter>'
            "</｜DSML｜invoke></｜DSML｜function_calls>"
        ),
        "deepseekv41": (
            '<｜DSML｜ calls><｜DSML｜ invoke name="get_weather">'
            '<｜DSML｜ parameter name="x" string="false">VALUE</｜DSML｜ parameter>'
            "</｜DSML｜ invoke></｜DSML｜ calls>"
        ),
        "gemma4": "<|tool_call>call:get_weather{x:VALUE}<tool_call|>",
        "muse_glimmer": (
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>"
            '<atem:invoke name="get_weather"><atem:parameter name="x">VALUE</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        ),
    }
    json_call = json.dumps({"name": "get_weather", "arguments": {"x": raw}})
    blocks.update(
        {
            "qwen25": "<tool_call>" + json_call + "</tool_call>",
            "qwen": "<tool_call>" + json_call + "</tool_call>",
            "ricursive": "<tool_call>" + json_call + "</tool_call>",
            "mistral": "[TOOL_CALLS] [" + json_call + "]",
            "llama3": "<|python_tag|>" + json_call,
            "gpt_oss": (
                "<|start|>assistant<|channel|>commentary to=functions.get_weather "
                "<|constrain|>json<|message|>" + json.dumps({"x": raw}) + "<|end|>"
            ),
            "inkling2": (
                "<|content_invoke_tool_json|>"
                + json.dumps({"name": "get_weather", "args": {"x": raw}})
                + "<|end_message|>"
            ),
        }
    )
    blocks["gpt-oss"] = blocks["gpt_oss"]
    text = blocks[parser_name].replace("VALUE", raw)
    parser = FunctionCallParser(tools, tool_call_parser=parser_name)

    if streaming:
        _, calls = _feed(parser, [text[i : i + 3] for i in range(0, len(text), 3)])
        assert parser.finish_stream() == ""
        assert [call.name for call in calls if call.name] == ["get_weather"]
        arguments = "".join(call.parameters for call in calls)
    else:
        result = parser.parse_non_stream(text)
        assert result.normal_text == ""
        assert [call.name for call in result.calls] == ["get_weather"]
        arguments = result.calls[0].parameters

    decoded = json.loads(arguments, parse_constant=pytest.fail)
    assert json.loads(json.dumps(decoded, allow_nan=False)) == {"x": raw}


@pytest.mark.parametrize(
    ("param_type", "raw"),
    [
        ("array", "[1e9999]"),
        ("object", '{"nested": [NaN]}'),
        ("object", "{'nested': [1e9999]}"),
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
def test_non_finite_container_argument_stays_text(param_type, raw, streaming):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": param_type}},
                },
            },
        }
    ]
    parser = FunctionCallParser(tools, tool_call_parser="qwen3_coder")
    text = f"<tool_call><function=get_weather><parameter=x>{raw}</parameter></function></tool_call>"

    if streaming:
        _, calls = _feed(parser, list(text))
        assert parser.finish_stream() == ""
        assert [call.name for call in calls if call.name] == ["get_weather"]
        arguments = "".join(call.parameters for call in calls)
    else:
        result = parser.parse_non_stream(text)
        assert len(result.calls) == 1
        arguments = result.calls[0].parameters

    assert json.loads(arguments, parse_constant=pytest.fail) == {"x": raw}


@pytest.mark.parametrize(
    ("parser_name", "template"),
    [
        (
            "qwen25",
            '<tool_call>{"name":"get_weather","arguments":{"x":VALUE}}</tool_call>',
        ),
        ("mistral", '[TOOL_CALLS] [{"name":"get_weather","arguments":{"x":VALUE}}]'),
        ("llama3", '<|python_tag|>{"name":"get_weather","arguments":{"x":VALUE}}'),
        (
            "gpt_oss",
            '<|channel|>commentary to=functions.get_weather<|message|>{"x":VALUE}<|end|>',
        ),
    ],
)
@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_non_finite_json_call_is_not_serialized(parser_name, template, raw, caplog):
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)

    result = parser.parse_non_stream(template.replace("VALUE", raw))

    assert result.calls == []
    assert "function.arguments" in caplog.text
    assert "non-finite" in caplog.text


@pytest.mark.parametrize("parser_name", ["qwen25", "mistral", "llama3"])
@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e9999"])
@pytest.mark.parametrize("split_argument", [False, True])
def test_non_finite_json_stream_keeps_following_valid_call(
    parser_name, raw, split_argument, caplog
):
    bad = '{"name":"get_weather","arguments":{"x":' + raw + "}}"
    good = '{"name":"get_weather","arguments":{"city":"Paris"}}'
    text = {
        "qwen25": f"<tool_call>{bad}</tool_call><tool_call>{good}</tool_call>",
        "mistral": f"[TOOL_CALLS] [{bad}, {good}]",
        "llama3": f"<|python_tag|>{bad};{good}",
    }[parser_name]
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)

    split = text.index(raw)
    chunks = [text[:split], text[split:]] if split_argument else [text]
    _, calls = _feed(parser, chunks)

    arguments = {}
    for call in calls:
        arguments[call.tool_index] = (
            arguments.get(call.tool_index, "") + call.parameters
        )
    assert json.loads(arguments[max(arguments)], parse_constant=pytest.fail) == {
        "city": "Paris"
    }
    assert all(
        "NaN" not in value and "Infinity" not in value for value in arguments.values()
    )
    assert parser.finish_stream() == ""
    assert "function.arguments" in caplog.text


def test_qwen4_opens_a_call_only_on_tool_call():
    text = "<function=read>\n<parameter=filePath>\n/a\n</parameter>\n</function>\n"
    result = FunctionCallParser(
        OPENCODE_TOOLS, tool_call_parser="qwen4"
    ).parse_non_stream(text)
    assert result.calls == []
    _, calls = _feed(
        FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen4"), list(text)
    )
    assert calls == []


# --------------------------------------------------------------------------- #
# Streaming incremental parsing (parse_stream_chunk)
# --------------------------------------------------------------------------- #
def _feed(parser, chunks):
    """Feed chunks through the streaming parser; return (per-chunk normal texts, calls)."""
    texts, calls = [], []
    for chunk in chunks:
        normal, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(normal)
        calls.extend(chunk_calls)
    return texts, calls


@pytest.mark.parametrize(
    "parser_name",
    ["qwen25", "glm47", "gemma4", "minimax", "deepseekv32", "qwen3_coder"],
)
def test_streaming_plain_text_releases_per_chunk(parser_name):
    # A pure-text response must stream out chunk by chunk, not buffer to the end.
    parser = FunctionCallParser(TOOLS, tool_call_parser=parser_name)
    texts, calls = _feed(parser, ["Hello ", "world."])
    assert texts == ["Hello ", "world."]
    assert calls == []
    assert parser.finish_stream() == ""


def test_streaming_partial_tag_holdback_then_release():
    # Text held back as a suspected tag prefix must be released once disambiguated.
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")
    texts, _ = _feed(parser, ["Hi <", "there"])
    assert "".join(texts) + parser.finish_stream() == "Hi <there"


def test_dsv32_streaming_partial_prefix_not_dropped():
    # Regression: the non-tool branch used to clear the whole buffer but return only
    # the newest chunk, dropping text held back as a suspected partial bot_token.
    parser = FunctionCallParser(TOOLS, tool_call_parser="deepseekv32")
    texts, calls = _feed(parser, ["a<", "b"])
    assert "".join(texts) + parser.finish_stream() == "a<b"
    assert calls == []


def test_streaming_finish_stream_releases_held_tail():
    parser = FunctionCallParser(TOOLS, tool_call_parser="qwen25")
    texts, calls = _feed(parser, ["text <tool"])
    assert calls == []
    assert "".join(texts) + parser.finish_stream() == "text <tool"


def test_dsv32_streaming_multi_param_args_prefix_stable():
    # The DSML streaming state machine emits prefix-stable fragments (vLLM-style):
    # '{"key":"' at parameter open, escaped value chars, '"' at close, '}' at
    # invoke close — concatenation IS the final arguments JSON.
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv32")
    assert parser.args_fragments_prefix_stable() is True
    block = (
        "<｜DSML｜function_calls>\n"
        '<｜DSML｜invoke name="glob">\n'
        '<｜DSML｜parameter name="pattern" string="true">*.py</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="path" string="true">/src</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n"
        "</｜DSML｜function_calls>"
    )
    chunks = [block[i : i + 7] for i in range(0, len(block), 7)]
    _, calls = _feed(parser, chunks)
    named = [c for c in calls if c.name]
    assert len(named) == 1 and named[0].name == "glob"
    joined = "".join(c.parameters for c in calls if c.name is None)
    assert json.loads(joined) == {"pattern": "*.py", "path": "/src"}
    # multiple argument fragments streamed mid-call, not one blob at close
    assert sum(1 for c in calls if c.name is None) >= 4
    # detector parse state agrees (used as the truncation fallback)
    assert json.loads(parser.unstreamed_arguments(named[0].tool_index)) == {
        "pattern": "*.py",
        "path": "/src",
    }


V41_BLOCK = (
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="glob">\n'
    '<｜DSML｜ parameter name="pattern" string="true">*.py</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="path" string="true">/src</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)


def test_dsv41_dsml_tags_lead_with_a_space():
    """DeepSeek-V4.1 leads every DSML tag name with a space (its encoder's ``<｜DSML｜ calls>``):
    the V3.2 detector sees no tool call there, the V4.1 one parses it whole and streamed."""
    text = "Let me look.\n\n" + V41_BLOCK
    assert not FunctionCallParser(
        OPENCODE_TOOLS, tool_call_parser="deepseekv32"
    ).has_tool_call(text)
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv41")
    assert parser.has_tool_call(text)
    result = parser.parse_non_stream(text)
    assert result.normal_text == "Let me look."
    assert [(c.name, json.loads(c.parameters)) for c in result.calls] == [
        ("glob", {"pattern": "*.py", "path": "/src"})
    ]

    streamed = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="deepseekv41")
    texts, calls = _feed(streamed, [text[i : i + 5] for i in range(0, len(text), 5)])
    assert "".join(texts).strip() + streamed.finish_stream() == "Let me look."
    assert [c.name for c in calls if c.name] == ["glob"]
    assert json.loads("".join(c.parameters for c in calls if c.name is None)) == {
        "pattern": "*.py",
        "path": "/src",
    }


def _qwen3_coder_read(path):
    return (
        "<tool_call>\n<function=read>\n<parameter=filePath>\n"
        f"{path}\n</parameter>\n</function>\n</tool_call>"
    )


def test_qwen3_coder_one_shot_keeps_text_between_calls():
    text = (
        "Hi"
        + _qwen3_coder_read("/a")
        + "\nThen more.\n"
        + _qwen3_coder_read("/b")
        + "\n"
    )
    result = FunctionCallParser(
        OPENCODE_TOOLS, tool_call_parser="qwen3_coder"
    ).parse_non_stream(text)
    assert result.normal_text == "Hi\nThen more.\n"
    assert [json.loads(c.parameters) for c in result.calls] == [
        {"filePath": "/a"},
        {"filePath": "/b"},
    ]

    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen3_coder")
    texts, calls = _feed(parser, text)
    assert "".join(texts) + parser.finish_stream() == result.normal_text
    assert [c.name for c in calls if c.name] == ["read", "read"]


def test_qwen3_coder_unclosed_function_tag_is_not_a_call():
    # The name stops at the next tag: never "x\n\n</tool_call" from a cut-off opener.
    text = "<tool_call>\n<function=x\n\n</tool_call>"
    result = FunctionCallParser(
        OPENCODE_TOOLS, tool_call_parser="qwen3_coder"
    ).parse_non_stream(text)
    assert result.calls == []
    parser = FunctionCallParser(OPENCODE_TOOLS, tool_call_parser="qwen3_coder")
    _, calls = _feed(parser, text[: -len("</tool_call>")])
    assert calls == [] and parser.recover_truncated_call() == []


_CUT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "w",
            "parameters": {"type": "object", "properties": {"c": {"type": "string"}}},
        },
    }
]
_CUT_CALL = "<tool_call>\n<function=w>\n<parameter=c>\nLima\n</parameter>\n</function>\n</tool_call>"


def _cut_both_ways(text):
    one_shot = FunctionCallParser(
        _CUT_TOOLS, tool_call_parser="qwen3_coder"
    ).parse_non_stream(text)
    parser = FunctionCallParser(_CUT_TOOLS, tool_call_parser="qwen3_coder")
    texts, calls = _feed(parser, list(text))
    calls += parser.finalize_stream()
    streamed = "".join(c.parameters for c in calls if c.name is None)
    texts.append(parser.finish_stream())
    return one_shot, streamed, "".join(texts)


@pytest.mark.parametrize("cut", range(len("Lima"), len("Lima\n</parameter>")))
def test_qwen3_coder_call_cut_inside_the_parameter_close_keeps_its_value(cut):
    # #710: max_tokens ends the call between the value and the ">" of </parameter>. Both modes
    # must close the arguments as the same valid JSON, value kept and no markup in it or the content.
    start = _CUT_CALL.index("Lima")
    one_shot, streamed, content = _cut_both_ways(_CUT_CALL[: start + cut])
    assert [c.name for c in one_shot.calls] == ["w"]
    assert json.loads(streamed) == {"c": "Lima"}
    assert one_shot.calls[0].parameters == streamed
    assert one_shot.normal_text == content == ""


@pytest.mark.parametrize("cut", range(1, len("Lima")))
def test_qwen3_coder_call_cut_inside_a_string_value_closes_it(cut):
    # The streamed fragments already showed the partial value: one-shot agrees.
    start = _CUT_CALL.index("Lima")
    one_shot, streamed, _ = _cut_both_ways(_CUT_CALL[: start + cut])
    assert json.loads(streamed) == {"c": "Lima"[:cut]}
    assert one_shot.calls[0].parameters == streamed


def test_streaming_support_flags():
    # Every registered detector is incremental-safe (buffered fallback remains as
    # the escape hatch for future formats, exercised via monkeypatch in
    # test_streaming_model_matrix.py::test_non_streaming_detector_falls_back_to_buffered_parse).
    for name in SUPPORTED_TOOL_CALL_PARSERS:
        assert (
            FunctionCallParser(TOOLS, tool_call_parser=name).supports_streaming()
            is True
        )


# One class per concrete detector makes format coverage visible in pytest output.
# A shared contract avoids accidentally giving a newly added format weaker checks.
class _DetectorContract:
    parser_name: str
    block: str
    truncate_before: str
    buffered_recovery = False

    def parser(self):
        return FunctionCallParser(OPENCODE_TOOLS, self.parser_name)

    def test_complete_call(self):
        result = self.parser().parse_non_stream(self.block)
        assert result.normal_text == ""
        assert len(result.calls) == 1
        assert result.calls[0].name == "read"
        assert json.loads(result.calls[0].parameters) == {
            "filePath": "/tmp/test_calc.py"
        }

    def test_every_character_boundary(self):
        parser = self.parser()
        texts, calls = _feed(parser, self.block)
        assert "".join(texts) + parser.finish_stream() == ""
        assert [call.name for call in calls if call.name] == ["read"]
        assert json.loads("".join(call.parameters for call in calls)) == {
            "filePath": "/tmp/test_calc.py"
        }
        # A completed call must never be duplicated by the end-of-stream recovery.
        assert parser.recover_truncated_call() == []

    def test_truncated_mid_call_recovery(self):
        parser = self.parser()
        cut = self.block.rindex(self.truncate_before)
        texts, calls = _feed(parser, self.block[:cut])
        recovered = parser.recover_truncated_call()
        assert bool(recovered) is self.buffered_recovery
        # Incremental detectors have emitted the call identity, so recovery MUST NOT invent a
        # duplicate (generation.py uses their ledger); buffered M3 recovers from the retained markup.
        all_calls = calls + recovered
        assert [call.name for call in all_calls if call.name] == ["read"]
        arguments = "".join(call.parameters for call in all_calls)
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = json.loads(parser.unstreamed_arguments(0))
        assert parsed == {"filePath": "/tmp/test_calc.py"}
        assert parser.recover_truncated_call() == []
        assert "".join(texts) + parser.finish_stream() == ""


class TestQwen25Detector(_DetectorContract):
    parser_name = "qwen25"
    block = '<tool_call>{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}</tool_call>'
    truncate_before = "</tool_call>"


class TestMistralDetector(_DetectorContract):
    parser_name = "mistral"
    block = '[TOOL_CALLS] [{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}]'
    truncate_before = "}]"


class TestLlama32Detector(_DetectorContract):
    parser_name = "llama3"
    block = (
        '<|python_tag|>{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}'
    )
    truncate_before = "}"


class TestGlm47Detector(_DetectorContract):
    parser_name = "glm47"
    block = "<tool_call>read<arg_key>filePath</arg_key><arg_value>/tmp/test_calc.py</arg_value></tool_call>"
    truncate_before = "</tool_call>"


class TestDeepSeekV32Detector(_DetectorContract):
    parser_name = "deepseekv32"
    block = '<｜DSML｜function_calls><｜DSML｜invoke name="read"><｜DSML｜parameter name="filePath" string="true">/tmp/test_calc.py</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>'
    truncate_before = "</｜DSML｜invoke>"


class TestDeepSeekV41Detector(_DetectorContract):
    parser_name = "deepseekv41"
    block = '<｜DSML｜ calls><｜DSML｜ invoke name="read"><｜DSML｜ parameter name="filePath" string="true">/tmp/test_calc.py</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>'
    truncate_before = "</｜DSML｜ invoke>"


class TestQwen3CoderDetector(_DetectorContract):
    parser_name = "qwen3_coder"
    block = "<tool_call><function=read><parameter=filePath>/tmp/test_calc.py</parameter></function></tool_call>"
    truncate_before = "</function>"


class TestQwen4Detector(_DetectorContract):
    parser_name = "qwen4"
    block = "<tool_call>\n<function=read>\n<parameter=filePath>\n/tmp/test_calc.py\n</parameter>\n</function>\n</tool_call>"
    truncate_before = "</function>"


class TestGemma4Detector(_DetectorContract):
    parser_name = "gemma4"
    block = '<|tool_call>call:read{filePath:<|"|>/tmp/test_calc.py<|"|>}<tool_call|>'
    truncate_before = "<tool_call|>"


class TestMiniMaxDetector(_DetectorContract):
    parser_name = "minimax"
    block = '<minimax:tool_call><invoke name="read"><parameter name="filePath">/tmp/test_calc.py</parameter></invoke></minimax:tool_call>'
    truncate_before = "</invoke>"


class TestMiniMaxM3Detector(_DetectorContract):
    parser_name = "minimax_m3"
    block = ']<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name="read">]<]minimax[>[<filePath>/tmp/test_calc.py]<]minimax[>[</filePath>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>'
    truncate_before = "]<]minimax[>[</invoke>"
    buffered_recovery = True


class TestGptOssDetector(_DetectorContract):
    parser_name = "gpt_oss"
    block = '<|start|>assistant<|channel|>commentary to=functions.read <|constrain|>json<|message|>{"filePath": "/tmp/test_calc.py"}<|end|>'
    truncate_before = "<|end|>"


class TestMuseGlimmerDetector(_DetectorContract):
    parser_name = "muse_glimmer"
    block = '<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="filePath">/tmp/test_calc.py</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
    truncate_before = "</atem:invoke>"


class TestRippleDetector(_DetectorContract):
    parser_name = "ricursive"
    block = '<tool_call>{"name": "read", "arguments": {"filePath": "/tmp/test_calc.py"}}</tool_call>'
    truncate_before = "</tool_call>"


class TestInkling2Detector(_DetectorContract):
    parser_name = "inkling2"
    block = '<|content_invoke_tool_json|>{"name":"read","args":{"filePath":"/tmp/test_calc.py"}}<|end_message|>'
    truncate_before = "<|end_message|>"


def test_contract_classes_cover_every_concrete_detector():
    from freetoken.server.function_call_parser import BaseFormatDetector

    covered = {
        type(cls().parser().detector) for cls in _DetectorContract.__subclasses__()
    }
    concrete, todo = set(), list(BaseFormatDetector.__subclasses__())
    while (
        todo
    ):  # a detector may extend another (DeepSeekV41Detector < DeepSeekV32Detector)
        cls = todo.pop()
        concrete.add(cls)
        todo.extend(cls.__subclasses__())
    assert covered == concrete
    assert covered == set(FunctionCallParser.ToolCallParserEnum.values())
