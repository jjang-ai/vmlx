# SPDX-License-Identifier: Apache-2.0
"""Regression tests for MiniMax-M3 native XML tool parsing."""

import json

import pytest

from vmlx_engine.tool_parsers.minimax_m3_tool_parser import (
    NS_TOKEN,
    MiniMaxM3ToolParser,
)


def test_terminally_truncated_namespace_before_tool_call_is_not_visible_content():
    """The observed one-character namespace truncation is control markup."""
    raw = (
        f"{NS_TOKEN[:-1]}<tool_call>\n"
        f'{NS_TOKEN}<invoke name="file_info">\n'
        f"{NS_TOKEN}<path>panel/package.json{NS_TOKEN}</path>\n"
        f"{NS_TOKEN}</invoke>\n"
        "</tool_call>"
    )

    result = MiniMaxM3ToolParser().extract_tool_calls(raw)

    assert result.tools_called is True
    assert result.content is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "file_info"
    assert json.loads(result.tool_calls[0]["arguments"]) == {
        "path": "panel/package.json"
    }


def test_namespace_cleanup_does_not_rewrite_normal_minimax_prose():
    text = "MiniMax remains visible, as does plain minimax prose."

    result = MiniMaxM3ToolParser().extract_tool_calls(text)

    assert result.tools_called is False
    assert result.content == text


def test_malformed_native_call_keeps_only_preceding_prose():
    raw = (
        'Checking now.\n]<]minimax[>[<tool_call>name="run_command">\n'
        '<parameter name="command">python3 -c "print(866525 % 97)"</parameter>\n'
        '</invoke>\n{"status": "success", "output": "24"}'
    )
    result = MiniMaxM3ToolParser().extract_tool_calls(raw)
    assert not result.tools_called
    assert result.tool_calls == []
    assert result.content == "Checking now."


def test_complete_native_call_stops_before_fabricated_result():
    parser = MiniMaxM3ToolParser()
    raw = ('Checking now.\n<tool_call><invoke name="run_command">'
           '<command>echo alpha</command></invoke></tool_call>')
    tail = '\nThe command returned alpha.'
    assert parser.STREAM_STOPS_AFTER_COMPLETE_CALL
    assert parser.stream_tool_calls_complete(raw + tail)
    assert parser.stream_tool_call_stop_truncate(raw + tail) == raw


def test_open_sibling_native_call_is_not_a_completed_turn():
    parser = MiniMaxM3ToolParser()
    raw = ('<tool_call><invoke name="run_command"><command>echo alpha</command>'
           '</invoke></tool_call><tool_call><invoke name="run_command">')
    assert not parser.stream_tool_calls_complete(raw)


def test_complete_call_extracts_only_prose_before_control_handoff():
    raw = ('Checking now.\n<tool_call><invoke name="run_command">'
           '<command>echo alpha</command></invoke></tool_call>'
           '\nThe command returned alpha.')
    result = MiniMaxM3ToolParser().extract_tool_calls(raw)
    assert result.tools_called
    assert result.content == "Checking now."


def test_native_stop_requires_advertised_schema_valid_call():
    parser = MiniMaxM3ToolParser()
    parser._stream_stop_request = {"tools": [{"type": "function", "function": {
        "name": "run_command", "parameters": {"type": "object",
        "properties": {"command": {"type": "string", "minLength": 3}},
        "required": ["command"]}
    }}]}
    raw = '<tool_call><invoke name="run_command"><command>echo alpha</command></invoke></tool_call>'
    assert parser.stream_tool_calls_complete(raw)
    assert not parser.stream_tool_calls_complete(raw.replace('run_command', 'not_offered'))
    assert not parser.stream_tool_calls_complete(raw.replace('echo alpha', '42'))
    assert not parser.stream_tool_calls_complete(raw + '<tool_ca')
    assert not parser.stream_tool_calls_complete(raw + NS_TOKEN[:5])


@pytest.mark.parametrize("responses_schema", [False, True])
@pytest.mark.parametrize(
    "body",
    ["  before <ul><li>甲</li><li>乙</li></ul> after\n", "42", "true", '{"x": 1}', ""],
)
def test_native_xml_preserves_declared_string_values(body, responses_schema):
    function = {
        "name": "write",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"$ref": "#/$defs/literal"},
                "counts": {"type": "array", "items": {"type": "integer"}},
            },
            "$defs": {"literal": {"type": ["string", "null"]}},
            "required": ["content", "counts"],
        },
    }
    tool = {"type": "function"}
    tool.update(function if responses_schema else {"function": function})
    request = {"tools": [tool]}
    raw = (
        f'<tool_call><invoke name="write"><content>{body}</content>'
        "<counts><item>1</item><item>2</item></counts></invoke></tool_call>"
    )

    parser = MiniMaxM3ToolParser()
    result = parser.extract_tool_calls(raw, request)
    assert result.tools_called
    assert json.loads(result.tool_calls[0]["arguments"]) == {
        "content": body,
        "counts": [1, 2],
    }
    parser._stream_stop_request = request
    assert parser.stream_tool_calls_complete(raw)


def test_native_stop_preserves_multiple_complete_calls():
    first = '<tool_call><invoke name="one"></invoke></tool_call>'
    second = '<tool_call><invoke name="two"></invoke></tool_call>'
    parser = MiniMaxM3ToolParser()
    assert parser.stream_tool_calls_complete(first + second)
    assert parser.stream_tool_call_stop_truncate(first + second + 'done') == first + second


def _strict_json_loads(raw: str):
    def _reject(constant: str):
        raise AssertionError(f"Non-finite JSON constant emitted: {constant}")

    return json.loads(raw, parse_constant=_reject)


def _stream_content(parser: MiniMaxM3ToolParser, chunks: list[str]) -> str:
    acc = ""
    parts: list[str] = []
    for chunk in chunks:
        prev = acc
        acc += chunk
        delta = parser.extract_tool_calls_streaming(prev, acc, chunk)
        if delta and delta.get("content"):
            parts.append(delta["content"])
    return "".join(parts)


def test_embedded_tool_call_and_think_tags_in_parameter_survive_and_stop_accurately():
    """Embedded control/think tags inside a parameter must neither truncate extraction
    nor break streaming early-stop."""
    request = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            }
        ]
    }
    payload = (
        "<mm:think>keep this</mm:think>\n"
        "closing </mm:think> and <think>fallback</think>\n"
        'raw = \'<tool_call><invoke name="run_command">'
        "<command>echo hi</command></invoke></tool_call>'\n"
        "nested: <content>inner</content> and literal </content> prose"
    )
    raw = (
        "Writing fixture.\n"
        f"{NS_TOKEN}<tool_call>\n"
        f'{NS_TOKEN}<invoke name="write">\n'
        f"{NS_TOKEN}<path>tests/fixture.py{NS_TOKEN}</path>\n"
        f"{NS_TOKEN}<content>{payload}{NS_TOKEN}</content>\n"
        f"{NS_TOKEN}</invoke>\n"
        "</tool_call>"
    )

    parser = MiniMaxM3ToolParser()
    parser._stream_stop_request = request

    # Mid-argument immediately after the embedded `</tool_call>` must NOT stop early.
    embedded_close_end = raw.index("</tool_call>") + len("</tool_call>")
    assert not parser.stream_tool_calls_complete(raw[:embedded_close_end])

    # Full block with trailing fabricated output stops cleanly at the outer `</tool_call>`.
    tail = "\nThe file was written."
    assert parser.stream_tool_calls_complete(raw + tail)
    assert parser.stream_tool_call_stop_truncate(raw + tail) == raw

    result = parser.extract_tool_calls(raw + tail, request)
    assert result.tools_called is True
    assert result.content == "Writing fixture."
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "write"
    assert _strict_json_loads(result.tool_calls[0]["arguments"]) == {
        "path": "tests/fixture.py",
        "content": payload,
    }


def test_unbalanced_same_name_open_tag_in_parameter_does_not_swallow_sibling_call():
    request = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                    },
                },
            }
        ]
    }
    raw = (
        '<tool_call><invoke name="write"><content>open <content> literal</content></invoke></tool_call>'
        '<tool_call><invoke name="write"><content>second</content></invoke></tool_call>'
    )
    result = MiniMaxM3ToolParser().extract_tool_calls(raw, request)
    assert result.tools_called is True
    assert len(result.tool_calls) == 2
    assert _strict_json_loads(result.tool_calls[0]["arguments"]) == {
        "content": "open <content> literal"
    }
    assert _strict_json_loads(result.tool_calls[1]["arguments"]) == {
        "content": "second"
    }


def test_untyped_mixed_prose_with_xml_tags_stays_string_while_structured_xml_parses():
    raw = (
        f"{NS_TOKEN}<tool_call>\n"
        f'{NS_TOKEN}<invoke name="render">\n'
        f"{NS_TOKEN}<note>before <mm:think>tag</mm:think> after{NS_TOKEN}</note>\n"
        f"{NS_TOKEN}<opts>\n"
        f"{NS_TOKEN}<unit>celsius{NS_TOKEN}</unit>\n"
        f"{NS_TOKEN}<limit>3{NS_TOKEN}</limit>\n"
        f"{NS_TOKEN}</opts>\n"
        f"{NS_TOKEN}<days>\n"
        f"{NS_TOKEN}<item>mon{NS_TOKEN}</item>\n"
        f"{NS_TOKEN}<item>tue{NS_TOKEN}</item>\n"
        f"{NS_TOKEN}</days>\n"
        f"{NS_TOKEN}</invoke>\n"
        "</tool_call>"
    )
    result = MiniMaxM3ToolParser().extract_tool_calls(raw)
    assert result.tools_called is True
    assert _strict_json_loads(result.tool_calls[0]["arguments"]) == {
        "note": "before <mm:think>tag</mm:think> after",
        "opts": {"unit": "celsius", "limit": 3},
        "days": ["mon", "tue"],
    }


@pytest.mark.parametrize(
    ("raw", "expected_content"),
    [
        (
            '<mm:think>Draft <tool_call><invoke name="run_command">'
            "<command>ls</command></invoke></tool_call></mm:think>All set.",
            "All set.",
        ),
        (
            '<mm:think>Cut off mid-thought <tool_call><invoke name="run_command">'
            "<command>ls</command></invoke></tool_call>",
            "",
        ),
        (
            'Prompt-opened thought <tool_call><invoke name="run_command">'
            "<command>ls</command></invoke></tool_call></mm:think>Final answer.",
            "Final answer.",
        ),
        (
            '<think>Fallback thought <tool_call><invoke name="run_command">'
            "<command>ls</command></invoke></tool_call></think>Done.",
            "Done.",
        ),
        (
            '<think>Unclosed fallback <tool_call><invoke name="run_command">'
            "<command>ls</command></invoke></tool_call>",
            "",
        ),
        (
            'Implicit fallback <tool_call><invoke name="run_command">'
            "<command>ls</command></invoke></tool_call></think>Visible.",
            "Visible.",
        ),
    ],
)
def test_think_blocks_suppress_tool_extraction_and_early_stop(raw, expected_content):
    parser = MiniMaxM3ToolParser()
    assert not parser.stream_tool_calls_complete(raw)

    result = parser.extract_tool_calls(raw)
    assert result.tools_called is False
    assert result.tool_calls == []
    assert result.content == expected_content


def test_real_tool_call_after_implicit_mm_think_close_extracts_and_stops():
    raw = (
        'Considering <tool_call><invoke name="wrong"><x>1</x></invoke></tool_call>'
        "</mm:think>\n"
        "Running now.\n"
        '<tool_call><invoke name="run_command"><command>pwd</command></invoke></tool_call>'
    )
    parser = MiniMaxM3ToolParser()
    assert parser.stream_tool_calls_complete(raw + "\nextra")
    assert parser.stream_tool_call_stop_truncate(raw + "\nextra") == raw

    result = parser.extract_tool_calls(raw + "\nextra")
    assert result.tools_called is True
    assert result.content == "Running now."
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "run_command"
    assert _strict_json_loads(result.tool_calls[0]["arguments"]) == {"command": "pwd"}


def test_non_finite_json_constants_stay_strings_and_emit_strict_json():
    raw = (
        '<tool_call><invoke name="record">'
        "<a>NaN</a>"
        "<b>Infinity</b>"
        "<c>-Infinity</c>"
        '<d>{"x": NaN}</d>'
        "<e>42</e>"
        "</invoke></tool_call>"
    )
    result = MiniMaxM3ToolParser().extract_tool_calls(raw)
    assert result.tools_called is True
    args = _strict_json_loads(result.tool_calls[0]["arguments"])
    assert args == {
        "a": "NaN",
        "b": "Infinity",
        "c": "-Infinity",
        "d": '{"x": NaN}',
        "e": 42,
    }


def test_truncated_tool_call_and_bare_invoke_extract_without_triggering_early_stop():
    parser = MiniMaxM3ToolParser()
    truncated = '<tool_call><invoke name="ping"><host>a</host></invoke>'
    bare = 'Note.\n<invoke name="ping"><host>b</host></invoke>'

    assert not parser.stream_tool_calls_complete(truncated)
    assert not parser.stream_tool_calls_complete(bare)

    r_trunc = parser.extract_tool_calls(truncated)
    assert r_trunc.tools_called is True
    assert _strict_json_loads(r_trunc.tool_calls[0]["arguments"]) == {"host": "a"}

    r_bare = parser.extract_tool_calls(bare)
    assert r_bare.tools_called is True
    assert r_bare.content == "Note."
    assert _strict_json_loads(r_bare.tool_calls[0]["arguments"]) == {"host": "b"}


@pytest.mark.parametrize("step", [1, 3, 7])
def test_streaming_suppresses_think_ns_and_partial_tool_markers(step):
    text = (
        '<mm:think>hidden <tool_call><invoke name="x"></invoke></tool_call></mm:think>'
        "Checking now.\n"
        f"{NS_TOKEN}<tool_call>"
        f'{NS_TOKEN}<invoke name="run_command">'
        f"{NS_TOKEN}<command>ls{NS_TOKEN}</command>"
        f"{NS_TOKEN}</invoke></tool_call>"
    )
    chunks = [text[i : i + step] for i in range(0, len(text), step)]
    emitted = _stream_content(MiniMaxM3ToolParser(), chunks)
    assert emitted == "Checking now.\n"


def test_streaming_implicit_mm_think_close_never_leaks_tag():
    chunks = ["hidden plan", "</mm:", "think>Visible ", "answer."]
    emitted = _stream_content(MiniMaxM3ToolParser(), chunks)
    assert "</mm:think>" not in emitted
    assert emitted.endswith("Visible answer.")


@pytest.mark.parametrize("step", [1, 4])
def test_streaming_preserves_plain_prose_with_angle_brackets_brackets_and_minimax(step):
    text = "MiniMax checks a < b and items[0] in minimax prose."
    chunks = [text[i : i + step] for i in range(0, len(text), step)]
    emitted = _stream_content(MiniMaxM3ToolParser(), chunks)
    assert emitted == text
