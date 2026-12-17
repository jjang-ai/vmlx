# SPDX-License-Identifier: Apache-2.0
"""Cross-parser hardening regression sweep across all registered tool & reasoning parsers.

Verifies three universal invariants across every registered concrete ToolParser class:
1. Strict RFC 8259 JSON output: emitted ``arguments`` strings never contain
   non-finite constants (``NaN`` / ``Infinity`` / ``-Infinity``) and always
   deserialize to a JSON object (``dict``).
2. Reasoning-block isolation: tool-call markup inside closed, unclosed, or
   implicit-close ``<think>`` blocks is never promoted to executable tool calls.
3. Embedded close-tag preservation: XML and JSON-in-XML tool parsers tolerate
   literal closing tags (``</parameter>``, ``</function>``, ``</tool_call>``,
   ``</invoke>``, ``</minimax:tool_call>``) and nested balanced parameter tags
   inside string payloads without truncating arguments.
"""

from __future__ import annotations

import json
import pytest

from vmlx_engine.reasoning import DeltaMessage, get_parser as get_reasoning_parser, list_parsers as list_reasoning_parsers
from vmlx_engine.tool_parsers import ToolParserManager


def _strict_json_loads(raw: str):
    def _reject_non_finite(constant: str):
        raise ValueError(f"Non-finite JSON constant: {constant}")

    return json.loads(raw, parse_constant=_reject_non_finite)


def _all_concrete_tool_parsers() -> list[tuple[str, type]]:
    seen: dict[type, str] = {}
    for alias in sorted(ToolParserManager.list_registered()):
        cls = ToolParserManager.get_tool_parser(alias)
        if cls not in seen:
            seen[cls] = alias
    return [(cls.__name__, cls) for cls in sorted(seen.keys(), key=lambda c: c.__name__)]


STRICT_JSON_PAYLOADS = [
    '<tool_call>{"name": "calc", "arguments": {"x": NaN}}</tool_call>',
    '<tool_call>{"name": "calc", "arguments": {"x": Infinity}}</tool_call>',
    '<tool_call>{"name": "calc", "arguments": {"x": -Infinity}}</tool_call>',
    '<tool_call>{"name": "calc", "arguments": [1, 2, 3]}</tool_call>',
    '<tool_call>{"name": "calc", "arguments": "not a dict"}</tool_call>',
    '[TOOL_CALLS] [{"name": "calc", "arguments": {"x": NaN}}]',
    '[TOOL_CALLS] [{"name": "calc", "arguments": [1, 2, 3]}]',
    '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>calc\n```json\n{"x": NaN}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>calc\n```json\n[1, 2, 3]\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    '<|tool_calls_section_begin|><|tool_call_begin|>functions.calc:0<|tool_call_argument_begin|>{"x": NaN}<|tool_call_end|><|tool_calls_section_end|>',
    '<|tool_calls_section_begin|><|tool_call_begin|>functions.calc:0<|tool_call_argument_begin|>[1, 2, 3]<|tool_call_end|><|tool_calls_section_end|>',
    '[{"name": "calc", "arguments": {"x": NaN}}]',
    '[{"name": "calc", "arguments": [1, 2, 3]}]',
    '<tool_call><function=calc><parameter=x>NaN</parameter></function></tool_call>',
    '<tool_call><function=calc><parameter=x>Infinity</parameter></function></tool_call>',
    '<tool_call><function=calc>{"x": NaN}</function></tool_call>',
    '<tool_call><function=calc>[1, 2, 3]</function></tool_call>',
    '<minimax:tool_call><invoke name="calc"><parameter name="x">NaN</parameter></invoke></minimax:tool_call>',
    '<minimax:tool_call>{"name": "calc", "arguments": [1, 2, 3]}</minimax:tool_call>',
    '<minimax:tool_call><calc>{"x": Infinity}</calc></minimax:tool_call>',
    '[Calling tool: calc({"x": NaN})]',
    '[Calling tool: calc([1, 2, 3])]',
    '<tool_call>calc\n<arg_key>x</arg_key><arg_value>NaN</arg_value></tool_call>',
]

THINK_HALLUCINATION_PAYLOADS = [
    '<think>Maybe call <tool_call>{"name": "calc", "arguments": {"x": 1}}</tool_call></think>Done.',
    '<think>Maybe call <tool_call><function=calc><parameter=x>1</parameter></function></tool_call></think>Done.',
    '<think>Maybe call [TOOL_CALLS] [{"name": "calc", "arguments": {"x": 1}}]</think>Done.',
    '<think>Maybe call <|tool_calls_section_begin|><|tool_call_begin|>functions.calc:0<|tool_call_argument_begin|>{"x": 1}<|tool_call_end|><|tool_calls_section_end|></think>Done.',
    '<think>Maybe call <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>calc\n```json\n{"x": 1}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜></think>Done.',
    '<think>Still thinking about <tool_call>{"name": "calc", "arguments": {"x": 1}}</tool_call>',
    'Thinking implicitly <tool_call><function=calc><parameter=x>1</parameter></function></tool_call></think>Answer.',
    '<think>Maybe call <minimax:tool_call><invoke name="calc"><parameter name="x">1</parameter></invoke></minimax:tool_call></think>Done.',
]


@pytest.mark.parametrize("parser_name,parser_cls", _all_concrete_tool_parsers())
def test_strict_rfc8259_json_object_arguments(parser_name: str, parser_cls: type) -> None:
    """Every extracted tool call across all parsers emits strict RFC 8259 JSON object arguments."""
    for payload in STRICT_JSON_PAYLOADS:
        parser = parser_cls()
        try:
            result = parser.extract_tool_calls(payload)
        except ValueError:
            # Spark25ToolParser deliberately raises ValueError on malformed envelopes.
            if parser_name == "Spark25ToolParser":
                continue
            raise
        for tc in result.tool_calls:
            parsed = _strict_json_loads(tc["arguments"])
            assert isinstance(parsed, dict), (
                f"{parser_name} returned non-dict arguments {type(parsed).__name__} for {payload!r}"
            )


@pytest.mark.parametrize("parser_name,parser_cls", _all_concrete_tool_parsers())
def test_no_tool_hallucination_inside_think_blocks(parser_name: str, parser_cls: type) -> None:
    """No tool parser extracts tool calls from inside closed, unclosed, or implicit <think> blocks."""
    for payload in THINK_HALLUCINATION_PAYLOADS:
        parser = parser_cls()
        try:
            result = parser.extract_tool_calls(payload)
        except ValueError:
            if parser_name == "Spark25ToolParser":
                continue
            raise
        assert result.tools_called is False, (
            f"{parser_name} extracted hallucinated call from <think> block: {result.tool_calls!r}"
        )


@pytest.mark.parametrize(
    "parser_alias,payload,key,expected",
    [
        (
            "xml_function",
            "<tool_call>\n<function=write_file>\n<parameter=content>\n"
            "line1 </parameter> line2 </function> line3 </tool_call> line4\n"
            "</parameter>\n</function>\n</tool_call>",
            "content",
            "line1 </parameter> line2 </function> line3 </tool_call> line4",
        ),
        (
            "xml_function",
            "<tool_call>\n<function=write_file>\n<parameter=content>\n"
            "code <parameter=x>y</parameter> end\n"
            "</parameter>\n</function>\n</tool_call>",
            "content",
            "code <parameter=x>y</parameter> end",
        ),
        (
            "nemotron",
            "<tool_call><function=write_file><parameter=content>\n"
            "line1 </parameter> line2 </function> line3 </tool_call> line4\n"
            "</parameter></function></tool_call>",
            "content",
            "line1 </parameter> line2 </function> line3 </tool_call> line4",
        ),
        (
            "step3p5",
            "<tool_call><function=write_file><parameter=content>\n"
            "line1 </parameter> line2 </function> line3 </tool_call> line4\n"
            "</parameter></function></tool_call>",
            "content",
            "line1 </parameter> line2 </function> line3 </tool_call> line4",
        ),
        (
            "qwen",
            "<tool_call><function=write_file><parameter=content>\n"
            "line1 </parameter> line2 </function> line3 </tool_call> line4\n"
            "</parameter></function></tool_call>",
            "content",
            "line1 </parameter> line2 </function> line3 </tool_call> line4",
        ),
        (
            "qwen",
            '<tool_call>{"name": "write_file", "arguments": {"content": "a </tool_call> b"}}</tool_call>',
            "content",
            "a </tool_call> b",
        ),
        (
            "minimax",
            '<minimax:tool_call><invoke name="write_file">'
            '<parameter name="content">a </parameter> b </invoke> c </minimax:tool_call> d'
            "</parameter></invoke></minimax:tool_call>",
            "content",
            "a </parameter> b </invoke> c </minimax:tool_call> d",
        ),
        (
            "auto",
            "<tool_call><function=write_file><parameter=content>\n"
            "line1 </parameter> line2 </function> line3 </tool_call> line4\n"
            "</parameter></function></tool_call>",
            "content",
            "line1 </parameter> line2 </function> line3 </tool_call> line4",
        ),
    ],
)
def test_embedded_close_tags_do_not_truncate_payload(
    parser_alias: str, payload: str, key: str, expected: str
) -> None:
    """Embedded literal closing tags inside code/XML payloads are preserved intact."""
    parser = ToolParserManager.get_tool_parser(parser_alias)()
    result = parser.extract_tool_calls(payload)
    assert result.tools_called is True
    assert len(result.tool_calls) == 1
    args = _strict_json_loads(result.tool_calls[0]["arguments"])
    assert args[key] == expected


@pytest.mark.parametrize("reasoning_name", sorted(list_reasoning_parsers()))
def test_reasoning_parser_batch_and_char_streaming_no_crash(reasoning_name: str) -> None:
    """Every registered reasoning parser handles edge cases cleanly in batch and 1-char streaming."""
    cls = get_reasoning_parser(reasoning_name)
    samples = [
        "",
        "Plain answer without reasoning.",
        "<think>step 1\nstep 2</think>Final answer.",
        "<think>unclosed reasoning only",
        "implicit reasoning</think>Final answer.",
        "<think></think>Empty thought.",
        "<think>a</think>b</think>c",
    ]
    for sample in samples:
        parser = cls()
        reasoning, content = parser.extract_reasoning(sample)
        assert reasoning is None or isinstance(reasoning, str)
        assert content is None or isinstance(content, str)

        stream_parser = cls()
        prev = ""
        for ch in sample:
            curr = prev + ch
            out = stream_parser.extract_reasoning_streaming(prev, curr, ch)
            assert out is None or isinstance(out, (dict, DeltaMessage))
            prev = curr
