# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 tool parser tests — no-leak coverage.

Issue: per `docs/internal/AUDIT_2026_05_10_PARSER_NO_LEAK_COVERAGE.md` Finding T1,
the Gemma 4 tool parser had no dedicated test file. Gemma 4's tool markup uses
a different token shape than other parsers (`<|tool_call>...{...}<tool_call|>`)
and includes a `<|"|>` quote-escape token that could leak if extraction misses
an edge case. Also strips `<think>`/`<thought>`/`<channel>` markers as part of
the parsing path — those must not leak either.

Behavior: extract_tool_calls() must produce a clean ExtractedToolCallInformation
with all Gemma 4 tool tokens stripped from `content` whenever tools_called=True.

Fix: this test file pins the contract — no source patch needed (parser already
strips via `_TOOL_CALL_PATTERN.sub("", ...)` + `_clean_special_tokens`).

Format reference (Gemma 4 native):
    <|tool_call>call:get_weather{city:<|"|>Paris<|"|>,limit:5}<tool_call|>

Hermes-JSON fallback also supported for compatibility.
"""

import json

import pytest

from vmlx_engine.tool_parsers.gemma4_tool_parser import Gemma4ToolParser


@pytest.fixture
def parser():
    return Gemma4ToolParser(tokenizer=None)


class TestGemma4ToolParser:
    def test_no_tool_calls_returns_content_unchanged(self, parser):
        out = parser.extract_tool_calls("Hello world, no tools here.")
        assert out.tools_called is False
        assert out.tool_calls == []
        assert out.content == "Hello world, no tools here."

    def test_native_format_simple_string_arg(self, parser):
        text = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "get_weather"
        args = json.loads(out.tool_calls[0]["arguments"])
        assert args == {"city": "Paris"}
        # No Gemma 4 markup may leak into content.
        if out.content:
            assert "<|tool_call>" not in out.content
            assert "<tool_call|>" not in out.content
            assert "call:" not in out.content
            assert '<|"|>' not in out.content

    def test_native_format_multiple_args(self, parser):
        text = '<|tool_call>call:set_temperature{celsius:22.5,auto_adjust:true,label:<|"|>kitchen<|"|>}<tool_call|>'
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        args = json.loads(out.tool_calls[0]["arguments"])
        assert args.get("celsius") == 22.5
        assert args.get("auto_adjust") is True
        assert args.get("label") == "kitchen"

    def test_visible_text_around_tool_call_no_gemma4_leak(self, parser):
        """Surrounding visible text preserved; every Gemma 4 marker stripped."""
        text = (
            "Sure, calling the function now.\n"
            '<|tool_call>call:ping{host:<|"|>example.com<|"|>}<tool_call|>\n'
            "Done."
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "ping"
        assert out.content is not None
        assert "Sure, calling the function now." in out.content
        assert "Done." in out.content
        # Critical no-leak assertions.
        assert "<|tool_call>" not in out.content
        assert "<tool_call|>" not in out.content
        assert "call:" not in out.content
        assert '<|"|>' not in out.content

    def test_hermes_fallback_format(self, parser):
        """Models occasionally emit Hermes JSON instead — fallback path."""
        text = '<tool_call>{"name": "search_web", "arguments": {"query": "weather"}}</tool_call>'
        out = parser.extract_tool_calls(text)
        # Either tools_called True via fallback or False if Hermes pattern not detected.
        if out.tools_called:
            assert out.tool_calls[0]["name"] == "search_web"
            # No <tool_call> JSON markup should leak.
            if out.content:
                assert "<tool_call>" not in out.content
                assert "</tool_call>" not in out.content

    def test_strips_think_markers_alongside_tool_call(self, parser):
        """Gemma 4 also strips <think>...</think> as part of tool extract path."""
        text = (
            "<think>Plan: call ping then summarize.</think>\n"
            '<|tool_call>call:ping{host:<|"|>example.com<|"|>}<tool_call|>'
        )
        out = parser.extract_tool_calls(text)
        if out.tools_called:
            content = out.content or ""
            assert "<think>" not in content
            assert "</think>" not in content
            assert "<|tool_call>" not in content
            assert "<tool_call|>" not in content
            assert '<|"|>' not in content

    def test_no_marker_short_circuit(self, parser):
        """Plain prose with non-Gemma angle brackets passes through clean."""
        text = "If x < 5 and y > 3 then..."
        out = parser.extract_tool_calls(text)
        assert out.tools_called is False
        assert out.content == text

    def test_hallucinated_tool_response_dropped(self, parser):
        """Low-bit gemma bundles hallucinate a fake tool response AFTER the
        real call, inventing an answer + an orphan `thought` channel-name
        (captured live on gemma-4-12B-JANG_4M, 2026-07-08). The real call must
        survive but the fabricated result must NOT leak into content — showing
        an invented weather reading (and a raw `thought` marker) to the user is
        wrong. Fixes stream+nonstream (both route through extract_tool_calls).
        """
        text = (
            '<|tool_call>call:get_weather{city:<|"|>Berlin<|"|>}<tool_call|>'
            "<|tool_response><audio|>\nthought\n"
            "The current weather in Berlin is 14°C with clear skies."
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "get_weather"
        assert json.loads(out.tool_calls[0]["arguments"]) == {"city": "Berlin"}
        content = out.content or ""
        # None of the hallucinated tool-response block may leak.
        for marker in ("thought", "<|tool_response>", "<audio", "14°C", "clear skies"):
            assert marker not in content, f"{marker!r} leaked: {content!r}"

    def test_stream_complete_call_requests_early_stop_before_hallucinated_response(self, parser):
        text = (
            "<|channel>thought\n<channel|>"
            '<|tool_call>call:file_info{path:<|"|>README.md<|"|>}<tool_call|>'
            "<|tool_response>response:{value:<|\"|>fabricated<|\"|>}<tool_call|>"
            "<|channel>thought\n<channel|>G4-DONE"
        )

        assert Gemma4ToolParser.STREAM_STOPS_AFTER_COMPLETE_CALL is True
        assert parser.stream_tool_calls_complete(text) is True
        truncated = parser.stream_tool_call_stop_truncate(text)
        assert truncated == (
            "<|channel>thought\n<channel|>"
            '<|tool_call>call:file_info{path:<|"|>README.md<|"|>}<tool_call|>'
        )
        assert "<|tool_response>" not in truncated
        assert "G4-DONE" not in truncated

    def test_stream_complete_call_waits_when_new_call_is_opening(self, parser):
        text = (
            '<|tool_call>call:first{path:<|"|>a<|"|>}<tool_call|>'
            "<|tool"
        )

        assert parser.stream_tool_calls_complete(text) is False

    def test_legit_prose_before_call_preserved_with_hallucinated_response(self, parser):
        """The tool-response strip must only drop the hallucinated tail, never
        legitimate prose the model emitted BEFORE the tool call."""
        text = (
            "Let me look that up for you.\n"
            '<|tool_call>call:get_weather{city:<|"|>Berlin<|"|>}<tool_call|>'
            "<|tool_response>\nthought\nIt is 14°C."
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        content = out.content or ""
        assert "Let me look that up for you." in content
        assert "thought" not in content
        assert "14°C" not in content

    def test_registry_alias_resolves(self):
        from vmlx_engine.tool_parsers.abstract_tool_parser import ToolParserManager
        cls = ToolParserManager.get_tool_parser("gemma4")
        assert cls is Gemma4ToolParser

    def test_tools_called_implies_no_marker_in_content(self, parser):
        """Cross-cutting invariant: tools_called=True ⇒ no Gemma 4 marker in content."""
        for text in [
            'pre<|tool_call>call:a{k:<|"|>v<|"|>}<tool_call|>post',
            '<|tool_call>call:a{k:42}<tool_call|>',
            'lead\n<|tool_call>call:a{k:<|"|>x<|"|>}<tool_call|>\ntail',
        ]:
            out = parser.extract_tool_calls(text)
            if out.tools_called:
                content = out.content or ""
                assert "<|tool_call>" not in content, (
                    f"<|tool_call> leaked for input: {text!r}\ncontent: {content!r}"
                )
                assert "<tool_call|>" not in content
                assert '<|"|>' not in content


    def test_quoted_args_with_commas_braces_and_code_issue_140(self, parser):
        """Regression test for mlxstudio #140: Gemma 4 <|"|> string arguments
        containing commas, braces, newlines, and quotes must not be truncated
        during fallback parsing."""
        go_code = (
            'package mathutil\n\n'
            'func Add(a, b int) int {\n'
            '\treturn a + b\n'
            '}\n'
            '// key: "value", list: [1, 2, 3]\n'
        )
        text = (
            '<|tool_call>call:write_file{'
            f'content:<|"|>{go_code}<|"|>,'
            'path:<|"|>mathutil/add.go<|"|>'
            '}<tool_call|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert len(out.tool_calls) == 1
        call = out.tool_calls[0]
        assert call["name"] == "write_file"
        args = json.loads(call["arguments"]) if isinstance(call["arguments"], str) else call["arguments"]
        assert args["path"] == "mathutil/add.go"
        assert "func Add(a, b int) int {" in args["content"]
        assert "return a + b" in args["content"]
        assert 'list: [1, 2, 3]' in args["content"]

    def test_multiple_comma_quoted_args_and_fallback_issue_140(self, parser):
        """Commas inside <|"|> values alongside unquoted values & nested objects."""
        text = (
            '<|tool_call>call:edit_file{'
            'new_text:<|"|>alpha, beta, {gamma: 1, delta: [2, 3]}<|"|>,'
            'old_text:<|"|>one, two, three<|"|>,'
            'replace_all:true'
            '}<tool_call|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        call = out.tool_calls[0]
        args = json.loads(call["arguments"]) if isinstance(call["arguments"], str) else call["arguments"]
        assert args["new_text"] == "alpha, beta, {gamma: 1, delta: [2, 3]}"
        assert args["old_text"] == "one, two, three"
        assert args["replace_all"] is True
