# SPDX-License-Identifier: Apache-2.0
"""Regression tests for ErnieToolParser (ERNIE 5.5 native XML invoke/parameter dialect)."""

from __future__ import annotations

import copy
import json

import pytest

from vmlx_engine.tool_parsers import ToolParserManager
from vmlx_engine.tool_parsers.ernie_tool_parser import ErnieToolParser, _coerce_param


def _strict_json_loads(raw: str):
    def _reject_constant(token: str):
        raise ValueError(f"Non-finite JSON constant emitted: {token}")

    return json.loads(raw, parse_constant=_reject_constant)


def _run_stream(parser: ErnieToolParser, text: str, chunk_size: int, request=None):
    prev = ""
    content_parts: list[str] = []
    tool_calls: list[dict] = []
    for i in range(0, len(text), chunk_size):
        delta = text[i : i + chunk_size]
        curr = prev + delta
        out = parser.extract_tool_calls_streaming(prev, curr, delta, request=request)
        if out:
            if "content" in out:
                content_parts.append(out["content"])
            if "tool_calls" in out:
                tool_calls.extend(out["tool_calls"])
        prev = curr
    return "".join(content_parts), tool_calls


class TestEmbeddedTagsAndThinkIsolation:
    """Literal XML/think markup inside parameter values must not truncate or corrupt calls."""

    WRITE_REQUEST = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                    },
                },
            }
        ]
    }

    def test_embedded_invoke_and_tool_call_close_tags_in_parameter(self):
        parser = ErnieToolParser()
        payload = (
            'sample = "<ernie:tool_call><invoke name=\\"a\\"></invoke></ernie:tool_call>"\n'
            "return sample"
        )
        raw = (
            "Writing file now.\n"
            "<ernie:tool_call>\n"
            '<invoke name="write_file">\n'
            '<parameter name="path">demo.py</parameter>\n'
            f'<parameter name="content">{payload}</parameter>\n'
            "</invoke>\n"
            "</ernie:tool_call>\n"
            "Done."
        )
        info = parser.extract_tool_calls(raw, self.WRITE_REQUEST)
        assert info.tools_called is True
        assert len(info.tool_calls) == 1
        assert info.tool_calls[0]["name"] == "write_file"
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {
            "path": "demo.py",
            "content": payload,
        }
        assert info.content == "Writing file now.\n\nDone."

    def test_embedded_think_tags_inside_parameter_preserved_verbatim(self):
        parser = ErnieToolParser()
        payload = (
            "<ernie:think>keep ernie</ernie:think> "
            "<think>keep generic</think> "
            "[THINK]keep bracket[/THINK] "
            "open=<think> end=</ernie:think>"
        )
        raw = (
            "<ernie:think>Top-level reasoning should be stripped.</ernie:think>"
            '<ernie:tool_call><invoke name="write_file">'
            '<parameter name="path">notes.txt</parameter>'
            f'<parameter name="content">{payload}</parameter>'
            "</invoke></ernie:tool_call>"
        )
        info = parser.extract_tool_calls(raw, self.WRITE_REQUEST)
        assert info.tools_called is True
        assert len(info.tool_calls) == 1
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {
            "path": "notes.txt",
            "content": payload,
        }
        assert info.content is None

    def test_embedded_parameter_close_tag_inside_parameter_value(self):
        parser = ErnieToolParser()
        payload = 'Example: <parameter name="x">1</parameter> inside docs'
        raw = (
            '<ernie:tool_call><invoke name="write_file">'
            '<parameter name="path">README.md</parameter>'
            f'<parameter name="content">{payload}</parameter>'
            "</invoke></ernie:tool_call>"
        )
        info = parser.extract_tool_calls(raw, self.WRITE_REQUEST)
        assert info.tools_called is True
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {
            "path": "README.md",
            "content": payload,
        }
        assert info.content is None

    def test_multi_invoke_with_embedded_closing_tags_in_first_call(self):
        parser = ErnieToolParser()
        raw = (
            "<ernie:tool_call>\n"
            '<invoke name="write_file">'
            '<parameter name="path">a.txt</parameter>'
            '<parameter name="content">a </invoke> b </ernie:tool_call> c</parameter>'
            "</invoke>\n"
            '<invoke name="write_file">'
            '<parameter name="path">b.txt</parameter>'
            '<parameter name="content">second</parameter>'
            "</invoke>\n"
            "</ernie:tool_call>"
        )
        info = parser.extract_tool_calls(raw, self.WRITE_REQUEST)
        assert info.tools_called is True
        assert len(info.tool_calls) == 2
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {
            "path": "a.txt",
            "content": "a </invoke> b </ernie:tool_call> c",
        }
        assert _strict_json_loads(info.tool_calls[1]["arguments"]) == {
            "path": "b.txt",
            "content": "second",
        }
        assert info.content is None

    def test_unclosed_ernie_think_does_not_fire_hallucinated_tool_call(self):
        parser = ErnieToolParser()
        raw = (
            "<ernie:think>Still reasoning about calling "
            '<ernie:tool_call><invoke name="write_file">'
            '<parameter name="path">x.py</parameter></invoke></ernie:tool_call>'
        )
        info = parser.extract_tool_calls(raw, self.WRITE_REQUEST)
        assert info.tools_called is False
        assert info.tool_calls == []
        assert info.content is None


class TestSchemaAwareCoercionAndJsonValidity:
    """Schema-aware coercion must honor $ref/nullable/unions and never emit non-finite JSON."""

    @pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
    def test_nonfinite_tokens_stay_strings_and_produce_valid_json(self, token):
        parser = ErnieToolParser()
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "record",
                        "parameters": {
                            "type": "object",
                            "properties": {"val": {"type": "number"}},
                        },
                    },
                }
            ]
        }
        raw = (
            '<ernie:tool_call><invoke name="record">'
            f'<parameter name="val">{token}</parameter>'
            "</invoke></ernie:tool_call>"
        )
        # Both with a numeric schema and without a schema, arguments must be strict RFC 8259 JSON.
        for req in (request, None):
            info = parser.extract_tool_calls(raw, req)
            assert info.tools_called is True
            args = _strict_json_loads(info.tool_calls[0]["arguments"])
            assert args == {"val": token}

    def test_nested_nonfinite_array_stays_valid_json(self):
        parser = ErnieToolParser()
        raw = (
            '<ernie:tool_call><invoke name="record">'
            '<parameter name="items">[1, NaN, Infinity]</parameter>'
            "</invoke></ernie:tool_call>"
        )
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is True
        args = _strict_json_loads(info.tool_calls[0]["arguments"])
        assert args == {"items": "[1, NaN, Infinity]"}

    def test_null_function_entry_in_tools_does_not_crash(self):
        parser = ErnieToolParser()
        request = {
            "tools": [
                {"type": "function", "function": None},
                {"type": "custom", "function": "not-a-dict"},
                {
                    "type": "function",
                    "function": {
                        "name": "echo",
                        "parameters": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                        },
                    },
                },
            ]
        }
        raw = (
            '<ernie:tool_call><invoke name="echo">'
            '<parameter name="text">42</parameter>'
            "</invoke></ernie:tool_call>"
        )
        info = parser.extract_tool_calls(raw, request)
        assert info.tools_called is True
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {"text": "42"}

    @pytest.mark.parametrize("flat", [False, True], ids=["chat", "responses"])
    @pytest.mark.parametrize(
        "prop",
        [
            {"type": ["string", "null"]},
            {"type": "string", "nullable": True},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"$ref": "#/$defs/nullable_text"},
            {"allOf": [{"$ref": "#/$defs/text"}, {"minLength": 1}]},
        ],
    )
    @pytest.mark.parametrize("payload", ["true", "42", '{"a":1}', "   "])
    def test_string_and_nullable_string_schemas_preserve_literal_values(
        self, flat, prop, payload
    ):
        schema = {
            "type": "object",
            "$defs": {
                "text": {"type": "string"},
                "nullable_text": {"type": ["string", "null"]},
            },
            "properties": {"content": prop},
        }
        fn = {"name": "write_file", "parameters": schema}
        request = {
            "tools": [
                {"type": "function", **fn}
                if flat
                else {"type": "function", "function": fn}
            ]
        }
        original = copy.deepcopy(request)
        raw = (
            '<ernie:tool_call><invoke name="write_file">'
            f'<parameter name="content">{payload}</parameter>'
            "</invoke></ernie:tool_call>"
        )
        parser = ErnieToolParser()
        info = parser.extract_tool_calls(raw, request)
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {
            "content": payload
        }
        assert request == original

    @pytest.mark.parametrize(
        "prop",
        [
            {"type": ["string", "null"]},
            {"type": "string", "nullable": True},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"type": ["integer", "null"]},
            {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            {"type": "null"},
        ],
    )
    @pytest.mark.parametrize("null_word", ["null", "None", "nil"])
    def test_nullable_schemas_decode_null_spellings_to_none(self, prop, null_word):
        assert _coerce_param(null_word, prop) is None

    def test_plain_string_schema_keeps_null_and_none_verbatim(self):
        assert _coerce_param("null", {"type": "string"}) == "null"
        assert _coerce_param("None", {"type": "string"}) == "None"
        assert _coerce_param("   ", {"type": "string"}) == "   "

    def test_typed_nonstring_schemas_validate_decoded_type(self):
        # integer must not coerce booleans, floats, or null (when non-nullable)
        assert _coerce_param("42", {"type": "integer"}) == 42
        assert _coerce_param("true", {"type": "integer"}) == "true"
        assert _coerce_param("3.5", {"type": "integer"}) == "3.5"
        assert _coerce_param("null", {"type": "integer"}) == "null"
        assert _coerce_param("42", {"type": ["integer", "null"]}) == 42
        # number must not coerce booleans or non-finite constants
        assert _coerce_param("3.5", {"type": "number"}) == 3.5
        assert _coerce_param("true", {"type": "number"}) == "true"
        assert _coerce_param("NaN", {"type": "number"}) == "NaN"
        # boolean accepts JSON and Python spellings, rejects numbers
        assert _coerce_param("true", {"type": "boolean"}) is True
        assert _coerce_param("False", {"type": "boolean"}) is False
        assert _coerce_param("123", {"type": "boolean"}) == "123"
        # object / array must only accept dict / list
        assert _coerce_param('{"k": 1}', {"type": "object"}) == {"k": 1}
        assert _coerce_param("[1, 2]", {"type": "object"}) == "[1, 2]"
        assert _coerce_param('"abc"', {"type": "object"}) == '"abc"'
        assert _coerce_param("[1, 2]", {"type": "array"}) == [1, 2]
        assert _coerce_param('{"k": 1}', {"type": "array"}) == '{"k": 1}'
        # multi-type union respects allowed member types without guessing None
        union = {"type": ["string", "integer", "null"]}
        assert _coerce_param("42", union) == 42
        assert _coerce_param("null", union) is None
        assert _coerce_param("None", union) == "None"
        assert _coerce_param("true", union) == "true"
        assert _coerce_param("   ", union) == "   "

    def test_unresolved_remote_ref_falls_back_without_network(self, monkeypatch):
        import urllib.request

        monkeypatch.setattr(
            urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network access")
        )
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "record",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "value": {"$ref": "https://example.invalid/schema"}
                            },
                        },
                    },
                }
            ]
        }
        raw = (
            '<ernie:tool_call><invoke name="record">'
            '<parameter name="value">None</parameter>'
            "</invoke></ernie:tool_call>"
        )
        info = ErnieToolParser().extract_tool_calls(raw, request)
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {"value": "None"}


class TestTruncationAndRecoverySemantics:
    """Truncated invokes/parameters must not fire partial/empty tool calls."""

    def test_truncated_mid_parameter_does_not_fire_partial_call(self):
        parser = ErnieToolParser()
        raw = (
            '<ernie:tool_call><invoke name="write_file">'
            '<parameter name="path">app.py</parameter>'
            '<parameter name="content">def main():\n    print("cut off'
        )
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is False
        assert info.tool_calls == []
        assert info.content is None

    def test_truncated_right_after_invoke_opener_does_not_fire_empty_call(self):
        parser = ErnieToolParser()
        raw = '<ernie:tool_call><invoke name="delete_file">'
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is False
        assert info.tool_calls == []
        assert info.content is None

    def test_closed_invoke_without_outer_close_tag_is_salvaged(self):
        parser = ErnieToolParser()
        raw = (
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Tokyo</parameter></invoke>'
        )
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is True
        assert len(info.tool_calls) == 1
        assert info.tool_calls[0]["name"] == "get_weather"
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {"city": "Tokyo"}
        assert info.content is None

    def test_closed_block_with_omitted_invoke_close_is_salvaged(self):
        parser = ErnieToolParser()
        raw = (
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Tokyo</parameter></ernie:tool_call>'
        )
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is True
        assert len(info.tool_calls) == 1
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {"city": "Tokyo"}

    def test_complete_call_followed_by_truncated_second_block_keeps_only_complete(self):
        parser = ErnieToolParser()
        raw = (
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Tokyo</parameter></invoke></ernie:tool_call>'
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Par'
        )
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is True
        assert len(info.tool_calls) == 1
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {"city": "Tokyo"}
        assert info.content is None

    def test_zero_arg_closed_invoke_succeeds(self):
        parser = ErnieToolParser()
        raw = '<ernie:tool_call><invoke name="ping"></invoke></ernie:tool_call>'
        info = parser.extract_tool_calls(raw)
        assert info.tools_called is True
        assert len(info.tool_calls) == 1
        assert info.tool_calls[0]["name"] == "ping"
        assert _strict_json_loads(info.tool_calls[0]["arguments"]) == {}


class TestStreamingCorrectness:
    """Streaming extraction must suppress reasoning, honor embedded tags, and match non-streaming."""

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 19])
    def test_streaming_strips_ernie_think_and_ignores_close_tag_inside_think(
        self, chunk_size
    ):
        parser = ErnieToolParser()
        raw = (
            "<ernie:think>Ignore </ernie:tool_call> and <ernie:tool_call>"
            '<invoke name="fake"></invoke></ernie:tool_call> here.</ernie:think>'
            "Checking now."
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Osaka</parameter></invoke></ernie:tool_call>'
            " All set."
        )
        content, calls = _run_stream(parser, raw, chunk_size)
        assert content == "Checking now. All set."
        assert len(calls) == 1
        assert calls[0]["index"] == 0
        assert calls[0]["function"]["name"] == "get_weather"
        assert _strict_json_loads(calls[0]["function"]["arguments"]) == {
            "city": "Osaka"
        }

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 13])
    def test_streaming_handles_embedded_close_tag_inside_parameter(self, chunk_size):
        parser = ErnieToolParser()
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                        },
                    },
                }
            ]
        }
        payload = 'tag = "</ernie:tool_call>"\nend = "</invoke>"'
        raw = (
            "Before."
            '<ernie:tool_call><invoke name="write_file">'
            '<parameter name="path">t.py</parameter>'
            f'<parameter name="content">{payload}</parameter>'
            "</invoke></ernie:tool_call>"
            "After."
        )
        content, calls = _run_stream(parser, raw, chunk_size, request=request)
        assert content == "Before.After."
        assert len(calls) == 1
        assert calls[0]["index"] == 0
        assert calls[0]["function"]["name"] == "write_file"
        assert _strict_json_loads(calls[0]["function"]["arguments"]) == {
            "path": "t.py",
            "content": payload,
        }

    @pytest.mark.parametrize("chunk_size", [1, 3, 11])
    def test_streaming_two_consecutive_blocks_emits_each_once_with_monotonic_indices(
        self, chunk_size
    ):
        parser = ErnieToolParser()
        raw = (
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Tokyo</parameter></invoke></ernie:tool_call>'
            '<ernie:tool_call><invoke name="get_weather">'
            '<parameter name="city">Paris</parameter></invoke></ernie:tool_call>'
        )
        content, calls = _run_stream(parser, raw, chunk_size)
        assert content == ""
        assert [c["index"] for c in calls] == [0, 1]
        assert [
            _strict_json_loads(c["function"]["arguments"])["city"] for c in calls
        ] == ["Tokyo", "Paris"]

    def test_streaming_end_only_think_single_shot(self):
        parser = ErnieToolParser()
        raw = (
            "Prompt-injected reasoning.</ernie:think>Answer."
            '<ernie:tool_call><invoke name="ping"></invoke></ernie:tool_call>'
        )
        out = parser.extract_tool_calls_streaming("", raw, "</ernie:tool_call>")
        assert out is not None
        assert out["content"] == "Answer."
        assert len(out["tool_calls"]) == 1
        assert out["tool_calls"][0]["function"]["name"] == "ping"

    def test_streaming_end_only_think_overlapping_prefix_delta(self):
        parser = ErnieToolParser()
        # Post-think text ("ab") starts with the pre-think text ("a"): delta must emit full "ab".
        d1 = parser.extract_tool_calls_streaming("", "a", "a")
        assert d1 == {"content": "a"}
        d2 = parser.extract_tool_calls_streaming("a", "a</ernie:think>ab", "</ernie:think>ab")
        assert d2 == {"content": "ab"}
        d3 = parser.extract_tool_calls_streaming("a</ernie:think>ab", "a</ernie:think>abc", "c")
        assert d3 == {"content": "c"}

    def test_streaming_plain_angle_brackets_preserved_char_by_char(self):
        parser = ErnieToolParser()
        raw = "Check 1 < 2 and <b>bold</b>!"
        content, calls = _run_stream(parser, raw, chunk_size=1)
        assert content == raw
        assert calls == []

    def test_registry_aliases_resolve(self):
        for alias in ("ernie", "ernie5_5", "ernie5_5_moe"):
            assert ToolParserManager.get_tool_parser(alias) is ErnieToolParser
