# SPDX-License-Identifier: Apache-2.0
"""openPangu (openpangu_v2) tool parser tests.

openPangu-2.0 emits tool calls as a JSON LIST wrapped in dedicated
special-token tags (token ids 148903 / 148904):

    <|tool_call_start|>
    [{"name": "fn", "arguments": {...}}, ...]
    <|tool_call_end|>

The previously stamped qwen parser (<tool_call>{...}</tool_call>) never
matches this format — live-proven tool_calls=None on
openPangu-2.0-Flash-JANG_2L. This file pins the dedicated parser's contract:
JSON-list extraction, multi-call lists, arguments-object serialization,
content/tool separation, mid-reasoning and post-</think> positions, and the
streaming buffer/emit convention with stable per-call ids (#219 contract).
"""

import json

import pytest

from vmlx_engine.tool_parsers.openpangu_tool_parser import OpenPanguToolParser


@pytest.fixture
def parser():
    return OpenPanguToolParser(tokenizer=None)


class TestOpenPanguToolParser:
    def test_no_tool_calls_returns_content(self, parser):
        out = parser.extract_tool_calls("Paris is the capital of France.")
        assert out.tools_called is False
        assert out.tool_calls == []
        assert out.content == "Paris is the capital of France."

    def test_single_call_in_list(self, parser):
        text = (
            '<|tool_call_start|>\n'
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}]\n'
            '<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert len(out.tool_calls) == 1
        tc = out.tool_calls[0]
        assert tc["name"] == "get_weather"
        assert json.loads(tc["arguments"]) == {"location": "Paris"}
        assert tc["id"].startswith("call_")
        assert out.content is None

    def test_repairs_live_openpangu_missing_list_close_only(self, parser):
        """Recover the bounded live truncation: complete object, missing `]`.

        This is intentionally narrower than generic malformed-JSON repair. The
        parser must see the native start tag plus a JSON list prefix whose object
        is already complete; it may synthesize only the missing list bracket.
        """
        text = (
            '<|tool_call_start|>\n'
            '[{"name": "file_info", "arguments": {"path": "panel/package.json"}}'
        )

        out = parser.extract_tool_calls(text)

        assert out.tools_called is True
        assert len(out.tool_calls) == 1
        assert out.tool_calls[0]["name"] == "file_info"
        assert json.loads(out.tool_calls[0]["arguments"]) == {
            "path": "panel/package.json"
        }
        assert out.content is None

    def test_repairs_detagged_native_list_payload(self, parser):
        """Tokenizer decode can drop openPangu sentinels and leave the list."""
        text = '[{"name": "file_info", "arguments": {"path": "panel/package.json"}}'

        out = parser.extract_tool_calls(text)

        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "file_info"
        assert json.loads(out.tool_calls[0]["arguments"]) == {
            "path": "panel/package.json"
        }
        assert out.content is None

    def test_does_not_repair_unterminated_object_or_trailing_prose(self, parser):
        missing_object_close = (
            '<|tool_call_start|>\n'
            '[{"name": "file_info", "arguments": {"path": "panel/package.json"}'
        )
        detagged_embedded_prose = (
            'I will call it: '
            '[{"name": "file_info", "arguments": {"path": "panel/package.json"}}'
        )
        trailing_prose = (
            '<|tool_call_start|>\n'
            '[{"name": "file_info", "arguments": {"path": "panel/package.json"}}'
            " now I will answer"
        )

        assert parser.extract_tool_calls(missing_object_close).tools_called is False
        assert parser.extract_tool_calls(detagged_embedded_prose).tools_called is False
        assert parser.extract_tool_calls(trailing_prose).tools_called is False

    def test_multiple_calls_in_one_list(self, parser):
        text = (
            '<|tool_call_start|>\n'
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}, '
            '{"name": "get_time", "arguments": {"timezone": "CET"}}]\n'
            '<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert [tc["name"] for tc in out.tool_calls] == ["get_weather", "get_time"]
        assert json.loads(out.tool_calls[1]["arguments"]) == {"timezone": "CET"}
        # Each call gets its own unique id.
        ids = [tc["id"] for tc in out.tool_calls]
        assert len(set(ids)) == 2

    def test_arguments_object_serialized_to_json_string(self, parser):
        """Nested arguments objects must round-trip through a JSON STRING
        (OpenAI schema), preserving non-ASCII text."""
        args = {"query": "天气", "options": {"units": "metric", "days": 3}}
        text = (
            '<|tool_call_start|>['
            + json.dumps({"name": "search", "arguments": args}, ensure_ascii=False)
            + ']<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        serialized = out.tool_calls[0]["arguments"]
        assert isinstance(serialized, str)
        assert json.loads(serialized) == args
        assert "天气" in serialized  # ensure_ascii=False

    def test_whitespace_tolerance_around_list(self, parser):
        text = (
            '<|tool_call_start|>  \n\n  '
            '[ {"name": "fn", "arguments": {}} ]  \n  <|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "fn"
        assert json.loads(out.tool_calls[0]["arguments"]) == {}

    def test_content_outside_tags_preserved(self, parser):
        text = (
            'Let me check the weather.\n'
            '<|tool_call_start|>\n'
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}]\n'
            '<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.content == "Let me check the weather."
        assert "<|tool_call_start|>" not in (out.content or "")

    def test_tool_call_after_reasoning_text(self, parser):
        """think_in_template=True: the prompt opens the <think> rail, so the
        output carries only the closing tag. The call after </think> must
        parse and the reasoning must not leak into content."""
        text = (
            'The user wants weather data, I should call the tool.</think>'
            'Checking now.\n'
            '<|tool_call_start|>\n'
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}]\n'
            '<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "get_weather"
        assert out.content == "Checking now."
        assert "should call the tool" not in (out.content or "")

    def test_tool_call_mid_reasoning_not_lost_to_think_strip(self, parser):
        """A call emitted INSIDE the think block must still be extracted —
        extraction scans the raw output before think stripping."""
        text = (
            '<think>I need data first.\n'
            '<|tool_call_start|>\n'
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}]\n'
            '<|tool_call_end|>\n'
            'Waiting for the result.</think>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "get_weather"
        # The think text itself is not content.
        assert out.content is None

    def test_bare_single_object_tolerated(self, parser):
        """Canonical payload is a list, but a bare object is unambiguous."""
        text = (
            '<|tool_call_start|>'
            '{"name": "get_time", "arguments": {"timezone": "CET"}}'
            '<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "get_time"

    def test_malformed_json_is_not_promoted(self, parser):
        text = '<|tool_call_start|>\n[{"name": "fn", "arguments": {broken]\n<|tool_call_end|>'
        out = parser.extract_tool_calls(text)
        assert out.tools_called is False
        assert out.tool_calls == []

    def test_unterminated_block_with_complete_json_parses(self, parser):
        """max_tokens after the list closed but before <|tool_call_end|>."""
        text = (
            'Answer coming.\n<|tool_call_start|>\n'
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}]'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "get_weather"
        # Unterminated block residue must never leak as content.
        assert out.content == "Answer coming."

    def test_missing_name_skipped(self, parser):
        text = (
            '<|tool_call_start|>'
            '[{"arguments": {"x": 1}}, {"name": "ok_fn", "arguments": {"x": 2}}]'
            '<|tool_call_end|>'
        )
        out = parser.extract_tool_calls(text)
        assert out.tools_called is True
        assert len(out.tool_calls) == 1
        assert out.tool_calls[0]["name"] == "ok_fn"

    def test_registry_aliases_resolve(self):
        from vmlx_engine.tool_parsers.abstract_tool_parser import ToolParserManager

        for alias in ("openpangu", "openpangu_v2"):
            cls = ToolParserManager.get_tool_parser(alias)
            assert cls is OpenPanguToolParser, (
                f"alias {alias!r} should resolve to OpenPanguToolParser, got {cls}"
            )

    def test_parser_declares_strict_native_format(self):
        assert OpenPanguToolParser.STRICT_NATIVE_TOOL_FORMAT is True


class TestOpenPanguToolParserStreaming:
    def test_streaming_passthrough_then_buffer_then_emit(self, parser):
        # Plain text before any marker — pass through as content
        prev = ""
        cur = "Let me check."
        delta = "Let me check."
        assert parser.extract_tool_calls_streaming(prev, cur, delta) == {
            "content": "Let me check."
        }

        # Marker opened — buffer (suppress output)
        prev = cur
        cur = 'Let me check.<|tool_call_start|>\n[{"name": "get_weather",'
        delta = '<|tool_call_start|>\n[{"name": "get_weather",'
        assert parser.extract_tool_calls_streaming(prev, cur, delta) is None

        # Complete JSON-list payload before the end sentinel — emit now. Live
        # openPangu tokenizer paths can drop the sentinel, and waiting for it
        # leaves the Electron stream stuck in "Generating tool call...".
        prev = cur
        cur = prev + ' "arguments": {"location": "Paris"}}]\n'
        delta = ' "arguments": {"location": "Paris"}}]\n'
        early = parser.extract_tool_calls_streaming(prev, cur, delta)
        assert early is not None
        assert early["tool_calls"][0]["function"]["name"] == "get_weather"

        # Close tag arriving later still emits the same shape.
        prev = cur
        cur = prev + "<|tool_call_end|>"
        delta = "<|tool_call_end|>"
        result = parser.extract_tool_calls_streaming(prev, cur, delta)
        assert result is not None
        assert "tool_calls" in result
        tc = result["tool_calls"][0]
        assert tc["index"] == 0
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "get_weather"
        assert json.loads(tc["function"]["arguments"]) == {"location": "Paris"}

    def test_streaming_emits_bounded_unterminated_openpangu_call(self, parser):
        cur = (
            '<|tool_call_start|>\n'
            '[{"name": "file_info", "arguments": {"path": "panel/package.json"}}'
        )

        result = parser.extract_tool_calls_streaming("", cur, cur)

        assert result is not None
        tc = result["tool_calls"][0]
        assert tc["function"]["name"] == "file_info"
        assert json.loads(tc["function"]["arguments"]) == {
            "path": "panel/package.json"
        }

    def test_streaming_emits_detagged_native_list_payload(self, parser):
        cur = '[{"name": "file_info", "arguments": {"path": "panel/package.json"}}'

        result = parser.extract_tool_calls_streaming("", cur, cur)

        assert result is not None
        tc = result["tool_calls"][0]
        assert tc["function"]["name"] == "file_info"
        assert json.loads(tc["function"]["arguments"]) == {
            "path": "panel/package.json"
        }

    def test_streaming_buffers_partial_detagged_control_json(self, parser):
        cur = '[{"name": "file_info", "arguments": {"path": "panel/package.json"}'

        assert parser.extract_tool_calls_streaming("", cur, cur) is None

    def test_streaming_ids_stable_and_unique_per_call(self, parser):
        """#219 contract: every streaming delta for one tool_call must carry
        ONE stable id (START and argument deltas are reconciled by id in
        OpenAI SDKs). The parser emits the complete call in a single delta,
        so each entry must have a well-formed unique id, distinct per call."""
        body = (
            '[{"name": "get_weather", "arguments": {"location": "Paris"}}, '
            '{"name": "get_time", "arguments": {"timezone": "CET"}}]'
        )
        cur = f"<|tool_call_start|>\n{body}\n<|tool_call_end|>"
        result = parser.extract_tool_calls_streaming(
            previous_text=f"<|tool_call_start|>\n{body}\n",
            current_text=cur,
            delta_text="<|tool_call_end|>",
        )
        assert result is not None
        calls = result["tool_calls"]
        assert [c["index"] for c in calls] == [0, 1]
        ids = [c["id"] for c in calls]
        assert all(i.startswith("call_") for i in ids)
        assert len(set(ids)) == len(ids), "ids must be unique per call"
        # Within one emitted delta, id and function stay paired: re-parsing
        # the same buffered text must not reshuffle names across indexes.
        assert calls[0]["function"]["name"] == "get_weather"
        assert calls[1]["function"]["name"] == "get_time"

    def test_streaming_server_marker_list_covers_openpangu_tags(self):
        """The server's buffer-then-parse trigger list must contain the
        openPangu special-token tags, or streaming would leak the raw JSON
        list as visible content before the parser ever runs."""
        from vmlx_engine import server

        assert "<|tool_call_start|>" in server._TOOL_CALL_MARKERS
        assert "<|tool_call_end|>" in server._TOOL_CALL_MARKERS


class TestOpenPanguStreamEarlyStop:
    """Early-stop-after-complete-tool-call convention (live bug 2026-07-02).

    Degraded 2-bit openPangu keeps narrating after <|tool_call_end|> instead
    of emitting EOS: the stream ran to max_tokens and the final chunk carried
    finish_reason="length" even though a complete call was parsed. The parser
    opts into ToolParser.STREAM_STOPS_AFTER_COMPLETE_CALL so the server aborts
    generation after a short grace window and finishes the stream with the
    #46 tool_calls chunks (finish_reason="tool_calls").
    """

    COMPLETE_BLOCK = (
        '<|tool_call_start|>\n'
        '[{"name": "get_weather", "arguments": {"location": "Paris"}}]\n'
        '<|tool_call_end|>'
    )

    # ── Parser-side contract ────────────────────────────────────────────

    def test_openpangu_opts_into_stream_early_stop(self, parser):
        assert OpenPanguToolParser.STREAM_STOPS_AFTER_COMPLETE_CALL is True

    def test_default_parsers_do_not_opt_in(self):
        """Families that may legitimately continue after tool calls must keep
        the default: the server never early-stops them."""
        from vmlx_engine.tool_parsers.abstract_tool_parser import ToolParser
        from vmlx_engine.tool_parsers.hermes_tool_parser import HermesToolParser
        from vmlx_engine.tool_parsers.qwen_tool_parser import QwenToolParser

        assert ToolParser.STREAM_STOPS_AFTER_COMPLETE_CALL is False
        assert QwenToolParser.STREAM_STOPS_AFTER_COMPLETE_CALL is False
        assert HermesToolParser.STREAM_STOPS_AFTER_COMPLETE_CALL is False
        # Default implementations: never complete, truncate is a no-op.
        base = QwenToolParser(tokenizer=None)
        assert base.stream_tool_calls_complete(self.COMPLETE_BLOCK) is False
        assert base.stream_tool_call_stop_truncate("abc") == "abc"

    def test_stream_complete_true_after_closed_block(self, parser):
        assert parser.stream_tool_calls_complete(self.COMPLETE_BLOCK) is True
        assert (
            parser.stream_tool_calls_complete(
                "thinking...\n" + self.COMPLETE_BLOCK + " and now I ramble"
            )
            is True
        )

    def test_stream_complete_false_without_end_tag(self, parser):
        assert parser.stream_tool_calls_complete("no call here") is False
        assert (
            parser.stream_tool_calls_complete(
                '<|tool_call_start|>\n[{"name": "get_weather",'
            )
            is False
        )

    def test_stream_complete_false_when_new_block_opens(self, parser):
        """A second block opening after the last close resets the grace
        window — a multi-block turn is never cut short."""
        text = self.COMPLETE_BLOCK + "\n<|tool_call_start|>\n[{"
        assert parser.stream_tool_calls_complete(text) is False
        # Partial START tag split across a token boundary also holds it open.
        text = self.COMPLETE_BLOCK + "\n<|tool_call_st"
        assert parser.stream_tool_calls_complete(text) is False

    def test_stream_complete_false_for_unparseable_payload(self, parser):
        text = "<|tool_call_start|>\nnot json\n<|tool_call_end|>"
        assert parser.stream_tool_calls_complete(text) is False

    def test_stream_truncate_drops_post_call_rambling(self, parser):
        text = "pre " + self.COMPLETE_BLOCK + " post-call rambling"
        assert (
            parser.stream_tool_call_stop_truncate(text)
            == "pre " + self.COMPLETE_BLOCK
        )
        assert parser.stream_tool_call_stop_truncate("no tags") == "no tags"

    # ── Server-side resolution ──────────────────────────────────────────

    def test_server_early_stop_parser_resolution(self, monkeypatch):
        from vmlx_engine import server

        monkeypatch.setattr(server, "_tool_call_parser", "openpangu")
        monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)
        resolved = server._stream_tool_call_early_stop_parser(None)
        assert isinstance(resolved, OpenPanguToolParser)

        # Non-opt-in parser: no early stop.
        monkeypatch.setattr(server, "_tool_call_parser", "qwen")
        assert server._stream_tool_call_early_stop_parser(None) is None

        # Explicitly disabled parser: never early stop.
        monkeypatch.setattr(server, "_tool_call_parser", "openpangu")
        monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", True)
        assert server._stream_tool_call_early_stop_parser(None) is None

    def test_qwen_exact_once_request_gets_scoped_early_stop(self, monkeypatch):
        from vmlx_engine import server
        from vmlx_engine.api.models import ResponsesRequest
        from vmlx_engine.tool_parsers.qwen_tool_parser import QwenToolParser

        monkeypatch.setattr(server, "_tool_call_parser", "qwen")
        monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)
        request = ResponsesRequest(
            model="bonsai-test",
            input=(
                "Call the built-in file_info tool exactly once with path "
                "panel/package.json."
            ),
            tools=[
                {
                    "type": "function",
                    "name": "file_info",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
        )

        resolved = server._stream_tool_call_early_stop_parser(request)

        assert isinstance(resolved, QwenToolParser)
        assert resolved.STREAM_STOPS_AFTER_COMPLETE_CALL is False
        assert resolved.stream_tool_calls_complete(
            "<tool_call><function=file_info>"
            "<parameter=path>panel/package.json</parameter>"
            "</function></tool_call>"
        )

    def test_qwen_ordinary_request_keeps_multi_call_stream_open(self, monkeypatch):
        from vmlx_engine import server
        from vmlx_engine.api.models import ResponsesRequest

        monkeypatch.setattr(server, "_tool_call_parser", "qwen")
        monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)
        request = ResponsesRequest(
            model="qwen-test",
            input="Use file_info when useful and continue with any other needed tools.",
            tools=[
                {
                    "type": "function",
                    "name": "file_info",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )

        assert server._stream_tool_call_early_stop_parser(request) is None

    # ── End-to-end streaming regression ─────────────────────────────────

    @pytest.mark.asyncio
    async def test_stream_stops_with_finish_reason_tool_calls(self, monkeypatch):
        """Regression for the live bug: a complete tool call arrives
        mid-stream, the model keeps talking — the stream must abort
        generation, end with finish_reason="tool_calls" (#46 contract:
        tool_calls data chunk then empty-delta finish chunk + [DONE]), and
        leak none of the post-call rambling."""
        from types import SimpleNamespace

        from vmlx_engine import server
        from vmlx_engine.api.models import ChatCompletionRequest, Message
        from vmlx_engine.engine.base import GenerationOutput

        ramble = [" RAMBLE"] * 40  # far past the grace window
        deltas = (
            ["I will check. ", "<|tool_call_start|>"]
            + ['[{"name": "get_weather", "arguments": {"location": "Paris"}}]']
            + ["<|tool_call_end|>"]
            + ramble
        )

        class _Engine:
            tokenizer = SimpleNamespace(has_thinking=False)

            def __init__(self):
                self.aborted: list[str] = []
                self.chunks_consumed = 0

            async def stream_chat(self, *, messages, **kwargs):
                text = ""
                for i, d in enumerate(deltas):
                    text += d
                    self.chunks_consumed += 1
                    yield GenerationOutput(
                        text=text,
                        new_text=d,
                        tokens=[i],
                        prompt_tokens=10,
                        completion_tokens=i + 1,
                        finished=(i == len(deltas) - 1),
                        finish_reason="length" if i == len(deltas) - 1 else None,
                    )

            async def abort_request(self, request_id):
                self.aborted.append(request_id)
                return True

        engine = _Engine()
        monkeypatch.setattr(server, "_default_timeout", 5.0)
        monkeypatch.setattr(server, "_model_name", "openPangu-2.0-Flash-JANG_2L")
        monkeypatch.setattr(server, "_model_path", None)
        monkeypatch.setattr(server, "_reasoning_parser", None)
        monkeypatch.setattr(server, "_tool_call_parser", "openpangu")
        monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)

        request = ChatCompletionRequest(
            model="openPangu-2.0-Flash-JANG_2L",
            messages=[Message(role="user", content="weather in Paris?")],
            stream=True,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
        )

        lines = []
        async for line in server.stream_chat_completion(
            engine,
            [m.model_dump(exclude_none=True) for m in request.messages],
            request,
            fastapi_request=None,
        ):
            lines.append(line)

        chunks = [
            json.loads(line.removeprefix("data: "))
            for line in lines
            if line.startswith("data: ") and line.strip() != "data: [DONE]"
        ]

        # Generation was actually stopped: engine aborted, stream not drained.
        assert engine.aborted, "engine.abort_request must be called"
        assert engine.chunks_consumed < len(deltas), (
            "stream must stop before max_tokens ramble is drained "
            f"(consumed {engine.chunks_consumed}/{len(deltas)})"
        )

        # #46 contract: tool_calls data chunk with finish_reason=null, then
        # empty-delta finish chunk with finish_reason="tool_calls".
        tc_chunks = [
            c
            for c in chunks
            if c.get("choices")
            and c["choices"][0].get("delta", {}).get("tool_calls")
        ]
        assert len(tc_chunks) == 1, f"expected 1 resolved tool_calls chunk, got {len(tc_chunks)}"
        data_chunk = tc_chunks[0]
        tc = data_chunk["choices"][0]["delta"]["tool_calls"][0]
        assert tc["id"].startswith("call_")
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "get_weather"
        assert json.loads(tc["function"]["arguments"]) == {"location": "Paris"}
        assert data_chunk["choices"][0]["delta"].get("role") == "assistant"
        assert data_chunk["choices"][0]["finish_reason"] is None

        # Simulate the official SDK's string-fragment accumulator. The final
        # reconstructed call id stays equal to the single call id, and the
        # first delta for index 0 carries the non-empty resolved tool name.
        reconstructed_id = ""
        for chunk in tc_chunks:
            delta_tc = chunk["choices"][0]["delta"]["tool_calls"][0]
            assert delta_tc["function"]["name"], "empty function.name breaks AI SDK clients (vmlx#434)"
            reconstructed_id += delta_tc.get("id") or ""
        assert reconstructed_id == tc["id"]

        finish_reasons = [
            c["choices"][0].get("finish_reason")
            for c in chunks
            if c.get("choices") and c["choices"][0].get("finish_reason")
        ]
        assert finish_reasons == ["tool_calls"], (
            f"stream must finish with tool_calls only, got {finish_reasons}"
        )

        # No post-call rambling leaks as visible content.
        contents = "".join(
            c["choices"][0]["delta"].get("content") or ""
            for c in chunks
            if c.get("choices")
        )
        assert "RAMBLE" not in contents
        assert lines[-1].strip() == "data: [DONE]"
