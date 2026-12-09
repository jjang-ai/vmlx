# SPDX-License-Identifier: Apache-2.0
"""Regression tests for AutoToolParser recovery, schema fidelity, and streaming.

Covers gaps when `--tool-call-parser auto` is selected:
  - Qwen3.6/3.8 doubled-wrapper `<function=function>` and miskeyed parameter
    recovery (related to #319) across both non-streaming and streaming chat paths.
  - Schema-aware string preservation in XML `<parameter=...>` arguments (must
    not coerce `"001"` / `"true"` to int/bool when schema declares `"string"`).
  - Forwarding `request` through `extract_tool_calls_streaming()` and delegated
    MiniMax / GLM-4.7 XML-arg / XML-function / Harmony native parsing.
  - Streaming buffering for `<minimax:tool_call>` and native Harmony tool calls.
"""

import json
from types import SimpleNamespace

import pytest

from vmlx_engine.tool_parsers.auto_tool_parser import AutoToolParser


class TestAutoToolParserRecoveryAndDialects:
    @pytest.fixture
    def parser(self):
        return AutoToolParser()

    def test_recovers_qwen36_doubled_wrapper_with_request_tools(self, parser):
        """Issue #319 repro shape under --tool-call-parser auto."""
        raw = (
            "<tool_call>\n"
            "<function=function>\n"
            "<function=read_file>\n"
            "<function=path>\n"
            "stock.csv\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        req = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ]
        }
        out = parser.extract_tool_calls(raw, request=req)
        assert out.tools_called is True
        assert len(out.tool_calls) == 1
        assert out.tool_calls[0]["name"] == "read_file"
        assert json.loads(out.tool_calls[0]["arguments"]) == {"path": "stock.csv"}

    def test_preserves_schema_declared_string_parameters_in_xml_function(self, parser):
        raw = (
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=id>\n001\n</parameter>\n"
            "<parameter=flag_text>\ntrue\n</parameter>\n"
            "<parameter=count>\n42\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        req = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "flag_text": {"type": "string"},
                                "count": {"type": "integer"},
                            },
                        },
                    },
                }
            ]
        }
        out = parser.extract_tool_calls(raw, request=req)
        assert out.tools_called is True
        assert json.loads(out.tool_calls[0]["arguments"]) == {
            "id": "001",
            "flag_text": "true",
            "count": 42,
        }

    def test_detects_glm47_xml_arg_format_with_schema(self, parser):
        raw = (
            "<tool_call>write_file\n"
            "<arg_key>code</arg_key><arg_value>0042</arg_value>\n"
            "<arg_key>mode</arg_key><arg_value>420</arg_value>\n"
            "</tool_call>"
        )
        req = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": {"type": "string"},
                                "mode": {"type": "integer"},
                            },
                        },
                    },
                }
            ]
        }
        out = parser.extract_tool_calls(raw, request=req)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "write_file"
        assert json.loads(out.tool_calls[0]["arguments"]) == {
            "code": "0042",
            "mode": 420,
        }

    def test_detects_harmony_native_tool_calls_and_strips_functions_prefix(self, parser):
        raw = (
            'to=functions.run_shell <|constrain|>json<|message|>'
            '{"command": "swift --version", "env": {"LANG": "C"}}<|call|>'
        )
        req = {
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "run_shell", "parameters": {"type": "object"}},
                }
            ]
        }
        out = parser.extract_tool_calls(raw, request=req)
        assert out.tools_called is True
        assert len(out.tool_calls) == 1
        assert out.tool_calls[0]["name"] == "run_shell"
        assert json.loads(out.tool_calls[0]["arguments"]) == {
            "command": "swift --version",
            "env": {"LANG": "C"},
        }

    def test_minimax_delegation_forwards_request_schema(self, parser):
        raw = (
            "<minimax:tool_call>\n"
            '<invoke name="write_file">\n'
            "<code>007</code>\n"
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        req = {
            "tools": [
                {
                    "type": "function",
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                }
            ]
        }
        out = parser.extract_tool_calls(raw, request=req)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "write_file"
        assert json.loads(out.tool_calls[0]["arguments"]) == {"code": "007"}

    def test_streaming_forwards_request_for_doubled_wrapper_recovery(self, parser):
        head = (
            "<tool_call>\n<function=function>\n<function=read_file>\n"
            "<function=path>\nstock.csv\n</parameter>\n"
        )
        tail = "</function>\n</tool_call>"
        req = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ]
        }
        assert parser.extract_tool_calls_streaming("", head, head, request=req) is None
        out = parser.extract_tool_calls_streaming(head, head + tail, tail, request=req)
        assert out is not None and "tool_calls" in out
        assert out["tool_calls"][0]["function"]["name"] == "read_file"
        assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {
            "path": "stock.csv"
        }

    def test_streaming_buffers_minimax_and_harmony_without_leaking_content(self, parser):
        mm_head = '<minimax:tool_call>\n<invoke name="get_weather">\n<parameter name="city">Tokyo</parameter>\n'
        mm_tail = "</invoke>\n</minimax:tool_call>"
        assert parser.extract_tool_calls_streaming("", mm_head, mm_head) is None
        mm_out = parser.extract_tool_calls_streaming(mm_head, mm_head + mm_tail, mm_tail)
        assert mm_out is not None
        assert mm_out["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(mm_out["tool_calls"][0]["function"]["arguments"]) == {"city": "Tokyo"}

        h_head = "to=functions.get_version code"
        h_tail = "{}"
        h_req = {"tools": [{"type": "function", "function": {"name": "get_version", "parameters": {"type": "object"}}}]}
        assert parser.extract_tool_calls_streaming("", h_head, h_head, request=h_req) is None
        h_out = parser.extract_tool_calls_streaming(h_head, h_head + h_tail, h_tail, request=h_req)
        assert h_out is not None
        assert h_out["tool_calls"][0]["function"]["name"] == "get_version"
        assert json.loads(h_out["tool_calls"][0]["function"]["arguments"]) == {}


@pytest.mark.asyncio
async def test_streaming_chat_completions_auto_parser_recovers_doubled_wrapper(monkeypatch):
    """End-to-end streaming /v1/chat/completions with --tool-call-parser auto (issue #319)."""
    import vmlx_engine.model_config_registry as registry
    import vmlx_engine.server as server
    from vmlx_engine.api.models import ChatCompletionRequest
    from vmlx_engine.engine.base import GenerationOutput
    from vmlx_engine.reasoning.qwen3_parser import Qwen3ReasoningParser

    raw = (
        "<think>Read stock.csv.</think>"
        "<tool_call>\n<function=function>\n<function=read_file>\n"
        "<function=path>\nstock.csv\n</parameter>\n</function>\n</tool_call>"
    )
    chunks = [raw[i : i + 9] for i in range(0, len(raw), 9)]

    class FakeEngine:
        tokenizer = SimpleNamespace(has_thinking=False)

        async def stream_chat(self, **kwargs):
            text = ""
            for i, delta in enumerate(chunks):
                text += delta
                done = i == len(chunks) - 1
                yield GenerationOutput(
                    text=text,
                    raw_text=text,
                    new_text=delta,
                    prompt_tokens=16,
                    completion_tokens=i + 1,
                    finished=done,
                    finish_reason="stop" if done else None,
                )

    cfg = SimpleNamespace(
        family_name="qwen3_5",
        supports_thinking=True,
        supports_instruct_mode=True,
        reasoning_parser="qwen3",
        tool_parser="auto",
        think_in_template=False,
        architecture_hints={},
    )
    monkeypatch.setattr(server, "_model_name", "auto-parser-test")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_default_enable_thinking", None)
    monkeypatch.setattr(server, "_reasoning_parser", Qwen3ReasoningParser())
    monkeypatch.setattr(server, "_reasoning_parser_disabled_explicitly", False)
    monkeypatch.setattr(server, "_tool_call_parser", "auto")
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)
    monkeypatch.setattr(
        registry,
        "get_model_config_registry",
        lambda: SimpleNamespace(lookup=lambda k: cfg, get_tool_parser=lambda k: "auto"),
    )

    request = ChatCompletionRequest(
        model="auto-parser-test",
        messages=[{"role": "user", "content": "Read stock.csv using read_file."}],
        stream=True,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
    )

    assembled: dict[int, dict[str, str]] = {}
    finish_reasons: list[str] = []
    async for frame in server.stream_chat_completion(
        FakeEngine(), [{"role": "user", "content": "Read stock.csv using read_file."}], request
    ):
        for line in frame.splitlines():
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                payload = json.loads(line[6:])
                if not payload.get("choices"):
                    continue
                choice = payload["choices"][0]
                if choice.get("finish_reason"):
                    finish_reasons.append(choice["finish_reason"])
                for tc in choice.get("delta", {}).get("tool_calls") or []:
                    entry = assembled.setdefault(tc["index"], {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    entry["name"] += fn.get("name") or ""
                    entry["arguments"] += fn.get("arguments") or ""

    assert finish_reasons == ["tool_calls"]
    assert len(assembled) == 1
    assert assembled[0]["name"] == "read_file"
    assert json.loads(assembled[0]["arguments"]) == {"path": "stock.csv"}
