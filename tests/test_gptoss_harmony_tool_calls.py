# SPDX-License-Identifier: Apache-2.0
"""Regression tests for GPT-OSS native Harmony commentary tool calls (issue #423).

Covers:
  - GptOssReasoningParser preserving `<|channel|>commentary` tool calls (both
    `to=functions.<name> code{...}` and `<|constrain|>json<|message|>{...}<|call|>`,
    plus recipient-before-channel `<|start|>assistant to=...<|channel|>commentary`)
    across non-streaming and chunked streaming without mid-stream text leaks.
  - Glm47ToolParser and generic parse_tool_calls decoding Harmony calls with
    `functions.` namespace normalization, nested structured JSON arguments,
    multiple tool calls, `<|call|>`/`<|end|>`/`<|return|>` terminators, and
    fail-closed handling of unavailable tools.
  - End-to-end Chat Completions and Responses API (streaming & non-streaming)
    plus multi-step tool-call -> tool-result -> final-answer agent execution.
"""

import json
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# 1. GptOssReasoningParser unit tests (non-streaming & streaming)
# ---------------------------------------------------------------------------


class TestGptOssCommentaryToolCalls:
    def _parser(self, *, harmony_active: bool = False):
        from vmlx_engine.reasoning.gptoss_parser import GptOssReasoningParser

        p = GptOssReasoningParser()
        p.reset_state(harmony_active=harmony_active)
        return p

    def test_issue_423_exact_commentary_code_call_preserved(self):
        """Exact raw output from issue #423 must preserve the commentary tool call."""
        raw = (
            "We need to call get_version.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.get_version code{}"
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "We need to call get_version."
        assert content == "to=functions.get_version code{}"

    def test_official_harmony_constrain_message_call_preserved(self):
        raw = (
            "<|channel|>analysis<|message|>Run swift --version first.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.run_shell "
            '<|constrain|>json<|message|>{"command": "swift --version"}<|call|>'
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "Run swift --version first."
        assert content == (
            'to=functions.run_shell <|constrain|>json<|message|>{"command": "swift --version"}'
        )

    def test_recipient_before_channel_commentary_preserved(self):
        """Harmony also allows `<|start|>assistant to=functions.fn<|channel|>commentary ...`."""
        raw = (
            "<|channel|>analysis<|message|>Check cwd.<|end|>"
            "<|start|>assistant to=functions.run_shell<|channel|>commentary "
            '<|constrain|>json<|message|>{"command": "pwd"}<|call|>'
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "Check cwd."
        assert content == (
            'to=functions.run_shell <|constrain|>json<|message|>{"command": "pwd"}'
        )

    def test_recipient_before_channel_without_preceding_analysis(self):
        raw = (
            "<|start|>assistant to=functions.get_version<|channel|>commentary "
            'code{}<|call|>'
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning is None
        assert content == "to=functions.get_version code{}"

    def test_multiple_commentary_calls_in_single_turn(self):
        raw = (
            "<|channel|>analysis<|message|>Run two checks.<|end|>"
            '<|start|>assistant<|channel|>commentary to=functions.run_shell code{"command": "swift --version"}<|call|>'
            '<|start|>assistant<|channel|>commentary to=functions.read_file '
            '<|constrain|>json<|message|>{"path": "Package.swift", "lines": {"start": 1, "end": 20}}<|call|>'
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "Run two checks."
        assert content is not None
        assert 'to=functions.run_shell code{"command": "swift --version"}' in content
        assert 'to=functions.read_file <|constrain|>json<|message|>{"path": "Package.swift", "lines": {"start": 1, "end": 20}}' in content

    def test_commentary_call_preserves_protocol_words_in_json_arguments(self):
        """_clean_protocol_residue must not corrupt words like 'assistant final' inside JSON args."""
        raw = (
            "<|channel|>analysis<|message|>Write the summary.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.write_file "
            'code{"path": "notes.txt", "content": "assistant final analysis {ok}"}<|call|>'
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "Write the summary."
        assert content == (
            'to=functions.write_file code{"path": "notes.txt", "content": "assistant final analysis {ok}"}'
        )

    def test_final_channel_strips_harmony_return_token(self):
        raw = (
            "<|channel|>analysis<|message|>The tool returned Swift 6.2.4.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Apple Swift version 6.2.4<|return|>"
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "The tool returned Swift 6.2.4."
        assert content == "Apple Swift version 6.2.4"

    def test_commentary_after_final_channel_is_still_ignored(self):
        """Second-cycle guard: commentary after a completed final channel must not leak."""
        raw = (
            "<|channel|>analysis<|message|>First.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Done.<|return|>"
            "<|start|>assistant<|channel|>commentary to=functions.get_version code{}<|call|>"
        )
        reasoning, content = self._parser().extract_reasoning(raw)
        assert reasoning == "First."
        assert content == "Done."

    def test_streaming_holds_in_flight_commentary_tool_call_until_complete(self):
        """Mid-stream chunks inside `<|channel|>commentary to=...` must not leak partial `to=` text."""
        raw = (
            "We need to call get_version.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.get_version code{}"
        )
        parser = self._parser(harmony_active=True)
        acc = ""
        reasoning_deltas: list[str] = []
        mid_content_deltas: list[str] = []
        final_content_deltas: list[str] = []

        step = 4
        chunks = [raw[i : i + step] for i in range(0, len(raw), step)]
        for i, chunk in enumerate(chunks):
            prev = acc
            acc += chunk
            done = i == len(chunks) - 1
            delta = parser.extract_reasoning_streaming(prev, acc, chunk, finished=done)
            if delta:
                if delta.reasoning:
                    reasoning_deltas.append(delta.reasoning)
                if delta.content:
                    if done:
                        final_content_deltas.append(delta.content)
                    else:
                        mid_content_deltas.append(delta.content)

        assert "".join(reasoning_deltas) == "We need to call get_version."
        assert mid_content_deltas == [], f"partial Harmony call leaked mid-stream: {mid_content_deltas!r}"
        assert "".join(final_content_deltas) == "to=functions.get_version code{}"

    def test_streaming_multiple_commentary_calls_with_call_delimiters(self):
        raw = (
            "<|channel|>analysis<|message|>Step 1.<|end|>"
            '<|start|>assistant<|channel|>commentary to=functions.a code{"x": 1}<|call|>'
            '<|start|>assistant<|channel|>commentary to=functions.b code{"y": {"z": [2, 3]}}<|call|>'
        )
        parser = self._parser(harmony_active=True)
        acc = ""
        reasoning_deltas: list[str] = []
        content_deltas: list[str] = []
        chunks = [raw[i : i + 5] for i in range(0, len(raw), 5)]
        for i, chunk in enumerate(chunks):
            prev = acc
            acc += chunk
            delta = parser.extract_reasoning_streaming(
                prev, acc, chunk, finished=(i == len(chunks) - 1)
            )
            if delta:
                if delta.reasoning:
                    reasoning_deltas.append(delta.reasoning)
                if delta.content:
                    content_deltas.append(delta.content)
        assert "".join(reasoning_deltas) == "Step 1."
        combined = "".join(content_deltas)
        assert 'to=functions.a code{"x": 1}' in combined
        assert 'to=functions.b code{"y": {"z": [2, 3]}}' in combined


# ---------------------------------------------------------------------------
# 2. Glm47ToolParser & parse_tool_calls Harmony extraction tests
# ---------------------------------------------------------------------------


class TestHarmonyToolCallExtraction:
    def test_glm47_parses_harmony_code_format_and_strips_functions_prefix(self):
        from vmlx_engine.tool_parsers.glm47_tool_parser import Glm47ToolParser

        parser = Glm47ToolParser(tokenizer=None)
        req = {
            "tools": [
                {"type": "function", "function": {"name": "get_version", "parameters": {"type": "object", "properties": {}}}}
            ]
        }
        out = parser.extract_tool_calls("to=functions.get_version code{}", request=req)
        assert out.tools_called is True
        assert out.content is None
        assert len(out.tool_calls) == 1
        assert out.tool_calls[0]["name"] == "get_version"
        assert json.loads(out.tool_calls[0]["arguments"]) == {}

    def test_glm47_parses_harmony_constrain_nested_json_and_multiple_calls(self):
        from vmlx_engine.tool_parsers.glm47_tool_parser import Glm47ToolParser

        parser = Glm47ToolParser(tokenizer=None)
        req = {
            "tools": [
                {"type": "function", "function": {"name": "run_shell", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}},
            ]
        }
        text = (
            'to=functions.run_shell <|constrain|>json<|message|>{"command": "swift --version", "env": {"A": "1"}}<|call|>\n'
            'to=functions.write_file code{"path": "t.py", "content": "example: to=functions.run_shell code{}"}<|call|>'
        )
        out = parser.extract_tool_calls(text, request=req)
        assert out.tools_called is True
        assert out.content is None
        assert len(out.tool_calls) == 2
        assert out.tool_calls[0]["name"] == "run_shell"
        assert json.loads(out.tool_calls[0]["arguments"]) == {
            "command": "swift --version",
            "env": {"A": "1"},
        }
        assert out.tool_calls[1]["name"] == "write_file"
        assert json.loads(out.tool_calls[1]["arguments"]) == {
            "path": "t.py",
            "content": "example: to=functions.run_shell code{}",
        }

    def test_parse_tool_calls_handles_harmony_variants_and_nested_args(self):
        from vmlx_engine.api.tool_calling import parse_tool_calls

        text = (
            'to=functions.run_shell code{"cmd": "echo hi", "opts": {"cwd": "/tmp", "nested": {"k": [1, 2]}}}<|call|>\n'
            'to=functions.get_version<|message|>{}<|call|>'
        )
        cleaned, calls = parse_tool_calls(text)
        assert cleaned == ""
        assert calls is not None and len(calls) == 2
        assert calls[0].function.name == "run_shell"
        assert json.loads(calls[0].function.arguments) == {
            "cmd": "echo hi",
            "opts": {"cwd": "/tmp", "nested": {"k": [1, 2]}},
        }
        assert calls[1].function.name == "get_version"
        assert json.loads(calls[1].function.arguments) == {}

    def test_glm47_preserves_literal_functions_prefixed_tool_if_declared(self):
        from vmlx_engine.tool_parsers.glm47_tool_parser import Glm47ToolParser

        parser = Glm47ToolParser(tokenizer=None)
        req = {
            "tools": [
                {"type": "function", "function": {"name": "functions.custom", "parameters": {"type": "object"}}}
            ]
        }
        out = parser.extract_tool_calls('to=functions.custom code{"k": 1}', request=req)
        assert out.tools_called is True
        assert out.tool_calls[0]["name"] == "functions.custom"
        assert json.loads(out.tool_calls[0]["arguments"]) == {"k": 1}

    def test_glm47_streaming_parses_harmony_tool_call(self):
        from vmlx_engine.tool_parsers.glm47_tool_parser import Glm47ToolParser

        parser = Glm47ToolParser(tokenizer=None)
        req = {
            "tools": [
                {"type": "function", "function": {"name": "get_version", "parameters": {"type": "object"}}}
            ]
        }
        head = "to=functions.get_version code"
        tail = "{}"
        assert parser.extract_tool_calls_streaming("", head, head, request=req) is None
        out = parser.extract_tool_calls_streaming(head, head + tail, tail, request=req)
        assert out is not None and "tool_calls" in out
        assert out["tool_calls"][0]["function"]["name"] == "get_version"
        assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {}


# ---------------------------------------------------------------------------
# 3. End-to-end server tests: Chat Completions & Responses (stream, non-stream, multi-step)
# ---------------------------------------------------------------------------


def _patch_gptoss_server(monkeypatch, server, registry):
    from vmlx_engine.reasoning.gptoss_parser import GptOssReasoningParser

    cfg = SimpleNamespace(
        family_name="gpt_oss",
        supports_thinking=True,
        supports_instruct_mode=True,
        reasoning_parser="openai_gptoss",
        tool_parser="glm47",
        think_in_template=False,
        architecture_hints={},
    )
    monkeypatch.setattr(server, "_model_name", "mlx-community/gpt-oss-20b-MXFP4-Q4")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_default_enable_thinking", None)
    monkeypatch.setattr(server, "_reasoning_parser", GptOssReasoningParser())
    monkeypatch.setattr(server, "_reasoning_parser_disabled_explicitly", False)
    monkeypatch.setattr(server, "_tool_call_parser", "glm47")
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)
    monkeypatch.setattr(
        registry,
        "get_model_config_registry",
        lambda: SimpleNamespace(lookup=lambda key: cfg, get_tool_parser=lambda key: "glm47"),
    )


def _make_stream_engine(chunks: list[str], *, finish_reason: str = "stop"):
    from vmlx_engine.engine.base import GenerationOutput

    class FakeEngine:
        is_mllm = False
        model_name = "mlx-community/gpt-oss-20b-MXFP4-Q4"
        preserve_native_tool_format = True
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
                    prompt_tokens=24,
                    completion_tokens=i + 1,
                    finished=done,
                    finish_reason=finish_reason if done else None,
                )

        async def chat(self, **kwargs):
            full = "".join(chunks)
            return GenerationOutput(
                text=full,
                raw_text=full,
                new_text=full,
                prompt_tokens=24,
                completion_tokens=len(chunks),
                finished=True,
                finish_reason=finish_reason,
            )

    return FakeEngine()


@pytest.mark.asyncio
async def test_streaming_responses_issue_423_and_multi_step_agent_loop(monkeypatch):
    """End-to-end streaming Responses API: Turn 1 Harmony tool call -> Turn 2 final answer."""
    import vmlx_engine.model_config_registry as registry
    import vmlx_engine.server as server
    from vmlx_engine.api.models import ResponsesRequest

    _patch_gptoss_server(monkeypatch, server, registry)

    tools = [
        {
            "type": "function",
            "name": "run_shell",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "env": {"type": "object"},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        }
    ]

    # Turn 1: GPT-OSS emits Harmony reasoning + native commentary tool call with structured args
    turn1_raw = (
        "We need to run swift --version.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.run_shell "
        'code{"command": "swift --version", "env": {"LANG": "C"}}'
    )
    turn1_chunks = [turn1_raw[i : i + 7] for i in range(0, len(turn1_raw), 7)]
    req1 = ResponsesRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        input="Run swift --version using run_shell.",
        enable_thinking=True,
        max_output_tokens=256,
        stream=True,
        tools=tools,
    )
    events1 = []
    async for frame in server.stream_responses_api(
        _make_stream_engine(turn1_chunks),
        [{"role": "user", "content": req1.input}],
        req1,
    ):
        for line in frame.splitlines():
            if line.startswith("data: "):
                events1.append(json.loads(line[6:]))

    terminal1, = [
        e for e in events1 if e["type"] in ("response.completed", "response.failed", "response.incomplete")
    ]
    assert terminal1["type"] == "response.completed", f"unexpected terminal: {terminal1}"
    assert not any(e["type"] == "response.output_text.delta" for e in events1), (
        f"Harmony commentary call leaked into output_text.delta: {events1}"
    )
    output1 = terminal1["response"]["output"]
    calls1 = [item for item in output1 if item["type"] == "function_call"]
    assert len(calls1) == 1
    assert calls1[0]["name"] == "run_shell"
    assert json.loads(calls1[0]["arguments"]) == {
        "command": "swift --version",
        "env": {"LANG": "C"},
    }
    reason1, = [item for item in output1 if item["type"] == "reasoning"]
    assert reason1["summary"][0]["text"] == "We need to run swift --version."

    # Turn 2: Client returns tool output and model finishes in Harmony final channel
    turn2_raw = (
        "<|channel|>analysis<|message|>The command succeeded with Swift 6.2.4.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Apple Swift version 6.2.4<|return|>"
    )
    turn2_chunks = [turn2_raw[i : i + 6] for i in range(0, len(turn2_raw), 6)]
    turn2_messages = [
        {"role": "user", "content": req1.input},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": calls1[0]["call_id"],
                    "type": "function",
                    "function": {"name": calls1[0]["name"], "arguments": calls1[0]["arguments"]},
                }
            ],
        },
        {"role": "tool", "tool_call_id": calls1[0]["call_id"], "content": "Apple Swift version 6.2.4"},
    ]
    req2 = ResponsesRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        input="continue",
        enable_thinking=True,
        max_output_tokens=256,
        stream=True,
        tools=tools,
    )
    events2 = []
    async for frame in server.stream_responses_api(
        _make_stream_engine(turn2_chunks),
        turn2_messages,
        req2,
    ):
        for line in frame.splitlines():
            if line.startswith("data: "):
                events2.append(json.loads(line[6:]))

    terminal2, = [
        e for e in events2 if e["type"] in ("response.completed", "response.failed", "response.incomplete")
    ]
    assert terminal2["type"] == "response.completed"
    assert terminal2["response"]["output_text"] == "Apple Swift version 6.2.4"
    assert "<|return|>" not in terminal2["response"]["output_text"]
    reason2, = [item for item in terminal2["response"]["output"] if item["type"] == "reasoning"]
    assert reason2["summary"][0]["text"] == "The command succeeded with Swift 6.2.4."


@pytest.mark.asyncio
async def test_streaming_chat_completions_multiple_harmony_tool_calls(monkeypatch):
    """Streaming Chat Completions extracts multiple native Harmony calls without leaking text."""
    import vmlx_engine.model_config_registry as registry
    import vmlx_engine.server as server
    from vmlx_engine.api.models import ChatCompletionRequest

    _patch_gptoss_server(monkeypatch, server, registry)

    raw = (
        "Need version and listing.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_version code{}<|call|>"
        "<|start|>assistant<|channel|>commentary to=functions.list_files "
        '<|constrain|>json<|message|>{"path": ".", "recursive": false}<|call|>'
    )
    chunks = [raw[i : i + 6] for i in range(0, len(raw), 6)]
    request = ChatCompletionRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        messages=[{"role": "user", "content": "Check version and files."}],
        stream=True,
        enable_thinking=True,
        max_tokens=256,
        tools=[
            {"type": "function", "function": {"name": "get_version", "parameters": {"type": "object", "properties": {}}}},
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "recursive": {"type": "boolean"}},
                        "required": ["path"],
                    },
                },
            },
        ],
    )

    sse_chunks = []
    async for frame in server.stream_chat_completion(
        _make_stream_engine(chunks),
        [{"role": "user", "content": "Check version and files."}],
        request,
    ):
        for line in frame.splitlines():
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                sse_chunks.append(json.loads(line[6:]))

    leaked_content = "".join(
        (c["choices"][0].get("delta", {}).get("content") or "")
        for c in sse_chunks
        if c.get("choices")
    )
    assert leaked_content == "", f"Harmony tool syntax leaked into content: {leaked_content!r}"

    reasoning = "".join(
        (c["choices"][0].get("delta", {}).get("reasoning_content") or "")
        for c in sse_chunks
        if c.get("choices")
    )
    assert reasoning == "Need version and listing."

    finish_reasons = [
        c["choices"][0]["finish_reason"]
        for c in sse_chunks
        if c.get("choices") and c["choices"][0].get("finish_reason")
    ]
    assert finish_reasons == ["tool_calls"]

    # Reassemble OpenAI streaming tool_calls deltas by index
    assembled: dict[int, dict[str, str]] = {}
    for c in sse_chunks:
        if not c.get("choices"):
            continue
        for tc in c["choices"][0].get("delta", {}).get("tool_calls") or []:
            idx = tc["index"]
            entry = assembled.setdefault(idx, {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            entry["name"] += fn.get("name") or ""
            entry["arguments"] += fn.get("arguments") or ""

    assert len(assembled) == 2
    assert assembled[0]["name"] == "get_version"
    assert json.loads(assembled[0]["arguments"]) == {}
    assert assembled[1]["name"] == "list_files"
    assert json.loads(assembled[1]["arguments"]) == {"path": ".", "recursive": False}


def _response_payload(obj):
    if hasattr(obj, "body"):
        return json.loads(obj.body.decode("utf-8"))
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


@pytest.mark.asyncio
async def test_non_streaming_chat_and_responses_issue_423(monkeypatch):
    """Non-streaming Chat Completions and Responses API extract issue #423 Harmony tool calls."""
    import vmlx_engine.model_config_registry as registry
    import vmlx_engine.server as server
    from vmlx_engine.api.models import ChatCompletionRequest, ResponsesRequest

    _patch_gptoss_server(monkeypatch, server, registry)

    raw = (
        "We need to call get_version.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_version code{}"
    )
    fake_engine = _make_stream_engine([raw])
    monkeypatch.setattr(server, "_engine", fake_engine)

    # Non-streaming Chat Completions (Turn 1: tool call)
    chat_req = ChatCompletionRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        messages=[{"role": "user", "content": "Get version."}],
        stream=False,
        enable_thinking=True,
        max_tokens=128,
        tools=[
            {"type": "function", "function": {"name": "get_version", "parameters": {"type": "object", "properties": {}}}}
        ],
    )
    chat_data = _response_payload(await server.create_chat_completion(chat_req, fastapi_request=None))
    choice = chat_data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["reasoning_content"] == "We need to call get_version."
    assert not (choice["message"].get("content") or "").strip()
    tool_calls = choice["message"]["tool_calls"]
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_version"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {}

    # Non-streaming Chat Completions (Turn 2: tool result -> clean final answer)
    turn2_raw = (
        "<|channel|>analysis<|message|>Tool returned 6.2.4.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Swift 6.2.4<|return|>"
    )
    monkeypatch.setattr(server, "_engine", _make_stream_engine([turn2_raw]))
    chat_req2 = ChatCompletionRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        messages=[
            {"role": "user", "content": "Get version."},
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": tool_calls[0]["id"], "content": "6.2.4"},
        ],
        stream=False,
        enable_thinking=True,
        max_tokens=128,
        tools=chat_req.tools,
    )
    chat_data2 = _response_payload(await server.create_chat_completion(chat_req2, fastapi_request=None))
    choice2 = chat_data2["choices"][0]
    assert choice2["finish_reason"] == "stop"
    assert choice2["message"]["content"] == "Swift 6.2.4"
    assert choice2["message"]["reasoning_content"] == "Tool returned 6.2.4."

    # Non-streaming Responses API (Turn 1: tool call with exact issue #423 raw output)
    monkeypatch.setattr(server, "_engine", fake_engine)
    resp_req = ResponsesRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        input="Get version.",
        stream=False,
        enable_thinking=True,
        max_output_tokens=128,
        tools=[
            {"type": "function", "name": "get_version", "parameters": {"type": "object", "properties": {}}}
        ],
    )
    resp_data = _response_payload(await server.create_response(resp_req, fastapi_request=None))
    assert resp_data["status"] == "completed"
    fn_calls = [item for item in resp_data["output"] if item.get("type") == "function_call"]
    assert len(fn_calls) == 1
    assert fn_calls[0]["name"] == "get_version"
    assert json.loads(fn_calls[0]["arguments"]) == {}
    reasoning_items = [item for item in resp_data["output"] if item.get("type") == "reasoning"]
    assert len(reasoning_items) == 1
    assert reasoning_items[0]["summary"][0]["text"] == "We need to call get_version."


def test_unavailable_harmony_tool_call_fails_closed(monkeypatch):
    """Unavailable Harmony tool calls must not leak raw `to=functions...` as visible content."""
    import vmlx_engine.model_config_registry as registry
    import vmlx_engine.server as server
    from vmlx_engine.api.models import ChatCompletionRequest

    _patch_gptoss_server(monkeypatch, server, registry)
    req = ChatCompletionRequest(
        model="mlx-community/gpt-oss-20b-MXFP4-Q4",
        messages=[{"role": "user", "content": "Do something."}],
        tools=[
            {"type": "function", "function": {"name": "get_version", "parameters": {"type": "object", "properties": {}}}}
        ],
    )
    cleaned, calls = server._parse_tool_calls_with_parser(
        'to=functions.nonexistent_tool code{"x": 1}', req
    )
    assert calls is None
    assert cleaned == ""
