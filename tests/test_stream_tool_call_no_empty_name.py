"""Regression tests for vmlx#434: streaming tool_calls must never open with an empty function.name.

Clients built on the Vercel AI SDK (@ai-sdk/openai-compatible: OpenCode, Cline)
latch `function.name` from the first `delta.tool_calls` chunk for each index.
Emitting a placeholder START chunk with `{"name": "", "arguments": ""}` causes
every streamed tool call to register as `""` and fail validation.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _read_tool_schema():
    return [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"filePath": {"type": "string"}},
                    "required": ["filePath"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List directory",
                "parameters": {
                    "type": "object",
                    "properties": {"dir": {"type": "string"}},
                    "required": ["dir"],
                },
            },
        },
    ]


async def _collect_stream(monkeypatch, deltas, *, reasoning_parser, tool_parser, model="Qwen3.5-9B-6bit"):
    import vmlx_engine.server as server
    from vmlx_engine.api.models import ChatCompletionRequest, Message
    from vmlx_engine.engine.base import GenerationOutput

    class _Engine:
        tokenizer = SimpleNamespace(has_thinking=bool(reasoning_parser))
        aborted = []

        async def stream_chat(self, *args, **kwargs):
            text = ""
            for i, d in enumerate(deltas):
                text += d
                yield GenerationOutput(
                    text=text,
                    new_text=d,
                    tokens=[i],
                    prompt_tokens=16,
                    completion_tokens=i + 1,
                    finished=(i == len(deltas) - 1),
                    finish_reason="stop" if i == len(deltas) - 1 else None,
                )

    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_model_name", model)
    monkeypatch.setattr(server, "_model_path", None)
    if isinstance(reasoning_parser, str):
        from vmlx_engine.reasoning import get_parser
        monkeypatch.setattr(server, "_reasoning_parser", get_parser(reasoning_parser)())
    else:
        monkeypatch.setattr(server, "_reasoning_parser", reasoning_parser)
    monkeypatch.setattr(server, "_tool_call_parser", tool_parser)
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)

    request = ChatCompletionRequest(
        model=model,
        messages=[Message(role="user", content="Read ./m.py")],
        stream=True,
        tools=_read_tool_schema(),
    )

    chunks = []
    done_seen = False
    async for line in server.stream_chat_completion(
        _Engine(),
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
    ):
        if line.strip() == "data: [DONE]":
            done_seen = True
        elif line.startswith("data: "):
            chunks.append(json.loads(line.removeprefix("data: ")))
    return chunks, done_seen


def _simulate_vercel_ai_sdk_capture(chunks):
    """Mirror @ai-sdk/openai-compatible: first delta per index locks id + function.name."""
    captured = {}
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            for tc in delta.get("tool_calls") or []:
                idx = tc["index"]
                fn = tc.get("function") or {}
                if idx not in captured:
                    captured[idx] = {
                        "id": tc.get("id", ""),
                        "type": tc.get("type", ""),
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", ""),
                    }
                else:
                    captured[idx]["arguments"] += fn.get("arguments", "")
    return captured


@pytest.mark.asyncio
async def test_qwen3_reasoning_plus_qwen3_coder_first_tool_delta_has_resolved_name(monkeypatch):
    """Exact Issue #434 repro: Qwen3 reasoning parser + qwen3_coder XML tool parser."""
    deltas = [
        "<think>Let me inspect ./m.py.</think>\n",
        "<tool_call>\n",
        "<function=read>\n",
        "<parameter=filePath>./m.py</parameter>\n",
        "</function>\n",
        "</tool_call>",
    ]
    chunks, done_seen = await _collect_stream(
        monkeypatch, deltas, reasoning_parser="qwen3", tool_parser="qwen3_coder"
    )
    assert done_seen is True

    all_tc_deltas = [
        tc
        for chunk in chunks
        for choice in chunk.get("choices") or []
        for tc in (choice.get("delta") or {}).get("tool_calls") or []
    ]
    assert len(all_tc_deltas) == 1
    assert all(tc["function"]["name"] for tc in all_tc_deltas), (
        f"Empty function.name emitted in streaming tool_calls: {all_tc_deltas}"
    )

    captured = _simulate_vercel_ai_sdk_capture(chunks)
    assert captured[0]["name"] == "read"
    assert captured[0]["id"].startswith("call_")
    assert captured[0]["type"] == "function"
    assert json.loads(captured[0]["arguments"]) == {"filePath": "./m.py"}

    finish_reasons = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices") or []
        if choice.get("finish_reason") is not None
    ]
    assert finish_reasons == ["tool_calls"]


@pytest.mark.asyncio
async def test_no_reasoning_parser_branch_multi_tool_calls_have_non_empty_first_names(monkeypatch):
    """No-reasoning-parser branch with multiple parallel tool calls."""
    deltas = [
        "<tool_call>\n",
        "<function=read><parameter=filePath>./a.py</parameter></function>\n",
        "</tool_call>\n",
        "<tool_call>\n",
        "<function=list_dir><parameter=dir>.</parameter></function>\n",
        "</tool_call>",
    ]
    chunks, done_seen = await _collect_stream(
        monkeypatch, deltas, reasoning_parser=None, tool_parser="qwen3_coder"
    )
    assert done_seen is True

    all_tc_deltas = [
        tc
        for chunk in chunks
        for choice in chunk.get("choices") or []
        for tc in (choice.get("delta") or {}).get("tool_calls") or []
    ]
    assert len(all_tc_deltas) == 2
    assert all(tc["function"]["name"] for tc in all_tc_deltas)

    captured = _simulate_vercel_ai_sdk_capture(chunks)
    assert captured[0]["name"] == "read"
    assert json.loads(captured[0]["arguments"]) == {"filePath": "./a.py"}
    assert captured[1]["name"] == "list_dir"
    assert json.loads(captured[1]["arguments"]) == {"dir": "."}
    assert captured[0]["id"] != captured[1]["id"]
