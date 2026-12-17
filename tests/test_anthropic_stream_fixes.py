"""Anthropic /v1/messages streaming adapter coding-harness fixes (2026-06-22).

Covers: (1) stop_reason=tool_use authoritative on finish_reason==tool_calls,
(2) signature_delta emitted for thinking blocks, (3) mid-stream error -> error event.
"""
import json
from types import SimpleNamespace

import pytest

from vmlx_engine.api.anthropic_adapter import AnthropicStreamAdapter


def _chunk(delta, finish=None):
    return "data: " + json.dumps({
        "id": "chatcmpl-x", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }) + "\n\n"


def _run(chunks):
    a = AnthropicStreamAdapter("test-model", "msg_test")
    out = []
    for c in chunks:
        out += a.process_chunk(c)
    out += a.finalize()
    return out, a


def _types(events):
    types = []
    for e in events:
        for line in e.splitlines():
            if line.startswith("data: "):
                try:
                    d = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                t = d.get("delta", {}).get("type") if d.get("type") == "content_block_delta" else d.get("type")
                types.append(t)
    return types


def _data(events):
    rows = []
    for event in events:
        for line in event.splitlines():
            if line.startswith("data: "):
                rows.append(json.loads(line[6:]))
    return rows


def _assert_balanced_monotonic_blocks(rows):
    active_index = None
    started_indices = []
    stopped_indices = []
    for row in rows:
        if row.get("type") == "content_block_start":
            assert active_index is None, (
                f"content block {row['index']} opened while {active_index} was active"
            )
            active_index = row["index"]
            started_indices.append(active_index)
        elif row.get("type") == "content_block_delta":
            assert row["index"] == active_index, (
                f"delta index {row['index']} does not match active block {active_index}"
            )
        elif row.get("type") == "content_block_stop":
            assert row["index"] == active_index, (
                f"stop index {row['index']} does not match active block {active_index}"
            )
            stopped_indices.append(row["index"])
            active_index = None

    assert active_index is None
    assert started_indices == list(range(len(started_indices)))
    assert stopped_indices == started_indices


def test_stop_reason_tool_use_when_finish_is_tool_calls():
    # reasoning, then text, then a tool call with finish_reason=tool_calls
    events, _ = _run([
        _chunk({"role": "assistant"}),
        _chunk({"reasoning_content": "let me think "}),
        _chunk({"reasoning_content": "about it"}),
        _chunk({"content": "I'll call a tool."}),
        _chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}}]},
               finish="tool_calls"),
    ])
    # find message_delta stop_reason
    stop = None
    for e in events:
        for line in e.splitlines():
            if line.startswith("data: "):
                d = json.loads(line[6:])
                if d.get("type") == "message_delta":
                    stop = d["delta"]["stop_reason"]
    assert stop == "tool_use", f"expected tool_use, got {stop}"


def test_open_tool_block_does_not_hide_token_budget_exhaustion():
    events, _ = _run([
        _chunk({"role": "assistant"}),
        _chunk({"tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": {"name": "record_payload", "arguments": '{"flag":false}'},
        }]}),
        _chunk({}, finish="length"),
    ])
    payloads = [json.loads(line[6:]) for event in events for line in event.splitlines()
                if line.startswith("data: ")]
    assert [p["delta"]["stop_reason"] for p in payloads
            if p.get("type") == "message_delta"] == ["max_tokens"]
    assert sum(p.get("type") == "content_block_stop" for p in payloads) == 1
    assert sum(p.get("type") == "message_stop" for p in payloads) == 1


def test_signature_delta_emitted_for_thinking():
    events, _ = _run([
        _chunk({"role": "assistant"}),
        _chunk({"reasoning_content": "deep thought"}),
        _chunk({"content": "answer"}),
    ])
    ts = _types(events)
    assert "signature_delta" in ts, f"no signature_delta in {ts}"
    # signature must precede the thinking block's content_block_stop
    assert "thinking_delta" in ts


def test_signature_delta_when_thinking_closed_at_finalize():
    # thinking only, no following text -> closed at finalize, must still sign
    events, _ = _run([
        _chunk({"role": "assistant"}),
        _chunk({"reasoning_content": "only thinking"}),
    ], )
    ts = _types(events)
    assert "signature_delta" in ts, f"no signature_delta in {ts}"


def test_mid_stream_error_emits_error_event():
    a = AnthropicStreamAdapter("test-model", "msg_test")
    out = []
    out += a.process_chunk(_chunk({"role": "assistant"}))
    out += a.process_chunk("data: " + json.dumps({"error": {"type": "overloaded_error", "message": "boom"}}) + "\n\n")
    out += a.finalize()
    saw_error = any('"type": "error"' in e and "boom" in e for e in out)
    assert saw_error, f"no error event in {out}"
    # finalize must not append a normal message_delta after error
    assert not any("message_delta" in e for e in out), "message_delta emitted after error"


def test_split_tool_id_then_name_never_opens_empty_anthropic_name():
    """Buffer vMLX's id-first tool delta until the required name arrives."""
    adapter = AnthropicStreamAdapter("test-model", "msg_test")

    first = adapter.process_chunk(_chunk({
        "tool_calls": [{
            "index": 0,
            "id": "call_split",
            "type": "function",
            "function": {"name": "", "arguments": ""},
        }]
    }))
    assert not any('"type": "tool_use"' in event for event in first)

    second = adapter.process_chunk(_chunk({
        "tool_calls": [{
            "index": 0,
            "function": {
                "name": "file_info",
                "arguments": '{"path":"panel/package.json"}',
            },
        }]
    }, finish="tool_calls"))
    final = adapter.finalize()
    wire = "".join(first + second + final)

    assert '"type": "tool_use"' in wire
    assert '"id": "call_split"' in wire
    assert '"name": "file_info"' in wire
    assert '"name": ""' not in wire
    assert '"partial_json": "{\\"path\\":\\"panel/package.json\\"}"' in wire
    assert '"stop_reason": "tool_use"' in wire


def test_text_then_late_reasoning_then_final_text_has_distinct_balanced_blocks():
    """Gemma-style late thought must not overlap or reuse the visible text block."""
    adapter = AnthropicStreamAdapter("test-model", "msg_test")
    events = []
    events += adapter.process_chunk(_chunk({"content": "Visible first."}))
    events += adapter.process_chunk(_chunk({"reasoning_content": "Late thought."}))
    events += adapter.process_chunk(_chunk({"content": "Visible final."}, finish="stop"))
    events += adapter.finalize()

    # Stream finalization is terminal and must not emit a second message_stop.
    assert adapter.finalize() == []

    rows = _data(events)
    _assert_balanced_monotonic_blocks(rows)
    starts = [
        (row["index"], row["content_block"]["type"])
        for row in rows
        if row.get("type") == "content_block_start"
    ]
    assert starts == [(0, "text"), (1, "thinking"), (2, "text")]
    assert [
        row["delta"]["thinking"]
        for row in rows
        if row.get("delta", {}).get("type") == "thinking_delta"
    ] == ["Late thought."]
    assert [
        row["delta"]["text"]
        for row in rows
        if row.get("delta", {}).get("type") == "text_delta"
    ] == ["Visible first.", "Visible final."]
    assert sum(row.get("type") == "message_stop" for row in rows) == 1


def test_text_then_late_reasoning_then_tool_has_balanced_monotonic_blocks():
    """A late thought before a tool must close text and thinking in order."""
    events, _ = _run([
        _chunk({"content": "I need to inspect the file."}),
        _chunk({"reasoning_content": "Use the supplied tool."}),
        _chunk({
            "tool_calls": [{
                "index": 0,
                "id": "call_late",
                "type": "function",
                "function": {
                    "name": "file_info",
                    "arguments": '{"path":"panel/package.json"}',
                },
            }]
        }, finish="tool_calls"),
    ])

    rows = _data(events)
    _assert_balanced_monotonic_blocks(rows)
    starts = [
        (row["index"], row["content_block"]["type"])
        for row in rows
        if row.get("type") == "content_block_start"
    ]
    assert starts == [(0, "text"), (1, "thinking"), (2, "tool_use")]
    assert [
        row["delta"]["partial_json"]
        for row in rows
        if row.get("delta", {}).get("type") == "input_json_delta"
    ] == ['{"path":"panel/package.json"}']
    message_deltas = [row for row in rows if row.get("type") == "message_delta"]
    assert [row["delta"]["stop_reason"] for row in message_deltas] == ["tool_use"]
    assert sum(row.get("type") == "message_stop" for row in rows) == 1


@pytest.mark.asyncio
async def test_non_stream_messages_merges_split_tool_id_and_name(monkeypatch):
    """The non-stream /v1/messages adapter must mirror streaming tool merging."""
    import vmlx_engine.server as server

    async def fake_stream_chat_completion(*args, **kwargs):
        first = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_split",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
        second = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "file_info",
                                    "arguments": '{"path":"panel/package.json"}',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        }
        yield "data: " + json.dumps(first) + "\n\n"
        yield "data: " + json.dumps(second) + "\n\n"
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(server, "stream_chat_completion", fake_stream_chat_completion)
    monkeypatch.setattr(server, "_model_name", "split-tool-test")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_reasoning_parser", None)

    monkeypatch.setattr(
        server,
        "get_engine",
        lambda: SimpleNamespace(
            tokenizer=SimpleNamespace(has_thinking=False),
            is_mllm=False,
        ),
    )

    class _Request:
        async def json(self):
            return {
                "model": "split-tool-test",
                "messages": [{"role": "user", "content": "call file_info"}],
                "stream": False,
                "tools": [
                    {
                        "name": "file_info",
                        "input_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                        },
                    }
                ],
            }

    response = await server.create_anthropic_message(_Request())

    tool_blocks = [item for item in response["content"] if item.get("type") == "tool_use"]
    assert tool_blocks == [
        {
            "type": "tool_use",
            "id": "call_split",
            "name": "file_info",
            "input": {"path": "panel/package.json"},
        }
    ]
    assert response["stop_reason"] == "tool_use"


def test_to_anthropic_response_handles_null_fields_dict_args_non_dict_json_and_nan():
    """Null OpenAI fields, dict/non-dict/NaN arguments, and stop+tool_calls never crash or violate schema."""
    from vmlx_engine.api.anthropic_adapter import to_anthropic_response

    null_resp = to_anthropic_response(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hi", "tool_calls": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": None,
        },
        "test-model",
    )
    assert null_resp["content"] == [{"type": "text", "text": "hi"}]
    assert null_resp["stop_reason"] == "end_turn"
    assert null_resp["usage"] == {"input_tokens": 0, "output_tokens": 0}

    none_tokens = to_anthropic_response(
        {
            "choices": [{"message": None, "finish_reason": None}],
            "usage": {
                "prompt_tokens": None,
                "completion_tokens": None,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
        },
        "test-model",
    )
    assert none_tokens["usage"]["input_tokens"] == 0
    assert none_tokens["usage"]["output_tokens"] == 0
    assert none_tokens["usage"]["cache_read_input_tokens"] == 5

    tool_resp = to_anthropic_response(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "c_none", "function": {"name": "a", "arguments": None}},
                            {"id": "c_empty", "function": {"name": "b", "arguments": ""}},
                            {"id": "c_dict", "function": {"name": "c", "arguments": {"k": "v"}}},
                            {"id": "c_list", "function": {"name": "d", "arguments": "[1, 2]"}},
                            {"id": "c_nan_str", "function": {"name": "e", "arguments": '{"x": NaN}'}},
                            {"id": "c_nan_dict", "function": {"name": "f", "arguments": {"x": float("nan")}}},
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
        },
        "test-model",
    )
    assert tool_resp["stop_reason"] == "tool_use"
    assert [(b["id"], b["input"]) for b in tool_resp["content"]] == [
        ("c_none", {}),
        ("c_empty", {}),
        ("c_dict", {"k": "v"}),
        ("c_list", {}),
        ("c_nan_str", {}),
        ("c_nan_dict", {}),
    ]
    # Output must be strictly RFC 8259 serializable.
    json.dumps(tool_resp, allow_nan=False)

    # Budget exhaustion still takes precedence over tool_use.
    length_resp = to_anthropic_response(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{"id": "c1", "function": {"name": "a", "arguments": "{}"}}],
                    },
                    "finish_reason": "length",
                }
            ],
        },
        "test-model",
    )
    assert length_resp["stop_reason"] == "max_tokens"


def test_stream_preserves_tool_use_stop_reason_after_trailing_text_or_notice():
    """Closing a tool_use block via trailing text or a warnings notice must still emit stop_reason=tool_use."""
    events, _ = _run([
        _chunk({
            "tool_calls": [{
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q":"x"}'},
            }]
        }),
        _chunk({"content": "Trailing note."}),
        "data: " + json.dumps({"choices": [], "warnings": ["truncated tail"]}) + "\n\n",
        _chunk({}, finish="stop"),
    ])
    rows = _data(events)
    _assert_balanced_monotonic_blocks(rows)
    stops = [row["delta"]["stop_reason"] for row in rows if row.get("type") == "message_delta"]
    assert stops == ["tool_use"]


def test_stream_tolerates_null_tool_calls_null_usage_non_dict_chunks_and_empty_warnings():
    """Null delta fields, null usage counts, non-dict JSON chunks, and blank warnings never crash."""
    events, _ = _run([
        _chunk({"content": "Hello", "tool_calls": None}),
        _chunk(None),
        "data: " + json.dumps(["not", "a", "dict"]) + "\n\n",
        "data: " + json.dumps({"choices": [], "warnings": ["", None]}) + "\n\n",
        "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": None, "completion_tokens": None}}) + "\n\n",
        _chunk({}, finish="stop"),
    ])
    rows = _data(events)
    _assert_balanced_monotonic_blocks(rows)
    texts = [row["delta"]["text"] for row in rows if row.get("delta", {}).get("type") == "text_delta"]
    assert texts == ["Hello"]
    stops = [row["delta"]["stop_reason"] for row in rows if row.get("type") == "message_delta"]
    assert stops == ["end_turn"]


def test_stream_preserves_parallel_tool_call_order_when_earlier_call_omits_id():
    """An earlier pending tool call with a name (missing id) flushes before a later index opens."""
    events, _ = _run([
        _chunk({
            "tool_calls": [{
                "index": 0,
                "function": {"name": "first_tool", "arguments": '{"a":1}'},
            }]
        }),
        _chunk({
            "tool_calls": [{
                "index": 1,
                "id": "call_second",
                "function": {"name": "second_tool", "arguments": '{"b":2}'},
            }]
        }, finish="tool_calls"),
    ])
    rows = _data(events)
    _assert_balanced_monotonic_blocks(rows)
    starts = [
        (row["index"], row["content_block"]["name"], row["content_block"]["id"])
        for row in rows
        if row.get("type") == "content_block_start"
    ]
    assert [(idx, name) for idx, name, _ in starts] == [(0, "first_tool"), (1, "second_tool")]
    assert starts[0][2].startswith("toolu_")
    assert starts[1][2] == "call_second"
    stops = [row["delta"]["stop_reason"] for row in rows if row.get("type") == "message_delta"]
    assert stops == ["tool_use"]


def test_request_conversion_handles_null_text_blocks_and_null_tool_use_input():
    """Null text blocks and tool_use input=None convert to valid ChatCompletionRequest objects."""
    from vmlx_engine.api.anthropic_adapter import AnthropicRequest, to_chat_completion

    req = AnthropicRequest(
        model="test-model",
        system=[{"type": "text", "text": None}, {"type": "text", "text": "System ok"}],
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": None},
                    {"type": "tool_use", "id": "toolu_1", "name": "ping", "input": None},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": None},
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": [{"type": "text", "text": None}, {"type": "text", "text": "pong"}],
                    },
                    {"type": "text", "text": None},
                    {"type": "text", "text": "Continue"},
                ],
            },
        ],
    )
    chat_req = to_chat_completion(req)
    assert chat_req.messages[0].role == "system"
    assert chat_req.messages[0].content == "System ok"
    assert chat_req.messages[1].role == "assistant"
    assert chat_req.messages[1].tool_calls[0]["function"]["arguments"] == "{}"
    assert chat_req.messages[2].role == "tool"
    assert chat_req.messages[2].content == ""
    assert chat_req.messages[3].role == "tool"
    assert chat_req.messages[3].content == "pong"
    assert chat_req.messages[4].role == "user"
    assert chat_req.messages[4].content == "Continue"


def test_post_merge_anthropic_hardening_null_index_dict_args_and_nan_input():
    """Post-PR #432 audit: index=None, dict streaming arguments, and NaN input dicts never crash or emit single-quoted JSON."""
    from vmlx_engine.api.anthropic_adapter import _encode_tool_input

    # _encode_tool_input must sanitize non-finite dicts instead of raising ValueError
    assert _encode_tool_input({"x": float("nan")}) == "{}"
    assert _encode_tool_input({"x": float("inf")}) == "{}"
    assert _encode_tool_input({"ok": 1}) == '{"ok": 1}'

    # Streaming chunks with index=None and dict arguments must produce valid JSON string partial_json
    events, _ = _run([
        _chunk({
            "tool_calls": [{
                "index": None,
                "id": "call_null_idx",
                "function": {"name": "calc", "arguments": {"a": 1, "b": "hi"}},
            }]
        }),
        _chunk({
            "tool_calls": [{
                "index": 1,
                "id": "call_second",
                "function": {"name": "echo", "arguments": {"msg": "ok"}},
            }]
        }, finish="tool_calls"),
    ])
    rows = _data(events)
    _assert_balanced_monotonic_blocks(rows)
    partials = [
        row["delta"]["partial_json"]
        for row in rows
        if row.get("delta", {}).get("type") == "input_json_delta"
    ]
    assert partials == ['{"a": 1, "b": "hi"}', '{"msg": "ok"}']
    for p in partials:
        assert isinstance(json.loads(p), dict)
