# SPDX-License-Identifier: Apache-2.0
"""Regression tests for OpenAI /v1/responses replay parity and input hardening."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vmlx_engine import server
from vmlx_engine.api.models import ContentPart, Message
from vmlx_engine.engine.base import GenerationOutput


def _make_fake_engine(captured: dict, response_text: str = "ok"):
    class FakeEngine:
        tokenizer = SimpleNamespace(has_thinking=False)
        is_mllm = False
        preserve_native_tool_format = False

        async def chat(self, messages, **kwargs):
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return GenerationOutput(
                text=response_text,
                tokens=[1],
                prompt_tokens=8,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
            )

    return FakeEngine()


def _patch_server(monkeypatch, engine):
    for name, value in [
        ("_engine", engine),
        ("_model_name", "responses-hardening-unit"),
        ("_served_model_name", "responses-hardening-unit"),
        ("_model_path", None),
        ("_reasoning_parser", None),
        ("_tool_call_parser", None),
        ("_mcp_manager", None),
    ]:
        monkeypatch.setattr(server, name, value)


# ---------------------------------------------------------------------------
# 1. Explicit-vs-chain replay parity (dialect F3) for message + function_call
# ---------------------------------------------------------------------------


def test_responses_message_assistant_coalesces_with_following_function_call():
    """Standard Responses output replay (reasoning -> message -> function_call)
    must coalesce onto ONE assistant turn, matching _responses_output_to_assistant_messages."""
    output_items = [
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": "check package first"}],
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Let me inspect that."}],
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "read_file",
            "arguments": '{"path": "README.md"}',
        },
    ]

    chain = server._responses_output_to_assistant_messages(output_items)
    explicit = server._responses_input_to_messages(
        [{"type": "message", "role": "user", "content": "Inspect README."}]
        + output_items
        + [{"type": "function_call_output", "call_id": "call_1", "output": "# Title"}]
    )

    explicit_assistants = [m for m in explicit if m.get("role") == "assistant"]
    assert len(explicit_assistants) == 1
    assert explicit_assistants == chain
    assert explicit_assistants[0] == {
        "role": "assistant",
        "content": "Let me inspect that.",
        "reasoning_content": "check package first",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": {"path": "README.md"}},
            }
        ],
    }


def test_responses_message_assistant_coalesces_with_parallel_function_calls():
    output_items = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checking both files."}],
        },
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "read_file",
            "arguments": '{"path": "a.txt"}',
        },
        {
            "type": "function_call",
            "call_id": "c2",
            "name": "read_file",
            "arguments": '{"path": "b.txt"}',
        },
    ]

    chain = server._responses_output_to_assistant_messages(output_items)
    explicit = server._responses_input_to_messages(
        [{"type": "message", "role": "user", "content": "Compare a and b."}]
        + output_items
    )

    explicit_assistants = [m for m in explicit if m.get("role") == "assistant"]
    assert len(explicit_assistants) == 1
    assert explicit_assistants == chain
    assert [tc["id"] for tc in explicit_assistants[0]["tool_calls"]] == ["c1", "c2"]


def test_responses_plain_role_assistant_coalesces_with_following_function_call():
    msgs = server._responses_input_to_messages(
        [
            {"role": "user", "content": "Look it up."},
            {"role": "assistant", "content": "Looking it up now."},
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "lookup",
                "arguments": '{"q": "vmlx"}',
            },
            {"type": "function_call_output", "call_id": "c1", "output": "found"},
        ]
    )

    assistants = [m for m in msgs if m.get("role") == "assistant"]
    assert len(assistants) == 1
    assert assistants[0]["content"] == "Looking it up now."
    assert assistants[0]["tool_calls"][0]["id"] == "c1"


def test_responses_message_inline_reasoning_parts_split_from_visible_content():
    output_items = [
        {
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "reasoning_text", "text": "need to check disk"},
                {"type": "output_text", "text": "Checking now."},
            ],
        },
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "stat",
            "arguments": '{"path": "."}',
        },
    ]

    chain = server._responses_output_to_assistant_messages(output_items)
    explicit = server._responses_input_to_messages(
        [{"type": "message", "role": "user", "content": "Check disk."}] + output_items
    )

    explicit_assistants = [m for m in explicit if m.get("role") == "assistant"]
    assert explicit_assistants == chain
    assert explicit_assistants[0]["content"] == "Checking now."
    assert explicit_assistants[0]["reasoning_content"] == "need to check disk"


def test_responses_message_reasoning_separation_and_consecutive_messages_preserved():
    msgs = server._responses_input_to_messages(
        [
            {"type": "message", "role": "user", "content": "Step 1"},
            {"type": "message", "role": "assistant", "content": "First answer"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "new turn"}]},
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "step_two",
                "arguments": "{}",
            },
        ]
    )
    assistants = [m for m in msgs if m.get("role") == "assistant"]
    assert len(assistants) == 2
    assert assistants[0] == {"role": "assistant", "content": "First answer"}
    assert assistants[1]["reasoning_content"] == "new turn"
    assert assistants[1]["tool_calls"][0]["id"] == "c1"

    two_plain = server._responses_input_to_messages(
        [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "message", "role": "assistant", "content": "one"},
            {"type": "message", "role": "assistant", "content": "two"},
        ]
    )
    assert [m["content"] for m in two_plain if m["role"] == "assistant"] == ["one", "two"]


def test_responses_pydantic_message_flushes_pending_and_extracts_content_parts():
    msgs = server._responses_input_to_messages(
        [
            {"type": "output_text", "text": "first assistant"},
            Message(
                role="user",
                content=[
                    ContentPart(type="text", text="hello"),
                    ContentPart(type="text", text="world"),
                ],
            ),
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "thought"}]},
            Message(role="assistant", content="second assistant"),
        ]
    )
    assert msgs == [
        {"role": "assistant", "content": "first assistant"},
        {"role": "user", "content": "hello\nworld"},
        {
            "role": "assistant",
            "content": "second assistant",
            "reasoning_content": "thought",
        },
    ]


# ---------------------------------------------------------------------------
# 2. function_call_output structured output, null-safety, and multimodal detection
# ---------------------------------------------------------------------------


def test_function_call_output_structured_list_dict_null_and_falsy_scalars():
    msgs = server._responses_input_to_messages(
        [
            {"role": "user", "content": "run tools"},
            {
                "type": "function_call_output",
                "call_id": "c_list",
                "output": [
                    {"type": "input_text", "text": "line 1"},
                    {"type": "input_text", "text": "line 2"},
                ],
            },
            {
                "type": "function_call_output",
                "call_id": None,
                "output": None,
            },
            {
                "type": "function_call_output",
                "call_id": "c_dict",
                "output": {"temp": 72, "unit": "F"},
            },
            {
                "type": "function_call_output",
                "call_id": "c_zero",
                "output": 0,
            },
            {
                "type": "function_call_output",
                "call_id": "c_false",
                "output": False,
            },
        ],
        preserve_multimodal=False,
    )

    tools = [m for m in msgs if m["role"] == "tool"]
    assert tools == [
        {"role": "tool", "tool_call_id": "c_list", "content": "line 1\nline 2"},
        {"role": "tool", "tool_call_id": "", "content": ""},
        {"role": "tool", "tool_call_id": "c_dict", "content": '{"temp": 72, "unit": "F"}'},
        {"role": "tool", "tool_call_id": "c_zero", "content": "0"},
        {"role": "tool", "tool_call_id": "c_false", "content": "False"},
    ]


def test_function_call_output_multimodal_detected_and_normalized():
    payload = [
        {"role": "user", "content": "render chart"},
        {
            "type": "function_call_output",
            "call_id": "c_img",
            "output": [
                {"type": "input_text", "text": "Rendered chart"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
            ],
        },
    ]

    assert server._responses_input_has_multimodal(payload) is True
    assert "image" in server._responses_input_requested_modalities(payload)

    msgs = server._responses_input_to_messages(payload, preserve_multimodal=True)
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert tool_msg["content"] == [
        {"type": "text", "text": "Rendered chart"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]


# ---------------------------------------------------------------------------
# 3. _extract_text_from_content hardening
# ---------------------------------------------------------------------------


def test_extract_text_from_content_handles_non_strings_null_text_and_models():
    assert server._extract_text_from_content(None) == ""
    assert server._extract_text_from_content({}) == ""
    assert server._extract_text_from_content(0) == "0"
    assert server._extract_text_from_content(False) == "False"
    assert (
        server._extract_text_from_content(
            [
                {"type": "input_text", "text": 123},
                {"type": "input_text", "text": None, "content": "fallback"},
                {"type": "input_text", "text": {"k": "v"}},
                {"type": "input_text", "text": ["a", "b"]},
                ContentPart(type="text", text="from-model"),
            ]
        )
        == '123\nfallback\n{"k": "v"}\na\nb\nfrom-model'
    )


# ---------------------------------------------------------------------------
# 4. Null/malformed fields and RFC 8259 non-object/non-finite tool arguments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_args",
    [
        "[1, 2, 3]",
        "42",
        "null",
        '"just-a-string"',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        [1, 2],
        42,
        {"x": float("nan")},
        {"x": float("inf")},
    ],
)
def test_responses_tool_arguments_reject_non_object_and_non_finite(raw_args):
    assert server._responses_tool_arguments_for_history(raw_args) == {}

    msgs = server._responses_input_to_messages(
        [
            {"role": "user", "content": "hi"},
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "lookup",
                "arguments": raw_args,
            },
        ]
    )
    assistant = next(m for m in msgs if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["function"]["arguments"] == {}


def test_responses_null_and_malformed_item_fields_stay_template_safe():
    msgs = server._responses_input_to_messages(
        [
            {"type": "message", "role": None, "content": "hello"},
            {"role": None, "content": "again"},
            {
                "type": "reasoning",
                "content": 123,
                "summary": None,
            },
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "thinking"}],
            },
            {"type": "output_text", "text": None},
            {
                "type": "function_call",
                "call_id": None,
                "name": None,
                "arguments": None,
            },
            {"role": "tool", "tool_call_id": None, "content": None},
            {
                "role": "assistant",
                "tool_calls": None,
                "content": [{"type": "output_text", "text": "no calls actually"}],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_ok",
                        "type": "function",
                        "function": {"name": "f", "arguments": {}},
                    }
                ],
                "content": [{"type": "output_text", "text": "calling f"}],
            },
        ]
    )

    for m in msgs:
        assert isinstance(m["role"], str) and m["role"]
        assert isinstance(m["content"], str)
        if "tool_calls" in m:
            assert isinstance(m["tool_calls"], list) and len(m["tool_calls"]) > 0
            for tc in m["tool_calls"]:
                assert isinstance(tc["function"]["name"], str)
                assert isinstance(tc["id"], str) and tc["id"]
        if m["role"] == "tool":
            assert isinstance(m["tool_call_id"], str)

    no_calls_msg = next(m for m in msgs if m["content"] == "no calls actually")
    assert "tool_calls" not in no_calls_msg

    calling_f = next(m for m in msgs if m["content"] == "calling f")
    assert calling_f["tool_calls"][0]["id"] == "call_ok"

    out_msgs = server._responses_output_to_assistant_messages(
        [
            {"type": "message", "content": "plain string"},
            {"type": "function_call", "name": None, "call_id": None, "arguments": '{"x": NaN}'},
        ]
    )
    assert out_msgs[0]["content"] == "plain string"
    assert out_msgs[0]["tool_calls"][0]["function"] == {"name": "", "arguments": {}}


# ---------------------------------------------------------------------------
# 5. HTTP route hardening on /v1/responses and /v1/chat/completions
# ---------------------------------------------------------------------------


_HERMES_WEATHER_CALL = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Seoul"}}\n</tool_call>'
)


def test_responses_route_handles_non_string_text_and_null_tool_choice_function(
    monkeypatch,
):
    captured = {}
    engine = _make_fake_engine(captured, response_text=_HERMES_WEATHER_CALL)
    _patch_server(monkeypatch, engine)
    monkeypatch.setattr(server, "_tool_call_parser", "hermes")
    client = TestClient(server.app)

    resp = client.post(
        "/v1/responses",
        json={
            "model": "responses-hardening-unit",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": 123}]}],
            "tools": [
                {"type": "custom", "name": "code_exec", "description": "custom tool"},
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
                {
                    "type": "function",
                    "name": "get_time",
                    "parameters": {"type": "object"},
                },
            ],
            "tool_choice": {"type": "function", "function": None, "name": "get_weather"},
        },
    )
    assert resp.status_code == 200, resp.text
    assert captured["messages"] == [{"role": "user", "content": "123"}]
    passed_tools = captured["kwargs"].get("tools") or []
    assert [t["function"]["name"] for t in passed_tools] == ["get_weather"]
    body = resp.json()
    fn_calls = [item for item in body["output"] if item["type"] == "function_call"]
    assert len(fn_calls) == 1 and fn_calls[0]["name"] == "get_weather"


def test_responses_route_skips_non_function_builtin_tool_carrying_name(monkeypatch):
    captured = {}
    engine = _make_fake_engine(captured)
    _patch_server(monkeypatch, engine)
    client = TestClient(server.app)

    resp = client.post(
        "/v1/responses",
        json={
            "model": "responses-hardening-unit",
            "input": "hello",
            "tools": [{"type": "custom", "name": "code_exec", "description": "custom tool"}],
        },
    )
    assert resp.status_code == 200, resp.text
    assert "tools" not in captured["kwargs"]


def test_responses_route_rejects_malformed_function_tool_with_400(monkeypatch):
    captured = {}
    engine = _make_fake_engine(captured)
    _patch_server(monkeypatch, engine)
    client = TestClient(server.app)

    for bad_tool in (
        {"type": "function", "name": None},
        {"type": "function", "name": ""},
        {"type": "function", "name": 123},
    ):
        resp = client.post(
            "/v1/responses",
            json={
                "model": "responses-hardening-unit",
                "input": "hello",
                "tools": [bad_tool],
            },
        )
        assert resp.status_code == 400, (bad_tool, resp.text)


def test_chat_route_handles_null_tool_choice_function(monkeypatch):
    captured = {}
    engine = _make_fake_engine(captured, response_text=_HERMES_WEATHER_CALL)
    _patch_server(monkeypatch, engine)
    monkeypatch.setattr(server, "_tool_call_parser", "hermes")
    client = TestClient(server.app)

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "responses-hardening-unit",
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_time",
                        "parameters": {"type": "object"},
                    },
                },
            ],
            "tool_choice": {"type": "function", "function": None, "name": "get_weather"},
        },
    )
    assert resp.status_code == 200, resp.text
    passed_chat_tools = captured["kwargs"].get("tools") or []
    assert [t["function"]["name"] for t in passed_chat_tools] == ["get_weather"]
    body = resp.json()
    tool_calls = body["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 1 and tool_calls[0]["function"]["name"] == "get_weather"


# ---------------------------------------------------------------------------
# 6. Post-merge audit hardening: MCP collision, nested/bare function tools,
#    missing call_id parity, recursion depth cap, Chat-style tool_calls,
#    non-list tool_calls, and cross-turn reasoning isolation.
# ---------------------------------------------------------------------------


def test_non_function_and_unhashable_tools_do_not_shadow_or_crash_mcp():
    mcp_tools = [
        {"type": "function", "function": {"name": "read_file"}},
        {"type": "function", "function": {"name": "grep"}},
    ]
    request_tools = [
        {"type": "custom", "name": "read_file"},
        {"type": "mcp", "name": "grep"},
        {"type": "function", "name": ["unhashable"]},
        {"type": "function", "function": {"name": {"unhashable": True}}},
    ]
    assert server._tool_definition_name(request_tools[0]) is None
    assert server._tool_definition_name(request_tools[2]) is None
    assert server._tool_definition_name(request_tools[3]) is None
    merged = server._drop_colliding_mcp_tools(mcp_tools, request_tools)
    assert [t["function"]["name"] for t in merged] == ["read_file", "grep"]


def test_responses_route_rejects_malformed_nested_and_bare_function_tools(monkeypatch):
    captured = {}
    engine = _make_fake_engine(captured)
    _patch_server(monkeypatch, engine)
    client = TestClient(server.app)

    for bad_tool in (
        {"type": "function"},
        {"type": "function", "function": {}},
        {"type": "function", "function": {"name": None}},
        {"type": "function", "function": {"name": "   "}},
        {"type": "function", "function": {"name": 123}},
        {"type": "function", "function": None},
    ):
        resp = client.post(
            "/v1/responses",
            json={
                "model": "responses-hardening-unit",
                "input": "hello",
                "tools": [bad_tool],
            },
        )
        assert resp.status_code in (400, 422), (bad_tool, resp.status_code, resp.text)


def test_tool_choice_helpers_stay_consistent_on_non_string_name():
    tools = [
        {"type": "function", "function": {"name": "get_weather"}},
        {"type": "function", "function": {"name": "get_time"}},
    ]
    for bad_choice in (
        {"type": "function", "name": 123},
        {"type": "function", "function": {"name": 123}},
        {"name": 123},
    ):
        assert server._specific_tool_choice_name(bad_choice) is None
        assert server._filter_tools_for_specific_choice(tools, bad_choice) == tools
        assert "123" not in server._describe_required_tool_choice(bad_choice) or "tool_choice=" in server._describe_required_tool_choice(bad_choice)
    assert server._is_required_tool_choice({"name": 123}) is False


def test_explicit_and_chain_replay_mint_identical_fallback_call_ids():
    output_items = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checking."}],
        },
        {
            "type": "function_call",
            "call_id": None,
            "name": "read_file",
            "arguments": '{"path": "README.md"}',
        },
    ]
    chain = server._responses_output_to_assistant_messages(output_items)
    explicit = server._responses_input_to_messages(
        [{"type": "message", "role": "user", "content": "Inspect."}] + output_items
    )
    explicit_assistants = [m for m in explicit if m.get("role") == "assistant"]
    assert explicit_assistants == chain


def test_deeply_nested_content_does_not_raise_recursion_error():
    nested: object = "leaf"
    for _ in range(120):
        nested = [{"type": "input_text", "text": nested}]
    assert isinstance(server._extract_text_from_content(nested), str)
    msgs = server._responses_input_to_messages(
        [{"type": "message", "role": "user", "content": nested}],
        preserve_multimodal=True,
    )
    assert len(msgs) == 1 and msgs[0]["role"] == "user"


def test_non_list_tool_calls_rejected_with_422_instead_of_500(monkeypatch):
    captured = {}
    engine = _make_fake_engine(captured)
    _patch_server(monkeypatch, engine)
    client = TestClient(server.app)

    resp = client.post(
        "/v1/responses",
        json={
            "model": "responses-hardening-unit",
            "input": [{"role": "assistant", "tool_calls": 123, "content": "hi"}],
        },
    )
    assert resp.status_code == 422, resp.text


def test_chat_style_tool_calls_normalized_and_orphaned_reasoning_isolated():
    msgs = server._responses_input_to_messages(
        [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "turn 1 thought"}]},
            {"type": "message", "role": "user", "content": "turn 2 question"},
            {"type": "message", "role": "assistant", "content": "turn 2 answer"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    None,
                    "bad",
                    {
                        "id": None,
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q": "vmlx"}'},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": "only garbage calls",
                "tool_calls": [None, "bad"],
            },
        ]
    )
    turn2 = next(m for m in msgs if m.get("content") == "turn 2 answer")
    assert "reasoning_content" not in turn2

    calling = next(m for m in msgs if m.get("content") == "calling")
    assert len(calling["tool_calls"]) == 1
    assert calling["tool_calls"][0]["function"] == {"name": "lookup", "arguments": {"q": "vmlx"}}
    assert isinstance(calling["tool_calls"][0]["id"], str) and calling["tool_calls"][0]["id"]

    garbage = next(m for m in msgs if m.get("content") == "only garbage calls")
    assert "tool_calls" not in garbage

