# SPDX-License-Identifier: Apache-2.0
"""Harsh stress, edge-case, and performance tests for GPT-OSS Harmony tool calls."""

from __future__ import annotations

import json
import time

import pytest

from vmlx_engine.api.tool_calling import (
    extract_harmony_tool_calls,
    has_harmony_tool_syntax,
    has_harmony_tool_syntax_in_tail,
    parse_tool_calls,
)
from vmlx_engine.reasoning.gptoss_parser import GptOssReasoningParser
from vmlx_engine.tool_parsers.glm47_tool_parser import Glm47ToolParser


def _stream_chars(parser: GptOssReasoningParser, raw: str, *, chunk_size: int = 1, harmony_active: bool = False):
    parser.reset_state(harmony_active=harmony_active)
    prev = ""
    cur = ""
    reasoning_chunks: list[str] = []
    content_chunks: list[str] = []
    for i in range(0, len(raw), chunk_size):
        delta = raw[i : i + chunk_size]
        prev = cur
        cur += delta
        msg = parser.extract_reasoning_streaming(prev, cur, delta, finished=False)
        if msg is not None:
            if msg.reasoning:
                reasoning_chunks.append(msg.reasoning)
            if msg.content:
                content_chunks.append(msg.content)
    final_msg = parser.extract_reasoning_streaming(cur, cur, "", finished=True)
    if final_msg is not None:
        if final_msg.reasoning:
            reasoning_chunks.append(final_msg.reasoning)
        if final_msg.content:
            content_chunks.append(final_msg.content)
    return "".join(reasoning_chunks), "".join(content_chunks), content_chunks


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 19])
def test_gptoss_commentary_json_containing_harmony_control_tokens_preserved(chunk_size):
    """JSON string args containing <|call|>, <|end|>, <|return|>, <|channel|>final,
    and <|start|>assistant must NEVER be truncated or split in non-stream or stream."""
    code_payload = (
        "def parse():\n"
        "    end = '<|call|>'\n"
        "    ch = '<|channel|>final<|message|>fake'\n"
        "    st = '<|start|>assistant<|end|><|return|>'\n"
        '    quoted = "nested \\"<|call|>\\" and \\\\"<|end|>"\n'
        "    return end + ch + st + quoted\n"
    )
    args_obj = {"path": "vmlx_engine/reasoning/gptoss_parser.py", "content": code_payload}
    raw = (
        "<|channel|>analysis<|message|>Editing the Harmony parser file."
        "<|end|><|start|>assistant<|channel|>commentary to=functions.write_file code"
        + json.dumps(args_obj)
        + "<|call|>"
    )

    parser = GptOssReasoningParser()
    ns_reasoning, ns_content = parser.extract_reasoning(raw)
    assert ns_reasoning == "Editing the Harmony parser file."
    assert ns_content is not None
    cleaned, calls = extract_harmony_tool_calls(ns_content, valid_names={"write_file"})
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "write_file"
    assert json.loads(calls[0]["arguments"]) == args_obj

    s_reasoning, s_content, _ = _stream_chars(parser, raw, chunk_size=chunk_size)
    assert s_reasoning == ns_reasoning
    assert s_content == ns_content


@pytest.mark.parametrize("chunk_size", [1, 3, 11])
def test_glm47_streaming_multi_call_and_call_delimiter_never_duplicates(chunk_size):
    """Streaming multiple Harmony calls + trailing <|call|> tokens must emit each
    tool call exactly ONCE with strictly increasing indices."""
    raw = (
        'to=functions.read_file code{"path":"a.py","meta":{"k":"v}"}}<|call|>'
        '\nto=functions.write_file <|constrain|>json<|message|>{"path":"b.py","text":"ok"}<|call|><|end|>'
        '\nto=functions.run_shell code{"cmd":"echo hi"}<|call|>'
    )
    glm = Glm47ToolParser()
    req = {
        "tools": [
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "write_file"}},
            {"type": "function", "function": {"name": "run_shell"}},
        ]
    }
    emitted_calls: list[dict] = []
    cur = ""
    for i in range(0, len(raw), chunk_size):
        delta = raw[i : i + chunk_size]
        prev = cur
        cur += delta
        res = glm.extract_tool_calls_streaming(prev, cur, delta, request=req)
        if res and "tool_calls" in res:
            emitted_calls.extend(res["tool_calls"])

    assert [(tc["index"], tc["function"]["name"]) for tc in emitted_calls] == [
        (0, "read_file"),
        (1, "write_file"),
        (2, "run_shell"),
    ]
    assert len({tc["id"] for tc in emitted_calls}) == 3
    assert json.loads(emitted_calls[0]["function"]["arguments"]) == {
        "path": "a.py",
        "meta": {"k": "v}"},
    }
    assert json.loads(emitted_calls[1]["function"]["arguments"]) == {
        "path": "b.py",
        "text": "ok",
    }
    assert json.loads(emitted_calls[2]["function"]["arguments"]) == {"cmd": "echo hi"}


def test_glm47_streaming_reused_instance_resets_between_requests():
    """Reusing a Glm47ToolParser across consecutive requests resets streaming cursors."""
    glm = Glm47ToolParser()
    for call_name in ("tool_one", "tool_two"):
        text = f'to=functions.{call_name} code{{"x": 1}}<|call|>'
        emitted = []
        cur = ""
        for ch in text:
            prev = cur
            cur += ch
            res = glm.extract_tool_calls_streaming(prev, cur, ch)
            if res and "tool_calls" in res:
                emitted.extend(res["tool_calls"])
        assert [(tc["index"], tc["function"]["name"]) for tc in emitted] == [
            (0, call_name)
        ]


def test_glm47_streaming_prose_mentioning_to_functions_does_not_swallow_stream():
    """Ordinary prose mentioning `to=functions.example` must NOT latch buffering forever."""
    glm = Glm47ToolParser()
    chunks = [
        "In Harmony, tools use ",
        "to=functions.example",
        " syntax in docs. ",
        "Here is the rest of the explanation.",
    ]
    emitted_text = []
    emitted_tools = []
    cur = ""
    for chunk in chunks:
        prev = cur
        cur += chunk
        res = glm.extract_tool_calls_streaming(prev, cur, chunk)
        if res:
            if "content" in res:
                emitted_text.append(res["content"])
            if "tool_calls" in res:
                emitted_tools.extend(res["tool_calls"])

    assert emitted_tools == []
    # The rest of the explanation MUST NOT be swallowed after the prose mention!
    assert "Here is the rest of the explanation." in "".join(emitted_text)


def test_extract_harmony_strips_multiple_consecutive_terminators():
    """Consecutive `<|call|><|end|>` / `<|call|><|return|>` leave zero residue."""
    text = 'to=functions.get_version code{}<|call|><|end|><|return|>'
    cleaned, calls = extract_harmony_tool_calls(text, valid_names={"get_version"})
    assert cleaned == ""
    assert calls == [{"name": "get_version", "arguments": "{}"}]


def test_extract_harmony_mixed_valid_and_unavailable_does_not_leak_unavailable_markup():
    """When a turn has both a valid and an unavailable Harmony call, the unavailable
    call is stripped instead of leaking raw `to=functions.bogus` as visible content."""
    text = (
        'to=functions.read_file code{"path":"a.py"}<|call|>\n'
        'to=functions.bogus_tool code{"x":1}<|call|>'
    )
    cleaned, calls = extract_harmony_tool_calls(text, valid_names={"read_file"})
    assert calls == [{"name": "read_file", "arguments": '{"path": "a.py"}'}]
    assert "bogus_tool" not in cleaned
    assert "to=functions." not in cleaned
    assert cleaned == ""


def test_extract_harmony_all_unavailable_preserves_text_for_fail_closed_guard():
    """When ALL calls are unavailable, return original text so fail-closed detects it."""
    text = 'to=functions.bogus_tool code{"x":1}<|call|>'
    cleaned, calls = extract_harmony_tool_calls(text, valid_names={"read_file"})
    assert calls == []
    assert has_harmony_tool_syntax(cleaned) is True


def test_extract_harmony_malformed_call_does_not_spawn_phantom_inner_call():
    """Truncated/malformed JSON containing example `to=functions.fake code{}` inside
    a string must NOT extract `fake`, while a subsequent terminated call still works."""
    truncated = 'to=functions.write_file code{"content": "example to=functions.fake code{}"'
    cleaned_t, calls_t = extract_harmony_tool_calls(truncated)
    assert calls_t == []

    malformed_then_valid = (
        'to=functions.write_file code{"content": "example to=functions.fake code{}"<|call|>'
        '\nto=functions.get_version code{}<|call|>'
    )
    _, calls_mv = extract_harmony_tool_calls(malformed_then_valid)
    assert calls_mv == [{"name": "get_version", "arguments": "{}"}]


def test_extract_harmony_mcp_and_namespaced_tool_names():
    """Tool names with colons, slashes, dots, hyphens, and underscores parse cleanly."""
    text = (
        'to=functions.mcp:github/list-issues code{"repo":"vmlx"}<|call|>\n'
        'to=repo_browser.open_file <|constrain|>json<|message|>{"id":7}<|call|>'
    )
    cleaned, calls = extract_harmony_tool_calls(
        text,
        valid_names={"mcp:github/list-issues", "repo_browser.open_file"},
    )
    assert cleaned == ""
    assert calls == [
        {"name": "mcp:github/list-issues", "arguments": '{"repo": "vmlx"}'},
        {"name": "repo_browser.open_file", "arguments": '{"id": 7}'},
    ]


def test_gptoss_interleaved_analysis_and_multiple_commentary_calls_streaming():
    """Interleaved analysis -> commentary call 1 -> analysis -> commentary call 2."""
    raw = (
        "<|channel|>analysis<|message|>Step 1 reasoning.<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.step_a code{"n":1}<|call|>'
        "<|start|>assistant<|channel|>analysis<|message|>Step 2 reasoning.<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.step_b <|constrain|>json<|message|>{"n":2}<|call|>'
    )
    parser = GptOssReasoningParser()
    r, c, _ = _stream_chars(parser, raw, chunk_size=2)
    assert "Step 1 reasoning." in r
    assert "Step 2 reasoning." in r
    cleaned, calls = extract_harmony_tool_calls(c, valid_names={"step_a", "step_b"})
    assert cleaned == ""
    assert [(x["name"], json.loads(x["arguments"])) for x in calls] == [
        ("step_a", {"n": 1}),
        ("step_b", {"n": 2}),
    ]


def test_gptoss_large_64kb_payload_unicode_escapes_and_nested_braces():
    """64 KB JSON tool call with unicode, emoji, escaped quotes, and braces."""
    big_text = ("Line with {braces} and \"quotes\" and 日本語 🚀 and <|call|>\n") * 1000
    assert len(big_text) >= 55_000
    args = {"path": "big.txt", "content": big_text}
    raw = (
        "<|channel|>analysis<|message|>Writing large file.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.write_file code"
        + json.dumps(args, ensure_ascii=False)
        + "<|call|>"
    )
    parser = GptOssReasoningParser()
    r, c = parser.extract_reasoning(raw)
    assert r == "Writing large file."
    cleaned, calls = extract_harmony_tool_calls(c or "", valid_names={"write_file"})
    assert cleaned == ""
    assert len(calls) == 1
    assert json.loads(calls[0]["arguments"]) == args


def test_harmony_tail_check_is_o1_not_quadratic():
    """Streaming 4,000 tokens after an early `to=` in prose/code must complete
    in O(N) linear time (< 50 ms total), not O(N^2) multi-second CPU spin."""
    tokens = ["Here is code: redirect(to='home')\n"] + ["x = compute_value(i) + 1\n"] * 3999
    acc = ""
    t0 = time.perf_counter()
    for tok in tokens:
        acc += tok
        assert has_harmony_tool_syntax_in_tail(acc, include_partial_prefix=True) is False
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Tail check regressed to {elapsed_ms:.1f} ms"

    # Also verify real partial prefix at the trailing edge DOES return True,
    # then flips back to False if ordinary prose follows instead of `{`.
    acc_partial = "Thinking done. to=functions.get_version"
    assert has_harmony_tool_syntax_in_tail(acc_partial, include_partial_prefix=True) is True
    assert has_harmony_tool_syntax_in_tail(acc_partial, include_partial_prefix=False) is False
    assert (
        has_harmony_tool_syntax_in_tail(
            acc_partial + " is documented in the guide.",
            include_partial_prefix=True,
        )
        is False
    )
    assert (
        has_harmony_tool_syntax_in_tail(
            acc_partial + " code{",
            include_partial_prefix=False,
        )
        is True
    )


def test_harmony_over_256_chars_single_delta_never_outruns_tail_window():
    """A >256-char Harmony tool call flushed in one delta must still trigger buffering
    in both Glm47ToolParser and AutoToolParser (and server.py delta-aware window)."""
    from vmlx_engine.tool_parsers.auto_tool_parser import AutoToolParser

    big_args = {"path": "long_module.py", "content": "x = 1\n" * 120}
    raw_call = "to=functions.write_file code" + json.dumps(big_args) + "<|call|>"
    assert len(raw_call) > 600
    req = {"tools": [{"type": "function", "function": {"name": "write_file"}}]}

    for parser_cls in (Glm47ToolParser, AutoToolParser):
        p = parser_cls()
        res = p.extract_tool_calls_streaming("", raw_call, raw_call, request=req)
        assert res is not None and "tool_calls" in res
        assert "content" not in res
        assert len(res["tool_calls"]) == 1
        assert res["tool_calls"][0]["function"]["name"] == "write_file"
        assert json.loads(res["tool_calls"][0]["function"]["arguments"]) == big_args


def test_truncated_harmony_header_and_mixed_truncated_sibling_fail_closed():
    """Truncated Harmony headers before `{` and truncated sibling calls never leak."""
    from vmlx_engine.api.tool_calling import find_harmony_partial_header_start
    import vmlx_engine.server as server

    for header in (
        "to=functions.write_file",
        "to=functions.write_file code",
        "to=functions.write_file <|constrain|>json<|message|>",
        "Prefix text. to=functions.run_shell <|constrain|>json<|message|>",
    ):
        pos = find_harmony_partial_header_start(header)
        assert pos >= 0, f"Missed truncated header: {header!r}"
        assert has_harmony_tool_syntax_in_tail(header, include_partial_prefix=True) is True

    # Non-streaming Responses visible text must never revive rejected/truncated Harmony calls.
    assert (
        server._select_responses_visible_text(
            cleaned_text="",
            raw_text='to=functions.write_file code{"path":"a.py","content":"hel',
            tool_calls=None,
            suppress_tools=False,
        )
        == ""
    )
    assert (
        server._select_responses_visible_text(
            cleaned_text="",
            raw_text="to=functions.write_file <|constrain|>json<|message|>",
            tool_calls=None,
            suppress_tools=False,
        )
        == ""
    )

    # Streaming tool_choice=none suppression must never leak Harmony commentary calls.
    delta = server._suppressed_tool_display_delta(
        'to=functions.get_weather code{"city":"NYC"}', ""
    )
    assert not delta

    # Valid call + truncated sibling: valid call extracted, truncated sibling stripped.
    cleaned, calls = extract_harmony_tool_calls(
        'to=functions.a code{"x":1}<|call|>\nto=functions.b code{"y":"trunc'
    )
    assert calls == [{"name": "a", "arguments": '{"x": 1}'}]
    assert cleaned == ""


def test_gptoss_recipient_before_channel_never_leaks_to_reasoning_and_prose_commentary_clean():
    """Streaming `<|start|>assistant to=functions.foo<|channel|>commentary` holds header
    off the reasoning rail; whitespace commentary prose strips `<|message|>` and `<|end|>`."""
    parser = GptOssReasoningParser()
    raw = '<|start|>assistant to=functions.foo<|channel|>commentary<|message|>{"a":1}<|call|>'
    r_s, c_s, _ = _stream_chars(parser, raw, chunk_size=3, harmony_active=True)
    assert r_s == ""
    assert c_s == 'to=functions.foo <|message|>{"a":1}'

    prose_raw = (
        "<|channel|>analysis<|message|>plan<|end|>"
        "<|start|>assistant<|channel|>commentary <|message|>Checking {x} now.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Done."
    )
    r_p, c_p = parser.extract_reasoning(prose_raw)
    assert r_p == "plan"
    assert "<|message|>" not in (c_p or "")
    assert "<|end|>" not in (c_p or "")
    assert "Checking {x} now." in (c_p or "")
    assert "Done." in (c_p or "")


def test_gptoss_reasoning_tokens_usage_accurate_with_commentary_tool_calls():
    """count_reasoning_tokens must count analysis tokens when prompt opened analysis
    and MUST stop counting at <|end|> / <|channel|>commentary (never billing tool tokens)."""
    from vmlx_engine.reasoning.usage import count_reasoning_tokens

    vocab = {
        "<|channel|>": 1,
        "analysis": 2,
        "<|message|>": 3,
        "<|end|>": 4,
        "<|start|>": 5,
        "assistant": 6,
        "commentary": 7,
        "final": 8,
        "<|call|>": 9,
        "<|return|>": 10,
    }

    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            out = []
            i = 0
            while i < len(text):
                matched = False
                for k, v in vocab.items():
                    if text.startswith(k, i):
                        out.append(v)
                        i += len(k)
                        matched = True
                        break
                if not matched:
                    i += 1
            return out

    parser = GptOssReasoningParser()
    parser.reset_state(harmony_active=True, think_in_prompt=True)
    # 5 reasoning tokens [101..105], then <|end|>(4), then 10 tool tokens [201..210], <|call|>(9)
    gen_ids = [101, 102, 103, 104, 105, 4, 5, 6, 1, 7, 201, 202, 203, 204, 205, 9]
    counted = count_reasoning_tokens(gen_ids, parser, _FakeTok())
    assert counted == 5


def test_split_closing_tag_in_glm47_and_auto_tool_parsers():
    """Closing `</tool_call>` split across streaming deltas still emits the tool call."""
    from vmlx_engine.tool_parsers.auto_tool_parser import AutoToolParser

    chunks = [
        '<tool_call>{"name":"ping","arguments":{"v":1}}',
        "</tool_",
        "call>",
    ]
    for parser_cls in (Glm47ToolParser, AutoToolParser):
        p = parser_cls()
        emitted = []
        cur = ""
        for ch in chunks:
            prev = cur
            cur += ch
            res = p.extract_tool_calls_streaming(prev, cur, ch)
            if res and "tool_calls" in res:
                emitted.extend(res["tool_calls"])
        assert len(emitted) == 1
        assert emitted[0]["function"]["name"] == "ping"


def test_anthropic_stream_adapter_preserves_max_tokens_stop_reason_on_pending_flush():
    """AnthropicStreamAdapter.finalize must not clobber stop_reason='max_tokens'."""
    from vmlx_engine.api.anthropic_adapter import AnthropicStreamAdapter

    adapter = AnthropicStreamAdapter(model="gpt-oss-20b")
    adapter._started = True
    adapter._finish_reason = "length"
    adapter._pending_tool_calls[0] = {"name": "write_file", "arguments": '{"a": 1}'}
    events = adapter.finalize()
    joined = "".join(events)
    assert '"stop_reason": "max_tokens"' in joined

