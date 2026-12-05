"""Regression tests for Wave A reasoning parsers, newline handling, and 4-door delta streaming."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from vmlx_engine.api.ollama_adapter import (
    merge_ollama_generate_stream_terminal,
    merge_ollama_stream_terminal,
    openai_chat_chunk_to_ollama_ndjson,
)
from vmlx_engine.reasoning.deepseek_r1_parser import DeepSeekR1ReasoningParser
from vmlx_engine.reasoning.gemma4_parser import Gemma4ReasoningParser
from vmlx_engine.reasoning.gptoss_parser import GptOssReasoningParser
from vmlx_engine.reasoning.inkling_parser import InklingReasoningParser
from vmlx_engine.reasoning.minimax_m3_parser import MiniMaxM3ReasoningParser
from vmlx_engine.reasoning.mistral_parser import MistralReasoningParser
from vmlx_engine.reasoning.muse_glimmer_parser import MuseGlimmerReasoningParser
from vmlx_engine.reasoning.qwen3_parser import Qwen3ReasoningParser
from vmlx_engine.reasoning.think_xml_parser import ThinkXmlReasoningParser
from vmlx_engine.server import (
    _engine_prompt_starts_in_reasoning,
    _extract_reasoning_stream_delta,
    _rendered_prompt_starts_in_reasoning,
    _strip_residual_think_markup_for_display,
    _strip_think_for_tool_parse,
    _visual_grounding_display_delta,
)


def _stream_chunks(parser, chunks: list[str], *, think_in_prompt: bool = False, adaptive: bool = False):
    parser.reset_state(think_in_prompt=think_in_prompt, adaptive_mode=adaptive)
    acc = ""
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    empty_deltas = 0
    for chunk in chunks:
        prev = acc
        acc += chunk
        dm = _extract_reasoning_stream_delta(parser, prev, acc, chunk, finished=False)
        if dm is not None:
            if dm.reasoning is None and dm.content is None:
                empty_deltas += 1
            if dm.reasoning:
                reasoning_parts.append(dm.reasoning)
            if dm.content:
                content_parts.append(dm.content)
    # Final EOS flush with empty delta
    dm_end = _extract_reasoning_stream_delta(parser, acc, acc, "", finished=True)
    if dm_end is not None:
        if dm_end.reasoning is None and dm_end.content is None:
            empty_deltas += 1
        if dm_end.reasoning:
            reasoning_parts.append(dm_end.reasoning)
        if dm_end.content:
            content_parts.append(dm_end.content)
    return "".join(reasoning_parts), "".join(content_parts), empty_deltas


class TestThinkParserWaveA:
    def test_pre_think_text_and_mid_answer_newlines_preserved(self):
        p = Qwen3ReasoningParser()
        r, c, empty = _stream_chunks(
            p,
            ["Intro", " <think>", "\nstep 1", "</think>\n\n", "Body", "<think>step 2</think>\n\nTail"],
        )
        assert empty == 0
        assert "step 1" in r and "step 2" in r
        assert not r.startswith("\n")
        assert c.startswith("Intro ")
        assert "\n\nBody" in c
        assert "\n\nTail" in c

    def test_consecutive_think_blocks_strip_post_think_blank_lines(self):
        p = Qwen3ReasoningParser()
        r, c, empty = _stream_chunks(
            p,
            ["<think>\nr1</think>", "<think>\nr2</think>", "\n\nHello"],
        )
        assert empty == 0
        assert r == "r1r2"
        assert c == "Hello"

    def test_eof_flushes_partial_marker_trailing_lt(self):
        p = Qwen3ReasoningParser()
        r, c, empty = _stream_chunks(p, ["<think>ok</think>\n", "x <"])
        assert empty == 0
        assert r == "ok"
        assert c == "x <"

    def test_quoted_closing_tag_does_not_end_reasoning(self):
        p = Qwen3ReasoningParser()
        r, c, _ = _stream_chunks(
            p,
            ["<think>Mention `</think>` literally", " then finish", "</think>\n\nAnswer"],
        )
        assert "`</think>`" in r
        assert c == "Answer"

    def test_deepseek_r1_quoted_close_and_eof_flush(self):
        p = DeepSeekR1ReasoningParser()
        r, c, empty = _stream_chunks(
            p,
            ["Check `</think>` inline", "</think>\n\n", "a <"],
            think_in_prompt=True,
        )
        assert empty == 0
        assert "`</think>`" in r
        assert c == "a <"


class TestSpecializedParsersWaveA:
    def test_minimax_m3_adaptive_eof_flush_and_alternate_tags(self):
        p = MiniMaxM3ReasoningParser()
        r, c, _ = _stream_chunks(p, ["<thinking>\nplan</thinking>\n\nDone"])
        assert r == "plan"
        assert c == "Done"

        p2 = MiniMaxM3ReasoningParser()
        r2, c2, _ = _stream_chunks(p2, ["Direct short answer"], adaptive=True)
        assert r2 == ""
        assert c2 == "Direct short answer"

    def test_gemma4_no_char_drop_no_plain_word_false_positive_and_repeated_line(self):
        p = Gemma4ReasoningParser()
        r_one, c_one = p.extract_reasoning("I thought about it")
        assert r_one is None
        assert c_one == "I thought about it"

        r_dup, c_dup = p.extract_reasoning("A\n<|channel>thought\nplan<channel|>A")
        assert r_dup == "plan"
        assert c_dup == "A\nA"

        r_s, c_s, _ = _stream_chunks(p, ["<|channel>thought\nstep<channel|>", "X"])
        assert r_s == "step"
        assert c_s == "X"

    def test_gptoss_non_streaming_assistant_and_short_eof_flush(self):
        p = GptOssReasoningParser()
        r, c = p.extract_reasoning("I am your assistant")
        assert r is None
        assert c == "I am your assistant"

        r_short, c_short, _ = _stream_chunks(p, ["OK"])
        assert r_short == ""
        assert c_short == "OK"

        r_no_dup, c_no_dup, _ = _stream_chunks(
            p, ["<|channel|>analysis<|message|>He assi", "sted me<|end|><|start|>assistant<|channel|>final<|message|>Hi"]
        )
        assert r_no_dup == "He assisted me"
        assert c_no_dup == "Hi"

    def test_mistral_thinking_alias_matches_non_streaming(self):
        p = MistralReasoningParser()
        r_one, c_one = p.extract_reasoning("<thinking>plan</thinking>\n\nResult")
        r_st, c_st, _ = _stream_chunks(p, ["<thinking>plan</thinking>\n\n", "Result"])
        assert r_one == "plan"
        assert c_one == "Result"
        assert r_st == "plan"
        assert c_st == "Result"

    def test_think_xml_inkling_and_muse_glimmer_accept_finished(self):
        for cls in (ThinkXmlReasoningParser, InklingReasoningParser):
            p = cls()
            _, c, _ = _stream_chunks(p, ["hello <"])
            assert c == "hello <"

        mg = MuseGlimmerReasoningParser()
        r, c, _ = _stream_chunks(mg, ["<|thought|>\r\nplan\r\n<|end_thought|>\r\nAnswer"])
        assert "plan" in r or "Answer" in c


class TestServerAndOllamaWaveA:
    def test_strip_think_helpers_cover_all_families(self):
        for open_t, close_t in (
            ("<think>", "</think>"),
            ("<thinking>", "</thinking>"),
            ("<mm:think>", "</mm:think>"),
            ("<ernie:think>", "</ernie:think>"),
            ("<think:opensource>", "</think:opensource>"),
            ("[THINK]", "[/THINK]"),
            ("<ctrl1>", "<ctrl2>"),
        ):
            raw = f"{open_t}secret{close_t}\nvisible"
            assert _strip_think_for_tool_parse(raw) == "visible"
            assert _strip_residual_think_markup_for_display(raw) == "visible"
            orphan = f"secret{close_t}visible"
            assert _strip_think_for_tool_parse(orphan) == "visible"
            assert _strip_residual_think_markup_for_display(orphan) == "visible"

    def test_visual_grounding_non_monotonic_never_reemits_accumulated_text(self):
        # Simulate cleanup retracting earlier streamed text
        delta = _visual_grounding_display_delta("New shorter", "Already streamed prefix")
        assert delta is None

    def test_rendered_prompt_starts_in_reasoning_all_tags(self):
        for open_t, close_t in (
            ("<think>", "</think>"),
            ("<thinking>", "</thinking>"),
            ("<mm:think>", "</mm:think>"),
            ("<ernie:think>", "</ernie:think>"),
            ("<think:opensource>", "</think:opensource>"),
            ("[THINK]", "[/THINK]"),
            ("<ctrl1>", "<ctrl2>"),
        ):
            assert _rendered_prompt_starts_in_reasoning(f"__test__assistant\n{open_t}") is True
            assert _rendered_prompt_starts_in_reasoning(f"__test__assistant\n{open_t}{close_t}") is False

    def test_engine_prompt_starts_in_reasoning_passes_ergo_thinking_kwarg(self):
        seen: list[dict] = []

        class FakeTok:
            def apply_chat_template(self, msgs, **kwargs):
                seen.append(kwargs)
                return "__test__assistant\n<think>" if kwargs.get("thinking") else "__test__assistant\n"

        assert _engine_prompt_starts_in_reasoning(
            FakeTok(), model_name="ergo", enable_thinking=True, family_name="ergo"
        ) is True
        assert _engine_prompt_starts_in_reasoning(
            FakeTok(), model_name="ergo", enable_thinking=False, family_name="ergo"
        ) is False
        assert seen[0].get("thinking") is True
        assert seen[1].get("thinking") is False

    def test_extract_reasoning_stream_delta_3arg_custom_parser_fallback(self):
        class LegacyThreeArgParser:
            def extract_reasoning_streaming(self, prev, cur, delta):
                return SimpleNamespace(reasoning=None, content=delta)

        out = _extract_reasoning_stream_delta(
            LegacyThreeArgParser(), "", "hi", "hi", finished=True
        )
        assert out.content == "hi"

    def test_ollama_adapter_null_content_and_terminal_concatenation(self):
        sse = 'data: ' + json.dumps({
            "choices": [{"delta": {"content": None, "reasoning": "step"}, "finish_reason": None}]
        })
        ndjson = openai_chat_chunk_to_ollama_ndjson(sse, "demo")
        assert ndjson is not None
        parsed = json.loads(ndjson)
        assert parsed["message"]["content"] == ""
        assert parsed["message"]["thinking"] == "step"

        merged_chat = merge_ollama_stream_terminal(
            {"model": "demo", "message": {"role": "assistant", "content": "Hello ", "thinking": "A"}, "done": True, "done_reason": "length"},
            {"model": "demo", "message": {"role": "assistant", "content": "World", "thinking": "B"}, "done": True, "done_reason": "stop"},
        )
        assert merged_chat["message"]["content"] == "Hello World"
        assert merged_chat["message"]["thinking"] == "AB"

        merged_gen = merge_ollama_generate_stream_terminal(
            {"model": "demo", "response": "Hello ", "thinking": "A", "done": True, "done_reason": "length"},
            {"model": "demo", "response": "World", "thinking": "B", "done": True, "done_reason": "stop"},
        )
        assert merged_gen["response"] == "Hello World"
        assert merged_gen["thinking"] == "AB"


class TestWave1ApiParityAndZeroRegex:
    def test_reasoning_disabled_object_never_coerces_to_true(self):
        from vmlx_engine.api.models import ChatCompletionRequest, ResponsesRequest

        req_chat = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            reasoning={"type": "disabled"},
        )
        assert req_chat.enable_thinking is False

        req_chat2 = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            reasoning={"enabled": False},
        )
        assert req_chat2.enable_thinking is False

        req_chat3 = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="no_think",
        )
        assert req_chat3.enable_thinking is False

        req_resp = ResponsesRequest(
            model="test",
            input="hi",
            reasoning={"type": "disabled"},
        )
        assert req_resp.enable_thinking is False

    def test_anthropic_adapter_signature_and_pending_tool_flush(self):
        from vmlx_engine.api.anthropic_adapter import AnthropicStreamAdapter, to_anthropic_response

        resp = to_anthropic_response(
            {
                "id": "chatcmpl-1",
                "model": "test",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "42", "reasoning": "21+21"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            },
            "test",
        )
        thinking_blocks = [b for b in resp["content"] if b.get("type") == "thinking"]
        assert len(thinking_blocks) == 1
        assert thinking_blocks[0].get("signature") == "dm1seA=="

        adapter = AnthropicStreamAdapter("msg_1", "test")
        # Feed a real streaming tool-call chunk with name+arguments but missing id,
        # then finalize() must flush it with a generated toolu_ id and tool_use stop_reason.
        adapter.process_chunk(
            "data: " + json.dumps({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {"name": "ping", "arguments": '{"x": 1}'},
                        }]
                    },
                    "finish_reason": None,
                }]
            })
        )
        events = adapter.finalize()
        joined = "".join(events)
        assert '"type": "tool_use"' in joined or '"type":"tool_use"' in joined
        assert '"name": "ping"' in joined or '"name":"ping"' in joined
        assert '"partial_json": "{\\"x\\": 1}"' in joined or '"partial_json":"{\\"x\\": 1}"' in joined
        assert '"stop_reason": "tool_use"' in joined or '"stop_reason":"tool_use"' in joined

    def test_ollama_adapter_does_not_mutate_body_and_forwards_penalties(self):
        from vmlx_engine.api.ollama_adapter import ollama_chat_to_openai

        body = {
            "model": "demo",
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"presence_penalty": 1.25, "frequency_penalty": 0.4, "temperature": 0.6},
        }
        orig = json.dumps(body, sort_keys=True)
        req = ollama_chat_to_openai(body)
        assert json.dumps(body, sort_keys=True) == orig
        assert req["presence_penalty"] == 1.25
        assert req["frequency_penalty"] == 0.4

    def test_ernie_and_hy4_forward_finished_flag_and_tag_token_seqs(self):
        from vmlx_engine.reasoning.ernie_parser import ErnieReasoningParser
        from vmlx_engine.reasoning.gemma4_parser import Gemma4ReasoningParser
        from vmlx_engine.reasoning.gptoss_parser import GptOssReasoningParser
        from vmlx_engine.reasoning.hy4_parser import Hy4ReasoningParser
        from vmlx_engine.reasoning.inkling_parser import InklingReasoningParser
        from vmlx_engine.reasoning.muse_glimmer_parser import MuseGlimmerReasoningParser

        for cls in (ErnieReasoningParser, Hy4ReasoningParser):
            p = cls()
            p.reset_state(think_in_prompt=False)
            d = p.extract_reasoning_streaming("", "<thi", "<thi", finished=True)
            assert d is not None and d.content == "<thi"

        class _FakeTok:
            def encode(self, s, add_special_tokens=False):
                return [ord(c) for c in s[:4]]

        for cls in (Gemma4ReasoningParser, InklingReasoningParser, GptOssReasoningParser, MuseGlimmerReasoningParser):
            seqs = cls().reasoning_tag_token_seqs(_FakeTok())
            assert seqs["start"] and seqs["end"]

    def test_chat_template_kwargs_qwen4_and_hy4_disable_priority(self):
        from vmlx_engine.utils.chat_template_kwargs import build_chat_template_kwargs

        hy_off = build_chat_template_kwargs(
            model_type="hy_v4_flash",
            enable_thinking=False,
            extra={"reasoning_effort": "high"},
        )
        assert hy_off["enable_thinking"] is False
        assert hy_off.get("reasoning_effort") == "no_think"

        q4_min = build_chat_template_kwargs(
            model_type="qwen4_moe",
            enable_thinking=True,
            extra={"reasoning_effort": "minimal"},
        )
        assert q4_min["reasoning_effort"] == "low"

        q4_max = build_chat_template_kwargs(
            model_type="qwen4_exp",
            enable_thinking=True,
            extra={"reasoning_effort": "max"},
        )
        assert q4_max["reasoning_effort"] == "xhigh"

        q4_off = build_chat_template_kwargs(
            model_type="qwen4_moe",
            enable_thinking=False,
            extra={"reasoning_effort": "high"},
        )
        assert q4_off["enable_thinking"] is False
        assert q4_off["reasoning_effort"] == "off"

    def test_inkling_none_effort_allowed_and_penalties_exposed_on_defaults(self, tmp_path):
        import vmlx_engine.server as server

        bundle = tmp_path / "gen-penalties-bundle"
        bundle.mkdir()
        (bundle / "config.json").write_text('{"model_type": "qwen3"}')
        (bundle / "generation_config.json").write_text(
            json.dumps({
                "temperature": 0.7,
                "top_p": 0.8,
                "presence_penalty": 1.5,
                "frequency_penalty": 0.2,
            })
        )
        assert server._resolve_bundle_token_penalty(None, "presence_penalty", str(bundle)) == 1.5
        assert server._resolve_bundle_token_penalty(None, "frequency_penalty", str(bundle)) == 0.2

        # Inkling 2 supports reasoning_effort="none" without raising HTTPException
        eff_off = server._resolve_enable_thinking(
            request_value=None,
            ct_kwargs={},
            tools_present=False,
            model_key=str(bundle),
            engine=None,
            auto_detect=False,
            reasoning_effort="none",
        )
        assert eff_off is False
