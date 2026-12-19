# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for v1.6.102 speedups, hybrid SSM checkpoints, MTP #313, and parsers."""

from __future__ import annotations

import json
import mlx.core as mx
import mlx.nn as nn
import pytest


# ---------------------------------------------------------------------------
# 1. Parser hardenings (ATEM, Muse Glimmer, XML unbalanced outer, nullable schema)
# ---------------------------------------------------------------------------


def test_atem_strict_json_whitespace_and_embedded_close_tags():
    from vmlx_engine.tool_parsers.atem_tool_parser import AtemToolParser

    parser = AtemToolParser()

    # Non-finite JSON constants must remain strings and emit strict RFC 8259 JSON.
    raw_nan = (
        "<atem:function_calls>\n"
        '<atem:invoke\n  name="calc">\n'
        '<atem:parameter\n  name="x">NaN</atem:parameter>\n'
        '<atem:parameter name="y">Infinity</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls>"
    )
    res = parser.extract_tool_calls(raw_nan)
    assert res.tools_called is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0]["name"] == "calc"
    parsed = json.loads(
        res.tool_calls[0]["arguments"],
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    assert parsed == {"x": "NaN", "y": "Infinity"}

    # Embedded </atem:parameter> inside a code payload must not truncate the argument.
    raw_embed = (
        "<atem:function_calls>"
        '<atem:invoke name="write_file">'
        '<atem:parameter name="content">line1 </atem:parameter> line2</atem:parameter>'
        "</atem:invoke>"
        "</atem:function_calls>"
    )
    res_e = parser.extract_tool_calls(
        raw_embed,
        request={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"content": {"type": "string"}},
                        },
                    },
                }
            ]
        },
    )
    assert res_e.tools_called is True
    assert json.loads(res_e.tool_calls[0]["arguments"]) == {
        "content": "line1 </atem:parameter> line2"
    }

    # Bare <atem:invoke> without <atem:function_calls> streams cleanly on close.
    bare = '<atem:invoke name="ping"><atem:parameter name="host">1.1.1.1</atem:parameter></atem:invoke>'
    assert parser.extract_tool_calls_streaming("", bare[:-1], ">", [], [], []) is None
    stream_res = parser.extract_tool_calls_streaming(bare[:-1], bare, ">", [], [], [])
    assert stream_res is not None
    assert stream_res.tools_called is True
    assert stream_res.tool_calls[0]["name"] == "ping"

    # AutoToolParser must also recognize ATEM blocks cleanly.
    from vmlx_engine.tool_parsers.auto_tool_parser import AutoToolParser

    auto_res = AutoToolParser().extract_tool_calls(raw_nan)
    assert auto_res.tools_called is True
    assert len(auto_res.tool_calls) == 1
    assert auto_res.tool_calls[0]["name"] == "calc"

    # Wrapped <atem:function_calls> streaming must NOT split prematurely on an
    # embedded </atem:function_calls> literal inside a parameter payload.
    w1 = (
        '<atem:function_calls><atem:invoke name="doc">'
        '<atem:parameter name="txt">nested <atem:function_calls>x</atem:function_calls>'
    )
    w2 = w1 + "</atem:parameter></atem:invoke></atem:function_calls>"
    assert parser.extract_tool_calls_streaming("", w1, w1, [], [], []) is None
    w_out = parser.extract_tool_calls_streaming(
        w1, w2, "</atem:parameter></atem:invoke></atem:function_calls>", [], [], []
    )
    assert w_out is not None and w_out.tools_called is True
    assert w_out.tool_calls[0]["name"] == "doc"


def test_muse_glimmer_reasoning_parser_preserves_short_plain_words():
    from vmlx_engine.reasoning.muse_glimmer_parser import MuseGlimmerReasoningParser

    p = MuseGlimmerReasoningParser()
    for word in ("a", "as", "to", "assistant"):
        reasoning, content = p.extract_reasoning(word)
        assert reasoning is None
        assert content == word
        p.reset_state()
        msg = p.extract_reasoning_streaming("", word, word, finished=True)
        assert msg is not None and msg.content == word and msg.reasoning is None

    # Genuine truncated headers containing structural markers still suppress leaks.
    for trunc in ("to=self<|mess", "<|start|>assistant", "<|start|>assistant to=user"):
        reasoning, content = p.extract_reasoning(trunc)
        assert reasoning is None and content is None


def test_xml_and_qwen_preserve_embedded_unclosed_function_tag_in_parameter():
    from vmlx_engine.tool_parsers import ToolParserManager

    payload = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=content>\n"
        "example <function=foo> literal text\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    for alias in ("xml_function", "qwen", "step3p5"):
        res = ToolParserManager.get_tool_parser(alias)().extract_tool_calls(payload)
        assert res.tools_called is True, f"{alias} dropped call"
        assert res.tool_calls[0]["name"] == "write_file"
        assert json.loads(res.tool_calls[0]["arguments"]) == {
            "content": "example <function=foo> literal text"
        }


def test_muse_glimmer_reasoning_char_streaming_and_eof():
    from vmlx_engine.reasoning.muse_glimmer_parser import MuseGlimmerReasoningParser

    sample = (
        " to=self<|message|>Check step 1.<|eom|>"
        "<|start|>assistant to=user<|message|>Final answer with <|start|>assistant prose.<|eot|>"
    )
    batch_r, batch_c = MuseGlimmerReasoningParser().extract_reasoning(sample)
    assert batch_r == "Check step 1."
    assert batch_c == "Final answer with <|start|>assistant prose."

    sp = MuseGlimmerReasoningParser()
    prev = ""
    got_r, got_c = [], []
    for ch in sample:
        curr = prev + ch
        delta = sp.extract_reasoning_streaming(prev, curr, ch, finished=False)
        if delta is not None:
            if delta.reasoning:
                got_r.append(delta.reasoning)
            if delta.content:
                got_c.append(delta.content)
        prev = curr
    tail = sp.extract_reasoning_streaming(prev, prev, "", finished=True)
    if tail is not None:
        if tail.reasoning:
            got_r.append(tail.reasoning)
        if tail.content:
            got_c.append(tail.content)
    assert "".join(got_r).strip() == batch_r
    assert "".join(got_c).strip() == batch_c


def test_convert_tools_normalizes_nullable_unions_without_mutating_input():
    from vmlx_engine.api.tool_calling import convert_tools_for_template

    original = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search docs",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": ["string", "null"]},
                        "limit": {"type": ["integer", "null"]},
                        "mixed": {"type": ["string", "integer"]},
                        "tags": {
                            "type": "array",
                            "items": {"type": ["string", "null"]},
                        },
                    },
                },
            },
        }
    ]
    out = convert_tools_for_template(original)
    assert out is not None
    props = out[0]["function"]["parameters"]["properties"]
    assert props["query"] == {"type": "string", "nullable": True}
    assert props["limit"] == {"type": "integer", "nullable": True}
    assert props["mixed"] == {"type": ["string", "integer"]}
    assert props["tags"]["items"] == {"type": "string", "nullable": True}
    # Original schema must not be mutated (validation still sees JSON Schema 2020-12 union)
    assert original[0]["function"]["parameters"]["properties"]["query"] == {
        "type": ["string", "null"]
    }


# ---------------------------------------------------------------------------
# 2. Hybrid SSM periodic checkpoint interval & min_span_recency thinning (#315)
# ---------------------------------------------------------------------------


def test_hybrid_checkpoint_interval_env_and_min_span_recency(monkeypatch):
    from vmlx_engine.mllm_batch_generator import (
        _hybrid_boundary_checkpoint_every,
        _thin_periodic_boundaries_min_span_recency,
    )

    monkeypatch.delenv("VMLX_HYBRID_CHECKPOINT_INTERVAL", raising=False)
    monkeypatch.delenv("VMLX_HYBRID_BOUNDARY_CHECKPOINT_TOKENS", raising=False)
    assert _hybrid_boundary_checkpoint_every() == 4096

    monkeypatch.setenv("VMLX_HYBRID_CHECKPOINT_INTERVAL", "8192")
    assert _hybrid_boundary_checkpoint_every() == 8192

    # 50 checkpoints across a 200K prompt thinned to 16 keeps first + newest quarter dense.
    pts = [4096 * k for k in range(1, 51)]
    thinned = _thin_periodic_boundaries_min_span_recency(pts, 16)
    assert len(thinned) == 16
    assert thinned[0] == pts[0]
    assert thinned[-4:] == pts[-4:]
    assert thinned == sorted(set(thinned))


# ---------------------------------------------------------------------------
# 3. Native MTP AR-safety copy accounting & early-abort reason (#313)
# ---------------------------------------------------------------------------


def test_native_mtp_early_abort_reason_reports_150_ratio():
    from vmlx_engine.native_mtp_ar_safety import (
        ArSafetyState,
        PROBE_EARLY_ABORT_RATIO,
        ar_safety_step,
    )

    st = ArSafetyState(prompt_tokens=1024)
    t = 1.0
    emitted = 0
    trip = None
    for c in range(1, 10):
        t += 0.050  # 50 ms/tok vs 20 ms AR -> 2.5x > 1.5x early abort
        emitted += 1
        trip = ar_safety_step(
            st,
            cycles=c,
            emitted=emitted,
            now=t,
            seed_ar_ms=20.0,
            margin=0.91,
            probe=True,
            baseline_measured=True,
        )
        if trip is not None:
            break
    assert trip is not None
    assert trip.margin == pytest.approx(PROBE_EARLY_ABORT_RATIO)
    assert f"x{PROBE_EARLY_ABORT_RATIO:.2f}" in trip.reason(1)


def test_native_mtp_copy_accounting_helpers():
    from vmlx_engine.mllm_batch_generator import (
        MLLMNativeMTPState,
        _mllm_mtp_head_clock,
        _native_mtp_reentry_total_cost,
    )

    st = MLLMNativeMTPState(depth=2)
    st.consumer_wait_s = 0.25
    st.copy_wall_s = 0.10
    st.copy_emitted_tokens = 12
    st.stats.cycles = 4
    st.stats.accepted_tokens = 4
    st.reentry_accounting = (10.0, 2)
    # Re-entry total cost must credit copy_emitted_tokens (2 + 4 + 4 + 12 = 22)
    res = _native_mtp_reentry_total_cost(st, now=10.44)
    assert res is not None
    tokens, wall_ms, ms_per_tok = res
    assert tokens == 22
    assert ms_per_tok == pytest.approx(20.0, rel=1e-3)
    # Head clock subtracts both consumer_wait_s and copy_wall_s
    hc = _mllm_mtp_head_clock(st)
    assert hc > 0.0


# ---------------------------------------------------------------------------
# 4. Universal M1-M5 kernels (pad8 D=256, 6-bit M3 MoE, Lane/M3 INT8 hook, App Nap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 4, 8, 12, 16])
def test_qwen35_pad8_causal_sdpa_matches_reference(rows):
    from vmlx_engine.metal import qwen35_flash_decode as fd

    mx.random.seed(42 + rows)
    q = mx.random.normal((1, 24, rows, 256)).astype(mx.bfloat16)
    k = mx.random.normal((1, 4, 2048, 256)).astype(mx.bfloat16)
    v = mx.random.normal((1, 4, 2048, 256)).astype(mx.bfloat16)
    scale = 256 ** -0.5
    got = fd._pad8_causal_sdpa(q, k, v, scale)
    ref = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask="causal" if rows > 1 else None
    )
    mx.eval(got, ref)
    assert got.shape == ref.shape
    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert err < 2e-3


def test_grouped_m3_6bit_moe_default_off():
    from vmlx_engine.metal.qwen4_grouped_affine_moe_nax import grouped_m3_moe_enabled

    assert grouped_m3_moe_enabled() is False


@pytest.mark.parametrize("rows", [8, 12, 16])
def test_grouped_m3_6bit_moe_matches_switchglu(rows, monkeypatch):
    from mlx_lm.models.switch_layers import SwiGLU, SwitchGLU
    from vmlx_engine.metal.dedup_affine_moe_v3 import direct_moe_dedup_slots

    monkeypatch.setenv("VMLX_QWEN4_GROUPED_M3_MOE", "1")
    mx.random.seed(100 + rows)
    sw = SwitchGLU(256, 256, 16, activation=SwiGLU())
    sw.gate_proj = sw.gate_proj.to_quantized(group_size=64, bits=6)
    sw.up_proj = sw.up_proj.to_quantized(group_size=64, bits=6)
    sw.down_proj = sw.down_proj.to_quantized(group_size=64, bits=6)
    for p in (sw.gate_proj, sw.up_proj, sw.down_proj):
        p.scales = p.scales.astype(mx.float16)
        p.biases = p.biases.astype(mx.float16)
    sw.eval()
    x = mx.random.normal((1, rows, 256)).astype(mx.float16) * 0.25
    inds = mx.random.randint(0, 16, (1, rows, 4)).astype(mx.uint32)
    ref = sw(x, inds).reshape(rows, 4, 256)
    got = direct_moe_dedup_slots(sw, x, inds)
    assert got is not None
    mx.eval(ref, got)
    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert err < 5e-2


def test_muse_glimmer_prepare_runtime_zero_duplication_and_parity():
    import mlx.nn as nn
    from vmlx_engine.models.muse_glimmer_register import register_muse_glimmer_runtime

    register_muse_glimmer_runtime()
    from mlx_vlm.models.muse_glimmer.config import ModelConfig, TextConfig
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model

    mx.random.seed(77)
    tcfg = TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=32,
    )
    mcfg = ModelConfig(text_config=tcfg, vision_config=None)
    model = Model(mcfg)
    for layer in model.language_model.model.layers:
        nn.quantize(layer, group_size=64, bits=4)
    mx.eval(model.parameters())

    # Capture unpacked reference before prepare_runtime replaces sibling linears
    model.language_model.model._runtime_prepared = True
    toks = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    ref = model(toks)
    mx.eval(ref)

    model.language_model.model._runtime_prepared = False
    packed = model.prepare_runtime()
    assert packed == 4  # 2 layers x (4-way QKV-Gate + 2-way Gate-Up)
    for layer in model.layers:
        assert layer.self_attn.qkvg_group is not None
        assert layer.self_attn.q_proj is None
        assert layer.self_attn.k_proj is None
        assert layer.self_attn.v_proj is None
        assert layer.self_attn.gate_proj is None
        assert layer.mlp.gate_up_group is not None
        assert layer.mlp.gate_proj is None
        assert layer.mlp.up_proj is None

    got = model(toks)
    mx.eval(got)
    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert err < 2e-3


@pytest.mark.parametrize("rows", [3, 4, 8, 12, 16])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_q8_kv_tier_a_pad8_verify_matches_dequant_reference(rows, head_dim):
    from vmlx_engine.metal.quantized_flash_decode import quantized_flash_decode

    mx.random.seed(200 + rows + head_dim)
    B, Hq, Hkv, N = 1, 16, 2, 2048
    scale = head_dim ** -0.5
    q = mx.random.normal((B, Hq, rows, head_dim)).astype(mx.bfloat16) * 0.25
    kf = mx.random.normal((B, Hkv, N, head_dim)).astype(mx.bfloat16) * 0.25
    vf = mx.random.normal((B, Hkv, N, head_dim)).astype(mx.bfloat16) * 0.25
    qk = mx.quantize(kf, group_size=64, bits=8, mode="affine")
    qv = mx.quantize(vf, group_size=64, bits=8, mode="affine")
    dk = mx.dequantize(*qk, group_size=64, bits=8, mode="affine").astype(mx.bfloat16)
    dv = mx.dequantize(*qv, group_size=64, bits=8, mode="affine").astype(mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(q, dk, dv, scale=scale, mask="causal")
    got = quantized_flash_decode(q, qk, qv, scale=scale, mask="causal", group_size=64, bits=8)
    mx.eval(ref, got)
    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert err < 2e-3


def test_muse_glimmer_prefill_last_logits_only_flag_and_slice():
    from vmlx_engine.models.muse_glimmer_register import register_muse_glimmer_runtime

    register_muse_glimmer_runtime()
    from mlx_vlm.models.muse_glimmer.config import ModelConfig, TextConfig
    from mlx_vlm.models.muse_glimmer.language import LanguageModel
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model

    assert getattr(LanguageModel.__call__, "_vmlx_prefill_last_logits_only", False) is True
    assert getattr(Model.__call__, "_vmlx_prefill_last_logits_only", False) is True

    tcfg = TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=32,
    )
    mcfg = ModelConfig(text_config=tcfg, vision_config=None)
    model = Model(mcfg)
    toks = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    full = model(toks, prefill_last_logits_only=False)
    last_only = model(toks, prefill_last_logits_only=True)
    mx.eval(full, last_only)
    assert full.shape == (1, 5, 128)
    assert last_only.shape == (1, 1, 128)
    assert float(mx.max(mx.abs(full[:, -1:, :] - last_only)).item()) < 1e-3
    assert int(mx.argmax(full[0, -1]).item()) == int(mx.argmax(last_only[0, 0]).item())


def test_thermal_inference_activity_refcount_safe(monkeypatch):
    from vmlx_engine.utils import thermal

    with thermal.inference_activity():
        with thermal.inference_activity():
            pass
    monkeypatch.setenv("VMLX_DISABLE_APP_NAP_GUARD", "1")
    with thermal.inference_activity():
        pass
