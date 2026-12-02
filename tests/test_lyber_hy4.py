# SPDX-License-Identifier: Apache-2.0
"""Unit, Metal-kernel parity, DFly2 V2, prefix-cache, and registry tests for Lyber HY4 (`lyber_hy4_text`)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.model_config_registry import get_model_config_registry
from vmlx_engine.models.lyber_hy4.dfly2 import (
    DFly2Stats,
    HY4PrefixCache,
    Hy4DFly2Drafter,
    RollingSuffixLookup,
    _repeated_thinking_suffix,
    dfly2_generate_tokens,
)
from vmlx_engine.models.lyber_hy4.language import (
    FusedSwitchGLU,
    Model,
    ModelArgs,
    _hc_expand_compiled,
    _hc_pre_op,
    _indexer_score_32_kernel,
    _moe_combine,
    _moe_combine_compiled,
    _partition_scores,
    _router_g1_kernel,
    _router_kernel,
)
from vmlx_engine.models.lyber_hy4.runtime import _load_reasoning_close_head, _stop_prefix_hold, is_lyber_hy4_model
from vmlx_engine.reasoning import get_parser
from vmlx_engine.tool_parsers.abstract_tool_parser import ToolParserManager
from vmlx_engine.utils.chat_template_kwargs import build_chat_template_kwargs


def _mini_hy4_args(*, num_layers: int = 2, n_experts: int = 8, top_k: int = 2, index_topk: int = 8) -> ModelArgs:
    return ModelArgs(
        model_type="lyber_hy4_text",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=n_experts,
        routed_scaling_factor=2.827,
        kv_lora_rank=64,
        q_lora_rank=64,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=32,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=top_k,
        first_k_dense_replace=1,
        max_position_embeddings=1024,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        index_head_dim=64,
        index_n_heads=4,
        index_topk=index_topk,
        hc_mult=4,
        hc_eps=1e-6,
        hc_magnitude=2.0,
        swiglu_limit=10.0,
        indexer_types=["full", "full"] + ["shared"] * max(0, num_layers - 2),
        fused_attn_in_proj=True,
        fused_mlp_gate_up=True,
    )


def _mini_dfly_cfg(args: ModelArgs) -> dict:
    return {
        "model_type": "hy4_dfly2",
        "num_hidden_layers": 2,
        "block_size": 5,
        "mask_token_id": 6,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "num_attention_heads": args.num_attention_heads,
        "q_lora_rank": args.q_lora_rank,
        "kv_lora_rank": args.kv_lora_rank,
        "qk_nope_head_dim": args.qk_nope_head_dim,
        "qk_rope_head_dim": args.qk_rope_head_dim,
        "v_head_dim": args.v_head_dim,
        "rms_norm_eps": args.rms_norm_eps,
        "rope_theta": args.rope_theta,
        "max_position_embeddings": args.max_position_embeddings,
        "target_kv_layers": [0, 1],
        "target_index_layer": [0, 1],
        "target_index_topk": args.index_topk,
        "attn_causal": True,
        "quant_bits": 0,
    }


def _init_mini_model(args: ModelArgs) -> Model:
    mx.random.seed(42)
    m = Model(args)
    # Give PackedExperts valid non-zero MXFP4 scales so SwiGLU outputs are finite and varied
    for layer in m.layers:
        if hasattr(layer.mlp, "switch_mlp"):
            sw = layer.mlp.switch_mlp
            sw.gate_up_proj.weight = mx.random.randint(0, 2**31, sw.gate_up_proj.weight.shape, dtype=mx.uint32)
            sw.gate_up_proj.scales = mx.full(sw.gate_up_proj.scales.shape, 121, dtype=mx.uint8)
            sw.down_proj.weight = mx.random.randint(0, 2**31, sw.down_proj.weight.shape, dtype=mx.uint32)
            sw.down_proj.scales = mx.full(sw.down_proj.scales.shape, 121, dtype=mx.uint8)
    # Cast model weights cleanly to BF16 except cast_predicate exclusions
    m.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    for layer in m.layers:
        if hasattr(layer.mlp, "gate"):
            layer.mlp.gate.weight = layer.mlp.gate.weight.astype(mx.float32)
            layer.mlp.gate.e_score_correction_bias = layer.mlp.gate.e_score_correction_bias.astype(mx.float32)
        for hc in (layer.hc_attn_layer.hc_pre, layer.hc_mlp_layer.hc_pre):
            hc.hc_base = hc.hc_base.astype(mx.float32)
            hc.hc_scale = hc.hc_scale.astype(mx.float32)
    m.model.hc_head.hc_head_base = m.model.hc_head.hc_head_base.astype(mx.float32)
    m.model.hc_head.hc_head_scale = m.model.hc_head.hc_head_scale.astype(mx.float32)
    mx.eval(m.parameters())
    return m


class TestLyberHy4RegistryAndParsers(unittest.TestCase):
    def test_model_config_registry_lookup(self):
        reg = get_model_config_registry()
        with tempfile.TemporaryDirectory() as bundle:
            (Path(bundle) / "config.json").write_text(json.dumps({"model_type": "lyber_hy4_text"}))
            cfg = reg.lookup(bundle)
        self.assertEqual(cfg.family_name, "lyber_hy4")
        self.assertEqual(cfg.reasoning_parser, "hy4")
        self.assertEqual(cfg.tool_parser, "hunyuan")
        self.assertTrue(cfg.supports_thinking)
        self.assertTrue(cfg.think_in_template)
        self.assertTrue(cfg.supports_native_tools)

    def test_chat_template_kwargs_mapping(self):
        kw_off = build_chat_template_kwargs(enable_thinking=False, model_type="lyber_hy4_text")
        self.assertEqual(kw_off.get("reasoning_effort"), "no_think")
        self.assertNotIn("thinking", kw_off)

        kw_on = build_chat_template_kwargs(enable_thinking=True, model_type="lyber_hy4_text")
        self.assertEqual(kw_on.get("reasoning_effort"), "high")

        kw_explicit = build_chat_template_kwargs(
            enable_thinking=None,
            extra={"reasoning_effort": "no_think"},
            model_type="lyber_hy4_text",
        )
        self.assertEqual(kw_explicit.get("reasoning_effort"), "no_think")

    def test_reasoning_and_tool_parser_aliases(self):
        rp_cls = get_parser("lyber_hy4")
        rp = rp_cls()
        rp.reset_state(think_in_prompt=True)
        reasoning, content = rp.extract_reasoning("Compute 17*23=391.</think:opensource>391")
        self.assertEqual(reasoning, "Compute 17*23=391.")
        self.assertEqual(content, "391")

        tp_cls = ToolParserManager.get_tool_parser("lyber_hy4")
        tp = tp_cls()
        raw = (
            "<tool_calls:opensource><tool_call:opensource>check_disk"
            "<arg_key:opensource>path</arg_key:opensource>"
            "<arg_value:opensource>/tmp</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        parsed = tp.extract_tool_calls(raw)
        self.assertTrue(parsed.tools_called)
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0]["name"], "check_disk")
        self.assertEqual(json.loads(parsed.tool_calls[0]["arguments"]), {"path": "/tmp"})

    def test_stop_prefix_hold(self):
        emit, hold, hit = _stop_prefix_hold("hello wor", ("world",))
        self.assertEqual(emit, "hello ")
        self.assertEqual(hold, "wor")
        self.assertFalse(hit)

        emit2, hold2, hit2 = _stop_prefix_hold(hold + "ld!", ("world",))
        self.assertEqual(emit2, "")
        self.assertEqual(hold2, "")
        self.assertTrue(hit2)


class TestLyberHy4MetalKernelsAndModel(unittest.TestCase):
    def test_metal_kernels_parity(self):
        if not mx.metal.is_available():
            self.skipTest("Metal GPU required")
        mx.random.seed(7)
        from mlx_lm.models.deepseek_v32 import group_expert_select

        # 1. hy4_hc_pre_exact & hy4_hc_expand
        args = _mini_hy4_args()
        m = _init_mini_model(args)
        hc_pre = m.layers[0].hc_attn_layer.hc_pre
        x_hc = (mx.random.normal((1, 20, 4, 128)) * 0.3).astype(mx.bfloat16)
        mx.eval(x_hc)
        u_m, p_m = hc_pre(x_hc)
        u_r, p_r = _hc_pre_op(x_hc, hc_pre.hc_fn, hc_pre.hc_base, hc_pre.hc_scale, 1e-6, 2.0, 1e-5)
        mx.eval(u_m, p_m, u_r, p_r)
        self.assertLess(float(mx.max(mx.abs(p_m - p_r)).item()), 1e-4)
        self.assertLess(float(mx.max(mx.abs(u_m.astype(mx.float32) - u_r.astype(mx.float32))).item()), 2e-2)

        from vmlx_engine.models.lyber_hy4.language import _hc_expand

        e_m = _hc_expand(u_m, x_hc, p_m)
        e_r = _hc_expand_compiled(u_m, x_hc, p_m)
        mx.eval(e_m, e_r)
        self.assertLess(float(mx.max(mx.abs(e_m.astype(mx.float32) - e_r.astype(mx.float32))).item()), 2e-2)

        # 2. hy4_router_256_g1 & hy4_group_router (n_group=1 and n_group=8)
        logits = mx.random.normal((1, 12, 256)).astype(mx.float32)
        bias = mx.random.normal((256,)).astype(mx.float32) * 0.1
        mx.eval(logits, bias)
        for n_grp, topk_grp, kern in ((1, 1, _router_g1_kernel), (8, 4, _router_kernel)):
            ri, rs = group_expert_select(logits, bias, 8, n_grp, topk_grp, 2.827, True)
            mi, ms = kern(
                inputs=[logits.reshape(12, 256), bias, mx.array([2.827], dtype=mx.float32)],
                output_shapes=[(12, 8), (12, 8)],
                output_dtypes=[mx.uint32, mx.bfloat16],
                grid=(12 * 256, 1, 1),
                threadgroup=(256, 1, 1),
            )
            mx.eval(ri, rs, mi, ms)
            for r in range(12):
                self.assertEqual(set(ri[0, r].tolist()), set(mi[r].tolist()))

        # 3. hy4_moe_combine parity
        routed = (mx.random.normal((1, 8, 8, 128)) * 0.2).astype(mx.bfloat16)
        sc = mx.softmax(mx.random.normal((1, 8, 8)), axis=-1).astype(mx.bfloat16)
        sh = (mx.random.normal((1, 8, 128)) * 0.2).astype(mx.bfloat16)
        mx.eval(routed, sc, sh)
        c_m = _moe_combine(routed, sc, sh)
        c_r = _moe_combine_compiled(routed, sc, sh)
        mx.eval(c_m, c_r)
        self.assertLess(float(mx.max(mx.abs(c_m.astype(mx.float32) - c_r.astype(mx.float32))).item()), 2e-2)

        # 4. hy4_indexer_scores_32 parity
        q32 = mx.random.normal((1, 32, 5, 128)).astype(mx.bfloat16)
        k32 = mx.random.normal((1, 1, 64, 128)).astype(mx.bfloat16)
        w32 = mx.random.normal((1, 5, 32)).astype(mx.bfloat16)
        m32 = mx.tril(mx.ones((5, 64), dtype=mx.bool_), k=59)[None, None]
        mx.eval(q32, k32, w32, m32)
        ref_tk = _partition_scores(16, True)(q32, k32, w32, m32)[..., -16:]
        sc32 = _indexer_score_32_kernel(
            inputs=[mx.contiguous(q32[0].transpose(1, 0, 2)), k32[0, 0], w32[0], mx.array([59, 1], dtype=mx.int32)],
            output_shapes=[(5, 64)],
            output_dtypes=[mx.float32],
            grid=(256, 5, 1),
            threadgroup=(256, 1, 1),
        )[0]
        met_tk = mx.argpartition(sc32, kth=-16, axis=-1)[None, None, :, -16:]
        mx.eval(ref_tk, met_tk)
        overlap = len(set(ref_tk[0, 0, -1].tolist()) & set(met_tk[0, 0, -1].tolist())) / 16.0
        self.assertGreaterEqual(overlap, 0.93)

    def test_fused_switch_glu_l1_zero_scatter_exact(self):
        args = _mini_hy4_args()
        m = _init_mini_model(args)
        sw: FusedSwitchGLU = m.layers[1].mlp.switch_mlp
        x = (mx.random.normal((1, 1, args.hidden_size)) * 0.2).astype(mx.bfloat16)
        idx = mx.array([[[5, 1]]], dtype=mx.uint32)
        sc = mx.array([[[0.6, 0.4]]], dtype=mx.bfloat16)
        sh = (mx.random.normal((1, 1, args.hidden_size)) * 0.2).astype(mx.bfloat16)
        mx.eval(x, idx, sc, sh)
        fast = sw(x, idx, scores=sc, shared=sh)
        ref = _moe_combine(sw(x, idx), sc, sh)
        mx.eval(fast, ref)
        self.assertEqual(float(mx.max(mx.abs(fast.astype(mx.float32) - ref.astype(mx.float32))).item()), 0.0)

    def test_mini_model_and_dfly2_lossless_parity_and_prefix_cache(self):
        args = _mini_hy4_args(index_topk=12)
        model = _init_mini_model(args)
        self.assertTrue(is_lyber_hy4_model(model))

        drafter = Hy4DFly2Drafter(_mini_dfly_cfg(args))
        drafter.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        mx.eval(drafter.parameters())

        # Prompt > index_topk so sparse path + DFly2 capture both exercise!
        prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]

        # Pure AR reference (10 greedy tokens)
        c_ar = model.make_cache()
        lg = model(mx.array([prompt], dtype=mx.int32), cache=c_ar, last_only=True)
        mx.eval(lg)
        ar_toks = [int(mx.argmax(lg[0, -1]).item())]
        for _ in range(9):
            lg = model(mx.array([[ar_toks[-1]]], dtype=mx.int32), cache=c_ar, last_only=True)
            mx.eval(lg)
            ar_toks.append(int(mx.argmax(lg[0, -1]).item()))

        # DFly2 V2 greedy generation MUST match AR bit-for-bit (10/10 exact!)
        pc = HY4PrefixCache(max_entries=2, max_bytes=64 * 1024**2)
        st = DFly2Stats()
        df_toks = list(
            dfly2_generate_tokens(
                model,
                drafter,
                prompt,
                max_tokens=10,
                temperature=0.0,
                prefill_step_size=8,
                prefix_cache=pc,
                stats=st,
                adaptive=True,
                allow_chain=True,
                allow_sam=True,
            )
        )
        self.assertEqual(df_toks, ar_toks)
        self.assertEqual(st.tokens, 10)
        self.assertGreater(st.rounds, 0)

        # Sampled (T=0.8, top_p=0.9) Leviathan/Chen rejection sampling runs cleanly
        st_s = DFly2Stats()
        s_toks = list(
            dfly2_generate_tokens(
                model,
                drafter,
                prompt,
                max_tokens=8,
                temperature=0.8,
                top_p=0.9,
                stats=st_s,
            )
        )
        self.assertEqual(len(s_toks), 8)

        # Prefix cache hit on longer prompt (>= 32 tokens)
        long_prompt = list(range(10, 52))
        st1 = DFly2Stats()
        _ = list(dfly2_generate_tokens(model, drafter, long_prompt, max_tokens=4, temperature=0.0, prefix_cache=pc, stats=st1))
        st2 = DFly2Stats()
        _ = list(dfly2_generate_tokens(model, drafter, long_prompt + [99, 100], max_tokens=4, temperature=0.0, prefix_cache=pc, stats=st2))
        self.assertGreaterEqual(st2.cached_tokens, 32)

    def test_repeated_thinking_excludes_prompt_and_overlapping_matches(self):
        passage = list(range(32))
        self.assertFalse(_repeated_thinking_suffix(passage * 4, 32))
        self.assertFalse(_repeated_thinking_suffix([7] * 127, 0))
        self.assertTrue(_repeated_thinking_suffix(passage * 4, 0))

    def test_answer_start_adjusts_prefill_and_verified_continuations(self):
        from types import SimpleNamespace

        args = _mini_hy4_args(index_topk=12)
        model = _init_mini_model(args)
        drafter = Hy4DFly2Drafter(_mini_dfly_cfg(args))
        drafter.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        close, answer = 52, 53

        def only(logits, token):
            return mx.where(mx.arange(logits.shape[-1]) == token, 0.0, -float("inf"))[None]

        head = SimpleNamespace(boundary_id=close, apply=lambda logits, hidden: only(logits, answer))

        def processor(history, logits):
            return logits if history[-1].item() == close else only(logits, close)

        for mode in ("fast", "exact"):
            with patch.dict(os.environ, {"VMLX_DSPARK_VERIFY": mode}):
                for temp in (0., 0.9):
                    out = list(dfly2_generate_tokens(
                        model, drafter, [11, 20, close], max_tokens=5, temperature=temp,
                        answer_start_head=head, enforce_reasoning_budget=False, logits_processors=[processor],
                    ))
                    self.assertEqual(out, [answer, close, answer, close, answer])

    def test_thinking_boundary_conditions_the_next_verified_token(self):
        args = _mini_hy4_args(index_topk=12)
        model = _init_mini_model(args)
        drafter = Hy4DFly2Drafter(_mini_dfly_cfg(args))
        drafter.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        mx.eval(drafter.parameters())
        prompt = [10, 20, 30, 40]
        think, close, answer, stop = 51, 52, 53, 60

        def generate(cap, native_close, temperature, natural_at=None, stop_at=None, enforce_budget=True):
            def distribution(history, logits):
                generated = history.tolist()[len(prompt):]
                if len(generated) == stop_at:
                    token = stop
                elif close in generated:
                    token = answer
                elif len(generated) == natural_at:
                    token = close
                else:
                    token = think
                return mx.where(mx.arange(logits.shape[-1]) == token, 0.0, -float("inf"))[None]

            return list(dfly2_generate_tokens(
                model, drafter, prompt, max_tokens=cap, thinking_end_id=native_close,
                enforce_reasoning_budget=enforce_budget,
                temperature=temperature, logits_processors=[distribution], stop_token_ids={stop},
            ))

        for verify in ("fast", "exact"):
            with patch.dict(os.environ, {"VMLX_DSPARK_VERIFY": verify, "HY4_MAX_THINKING_TOKENS": "20"}):
                for temp in (0.0, 0.9):
                    with self.subTest(verify=verify, temp=temp):
                        self.assertEqual(generate(8, close, temp), [think] * 5 + [close, answer, answer])
                        self.assertEqual(generate(2, close, temp), [close, answer])
                        self.assertEqual(generate(8, close, temp, natural_at=1), [think, close] + [answer] * 6)
                        self.assertEqual(generate(8, close, temp, enforce_budget=False), [think] * 8)
                        self.assertEqual(generate(8, close, temp, natural_at=6, enforce_budget=False),
                                         [think] * 6 + [close, answer])
                        self.assertEqual(generate(8, None, temp), [think] * 8)
                        self.assertEqual(generate(2, close, temp, stop_at=0), [stop])
                        self.assertEqual(generate(8, close, temp, stop_at=5), [think] * 5 + [stop])

                def accepted_drafts(*, max_draft, **kwargs):
                    return [think] * max_draft, None

                with patch.object(type(drafter), "draft_block", side_effect=accepted_drafts):
                    self.assertEqual(generate(8, close, 0), [think] * 5 + [close, answer, answer])
                    with patch.dict(os.environ, {"HY4_MAX_THINKING_TOKENS": "4096"}):
                        tokens = generate(512, close, 0)
                    boundary = tokens.index(close)
                    self.assertGreaterEqual(boundary, 256)
                    self.assertLess(boundary, 280)
                    self.assertEqual(tokens[boundary + 1:], [answer] * (511 - boundary))

                def naturally_closed_drafts(*, max_draft, **kwargs):
                    return ([close] + [answer] * max_draft)[:max_draft], None

                with patch.object(type(drafter), "draft_block", side_effect=naturally_closed_drafts):
                    self.assertEqual(generate(8, close, 0, natural_at=1), [think, close] + [answer] * 6)

    def test_private_close_projection_ends_at_first_model_close(self):
        args = _mini_hy4_args(index_topk=12)
        model = _init_mini_model(args)
        drafter = Hy4DFly2Drafter(_mini_dfly_cfg(args))
        drafter.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        prompt = [10, 20, 30, 40]
        close = 52

        def confident_close(hidden):
            return mx.full((*hidden.shape[:-1], 1), 10000, dtype=hidden.dtype)

        def check_phase(history, logits):
            emitted = history.tolist()[len(prompt):]
            if close in emitted:
                self.assertLess(logits[0, close].item(), 10000)
            if len(emitted) == 0:
                return mx.where(mx.arange(logits.shape[-1]) == 51, 0., -float("inf"))[None]
            return logits

        for verification in ("exact", "fast"):
            with patch.dict(os.environ, {"VMLX_DSPARK_VERIFY": verification}):
                result = list(dfly2_generate_tokens(
                    model, drafter, prompt, max_tokens=6, thinking_end_id=close,
                    reasoning_close_head=confident_close, logits_processors=[check_phase],
                ))
                self.assertEqual(result[:2], [51, close])

                def propose_close(*, max_draft, **kwargs):
                    return ([close] + [53] * max_draft)[:max_draft], None

                with patch.object(type(drafter), "draft_block", side_effect=propose_close):
                    accepted = list(dfly2_generate_tokens(
                        model, drafter, prompt, max_tokens=6, thinking_end_id=close,
                        reasoning_close_head=confident_close, logits_processors=[check_phase],
                    ))
                    self.assertEqual(accepted[:2], [51, close])

                with self.subTest(mode=verification, direct=True):
                    def unused(hidden):
                        self.fail("Direct decoding invoked private output projection")
                    list(dfly2_generate_tokens(model, drafter, prompt, max_tokens=4, reasoning_close_head=unused))

    def test_optional_reasoning_projection_matches_quantized_row(self):
        source = nn.Linear(64, 8, bias=False).to_quantized(group_size=64, bits=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reasoning_close.safetensors"
            self.assertIsNone(_load_reasoning_close_head(path, source))
            rows = {k: getattr(source, k)[3:4] for k in ("weight", "scales", "biases")}
            mx.save_safetensors(str(path), rows)
            probe = mx.ones((1, 4, 64))
            project = _load_reasoning_close_head(path, source)
            self.assertTrue(mx.allclose(project(probe), source(probe)[:, :, 3:4], atol=1e-4).item())
            rows["weight"] = source.weight
            mx.save_safetensors(str(path), rows)
            with self.assertRaises(ValueError):
                _load_reasoning_close_head(path, source)

    def test_rolling_suffix_lookup_and_cooldown(self):
        # Prompt repeats a 6-gram span followed by a deterministic continuation
        span = [11, 22, 33, 44, 55, 66]
        cont = [77, 88, 99, 101, 102]
        hist = [1, 2, 3] + span + cont + [200, 201, 202] + span
        sam = RollingSuffixLookup(hist, max_draft=8)
        cand = sam.lookup(hist, max_k=len(cont))
        self.assertEqual(cand, cont)

        # Low acceptance triggers 3-round cooldown
        sam.record_outcome(drafted=5, accepted=1)
        self.assertIsNone(sam.lookup(hist, max_k=len(cont)))
        self.assertIsNone(sam.lookup(hist, max_k=len(cont)))
        self.assertIsNone(sam.lookup(hist, max_k=len(cont)))
        self.assertEqual(sam.lookup(hist, max_k=len(cont)), cont)


def test_lyber_cache_allocates_exactly_the_appended_rows():
    model = Model(_mini_hy4_args())
    cache = model.make_cache()
    for layer in cache:
        for sub in layer.caches:
            assert sub.keys is None and sub.values is None
            for count in (1, 256, 5):
                keys = mx.ones((1, 1, count, 64), dtype=mx.bfloat16)
                values = mx.zeros((1, 1, count, 0), dtype=keys.dtype)
                sub.update_and_fetch(keys, values)
                assert sub.keys.shape[2] == sub.offset
                assert sub.keys.nbytes == sub.offset * 128
                assert sub.values.nbytes == 0


def test_tool_continuation_waits_only_when_ram_cannot_serve(tmp_path):
    import asyncio
    from concurrent.futures import Future
    from types import SimpleNamespace

    from mlx_lm.models.cache import CacheList
    from vmlx_engine.engine.simple import SimpleEngine
    from vmlx_engine.models.lyber_hy4.language import new_lyber_kv
    from vmlx_engine.models.lyber_hy4.session import LyberSessionCache

    async def check(ram_bytes, ram_hit):
        def empty():
            return [CacheList(new_lyber_kv())]

        session = LyberSessionCache(SimpleNamespace(make_cache=empty),
                                    SimpleNamespace(bos_token_id=1, eos_token_id=2),
                                    tmp_path, max_entries=1, max_bytes=ram_bytes)
        receipt = Future()
        session.ssd = SimpleNamespace(put=lambda entry: receipt)
        tokens = list(range(64))
        live = empty()
        live[0][0].update_and_fetch(mx.ones((1, 1, 64, 4)), mx.zeros((1, 1, 64, 0)))
        session.store(tokens, live, 64)

        engine = SimpleEngine.__new__(SimpleEngine)
        engine._publish_terminal_early(session.receipt, "first-tool")
        admission = asyncio.create_task(engine._await_prior_terminal_persistence("next-tool"))
        await asyncio.sleep(0)
        assert admission.done() == ram_hit
        if ram_hit:
            restored, length = session.restore(tokens + [9])
            assert length == 64 and mx.all(restored[0][0].keys == 1).item()
        receipt.set_result({"durable": True, "retained_tokens": 64, "outcome": "stored"})
        await asyncio.wait_for(admission, 2)
        await engine._await_prior_terminal_persistence(include_background=True)
        assert engine._last_durability["durable"]

    asyncio.run(check(2048, True))
    asyncio.run(check(0, False))
    asyncio.run(check(1, False))


def test_session_rotation_and_ssd_refault(tmp_path):
    from types import SimpleNamespace
    from mlx_lm.models.cache import CacheList, KVCache
    from vmlx_engine.models.lyber_hy4.session import LyberSessionCache

    def empty():
        return [CacheList(KVCache(), KVCache()), CacheList(KVCache())]

    def record(owner, key):
        cache = empty()
        for layer in cache:
            for sub in layer.caches:
                keys = mx.full((1, 1, 64, 32), key, dtype=mx.bfloat16)
                sub.update_and_fetch(keys, mx.zeros((1, 1, 64, 0), dtype=keys.dtype))
        owner.restore([key] * 64)
        owner.store([key] * 64, cache, 64)
        assert owner.receipt.result(timeout=10)["durable"]

    def open_store():
        return LyberSessionCache(SimpleNamespace(make_cache=empty),
                                SimpleNamespace(bos_token_id=1, eos_token_id=2),
                                tmp_path / "model", root=tmp_path / "pool", disk_bytes=32000,
                                max_entries=2, max_bytes=0)

    owner = open_store()
    try:
        record(owner, 40)
        record(owner, 41)
        # Reading the first record makes the second the oldest.
        assert owner.restore([40] * 64 + [1])[1] == 64
        record(owner, 42)
        assert owner.stats()["ram_bytes"] == 0
    finally:
        owner.ssd.close()
    owner = open_store()
    try:
        assert owner.restore([41] * 64 + [1]) == (None, 0)
        for key in (40, 42):
            restored, n = owner.restore([key] * 64 + [1])
            assert owner.source == "disk" and n == 64
            assert [len(layer.caches) for layer in restored] == [2, 1]
            for layer in restored:
                for sub in layer.caches:
                    keys, values = sub.state
                    assert sub.offset == 64 and values.shape[-1] == 0
                    assert mx.all(keys == key).item()
    finally:
        owner.ssd.close()


if __name__ == "__main__":
    unittest.main()


def test_split_attention_keeps_precise_query_and_kv_rows():
    from vmlx_engine.models.lyber_hy4.language import HyV4Attention, SplitAttentionProjection

    args = _mini_hy4_args()
    args.fused_attn_in_proj = True
    args.split_attention_precision = {"start": 1, "stop": 2, "output_group_size": 32}
    boundary = HyV4Attention(args, 0)
    interior = HyV4Attention(args, 1)
    assert not isinstance(boundary.in_proj, SplitAttentionProjection)
    assert isinstance(interior.in_proj, SplitAttentionProjection)
    assert interior.in_proj.gate.bits == interior.o_proj.bits == 4
    assert interior.in_proj.precise.bits == 8
    x = mx.ones((1, 3, args.hidden_size))
    combined = interior.in_proj(x)
    width = args.num_attention_heads * args.v_head_dim
    assert mx.array_equal(combined[..., :width], interior.in_proj.gate(x)).item()
    assert mx.array_equal(combined[..., width:], interior.in_proj.precise(x)).item()


def test_hy4_checkpoint_reasoning_budget_reaches_generator(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pytest
    from vmlx_engine.models.lyber_hy4 import runtime

    (tmp_path / "dfly2").mkdir()
    (tmp_path / "dfly2" / "config.json").write_text("{}")
    monkeypatch.setenv("HY4_DISABLE_PREFIX_CACHE", "1")
    monkeypatch.setenv("HY4_DISABLE_DFLY2", "0")
    monkeypatch.setenv("VMLX_DSPARK", "1")
    monkeypatch.setattr(runtime, "ensure_wired_limit", lambda: 0)
    drafter = SimpleNamespace(_m5_ultra=False, block_size=7, target_kv_layers=[], seed_target_cycle_ms=Mock())
    monkeypatch.setattr(runtime, "load_dfly2_drafter", lambda path: drafter)
    monkeypatch.setattr("vmlx_engine.models.lyber_hy4.draft_cache.prepare_correction", lambda *_: None)
    monkeypatch.setattr("vmlx_engine.speculative.get_draft_model", lambda: None)
    native = Mock(side_effect=RuntimeError("observed native generator"))
    monkeypatch.setattr(runtime, "dfly2_generate_tokens", native)
    for setting, expected in [(None, True), (False, False), (True, True)]:
        if setting is not None:
            (tmp_path / "generation_config.json").write_text(json.dumps({"hy4_enforce_reasoning_budget": setting}))
        tokenizer = SimpleNamespace(encode=lambda *a, **kw: [1], eos_token_id=2,
                                    detokenizer=Mock(), convert_tokens_to_ids=lambda _: 3)
        llm = SimpleNamespace(model=SimpleNamespace(model_type="lyber_hy4_text", lm_head=None),
                              model_name=str(tmp_path), tokenizer=tokenizer)
        assert runtime.attach_lyber_hy4_runtime(llm, warmup=False)
        with pytest.raises(RuntimeError, match="observed native generator"):
            next(runtime.stream_lyber_hy4_generate(llm, "<｜hy_middle:opensource｜><think:opensource>"))
        assert native.call_args.kwargs["thinking_end_id"] == 3
        assert native.call_args.kwargs["enforce_reasoning_budget"] is expected


def test_answer_start_loads_packed_weights_and_preserves_other_logits(tmp_path):
    from types import SimpleNamespace
    import pytest
    from vmlx_engine.models.lyber_hy4.runtime import _load_answer_start_head

    target = SimpleNamespace(weight=mx.zeros((16, 16), dtype=mx.uint32), bits=8)
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 4)
    path = tmp_path / "answer_start.safetensors"
    assert _load_answer_start_head(path, target, tokenizer) is None
    q, s, b = mx.quantize(mx.ones((1, 64), dtype=mx.bfloat16), group_size=64, bits=4)
    arrays = dict(a_weight=q, a_scales=s, a_biases=b, b=mx.array([[1, 2]], dtype=mx.bfloat16),
                  token_ids=mx.array([5, 7]))
    mx.save_safetensors(str(path), arrays)
    head = _load_answer_start_head(path, target, tokenizer)
    assert head.boundary_id == 4
    result = head.apply(mx.zeros((1, 16)), mx.ones((1, 64), dtype=mx.bfloat16))
    expected = mx.zeros((1, 16))
    expected[:, [5, 7]] = mx.array([64, 128])
    assert mx.array_equal(result, expected).item()
    mx.save_safetensors(str(path), dict(arrays, token_ids=mx.array([5, 5])))
    with pytest.raises(ValueError, match="vocabulary"):
        _load_answer_start_head(path, target, tokenizer)


def test_hy4_native_no_think_resolves_parser_mode(tmp_path):
    from vmlx_engine.server import _resolve_enable_thinking

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "lyber_hy4_text"}))
    kwargs = {"reasoning_effort": "no_think"}
    for tools_present in (False, True):
        assert _resolve_enable_thinking(None, kwargs, tools_present, str(tmp_path)) is False
        assert _resolve_enable_thinking(True, kwargs, tools_present, str(tmp_path)) is True
