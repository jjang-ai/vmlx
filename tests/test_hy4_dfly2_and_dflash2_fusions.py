# SPDX-License-Identifier: Apache-2.0
"""Parity, RAM-ceiling, and Metal-fusion tests for HY4 DFly2 and universal DFlash2 kernels."""
from __future__ import annotations

import dflash.model_mlx as dflash_rt
import mlx.core as mx
import mlx.nn as nn

from tests.test_lyber_hy4 import _init_mini_model, _mini_dfly_cfg, _mini_hy4_args
from vmlx_engine.inkling_dflash2 import (
    install_fused_dflash2_convs,
    install_fused_dflash2_selector,
)
from vmlx_engine.models.lyber_hy4.dfly2 import (
    DFly2Stats,
    Hy4DFly2Drafter,
    _dfly2_shared_latent_attention,
    dfly2_generate_tokens,
)
from vmlx_engine.models.lyber_hy4.draft_cache import (
    _OnDemandTokenProjection,
    prepare_correction,
)


def test_hy4_prepare_correction_zero_duplicate_ram_and_lossless_parity():
    args = _mini_hy4_args(index_topk=12)
    model = _init_mini_model(args)
    cfg = _mini_dfly_cfg(args)
    cfg["quant_bits"] = 8
    cfg["quant_group_size"] = 64
    cfg["quant_mode"] = "affine"
    drafter = Hy4DFly2Drafter(cfg)
    drafter.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    mx.eval(drafter.parameters())

    hidden_part, token_proj = prepare_correction(model, drafter)
    assert isinstance(token_proj, _OnDemandTokenProjection)
    # Original [2*dim, 2*dim] linear must be released to hold zero duplicate bytes.
    assert drafter.hidden_correction.gate_up_proj is None
    drafter._correction_cache = (hidden_part, token_proj)

    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140]
    c_ar = model.make_cache()
    lg = model(mx.array([prompt], dtype=mx.int32), cache=c_ar, last_only=True)
    mx.eval(lg)
    ar_toks = [int(mx.argmax(lg[0, -1]).item())]
    for _ in range(7):
        lg = model(mx.array([[ar_toks[-1]]], dtype=mx.int32), cache=c_ar, last_only=True)
        mx.eval(lg)
        ar_toks.append(int(mx.argmax(lg[0, -1]).item()))

    st = DFly2Stats()
    got = list(
        dfly2_generate_tokens(
            model,
            drafter,
            prompt,
            max_tokens=8,
            temperature=0.0,
            prefill_step_size=6,
            stats=st,
        )
    )
    assert got == ar_toks

    # Sampled decoding also exercises split correction cleanly
    sampled = list(
        dfly2_generate_tokens(
            model,
            drafter,
            prompt,
            max_tokens=6,
            temperature=0.7,
            top_p=0.9,
        )
    )
    assert len(sampled) == 6


def test_hy4_chunked_attach_draft_lm_head():
    args = _mini_hy4_args()
    model = _init_mini_model(args)
    model.lm_head = model.lm_head.to_quantized(group_size=64, bits=8)
    drafter = Hy4DFly2Drafter(_mini_dfly_cfg(args))
    drafter.attach_draft_lm_head(model)
    assert drafter._draft_lm_head is not None
    h = mx.random.normal((1, 2, args.hidden_size)).astype(mx.bfloat16)
    out = drafter._draft_lm_head(h)
    mx.eval(out)
    assert out.shape == (1, 2, args.vocab_size)


def test_dfly2_shared_latent_attention_causal_and_noncausal_parity():
    if not mx.metal.is_available():
        return
    mx.random.seed(123)
    scale = 576**-0.5
    for causal in (True, False):
        for ctx_len in (0, 64, 513):
            rows = 7
            q = (mx.random.normal((1, 64, rows, 576)) * 0.2).astype(mx.bfloat16)
            kv = (mx.random.normal((1, 1, ctx_len + rows, 576)) * 0.2).astype(mx.bfloat16)
            sinks = (mx.random.normal((64,)) * 0.1).astype(mx.bfloat16)
            mx.eval(q, kv, sinks)
            ref = mx.fast.scaled_dot_product_attention(
                q,
                kv,
                kv[..., :512],
                scale=scale,
                mask="causal" if causal else None,
                sinks=sinks,
            )
            got = _dfly2_shared_latent_attention(q, kv, sinks, scale, 512, causal)
            mx.eval(ref, got)
            diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
            assert diff < 1.5e-2, f"causal={causal} ctx_len={ctx_len} diff={diff}"


def test_dflash2_fused_conv_residual_and_selector_float_and_quantized_parity():
    if not mx.metal.is_available():
        return
    mx.random.seed(99)
    cfg = dflash_rt.DFlashConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_target_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=1024,
        vocab_size=2048,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        layer_types=("sliding_attention", "sliding_attention"),
        sliding_window=128,
        block_size=8,
        target_layer_ids=(0, 1),
        mask_token_id=10,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
    )

    for quant_bits in (0, 4, 8):
        ref_draft = dflash_rt.DFlash2DraftModel(cfg)
        ref_draft.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        if quant_bits:
            nn.quantize(ref_draft, group_size=64, bits=quant_bits)
        mx.eval(ref_draft.parameters())

        # Clone exact weights into fused drafter
        fused_draft = dflash_rt.DFlash2DraftModel(cfg)
        fused_draft.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
        if quant_bits:
            nn.quantize(fused_draft, group_size=64, bits=quant_bits)
        from mlx.utils import tree_flatten

        fused_draft.load_weights(tree_flatten(ref_draft.parameters()), strict=True)
        mx.eval(fused_draft.parameters())

        n_convs = install_fused_dflash2_convs(fused_draft)
        sel_ok = install_fused_dflash2_selector(fused_draft)
        assert n_convs == 4
        assert sel_ok

        hidden = (mx.random.normal((1, 7, 256)) * 0.3).astype(mx.bfloat16)
        logits = mx.random.normal((1, 7, 2048)).astype(mx.float32)
        anchor = mx.array([42], dtype=mx.int32)
        mx.eval(hidden, logits, anchor)

        ref_path, _, _ = ref_draft.candidate_selector.select(hidden, logits, anchor, 0.0)
        got_path, _, _ = fused_draft.candidate_selector.select(hidden, logits, anchor, 0.0)
        mx.eval(ref_path, got_path)
        assert ref_path.tolist() == got_path.tolist(), f"bits={quant_bits}: {ref_path.tolist()} != {got_path.tolist()}"

        # Also test fused conv + residual layer forward parity
        x = (mx.random.normal((1, 8, 256)) * 0.2).astype(mx.bfloat16)
        x_ctx = (mx.random.normal((1, 16, 256)) * 0.2).astype(mx.bfloat16)
        c1, c2 = ref_draft.make_cache(), fused_draft.make_cache()
        y_ref = ref_draft.layers[0](x, x_ctx, ref_draft.rope, c1[0])
        y_got = fused_draft.layers[0](x, x_ctx, fused_draft.rope, c2[0])
        mx.eval(y_ref, y_got)
        diff = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item())
        assert diff < 1.5e-2, f"bits={quant_bits} conv layer diff={diff}"


def test_glm_mimo_adaptive_spec_climbs_past_trained_block():
    from vmlx_engine.glm_dflash2 import AdaptiveSpec

    bs0 = 8
    bmax = max(bs0, min(2 * bs0, 16))
    policy = AdaptiveSpec(bmax)
    assert policy.bmax == 16
    policy.update_ar(0.025, 8)
    # Feed high-acceptance rounds (code/JSON regime) and verify AdaptiveSpec climbs > 8!
    for width in (8, 9, 10, 12, 14, 16):
        for _ in range(4):
            policy.update_spec(width, width - 1, 0.032 + 0.001 * (width - 8))
    mode, chosen = policy.choose()
    assert mode == "spec"
    assert chosen > bs0


def test_hy4_single_pass_row_exact_verify_bit_equal_to_serial_decode():
    if not mx.metal.is_available():
        return
    mx.random.seed(77)
    args = _mini_hy4_args(num_layers=3, n_experts=8, top_k=2, index_topk=10)
    args.hidden_size = 512
    args.intermediate_size = 1024
    args.moe_intermediate_size = 512
    args.q_lora_rank = 128
    args.kv_lora_rank = 128
    args.qk_nope_head_dim = 64
    args.qk_rope_head_dim = 64
    args.v_head_dim = 64
    args.index_head_dim = 128
    args.index_n_heads = 32
    args.dense_quant_bits = 8
    args.dense_quant_group_size = 64
    args.lm_head_quantized = True
    args.split_attention_precision = {"start": 1, "stop": 3, "output_group_size": 32}
    args.jangt = {"version": 1, "code": "v2_halfbits", "state_bits": 12, "rotation": "hadamard128-signs",
                  "outlier_columns": {"model.layers.1.mlp.switch_mlp.gate_proj": 4}}
    args.jangt_fast_decode = True
    args.quantization = {
        "model.layers.1.mlp.switch_mlp.gate_proj": {"mode": "jangt", "kbits": 2},
        "model.layers.1.mlp.switch_mlp.up_proj": {"mode": "jangt", "kbits": 2},
        "model.layers.1.mlp.switch_mlp.down_proj": {"mode": "jangt", "kbits": 2},
        "model.layers.2.mlp.switch_mlp.gate_proj": {"mode": "jangt", "kbits": 2},
        "model.layers.2.mlp.switch_mlp.up_proj": {"mode": "jangt", "kbits": 2},
        "model.layers.2.mlp.switch_mlp.down_proj": {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"},
    }

    from vmlx_engine.models.lyber_hy4.language import Model

    m = Model(args)
    m.apply(lambda p: p.astype(mx.bfloat16) if p.dtype == mx.float32 else p)
    for li in (1, 2):
        sw = m.layers[li].mlp.switch_mlp
        m.layers[li].mlp.gate.weight = m.layers[li].mlp.gate.weight.astype(mx.float32)
        m.layers[li].mlp.gate.e_score_correction_bias = m.layers[li].mlp.gate.e_score_correction_bias.astype(mx.float32)
        for p in (sw.gate_proj, sw.up_proj):
            p.jt_packed = mx.random.randint(0, 2**31, p.jt_packed.shape, dtype=mx.uint32)
            p.jt_scale = (mx.random.uniform(shape=p.jt_scale.shape) * 0.1 + 0.01).astype(mx.float32)
            p.jt_su = mx.where(mx.random.uniform(shape=p.jt_su.shape) > 0.5, 1.0, -1.0).astype(mx.float32)
            p.jt_ocol = mx.broadcast_to(mx.array([[0, 3, 7, 11][: p.jt_ocol.shape[-1]]], dtype=mx.int32), p.jt_ocol.shape)
            p.jt_wout = (mx.random.normal(p.jt_wout.shape) * 0.05).astype(mx.float16)
        if li == 1:
            d = sw.down_proj
            d.jt_packed = mx.random.randint(0, 2**31, d.jt_packed.shape, dtype=mx.uint32)
            d.jt_scale = (mx.random.uniform(shape=d.jt_scale.shape) * 0.1 + 0.01).astype(mx.float32)
            d.jt_su = mx.where(mx.random.uniform(shape=d.jt_su.shape) > 0.5, 1.0, -1.0).astype(mx.float32)
            d.jt_ocol = mx.full(d.jt_ocol.shape, -1, dtype=mx.int32)
            d.jt_wout = mx.zeros(d.jt_wout.shape, dtype=mx.float16)
            d.jt_cs = (mx.random.uniform(shape=d.jt_cs.shape) * 0.5 + 0.75).astype(mx.float32)
        else:
            d = sw.down_proj
            d.tq2_packed = mx.random.randint(0, 2**31, d.tq2_packed.shape, dtype=mx.uint32)
            d.tq2_scales = (mx.random.uniform(shape=d.tq2_scales.shape) * 0.1 + 0.01).astype(mx.float16)
            object.__setattr__(d, "_cb", mx.array([-2.14, -1.36, -0.75, -0.24, 0.24, 0.75, 1.36, 2.14], dtype=mx.float32))
    for layer in m.layers:
        for hc in (layer.hc_attn_layer.hc_pre, layer.hc_mlp_layer.hc_pre):
            hc.hc_fn = hc.hc_fn.astype(mx.float32)
            hc.hc_base = hc.hc_base.astype(mx.float32)
            hc.hc_scale = hc.hc_scale.astype(mx.float32)
    m.model.hc_head.hc_head_fn = m.model.hc_head.hc_head_fn.astype(mx.float32)
    m.model.hc_head.hc_head_base = m.model.hc_head.hc_head_base.astype(mx.float32)
    m.model.hc_head.hc_head_scale = m.model.hc_head.hc_head_scale.astype(mx.float32)
    mx.eval(m.parameters())

    # Prefill 8 tokens, then verify 6 tokens (crossing index_topk=10 from dense -> sparse!)
    prefix = mx.array([[11, 22, 33, 44, 55, 66, 77, 88]], dtype=mx.int32)
    verify_tokens = [91, 92, 93, 94, 95, 96]

    c_serial = m.make_cache()
    _ = m(prefix, cache=c_serial, last_only=True)
    mx.eval([sub.state for cl in c_serial for sub in cl.caches])
    s_logits, s_hiddens = [], []
    for tok in verify_tokens:
        lg, hd = m(mx.array([[tok]], dtype=mx.int32), cache=c_serial, return_hidden=True, capture_dfly_layers={0, 1, 2})
        mx.eval(lg, hd)
        s_logits.append(lg)
        s_hiddens.append(hd)
    want_logits = mx.concatenate(s_logits, axis=1)
    want_hidden = mx.concatenate(s_hiddens, axis=1)

    c_batch = m.make_cache()
    _ = m(prefix, cache=c_batch, last_only=True)
    mx.eval([sub.state for cl in c_batch for sub in cl.caches])
    got_logits, got_hidden = m(
        mx.array([verify_tokens], dtype=mx.int32),
        cache=c_batch,
        return_hidden=True,
        capture_dfly_layers={0, 1, 2},
        row_exact_verify=True,
    )
    mx.eval(got_logits, got_hidden)

    assert bool(mx.array_equal(got_hidden, want_hidden).item()), (
        f"hidden mismatch: max_diff={float(mx.max(mx.abs(got_hidden.astype(mx.float32) - want_hidden.astype(mx.float32))).item())}"
    )
    assert bool(mx.array_equal(got_logits, want_logits).item()), (
        f"logits mismatch: max_diff={float(mx.max(mx.abs(got_logits.astype(mx.float32) - want_logits.astype(mx.float32))).item())}"
    )


def test_hy4_dfly2_cycle_ms_proportional_scale_calibration_and_wide_jangtq2_exactness():
    """Verify cycle_ms rescales on first real target measurement and wide (>8 row) jangtq2 stays bit-exact."""
    args = _mini_hy4_args()
    drafter = Hy4DFly2Drafter(_mini_dfly_cfg(args))
    drafter._cycle_ms = [60.0, 65.0, 72.0, 80.0, 88.0, 96.0, 108.0]
    drafter._scale_calibrated = False
    # Simulate first cycle on a 215 GiB trunk where k=4 took 264 ms (3.0x the 88 ms fixture prior)
    drafter.update_cycle_ms(4, 264.0)
    assert drafter._scale_calibrated is True
    assert abs(drafter._cycle_ms[0] - 180.0) < 1e-3
    assert abs(drafter._cycle_ms[4] - 264.0) < 1e-3

    if not mx.metal.is_available():
        return
    from vmlx_engine.jangt import fast_decode as FD
    from vmlx_engine.jangt.switch import JTMixedSwitchGLU
    from vmlx_engine.models.lyber_hy4.language import _hy4_blocks

    sw = JTMixedSwitchGLU(
        512,
        512,
        8,
        {"mode": "jangt", "kbits": 2},
        {"mode": "jangtq2", "bits": 3, "rotation": "hadamard32"},
        4,
        0,
        limit=10.0,
        act="silu",
    )
    object.__setattr__(sw, FD.DEFAULT_ATTR, True)
    for p in (sw.gate_proj, sw.up_proj):
        p.jt_packed = mx.random.randint(0, 2**31, p.jt_packed.shape, dtype=mx.uint32)
        p.jt_scale = (mx.random.uniform(shape=p.jt_scale.shape) * 0.1 + 0.01).astype(mx.float32)
        p.jt_su = mx.where(mx.random.uniform(shape=p.jt_su.shape) > 0.5, 1.0, -1.0).astype(mx.float32)
        p.jt_ocol = mx.broadcast_to(mx.array([[0, 3, 7, 11]], dtype=mx.int32), p.jt_ocol.shape)
        p.jt_wout = (mx.random.normal(p.jt_wout.shape) * 0.05).astype(mx.float16)
    sw.down_proj.tq2_packed = mx.random.randint(0, 2**31, sw.down_proj.tq2_packed.shape, dtype=mx.uint32)
    sw.down_proj.tq2_scales = (mx.random.uniform(shape=sw.down_proj.tq2_scales.shape) * 0.1 + 0.01).astype(mx.float16)
    object.__setattr__(sw.down_proj, "_cb", mx.array([-2.14, -1.36, -0.75, -0.24, 0.24, 0.75, 1.36, 2.14], dtype=mx.float32))
    mx.eval(sw.parameters())

    rows = 11
    x = (mx.random.normal((1, rows, 512)) * 2.0).astype(mx.bfloat16)
    idx = mx.random.randint(0, 8, (1, rows, 8), dtype=mx.uint32)
    sc = mx.softmax(mx.random.normal((1, rows, 8)), axis=-1).astype(mx.bfloat16)
    mx.eval(x, idx, sc)
    want = mx.concatenate([sw.routed(x[:, r : r + 1], idx[:, r : r + 1], sc[:, r : r + 1], force_decode=True) for r in range(rows)], axis=1)
    got = mx.concatenate(
        [sw.routed(x[:, s : s + n], idx[:, s : s + n], sc[:, s : s + n], force_decode=True) for s, n in _hy4_blocks(rows, 8)],
        axis=1,
    )
    mx.eval(want, got)
    assert bool(mx.array_equal(want, got).item())

