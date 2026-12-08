# SPDX-License-Identifier: Apache-2.0
"""Numerical parity and fallback tests for Qwen4 & DeepSeek-V4.1 prefill/decode kernels."""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest


pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="Metal GPU required",
)


def test_hc_combine_rms_and_down_up_fp16_parity():
    from vmlx_engine.chip_caps import has_nax
    from vmlx_engine.metal.qwen4_hc_mix_fused import hc_mix_prologue
    from vmlx_engine.metal.qwen4_hc_norm import hc_combine_norm, hc_combine_rms
    from vmlx_engine.metal.qwen4_mhc_prefill_fused import (
        qwen4_hc_down_rms_nax,
        qwen4_hc_up_gate_reduce_nax,
        qwen4_mhc_prefill_gate_reduce,
    )

    mx.random.seed(11)
    T, H, HC, R = 130, 512, 4, 256
    res = mx.random.normal((1, T, HC * H)).astype(mx.float16) * 0.4
    blk = mx.random.normal((1, T, H)).astype(mx.float16) * 0.2
    inj = mx.random.normal((1, T, HC)).astype(mx.float16) * 0.4
    nw = mx.random.normal((HC * H,)).astype(mx.float16) * 0.2 + 1.0
    w_down = mx.concatenate(
        [mx.random.normal((R + HC, HC * H)).astype(mx.float16) * 0.05, mx.zeros((60, HC * H), dtype=mx.float16)],
        axis=0,
    )
    w_up = mx.random.normal((HC * H, R)).astype(mx.float16) * 0.05
    mx.eval(res, blk, inj, nw, w_down, w_up)

    h_ref, normed_ref = hc_combine_norm(res, blk, inj, nw, eps=1e-6, group_size=H, enabled=True)
    comb_ref = normed_ref @ w_down.T
    mix_ref, inj2_ref = hc_mix_prologue(comb_ref, lowrank=R, hc_count=HC, use_combine=True)
    out_ref = qwen4_mhc_prefill_gate_reduce(mix_ref @ w_up.T, normed_ref, hc_count=HC, hidden=H, out_dtype=mx.float16)

    h_rms, inv_rms = hc_combine_rms(res, blk, inj, eps=1e-6, group_size=H, enabled=True)
    mx.eval(h_ref, h_rms, inv_rms)
    assert float(mx.max(mx.abs(h_ref.astype(mx.float32) - h_rms.astype(mx.float32)))) == 0.0

    down_res = qwen4_hc_down_rms_nax(h_rms, inv_rms, w_down, nw, hc_count=HC, lowrank=R, hidden=H)
    if not has_nax():
        assert down_res is None
        return
    assert down_res is not None
    mix_got, inj2_got = down_res
    out_got = qwen4_hc_up_gate_reduce_nax(
        mix_got, w_up, h_rms, hc_count=HC, hidden=H, out_dtype=mx.float16, inv_rms=inv_rms, norm_weight=nw
    )
    mx.eval(mix_ref, inj2_ref, out_ref, mix_got, inj2_got, out_got)
    assert float(mx.max(mx.abs(mix_ref.astype(mx.float32) - mix_got.astype(mx.float32)))) < 3e-2
    assert float(mx.max(mx.abs(inj2_ref.astype(mx.float32) - inj2_got.astype(mx.float32)))) < 2e-2
    assert float(mx.max(mx.abs(out_ref.astype(mx.float32) - out_got.astype(mx.float32)))) < 2e-2


def test_hc_down_up_q8_parity():
    from vmlx_engine.chip_caps import has_nax
    from vmlx_engine.metal.qwen4_hc_mix_fused import hc_mix_prologue
    from vmlx_engine.metal.qwen4_hc_norm import hc_combine_norm, hc_combine_rms
    from vmlx_engine.metal.qwen4_mhc_prefill_fused import (
        qwen4_hc_down_rms_q8_nax,
        qwen4_hc_up_q8_gate_reduce_nax,
        qwen4_mhc_prefill_gate_reduce,
    )

    mx.random.seed(12)
    T, H, HC, R = 96, 512, 4, 256
    res = mx.random.normal((1, T, HC * H)).astype(mx.float16) * 0.4
    blk = mx.random.normal((1, T, H)).astype(mx.float16) * 0.2
    inj = mx.random.normal((1, T, HC)).astype(mx.float16) * 0.4
    nw = mx.random.normal((HC * H,)).astype(mx.float16) * 0.2 + 1.0
    lin_d = nn.Linear(HC * H, 320, bias=False)
    lin_d.weight = mx.concatenate(
        [mx.random.normal((R + HC, HC * H)).astype(mx.float16) * 0.05, mx.zeros((60, HC * H), dtype=mx.float16)],
        axis=0,
    )
    q_d = nn.QuantizedLinear.from_linear(lin_d, group_size=64, bits=8)
    lin_u = nn.Linear(R, HC * H, bias=False)
    lin_u.weight = mx.random.normal((HC * H, R)).astype(mx.float16) * 0.05
    q_u = nn.QuantizedLinear.from_linear(lin_u, group_size=64, bits=8)
    mx.eval(res, blk, inj, nw, q_d.weight, q_d.scales, q_d.biases, q_u.weight, q_u.scales, q_u.biases)

    _, normed_ref = hc_combine_norm(res, blk, inj, nw, eps=1e-6, group_size=H, enabled=True)
    mix_ref, inj2_ref = hc_mix_prologue(q_d(normed_ref), lowrank=R, hc_count=HC, use_combine=True)
    out_ref = qwen4_mhc_prefill_gate_reduce(q_u(mix_ref), normed_ref, hc_count=HC, hidden=H, out_dtype=mx.float16)

    h_rms, inv_rms = hc_combine_rms(res, blk, inj, eps=1e-6, group_size=H, enabled=True)
    down_res = qwen4_hc_down_rms_q8_nax(
        h_rms, inv_rms, q_d.weight, q_d.scales, q_d.biases, nw, hc_count=HC, lowrank=R, hidden=H
    )
    if not has_nax():
        assert down_res is None
        return
    assert down_res is not None
    mix_got, inj2_got = down_res
    out_got = qwen4_hc_up_q8_gate_reduce_nax(
        mix_got, q_u.weight, q_u.scales, q_u.biases, h_rms,
        hc_count=HC, hidden=H, out_dtype=mx.float16, inv_rms=inv_rms, norm_weight=nw,
    )
    mx.eval(mix_ref, inj2_ref, out_ref, mix_got, inj2_got, out_got)
    assert float(mx.max(mx.abs(mix_ref.astype(mx.float32) - mix_got.astype(mx.float32)))) < 3e-2
    assert float(mx.max(mx.abs(inj2_ref.astype(mx.float32) - inj2_got.astype(mx.float32)))) < 2e-2
    assert float(mx.max(mx.abs(out_ref.astype(mx.float32) - out_got.astype(mx.float32)))) < 2e-2


def test_qsa_bq4_split2_parity(monkeypatch):
    from vmlx_engine.chip_caps import has_nax
    import vmlx_engine.metal.qwen4_qsa_sparse_kernels as QSK

    mx.random.seed(21)
    T = 260
    q = mx.random.normal((1, 16, T, 256)).astype(mx.float16) * 0.15
    k = mx.random.normal((1, 2, T, 256)).astype(mx.float16) * 0.15
    v = mx.random.normal((1, 2, T, 256)).astype(mx.float16) * 0.15
    arr = np.zeros((1, 1, T, 512), dtype=np.uint32)
    for r in range(T):
        comp = (r + 1) // 4
        arr[0, 0, r, :comp] = np.arange(comp, dtype=np.uint32)
    ids = mx.array(arr)
    mx.eval(q, k, v, ids)

    monkeypatch.setenv("VMLX_QWEN4_QSA_BQ4", "0")
    ref = QSK.sparse_online_attention(q, k, v, ids, 0, 256.0 ** -0.5)
    monkeypatch.setenv("VMLX_QWEN4_QSA_BQ4", "1")
    got = QSK.sparse_online_attention(q, k, v, ids, 0, 256.0 ** -0.5)
    mx.eval(ref, got)
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))))
    assert diff < (5e-3 if has_nax() else 1e-5)


def test_gdn_wy_nax_and_zero_copy_norm_parity():
    from mlx_lm.models.gated_delta import compute_g
    from vmlx_engine.chip_caps import has_nax
    from vmlx_engine.metal.gdn_conv_decode import (
        gdn_conv_silu_qknorm_prefill,
        gdn_rms_norm_gated_sigmoid_prefill,
    )
    from vmlx_engine.metal.qwen4_gdn_wy_nax import gdn_wy_nax_prefill

    mx.random.seed(31)
    T = 128
    qkvz = mx.random.normal((1, T, 12288)).astype(mx.float16) * 0.2
    st = mx.random.normal((1, 3, 8192)).astype(mx.float16) * 0.1
    cw = mx.random.normal((8192, 4, 1)).astype(mx.float16) * 0.2
    nw = mx.random.normal((128,)).astype(mx.float16) * 0.2 + 1.0
    mx.eval(qkvz, st, cw, nw)

    q0, k0, v0, ns0 = gdn_conv_silu_qknorm_prefill(
        mx.contiguous(qkvz[..., :8192]), st, cw, num_k_heads=16, num_v_heads=32, head_dim=128
    )
    q1, k1, v1, ns1 = gdn_conv_silu_qknorm_prefill(
        qkvz, st, cw, num_k_heads=16, num_v_heads=32, head_dim=128
    )
    mx.eval(q0, k0, v0, ns0, q1, k1, v1, ns1)
    assert float(mx.max(mx.abs(q0.astype(mx.float32) - q1.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(v0.astype(mx.float32) - v1.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(ns0.astype(mx.float32) - ns1.astype(mx.float32)))) == 0.0

    # Fused RMSNormGatedSigmoid reading gate directly from qkvz[..., 8192:]
    z_ref = qkvz[..., 8192:].reshape(1, T, 32, 128)
    n_ref = (mx.fast.rms_norm(v1, nw, 1e-6).astype(mx.float32) * mx.sigmoid(z_ref.astype(mx.float32))).astype(mx.float16).reshape(1, T, 4096)
    n_got = gdn_rms_norm_gated_sigmoid_prefill(v1, qkvz, nw, eps=1e-6, gate_offset=8192)
    mx.eval(n_ref, n_got)
    assert float(mx.max(mx.abs(n_ref.astype(mx.float32) - n_got.astype(mx.float32)))) < 5e-3

    # Chunk-32 WY NAX GDN parity vs mx.fast.gated_delta_update
    a = mx.random.normal((1, T, 32)).astype(mx.float16) * 0.4
    b = mx.random.normal((1, T, 32)).astype(mx.float16) * 0.4
    A_log = mx.random.normal((32,)).astype(mx.float32) * 0.3 - 1.0
    dt_bias = mx.random.normal((32,)).astype(mx.float32) * 0.2
    s0 = mx.random.normal((1, 32, 128, 128)).astype(mx.float32) * 0.05
    mx.eval(a, b, A_log, dt_bias, s0)

    wy = gdn_wy_nax_prefill(q1, k1, v1, a, b, A_log, dt_bias, state=s0)
    if not has_nax():
        assert wy is None
        return
    assert wy is not None
    ref_y, ref_s = mx.fast.gated_delta_update(q1, k1, v1, compute_g(A_log, a, dt_bias), mx.sigmoid(b), s0)
    got_y, got_s = wy
    mx.eval(ref_y, ref_s, got_y, got_s)
    rel_y = float(mx.sqrt(mx.sum((ref_y.astype(mx.float32) - got_y.astype(mx.float32)) ** 2)) / (mx.sqrt(mx.sum(ref_y.astype(mx.float32) ** 2)) + 1e-9))
    rel_s = float(mx.sqrt(mx.sum((ref_s - got_s) ** 2)) / (mx.sqrt(mx.sum(ref_s ** 2)) + 1e-9))
    assert rel_y < 5e-3
    assert rel_s < 5e-3


def test_dsv41_decode_mla_split_s_parity():
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_decode_mla_split_s

    mx.random.seed(41)
    H, D, W, KC = 64, 512, 96, 64
    scale = 192.0 ** -0.5
    raw = mx.random.normal((W, D)).astype(mx.bfloat16) * 0.1
    pool_f = mx.random.normal((KC, D)).astype(mx.bfloat16) * 0.1
    wq, sc, bi = mx.quantize(pool_f, group_size=64, bits=4)
    pool_dq = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
    sink = mx.random.normal((H,)).astype(mx.float32) * 0.2 - 1.0
    mx.eval(raw, wq, sc, bi, pool_dq, sink)

    for S in (1, 4, 6):
        q = mx.random.normal((S, H, D)).astype(mx.bfloat16) * 0.1
        widx = mx.broadcast_to(mx.arange(W, dtype=mx.int32)[None, :], (S, W))
        cidx = mx.broadcast_to(mx.arange(KC, dtype=mx.int32)[None, :], (S, KC))
        mx.eval(q, widx, cidx)

        got = dsv41_decode_mla_split_s(
            q, raw, widx, cidx, (wq, sc, bi), sink, scale, 64, out_groups=0
        )
        assert got is not None
        assert got.shape == (S, H, D)

        # Reference FP32 MLA attention with sink logit
        kv = mx.concatenate([raw.astype(mx.float32), pool_dq], axis=0)  # [W+KC, D]
        qf = q.astype(mx.float32)  # [S, H, D]
        logits = mx.matmul(qf, kv.T) * scale  # [S, H, W+KC]
        sink_col = mx.broadcast_to(sink[None, :, None], (S, H, 1))
        all_logits = mx.concatenate([logits, sink_col], axis=-1)
        probs = mx.softmax(all_logits, axis=-1)[..., :-1]
        ref = mx.matmul(probs, kv)
        mx.eval(got, ref)
        diff = float(mx.max(mx.abs(got - ref)))
        assert diff < 1e-2

        # Grouped [8, S, 4096] BF16 output path without inv_rope
        got_g = dsv41_decode_mla_split_s(
            q, raw, widx, cidx, (wq, sc, bi), sink, scale, 64, out_groups=8
        )
        assert got_g is not None and got_g.shape == (8, S, 4096) and got_g.dtype == mx.bfloat16
        ref_g = ref.reshape(S, 8, 8, D).transpose(1, 0, 2, 3).reshape(8, S, 4096)
        mx.eval(got_g, ref_g)
        assert float(mx.max(mx.abs(got_g.astype(mx.float32) - ref_g))) < 2e-2


def test_affine_moe_int8_nax_and_unsort_shared_parity():
    import mlx.nn as nn
    from vmlx_engine.metal.affine_moe_expert_tiles import (
        affine_projs_prefill,
        expert_counting_plan,
        weighted_unsort_fast,
    )

    mx.random.seed(51)
    rows, H, I, E, top_k = 1024, 128, 128, 16, 8  # M = 8192 exercises INT8 NAX path!
    x = mx.random.normal((rows, H)).astype(mx.float16) * 0.2
    inds = mx.random.randint(0, E, (rows, top_k), dtype=mx.uint32)
    scores = mx.softmax(mx.random.normal((rows, top_k)), axis=-1).astype(mx.float16)
    shared = mx.random.normal((rows, H)).astype(mx.float16) * 0.2
    shared_gate = mx.sigmoid(mx.random.normal((rows, 1)) * 0.5).astype(mx.float16)

    class QuantizedSwitchLinear(nn.Module):
        def __init__(self, w_f):
            super().__init__()
            wq, sc, bi = mx.quantize(w_f, group_size=64, bits=4)
            self.weight = wq
            self.scales = sc
            self.biases = bi
            self.bits = 4
            self.group_size = 64
            self.mode = "affine"
            self.input_dims = int(w_f.shape[2])
            self.output_dims = int(w_f.shape[1])

    wg_f = mx.random.normal((E, I, H)).astype(mx.float16) * 0.1
    wu_f = mx.random.normal((E, I, H)).astype(mx.float16) * 0.1
    wd_f = mx.random.normal((E, H, I)).astype(mx.float16) * 0.1
    gp, up, dp = QuantizedSwitchLinear(wg_f), QuantizedSwitchLinear(wu_f), QuantizedSwitchLinear(wd_f)
    mx.eval(x, inds, scores, shared, shared_gate, gp.weight, up.weight, dp.weight)

    got = affine_projs_prefill(
        gp, up, dp, x, inds, scores, act_mode=0, shared=shared, shared_gate=shared_gate
    )
    assert got is not None and got.shape == (rows, H)

    # Exact dequantized reference on first 16 rows
    wg_dq = mx.dequantize(gp.weight, gp.scales, gp.biases, group_size=64, bits=4).astype(mx.float32)
    wu_dq = mx.dequantize(up.weight, up.scales, up.biases, group_size=64, bits=4).astype(mx.float32)
    wd_dq = mx.dequantize(dp.weight, dp.scales, dp.biases, group_size=64, bits=4).astype(mx.float32)
    r_sub = 16
    x_f = x[:r_sub].astype(mx.float32)
    ref = mx.zeros((r_sub, H), dtype=mx.float32)
    for k_i in range(top_k):
        ei = inds[:r_sub, k_i]
        g = mx.einsum("rh,rih->ri", x_f, wg_dq[ei])
        u = mx.einsum("rh,rih->ri", x_f, wu_dq[ei])
        a = nn.silu(g) * u
        d = mx.einsum("ri,rhi->rh", a, wd_dq[ei])
        ref = ref + d * scores[:r_sub, k_i : k_i + 1].astype(mx.float32)
    ref = ref + shared[:r_sub].astype(mx.float32) * shared_gate[:r_sub].astype(mx.float32)
    mx.eval(got, ref)
    diff = float(mx.max(mx.abs(got[:r_sub].astype(mx.float32) - ref)))
    assert diff < 2e-2

    # Direct weighted_unsort_fast top_k=8 vec8 + fused shared parity
    order, inv, _, _ = expert_counting_plan(inds.reshape(-1), E, bm=64)
    ys = mx.random.normal((rows * top_k, H)).astype(mx.float16) * 0.2
    mx.eval(order, inv, ys)
    u_got = weighted_unsort_fast(
        ys, inv, scores, hidden=H, top_k=top_k, shared=shared, shared_gate=shared_gate
    )
    u_ref = (
        mx.sum(ys[inv].reshape(rows, top_k, H).astype(mx.float32) * scores[..., None].astype(mx.float32), axis=1)
        + shared.astype(mx.float32) * shared_gate.astype(mx.float32)
    ).astype(mx.float16)
    mx.eval(u_got, u_ref)
    assert float(mx.max(mx.abs(u_got.astype(mx.float32) - u_ref.astype(mx.float32)))) < 3e-3


def test_hc_combine_rms_4s_vec8_and_ple_fused_parity():
    from vmlx_engine.metal.qwen4_hc_norm import (
        hc_combine_rms,
        ple_norm_gate_value_norm_prefill,
    )

    mx.random.seed(61)
    S, H = 64, 512
    res = mx.random.normal((1, S, 4 * H)).astype(mx.float16) * 0.3
    blk = mx.random.normal((1, S, H)).astype(mx.float16) * 0.3
    inj = mx.random.normal((1, S, 4)).astype(mx.float16) * 0.5
    mx.eval(res, blk, inj)

    pair = hc_combine_rms(res, blk, inj, eps=1e-6, group_size=H, enabled=True)
    assert pair is not None
    comb, ir = pair
    ref_comb = (res.reshape(1, S, 4, H) + blk[:, :, None, :] * inj[:, :, :, None]).reshape(1, S, 4 * H)
    ref_ir = mx.rsqrt(mx.mean(ref_comb.reshape(1, S, 4, H).astype(mx.float32) ** 2, axis=-1) + 1e-6)
    mx.eval(comb, ir, ref_comb, ref_ir)
    assert float(mx.max(mx.abs(comb.astype(mx.float32) - ref_comb.astype(mx.float32)))) < 2e-3
    assert float(mx.max(mx.abs(ir - ref_ir))) < 1e-4

    # 1-launch fused PLE norm_key + norm_query + dot + sign*sqrt + sigmoid*value + norm_conv
    hidden = mx.random.normal((1, S, 4 * H)).astype(mx.float16) * 0.3
    key_raw = mx.random.normal((1, S, 4 * H)).astype(mx.float16) * 0.3
    val = mx.random.normal((1, S, H)).astype(mx.float16) * 0.3
    wk = (mx.random.normal((4 * H,)) * 0.2 + 1.0).astype(mx.float16)
    wq = (mx.random.normal((4 * H,)) * 0.2 + 1.0).astype(mx.float16)
    wc = (mx.random.normal((4 * H,)) * 0.2 + 1.0).astype(mx.float16)
    mx.eval(hidden, key_raw, val, wk, wq, wc)

    got_ple = ple_norm_gate_value_norm_prefill(
        key_raw, hidden, val, wk, wq, wc, hc_count=4, hidden_size=H, eps=1e-6
    )
    assert got_ple is not None
    gv_got, gvn_got = got_ple
    k_n = mx.fast.rms_norm(key_raw.reshape(1, S, 4, H), None, 1e-6) * wk.reshape(1, 1, 4, H)
    q_n = mx.fast.rms_norm(hidden.reshape(1, S, 4, H), None, 1e-6) * wq.reshape(1, 1, 4, H)
    g = mx.sum(k_n.astype(mx.float32) * q_n.astype(mx.float32), axis=-1, keepdims=True) / (H ** 0.5)
    g = mx.sign(g) * mx.sqrt(mx.maximum(mx.abs(g), 1e-6))
    gv_ref = (mx.sigmoid(g).astype(mx.float16) * val[:, :, None, :]).reshape(1, S, 4 * H)
    gvn_ref = (mx.fast.rms_norm(gv_ref.reshape(1, S, 4, H), None, 1e-6) * wc.reshape(1, 1, 4, H)).reshape(1, S, 4 * H)
    mx.eval(gv_got, gvn_got, gv_ref, gvn_ref)
    assert float(mx.max(mx.abs(gv_got.astype(mx.float32) - gv_ref.astype(mx.float32)))) < 5e-3
    assert float(mx.max(mx.abs(gvn_got.astype(mx.float32) - gvn_ref.astype(mx.float32)))) < 1e-2


def test_mpp_narrow_linear_and_router_padded_stride_parity():
    import mlx.nn as nn
    from vmlx_engine.metal.moe_combine import sorted_combine
    from vmlx_engine.metal.narrow_matmul_fix import narrow_linear
    from vmlx_engine.metal.qwen4_moe_epilogue import moe_router_topk

    mx.random.seed(71)
    M, K, N = 512, 256, 320
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.1).astype(mx.float16)
    x = (mx.random.normal((1, M, K)) * 0.2).astype(mx.float16)
    mx.eval(lin.weight, x)

    got = narrow_linear(lin, x)
    ref = mx.matmul(x.astype(mx.float32), lin.weight.T.astype(mx.float32)).astype(mx.float16)
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) < 2e-2

    # Padded-stride router [M, 320] with num_experts=256 (col 256 = shared_gate)
    logits = mx.random.normal((M, 320)).astype(mx.float16)
    mx.eval(logits)
    inds, scores, sg = moe_router_topk(logits, top_k=8, num_experts=256, has_shared_gate=True)
    inds_u, scores_u, sg_u = moe_router_topk(
        mx.contiguous(logits[:, :257]), top_k=8, num_experts=256, has_shared_gate=True
    )
    mx.eval(inds, scores, sg, inds_u, scores_u, sg_u)
    assert bool(mx.all(inds == inds_u))
    assert float(mx.max(mx.abs(scores.astype(mx.float32) - scores_u.astype(mx.float32)))) == 0.0
    assert float(mx.max(mx.abs(sg.astype(mx.float32) - sg_u.astype(mx.float32)))) == 0.0

    # 128-bit vec8 sorted_combine parity (D % 8 == 0)
    top_k, D = 8, 256
    ys = mx.random.normal((M * top_k, D)).astype(mx.float16) * 0.2
    inv = mx.arange(M * top_k, dtype=mx.uint32)
    w = mx.softmax(mx.random.normal((M, top_k)), axis=-1).astype(mx.float16)
    mx.eval(ys, inv, w)
    sc_got = sorted_combine(ys, inv, w)
    sc_ref = mx.sum(ys.reshape(M, top_k, D).astype(mx.float32) * w[..., None].astype(mx.float32), axis=1).astype(mx.float16)
    mx.eval(sc_got, sc_ref)
    assert float(mx.max(mx.abs(sc_got.astype(mx.float32) - sc_ref.astype(mx.float32)))) < 2e-3


def test_qsa_bq2_split4_and_dense_causal_nax_parity():
    from vmlx_engine.jangh.kernels import nax_available as has_nax
    from vmlx_engine.metal import qwen4_qsa_direct_prefill as qdp
    from vmlx_engine.metal.qwen4_qsa_sparse_kernels import (
        dense_causal_nax_attention,
        sparse_online_attention,
    )

    mx.random.seed(81)
    S, HQ, HKV, D = 128, 16, 2, 256
    scale = D ** -0.5
    q = mx.random.normal((1, HQ, S, D)).astype(mx.float16) * 0.1
    k = mx.random.normal((1, HKV, S, D)).astype(mx.float16) * 0.1
    v = mx.random.normal((1, HKV, S, D)).astype(mx.float16) * 0.1
    qkv_raw = mx.random.normal((1, S, HQ * 512 + HKV * 512)).astype(mx.float16) * 0.2
    mx.eval(q, k, v, qkv_raw)

    # 1. Dense causal NAX (with & without fused out_gate)
    ref_sdpa = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    gate = qkv_raw[..., : HQ * 512].reshape(1, S, HQ, 512)[..., 256:].reshape(1, S, HQ * D)
    ref_gated = (ref_sdpa.transpose(0, 2, 1, 3).reshape(1, S, HQ * D).astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(mx.float16)

    got_d = dense_causal_nax_attention(q, k, v, q_offset=0, scale=scale)
    got_dg = dense_causal_nax_attention(q, k, v, q_offset=0, scale=scale, qkv_raw=qkv_raw)
    if not has_nax():
        assert got_d is None and got_dg is None
    else:
        assert got_d is not None and got_dg is not None
        mx.eval(ref_sdpa, ref_gated, got_d, got_dg)
        assert float(mx.max(mx.abs(got_d.astype(mx.float32) - ref_sdpa.astype(mx.float32)))) < 5e-4
        assert float(mx.max(mx.abs(got_dg.astype(mx.float32) - ref_gated.astype(mx.float32)))) < 1e-3

    # 2. Sparse BQ2-Split4 NAX with fused out_gate (context > 2052)
    T = 2060
    offset = T - S
    k_long = mx.random.normal((1, HKV, T, D)).astype(mx.float16) * 0.1
    v_long = mx.random.normal((1, HKV, T, D)).astype(mx.float16) * 0.1
    positions = mx.arange(offset, T)
    complete = (positions + 1) // 4
    ids = (mx.arange(512)[None] * complete[:, None] // 512).astype(mx.int32)
    valid = mx.ones(ids.shape, dtype=mx.bool_)
    selected = qdp.selected_block_buffer(ids, valid, pos_start=offset)
    mx.eval(k_long, v_long, selected)

    got_sp = sparse_online_attention(q, k_long, v_long, selected, offset, scale)
    got_spg = sparse_online_attention(q, k_long, v_long, selected, offset, scale, qkv_raw=qkv_raw)
    mx.eval(got_sp, got_spg)
    if has_nax():
        assert got_sp.shape == (1, HQ, S, D) and got_spg.shape == (1, S, HQ * D)
        ref_spg = (got_sp.transpose(0, 2, 1, 3).reshape(1, S, HQ * D).astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(mx.float16)
        mx.eval(ref_spg)
        assert float(mx.max(mx.abs(got_spg.astype(mx.float32) - ref_spg.astype(mx.float32)))) < 2e-3


def test_dsv41_engram_gate_add_and_fp8_dequant_parity():
    """Single-dispatch Engram gate+add (with & without VL text_mask) and FP8 E4M3xE8M0 gather-dequant."""
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_engram_dequant_fp8, dsv41_engram_gate_add

    mx.random.seed(141)
    S, HC, D, eps = 24, 4, 1024, 1e-6
    h = (mx.random.normal((1, S, HC, D)) * 0.5).astype(mx.bfloat16)
    kv = (mx.random.normal((1, S, (HC + 1) * D)) * 0.5).astype(mx.bfloat16)
    qw = (mx.random.normal((HC, D)) * 0.5 + 1.0).astype(mx.bfloat16)
    kw = (mx.random.normal((HC, D)) * 0.5 + 1.0).astype(mx.bfloat16)
    qk_w = qw.astype(mx.float32) * kw.astype(mx.float32)
    mask = (mx.arange(S) % 3 != 0).astype(mx.float32)[None, :]
    mx.eval(h, kv, qw, kw, qk_w, mask)

    def ref_engram(h_in, kv_in, tmask):
        hf = h_in.astype(mx.float32)
        kf = kv_in[:, :, : HC * D].reshape(1, S, HC, D).astype(mx.float32)
        vf = kv_in[:, :, HC * D :].reshape(1, S, 1, D).astype(mx.float32)
        h_n = hf * mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + eps) * qw.astype(mx.float32)
        k_n = kf * mx.rsqrt(mx.mean(kf * kf, axis=-1, keepdims=True) + eps) * kw.astype(mx.float32)
        d = mx.sum(h_n * k_n, axis=-1, keepdims=True) * (D ** -0.5)
        g = mx.sigmoid(mx.sign(d) * mx.sqrt(mx.maximum(mx.abs(d), 1e-6)))
        if tmask is not None:
            g = g * tmask[:, :, None, None]
        return (hf + g * vf).astype(mx.bfloat16)

    for tm in (None, mask):
        got = dsv41_engram_gate_add(h, kv, qk_w, eps, tm)
        assert got is not None and got.shape == h.shape and got.dtype == mx.bfloat16
        ref = ref_engram(h, kv, tm)
        mx.eval(got, ref)
        err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert err <= 1.6e-2, f"engram_gate_add err={err}"

    # FP8 E4M3 x E8M0 gather-dequant parity vs MLX mx.dequantize(..., mode='mxfp8')
    U, dim, blk = 17, 256, 32
    raw_f = (mx.random.normal((U, dim)) * 0.75).astype(mx.bfloat16)
    wq, sc = mx.quantize(raw_f, group_size=blk, bits=8, mode="mxfp8")
    rr = wq.view(mx.uint8).reshape(U, dim)
    ss = sc.reshape(U, dim // blk)
    inv = mx.random.randint(0, U, (4, 6), dtype=mx.int32)
    mx.eval(rr, ss, inv)
    got_deq = dsv41_engram_dequant_fp8(rr, ss, inv, (4, 6), blk)
    ref_u = mx.dequantize(wq, sc, group_size=blk, bits=8, mode="mxfp8").astype(mx.bfloat16)
    ref_deq = ref_u[inv.reshape(-1)].reshape(4, 6, dim)
    mx.eval(got_deq, ref_deq)
    assert got_deq is not None and got_deq.shape == (4, 6, dim) and got_deq.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(got_deq.astype(mx.float32) - ref_deq.astype(mx.float32))).item()) == 0.0


def test_dsv41_hc_mix_expand_bit_exact_and_topk6_unsort():
    """Verify non-FMA-contracted mHC expanded mix matches hc_post_decode bit-for-bit, and top_k=6 vec8 unsort."""
    from vmlx_engine.metal.affine_moe_expert_tiles import expert_counting_plan, weighted_unsort_fast
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_hc_mix_decode_fast

    mx.random.seed(142)
    R, D = 4, 512
    x = (mx.random.normal((R, 4, D)) * 0.5).astype(mx.bfloat16)
    h = (mx.random.normal((R, D)) * 0.5).astype(mx.bfloat16)
    fn = (mx.random.normal((24, 4 * D)) * 0.05).astype(mx.float32)
    post = (mx.random.normal((R, 4)) * 0.5 + 0.5).astype(mx.float32)
    comb = (mx.random.normal((R, 4, 4)) * 0.25 + 0.25).astype(mx.float32)
    mx.eval(x, h, fn, post, comb)

    xo, part = dsv41_hc_mix_decode_fast(x, fn, h, post, comb, tf32=False)
    # Exact non-contracted reference matching hc_post_decode
    xf = x.astype(mx.float32)
    hf = h.astype(mx.float32)
    p0 = comb[:, 0, :, None] * xf[:, 0:1, :]
    p1 = comb[:, 1, :, None] * xf[:, 1:2, :]
    p2 = comb[:, 2, :, None] * xf[:, 2:3, :]
    p3 = comb[:, 3, :, None] * xf[:, 3:4, :]
    ref_xo = ((post[:, :, None] * hf[:, None, :]) + ((p0 + p1) + (p2 + p3))).astype(mx.bfloat16)
    mx.eval(xo, ref_xo, part)
    assert float(mx.max(mx.abs(xo.astype(mx.float32) - ref_xo.astype(mx.float32))).item()) == 0.0

    # top_k=6 128-bit uint4 vectorized weighted unsort
    S, E, K_top, H_dim = 64, 32, 6, 512
    ids = mx.random.randint(0, E, (S, K_top), dtype=mx.int32)
    w = mx.softmax(mx.random.normal((S, K_top)), axis=-1).astype(mx.float32)
    order, inv, _, _ = expert_counting_plan(ids.reshape(-1).astype(mx.uint32), E, bm=64)
    y_sorted = (mx.random.normal((S * K_top, H_dim)) * 0.5).astype(mx.bfloat16)
    mx.eval(ids, w, order, inv, y_sorted)
    got_u = weighted_unsort_fast(y_sorted, inv, w.astype(mx.bfloat16), hidden=H_dim, top_k=K_top)
    ref_u = mx.sum(y_sorted.astype(mx.float32)[inv].reshape(S, K_top, H_dim) * w.astype(mx.bfloat16).astype(mx.float32)[:, :, None], axis=1).astype(mx.bfloat16)
    mx.eval(got_u, ref_u)
    assert got_u.dtype == mx.bfloat16
    assert float(mx.max(mx.abs(got_u.astype(mx.float32) - ref_u.astype(mx.float32))).item()) <= 1e-2


def test_dsv41_mla_nax_half_s_xchg_and_win_pool_kcache_parity():
    """Verify prescaled-half 2-barrier sparse MLA NAX and 1x-load Kcache window-pool MQA NAX."""
    from vmlx_engine.chip_caps import has_nax
    from vmlx_engine.metal.dsv41_mla_nax import dsv41_prefill_mla_nax, window_pool_mqa_nax_prefill

    mx.random.seed(143)
    S, H, D = 32, 64, 512
    q = (mx.random.normal((S, H, D)) * 0.25).astype(mx.bfloat16)
    raw = (mx.random.normal((S, D)) * 0.25).astype(mx.bfloat16)
    comp = (mx.random.normal((16, D)) * 0.25).astype(mx.bfloat16)
    sink = mx.random.normal((H,)).astype(mx.float32)
    widx = mx.broadcast_to(mx.arange(16, dtype=mx.int32)[None, :], (S, 16))
    cidx = mx.broadcast_to(mx.arange(16, dtype=mx.int32)[None, :], (S, 16))
    mx.eval(q, raw, comp, sink, widx, cidx)

    o_wp = window_pool_mqa_nax_prefill(q, raw, comp, sink, D ** -0.5, start=0, base_raw=0, window=16, compress_ratio=2)
    o_sp = dsv41_prefill_mla_nax(q, raw, widx, cidx, comp, sink, D ** -0.5)
    if not has_nax():
        assert o_wp is None and o_sp is None
        return
    assert o_wp is not None and o_sp is not None
    # Reference for last row s=31: win=[16..31], pool=[0..15]
    kv_wp = mx.concatenate([raw[16:32].astype(mx.float32), comp[:16].astype(mx.float32)], axis=0)
    sc_wp = (q[31].astype(mx.float32) @ kv_wp.T) * (D ** -0.5)
    m_wp = mx.maximum(mx.max(sc_wp, axis=-1, keepdims=True), sink[:, None])
    p_wp = mx.exp(sc_wp - m_wp)
    ref_wp = (p_wp @ kv_wp) / (mx.sum(p_wp, axis=-1, keepdims=True) + mx.exp(sink[:, None] - m_wp))

    kv_sp = mx.concatenate([raw[:16].astype(mx.float32), comp[:16].astype(mx.float32)], axis=0)
    sc_sp = (q[31].astype(mx.float32) @ kv_sp.T) * (D ** -0.5)
    m_sp = mx.maximum(mx.max(sc_sp, axis=-1, keepdims=True), sink[:, None])
    p_sp = mx.exp(sc_sp - m_sp)
    ref_sp = (p_sp @ kv_sp) / (mx.sum(p_sp, axis=-1, keepdims=True) + mx.exp(sink[:, None] - m_sp))
    mx.eval(o_wp, o_sp, ref_wp, ref_sp)
    assert float(mx.max(mx.abs(o_wp[31].astype(mx.float32) - ref_wp)).item()) < 5e-3
    assert float(mx.max(mx.abs(o_sp[31].astype(mx.float32) - ref_sp)).item()) < 5e-3


def test_jangt_1buf_hoisted_fma_prefill_parity():
    """Verify low-register 1-buffer 9.2KB JANGT NAX prefill + hoisted FMA matches Metal 3 reference."""
    import math
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.jangt import prefill as JP, v2l as VL

    mx.random.seed(144)
    E, N, K, M_rows = 4, 128, 128, 96
    K_bits = 1.5
    W = int(math.ceil(int(VL.step_offsets(K_bits, K // 2 + 1)[K // 2]) / 32.0)) + 2
    packed = mx.random.randint(0, 1 << 30, (E, N, W), dtype=mx.uint32)
    scale = (mx.random.normal((E, N)) * 0.02 + 0.05).astype(mx.float32)
    P = {"packed": packed, "scale": scale, "K": K_bits, "n_out": 0}
    idx_raw = mx.random.randint(0, E, (M_rows,), dtype=mx.int32)
    order = mx.argsort(idx_raw)
    idx_sorted = idx_raw[order].astype(mx.uint32)
    x = (mx.random.normal((M_rows, K)) * 0.25).astype(mx.bfloat16)
    plan = JK.expert_tile_plan(idx_sorted, E, bm=64)
    mx.eval(packed, scale, idx_sorted, x, plan[0], plan[1])

    got = JP.gather_qmm_sorted_jt(x, P, idx_sorted, plan=plan)
    ref = JP.gather_qmm_sorted_jt_steel(x, P, JP._pad_idx(idx_sorted))
    mx.eval(got, ref)
    assert got.shape == (M_rows, N) and got.dtype == mx.bfloat16
    rel = float((mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))) / mx.maximum(mx.max(mx.abs(ref.astype(mx.float32))), 1e-4)).item())
    assert rel < 2.5e-2, f"jangt 1buf rel err={rel}"


def test_dsv41_l2sw_affine_moe_verify_and_q2_lut_act8_prefill_parity():
    """Verify multi-bit prescaled-x qdot16 L2-swapped verify (with fused shared add) and q2 LUT + act8 prefill."""
    import mlx.nn as nn
    from vmlx_engine.metal.affine_moe_expert_tiles import affine_projs_prefill
    from vmlx_engine.metal.dedup_affine_moe_v3 import direct_affine_projs_reduced

    class SwitchProj:
        def __init__(self, w, s, b, bits, gs, in_d, out_d):
            self.weight, self.scales, self.biases = w, s, b
            self.bits, self.group_size, self.input_dims, self.output_dims = bits, gs, in_d, out_d
            self.mode = "affine"

        def __contains__(self, _k):
            return False

    mx.random.seed(145)
    E, D, I, K_top = 16, 512, 768, 6
    for gb, ub, db, lim, with_sh in [
        (2, 2, 2, 7.0, True),
        (3, 3, 3, 7.0, True),
        (2, 3, 2, 7.0, False),
        (4, 4, 4, 0.0, True),
    ]:
        gw = mx.random.randint(0, 1 << 30, (E, I, (D * gb) // 32), dtype=mx.uint32)
        gs = (mx.random.normal((E, I, D // 64)) * 0.01).astype(mx.bfloat16)
        gbi = (mx.random.normal((E, I, D // 64)) * 0.01).astype(mx.bfloat16)
        uw = mx.random.randint(0, 1 << 30, (E, I, (D * ub) // 32), dtype=mx.uint32)
        us = (mx.random.normal((E, I, D // 64)) * 0.01).astype(mx.bfloat16)
        ubi = (mx.random.normal((E, I, D // 64)) * 0.01).astype(mx.bfloat16)
        dw = mx.random.randint(0, 1 << 30, (E, D, (I * db) // 32), dtype=mx.uint32)
        ds = (mx.random.normal((E, D, I // 64)) * 0.01).astype(mx.bfloat16)
        dbi = (mx.random.normal((E, D, I // 64)) * 0.01).astype(mx.bfloat16)
        gp = SwitchProj(gw, gs, gbi, gb, 64, D, I)
        up = SwitchProj(uw, us, ubi, ub, 64, D, I)
        dp = SwitchProj(dw, ds, dbi, db, 64, I, D)
        R = 6
        x = (mx.random.normal((R, D)) * 0.5).astype(mx.bfloat16)
        inds = mx.random.randint(0, E, (R, K_top), dtype=mx.uint32)
        sc = mx.softmax(mx.random.normal((R, K_top)), axis=-1).astype(mx.float32)
        sh = (mx.random.normal((R, D)) * 0.25).astype(mx.bfloat16) if with_sh else None
        mx.eval(gw, gs, gbi, uw, us, ubi, dw, ds, dbi, x, inds, sc)
        if sh is not None:
            mx.eval(sh)

        got = direct_affine_projs_reduced(
            gp, up, dp, x, inds, sc, swiglu_limit=lim, out_dtype=mx.bfloat16, shared_out=sh,
        )
        assert got is not None and got.shape == (R, D) and got.dtype == mx.bfloat16
        xe = x[:, None, None, :]
        g_r = mx.gather_qmm(xe, gw, gs, gbi, rhs_indices=inds, transpose=True, group_size=64, bits=gb).astype(mx.float32)
        u_r = mx.gather_qmm(xe, uw, us, ubi, rhs_indices=inds, transpose=True, group_size=64, bits=ub).astype(mx.float32)
        if lim > 0:
            g_r = mx.minimum(g_r, lim)
            u_r = mx.clip(u_r, -lim, lim)
        h_r = (nn.silu(g_r) * u_r * sc[:, :, None, None]).astype(mx.bfloat16)
        y_r = mx.gather_qmm(h_r, dw, ds, dbi, rhs_indices=inds, transpose=True, group_size=64, bits=db).astype(mx.float32)
        ref = mx.sum(y_r.reshape(R, K_top, D), axis=1)
        if sh is not None:
            ref = ref + sh.astype(mx.float32)
        ref = ref.astype(mx.bfloat16)
        mx.eval(got, ref)
        rel = float(
            (mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))
             / mx.maximum(mx.max(mx.abs(ref.astype(mx.float32))), 1e-4)).item()
        )
        assert rel < 2e-2, f"l2sw affine verify ({gb},{ub},{db}) rel={rel}"

    # Prefill q2 4-entry ushort LUT + 128-bit uint4 dual-Z SwiGLU (M = 1408 * 6 = 8448 >= 8192)
    S_pf, E_pf, D_pf, I_pf = 1408, 8, 256, 256
    gw2 = mx.random.randint(0, 1 << 30, (E_pf, I_pf, (D_pf * 2) // 32), dtype=mx.uint32)
    gs2 = (mx.random.normal((E_pf, I_pf, D_pf // 64)) * 0.02).astype(mx.bfloat16)
    gb2 = (mx.random.normal((E_pf, I_pf, D_pf // 64)) * 0.02).astype(mx.bfloat16)
    uw2 = mx.random.randint(0, 1 << 30, (E_pf, I_pf, (D_pf * 2) // 32), dtype=mx.uint32)
    us2 = (mx.random.normal((E_pf, I_pf, D_pf // 64)) * 0.02).astype(mx.bfloat16)
    ub2 = (mx.random.normal((E_pf, I_pf, D_pf // 64)) * 0.02).astype(mx.bfloat16)
    dw2 = mx.random.randint(0, 1 << 30, (E_pf, D_pf, (I_pf * 2) // 32), dtype=mx.uint32)
    ds2 = (mx.random.normal((E_pf, D_pf, I_pf // 64)) * 0.02).astype(mx.bfloat16)
    db2 = (mx.random.normal((E_pf, D_pf, I_pf // 64)) * 0.02).astype(mx.bfloat16)
    gp2 = SwitchProj(gw2, gs2, gb2, 2, 64, D_pf, I_pf)
    up2 = SwitchProj(uw2, us2, ub2, 2, 64, D_pf, I_pf)
    dp2 = SwitchProj(dw2, ds2, db2, 2, 64, I_pf, D_pf)
    xp = (mx.random.normal((S_pf, D_pf)) * 0.5).astype(mx.bfloat16)
    ip = mx.random.randint(0, E_pf, (S_pf, K_top), dtype=mx.uint32)
    sp = mx.softmax(mx.random.normal((S_pf, K_top)), axis=-1).astype(mx.bfloat16)
    mx.eval(gw2, gs2, gb2, uw2, us2, ub2, dw2, ds2, db2, xp, ip, sp)
    got_pf = affine_projs_prefill(gp2, up2, dp2, xp, ip, sp, act_mode=0, limit=7.0, min_rows=33)
    assert got_pf is not None and got_pf.shape == (S_pf, D_pf) and got_pf.dtype == mx.bfloat16
    xe_p = xp[:16, None, None, :]
    ip_s = ip[:16]
    sp_s = sp[:16].astype(mx.float32)
    gp_r = mx.minimum(mx.gather_qmm(xe_p, gw2, gs2, gb2, rhs_indices=ip_s, transpose=True, group_size=64, bits=2).astype(mx.float32), 7.0)
    up_r = mx.clip(mx.gather_qmm(xe_p, uw2, us2, ub2, rhs_indices=ip_s, transpose=True, group_size=64, bits=2).astype(mx.float32), -7.0, 7.0)
    hp_r = (nn.silu(gp_r) * up_r).astype(mx.bfloat16)
    yp_r = mx.gather_qmm(hp_r, dw2, ds2, db2, rhs_indices=ip_s, transpose=True, group_size=64, bits=2).astype(mx.float32)
    ref_pf = mx.sum(yp_r.reshape(16, K_top, D_pf) * sp_s[:, :, None], axis=1).astype(mx.bfloat16)
    mx.eval(got_pf, ref_pf)
    rel_pf = float(
        (mx.max(mx.abs(got_pf[:16].astype(mx.float32) - ref_pf.astype(mx.float32)))
         / mx.maximum(mx.max(mx.abs(ref_pf.astype(mx.float32))), 1e-4)).item()
    )
    assert rel_pf < 2.5e-2, f"q2 LUT + act8 prefill rel={rel_pf}"


def test_affine_moe_q2_q3_int8_nax_parity(monkeypatch):
    import mlx.nn as nn
    from vmlx_engine.metal.affine_moe_expert_tiles import affine_projs_prefill

    class SwitchProj(nn.Module):
        def __init__(self, w, s, b, bits, gs, inp, out):
            super().__init__()
            self.weight, self.scales, self.biases = w, s, b
            self.bits, self.group_size, self.mode = bits, gs, "affine"
            self.input_dims, self.output_dims = inp, out

    mx.random.seed(91)
    for g_bits, d_bits, gs in ((2, 3, 64), (3, 3, 64), (2, 2, 32), (3, 3, 128)):
        E, H, I, K, S = 16, 256, 128, 6, 1408  # M = 8448 >= 8192 exercises INT8-NAX on M5+ and Steel on Metal 3
        gw, gsc, gb = mx.quantize((mx.random.normal((E, I, H)) * 0.05).astype(mx.bfloat16), group_size=gs, bits=g_bits)
        uw, usc, ub = mx.quantize((mx.random.normal((E, I, H)) * 0.05).astype(mx.bfloat16), group_size=gs, bits=g_bits)
        dw, dsc, db = mx.quantize((mx.random.normal((E, H, I)) * 0.05).astype(mx.bfloat16), group_size=gs, bits=d_bits)
        gp = SwitchProj(gw, gsc, gb, g_bits, gs, H, I)
        up = SwitchProj(uw, usc, ub, g_bits, gs, H, I)
        dp = SwitchProj(dw, dsc, db, d_bits, gs, I, H)
        x = (mx.random.normal((S, H)) * 0.5).astype(mx.bfloat16)
        inds = mx.random.randint(0, E, (S, K), dtype=mx.uint32)
        sc = mx.softmax(mx.random.normal((S, K)), axis=-1).astype(mx.bfloat16)
        mx.eval(gw, gsc, gb, uw, usc, ub, dw, dsc, db, x, inds, sc)

        monkeypatch.setenv("VMLX_AFFINE_MOE_INT8_NAX", "0")
        ref = affine_projs_prefill(gp, up, dp, x, inds, sc, act_mode=0, limit=7.0)
        monkeypatch.setenv("VMLX_AFFINE_MOE_INT8_NAX", "1")
        got = affine_projs_prefill(gp, up, dp, x, inds, sc, act_mode=0, limit=7.0)
        assert ref is not None and got is not None
        mx.eval(ref, got)
        rf, gf = ref.astype(mx.float32), got.astype(mx.float32)
        cos = float(((gf * rf).sum() / (mx.sqrt((gf * gf).sum()) * mx.sqrt((rf * rf).sum()))).item())
        rel = float((mx.abs(gf - rf).max() / mx.maximum(mx.abs(rf).max(), 1e-6)).item())
        assert cos > 0.9997 and rel < 0.03, f"q{g_bits}/q{d_bits} g{gs}: cos={cos} rel={rel}"


def test_dsv41_mla_out_int8_g64_direct_woa_parity():
    import mlx.nn as nn
    from vmlx_engine.jangh.kernels import nax_available
    from vmlx_engine.metal.affine_moe_expert_tiles import dsv41_woa_int8_nax_direct
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_group_transpose_bf16
    from vmlx_engine.metal.dsv41_mla_nax import dsv41_prefill_mla_nax, window_pool_mqa_nax_prefill

    mx.random.seed(92)
    S, H, D, W, T, KC, G, R = 128, 64, 512, 64, 64, 32, 8, 128
    q = (mx.random.normal((S, H, D)) * 0.2).astype(mx.bfloat16)
    raw = (mx.random.normal((S, D)) * 0.2).astype(mx.bfloat16)
    comp = (mx.random.normal((T, D)) * 0.2).astype(mx.bfloat16)
    comp_pad = mx.concatenate([comp, mx.zeros((1, D), dtype=mx.bfloat16)], axis=0)
    cidx = mx.random.randint(0, T, (S, KC), dtype=mx.int32)
    cidx = mx.where(mx.arange(KC)[None, :] < (mx.arange(S)[:, None] // 2 + 1), cidx, -1)
    sink = (mx.random.normal((H,)) * 0.5).astype(mx.float32)
    wl = 10000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64.0)
    nwl = -wl
    wo_a = nn.QuantizedLinear(4096, G * R, bias=False, group_size=64, bits=8, mode="affine")
    wo_a.weight, wo_a.scales, wo_a.biases = mx.quantize(
        (mx.random.normal((G * R, 4096)) * 0.02).astype(mx.bfloat16), group_size=64, bits=8, mode="affine"
    )
    mx.eval(q, raw, comp, comp_pad, cidx, sink, wl, nwl, wo_a.weight, wo_a.scales, wo_a.biases)

    if not nax_available():
        assert window_pool_mqa_nax_prefill(
            q, raw, comp, sink, D ** -0.5, start=0, base_raw=0, window=W, compress_ratio=2,
            q_wavelen=wl, o_neg_wavelen=nwl, rope_start=0, rope_step=1, out_groups=8, out_int8_g64=True,
        ) is None
        return

    def _ref_woa(og):
        y = mx.quantized_matmul(
            og,
            wo_a.weight.reshape(G, R, -1),
            wo_a.scales.reshape(G, R, -1),
            wo_a.biases.reshape(G, R, -1),
            transpose=True,
            group_size=64,
            bits=8,
            mode="affine",
        )
        return dsv41_group_transpose_bf16(y)

    og_wp = window_pool_mqa_nax_prefill(
        q, raw, comp, sink, D ** -0.5, start=0, base_raw=0, window=W, compress_ratio=2,
        q_wavelen=wl, o_neg_wavelen=nwl, rope_start=0, rope_step=1, out_groups=8,
    )
    ref_wp = _ref_woa(og_wp)
    og_q, og_xs = window_pool_mqa_nax_prefill(
        q, raw, comp, sink, D ** -0.5, start=0, base_raw=0, window=W, compress_ratio=2,
        q_wavelen=wl, o_neg_wavelen=nwl, rope_start=0, rope_step=1, out_groups=8, out_int8_g64=True,
    )
    got_wp = dsv41_woa_int8_nax_direct(og_q, og_xs, wo_a, G, R)
    assert got_wp is not None and got_wp.shape == (S, G * R)
    mx.eval(ref_wp, got_wp)
    rf, gf = ref_wp.astype(mx.float32), got_wp.astype(mx.float32)
    cos = float(((gf * rf).sum() / (mx.sqrt((gf * gf).sum()) * mx.sqrt((rf * rf).sum()))).item())
    rel = float((mx.abs(gf - rf).max() / mx.maximum(mx.abs(rf).max(), 1e-6)).item())
    assert cos > 0.9999 and rel < 0.02, f"win_pool+wo_a: cos={cos} rel={rel}"

    og_sp = dsv41_prefill_mla_nax(
        q, raw, None, cidx, comp_pad, sink, D ** -0.5, start=0, base_raw=0, window=W, comp_padded=True,
        q_wavelen=wl, o_neg_wavelen=nwl, rope_start=0, rope_step=1, out_groups=8,
    )
    ref_sp = _ref_woa(og_sp)
    og_q2, og_xs2 = dsv41_prefill_mla_nax(
        q, raw, None, cidx, comp_pad, sink, D ** -0.5, start=0, base_raw=0, window=W, comp_padded=True,
        q_wavelen=wl, o_neg_wavelen=nwl, rope_start=0, rope_step=1, out_groups=8, out_int8_g64=True,
    )
    got_sp = dsv41_woa_int8_nax_direct(og_q2, og_xs2, wo_a, G, R)
    assert got_sp is not None and got_sp.shape == (S, G * R)
    mx.eval(ref_sp, got_sp)
    rf2, gf2 = ref_sp.astype(mx.float32), got_sp.astype(mx.float32)
    cos2 = float(((gf2 * rf2).sum() / (mx.sqrt((gf2 * gf2).sum()) * mx.sqrt((rf2 * rf2).sum()))).item())
    rel2 = float((mx.abs(gf2 - rf2).max() / mx.maximum(mx.abs(rf2).max(), 1e-6)).item())
    assert cos2 > 0.9999 and rel2 < 0.02, f"sparse2p+wo_a: cos={cos2} rel={rel2}"



