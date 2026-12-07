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
