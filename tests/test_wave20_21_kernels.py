# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 20-21 Metal/NAX/Metal 3 kernels (vec4 RMSNormGated, M1-M4 TB=32 GDN, 6/8-bit dedup MoE)."""

from __future__ import annotations

import pytest
import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.metal.gated_rmsnorm_decode import (
    sigmoid_gated_rmsnorm_small_rows,
    silu_gated_rmsnorm,
)
from vmlx_engine.metal.qwen4_gdn_tiled_prefill import qwen4_gated_delta_prefill
from vmlx_engine.metal.dedup_affine_moe_v3 import direct_affine_projs_reduced


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("dims", [64, 128])
@pytest.mark.parametrize("S", [1, 8, 256])
def test_silu_and_sigmoid_gated_rmsnorm_vec4(dtype, dims, S):
    mx.random.seed(11 + dims + S)
    B, H = 1, 16
    x = (mx.random.normal((B, S, H, dims)) * 0.5).astype(dtype)
    gate = (mx.random.normal((B, S, H, dims)) * 0.5).astype(dtype)
    w = (mx.ones((dims,)) + mx.random.normal((dims,)) * 0.1).astype(dtype)
    eps = 1e-6
    mx.eval(x, gate, w)

    rms_ref = mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), eps)
    ref_sig = (rms_ref * mx.sigmoid(gate.astype(mx.float32))).astype(dtype)
    ref_silu = (rms_ref * nn.silu(gate.astype(mx.float32))).astype(dtype)

    out_sig = sigmoid_gated_rmsnorm_small_rows(x, gate, w, eps, enabled=True)
    out_silu = silu_gated_rmsnorm(x, gate, w, eps, enabled=True)
    assert out_sig is not None and out_silu is not None
    mx.eval(ref_sig, ref_silu, out_sig, out_silu)

    err_sig = float(mx.max(mx.abs(out_sig.astype(mx.float32) - ref_sig.astype(mx.float32))).item())
    err_silu = float(mx.max(mx.abs(out_silu.astype(mx.float32) - ref_silu.astype(mx.float32))).item())
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert err_sig < tol, f"sigmoid err={err_sig} dtype={dtype} dims={dims} S={S}"
    assert err_silu < tol, f"silu err={err_silu} dtype={dtype} dims={dims} S={S}"


@pytest.mark.parametrize("no_nax", [False, True])
def test_gdn_prefill_nax_and_metal3_tiled_parity(no_nax, monkeypatch):
    from mlx_lm.models.gated_delta import gated_delta_update as stock_gdn
    from vmlx_engine import chip_caps

    if no_nax:
        monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    else:
        monkeypatch.delenv("VMLX_EMULATE_NO_NAX", raising=False)
    chip_caps._cached_caps.cache_clear()
    try:
        mx.random.seed(42)
        B, T, HK, HV, D = 1, 64, 16, 48, 128
        q = (mx.random.normal((B, T, HK, D)) * 0.1).astype(mx.bfloat16)
        k = (mx.random.normal((B, T, HK, D)) * 0.1).astype(mx.bfloat16)
        v = (mx.random.normal((B, T, HV, D)) * 0.1).astype(mx.bfloat16)
        a = (mx.random.normal((B, T, HV)) * 0.2).astype(mx.bfloat16)
        b = (mx.random.normal((B, T, HV)) * 0.2).astype(mx.bfloat16)
        a_log = mx.zeros((HV,), dtype=mx.float32)
        dt_bias = mx.zeros((HV,), dtype=mx.float32)
        mx.eval(q, k, v, a, b, a_log, dt_bias)

        out, st = qwen4_gated_delta_prefill(q, k, v, a, b, a_log, dt_bias, state=None, mask=None, use_kernel=True)
        ref_out, ref_st = stock_gdn(q, k, v, a, b, a_log, dt_bias, state=None, mask=None, use_kernel=True)
        mx.eval(out, st, ref_out, ref_st)

        err_o = float(mx.max(mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32))).item())
        err_s = float(mx.max(mx.abs(st.astype(mx.float32) - ref_st.astype(mx.float32))).item())
        assert err_o < 2e-2, f"no_nax={no_nax} out err={err_o}"
        assert err_s < 2e-2, f"no_nax={no_nax} state err={err_s}"
    finally:
        monkeypatch.delenv("VMLX_EMULATE_NO_NAX", raising=False)
        chip_caps._cached_caps.cache_clear()


@pytest.mark.parametrize("bits_tuple", [(6, 6, 6), (8, 8, 8), (6, 6, 4)])
@pytest.mark.parametrize("rows", [1, 4, 8, 12])
def test_dedup_affine_moe_6bit_and_8bit(bits_tuple, rows):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

    mx.random.seed(77 + rows + sum(bits_tuple))
    E, D, I, routes, gs = 16, 512, 512, 4, 64
    g_bits, u_bits, d_bits = bits_tuple

    def _make_qsl(in_d, out_d, bits):
        qsl = QuantizedSwitchLinear(in_d, out_d, E, bias=False, group_size=gs, bits=bits, mode="affine")
        w_fp = (mx.random.normal((E, out_d, in_d)) * 0.05).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_fp, group_size=gs, bits=bits, mode="affine")
        qsl.weight = wq
        qsl.scales = sc
        qsl.biases = bi
        return qsl

    gate = _make_qsl(D, I, g_bits)
    up = _make_qsl(D, I, u_bits)
    down = _make_qsl(I, D, d_bits)

    x = (mx.random.normal((1, rows, D)) * 0.5).astype(mx.bfloat16)
    inds = mx.random.randint(0, E, shape=(1, rows, routes)).astype(mx.uint32)
    scores = mx.softmax(mx.random.normal((1, rows, routes)), axis=-1).astype(mx.bfloat16)
    mx.eval(x, inds, scores, gate.weight, up.weight, down.weight)

    out = direct_affine_projs_reduced(gate, up, down, x, inds, scores)
    assert out is not None

    # Exact SwitchGLU reference
    x_exp = mx.expand_dims(x, (-2, -3))
    g_ref = gate(x_exp, inds, sorted_indices=False)
    u_ref = up(x_exp, inds, sorted_indices=False)
    h_ref = nn.silu(g_ref) * u_ref
    d_ref = down(h_ref, inds, sorted_indices=False).squeeze(-2)
    ref = mx.sum(d_ref * scores[..., None], axis=-2)
    mx.eval(out, ref)

    diff = out.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = float((mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-6)).item())
    assert rel_l2 < 0.015, f"bits={bits_tuple} rows={rows}: rel_l2={rel_l2}"
