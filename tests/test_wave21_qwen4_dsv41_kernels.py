# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Wave 21 Qwen4, DeepSeek-V4.1, and Q8 KV kernels."""

from __future__ import annotations

import math
import pytest
import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.chip_caps import has_nax
from vmlx_engine.metal.dedup_affine_moe_v3 import (
    direct_moe_dedup_reduced,
    direct_moe_dedup_slots,
    direct_weighted_sum,
)
from vmlx_engine.metal.fp8_rows_qmv import fp8_rows_qmv, fp8_wide_qmv
from vmlx_engine.metal.quantized_flash_decode import (
    quantized_flash_decode,
    quantized_flash_prefill,
)
from vmlx_engine.metal.qwen4_grouped_affine_moe_nax import grouped_nax_moe_slots
from vmlx_engine.metal.qwen4_hc_mix_fused import hc_down_up_fused


def _ref_hc_down_up(normed: mx.array, w_down: mx.array, w_up: mx.array, *, hc_count: int, lowrank: int, hidden: int, use_combine: bool):
    n_active = lowrank + hc_count if use_combine else lowrank
    combined = mx.matmul(normed, w_down[:n_active].T)
    mix = combined[..., :lowrank]
    s = nn.silu(mix / hc_count)
    up = mx.sigmoid(mx.matmul(s, w_up.T))
    mixed = mx.mean((up * normed).reshape(*normed.shape[:-1], hc_count, hidden), axis=-2).astype(normed.dtype)
    inject = (2.0 * mx.sigmoid(combined[..., lowrank : lowrank + hc_count] / hc_count)).astype(normed.dtype) if use_combine else None
    return mixed, inject


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("S", [1, 4, 8, 12])
@pytest.mark.parametrize("padded_down", [False, True])
def test_hc_down_up_fused_accuracy_and_row_invariance(dtype, S, padded_down, monkeypatch):
    monkeypatch.setenv("VMLX_QWEN4_HC_FUSED_DOWN_ACT", "1")
    if not has_nax() and S < 9:
        pytest.skip("S<9 uses stock mx.matmul on M1-M4 Metal 3")
    mx.random.seed(101 + S + int(padded_down))
    C, H, R = 4, 512, 256
    full_w = C * H
    normed = (mx.random.normal((1, S, full_w)) * 0.4).astype(dtype)
    n_active = R + C
    w_down_rows = ((n_active + 63) // 64) * 64 if padded_down else n_active
    w_down = (mx.random.normal((w_down_rows, full_w)) * 0.03).astype(dtype)
    if padded_down:
        # Poison padding rows to guarantee the kernel skips rows >= R + C
        w_down = mx.concatenate([w_down[:n_active], mx.full((w_down_rows - n_active, full_w), 99.0, dtype=dtype)], axis=0)
    w_up = (mx.random.normal((full_w, R)) * 0.04).astype(dtype)
    mx.eval(normed, w_down, w_up)

    got_m, got_i = hc_down_up_fused(normed, w_down, w_up, hc_count=C, lowrank=R, hidden=H, use_combine=True)
    ref_m, ref_i = _ref_hc_down_up(normed, w_down, w_up, hc_count=C, lowrank=R, hidden=H, use_combine=True)
    assert got_m is not None and got_i is not None
    mx.eval(got_m, got_i, ref_m, ref_i)

    err_m = float(mx.max(mx.abs(got_m.astype(mx.float32) - ref_m.astype(mx.float32))).item())
    err_i = float(mx.max(mx.abs(got_i.astype(mx.float32) - ref_i.astype(mx.float32))).item())
    tol = 3e-2 if dtype == mx.bfloat16 else 8e-3
    assert err_m < tol, f"mixed err={err_m} dtype={dtype} S={S} padded={padded_down}"
    assert err_i < tol, f"inject err={err_i} dtype={dtype} S={S} padded={padded_down}"

    if S > 1 and S < 8:
        # Strict row-invariance on the Metal 3 fused up_mix_preact path
        got_m0, got_i0 = hc_down_up_fused(normed[:, :1, :], w_down, w_up, hc_count=C, lowrank=R, hidden=H, use_combine=True)
        mx.eval(got_m0, got_i0)
        assert mx.array_equal(got_m[:, :1, :], got_m0).item(), f"row-invariance mixed mismatch S={S}"
        assert mx.array_equal(got_i[:, :1, :], got_i0).item(), f"row-invariance inject mismatch S={S}"


def _make_switch_glu(E: int, D: int, I: int, bits: tuple[int, int, int], gs: int, dtype: mx.Dtype):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

    sg = SwitchGLU(D, I, E)
    for name, (in_d, out_d, b) in zip(
        ("gate_proj", "up_proj", "down_proj"),
        ((D, I, bits[0]), (D, I, bits[1]), (I, D, bits[2])),
    ):
        qsl = QuantizedSwitchLinear(in_d, out_d, E, bias=False, group_size=gs, bits=b, mode="affine")
        w_fp = (mx.random.normal((E, out_d, in_d)) * 0.05).astype(dtype)
        wq, sc, bi = mx.quantize(w_fp, group_size=gs, bits=b, mode="affine")
        qsl.weight = wq
        qsl.scales = sc
        qsl.biases = bi
        setattr(sg, name, qsl)
    sg.eval()
    return sg


def _unique_topk_indices(rows: int, routes: int, E: int, force_heavy_expert0: bool = False) -> mx.array:
    # Build realistic per-row unique top-k expert indices; optionally route expert 0 on all rows (tests need_hi!)
    logits = mx.random.normal((rows, E))
    if force_heavy_expert0:
        boost = mx.concatenate([mx.full((rows, 1), 100.0), mx.zeros((rows, E - 1))], axis=1)
        logits = logits + boost
    inds = mx.argpartition(-logits, kth=routes - 1, axis=-1)[:, :routes].astype(mx.uint32)
    return inds[None, :, :]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("gs", [64, 128])
@pytest.mark.parametrize("rows,heavy0", [(10, False), (12, True), (16, True)])
def test_grouped_nax_moe_slots_accuracy(dtype, bits, gs, rows, heavy0):
    if not has_nax():
        pytest.skip("M5+ NAX required for grouped_nax_moe_slots")
    mx.random.seed(202 + rows + bits + gs + int(heavy0))
    E, D, I, routes = 32, 512, 512, 4
    sg = _make_switch_glu(E, D, I, (bits, bits, bits), gs, dtype)
    x = (mx.random.normal((1, rows, D)) * 0.4).astype(dtype)
    inds = _unique_topk_indices(rows, routes, E, force_heavy_expert0=heavy0)
    scores = mx.softmax(mx.random.normal((1, rows, routes)), axis=-1).astype(dtype)
    mx.eval(x, inds, scores, sg.gate_proj.weight, sg.up_proj.weight, sg.down_proj.weight)

    slots = direct_moe_dedup_slots(sg, x, inds)
    assert slots is not None
    # Also directly invoke grouped_nax_moe_slots to guarantee the Wave 21 NAX kernel ran (not fallback!)
    from vmlx_engine.metal.dedup_affine_moe_v3 import _direct_plan_kernel, _lim_buf

    n_tok = rows * routes
    t_expert, t_start, t_count, t_total, s_slots = _direct_plan_kernel()(
        inputs=[inds.reshape(n_tok).astype(mx.uint32)],
        template=[("E_MAX", 256)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tok,), (n_tok,), (n_tok,), (1,), (n_tok,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )
    nax_slots = grouped_nax_moe_slots(
        sg.gate_proj, sg.up_proj, sg.down_proj, x.reshape(rows, D),
        t_expert, t_start, t_count, t_total, s_slots,
        rows=rows, routes=routes, input_dim=D, expert_dim=I,
        num_experts=E, lim=None, lim_arr=_lim_buf(0.0), min_rows=10,
    )
    assert nax_slots is not None
    out = direct_weighted_sum(nax_slots, scores, x.shape)

    # Exact reference
    x_exp = mx.expand_dims(x, (-2, -3))
    g_ref = sg.gate_proj(x_exp, inds, sorted_indices=False)
    u_ref = sg.up_proj(x_exp, inds, sorted_indices=False)
    h_ref = nn.silu(g_ref) * u_ref
    d_ref = sg.down_proj(h_ref, inds, sorted_indices=False).squeeze(-2)
    ref = mx.sum(d_ref * scores[..., None], axis=-2)
    mx.eval(out, ref)

    diff = out.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = float((mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-6)).item())
    tol = 2e-2 if dtype == mx.bfloat16 else 8e-3
    assert rel_l2 < tol, f"NAX grouped MoE bits={bits} gs={gs} rows={rows} heavy0={heavy0} dtype={dtype}: rel_l2={rel_l2}"


@pytest.mark.parametrize("bits_tuple", [(6, 6, 6), (8, 8, 8), (4, 4, 4)])
@pytest.mark.parametrize("rows", [4, 12])
def test_direct_moe_dedup_slots_multibit(bits_tuple, rows):
    mx.random.seed(303 + rows + sum(bits_tuple))
    E, D, I, routes, gs = 32, 512, 512, 4, 64
    sg = _make_switch_glu(E, D, I, bits_tuple, gs, mx.bfloat16)
    x = (mx.random.normal((1, rows, D)) * 0.4).astype(mx.bfloat16)
    inds = _unique_topk_indices(rows, routes, E, force_heavy_expert0=(rows >= 12))
    scores = mx.softmax(mx.random.normal((1, rows, routes)), axis=-1).astype(mx.bfloat16)
    mx.eval(x, inds, scores, sg.gate_proj.weight, sg.up_proj.weight, sg.down_proj.weight)

    out = direct_moe_dedup_reduced(sg, x, inds, scores)
    assert out is not None

    x_exp = mx.expand_dims(x, (-2, -3))
    g_ref = sg.gate_proj(x_exp, inds, sorted_indices=False)
    u_ref = sg.up_proj(x_exp, inds, sorted_indices=False)
    h_ref = nn.silu(g_ref) * u_ref
    d_ref = sg.down_proj(h_ref, inds, sorted_indices=False).squeeze(-2)
    ref = mx.sum(d_ref * scores[..., None], axis=-2)
    mx.eval(out, ref)

    diff = out.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = float((mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-6)).item())
    assert rel_l2 < 2e-2, f"dedup_slots bits={bits_tuple} rows={rows}: rel_l2={rel_l2}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("M", [2, 4, 6, 8])
@pytest.mark.parametrize("K,N,wbatch", [(512, 256, False), (1280, 512, False), (512, 128, True)])
def test_fp8_wide_qmv_accuracy_and_row_invariance(dtype, M, K, N, wbatch):
    mx.random.seed(404 + M + K + N + int(wbatch))
    B = 4 if wbatch else 1
    w_shape = (B, N, K) if wbatch else (N, K)
    w_fp = (mx.random.normal(w_shape) * 0.25).astype(dtype)
    wq, sc = mx.quantize(w_fp, group_size=32, bits=8, mode="mxfp8")
    x = (mx.random.normal((B, M, K)) * 0.5).astype(dtype)
    if not wbatch:
        x_in = x[0]
    else:
        x_in = x
    mx.eval(x_in, wq, sc)

    got = fp8_wide_qmv(x_in, wq, sc)
    assert got is not None
    ref = mx.quantized_matmul(x_in, wq, sc, None, transpose=True, group_size=32, bits=8, mode="mxfp8")
    mx.eval(got, ref)

    diff = got.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = float((mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-6)).item())
    tol = 1e-2 if dtype == mx.bfloat16 else 3e-3
    assert rel_l2 < tol, f"fp8_wide_qmv M={M} K={K} N={N} wbatch={wbatch} dtype={dtype}: rel_l2={rel_l2}"

    # Verify fp8_rows_qmv delegates K=1280 and M in {2, 8} cleanly without error
    if M in (2, 8) or (K % 256) != 0:
        got_r = fp8_rows_qmv(x_in, wq, sc)
        assert got_r is not None
        mx.eval(got_r)
        assert mx.array_equal(got, got_r).item()


@pytest.mark.parametrize("D", [128, 256])
@pytest.mark.parametrize("L", [1, 4, 8])
def test_q8_flash_decode_uchar4_and_nax_bdv_prefill(D, L):
    mx.random.seed(505 + D + L)
    B, H_q, H_kv, T, gs = 1, 16, 4, 2048, 64
    scale = 1.0 / math.sqrt(D)
    q = (mx.random.normal((B, H_q, L, D)) * 0.4).astype(mx.bfloat16)
    k_fp = (mx.random.normal((B, H_kv, T, D)) * 0.4).astype(mx.bfloat16)
    v_fp = (mx.random.normal((B, H_kv, T, D)) * 0.4).astype(mx.bfloat16)
    qk = mx.quantize(k_fp, group_size=gs, bits=8, mode="affine")
    qv = mx.quantize(v_fp, group_size=gs, bits=8, mode="affine")
    mx.eval(q, qk[0], qk[1], qk[2], qv[0], qv[1], qv[2])

    mask = "causal" if L > 1 else None
    got = quantized_flash_decode(q, qk, qv, scale=scale, mask=mask, group_size=gs, bits=8)
    dk = mx.dequantize(*qk, group_size=gs, bits=8, dtype=mx.bfloat16)
    dv = mx.dequantize(*qv, group_size=gs, bits=8, dtype=mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(q, dk, dv, scale=scale, mask=mask)
    mx.eval(got, ref)

    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert err < 2e-2, f"q8 flash decode D={D} L={L} err={err}"

    if L == 1 and D == 256:
        # Also test quantized_flash_prefill Tier A (which routes D=256 causal through nax_attention_bdv!)
        Lp = 256
        qp = (mx.random.normal((B, H_q, Lp, D)) * 0.4).astype(mx.bfloat16)
        mx.eval(qp)
        got_p = quantized_flash_prefill(qp, qk, qv, scale=scale, mask="causal", group_size=gs, bits=8)
        assert got_p is not None
        ref_p = mx.fast.scaled_dot_product_attention(qp, dk, dv, scale=scale, mask="causal")
        mx.eval(got_p, ref_p)
        err_p = float(mx.max(mx.abs(got_p.astype(mx.float32) - ref_p.astype(mx.float32))).item())
        assert err_p < 2e-2, f"q8 flash prefill D=256 NAX BDV err={err_p}"


def test_lane_qmm_routes_float16_models_to_metal3_without_tiling():
    from vmlx_engine.metal import lane_qmm
    from vmlx_engine.metal.metal3_lane_qmm import Metal3QuantizedLinear

    class _ToyF16(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 256)
            self.embed.weight = self.embed.weight.astype(mx.float16)
            self.norm = nn.RMSNorm(256)
            self.norm.weight = self.norm.weight.astype(mx.float16)
            lin = nn.Linear(256, 256, bias=False)
            lin.weight = lin.weight.astype(mx.float16)
            self.proj = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)

    m = _ToyF16()
    mx.eval(m.parameters())
    counts = lane_qmm.install(m, tile=True)
    assert counts.get("tiled", 0) == 0, f"float16 model must never tile weights: {counts}"
    assert isinstance(m.proj, Metal3QuantizedLinear), f"expected Metal3QuantizedLinear, got {type(m.proj)}"
    x = mx.random.normal((1, 8, 256)).astype(mx.float16)
    y = m.proj(x)
    mx.eval(y)
    assert y.shape == (1, 8, 256) and y.dtype == mx.float16

