# SPDX-License-Identifier: Apache-2.0
"""Parity and row-independence tests for direct dedup Q4 MoE v3, fast Q4 decode,
zero-barrier Q8 multi-row GEMV, fused direct-slots shared-gate epilogue, and
lazy BF16 scale matching (tested on both Metal 4 NAX and Metal 3)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from vmlx_engine.metal.dedup_affine_moe_v3 import (
    direct_moe_dedup_reduced,
    direct_moe_dedup_slots,
    q4_fast_decode_reduced,
)
from vmlx_engine.metal.q8_multirow_gemv import (
    lazy_matched_quantized_matmul,
    q8_multirow_dual,
    q8_multirow_gate_up_swiglu,
    q8_multirow_matmul,
)
from vmlx_engine.metal.qwen4_moe_epilogue import (
    fused_direct_slots_presig_shared_add,
    fused_direct_slots_shared_gate_add,
)


def _gpu_available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def _make_q4_switchglu(num_experts: int, hidden: int, inter: int, gs: int, scale_dtype, limit=None):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwiGLU

    sw = SwitchGLU(hidden, inter, num_experts)
    sw.activation = SwiGLU() if limit is None else type("SwiGLU", (), {"swiglu_limit": limit, "__call__": lambda self, a, b: nn.silu(mx.minimum(a, limit)) * mx.clip(b, -limit, limit)})()
    for name, in_d, out_d in (("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden)):
        w_f = (mx.random.normal((num_experts, out_d, in_d)) * 0.05).astype(scale_dtype)
        wq, sc, bi = mx.quantize(w_f, group_size=gs, bits=4, mode="affine")
        proj = QuantizedSwitchLinear(in_d, out_d, num_experts, bias=False, group_size=gs, bits=4, mode="affine")
        proj.weight = wq
        proj.scales = sc.astype(scale_dtype)
        proj.biases = bi.astype(scale_dtype)
        setattr(sw, name, proj)
    sw.eval()
    mx.eval(sw.parameters())
    return sw


def _ref_switchglu(sw, x, inds, scores):
    # Reference using matched scale dtype to avoid fp32 promotion drift
    def _qmm(inp, proj):
        s = proj.scales.astype(inp.dtype) if proj.scales.dtype != inp.dtype else proj.scales
        b = proj.biases.astype(inp.dtype) if proj.biases.dtype != inp.dtype else proj.biases
        return mx.gather_qmm(
            inp, proj.weight, s, b,
            rhs_indices=inds, transpose=True, group_size=proj.group_size, bits=proj.bits, mode=proj.mode,
        )

    xe = mx.expand_dims(x, (-2, -3))
    g = _qmm(xe, sw.gate_proj)
    u = _qmm(xe, sw.up_proj)
    lim = getattr(sw.activation, "swiglu_limit", None)
    if lim is not None:
        act = nn.silu(mx.minimum(g, lim)) * mx.clip(u, -lim, lim)
    else:
        act = nn.silu(g) * u
    dn = _qmm(act, sw.down_proj).squeeze(-2)
    return (dn * scores[..., None]).sum(axis=-2), dn


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("rows", [2, 4, 8, 12, 16])
@pytest.mark.parametrize("x_dtype,s_dtype", [(mx.float16, mx.float16), (mx.bfloat16, mx.bfloat16), (mx.bfloat16, mx.float16)])
@pytest.mark.parametrize("gs", [64, 128])
def test_direct_dedup_moe_v3_parity(rows, x_dtype, s_dtype, gs):
    mx.random.seed(42 + rows)
    E, H, I, K = 64, 1024, 512, 8
    sw = _make_q4_switchglu(E, H, I, gs, s_dtype)
    x = (mx.random.normal((1, rows, H)) * 0.2).astype(x_dtype)
    # Create intentional duplicate experts across rows to exercise cnt=1,2,3,4
    base_ids = mx.random.randint(0, 12, shape=(1, rows, K), dtype=mx.uint32)
    scores = mx.softmax(mx.random.normal((1, rows, K)), axis=-1).astype(x_dtype)
    mx.eval(x, base_ids, scores)

    ref_red, ref_slots = _ref_switchglu(sw, x, base_ids, scores)
    cand_slots = direct_moe_dedup_slots(sw, x, base_ids)
    cand_red = direct_moe_dedup_reduced(sw, x, base_ids, scores)
    assert cand_slots is not None and cand_red is not None
    mx.eval(ref_red, ref_slots, cand_slots, cand_red)

    assert not bool(mx.any(mx.isnan(cand_red)))
    assert not bool(mx.any(mx.isinf(cand_red)))
    tol = 3e-2 if x_dtype == mx.bfloat16 else 1e-2
    max_diff = float(mx.abs(cand_red.astype(mx.float32) - ref_red.astype(mx.float32)).max())
    assert max_diff < tol, f"rows={rows} x={x_dtype} s={s_dtype} gs={gs}: max_diff={max_diff}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("x_dtype,s_dtype", [(mx.float16, mx.float16), (mx.bfloat16, mx.bfloat16), (mx.bfloat16, mx.float16)])
def test_q4_fast_decode_parity_and_row_independence(x_dtype, s_dtype):
    mx.random.seed(7)
    E, H, I, K = 64, 1024, 512, 8
    sw = _make_q4_switchglu(E, H, I, 64, s_dtype)
    x2 = (mx.random.normal((1, 2, H)) * 0.2).astype(x_dtype)
    inds2 = mx.random.randint(0, E, shape=(1, 2, K), dtype=mx.uint32)
    scores2 = mx.softmax(mx.random.normal((1, 2, K)), axis=-1).astype(x_dtype)
    mx.eval(x2, inds2, scores2)

    out_r2 = q4_fast_decode_reduced(sw, x2, inds2, scores2, max_rows=2)
    out_r1_0 = q4_fast_decode_reduced(sw, x2[:, :1], inds2[:, :1], scores2[:, :1], max_rows=1)
    out_r1_1 = q4_fast_decode_reduced(sw, x2[:, 1:2], inds2[:, 1:2], scores2[:, 1:2], max_rows=1)
    ref_r2, _ = _ref_switchglu(sw, x2, inds2, scores2)
    assert out_r2 is not None and out_r1_0 is not None and out_r1_1 is not None
    mx.eval(out_r2, out_r1_0, out_r1_1, ref_r2)

    # Strict bit-exact row independence (R=1 == R=2)
    assert mx.array_equal(out_r2[:, :1], out_r1_0)
    assert mx.array_equal(out_r2[:, 1:2], out_r1_1)
    tol = 3e-2 if x_dtype == mx.bfloat16 else 1e-2
    max_diff = float(mx.abs(out_r2.astype(mx.float32) - ref_r2.astype(mx.float32)).max())
    assert max_diff < tol


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_fused_direct_slots_epilogues(dtype):
    mx.random.seed(11)
    R, K, D = 8, 8, 2048
    slots = (mx.random.normal((R, K, D)) * 0.2).astype(dtype)
    scores = mx.softmax(mx.random.normal((R, K)), axis=-1).astype(dtype)
    shared = (mx.random.normal((1, R, D)) * 0.2).astype(dtype)
    x = (mx.random.normal((1, R, D)) * 0.2).astype(dtype)
    gate_w = (mx.random.normal((1, D)) * 0.05).astype(dtype)
    fused_sg = mx.sigmoid((x @ gate_w.T).astype(mx.float32)).astype(dtype)
    mx.eval(slots, scores, shared, x, gate_w, fused_sg)

    ref_routed = (slots.astype(mx.float32) * scores[..., None].astype(mx.float32)).sum(axis=1).reshape(1, R, D)
    ref_out = (ref_routed + fused_sg.astype(mx.float32) * shared.astype(mx.float32)).astype(dtype)

    out_dot = fused_direct_slots_shared_gate_add(slots, scores, shared, x, gate_w)
    out_pre = fused_direct_slots_presig_shared_add(slots, scores, shared, fused_sg, apply_sigmoid=False)
    assert out_dot is not None and out_pre is not None
    mx.eval(ref_out, out_dot, out_pre)

    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(mx.abs(out_dot.astype(mx.float32) - ref_out.astype(mx.float32)).max()) < tol
    assert float(mx.abs(out_pre.astype(mx.float32) - ref_out.astype(mx.float32)).max()) < tol


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("x_dtype,s_dtype", [(mx.float16, mx.float16), (mx.bfloat16, mx.bfloat16), (mx.bfloat16, mx.float16)])
@pytest.mark.parametrize("gs", [64, 128])
def test_q8_multirow_gemv_dual_guswiglu_and_lazy_bf16(rows, x_dtype, s_dtype, gs):
    mx.random.seed(99 + rows)
    K, N0, N1 = 1024, 512, 256
    x = (mx.random.normal((1, rows, K)) * 0.2).astype(x_dtype)

    def _qlin(n_out):
        wf = (mx.random.normal((n_out, K)) * 0.05).astype(s_dtype)
        wq, sc, bi = mx.quantize(wf, group_size=gs, bits=8, mode="affine")
        m = nn.QuantizedLinear(K, n_out, bias=False, group_size=gs, bits=8, mode="affine")
        m.weight, m.scales, m.biases = wq, sc.astype(s_dtype), bi.astype(s_dtype)
        return m

    m0, m1, m2 = _qlin(N0), _qlin(N0), _qlin(N1)
    mx.eval(x, m0.parameters(), m1.parameters(), m2.parameters())

    # Matmul
    y_fast = q8_multirow_matmul(x, m0.weight, m0.scales, m0.biases, group_size=gs, bits=8)
    y_lazy = lazy_matched_quantized_matmul(x, m0.weight, m0.scales, m0.biases, group_size=gs, bits=8)
    assert y_fast is not None and y_lazy.dtype == x_dtype
    mx.eval(y_fast, y_lazy)
    tol = 2e-2 if x_dtype == mx.bfloat16 else 5e-3
    assert float(mx.abs(y_fast.astype(mx.float32) - y_lazy.astype(mx.float32)).max()) < tol

    # Dual
    d0, d1 = q8_multirow_dual(x, m0, m2)
    r1 = lazy_matched_quantized_matmul(x, m2.weight, m2.scales, m2.biases, group_size=gs, bits=8)
    mx.eval(d0, d1, r1)
    assert float(mx.abs(d0.astype(mx.float32) - y_lazy.astype(mx.float32)).max()) < tol
    assert float(mx.abs(d1.astype(mx.float32) - r1.astype(mx.float32)).max()) < tol

    # Gate+Up+SwiGLU
    gu_fast = q8_multirow_gate_up_swiglu(x, m0, m1)
    u_ref = lazy_matched_quantized_matmul(x, m1.weight, m1.scales, m1.biases, group_size=gs, bits=8)
    gu_ref = nn.silu(y_lazy) * u_ref
    mx.eval(gu_fast, gu_ref)
    assert float(mx.abs(gu_fast.astype(mx.float32) - gu_ref.astype(mx.float32)).max()) < tol
