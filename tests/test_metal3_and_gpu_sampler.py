# SPDX-License-Identifier: Apache-2.0
"""Verification suite: Metal3LaneQMM, general FastGPUSampler, two-tier QKV prefill,
TQLinear.fused_mlp, and DFlash2 GPU sampled acceptance (M5 + emulated M1-M4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


def _make_qlinear(in_dims: int, out_dims: int, bits: int, group_size: int, scale_dtype, seed: int):
    mx.random.seed(seed)
    w = (mx.random.normal((out_dims, in_dims)) * 0.05).astype(scale_dtype)
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    ql = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=group_size, bits=bits, mode="affine")
    ql.weight = wq
    ql.scales = sc
    ql.biases = bi
    return ql


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("scale_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [2, 8, 12])
def test_metal3_lane_qmm_matmul_matches_mlx(bits, group_size, scale_dtype, rows):
    from vmlx_engine.metal import metal3_lane_qmm as M3

    K, N = 256, 160
    ql = _make_qlinear(K, N, bits, group_size, scale_dtype, seed=bits * 100 + group_size + rows)
    assert M3.supports(ql)
    x = (mx.random.normal((1, rows, K)) * 0.5).astype(mx.bfloat16)
    got = M3.matmul(x, ql.weight, ql.scales, ql.biases, bits=bits, group_size=group_size)
    ref = mx.quantized_matmul(
        x, ql.weight, scales=ql.scales, biases=ql.biases, transpose=True,
        group_size=group_size, bits=bits, mode="affine",
    ).astype(mx.bfloat16)
    mx.eval(got, ref)
    assert got is not None and got.dtype == mx.bfloat16 and got.shape == (1, rows, N)
    rel = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()) / (
        float(mx.abs(ref.astype(mx.float32)).max().item()) + 1e-6
    )
    assert rel < 2.5e-2, f"bits={bits} g={group_size} M={rows} rel={rel}"


def test_metal3_lane_qmm_fused_gate_up_dual_and_install(monkeypatch):
    from vmlx_engine.metal import lane_qmm, metal3_lane_qmm as M3

    K, N0, N1 = 256, 128, 192
    gate = _make_qlinear(K, N0, 4, 64, mx.bfloat16, seed=11)
    up = _make_qlinear(K, N0, 4, 64, mx.bfloat16, seed=12)
    other = _make_qlinear(K, N1, 4, 64, mx.bfloat16, seed=13)
    x = (mx.random.normal((1, 6, K)) * 0.4).astype(mx.bfloat16)

    got_gu = M3.fused_gate_up_swiglu(x, gate, up)
    g_ref = gate(x).astype(mx.float32)
    u_ref = up(x).astype(mx.float32)
    ref_gu = (nn.silu(g_ref) * u_ref).astype(mx.bfloat16)
    mx.eval(got_gu, ref_gu)
    assert got_gu is not None and got_gu.shape == (1, 6, N0)
    assert float(mx.abs(got_gu.astype(mx.float32) - ref_gu.astype(mx.float32)).max().item()) < 5e-2

    d0, d1 = M3.fused_dual(x, gate, other)
    ref0, ref1 = gate(x).astype(mx.bfloat16), other(x).astype(mx.bfloat16)
    mx.eval(d0, d1, ref0, ref1)
    assert float(mx.abs(d0.astype(mx.float32) - ref0.astype(mx.float32)).max().item()) < 5e-2
    assert float(mx.abs(d1.astype(mx.float32) - ref1.astype(mx.float32)).max().item()) < 5e-2

    # Verify lane_qmm.install delegates to Metal3LaneQMM when NAX is unavailable!
    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = _make_qlinear(256, 128, 4, 64, mx.bfloat16, seed=21)

    toy = _Toy()
    monkeypatch.setattr(lane_qmm, "available", lambda: False)
    stats = lane_qmm.install(toy)
    assert stats.get("metal3", 0) == 1
    assert isinstance(toy.proj, M3.Metal3QuantizedLinear)
    out = toy.proj(x)
    out_slice = toy.proj.call_row_slice(x, 32, 96)
    mx.eval(out, out_slice)
    assert out.shape == (1, 6, 128) and out_slice.shape == (1, 6, 64)
    assert float(mx.abs(out[..., 32:96].astype(mx.float32) - out_slice.astype(mx.float32)).max().item()) < 1e-3


def test_fast_gpu_sampler_general_top_p_min_p_large_topk_and_guards():
    from vmlx_engine.metal.fast_gpu_sampler import (
        fast_gpu_sample_general,
        supports_fast_gpu_general_sampler,
    )

    V = 8192
    assert supports_fast_gpu_general_sampler(V, mx.bfloat16)
    # 1) Peaked distribution: top_p=0.5 must ONLY sample among the top 2 tokens
    logits = np.full((32, V), -20.0, dtype=np.float32)
    logits[:, 1337] = 10.0
    logits[:, 4099] = 9.5
    logits_mx = mx.array(logits).astype(mx.bfloat16)
    toks = fast_gpu_sample_general(logits_mx, temp=0.8, top_p=0.5, min_p=0.05)
    mx.eval(toks)
    vals = set(int(v) for v in np.array(toks).tolist())
    assert vals.issubset({1337, 4099}), vals

    # 2) Large top_k > 64 (top_k=128) + top_p=0.95
    logits2 = np.full((16, V), -15.0, dtype=np.float32)
    allowed = list(range(500, 628))
    for i, tid in enumerate(allowed):
        logits2[:, tid] = 5.0 - 0.001 * i
    toks2 = fast_gpu_sample_general(mx.array(logits2), temp=1.0, top_p=0.95, top_k=128)
    mx.eval(toks2)
    assert set(int(v) for v in np.array(toks2).tolist()).issubset(set(allowed))

    # 3) +Inf / NaN safety guard returns valid token 0..V-1 without crashing
    bad = mx.array([[float("nan"), float("inf"), 1.0, 2.0]], dtype=mx.float32)
    tok_bad = fast_gpu_sample_general(bad, temp=1.0, top_p=0.9)
    mx.eval(tok_bad)
    assert 0 <= int(tok_bad[0].item()) < 4


def test_wave9d_quantized_flash_prefill_matches_dequant_sdpa():
    from vmlx_engine.metal.quantized_flash_decode import quantized_flash_prefill

    mx.random.seed(42)
    B, H_q, H_kv, L, N, D = 1, 8, 2, 32, 1024, 128
    bits, gs = 4, 64
    scale = 1.0 / math.sqrt(D)
    q = (mx.random.normal((B, H_q, L, D)) * 0.4).astype(mx.bfloat16)
    k = (mx.random.normal((B, H_kv, N, D)) * 0.4).astype(mx.bfloat16)
    v = (mx.random.normal((B, H_kv, N, D)) * 0.4).astype(mx.bfloat16)
    kq = mx.quantize(k, group_size=gs, bits=bits)
    vq = mx.quantize(v, group_size=gs, bits=bits)

    got = quantized_flash_prefill(q, kq, vq, scale=scale, mask="causal", group_size=gs, bits=bits)
    k_deq = mx.dequantize(*kq, group_size=gs, bits=bits).astype(q.dtype)
    v_deq = mx.dequantize(*vq, group_size=gs, bits=bits).astype(q.dtype)
    ref = mx.fast.scaled_dot_product_attention(q, k_deq, v_deq, scale=scale, mask="causal")
    mx.eval(got, ref)
    assert got is not None and not bool(mx.any(mx.isnan(got)).item())
    max_diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    assert max_diff < 2e-2, max_diff


@pytest.mark.parametrize("M", [1, 4, 64])
def test_tqlinear_fused_mlp_matches_unfused(M):
    from vmlx_engine.jangh.dense import TQLinear
    from vmlx_engine.jangh import kernels as K

    mx.random.seed(505 + M)
    D, I, bits = 256, 512, 2

    def _mk(in_d, out_d):
        m = TQLinear(in_d, out_d, bits=bits)
        rng = np.random.default_rng(in_d + out_d + M)
        m.tq2_packed = mx.array(rng.integers(0, 2**32, m.tq2_packed.shape, dtype=np.uint64).astype(np.uint32))
        m.tq2_scales = mx.full(m.tq2_scales.shape, 0.04, dtype=mx.float16)
        return m

    g, u, dn = _mk(D, I), _mk(D, I), _mk(I, D)
    x = (mx.random.normal((1, M, D)) * 0.5).astype(mx.bfloat16)
    got = TQLinear.fused_mlp(g, u, dn, x)
    ref = dn(nn.silu(g(x)) * u(x))
    mx.eval(got, ref)
    assert got is not None and got.shape == (1, M, D)
    max_diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    assert max_diff < 5e-2, f"M={M} max_diff={max_diff}"


def test_tqlinear_fused_mlp_defers_mid_verify_widths_to_splitk():
    from vmlx_engine.jangh.dense import TQLinear

    D, I, bits = 256, 512, 2
    g, u, dn = TQLinear(D, I, bits=bits), TQLinear(D, I, bits=bits), TQLinear(I, D, bits=bits)
    x = mx.zeros((1, 24, D), dtype=mx.bfloat16)
    # 5 <= M < 33 defers to Split-K verify kernels for speculative verify widths.
    assert TQLinear.fused_mlp(g, u, dn, x) is None
