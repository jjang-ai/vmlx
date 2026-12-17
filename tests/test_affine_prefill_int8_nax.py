# SPDX-License-Identifier: Apache-2.0
"""Tests for K-amortized register-fed INT8xINT8->INT32 M5 NAX affine prefill & wide-K FWHT."""

from __future__ import annotations

import math
import pytest
import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.chip_caps import get_chip_caps
from vmlx_engine.metal.affine_prefill_int8_nax import (
    enabled,
    fused_bonsai_fwht_quantize_row_int8,
    install_affine_prefill_int8_nax_hook,
    matmul,
    matmul_bonsai_fwht,
)


def _has_nax() -> bool:
    return bool(mx.metal.is_available() and get_chip_caps().has_nax)


def _ref_fwht(x: mx.array, signs: mx.array, block_size: int) -> mx.array:
    m, k = x.shape
    y = (x.astype(mx.float32) * signs.astype(mx.float32)).reshape(m, k // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(m, k // block_size, block_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = mx.concatenate([a + b, a - b], axis=-1).reshape(m, k // block_size, block_size)
        h *= 2
    return (y / math.sqrt(block_size)).reshape(m, k)


@pytest.mark.skipif(not _has_nax(), reason="Requires Apple M5+ NAX GPU")
@pytest.mark.parametrize("bits,gs", [(2, 128), (3, 64), (4, 64), (4, 32), (6, 64), (8, 64)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_affine_prefill_int8_nax_accuracy(bits, gs, dtype):
    mx.random.seed(100 + bits * 13 + gs)
    M, K, N = 140, 1024, 512
    x = (mx.random.normal((M, K)) * 0.5).astype(dtype)
    w_fp = (mx.random.normal((N, K)) * 0.1).astype(dtype)
    wq, s, b = mx.quantize(w_fp, group_size=gs, bits=bits, mode="affine")
    mx.eval(x, wq, s, b)

    ref = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=gs, bits=bits, mode="affine")
    out = matmul(x, wq, s, b, group_size=gs, bits=bits, outlier_guard=True, min_rows_override=64)
    assert out is not None
    mx.eval(ref, out)

    diff = out.astype(mx.float32) - ref.astype(mx.float32)
    rel_l2 = float((mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-6)).item())
    assert rel_l2 < 0.025, f"bits={bits} gs={gs} dtype={dtype}: rel_l2={rel_l2}"


@pytest.mark.skipif(not _has_nax(), reason="Requires Apple M5+ NAX GPU")
def test_affine_prefill_int8_nax_outlier_kl_gate():
    mx.random.seed(7)
    M, K, N = 128, 1024, 512
    x_np = mx.random.normal((M, K)) * 0.5
    # Inject 3 massive 80x outlier channels on every row
    spikes = mx.zeros((M, K))
    for col, mag in [(17, 60.0), (255, -75.0), (801, 50.0)]:
        mask = (mx.arange(K) == col).astype(mx.float32)
        spikes = spikes + mask * mag
    x = (x_np + spikes).astype(mx.bfloat16)
    w_fp = (mx.random.normal((N, K)) * 0.1).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w_fp, group_size=64, bits=4, mode="affine")
    mx.eval(x, wq, s, b)

    ref = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4, mode="affine")
    out_guarded = matmul(x, wq, s, b, group_size=64, bits=4, outlier_guard=True, min_rows_override=64)
    out_unguarded = matmul(x, wq, s, b, group_size=64, bits=4, outlier_guard=False, min_rows_override=64)
    mx.eval(ref, out_guarded, out_unguarded)

    denom = float(mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)).item()) + 1e-6
    rel_g = float(mx.sqrt(mx.sum((out_guarded.astype(mx.float32) - ref.astype(mx.float32)) ** 2)).item()) / denom
    rel_u = float(mx.sqrt(mx.sum((out_unguarded.astype(mx.float32) - ref.astype(mx.float32)) ** 2)).item()) / denom
    assert rel_g < 0.015, f"guarded rel_l2={rel_g} too high (unguarded={rel_u})"
    assert rel_g < rel_u, f"expected outlier_guard to improve error: guarded={rel_g} vs unguarded={rel_u}"


@pytest.mark.parametrize("width,block_size", [(2048, 512), (4096, 1024), (17408, 1024)])
def test_fused_bonsai_fwht_quantize_wide_k(width, block_size):
    mx.random.seed(55 + width)
    M = 16
    x = (mx.random.normal((M, width)) * 0.5).astype(mx.bfloat16)
    signs = mx.where(mx.random.uniform(shape=(width,)) > 0.5, 1.0, -1.0).astype(mx.float32)
    mx.eval(x, signs)

    res = fused_bonsai_fwht_quantize_row_int8(x, signs, block_size)
    assert res is not None
    xq, xscale = res
    mx.eval(xq, xscale)

    ref_rot = _ref_fwht(x, signs, block_size)
    recon = xq.astype(mx.float32) * xscale[:, None]
    mx.eval(ref_rot, recon)
    rel_l2 = float((mx.sqrt(mx.sum((recon - ref_rot) ** 2)) / (mx.sqrt(mx.sum(ref_rot ** 2)) + 1e-6)).item())
    assert rel_l2 < 0.025, f"width={width} block={block_size}: rel_l2={rel_l2}"


@pytest.mark.skipif(not _has_nax(), reason="Requires Apple M5+ NAX GPU")
def test_quantized_linear_hook_dispatches_cleanly():
    install_affine_prefill_int8_nax_hook()
    mx.random.seed(9)
    lin = nn.Linear(512, 256, bias=True)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    x = (mx.random.normal((1, 160, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(x, qlin.weight, qlin.scales, qlin.biases, qlin.bias)

    y = qlin(x)
    ref = mx.quantized_matmul(
        x, qlin.weight, qlin.scales, qlin.biases, transpose=True, group_size=64, bits=4, mode="affine"
    ) + qlin.bias
    mx.eval(y, ref)
    rel = float((mx.sqrt(mx.sum((y.astype(mx.float32) - ref.astype(mx.float32)) ** 2)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-6)).item())
    assert rel < 0.025


def test_no_nax_env_disables_cleanly(monkeypatch):
    from vmlx_engine import chip_caps

    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    chip_caps._cached_caps.cache_clear()
    try:
        assert enabled() is False
    finally:
        monkeypatch.delenv("VMLX_EMULATE_NO_NAX", raising=False)
        chip_caps._cached_caps.cache_clear()
