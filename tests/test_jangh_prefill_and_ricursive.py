# SPDX-License-Identifier: Apache-2.0
"""Regression tests: vectorized 4-bit/8-bit TQBlockLoader, Split-K WM=4/WN=1,
Ripple-65B (Ricursive) TQLinear.fused_mlp clamped SwiGLU, and GLM-5.3 MLX 0.33.x DSA select."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from vmlx_engine.jangh import kernels as JK
from vmlx_engine.jangh.dense import TQLinear
from vmlx_engine.jangh.format import codebook


def _make_tq_linear(K: int, N: int, bits: int, seed: int) -> TQLinear:
    mx.random.seed(seed)
    mod = TQLinear(K, N, bits, rotation="hadamard32")
    mod.tq2_packed = mx.random.randint(0, 1 << 30, mod.tq2_packed.shape, dtype=mx.uint32)
    mod.tq2_scales = (mx.random.uniform(0.02, 0.08, mod.tq2_scales.shape)).astype(mx.float16)
    mx.eval(mod.tq2_packed, mod.tq2_scales)
    return mod


def _dequant_ref(packed: mx.array, scales: mx.array, bits: int) -> mx.array:
    """Exact bit-unpacking reference for [1, N, K*bits//32] uint32."""
    N, nwords = packed.shape[1], packed.shape[2]
    K = nwords * 32 // bits
    cb = mx.array(codebook(bits), dtype=mx.float32)
    raw_bytes = packed.view(mx.uint8).reshape(N, -1)
    if bits == 4:
        rb = raw_bytes.astype(mx.uint32)
        lo = rb & 0x0F
        hi = (rb >> 4) & 0x0F
        q = mx.stack([lo, hi], axis=-1).reshape(N, K).astype(mx.int32)
    elif bits == 8:
        q = raw_bytes.reshape(N, K).astype(mx.int32)
    else:
        raise ValueError(bits)
    w = cb[q] * scales[0, :, None].astype(mx.float32)
    return w


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("M", [16, 64, 130])
def test_wave_d1_vectorized_4bit_8bit_tq_block_loader_exact(bits: int, M: int):
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    K, N = 256, 128
    lin = _make_tq_linear(K, N, bits, seed=100 + bits * 10 + M)
    mx.random.seed(77 + M)
    x = (mx.random.normal((M, K)) * 0.25).astype(mx.bfloat16)
    idx = mx.zeros((M,), dtype=mx.uint32)
    got = JK.gather_qmm_sorted(x, lin.tq2_packed, lin.tq2_scales, lin._cb, idx, bits)
    w_ref = _dequant_ref(lin.tq2_packed, lin.tq2_scales, bits).astype(mx.bfloat16)
    ref = x @ w_ref.T
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 0.15, f"bits={bits} M={M} max_diff={max_diff}"


@pytest.mark.parametrize("bits", [2, 4])
def test_wave_d1_dense_splitk_bm64_matches_sorted(bits: int):
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    M, K, N = 24, 512, 256  # triggers BM=64 Split-K path (16 < M <= 32)
    lin = _make_tq_linear(K, N, bits, seed=200 + bits)
    mx.random.seed(211)
    x = (mx.random.normal((M, K)) * 0.2).astype(mx.bfloat16)
    idx = mx.zeros((M,), dtype=mx.uint32)
    got = JK.gather_qmm_dense(x, lin.tq2_packed, lin.tq2_scales, lin._cb, idx, bits)
    ref = JK.gather_qmm_sorted(x, lin.tq2_packed, lin.tq2_scales, lin._cb, idx, bits)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 0.08, f"SplitK BM=64 bits={bits} max_diff={max_diff}"


@pytest.mark.parametrize("M", [1, 4, 8, 32, 96])
def test_wave_d2_ricursive_mlp_tqlinear_fused_matches_unfused(M: int):
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    from vmlx_engine.models.ricursive.ricursive import MLP, ModelArgs

    args = ModelArgs(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=128,
        ffn_clamp_threshold=7.0,
    )
    mlp = MLP(args)
    mlp.gate_proj = _make_tq_linear(256, 256, 2, seed=301)
    mlp.up_proj = _make_tq_linear(256, 256, 2, seed=302)
    mlp.down_proj = _make_tq_linear(256, 256, 2, seed=303)

    mx.random.seed(309 + M)
    x = (mx.random.normal((1, M, 256)) * 0.25).astype(mx.bfloat16)
    got = mlp(x)

    # Unfused exact reference
    gate, up = mlp.gate_proj(x), mlp.up_proj(x)
    gate = mx.minimum(gate, 7.0)
    up = mx.clip(up, -7.0, 7.0)
    ref = mlp.down_proj(nn.silu(gate) * up)
    mx.eval(got, ref)
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 0.15, f"Ricursive TQLinear fused MLP M={M} max_diff={max_diff}"


def test_wave_d3_glm5_dsa_select_version_compat():
    from vmlx_engine.metal import glm5_dsa_select

    glm5_dsa_select._compatible_sort_version.cache_clear()
    assert glm5_dsa_select._compatible_sort_version() is True
