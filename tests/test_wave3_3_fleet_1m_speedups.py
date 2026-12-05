# SPDX-License-Identifier: Apache-2.0
"""Wave 3.3 fleet megakernels, 1M geometric KV growth, fast sampler & SSD read tests."""

from __future__ import annotations

import math
import time

import mlx.core as mx
import numpy as np
import pytest


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("q_len,mask", [(1, None), (4, "causal")])
def test_quantized_flash_decode_matches_mlx_reference(bits, group_size, head_dim, q_len, mask):
    from mlx_lm.models.base import quantized_scaled_dot_product_attention as ref_qsdpa
    from vmlx_engine.metal.quantized_flash_decode import (
        quantized_flash_decode,
        supports_quantized_flash_decode,
    )

    mx.random.seed(42 + bits * 100 + group_size + head_dim + q_len)
    B, H_q, H_kv, T = 1, 8, 2, 515  # non-multiple of 4 to exercise BK=4 + scalar tail
    scale = 1.0 / math.sqrt(head_dim)
    q = mx.random.normal((B, H_q, q_len, head_dim)).astype(mx.float16) * 0.25
    k_fp = mx.random.normal((B, H_kv, T, head_dim)).astype(mx.float16) * 0.25
    v_fp = mx.random.normal((B, H_kv, T, head_dim)).astype(mx.float16) * 0.25
    qk = mx.quantize(k_fp, group_size=group_size, bits=bits)
    qv = mx.quantize(v_fp, group_size=group_size, bits=bits)

    assert supports_quantized_flash_decode(
        q, qk, qv, mask=mask, group_size=group_size, bits=bits, mode="affine"
    )
    out_flash = quantized_flash_decode(
        q, qk, qv, scale=scale, mask=mask, group_size=group_size, bits=bits
    )
    # Call unwrapped reference explicitly by passing a clone with T=515 and temporarily disabling hook
    import os
    prev = os.environ.get("VMLX_QUANTIZED_FLASH_DECODE")
    os.environ["VMLX_QUANTIZED_FLASH_DECODE"] = "0"
    try:
        out_ref = ref_qsdpa(
            q, qk, qv, scale=scale, mask=mask, group_size=group_size, bits=bits
        )
    finally:
        if prev is None:
            os.environ.pop("VMLX_QUANTIZED_FLASH_DECODE", None)
        else:
            os.environ["VMLX_QUANTIZED_FLASH_DECODE"] = prev

    mx.eval(out_flash, out_ref)
    assert out_flash.shape == out_ref.shape
    assert out_flash.dtype == out_ref.dtype
    diff = float(mx.max(mx.abs(out_flash.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert diff < 3e-3, f"max_abs_diff={diff} for bits={bits} gs={group_size} D={head_dim} L={q_len}"


def test_quantized_flash_decode_sinks_and_bfloat16_batch():
    from vmlx_engine.metal.quantized_flash_decode import quantized_flash_decode

    mx.random.seed(123)
    B, H_q, H_kv, L, T, D = 2, 16, 4, 2, 1024, 128
    scale = 1.0 / math.sqrt(D)
    q = mx.random.normal((B, H_q, L, D)).astype(mx.bfloat16) * 0.2
    k_fp = mx.random.normal((B, H_kv, T, D)).astype(mx.bfloat16) * 0.2
    v_fp = mx.random.normal((B, H_kv, T, D)).astype(mx.bfloat16) * 0.2
    sinks = mx.random.normal((H_q,)).astype(mx.bfloat16) * 0.5
    qk = mx.quantize(k_fp, group_size=64, bits=4)
    qv = mx.quantize(v_fp, group_size=64, bits=4)

    out_flash = quantized_flash_decode(
        q, qk, qv, scale=scale, mask="causal", group_size=64, bits=4, sinks=sinks
    )
    k_dq = mx.dequantize(*qk, group_size=64, bits=4)
    v_dq = mx.dequantize(*qv, group_size=64, bits=4)
    out_ref = mx.fast.scaled_dot_product_attention(
        q, k_dq, v_dq, scale=scale, mask="causal", sinks=sinks
    )
    mx.eval(out_flash, out_ref)
    diff = float(mx.max(mx.abs(out_flash.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert diff < 1.5e-2, f"max_abs_diff={diff}"


def test_kv_geometric_growth_and_reserve_rows():
    from mlx_lm.models.cache import KVCache, QuantizedKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_growth_patch

    assert install_kv_growth_patch()

    kv = KVCache()
    kv.reserve_rows(1500)
    k0 = mx.zeros((1, 2, 10, 64), dtype=mx.float16)
    v0 = mx.zeros((1, 2, 10, 64), dtype=mx.float16)
    out_k, out_v = kv.update_and_fetch(k0, v0)
    assert out_k.shape == (1, 2, 10, 64)
    assert kv.keys.shape[2] >= 1536  # reserved rounded up to step=256

    # Geometric doubling on unreserved cache
    kv2 = KVCache()
    for _ in range(300):
        kv2.update_and_fetch(mx.zeros((1, 1, 1, 64), dtype=mx.float16), mx.zeros((1, 1, 1, 64), dtype=mx.float16))
    assert kv2.offset == 300
    assert kv2.keys.shape[2] == 512  # doubled 256 -> 512 instead of 512 linear? Next grows to 1024!
    for _ in range(250):
        kv2.update_and_fetch(mx.zeros((1, 1, 1, 64), dtype=mx.float16), mx.zeros((1, 1, 1, 64), dtype=mx.float16))
    assert kv2.offset == 550
    assert kv2.keys.shape[2] == 1024  # geometric doubling!

    qkv = QuantizedKVCache(group_size=64, bits=4)
    qkv.reserve_rows(1024)
    qkv.update_and_fetch(mx.zeros((1, 2, 8, 64), dtype=mx.float16), mx.zeros((1, 2, 8, 64), dtype=mx.float16))
    assert qkv.offset == 8
    assert qkv.keys[0].shape[2] >= 1024
    qkv.trim(3)
    assert qkv.offset == 5


def test_fast_gpu_sample_temp_distribution_and_determinism():
    from vmlx_engine.metal.fast_gpu_sampler import (
        fast_gpu_sample_temp,
        supports_fast_gpu_temp_sampler,
    )
    from vmlx_engine.sampling import make_sampler

    assert supports_fast_gpu_temp_sampler(248320, mx.bfloat16)

    # Sharp known distribution over 1024 tokens: verify empirical frequencies match exact softmax(logits / temp)
    V = 1024
    logits = mx.full((1, V), -100.0, dtype=mx.float32)
    logits = mx.concatenate(
        [mx.array([[2.0, 1.0, 0.0, -1.0]], dtype=mx.float32), logits[:, 4:]],
        axis=-1,
    )
    temp = 0.8
    probs_expected = np.asarray(mx.softmax(logits[0, :4] / temp))

    # Draw 4000 independent samples in one batched call
    batched = mx.broadcast_to(logits, (4000, V))
    draws = np.asarray(fast_gpu_sample_temp(batched, temp=temp, seed_u32=mx.array([12345, 67890], dtype=mx.uint32)))
    assert np.all(draws < 4)
    counts = np.bincount(draws, minlength=4) / 4000.0
    np.testing.assert_allclose(counts, probs_expected, atol=0.025)

    # Shift invariance: logits vs logprobs give identical samples under the same seed
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    seed_arr = mx.array([999, 777], dtype=mx.uint32)
    s_logits = fast_gpu_sample_temp(logits, temp=0.7, seed_u32=seed_arr)
    s_lp = fast_gpu_sample_temp(logprobs, temp=0.7, seed_u32=seed_arr)
    mx.eval(s_logits, s_lp)
    assert int(s_logits.item()) == int(s_lp.item())

    # Wired into make_sampler for pure-temp (top_k=0, top_p=1.0, min_p=0.0)
    sampler1 = make_sampler(temp=0.7, top_p=1.0, min_p=0.0, top_k=0, seed=42)
    sampler2 = make_sampler(temp=0.7, top_p=1.0, min_p=0.0, top_k=0, seed=42)
    assert getattr(sampler1, "_vmlx_accepts_logits", False) is True
    seq1 = [int(sampler1(logits).item()) for _ in range(15)]
    seq2 = [int(sampler2(logits).item()) for _ in range(15)]
    assert seq1 == seq2
