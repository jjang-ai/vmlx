# SPDX-License-Identifier: Apache-2.0
"""Direct TurboQuant Split-KV Flash-Decoding & RAM-leak fix tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
jang_tq = pytest.importorskip("jang_tools.turboquant.cache")


def _ref_attention(q, k, v, scale, mask=None):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_direct_tq_flash_attn_matches_decoded_reference(D, bits):
    """3-dispatch Metal 3 direct attention matches decoded-FP16 SDPA within FP16 tolerance."""
    from vmlx_engine.cache.kv_growth_patch import install_kv_runtime_speedups
    from vmlx_engine.metal import turboquant_flash_attn as TQFA

    install_kv_runtime_speedups()
    mx.random.seed(1000 + D + bits)

    B, H_q, H_kv = 1, 8, 2
    T_prefix = 320
    sink = 4
    T_win = 12
    scale = 1.0 / math.sqrt(D)

    cache = jang_tq.TurboQuantKVCache(
        key_dim=D,
        value_dim=D,
        key_bits=bits,
        value_bits=bits,
        seed=42,
        compress_after=T_prefix,
        sink_tokens=sink,
    )
    k_all = (mx.random.normal((B, H_kv, T_prefix + T_win, D)) * 0.25).astype(mx.float16)
    v_all = (mx.random.normal((B, H_kv, T_prefix + T_win, D)) * 0.25).astype(mx.float16)
    cache.update_and_fetch(k_all[..., :T_prefix, :], v_all[..., :T_prefix, :])
    cache.compress(T_prefix)

    # Verify direct mode is active & zero persistent FP16 decoded copy exists!
    assert getattr(cache, "_vmlx_tq_direct_active", False) is True
    assert cache._decoded_k_buffer is None
    assert cache._decoded_v_buffer is None
    assert cache._joined_k is None
    assert cache._joined_v is None
    assert cache.keys is None

    # Append post-compress window tokens
    cache.update_and_fetch(k_all[..., T_prefix:, :], v_all[..., T_prefix:, :])
    assert cache.offset == T_prefix + T_win
    assert cache._tq_win_len == T_win

    # Reference decoded K/V via on-demand _get_full_cache()
    full_k, full_v = cache._get_full_cache()
    assert full_k.shape == (B, H_kv, T_prefix + T_win, D)

    # 1) Decode L=1
    q1 = (mx.random.normal((B, H_q, 1, D)) * 0.5).astype(mx.float16)
    TQFA.reset_served_calls()
    got1 = cache.direct_attend(q1, scale=scale, mask=None)
    ref1 = _ref_attention(q1, full_k, full_v, scale=scale, mask=None)
    mx.eval(got1, ref1)
    assert TQFA.served_calls() == 1
    max_diff1 = float(mx.abs(got1.astype(mx.float32) - ref1.astype(mx.float32)).max().item())
    assert max_diff1 < 2e-2, f"L=1 D={D} bits={bits} max_diff={max_diff1}"

    # 2) Speculative verify L=6 with causal mask
    q6 = (mx.random.normal((B, H_q, 6, D)) * 0.5).astype(mx.float16)
    got6 = cache.direct_attend(q6, scale=scale, mask="causal")
    ref6 = _ref_attention(q6, full_k, full_v, scale=scale, mask="causal")
    mx.eval(got6, ref6)
    max_diff6 = float(mx.abs(got6.astype(mx.float32) - ref6.astype(mx.float32)).max().item())
    assert max_diff6 < 2e-2, f"L=6 D={D} bits={bits} max_diff={max_diff6}"


def test_direct_tq_multi_turn_chunked_and_sdpa_hook_and_trim():
    """L=24 chunked continuation, hooked scaled_dot_product_attention, O(1) window trim."""
    from mlx_lm.models.base import scaled_dot_product_attention
    from vmlx_engine.cache.kv_growth_patch import install_kv_runtime_speedups
    from vmlx_engine.metal import turboquant_flash_attn as TQFA

    install_kv_runtime_speedups()
    mx.random.seed(909)
    B, H_q, H_kv, D = 1, 8, 2, 128
    scale = 1.0 / math.sqrt(D)

    cache = jang_tq.TurboQuantKVCache(
        key_dim=D, value_dim=D, key_bits=3, value_bits=3, seed=19, compress_after=0, sink_tokens=4
    )
    k0 = (mx.random.normal((B, H_kv, 256, D)) * 0.25).astype(mx.bfloat16)
    v0 = (mx.random.normal((B, H_kv, 256, D)) * 0.25).astype(mx.bfloat16)
    cache.update_and_fetch(k0, v0)
    cache.compress(256)

    # Multi-turn continuation L=24 through hooked scaled_dot_product_attention
    k_new = (mx.random.normal((B, H_kv, 24, D)) * 0.25).astype(mx.bfloat16)
    v_new = (mx.random.normal((B, H_kv, 24, D)) * 0.25).astype(mx.bfloat16)
    k_ret, v_ret = cache.update_and_fetch(k_new, v_new)
    q24 = (mx.random.normal((B, H_q, 24, D)) * 0.4).astype(mx.bfloat16)

    TQFA.reset_served_calls()
    got = scaled_dot_product_attention(q24, k_ret, v_ret, cache=cache, scale=scale, mask="causal")
    full_k, full_v = cache._get_full_cache()
    ref = _ref_attention(q24, full_k, full_v, scale=scale, mask="causal")
    mx.eval(got, ref)
    assert TQFA.served_calls() == 1
    assert got.dtype == mx.bfloat16
    max_diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    assert max_diff < 3e-2, max_diff

    # O(1) window trim preserves direct mode (no decompression!)
    trimmed = cache.trim(10)
    assert trimmed == 10
    assert cache.offset == 270
    assert cache._tq_win_len == 14
    assert cache._vmlx_tq_direct_active is True
    assert cache._joined_k is None


def test_direct_tq_ssd_zero_decode_restore():
    """deserialize_tq_cache(direct_tq=True) hydrates direct compressed TurboQuantKVCache with ZERO FP16 decode."""
    from vmlx_engine.cache.kv_growth_patch import install_kv_runtime_speedups
    from vmlx_engine.tq_disk_store import (
        canonicalize_tq_cache_for_storage,
        deserialize_tq_cache,
        serialize_tq_cache,
    )

    install_kv_runtime_speedups()
    mx.random.seed(777)
    D = 128
    live = jang_tq.TurboQuantKVCache(key_dim=D, value_dim=D, key_bits=3, value_bits=3, seed=55, sink_tokens=0)
    k = (mx.random.normal((1, 2, 128, D)) * 0.3).astype(mx.float16)
    v = (mx.random.normal((1, 2, 128, D)) * 0.3).astype(mx.float16)
    live.update_and_fetch(k, v)
    live.compress(128)

    canonical = canonicalize_tq_cache_for_storage([live])
    tensors, meta = serialize_tq_cache(canonical)
    restored = deserialize_tq_cache(tensors, meta, direct_tq=True)
    assert len(restored) == 1
    layer = restored[0]
    assert isinstance(layer, jang_tq.TurboQuantKVCache)
    assert getattr(layer, "_vmlx_tq_direct_active", False) is True
    assert layer._joined_k is None and layer._decoded_k_buffer is None and layer.keys is None
    assert layer.offset == 128

    # Direct attention on restored layer matches reference
    q = (mx.random.normal((1, 4, 1, D)) * 0.5).astype(mx.float16)
    scale = 1.0 / math.sqrt(D)
    got = layer.direct_attend(q, scale=scale, mask=None)
    fk, fv = layer._get_full_cache()
    ref = _ref_attention(q, fk, fv, scale=scale, mask=None)
    mx.eval(got, ref)
    assert float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()) < 2e-2
