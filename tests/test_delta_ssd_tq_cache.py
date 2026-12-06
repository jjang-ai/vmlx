# SPDX-License-Identifier: Apache-2.0
"""Tests for 4K-block delta SSD caching, zero-decode direct TurboQuant, and tree compaction."""

from __future__ import annotations

import os
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest


def _gpu_ready() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
@pytest.mark.parametrize("n_elems", [1, 9, 10, 11, 64, 128, 1024, 10007])
def test_tq_pack_3bit_metal_bit_exact(n_elems: int):
    from jang_tools.turboquant.pipeline import pack_bits, unpack_bits
    from vmlx_engine.metal.tq_fused_encoder import _pack_u8_bits_vectorized

    mx.random.seed(42 + n_elems)
    vals = mx.random.randint(0, 8, shape=(n_elems,), dtype=mx.uint8)
    mx.eval(vals)
    ref = pack_bits(vals, 3)
    got = _pack_u8_bits_vectorized(vals, 3)
    mx.eval(ref, got)
    assert got.shape == ref.shape
    assert got.dtype == mx.uint32
    assert np.array_equal(np.array(got), np.array(ref))
    unpacked = unpack_bits(got, 3, n_elems)
    mx.eval(unpacked)
    assert np.array_equal(np.array(unpacked), np.array(vals))


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_tq_fused_encoder_fp16_qjl_and_3bit_parity(bits: int, dim: int, dtype):
    from jang_tools.turboquant.pipeline import (
        TurboQuantEncoder,
        decode_keys,
        decode_values,
        encode_keys,
        encode_values,
    )
    from vmlx_engine.metal.tq_fused_encoder import encode_keys_fused, encode_values_fused

    mx.random.seed(100 + bits * 10 + dim)
    enc = TurboQuantEncoder(dim=dim, key_bits=bits, value_bits=bits, seed=42)
    k = mx.random.normal((1, 4, 37, dim)).astype(dtype)
    v = mx.random.normal((1, 4, 37, dim)).astype(dtype)
    mx.eval(k, v)

    ek_ref = encode_keys(k.astype(mx.float32), enc)
    ek_got = encode_keys_fused(k, enc)
    ev_ref = encode_values(v.astype(mx.float32), enc)
    ev_got = encode_values_fused(v, enc)
    mx.eval(
        ek_ref.indices_packed, ek_got.indices_packed,
        ev_ref.indices_packed, ev_got.indices_packed,
    )

    assert ek_got.shape == ek_ref.shape
    assert ev_got.shape == ev_ref.shape
    from jang_tools.turboquant.pipeline import unpack_bits

    n_el = int(k.size)
    k_idx_ref = np.array(unpack_bits(ek_ref.indices_packed, enc.key_index_bits, n_el))
    k_idx_got = np.array(unpack_bits(ek_got.indices_packed, enc.key_index_bits, n_el))
    v_idx_ref = np.array(unpack_bits(ev_ref.indices_packed, enc.value_index_bits, n_el))
    v_idx_got = np.array(unpack_bits(ev_got.indices_packed, enc.value_index_bits, n_el))
    assert float(np.mean(k_idx_ref == k_idx_got)) > 0.999
    assert float(np.mean(v_idx_ref == v_idx_got)) > 0.999

    # Reconstructed quality parity (FP16 QJL vs FP32 QJL)
    dk_ref = decode_keys(ek_ref, enc).astype(mx.float32)
    dk_got = decode_keys(ek_got, enc).astype(mx.float32)
    dv_ref = decode_values(ev_ref, enc).astype(mx.float32)
    dv_got = decode_values(ev_got, enc).astype(mx.float32)
    mx.eval(dk_ref, dk_got, dv_ref, dv_got)
    assert not bool(mx.any(mx.isnan(dk_got)).item())
    assert not bool(mx.any(mx.isnan(dv_got)).item())
    cos_k = float(
        mx.sum(dk_ref * dk_got).item()
        / (mx.sqrt(mx.sum(dk_ref * dk_ref)).item() * mx.sqrt(mx.sum(dk_got * dk_got)).item() + 1e-8)
    )
    cos_v = float(
        mx.sum(dv_ref * dv_got).item()
        / (mx.sqrt(mx.sum(dv_ref * dv_ref)).item() * mx.sqrt(mx.sum(dv_got * dv_got)).item() + 1e-8)
    )
    assert cos_k > 0.998
    assert cos_v > 0.9999


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_tq_concat_encoded_bit_exact_across_heads(bits: int):
    from jang_tools.turboquant.pipeline import TurboQuantEncoder
    from vmlx_engine.metal.tq_fused_encoder import (
        concat_encoded_keys,
        concat_encoded_values,
        encode_keys_fused,
        encode_values_fused,
    )

    mx.random.seed(2026 + bits)
    enc = TurboQuantEncoder(dim=128, key_bits=bits, value_bits=bits, seed=42)
    # Deliberately prime token lengths across 4 KV heads so 3-bit packing crosses row & head boundaries
    k1 = mx.random.normal((1, 4, 37, 128)).astype(mx.float16)
    k2 = mx.random.normal((1, 4, 19, 128)).astype(mx.float16)
    v1 = mx.random.normal((1, 4, 37, 128)).astype(mx.float16)
    v2 = mx.random.normal((1, 4, 19, 128)).astype(mx.float16)
    k_all = mx.concatenate([k1, k2], axis=2)
    v_all = mx.concatenate([v1, v2], axis=2)
    mx.eval(k1, k2, v1, v2, k_all, v_all)

    ek_cat = concat_encoded_keys(encode_keys_fused(k1, enc), encode_keys_fused(k2, enc))
    ek_ref = encode_keys_fused(k_all, enc)
    ev_cat = concat_encoded_values(encode_values_fused(v1, enc), encode_values_fused(v2, enc))
    ev_ref = encode_values_fused(v_all, enc)
    mx.eval(
        ek_cat.indices_packed, ek_ref.indices_packed,
        ek_cat.qjl_packed, ek_ref.qjl_packed,
        ek_cat.residual_norms, ek_ref.residual_norms,
        ek_cat.vector_norms, ek_ref.vector_norms,
        ev_cat.indices_packed, ev_ref.indices_packed,
        ev_cat.vector_norms, ev_ref.vector_norms,
    )
    assert ek_cat.shape == ek_ref.shape == (1, 4, 56, 128)
    assert ev_cat.shape == ev_ref.shape == (1, 4, 56, 128)
    assert np.array_equal(np.array(ek_cat.indices_packed), np.array(ek_ref.indices_packed))
    assert np.array_equal(np.array(ek_cat.qjl_packed), np.array(ek_ref.qjl_packed))
    assert np.array_equal(np.array(ek_cat.residual_norms), np.array(ek_ref.residual_norms))
    assert np.array_equal(np.array(ek_cat.vector_norms), np.array(ek_ref.vector_norms))
    assert np.array_equal(np.array(ev_cat.indices_packed), np.array(ev_ref.indices_packed))
    assert np.array_equal(np.array(ev_cat.vector_norms), np.array(ev_ref.vector_norms))


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
@pytest.mark.parametrize("bits", [3, 4])
def test_tq_zero_decode_canonicalize_and_clone(bits: int):
    from jang_tools.turboquant.cache import TurboQuantKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_runtime_speedups
    from vmlx_engine.exact_boundary_memory_store import _clone_exact_layer
    from vmlx_engine.tq_disk_store import (
        canonicalize_tq_cache_for_storage,
        deserialize_tq_cache,
        serialize_tq_cache,
    )

    install_kv_runtime_speedups()
    mx.random.seed(500 + bits)
    layer = TurboQuantKVCache(
        key_dim=128,
        value_dim=128,
        key_bits=bits,
        value_bits=bits,
        seed=42,
        compress_after=64,
        sink_tokens=4,
    )
    k_pre = mx.random.normal((1, 4, 80, 128)).astype(mx.float16)
    v_pre = mx.random.normal((1, 4, 80, 128)).astype(mx.float16)
    layer.update_and_fetch(k_pre, v_pre)
    k_tail = mx.random.normal((1, 4, 17, 128)).astype(mx.float16)
    v_tail = mx.random.normal((1, 4, 17, 128)).astype(mx.float16)
    layer.update_and_fetch(k_tail, v_tail)
    assert getattr(layer, "_vmlx_tq_direct_active", False) is True
    assert layer.offset == 97
    assert layer._tq_win_len == 33

    # Canonicalize & exact-boundary clone MUST NOT decode the compressed prefix!
    with patch.object(
        TurboQuantKVCache,
        "_get_full_cache",
        side_effect=AssertionError("must not decode direct TQ prefix"),
    ):
        canon = canonicalize_tq_cache_for_storage([layer])
        cloned = _clone_exact_layer(layer)

    assert len(canon) == 1
    assert canon[0].offset == 97
    assert canon[0]._compressed_tokens == 97
    assert canon[0].sink_tokens == 0
    assert canon[0]._vmlx_tq_direct_active is True

    assert cloned is not None
    assert cloned is not layer
    assert cloned._vmlx_tq_direct_active is True
    assert cloned.offset == 97
    assert cloned._tq_win_len == 33
    # Mutating clone window must not affect source
    cloned.trim(5)
    assert cloned.offset == 92
    assert layer.offset == 97

    # Round-trip canonicalized TQ through disk serializer -> direct deserializer
    tensors, meta = serialize_tq_cache(canon)
    restored = deserialize_tq_cache(tensors, meta, direct_tq=True)
    assert len(restored) == 1
    assert restored[0]._vmlx_tq_direct_active is True
    assert restored[0].offset == 97
    rk, rv = restored[0]._get_full_cache()
    lk, lv = layer._get_full_cache()
    mx.eval(rk, rv, lk, lv)
    assert rk.shape == (1, 4, 97, 128)
    # Middle tokens [4:64] are bit-identical since they were never re-encoded!
    assert np.array_equal(np.array(rk[:, :, 4:64, :]), np.array(lk[:, :, 4:64, :]))
    assert np.array_equal(np.array(rv[:, :, 4:64, :]), np.array(lv[:, :, 4:64, :]))


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
def test_compact_tree_path_across_all_kv_cache_types():
    from mlx_lm.models.cache import KVCache, QuantizedKVCache
    from jang_tools.turboquant.cache import TurboQuantKVCache
    from vmlx_engine.cache.fp8_kv_cache import Fp8KVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_runtime_speedups

    install_kv_runtime_speedups()
    mx.random.seed(777)
    k_pre = mx.random.normal((1, 2, 70, 64)).astype(mx.float16)
    v_pre = mx.random.normal((1, 2, 70, 64)).astype(mx.float16)
    k_tree = mx.random.normal((1, 2, 8, 64)).astype(mx.float16)
    v_tree = mx.random.normal((1, 2, 8, 64)).astype(mx.float16)
    mx.eval(k_pre, v_pre, k_tree, v_tree)

    path = [0, 2, 5, 7]
    expected_tail_k = mx.take(k_tree, mx.array(path, dtype=mx.int32), axis=2)
    expected_tail_v = mx.take(v_tree, mx.array(path, dtype=mx.int32), axis=2)
    mx.eval(expected_tail_k, expected_tail_v)

    # 1) KVCache
    kv = KVCache()
    kv.update_and_fetch(k_pre, v_pre)
    kv.update_and_fetch(k_tree, v_tree)
    kv.compact_tree_path(path, 8)
    assert kv.offset == 74
    assert np.array_equal(np.array(kv.keys[:, :, 70:74, :]), np.array(expected_tail_k))
    assert np.array_equal(np.array(kv.values[:, :, 70:74, :]), np.array(expected_tail_v))

    # 2) QuantizedKVCache
    qkv = QuantizedKVCache(group_size=32, bits=8)
    qkv.update_and_fetch(k_pre, v_pre)
    qkv.update_and_fetch(k_tree, v_tree)
    qkv.compact_tree_path(path, 8)
    assert qkv.offset == 74
    dq_k = mx.dequantize(*[x[:, :, 70:74, :] for x in qkv.keys], group_size=32, bits=8)
    mx.eval(dq_k)
    assert float(mx.max(mx.abs(dq_k - expected_tail_k)).item()) < 0.05

    # 3) Fp8KVCache
    fp8 = Fp8KVCache()
    fp8.update_and_fetch(k_pre, v_pre)
    fp8.update_and_fetch(k_tree, v_tree)
    fp8.compact_tree_path(path, 8)
    assert fp8.offset == 74
    fk, fv = fp8.dequantized_kv(mx.float16)
    mx.eval(fk, fv)
    assert float(mx.max(mx.abs(fk[:, :, 70:74, :] - expected_tail_k)).item()) < 0.35

    # 4) Direct-mode TurboQuantKVCache (compact inside float window with zero decode!)
    tq = TurboQuantKVCache(
        key_dim=64, value_dim=64, key_bits=4, value_bits=4, seed=42, compress_after=64, sink_tokens=4
    )
    tq.update_and_fetch(k_pre, v_pre)
    tq.update_and_fetch(k_tree, v_tree)
    assert tq._vmlx_tq_direct_active is True
    tq.compact_tree_path(path, 8)
    assert tq._vmlx_tq_direct_active is True
    assert tq.offset == 74
    assert tq._tq_win_len == 10  # 6 initial window + 4 kept tree rows
    assert np.array_equal(
        np.array(tq._tq_win_k[:, :, 6:10, :]), np.array(expected_tail_k)
    )
    assert np.array_equal(
        np.array(tq._tq_win_v[:, :, 6:10, :]), np.array(expected_tail_v)
    )


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
def test_tq_direct_flash_attn_tree_mask_exact():
    from jang_tools.turboquant.cache import TurboQuantKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_runtime_speedups
    from vmlx_engine.qwen4_dflash2 import _build_tree_attention_mask

    install_kv_runtime_speedups()
    mx.random.seed(909)
    D = 128
    H_q, H_kv = 8, 2
    tq = TurboQuantKVCache(
        key_dim=D, value_dim=D, key_bits=4, value_bits=4, seed=42, compress_after=64, sink_tokens=4
    )
    k_pre = mx.random.normal((1, H_kv, 72, D)).astype(mx.float16) * 0.5
    v_pre = mx.random.normal((1, H_kv, 72, D)).astype(mx.float16) * 0.5
    tq.update_and_fetch(k_pre, v_pre)

    # Branching 8-node verify tree: two divergent subtrees off root 0!
    parents = [-1, 0, 1, 0, 3, 1, 5, 2]
    S = len(parents)
    k_tree = mx.random.normal((1, H_kv, S, D)).astype(mx.float16) * 0.5
    v_tree = mx.random.normal((1, H_kv, S, D)).astype(mx.float16) * 0.5
    q = mx.random.normal((1, H_q, S, D)).astype(mx.float16) * 0.5
    tq.update_and_fetch(k_tree, v_tree)
    assert tq._vmlx_tq_direct_active is True

    # Compact [1, 1, S, S] tree mask AND full [1, 1, S, 72+S] tree mask
    full_mask = _build_tree_attention_mask(parents, 72, mx.float16)
    compact_mask = full_mask[:, :, :, -S:]
    scale = D ** -0.5

    out_direct_compact = tq.direct_attend(q, scale=scale, mask=compact_mask)
    out_direct_full = tq.direct_attend(q, scale=scale, mask=full_mask)
    out_causal = tq.direct_attend(q, scale=scale, mask="causal")

    # Exact reference over decoded TQ cache with exact full tree mask
    fk, fv = tq._get_full_cache()
    out_ref = mx.fast.scaled_dot_product_attention(q, fk, fv, scale=scale, mask=full_mask)
    mx.eval(out_direct_compact, out_direct_full, out_causal, out_ref)

    assert not bool(mx.any(mx.isnan(out_direct_compact)).item())
    assert np.array_equal(np.array(out_direct_compact), np.array(out_direct_full))
    # Direct tree-masked TQ attention matches decoded reference closely
    max_diff = float(mx.max(mx.abs(out_direct_compact.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert max_diff < 0.08, f"TQ tree-mask diff too large: {max_diff}"
    # Node 3 has parent 0 (must NOT attend to sibling nodes 1, 2); prove output differs from causal!
    node3_vs_causal = float(mx.max(mx.abs(out_direct_compact[:, :, 3, :] - out_causal[:, :, 3, :])).item())
    assert node3_vs_causal > 1e-3, "Tree mask did not isolate sibling branches from causal attention"


def test_disk_cache_4k_delta_10_turns_and_gc(tmp_path, monkeypatch):
    from mlx_lm.models.cache import ArraysCache, KVCache
    from vmlx_engine.cache.fp8_kv_cache import Fp8KVCache
    from vmlx_engine.disk_cache import DiskCacheManager

    monkeypatch.setenv("VMLX_DISK_DELTA_BLOCKS", "1")
    block_size = 64

    # 1) Measure 10-turn growing hybrid conversation (KVCache BF16 + Fp8KVCache + ArraysCache SSM)
    delta_dir = tmp_path / "delta"
    mono_dir = tmp_path / "mono"
    mgr_delta = DiskCacheManager(str(delta_dir), max_size_gb=1.0, delta_block_size=block_size)
    mgr_mono = DiskCacheManager(str(mono_dir), max_size_gb=1.0, delta_block_size=0)

    try:
        mx.random.seed(1234)
        total_max = 224
        full_k_bf16 = mx.random.normal((1, 4, total_max, 64)).astype(mx.bfloat16)
        full_v_bf16 = mx.random.normal((1, 4, total_max, 64)).astype(mx.bfloat16)
        full_k_fp8 = mx.random.normal((1, 4, total_max, 64)).astype(mx.float16)
        full_v_fp8 = mx.random.normal((1, 4, total_max, 64)).astype(mx.float16)
        mx.eval(full_k_bf16, full_v_bf16, full_k_fp8, full_v_fp8)

        # 10 growing turns including exact block multiples (64, 128, 192) and tails!
        turn_lens = [64, 80, 96, 112, 128, 144, 160, 176, 192, 208]
        all_tokens = list(range(1000, 1000 + total_max))

        for t_idx, tlen in enumerate(turn_lens):
            toks = all_tokens[:tlen]

            kv = KVCache()
            kv.keys = full_k_bf16[:, :, :tlen, :]
            kv.values = full_v_bf16[:, :, :tlen, :]
            kv.offset = tlen

            fp8 = Fp8KVCache()
            fp8.update_and_fetch(full_k_fp8[:, :, :tlen, :], full_v_fp8[:, :, :tlen, :])

            ssm = ArraysCache(2)
            ssm.cache = [
                mx.full((1, 3, 16), float(t_idx + 1), dtype=mx.bfloat16),
                mx.full((1, 4, 8, 8), float(t_idx + 10), dtype=mx.float32),
            ]

            cache = [kv, fp8, ssm]
            assert mgr_delta.store(toks, cache) is True
            assert mgr_mono.store(toks, cache) is True

            # Verify in-flight hit immediately works on exact delta turn before writer drains!
            inflight_hit = mgr_delta.fetch(toks)
            assert inflight_hit is not None
            assert inflight_hit[0].offset == tlen
            assert inflight_hit[0].keys.dtype == mx.bfloat16
            assert inflight_hit[1].offset == tlen
            assert float(inflight_hit[2].cache[0][0, 0, 0].item()) == float(t_idx + 1)

        mgr_delta.flush_pending_writes()
        mgr_mono.flush_pending_writes()

        # Verify cold-disk reassembly on every single turn (including exact multiples 64, 128, 192!)
        for t_idx, tlen in enumerate(turn_lens):
            toks = all_tokens[:tlen]
            restored = mgr_delta.fetch(toks)
            assert restored is not None, f"Turn {t_idx} (len={tlen}) missed on cold SSD!"
            assert len(restored) == 3
            assert restored[0].offset == tlen
            assert restored[0].keys.dtype == mx.bfloat16
            assert np.array_equal(
                np.array(restored[0].keys.view(mx.uint16)),
                np.array(full_k_bf16[:, :, :tlen, :].view(mx.uint16)),
            )
            assert np.array_equal(
                np.array(restored[0].values.view(mx.uint16)),
                np.array(full_v_bf16[:, :, :tlen, :].view(mx.uint16)),
            )
            assert restored[1].offset == tlen
            assert float(restored[2].cache[0][0, 0, 0].item()) == float(t_idx + 1)
            assert float(restored[2].cache[1][0, 0, 0, 0].item()) == float(t_idx + 10)

        st_delta = mgr_delta.stats()
        assert st_delta["delta_blocks_written"] == 3  # Only 3 unique 64-tok blocks across 10 turns!
        assert st_delta["delta_blocks_reused"] == 15  # 0+1+1+1+1+2+2+2+2+3 = 15 block skips!

        # Measure real total bytes written on disk: delta vs monolith
        delta_disk_bytes = sum(
            p.stat().st_size for p in delta_dir.rglob("*.safetensors") if p.is_file()
        )
        mono_disk_bytes = sum(
            p.stat().st_size for p in mono_dir.rglob("*.safetensors") if p.is_file()
        )
        assert delta_disk_bytes < mono_disk_bytes * 0.50, (
            f"Expected >50% SSD byte reduction across 10 turns: "
            f"delta={delta_disk_bytes} vs mono={mono_disk_bytes}"
        )

        # Verify clear() removes all blocks cleanly
        mgr_delta.clear()
        assert list((delta_dir / "blocks").glob("blk_*.safetensors")) == []
    finally:
        mgr_delta.shutdown()
        mgr_mono.shutdown()
