# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fused 1-launch Q8 KV quantize + Shared-KV Multi-Row FlashDecode."""

from __future__ import annotations

import math
import pytest
import mlx.core as mx

from vmlx_engine.metal.q8_kv_append import (
    q8_kv_quantize_pair,
    supports_q8_kv_quantize_pair,
)
from vmlx_engine.metal.quantized_flash_decode import (
    quantized_flash_decode,
    supports_quantized_flash_decode,
)


def _reference_quantized_sdpa(
    queries: mx.array,
    q_keys,
    q_values,
    *,
    scale: float,
    mask: str | None,
    group_size: int,
    bits: int,
    sinks: mx.array | None = None,
) -> mx.array:
    k_deq = mx.dequantize(*q_keys, group_size=group_size, bits=bits, mode="affine").astype(queries.dtype)
    v_deq = mx.dequantize(*q_values, group_size=group_size, bits=bits, mode="affine").astype(queries.dtype)
    return mx.fast.scaled_dot_product_attention(
        queries, k_deq, v_deq, scale=scale, mask=mask, sinks=sinks
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("shape", [(1, 4, 1, 128), (1, 4, 8, 128), (2, 2, 17, 256), (1, 8, 5, 64)])
def test_q8_kv_quantize_pair_matches_mlx_quantize(dtype, group_size, shape):
    mx.random.seed(42)
    keys = mx.random.normal(shape).astype(dtype)
    values = mx.random.normal(shape).astype(dtype)

    assert supports_q8_kv_quantize_pair(keys, values, group_size=group_size, bits=8)

    qk_fused, qv_fused = q8_kv_quantize_pair(keys, values, group_size=group_size)
    qk_ref = mx.quantize(keys, group_size=group_size, bits=8, mode="affine")
    qv_ref = mx.quantize(values, group_size=group_size, bits=8, mode="affine")
    mx.eval(*qk_fused, *qv_fused, *qk_ref, *qv_ref)

    for (wf, sf, bf), (wr, sr, br) in [(qk_fused, qk_ref), (qv_fused, qv_ref)]:
        assert wf.shape == wr.shape and wf.dtype == wr.dtype
        assert sf.shape == sr.shape and sf.dtype == sr.dtype
        assert bf.shape == br.shape and bf.dtype == br.dtype
        # Dequantized values must reconstruct the original tensor at least as accurately as mx.quantize
        # (and with relL2 < 0.015 for unit-normal bf16/fp16 inputs).
        orig = keys if (wf is qk_fused[0]) else values
        orig_f = orig.astype(mx.float32)
        deq_f = mx.dequantize(wf, sf, bf, group_size=group_size, bits=8, mode="affine").astype(mx.float32)
        deq_r = mx.dequantize(wr, sr, br, group_size=group_size, bits=8, mode="affine").astype(mx.float32)
        denom = float(mx.sqrt(mx.sum(orig_f * orig_f)).item()) + 1e-8
        rel_f = float(mx.sqrt(mx.sum((deq_f - orig_f) ** 2)).item()) / denom
        rel_r = float(mx.sqrt(mx.sum((deq_r - orig_f) ** 2)).item()) / denom
        assert rel_f <= rel_r * 1.15 + 1e-4, f"rel_f={rel_f} > rel_r={rel_r}"
        assert rel_f < 0.015, f"rel_f={rel_f} too high"


def test_q8_kv_quantize_pair_zero_range_no_nan():
    keys = mx.full((1, 2, 4, 128), 3.5, dtype=mx.bfloat16)
    values = mx.zeros((1, 2, 4, 128), dtype=mx.bfloat16)
    qk, qv = q8_kv_quantize_pair(keys, values, group_size=64)
    mx.eval(*qk, *qv)
    dk = mx.dequantize(*qk, group_size=64, bits=8, mode="affine").astype(mx.float32)
    dv = mx.dequantize(*qv, group_size=64, bits=8, mode="affine").astype(mx.float32)
    assert not bool(mx.any(mx.isnan(dk)).item())
    assert not bool(mx.any(mx.isnan(dv)).item())
    assert float(mx.max(mx.abs(dk - 3.5)).item()) < 1e-2
    assert float(mx.max(mx.abs(dv)).item()) == 0.0


@pytest.mark.parametrize("d_dim,group_size", [(64, 64), (128, 64), (128, 32), (256, 64)])
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("L", [1, 4, 8, 12])
@pytest.mark.parametrize("T,mask", [(64, "causal"), (512, "causal"), (2048, "causal"), (256, None)])
def test_quantized_flash_decode_multirow_matches_reference(d_dim, group_size, bits, L, T, mask):
    mx.random.seed(123 + d_dim + bits + L + T)
    B, H_q, H_kv = 1, 16, 4
    scale = 1.0 / math.sqrt(d_dim)

    q = (mx.random.normal((B, H_q, L, d_dim)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((B, H_kv, T, d_dim)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((B, H_kv, T, d_dim)) * 0.5).astype(mx.bfloat16)

    qk = mx.quantize(k, group_size=group_size, bits=bits, mode="affine")
    qv = mx.quantize(v, group_size=group_size, bits=bits, mode="affine")
    mx.eval(q, *qk, *qv)

    assert supports_quantized_flash_decode(q, qk, qv, mask=mask, group_size=group_size, bits=bits)
    out = quantized_flash_decode(q, qk, qv, scale=scale, mask=mask, group_size=group_size, bits=bits)
    ref = _reference_quantized_sdpa(q, qk, qv, scale=scale, mask=mask, group_size=group_size, bits=bits)
    mx.eval(out, ref)

    diff = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))
    max_diff = float(mx.max(diff).item())
    rel_l2 = float(
        (mx.sqrt(mx.sum(diff * diff)) / (mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)) + 1e-8)).item()
    )
    assert max_diff < 2.5e-2, f"D={d_dim} b={bits} L={L} T={T} mask={mask}: max_diff={max_diff}"
    assert rel_l2 < 1.5e-2, f"D={d_dim} b={bits} L={L} T={T} mask={mask}: rel_l2={rel_l2}"


def test_quantized_flash_decode_with_sinks():
    mx.random.seed(7)
    B, H_q, H_kv, L, T, D = 1, 16, 4, 8, 512, 128
    scale = 1.0 / math.sqrt(D)
    q = (mx.random.normal((B, H_q, L, D)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((B, H_kv, T, D)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((B, H_kv, T, D)) * 0.5).astype(mx.bfloat16)
    sinks = mx.random.normal((H_q,)).astype(mx.bfloat16)
    qk, qv = q8_kv_quantize_pair(k, v, group_size=64)
    mx.eval(q, sinks, *qk, *qv)

    out = quantized_flash_decode(q, qk, qv, scale=scale, mask="causal", group_size=64, bits=8, sinks=sinks)
    ref = _reference_quantized_sdpa(q, qk, qv, scale=scale, mask="causal", group_size=64, bits=8, sinks=sinks)
    mx.eval(out, ref)

    max_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff < 2.5e-2, f"sinks max_diff={max_diff}"


def test_quantized_kv_cache_uses_fused_q8_append():
    from mlx_lm.models.cache import QuantizedKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_growth_patch

    install_kv_growth_patch()
    cache = QuantizedKVCache(group_size=64, bits=8)
    mx.random.seed(99)
    k1 = mx.random.normal((1, 4, 128, 128)).astype(mx.bfloat16)
    v1 = mx.random.normal((1, 4, 128, 128)).astype(mx.bfloat16)
    k2 = mx.random.normal((1, 4, 8, 128)).astype(mx.bfloat16)
    v2 = mx.random.normal((1, 4, 8, 128)).astype(mx.bfloat16)

    cache.update_and_fetch(k1, v1)
    qk, qv = cache.update_and_fetch(k2, v2)
    mx.eval(*qk, *qv)

    assert cache.offset == 136
    assert qk[0].shape == (1, 4, 136, 32)
    dk = mx.dequantize(*qk, group_size=64, bits=8, mode="affine").astype(mx.float32)
    dv = mx.dequantize(*qv, group_size=64, bits=8, mode="affine").astype(mx.float32)
    k_all = mx.concatenate([k1, k2], axis=2).astype(mx.float32)
    v_all = mx.concatenate([v1, v2], axis=2).astype(mx.float32)
    rel_k = float((mx.sqrt(mx.sum((dk - k_all) ** 2)) / mx.sqrt(mx.sum(k_all ** 2))).item())
    rel_v = float((mx.sqrt(mx.sum((dv - v_all) ** 2)) / mx.sqrt(mx.sum(v_all ** 2))).item())
    assert rel_k < 0.015
    assert rel_v < 0.015


def test_install_q8_kv_cache_hybrid_and_mla_exemptions():
    from types import SimpleNamespace
    from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache, RotatingKVCache
    from vmlx_engine.cache.q8_kv_cache import install_q8_kv_cache_on_model

    # 1. Hybrid SSM + Attention model: converts KVCache -> QuantizedKVCache(8, 64), preserves ArraysCache
    class HybridModel:
        args = SimpleNamespace(head_dim=128)

        def make_cache(self):
            return [ArraysCache(size=2), KVCache(), ArraysCache(size=2), KVCache()]

    hm = HybridModel()
    assert install_q8_kv_cache_on_model(hm, group_size=64, force=False) is True
    caches = hm.make_cache()
    assert type(caches[0]).__name__ == "ArraysCache"
    assert isinstance(caches[1], QuantizedKVCache) and caches[1].bits == 8 and caches[1].group_size == 64
    assert type(caches[2]).__name__ == "ArraysCache"
    assert isinstance(caches[3], QuantizedKVCache)

    # 2. MLA model (DeepSeek-V4/V4.1): automatically exempted (native ~900MB/1M ctx untouched)
    class MlaModel:
        args = SimpleNamespace(head_dim=128, kv_lora_rank=512)

        def make_cache(self):
            return [KVCache()]

    mm = MlaModel()
    assert install_q8_kv_cache_on_model(mm, group_size=64, force=False) is False
    assert type(mm.make_cache()[0]).__name__ == "KVCache"

    # 3. Mixed-SWA model: automatically exempted when force=False
    class MixedSwaModel:
        args = SimpleNamespace(head_dim=128)

        def make_cache(self):
            return [RotatingKVCache(max_size=512), KVCache()]

    sm = MixedSwaModel()
    assert install_q8_kv_cache_on_model(sm, group_size=64, force=False) is False

    # 4. Direct mx.fast.scaled_dot_product_attention works transparently on Q8 cache tuples + sinks
    q = (mx.random.normal((1, 8, 4, 128)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, 2, 128, 128)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, 2, 128, 128)) * 0.5).astype(mx.bfloat16)
    sinks = mx.zeros((8,), dtype=mx.bfloat16)
    qk, qv = caches[1].update_and_fetch(k, v)
    out = mx.fast.scaled_dot_product_attention(
        q, qk, qv, scale=1.0 / math.sqrt(128), mask="causal", sinks=sinks
    )
    mx.eval(out)
    assert out.shape == (1, 8, 4, 128) and not bool(mx.any(mx.isnan(out)).item())


def test_sqlite_truncate_and_shm_cleanup(tmp_path):
    import sqlite3
    from vmlx_engine.block_disk_store import BlockDiskStore

    db_path = tmp_path / "index.db"
    shm_path = tmp_path / "index.db-shm"
    shm_path.write_bytes(b"stale-shm")
    conn = sqlite3.connect(str(db_path))
    try:
        BlockDiskStore._configure_sqlite_conn(conn, db_path, cleanup_shm=True)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        mmap_sz = conn.execute("PRAGMA mmap_size").fetchone()[0]
        assert str(mode).lower() == "truncate"
        assert int(mmap_sz) == 0
        assert not shm_path.exists()
    finally:
        conn.close()


def test_truncate_hybrid_cache_handles_quantized_kv_cache():
    """Both Scheduler and MLLMScheduler must truncate QuantizedKVCache tuple layers cleanly."""
    from mlx_lm.models.cache import ArraysCache, QuantizedKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_growth_patch
    from vmlx_engine.mllm_scheduler import MLLMScheduler
    from vmlx_engine.scheduler import Scheduler

    install_kv_growth_patch()
    ssm = ArraysCache(size=2)
    ssm.state = [mx.zeros((1, 4, 8), dtype=mx.float32), mx.zeros((1, 4, 8, 8), dtype=mx.float32)]
    qkv = QuantizedKVCache(group_size=64, bits=8)
    k = (mx.random.normal((1, 2, 128, 128)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, 2, 128, 128)) * 0.5).astype(mx.bfloat16)
    qkv.update_and_fetch(k, v)
    mx.eval(*qkv.keys, *qkv.values)
    assert qkv.offset == 128

    for cls, meth in ((Scheduler, "_truncate_cache_to_prompt_length"), (MLLMScheduler, "_truncate_hybrid_cache")):
        sched = object.__new__(cls)
        out = getattr(sched, meth)([ssm, qkv], prompt_len=65)
        assert out is not None and len(out) == 2
        trunc_qkv = out[1]
        assert type(trunc_qkv).__name__ == "QuantizedKVCache"
        assert trunc_qkv.offset == 64, f"{cls.__name__}.{meth} failed to truncate QuantizedKVCache: offset={trunc_qkv.offset}"
        assert int(trunc_qkv.keys[0].shape[-2]) == 64
        assert int(trunc_qkv.values[0].shape[-2]) == 64


def test_live_q8_kv_restore_preserves_quantized_kv_cache():
    """Restoring a cached Q8 prefix for a live-Q8 model must keep QuantizedKVCache (no BF16 demotion)."""
    import numpy as np
    from mlx_lm.models.cache import QuantizedKVCache
    from vmlx_engine.mllm_batch_generator import _ensure_mlx_quantized_cache
    from vmlx_engine.scheduler import Scheduler, SchedulerConfig

    qkv = QuantizedKVCache(group_size=64, bits=8)
    qkv.keys = (
        np.zeros((1, 2, 32, 32), dtype=np.uint32),
        np.ones((1, 2, 32, 2), dtype=np.float16),
        np.zeros((1, 2, 32, 2), dtype=np.float16),
    )
    qkv.values = (
        np.zeros((1, 2, 32, 32), dtype=np.uint32),
        np.ones((1, 2, 32, 2), dtype=np.float16),
        np.zeros((1, 2, 32, 2), dtype=np.float16),
    )
    qkv.offset = 32

    kept_mllm = _ensure_mlx_quantized_cache([qkv])
    assert kept_mllm is not None and type(kept_mllm[0]).__name__ == "QuantizedKVCache"
    assert all(isinstance(a, mx.array) for a in kept_mllm[0].keys)
    assert kept_mllm[0].offset == 32

    sched = object.__new__(Scheduler)
    sched._q8_kv_active = True
    sched._is_hybrid = True
    sched.config = SchedulerConfig(max_num_seqs=1)
    sched.batch_generator = None
    kept_sched = sched._dequantize_cache_for_use([qkv])
    assert kept_sched is not None and type(kept_sched[0]).__name__ == "QuantizedKVCache"
    assert all(isinstance(a, mx.array) for a in kept_sched[0].keys)


def test_quantized_kv_paged_blocks_are_independent_and_evict_under_budget():
    """Paged RAM QuantizedKVCache blocks must not retain parent buffers and must enforce max_resident_bytes."""
    import gc
    from mlx_lm.models.cache import QuantizedKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_growth_patch
    from vmlx_engine.paged_cache import PagedCacheManager
    from vmlx_engine.prefix_cache import BlockAwarePrefixCache
    from vmlx_engine.scheduler import Scheduler

    install_kv_growth_patch()
    mx.random.seed(71)
    # 16 layers x 4 heads x 512 tokens x 256 head_dim Q8 ~= 17 MB per prompt
    def _make_payload(seed_offset: int, n_tokens: int = 512):
        caches = [QuantizedKVCache(group_size=64, bits=8) for _ in range(16)]
        for li, c in enumerate(caches):
            mx.random.seed(seed_offset * 100 + li)
            k = mx.random.normal((1, 4, n_tokens, 256)).astype(mx.bfloat16)
            v = mx.random.normal((1, 4, n_tokens, 256)).astype(mx.bfloat16)
            c.update_and_fetch(k, v)
        mx.eval([a for c in caches for tup in c.state for a in tup])
        return Scheduler.__new__(Scheduler)._extract_cache_states(caches)

    budget_bytes = 24 * 1024 * 1024  # holds ~1 prompt (17 MB), forces eviction on 2nd/3rd
    gc.collect()
    mx.clear_cache()
    baseline_active = mx.get_active_memory()
    mgr = PagedCacheManager(block_size=64, max_blocks=256, max_resident_bytes=budget_bytes)
    cache = BlockAwarePrefixCache(model=None, paged_cache_manager=mgr)

    for turn in range(3):
        payload = _make_payload(turn + 1, n_tokens=512)
        toks = [turn * 10000 + i for i in range(512)]
        cache.store_cache(f"req-{turn}", toks, payload)
        cache.release_cache(f"req-{turn}")
        del payload
        gc.collect()
        mx.clear_cache()

    assert mgr.resident_bytes <= budget_bytes, (
        f"Paged Q8 RAM exceeded budget: resident={mgr.resident_bytes} > budget={budget_bytes}"
    )
    # Verify MLX active memory delta did NOT retain 3x parent buffers (should stay near <= 2.5x budget)
    active_delta = max(0, mx.get_active_memory() - baseline_active)
    assert active_delta < budget_bytes * 2.5, (
        f"MLX active memory delta {active_delta / (1024**2):.1f}MB suggests parent-buffer retention "
        f"(budget={budget_bytes / (1024**2):.1f}MB)"
    )


def test_quantized_kv_terminal_wait_generation_end_payload():
    """Both MLLMScheduler and Scheduler must support terminal-wait gen-end caching for live Q8 KV."""
    from types import SimpleNamespace
    from mlx_lm.models.cache import ArraysCache, QuantizedKVCache
    from vmlx_engine.cache.kv_growth_patch import install_kv_growth_patch
    from vmlx_engine.mllm_scheduler import MLLMScheduler
    from vmlx_engine.scheduler import Scheduler, SchedulerConfig

    install_kv_growth_patch()
    ssm = ArraysCache(size=2)
    ssm.state = [mx.zeros((1, 4, 8), dtype=mx.float32), mx.zeros((1, 4, 8, 8), dtype=mx.float32)]
    qkv = QuantizedKVCache(group_size=64, bits=8)
    k = mx.random.normal((1, 2, 96, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 96, 128)).astype(mx.bfloat16)
    qkv.update_and_fetch(k, v)
    mx.eval(*qkv.keys, *qkv.values)

    # 1. MLLMScheduler hybrid (ArraysCache + QuantizedKVCache)
    mllm = object.__new__(MLLMScheduler)
    mllm.block_aware_cache = object()
    mllm._kv_cache_bits = 8
    mllm._q8_kv_active = True
    mllm._is_hybrid = True
    mllm.batch_generator = SimpleNamespace(_hybrid_kv_positions={1})
    req = SimpleNamespace(
        _bypass_prefix_cache=False,
        _string_stop_truncated=False,
        _generation_end_cache=[ssm, qkv],
        _generation_end_tokens=list(range(100)),
        _last_block_aligned_ssm=None,
    )
    payload = mllm._prepare_terminal_wait_generation_end_payload(
        "req-q8-test",
        req,
        truncated_len=64,
        media_context=False,
        media_cache_allowed=True,
        uses_zaya_cache=False,
        uses_mixed_attention_cache=False,
    )
    assert payload is not None
    assert payload["pos"] == 96
    assert len(payload["key_tokens"]) == 96
    assert type(payload["gen_views"][1]).__name__ == "QuantizedKVCache"
    assert payload["gen_views"][1].offset == 96
    assert len(payload["ssm_layers"]) == 1

    # 2. Text Scheduler (QuantizedKVCache)
    sched = object.__new__(Scheduler)
    sched.block_aware_cache = object()
    sched.config = SchedulerConfig(enable_block_disk_cache=True)
    sched._is_hybrid = False
    sched._mixed_attention_cache_model = False
    sched._uses_zaya_cache = False
    sched._kv_cache_bits = 8
    sched._q8_kv_active = True
    t_req = SimpleNamespace(
        prompt_token_ids=list(range(64)),
        output_token_ids=list(range(64, 100)),
    )
    t_resp = SimpleNamespace(prompt_cache=[qkv])
    gen_entry = sched._dsv41_generation_end_entry(t_req, t_resp)
    assert gen_entry is not None
    key_toks, views = gen_entry
    assert len(key_toks) == 96
    assert len(views) == 1 and type(views[0]).__name__ == "QuantizedKVCache"
    assert views[0].offset == 96




