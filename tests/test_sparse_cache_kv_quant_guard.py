# SPDX-License-Identifier: Apache-2.0
"""Regression tests for sparse indexer caches under KV cache quantization (issue #328).

Models such as ``qwen4_exp`` (QSA) and ``minimax_m3`` (MSA) use
``MiniMaxM3SparseCache``, a ``KVCache`` subclass with a third append-only
``idx_keys`` lane and ``update_index()`` method.  Generic q4/q8 storage
quantization cannot represent ``idx_keys`` and dequantizes ``QuantizedKVCache``
back to a plain ``KVCache``, causing
``AttributeError: 'KVCache' object has no attribute 'update_index'`` on the
next prefill step that reuses cached state.
"""

from __future__ import annotations

import logging

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, QuantizedKVCache

from vmlx_engine.mllm_batch_generator import _dequantize_cache
from vmlx_engine.mllm_scheduler import MLLMScheduler, MLLMSchedulerConfig
from vmlx_engine.models.minimax_m3.cache import MiniMaxM3SparseCache
from vmlx_engine.scheduler import Scheduler
from vmlx_engine.server import _kv_cache_quantization_status


def _populated_sparse_cache(seq: int = 8, head_dim: int = 64) -> MiniMaxM3SparseCache:
    cache = MiniMaxM3SparseCache()
    k = mx.ones((1, 2, seq, head_dim), dtype=mx.float16)
    v = mx.ones((1, 2, seq, head_dim), dtype=mx.float16) * 2
    idx_k = mx.arange(seq * 11, dtype=mx.float32).reshape(1, 1, seq, 11)
    cache.update_and_fetch(k, v)
    cache.update_index(idx_k)
    mx.eval(cache.keys, cache.values, cache.idx_keys)
    return cache


def _populated_plain_kv(seq: int = 8, head_dim: int = 64) -> KVCache:
    cache = KVCache()
    k = mx.ones((1, 2, seq, head_dim), dtype=mx.float16)
    v = mx.ones((1, 2, seq, head_dim), dtype=mx.float16) * 3
    cache.update_and_fetch(k, v)
    mx.eval(cache.keys, cache.values)
    return cache


class _Qwen4StyleVLM:
    """Minimal VLM double whose language_model builds ArraysCache + MiniMaxM3SparseCache."""

    def __init__(self) -> None:
        self.config = object()
        self.language_model = self._Lang()

    class _Lang:
        config = object()

        def make_cache(self):
            return [ArraysCache(size=2), MiniMaxM3SparseCache()]


class _PlainVLM:
    """Minimal VLM double whose language_model uses standard KVCache layers."""

    def __init__(self) -> None:
        self.config = object()
        self.language_model = self._Lang()

    class _Lang:
        config = object()

        def make_cache(self):
            return [KVCache(), KVCache()]


@pytest.mark.parametrize("kv_quant", ["q8", "q4", "fp8"])
def test_mllm_scheduler_disables_kv_quant_for_sparse_indexer_model(
    kv_quant: str, caplog: pytest.LogCaptureFixture
) -> None:
    """MLLMScheduler must disable q4/q8 KV quant when make_cache() returns MiniMaxM3SparseCache."""
    config = MLLMSchedulerConfig(
        enable_prefix_cache=True,
        use_paged_cache=True,
        max_cache_blocks=16,
        use_memory_aware_cache=False,
        enable_disk_cache=False,
        enable_block_disk_cache=False,
        kv_cache_quantization=kv_quant,
        kv_cache_quantization_explicit=True,
        kv_cache_group_size=64,
    )

    with caplog.at_level(logging.WARNING, logger="vmlx_engine.mllm_scheduler"):
        scheduler = MLLMScheduler(_Qwen4StyleVLM(), processor=object(), config=config)

    assert scheduler.config.kv_cache_quantization == "none"
    assert scheduler._kv_cache_bits == 0
    assert _kv_cache_quantization_status(scheduler) == {"enabled": False}
    assert scheduler._uses_m3_msa_cache is True
    assert any("MiniMaxM3SparseCache" in rec.message for rec in caplog.records)


def test_mllm_scheduler_still_enables_kv_quant_for_plain_kv_model() -> None:
    """Plain KVCache VLMs must keep generic q8 prefix-cache quantization working."""
    config = MLLMSchedulerConfig(
        enable_prefix_cache=True,
        use_paged_cache=False,
        use_memory_aware_cache=False,
        enable_disk_cache=False,
        enable_block_disk_cache=False,
        kv_cache_quantization="q8",
        kv_cache_quantization_explicit=True,
        kv_cache_group_size=64,
    )

    scheduler = MLLMScheduler(_PlainVLM(), processor=object(), config=config)

    assert scheduler._uses_m3_msa_cache is False
    assert scheduler.config.kv_cache_quantization == "q8"
    assert scheduler._kv_cache_bits == 8
    assert _kv_cache_quantization_status(scheduler) == {
        "enabled": True,
        "mode": "live",
        "bits": 8,
        "group_size": 64,
    }


@pytest.mark.parametrize("bits", [8, 4])
def test_mllm_quantize_storage_preserves_sparse_cache_and_update_index(bits: int) -> None:
    """MLLMScheduler._quantize_cache_for_storage must not demote MiniMaxM3SparseCache."""
    scheduler = object.__new__(MLLMScheduler)
    scheduler._kv_cache_bits = bits
    scheduler._kv_cache_group_size = 64

    sparse = _populated_sparse_cache(seq=8, head_dim=64)
    plain = _populated_plain_kv(seq=8, head_dim=64)
    cache_list = CacheList(
        _populated_sparse_cache(seq=8, head_dim=64),
        _populated_plain_kv(seq=8, head_dim=64),
    )

    stored = scheduler._quantize_cache_for_storage([sparse, plain, cache_list])
    assert type(stored[0]) is MiniMaxM3SparseCache
    assert isinstance(stored[1], QuantizedKVCache)
    assert type(stored[2].caches[0]) is MiniMaxM3SparseCache
    assert isinstance(stored[2].caches[1], QuantizedKVCache)

    restored = _dequantize_cache(stored)
    assert restored is not None
    assert type(restored[0]) is MiniMaxM3SparseCache
    assert type(restored[2].caches[0]) is MiniMaxM3SparseCache

    next_k = mx.ones((1, 2, 2, 64), dtype=mx.float16)
    next_v = mx.ones((1, 2, 2, 64), dtype=mx.float16)
    next_idx = mx.ones((1, 1, 2, 11), dtype=mx.float32)
    restored[0].update_and_fetch(next_k, next_v)
    restored[2].caches[0].update_and_fetch(next_k, next_v)
    out = restored[0].update_index(next_idx)
    out_nested = restored[2].caches[0].update_index(next_idx)
    mx.eval(out, out_nested)
    assert out.shape == (1, 1, 10, 11)
    assert out_nested.shape == (1, 1, 10, 11)


@pytest.mark.parametrize("bits", [8, 4])
def test_text_scheduler_quantize_storage_preserves_sparse_cache_and_update_index(
    bits: int,
) -> None:
    """Scheduler._quantize_cache_for_storage must not demote MiniMaxM3SparseCache."""
    scheduler = object.__new__(Scheduler)
    scheduler._kv_cache_bits = bits
    scheduler._kv_cache_group_size = 64
    scheduler._model_type_for_runtime = "qwen4_exp"
    scheduler.block_aware_cache = object()  # keep MLX arrays rather than numpy
    scheduler._is_dsv4_cache_object = lambda _obj: False

    sparse = _populated_sparse_cache(seq=8, head_dim=64)
    plain = _populated_plain_kv(seq=8, head_dim=64)
    cache_list = CacheList(
        _populated_sparse_cache(seq=8, head_dim=64),
        _populated_plain_kv(seq=8, head_dim=64),
    )

    stored = scheduler._quantize_cache_for_storage([sparse, plain, cache_list])
    assert type(stored[0]) is MiniMaxM3SparseCache
    assert isinstance(stored[1], QuantizedKVCache)
    assert type(stored[2].caches[0]) is MiniMaxM3SparseCache
    assert isinstance(stored[2].caches[1], QuantizedKVCache)

    restored = scheduler._dequantize_cache_for_use(stored)
    assert restored is not None
    assert type(restored[0]) is MiniMaxM3SparseCache
    assert type(restored[2].caches[0]) is MiniMaxM3SparseCache

    next_k = mx.ones((1, 2, 2, 64), dtype=mx.float16)
    next_v = mx.ones((1, 2, 2, 64), dtype=mx.float16)
    next_idx = mx.ones((1, 1, 2, 11), dtype=mx.float32)
    restored[0].update_and_fetch(next_k, next_v)
    restored[2].caches[0].update_and_fetch(next_k, next_v)
    out = restored[0].update_index(next_idx)
    out_nested = restored[2].caches[0].update_index(next_idx)
    mx.eval(out, out_nested)
    assert out.shape == (1, 1, 10, 11)
    assert out_nested.shape == (1, 1, 10, 11)
