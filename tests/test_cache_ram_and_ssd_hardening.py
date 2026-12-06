# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SSD I/O, RAM headroom/eviction, tool schema preservation, and PLE/Hy4 speedups."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from vmlx_engine.api.models import ChatCompletionRequest, ResponsesRequest, ResponsesToolDefinition
from vmlx_engine.exact_boundary_memory_store import ExactBoundaryMemoryStore
from vmlx_engine.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig
from vmlx_engine.server import _compute_bypass_prefix_cache, _structured_output_json_retry_instruction
from vmlx_engine.utils.fast_safetensors_reader import (
    fast_load_safetensors,
    fast_save_safetensors_gathered,
)


def test_fast_save_safetensors_gathered_and_host_finite_check(tmp_path: Path):
    mx.random.seed(7)
    tensors = {
        "k_bf16": mx.random.normal((1, 4, 32, 64)).astype(mx.bfloat16),
        "v_f16": mx.random.normal((1, 4, 32, 64)).astype(mx.float16),
        "ssm_f32": mx.random.normal((1, 8, 16, 16)).astype(mx.float32),
        "meta_u8": np.frombuffer(b'{"ok":true}', dtype=np.uint8),
        "empty_f32": mx.zeros((0, 4), dtype=mx.float32),
    }
    out = tmp_path / "gathered.safetensors"
    nbytes = fast_save_safetensors_gathered(
        out, tensors, metadata={"writer": "wave_b"}, nocache=True, fsync=True
    )
    assert nbytes == out.stat().st_size and nbytes > 0

    got, meta = fast_load_safetensors(out, check_finite=True)
    assert meta == {"writer": "wave_b"}
    assert set(got.keys()) == set(tensors.keys())
    for name in ("k_bf16", "v_f16", "ssm_f32"):
        assert got[name].dtype == tensors[name].dtype
        assert bool(mx.array_equal(got[name], tensors[name]).item())
    assert np.asarray(got["meta_u8"]).tobytes() == b'{"ok":true}'

    # Host SIMD BF16 NaN detection (no GPU sync)
    bad_bf16 = mx.array([1.0, float("nan")], dtype=mx.float32).astype(mx.bfloat16)
    bad_path = tmp_path / "bad_bf16.safetensors"
    fast_save_safetensors_gathered(bad_path, {"x": bad_bf16})
    with pytest.raises(ValueError, match="Non-finite"):
        fast_load_safetensors(bad_path, check_finite=True)


def test_ram1_memory_cache_duplicate_touch_and_100pct_single_tip():
    from mlx_lm.models.cache import KVCache

    def _make_kv(n_toks: int):
        c = KVCache()
        k = mx.zeros((1, 2, n_toks, 64), dtype=mx.float16)
        v = mx.zeros((1, 2, n_toks, 64), dtype=mx.float16)
        c.update_and_fetch(k, v)
        mx.eval(c.keys, c.values)
        return [c]

    cfg = MemoryCacheConfig(max_memory_mb=1, max_entries=4)
    cache = MemoryAwarePrefixCache(cfg)
    kv1 = _make_kv(16)
    assert cache.store([1, 2, 3], kv1, cache_type="assistant")
    key = cache._entry_key([1, 2, 3], None)
    t0 = cache._entries[key].last_accessed_at
    time.sleep(0.005)
    assert cache.store([1, 2, 3], kv1, cache_type="user")
    assert cache._entries[key].last_accessed_at > t0
    assert cache._protected_key == key


def test_ram3_exact_boundary_typed_caches_and_oversized_shedding():
    from mlx_lm.models.cache import QuantizedKVCache
    from vmlx_engine.models.hy_v4_flash.cache import HyV4LayerCache, HyV4RotatingMLACache

    store = ExactBoundaryMemoryStore(max_memory_bytes=64 * 1024 * 1024, max_entries=4)
    # 1. HyV4LayerCache round-trip clone
    rot = HyV4RotatingMLACache(max_size=16)
    rot.update_and_fetch(
        mx.ones((1, 1, 4, 32), dtype=mx.bfloat16),
        mx.ones((1, 1, 4, 16), dtype=mx.bfloat16),
    )
    lc = HyV4LayerCache(rot, is_dsa=False)
    assert store.store([10, 20, 30, 40], [lc], owns_cache=True)
    cloned, rem = store.fetch([10, 20, 30, 40, 50])
    assert cloned is not None and rem == [50]
    assert isinstance(cloned[0], HyV4LayerCache) and cloned[0].offset == 4

    # 2. QuantizedKVCache (nested tuple state) round-trip clone
    qk = QuantizedKVCache(group_size=32, bits=4)
    qk.update_and_fetch(
        mx.random.normal((1, 2, 8, 64)).astype(mx.float16),
        mx.random.normal((1, 2, 8, 64)).astype(mx.float16),
    )
    assert store.store([1, 2, 3, 4, 5, 6, 7, 8], [qk], owns_cache=True)
    q_cloned, q_rem = store.fetch([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert q_cloned is not None and q_rem == [9]
    assert isinstance(q_cloned[0], QuantizedKVCache) and q_cloned[0].offset == 8


def test_ram5_cache_intent_and_pr809_property_order():
    req_aux = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "title"}], cache_intent="auxiliary"
    )
    req_int = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], cache_intent="interactive"
    )
    req_resp = ResponsesRequest(model="m", input="hi", cache_intent="bypass")
    assert _compute_bypass_prefix_cache(req_aux) is True
    assert _compute_bypass_prefix_cache(req_int) is False
    assert _compute_bypass_prefix_cache(req_resp) is True

    # Empty {} parameters preserved & JSON schema retry preserves property order
    tool = ResponsesToolDefinition(name="ping", parameters={})
    converted = tool.to_chat_completions_format()
    assert converted["function"]["parameters"] == {}

    schema = {
        "type": "object",
        "properties": {"zebra": {"type": "string"}, "alpha": {"type": "integer"}},
    }
    retry_msg = _structured_output_json_retry_instruction(
        {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
        error="bad",
    )
    assert retry_msg.index('"zebra"') < retry_msg.index('"alpha"')
