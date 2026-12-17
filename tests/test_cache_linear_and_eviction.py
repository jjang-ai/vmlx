# SPDX-License-Identifier: Apache-2.0
"""Regression tests for zero-preallocation, linear multi-turn RAM/SSD growth,
oldest-first eviction at cap across standard KV, hybrid SSM/Mamba, and
DeepSeek-V4.1 caches, plus gemma4_unified registration (vmlx #408)."""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache


def _make_kv_layer(seq_len: int, hidden: int = 32) -> KVCache:
    kv = KVCache()
    kv.keys = mx.ones((1, 2, seq_len, hidden), dtype=mx.float16)
    kv.values = mx.ones((1, 2, seq_len, hidden), dtype=mx.float16) * 2
    kv.offset = seq_len
    mx.eval(kv.keys, kv.values)
    return kv


def test_zero_preallocation_across_all_cache_tiers(tmp_path: Path):
    """RAM and SSD caches must start at 0 B with zero preallocated buffers."""
    from vmlx_engine.block_disk_store import BlockDiskStore
    from vmlx_engine.exact_boundary_memory_store import ExactBoundaryMemoryStore
    from vmlx_engine.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig
    from vmlx_engine.paged_cache import PagedCacheManager

    paged = PagedCacheManager(block_size=64, max_blocks=1024, max_resident_bytes=64 * 1024 * 1024)
    assert paged.resident_bytes == 0
    assert all(b.cache_data is None for b in paged.blocks)

    mem = MemoryAwarePrefixCache(
        model=object(),
        config=MemoryCacheConfig(max_memory_mb=64),
    )
    assert mem._current_memory == 0
    assert mem.get_stats()["entry_count"] == 0

    eb = ExactBoundaryMemoryStore(max_memory_bytes=64 * 1024 * 1024)
    assert eb.get_stats()["current_memory_bytes"] == 0
    assert eb.get_stats()["entries"] == 0

    ssd = BlockDiskStore(cache_dir=tmp_path / "ssd", max_size_gb=0.05)
    try:
        assert ssd._total_size() == 0
        assert ssd._count_entries() == 0
    finally:
        ssd.shutdown()


def test_paged_ram_evicts_oldest_when_single_chain_exceeds_cap():
    """Pass-2 eviction: a single growing conversation chain that exceeds
    max_resident_bytes must evict its OLDEST blocks first while keeping the
    brand-new post-tool-call tip hot in RAM and honoring the configured cap."""
    from vmlx_engine.paged_cache import PagedCacheManager

    mgr = PagedCacheManager(block_size=64, max_blocks=32, max_resident_bytes=3000)

    chain = []
    prev_hash = None
    for i in range(6):
        b = mgr.allocate_block()
        assert b is not None
        h = f"chain_block_{i}".encode()
        b.block_hash = h
        b.parent_hash = prev_hash
        b.cache_data = {"idx": i}
        b.last_access = float(100 + i * 10)
        mgr.cached_block_hash_to_block.insert(h, b)
        mgr._note_resident(b, 1000)
        mgr.free_block(b.block_id)
        chain.append(b)
        prev_hash = h

    mgr.mark_protected_tip(chain[-1].block_hash)
    evicted = mgr.enforce_byte_budget()

    assert evicted == 3
    assert mgr.resident_bytes == 3000
    for i in range(3):
        assert chain[i].cache_data is None, f"oldest block {i} should be evicted"
    for i in range(3, 6):
        assert chain[i].cache_data is not None, f"recent block {i} should stay hot"


def test_paged_ram_evicts_old_session_before_active_chain_then_oldest_active():
    """Multi-session cap enforcement: Pass 1 sheds old session blocks first,
    then Pass 2 sheds oldest blocks of the oversized active chain while
    protecting the newest tip."""
    from vmlx_engine.paged_cache import PagedCacheManager

    mgr = PagedCacheManager(block_size=64, max_blocks=32, max_resident_bytes=2000)

    a0, a1 = mgr.allocate_block(), mgr.allocate_block()
    for blk, h, ph, ts in [(a0, b"a0", None, 10.0), (a1, b"a1", b"a0", 20.0)]:
        blk.block_hash = h
        blk.parent_hash = ph
        blk.cache_data = {"s": h}
        blk.last_access = ts
        mgr.cached_block_hash_to_block.insert(h, blk)
        mgr._note_resident(blk, 1000)
        mgr.free_block(blk.block_id)

    b0, b1, b2 = mgr.allocate_block(), mgr.allocate_block(), mgr.allocate_block()
    for blk, h, ph, ts in [
        (b0, b"b0", None, 100.0),
        (b1, b"b1", b"b0", 110.0),
        (b2, b"b2", b"b1", 120.0),
    ]:
        blk.block_hash = h
        blk.parent_hash = ph
        blk.cache_data = {"s": h}
        blk.last_access = ts
        mgr.cached_block_hash_to_block.insert(h, blk)
        mgr._note_resident(blk, 1000)
        mgr.free_block(blk.block_id)

    mgr.mark_protected_tip(b"b2")
    evicted = mgr.enforce_byte_budget()

    assert evicted == 3
    assert mgr.resident_bytes == 2000
    assert a0.cache_data is None
    assert a1.cache_data is None
    assert b0.cache_data is None
    assert b1.cache_data is not None
    assert b2.cache_data is not None


def test_exact_boundary_ram_only_hybrid_ssm_linear_and_eviction():
    """Pure RAM-only mode (SSD OFF + RAM ON) for hybrid KV + SSM/Mamba models:
    grows dynamically from 0 B and evicts oldest entries first at cap."""
    from vmlx_engine.exact_boundary_memory_store import ExactBoundaryMemoryStore

    store = ExactBoundaryMemoryStore(max_memory_bytes=450 * 1024)
    assert store.get_stats()["current_memory_bytes"] == 0

    for turn in range(1, 6):
        kv = _make_kv_layer(256, hidden=64)
        ssm = ArraysCache(1)
        ssm[0] = mx.ones((1, 4, 64, 64), dtype=mx.float16) * turn
        mx.eval(ssm[0])
        toks = list(range(1, turn * 10 + 1))
        assert store.store(toks, [kv, ssm], owns_cache=True) is True
        stats = store.get_stats()
        assert stats["current_memory_bytes"] <= 450 * 1024

    final_stats = store.get_stats()
    assert final_stats["evictions"] >= 2
    hit_old, _ = store.fetch(list(range(1, 11)))
    assert hit_old is None
    hit_new, rem = store.fetch(list(range(1, 55)))
    assert hit_new is not None
    assert rem == [51, 52, 53, 54]


def test_ssd_block_disk_store_evicts_oldest_at_configured_cap(tmp_path: Path):
    """SSD L2 cache grows dynamically from 0 B and evicts oldest blocks first
    when reaching its configured cap, keeping newest blocks fast-readable."""
    from vmlx_engine.block_disk_store import BlockDiskStore

    # Tight 4 MB SSD cap; write ~7 MB across 7 distinct blocks (~1 MB each)
    cap_gb = 4.0 / 1024.0
    store = BlockDiskStore(cache_dir=tmp_path / "ssd_cap", max_size_gb=cap_gb)
    try:
        hashes = []
        for idx in range(7):
            h = f"blk_{idx:02d}".encode().ljust(32, b"x")
            hashes.append(h)
            # ~1 MB FP16 tensor pair per block (2 * 262144 * 2 B = 1.0 MB)
            k = mx.ones((1, 4, 512, 128), dtype=mx.float16) * (idx + 1)
            v = mx.ones((1, 4, 512, 128), dtype=mx.float16) * (idx + 1)
            mx.eval(k, v)
            assert store.write_block_async(h, [("kv", k, v)], token_count=512) is True
            assert h in store.wait_for_blocks([h], timeout=10.0)
            time.sleep(0.02)

        res = store.global_budget.enforce(force=True)
        assert res.compliant is True
        assert res.bytes_after <= store.max_size_bytes
        assert res.capacity_evicted_entries_total >= 3
        # Oldest block evicted, newest block still readable with exact values
        assert store.read_block(hashes[0]) is None
        newest = store.read_block(hashes[-1])
        assert newest is not None
        assert float(newest[0][1].astype(mx.float32).mean().item()) == pytest.approx(7.0)
    finally:
        store.shutdown()


def test_gemma4_unified_detection_and_mlx_lm_alias_issue_408(tmp_path: Path):
    """Regression test for vmlx #408:
    - Without mlx_vlm, gemma4_unified routes cleanly to text runtime
      (is_mllm_model == False) AND register_gemma4_unified_mlx_lm_alias
      exposes mlx_lm.models.gemma4_unified so mlx_lm.load succeeds.
    - With mlx_vlm present, gemma4_unified routes to VLM runtime (True)."""
    from vmlx_engine.api.utils import is_mllm_model
    from vmlx_engine.models.gemma4_unified_register import (
        register_gemma4_unified_mlx_lm_alias,
    )

    model_dir = tmp_path / "custom-folder-no-name-hint"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "vision_config": {"hidden_size": 768},
            "text_config": {"model_type": "gemma4_unified_text"},
        })
    )

    # 1. Without mlx_vlm: routes cleanly to text runtime (does not crash on missing mlx_vlm)
    with patch(
        "vmlx_engine.models.gemma4_unified_register.gemma4_unified_runtime_available",
        return_value=False,
    ):
        assert is_mllm_model(str(model_dir)) is False

    # 2. Alias registration exposes mlx_lm.models.gemma4_unified without ModuleNotFoundError
    sys.modules.pop("mlx_lm.models.gemma4_unified", None)
    assert register_gemma4_unified_mlx_lm_alias() is True
    mod = importlib.import_module("mlx_lm.models.gemma4_unified")
    assert hasattr(mod, "Model")
    assert hasattr(mod, "ModelArgs")

    # 3. With mlx_vlm runtime available: routes to VLM runtime
    with patch(
        "vmlx_engine.models.gemma4_unified_register.gemma4_unified_runtime_available",
        return_value=True,
    ):
        assert is_mllm_model(str(model_dir)) is True
