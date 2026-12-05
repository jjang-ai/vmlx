# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the 4 Python cache-lifecycle parity fixes:

1. Constrained M1-M4 (16-32 GB) resident cache wipe replaced with real macOS
   TASK_VM_INFO.phys_footprint vs 0.90 * physicalMemory LRU trimming protecting
   the brand-new post-tool-call tip.
2. Early hybrid spill & zero-copy deferral stay enabled when Keep Cache in RAM
   = ON on hybrid / exact-boundary models (uses_paged_tier + GLM delta-mode +
   DFlash2 mid-prefill chunk spill).
3. Pure RAM-only mode (enable_disk_cache=False & enable_block_disk_cache=False,
   RAM cache explicitly ON) supports hybrid / rotating / ZAYA exact-boundary
   reuse via ExactBoundaryMemoryStore with zero SSD wear, while default loads
   keep RAM cache OFF.
4. Eliminated redundant end-of-tool-call full-KV GPU copy (Fp8KVCache zero-copy
   slice view in Scheduler._dsv41_generation_end_entry; owns_cache zero-copy
   handoff in glm_dflash2.PrefixStore.put and ExactBoundaryMemoryStore.store).
"""

from __future__ import annotations

import sys
import types
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache


def test_phys_footprint_macos_helper_and_overage_math():
    from vmlx_engine.utils.memory_limits import (
        compute_phys_footprint_pressure_overage_bytes,
        get_physical_memory_bytes,
        get_process_phys_footprint_bytes,
    )

    phys_mem = get_physical_memory_bytes()
    assert phys_mem is not None and phys_mem > 0
    if sys.platform == "darwin":
        fp = get_process_phys_footprint_bytes()
        assert fp is not None and fp > 0
        assert fp < phys_mem

    # Under 90% of 16 GiB (e.g. 14.0 GiB on a 16 GiB M1/M2 Mac): 0 overage!
    gb = 1024**3
    assert compute_phys_footprint_pressure_overage_bytes(int(14.0 * gb), 16 * gb, 0.90) == 0
    # At 15.0 GiB on 16 GiB (> 14.4 GiB = 0.90 * 16 GiB): ~0.6 GiB overage!
    over = compute_phys_footprint_pressure_overage_bytes(int(15.0 * gb), 16 * gb, 0.90)
    assert abs(over - int(0.6 * gb)) < 4096


def test_paged_cache_pressure_trims_oldest_lru_and_protects_newest_tip():
    from vmlx_engine.paged_cache import PagedCacheManager

    mgr = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        max_resident_bytes=10 * 1024 * 1024,
    )
    b1 = mgr.allocate_block()
    b2 = mgr.allocate_block()
    b3 = mgr.allocate_block()
    # Register content hashes & resident payloads with staggered timestamps
    for idx, (blk, ts) in enumerate([(b1, 100.0), (b2, 200.0), (b3, 300.0)], start=1):
        h = f"hash_{idx}".encode()
        blk.block_hash = h
        blk.cache_data = {"dummy": idx}
        blk.last_access = ts
        mgr.cached_block_hash_to_block.insert(h, blk)
        mgr._note_resident(blk, 2 * 1024 * 1024)
        mgr.free_block(blk.block_id)

    mgr.mark_protected_tip(b"hash_3")
    assert mgr._protected_tip_hash == b"hash_3"

    # Simulate extreme phys_footprint pressure (> resident_bytes) on a 16 GB Mac:
    # Old code wiped all 3 blocks to 0 bytes; new code trims b1 & b2 FIRST and
    # protects the brand-new post-tool-call tip b3!
    with patch(
        "vmlx_engine.utils.memory_limits.get_process_phys_footprint_bytes",
        return_value=int(15.5 * 1024**3),
    ), patch(
        "vmlx_engine.utils.memory_limits.get_physical_memory_bytes",
        return_value=16 * 1024**3,
    ):
        evicted = mgr.enforce_byte_budget()

    assert evicted == 2
    assert b1.cache_data is None
    assert b2.cache_data is None
    assert b3.cache_data == {"dummy": 3}
    assert mgr.resident_bytes == 2 * 1024 * 1024

    # Constrained 16 GB Mac where real phys_footprint is safe (12 GiB < 0.90*16 GiB):
    # Metal allocator bookkeeping must NOT wipe the resident tip!
    with patch(
        "vmlx_engine.utils.memory_limits.get_process_phys_footprint_bytes",
        return_value=int(12.0 * 1024**3),
    ), patch(
        "vmlx_engine.utils.memory_limits.get_physical_memory_bytes",
        return_value=16 * 1024**3,
    ), patch(
        "vmlx_engine.utils.memory_limits.get_effective_metal_working_set_bytes",
        return_value=(int(11.5 * 1024**3), int(11.2 * 1024**3)),
    ):
        assert mgr.enforce_byte_budget() == 0
    assert b3.cache_data == {"dummy": 3}


def test_exact_boundary_memory_store_hybrid_rotating_and_zaya_isolation():
    from vmlx_engine.exact_boundary_memory_store import ExactBoundaryMemoryStore

    # Build a mixed hybrid + rotating + ZAYA-style CacheList prompt cache
    kv = KVCache()
    kv.keys = mx.ones((1, 2, 4, 8), dtype=mx.float16)
    kv.values = mx.ones((1, 2, 4, 8), dtype=mx.float16) * 2
    kv.offset = 4

    ssm = ArraysCache(2)
    ssm.cache = [mx.ones((1, 3, 8), dtype=mx.float16), mx.ones((1, 2, 8, 8), dtype=mx.float32)]

    rot = RotatingKVCache(max_size=8)
    rot.keys = mx.ones((1, 2, 4, 8), dtype=mx.float16) * 3
    rot.values = mx.ones((1, 2, 4, 8), dtype=mx.float16) * 4
    rot.offset = 4

    cca = CacheList(KVCache(), ArraysCache(1))
    cca.caches[0].keys = mx.ones((1, 1, 4, 8), dtype=mx.float16) * 5
    cca.caches[0].values = mx.ones((1, 1, 4, 8), dtype=mx.float16) * 6
    cca.caches[0].offset = 4
    cca.caches[1].cache = [mx.ones((1, 2, 8), dtype=mx.float16) * 7]

    cache_obj = [kv, ssm, rot, cca]

    # Inject controllable phys_footprint to verify LRU pressure trim protects tip
    fp_box = [8 * 1024**3]
    store = ExactBoundaryMemoryStore(
        max_memory_bytes=64 * 1024 * 1024,
        phys_footprint_provider=lambda: fp_box[0],
        physical_memory_provider=lambda: 16 * 1024**3,
    )

    assert store.store([10, 20, 30, 40], cache_obj, owns_cache=True) is True
    # Zero-copy handoff when owns_cache=True
    assert store._entries[(10, 20, 30, 40)].cache is cache_obj

    # Exact-boundary prefix hit: incoming prompt extends [10, 20, 30, 40] -> remaining [50, 60]
    fetched, rem = store.fetch([10, 20, 30, 40, 50, 60])
    assert fetched is not None
    assert rem == [50, 60]
    assert fetched is not cache_obj
    # Mutating the fetched cache must NEVER contaminate the stored entry!
    fetched[0].offset = 99
    fetched[1].cache[0] = mx.zeros((1, 3, 8), dtype=mx.float16)
    assert store._entries[(10, 20, 30, 40)].cache[0].offset == 4
    assert float(mx.sum(store._entries[(10, 20, 30, 40)].cache[1].cache[0]).item()) == 24.0

    # Divergent prefix (shorter than stored boundary) must MISS (never truncate hybrid state!)
    missed, rem_miss = store.fetch([10, 20, 99, 40])
    assert missed is None
    assert rem_miss == [10, 20, 99, 40]

    # Add a brand-new post-tool-call tip under high phys_footprint (> 90% of 16 GiB):
    # oldest entry [10, 20, 30, 40] gets evicted, while newest tip survives!
    fp_box[0] = int(15.2 * 1024**3)
    kv2 = KVCache()
    kv2.keys = mx.ones((1, 2, 6, 8), dtype=mx.float16) * 9
    kv2.values = mx.ones((1, 2, 6, 8), dtype=mx.float16) * 9
    kv2.offset = 6
    assert store.store([10, 20, 30, 40, 50, 60], [kv2], owns_cache=True) is True
    assert (10, 20, 30, 40) not in store._entries
    assert (10, 20, 30, 40, 50, 60) in store._entries


def test_dflash2_early_chunk_spill_even_with_ram_cache_on(monkeypatch):
    from vmlx_engine import dflash2_runtime as dr

    monkeypatch.setenv("VMLX_SSD_ONLY_RAM_RELEASE", "0")  # Keep Cache in RAM = ON
    fake_ssd = MagicMock()
    fut = Future()
    fut.set_result({"durable": True})
    fake_ssd.put.return_value = fut

    old_ssd = dr._SESSION_SSD
    dr._SESSION_STORE.clear()
    dr._SESSION_SSD = fake_ssd
    try:
        chunk_entry = {"model_key": "m", "kind": "chunk", "tokens": [1, 2, 3], "cache_len": 3}
        dr._store_session(chunk_entry, ram_only=False)
        # Even with Keep Cache in RAM = ON, mid-prefill chunk views spill straight to SSD
        assert dr._SESSION_STORE.stats()["entries"] == 0
        assert fake_ssd.put.call_count == 1

        turn_entry = {"model_key": "m", "kind": "turn", "tokens": [1, 2, 3, 4], "cache_len": 4}
        dr._store_session(turn_entry, ram_only=False)
        # Finished turn tip stays hot in RAM when Keep Cache in RAM = ON
        assert dr._SESSION_STORE.stats()["entries"] == 1
    finally:
        dr._SESSION_SSD = old_ssd
        dr._SESSION_STORE.clear()


def test_glm_dflash2_delta_mode_and_owns_cache_zero_copy(monkeypatch):
    from vmlx_engine import glm_dflash2 as gd

    monkeypatch.setenv("VMLX_SSD_ONLY_RAM_RELEASE", "0")  # Keep Cache in RAM = ON
    fake_disk = MagicMock()
    fut = Future()
    fut.set_result({"durable": True})
    fake_disk.put.return_value = fut

    store = gd.PrefixStore(max_entries=4, disk=fake_disk)
    # Early delta spill stays enabled even when Keep Cache in RAM = ON!
    assert store._delta_mode() is True

    # owns_cache=True skips redundant _clone_caches(..., detach_mla=True) GPU full-KV copy
    dummy_layer = types.SimpleNamespace(state=[mx.zeros((1, 4))], meta_state=None)
    live_cache = [dummy_layer]
    with patch.object(gd, "_clone_caches", side_effect=AssertionError("must not copy when owns_cache=True")):
        store.put([1, 2, 3], live_cache, mx.zeros((1, 1, 4)), mx.zeros((1, 1, 4)), owns_cache=True)
    assert (1, 2, 3) in store.entries
    assert store.entries[(1, 2, 3)].cache is live_cache


def test_scheduler_generation_end_fp8_kv_zero_copy_view():
    from vmlx_engine.scheduler import Scheduler

    class Fp8KVCache:
        def __init__(self):
            self.keys = mx.ones((1, 2, 10, 8), dtype=mx.uint8)
            self.values = mx.ones((1, 2, 10, 8), dtype=mx.uint8)
            self.offset = 8
            self.step = 256
            self.extra_tag = "preserved"

        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not run on Fp8KVCache generation-end view")

    sched = object.__new__(Scheduler)
    sched._terminal_wait_ssd_generation_end_enabled = lambda: True

    req = types.SimpleNamespace(prompt_token_ids=[1, 2, 3, 4], output_token_ids=[5, 6, 7, 8])
    resp = types.SimpleNamespace(prompt_cache=[Fp8KVCache()])

    res = Scheduler._dsv41_generation_end_entry(sched, req, resp)
    assert res is not None
    key_toks, views = res
    assert key_toks == [1, 2, 3, 4, 5, 6, 7, 8]
    assert len(views) == 1
    assert isinstance(views[0], Fp8KVCache)
    assert views[0].offset == 8
    assert views[0].keys.shape == (1, 2, 8, 8)
    assert views[0].extra_tag == "preserved"


def test_scheduler_uses_paged_tier_property():
    from vmlx_engine.scheduler import Scheduler

    sched = object.__new__(Scheduler)
    sched.block_aware_cache = types.SimpleNamespace(paged_cache=types.SimpleNamespace(disk_only=False))
    sched._uses_glm5_next_cache = False
    sched._uses_ernie55_cache = False
    sched._uses_hy4_cache = False
    sched._uses_openpangu_cache = False
    sched._uses_dsv41_cache = False
    sched._uses_zaya_cache = False
    assert sched.uses_paged_tier is True

    # Exact-boundary / hybrid models that skip paged KV return False even if paged_cache exists
    sched._uses_ernie55_cache = True
    assert sched.uses_paged_tier is False

    # Disk-only block cache returns False
    sched._uses_ernie55_cache = False
    sched.block_aware_cache.paged_cache.disk_only = True
    assert sched.uses_paged_tier is False
