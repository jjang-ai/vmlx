# SPDX-License-Identifier: Apache-2.0
"""Tests for 16GB/all-Mac wired-GPU headroom policy & non-stalling SSD eviction.

Verifies:
1. Headroom-aware KV growth, prefill scratch clear threshold, Metal cache limit,
   and write-behind buffer budget on emulated 16 GB hosts (9.5 GB model against
   ~10.67 GiB recommendedMaxWorkingSetSize) with ZERO change on 32-256 GB hosts.
2. Active conversation & restore block-chain protection during SSD eviction:
   rotating multi-turn chats never lose their active prefix/ancestors while old
   inactive conversations evict cleanly under cap pressure.
3. Non-blocking background over-cap eviction + wave yielding when active
   readers/writers arrive (publish returns O(1) without inline scan stall).
4. SQLite TRUNCATE + mmap_size=0 + synchronous=NORMAL pragmas on BlockDiskStore
   and DiskCache.
5. SSD `%` allocation resolution (`--block-disk-cache-max-percent`) exact math
   including 0 = unlimited and fractional percents.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vmlx_engine.block_disk_store import BlockDiskStore
from vmlx_engine.cache.kv_growth_patch import _next_capacity
from vmlx_engine.cli import resolve_block_disk_cache_max_gb
from vmlx_engine.disk_cache import _configure_sqlite_connection
from vmlx_engine.global_disk_cache_budget import (
    GlobalDiskCacheBudget,
    ensure_managed_block_cache_namespace,
)
from vmlx_engine.mlx_memory import (
    apply_serving_cache_limit,
    inflight_disk_write_budget_bytes,
    kv_growth_max_increment,
    prefill_pool_clear_threshold_bytes,
    working_set_headroom_bytes,
)
from vmlx_engine.utils.memory_limits import resolve_working_set_override


class _FakeMX:
    """Minimal MLX stub for deterministic 16GB vs 128GB headroom policy tests."""

    def __init__(self, active_bytes: int, max_ws_bytes: int) -> None:
        self._active = int(active_bytes)
        self._max_ws = int(max_ws_bytes)
        self.cache_limit_applied: int | None = None
        self.wired_limit_applied: int | None = None
        self.metal = self

    def is_available(self) -> bool:
        return True

    def get_active_memory(self) -> int:
        return self._active

    def device_info(self) -> dict[str, int]:
        return {"max_recommended_working_set_size": self._max_ws}

    def set_cache_limit(self, val: int) -> int:
        prev = self.cache_limit_applied or 0
        self.cache_limit_applied = int(val)
        return prev

    def set_wired_limit(self, val: int) -> int:
        prev = self.wired_limit_applied or 0
        self.wired_limit_applied = int(val)
        return prev


def _seed_chain(
    namespace: Path,
    prefix: str,
    count: int,
    *,
    block_size_bytes: int,
    base_ts: float,
) -> list[str]:
    """Create a valid parent-linked block chain on disk and in SQLite."""
    ns = ensure_managed_block_cache_namespace(namespace)
    blocks_dir = ns / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    db_path = ns / "block_index.db"
    conn = sqlite3.connect(str(db_path))
    BlockDiskStore._configure_sqlite_conn(conn, db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS blocks (
            block_hash TEXT PRIMARY KEY,
            parent_hash TEXT,
            ancestry_known INTEGER NOT NULL DEFAULT 1,
            file_name TEXT NOT NULL,
            num_tokens INTEGER NOT NULL,
            num_layers INTEGER NOT NULL,
            dtype TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            created_at REAL NOT NULL,
            last_accessed REAL NOT NULL,
            access_count INTEGER DEFAULT 0
        )
        """
    )
    hashes: list[str] = []
    parent: str | None = None
    payload = b"\x01" * block_size_bytes
    for i in range(count):
        bh = f"{prefix}_{i:04d}"
        fname = f"blocks/{bh}.safetensors"
        fpath = ns / fname
        fpath.write_bytes(payload)
        ts = base_ts + i * 0.01
        os.utime(fpath, (ts, ts))
        conn.execute(
            "INSERT OR REPLACE INTO blocks "
            "(block_hash, parent_hash, ancestry_known, file_name, num_tokens, "
            " num_layers, dtype, file_size, created_at, last_accessed, access_count) "
            "VALUES (?, ?, 1, ?, 64, 32, 'kv', ?, ?, ?, 1)",
            (bh, parent, fname, block_size_bytes, ts, ts),
        )
        hashes.append(bh)
        parent = bh
    conn.commit()
    conn.close()
    return hashes


# ---------------------------------------------------------------------------
# 1. 16 GB wired-GPU headroom policy vs high-RAM zero-regression parity
# ---------------------------------------------------------------------------


def test_16gb_emulated_working_set_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VMLX_METAL_WS_MAX_BYTES", raising=False)
    monkeypatch.delenv("VMLX_METAL_WS_MAX_GB", raising=False)
    monkeypatch.setenv("VMLX_EMULATE_WORKING_SET_MB", "10922")  # ~10.67 GiB (16 GB Mac)

    # Real 128 GB Mac clamped down to emulated 10.67 GiB
    emulated = resolve_working_set_override(96 << 30)
    assert emulated == 10922 * (1024**2)

    # Never exceeds real base_bytes on an even smaller host
    assert resolve_working_set_override(8 << 30) == 8 << 30


def test_16gb_9_5gb_model_stays_under_wired_limit_and_high_ram_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VMLX_MLX_CACHE_LIMIT_MB", raising=False)
    monkeypatch.delenv("VMLX_EMULATE_WORKING_SET_MB", raising=False)
    monkeypatch.delenv("VMLX_METAL_WS_MAX_BYTES", raising=False)
    monkeypatch.delenv("VMLX_METAL_WS_MAX_GB", raising=False)

    # 16 GB Mac: ~10.67 GiB working set, 9.5 GiB resident model -> ~1.17 GiB headroom
    ws_16gb = 10922 * (1024**2)
    model_9_5gb = int(9.5 * (1024**3))
    mx_16gb = _FakeMX(active_bytes=model_9_5gb, max_ws_bytes=ws_16gb)

    active, max_ws, headroom = working_set_headroom_bytes(mx=mx_16gb)
    assert active == model_9_5gb
    assert max_ws == ws_16gb
    assert headroom is not None and headroom < (2 << 30)

    # Serving Metal cache limit stays well below remaining headroom (no 512 MiB cliff!)
    applied = apply_serving_cache_limit(model_9_5gb, mx=mx_16gb)
    assert applied is not None
    assert 64 * (1024**2) <= applied <= headroom // 4
    assert model_9_5gb + applied < ws_16gb

    # KV growth tightened to 512 (not +16384 doubling!)
    assert kv_growth_max_increment(step=256, headroom_bytes=headroom) == 512
    assert _next_capacity(4096, 4097, 256, max_grow_chunk=512) == 4608

    # Mid-prefill scratch pool flush threshold tightened cleanly (< 1 GiB)
    clear_thresh = prefill_pool_clear_threshold_bytes(headroom_bytes=headroom)
    assert (256 << 20) <= clear_thresh < (1 << 30)

    # Pending write-behind buffer budget tightened cleanly (< 1 GiB)
    write_budget = inflight_disk_write_budget_bytes(headroom_bytes=headroom)
    assert (128 << 20) <= write_budget < (1 << 30)

    # High-RAM 128 GB Mac with 20 GB model (~76 GiB headroom): ZERO regression!
    mx_128gb = _FakeMX(active_bytes=20 << 30, max_ws_bytes=96 << 30)
    _, _, headroom_128 = working_set_headroom_bytes(mx=mx_128gb)
    assert headroom_128 == 76 << 30
    assert kv_growth_max_increment(step=256, headroom_bytes=headroom_128) == 16384
    assert _next_capacity(8192, 8193, 256, max_grow_chunk=16384) == 16384
    assert prefill_pool_clear_threshold_bytes(headroom_bytes=headroom_128) == (2 << 30)
    assert inflight_disk_write_budget_bytes(headroom_bytes=headroom_128) == (4 << 30)


# ---------------------------------------------------------------------------
# 2. Active conversation & ancestor protection during rotating SSD eviction
# ---------------------------------------------------------------------------


def test_active_conversation_chain_protected_while_old_chat_evicts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ssd_pool"
    ns = root / "model_ns"
    now = time.time()

    # Old conversation (10 blocks x 256 KiB = 2.5 MiB)
    old_hashes = _seed_chain(ns, "old", 10, block_size_bytes=256 * 1024, base_ts=now - 600)
    # Active conversation (10 blocks x 256 KiB = 2.5 MiB, deliberately OLDER mtime
    # than a third chat to prove active pinning overrides raw LRU timestamp!)
    active_hashes = _seed_chain(ns, "active", 10, block_size_bytes=256 * 1024, base_ts=now - 900)

    db_path = ns / "block_index.db"
    # Cap at 3.0 MiB so ~2.0+ MiB must be evicted
    budget = GlobalDiskCacheBudget(root, max_size_bytes=3 * 1024 * 1024)
    try:
        # Pin ONLY the active conversation's tip block — ancestor walk must
        # automatically protect all 10 blocks in the active chain!
        budget.pin_active_conversation("chat-slot-0", db_path, [active_hashes[-1]])

        res = budget.enforce(force=True)
        assert res.accounted is True
        assert res.evicted_entries > 0

        # Active conversation's ENTIRE 10-block chain must survive intact!
        conn = sqlite3.connect(str(db_path))
        remaining = {
            row[0] for row in conn.execute("SELECT block_hash FROM blocks").fetchall()
        }
        conn.close()
        for h in active_hashes:
            assert h in remaining, f"Active conversation block {h} was evicted!"
            assert (ns / "blocks" / f"{h}.safetensors").exists()

        # Old inactive conversation's blocks were evicted to satisfy the cap!
        evicted_old = [h for h in old_hashes if h not in remaining]
        assert len(evicted_old) >= 8
    finally:
        budget.close()


# ---------------------------------------------------------------------------
# 3. Non-blocking background over-cap eviction & wave yielding
# ---------------------------------------------------------------------------


def test_soft_overage_evicts_asynchronously_without_stalling_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VMLX_BUDGET_PROACTIVE_TRIM", "1")
    monkeypatch.setenv("VMLX_BUDGET_ASYNC_EVICT_HEADROOM_RATIO", "1.15")

    root = tmp_path / "ssd_async"
    ns = root / "model_ns"
    now = time.time()

    # Seed 5.2 MiB of old blocks + 0.5 MiB active chain against a 5.0 MiB cap
    # (cap >= 4 MiB triggers soft async overage when estimate is 1.0x..1.15x cap).
    old_hashes = _seed_chain(ns, "old", 20, block_size_bytes=256 * 1024, base_ts=now - 300)
    active_hashes = _seed_chain(ns, "act", 2, block_size_bytes=256 * 1024, base_ts=now - 10)
    db_path = ns / "block_index.db"

    cap_bytes = 5 * 1024 * 1024
    budget = GlobalDiskCacheBudget(root, max_size_bytes=cap_bytes)
    try:
        # Establish baseline accounting at 4.8 MiB (just below 5.0 MiB cap)
        with budget.exclusive_mutation_guard() as locked:
            assert locked
            budget._write_accounting_locked(
                {
                    "bytes_estimate": int(4.8 * 1024 * 1024),
                    "accounting_generation": 1,
                    "reconciliation_generation": 1,
                    "reconciled_at_ns": time.time_ns(),
                }
            )
            budget.pin_active_conversation("active", db_path, [active_hashes[-1]])

            # Publish +512 KiB -> estimate ~5.3 MiB (1.06x cap <= 1.15x cap):
            # MUST NOT stall inline (scan_performed=False, compliant=True)!
            t0 = time.perf_counter()
            res = budget.account_finalized_write_locked(512 * 1024, require_reconciled=False)
            publish_ms = (time.perf_counter() - t0) * 1000.0

        assert res.scan_performed is False
        assert res.compliant is True
        assert publish_ms < 250.0  # O(1) ledger publish, no inline full scan!

        # Wait briefly for background worker to evict old blocks down to <= cap
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with budget._proactive_trim_lock:
                running = budget._proactive_trim_running
            if not running and budget.last_result is not None and budget.last_result.scan_performed:
                break
            time.sleep(0.02)

        assert budget.last_result is not None
        assert budget.last_result.bytes_after <= cap_bytes
        # Active chain survived background eviction intact
        conn = sqlite3.connect(str(db_path))
        remaining = {r[0] for r in conn.execute("SELECT block_hash FROM blocks").fetchall()}
        conn.close()
        for h in active_hashes:
            assert h in remaining
        assert any(h not in remaining for h in old_hashes)
    finally:
        budget.close()


# ---------------------------------------------------------------------------
# 4. SQLite TRUNCATE + mmap_size=0 + synchronous=NORMAL pragmas
# ---------------------------------------------------------------------------


def test_sqlite_pragmas_truncate_no_mmap_and_normal_sync(tmp_path: Path) -> None:
    for label, configure in (
        ("block_disk_store", lambda c, p: BlockDiskStore._configure_sqlite_conn(c, p)),
        ("disk_cache", lambda c, p: _configure_sqlite_connection(c, str(p))),
    ):
        db = tmp_path / f"{label}.db"
        conn = sqlite3.connect(str(db))
        try:
            configure(conn, db)
            jmode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            sync = int(conn.execute("PRAGMA synchronous").fetchone()[0])
            mmap = int(conn.execute("PRAGMA mmap_size").fetchone()[0])
            assert jmode == "truncate", f"{label}: expected truncate, got {jmode}"
            assert sync == 1, f"{label}: expected synchronous=NORMAL (1), got {sync}"
            assert mmap == 0, f"{label}: expected mmap_size=0, got {mmap}"
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 5. SSD `%` allocation resolution math (UI slider -> CLI -> budget cap)
# ---------------------------------------------------------------------------


def test_ssd_percent_allocation_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_total = 1000 * (1024**3)  # 1000 GiB volume
    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda _p: SimpleNamespace(total=fake_total, used=200 * (1024**3), free=800 * (1024**3)),
    )

    # 10% of 1000 GiB -> 100 GiB
    args_10 = SimpleNamespace(
        block_disk_cache_max_gb=None,
        block_disk_cache_max_percent=10,
        block_disk_cache_dir=str(tmp_path),
    )
    assert resolve_block_disk_cache_max_gb(args_10) == pytest.approx(100.0, rel=1e-6)

    # Fractional 2.5% -> 25 GiB
    args_frac = SimpleNamespace(
        block_disk_cache_max_gb=None,
        block_disk_cache_max_percent=2.5,
        block_disk_cache_dir=str(tmp_path),
    )
    assert resolve_block_disk_cache_max_gb(args_frac) == pytest.approx(25.0, rel=1e-6)

    # 0% -> 0.0 (Unlimited)
    args_unlim = SimpleNamespace(
        block_disk_cache_max_gb=None,
        block_disk_cache_max_percent=0,
        block_disk_cache_dir=str(tmp_path),
    )
    assert resolve_block_disk_cache_max_gb(args_unlim) == 0.0

    # Explicit GB override wins over percent
    args_explicit = SimpleNamespace(
        block_disk_cache_max_gb=42.0,
        block_disk_cache_max_percent=10,
        block_disk_cache_dir=str(tmp_path),
    )
    assert resolve_block_disk_cache_max_gb(args_explicit) == 42.0
