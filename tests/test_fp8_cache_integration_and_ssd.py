# SPDX-License-Identifier: Apache-2.0
"""End-to-end integration tests for Native FP8 KV Cache across continuous batching,
hybrid SSM, RotatingFp8KVCache, BlockDiskStore, cache_record_validator, DFlash2SessionSSD
delta chains, tool-call terminal-wait RAM bypass, and Panel<->CLI settings parity.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path

import mlx.core as mx

from vmlx_engine.cache.fp8_kv_cache import (
    BatchFp8KVCache,
    Fp8KVCache,
    RotatingFp8KVCache,
    install_fp8_sdpa_hook,
)
from vmlx_engine.metal.fp8_kv_attention import fp8_kv_dequantize


def _fill_fp8_cache(cache, seq_len: int, n_kv: int = 4, d: int = 128, seed: int = 0):
    mx.random.seed(seed)
    k = mx.random.normal((1, n_kv, seq_len, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, n_kv, seq_len, d)).astype(mx.bfloat16)
    cache.update_and_fetch(k, v)
    mx.eval(*cache.state)
    return k, v


def test_dflash2_session_ssd_fp8_and_rotating_fp8_delta_chain(tmp_path: Path):
    """DFlash2SessionSSD packs, chains, header-validates, and restores 4-array Fp8KVCache + RotatingFp8KVCache + SSM."""
    from mlx_lm.models.cache import ArraysCache
    from vmlx_engine.dflash2_session_disk import DFlash2SessionSSD

    # Ensure pread chain prewarm stays gated off by default (CODEX-SPEED-RULES).
    assert os.environ.get("VMLX_SSD_CHAIN_PREWARM") != "1"

    ssd = DFlash2SessionSSD(
        root=tmp_path / "dflash_ssd",
        max_size_bytes=512 * 1024 * 1024,
        model_key="fp8-delta-test",
    )
    try:
        def make_target():
            ssm = ArraysCache(size=1)
            return [Fp8KVCache(), RotatingFp8KVCache(max_size=32, keep=4), ssm]

        def make_draft():
            return [Fp8KVCache()]

        # Link 0 (root: 20 tokens)
        t0 = make_target()
        d0 = make_draft()
        _fill_fp8_cache(t0[0], 20, seed=1)
        _fill_fp8_cache(t0[1], 20, seed=2)
        t0[2].state = [mx.ones((1, 8, 16), dtype=mx.bfloat16)]
        _fill_fp8_cache(d0[0], 19, seed=3)
        toks0 = list(range(10, 30))
        rec0 = ssd.put({
            "tokens": toks0,
            "cache_len": 20,
            "kind": "turn",
            "rope_delta": None,
            "target_cache": t0,
            "draft_cache": d0,
            "draft_hidden_gap": mx.zeros((1, 1, 16), dtype=mx.bfloat16),
        })
        assert ssd.flush(10.0)
        assert rec0.result()["durable"] is True

        hit0 = ssd.take_matching(
            toks0 + [999], im_start_id=None, eos_ids=(),
            make_target=make_target, make_draft=make_draft, extra_cuts=[len(toks0)],
        )
        assert hit0 is not None
        assert hit0["cache_len"] == 20

        # Link 1 (delta: +12 tokens -> 32 tokens total)
        mx.random.seed(11)
        t0[0].update_and_fetch(
            mx.random.normal((1, 4, 12, 128)).astype(mx.bfloat16),
            mx.random.normal((1, 4, 12, 128)).astype(mx.bfloat16),
        )
        t0[1].update_and_fetch(
            mx.random.normal((1, 4, 12, 128)).astype(mx.bfloat16),
            mx.random.normal((1, 4, 12, 128)).astype(mx.bfloat16),
        )
        t0[2].state = [mx.ones((1, 8, 16), dtype=mx.bfloat16) * 2]
        d0[0].update_and_fetch(
            mx.random.normal((1, 4, 12, 128)).astype(mx.bfloat16),
            mx.random.normal((1, 4, 12, 128)).astype(mx.bfloat16),
        )
        mx.eval(*t0[0].state, *t0[1].state, *t0[2].state, *d0[0].state)
        toks1 = toks0 + list(range(100, 112))

        rec1 = ssd.put({
            "tokens": toks1,
            "cache_len": 32,
            "kind": "turn",
            "rope_delta": None,
            "target_cache": t0,
            "draft_cache": d0,
            "draft_hidden_gap": mx.zeros((1, 1, 16), dtype=mx.bfloat16),
            "ssd_parent": hit0["ssd_ref"],
        })
        assert ssd.flush(10.0)
        assert rec1.result()["durable"] is True

        # Restore 2-link delta chain!
        hit1 = ssd.take_matching(
            toks1 + [888, 889], im_start_id=None, eos_ids=(),
            make_target=make_target, make_draft=make_draft, extra_cuts=[len(toks1)],
        )
        assert hit1 is not None
        assert hit1["cache_len"] == 32
        rt_kv, rt_rot, rt_ssm = hit1["target_cache"]
        assert isinstance(rt_kv, Fp8KVCache) and rt_kv.offset == 32
        assert isinstance(rt_rot, RotatingFp8KVCache) and rt_rot.offset == 32 and rt_rot.stored_len == 32
        assert mx.array_equal(rt_kv.k_u8[..., :32, :], t0[0].k_u8[..., :32, :]).item()
        assert mx.array_equal(rt_kv.v_u8[..., :32, :], t0[0].v_u8[..., :32, :]).item()
        assert mx.allclose(rt_ssm.state[0], t0[2].state[0]).item()
    finally:
        ssd.close()


def test_hybrid_mamba_batch_merge_with_fp8_kv_cache():
    """mamba_cache patched _merge_caches promotes Fp8KVCache alongside ArraysCache."""
    from mlx_lm.models.cache import ArraysCache
    from vmlx_engine.utils.mamba_cache import ensure_mamba_support

    ensure_mamba_support()
    install_fp8_sdpa_hook()
    gen_module = importlib.import_module("mlx_lm.generate")

    c1_kv = Fp8KVCache()
    c2_kv = Fp8KVCache()
    _fill_fp8_cache(c1_kv, 10, seed=21)
    _fill_fp8_cache(c2_kv, 16, seed=22)

    s1 = ArraysCache(size=1)
    s1.state = [mx.ones((1, 4, 8), dtype=mx.bfloat16)]
    s2 = ArraysCache(size=1)
    s2.state = [mx.ones((1, 4, 8), dtype=mx.bfloat16) * 3]

    merged = gen_module._merge_caches([[c1_kv, s1], [c2_kv, s2]])
    assert isinstance(merged[0], BatchFp8KVCache)
    assert merged[0].left_padding.tolist() == [6, 0]

    extracted_0 = merged[0].extract(0)
    extracted_1 = merged[0].extract(1)
    assert extracted_0.offset == 10
    assert extracted_1.offset == 16
    assert mx.array_equal(extracted_0.k_u8[..., :10, :], c1_kv.k_u8[..., :10, :]).item()
    assert mx.array_equal(extracted_1.k_u8[..., :16, :], c2_kv.k_u8[..., :16, :]).item()

    # Single-sequence batch promotion via _make_cache
    class _DummyHybrid:
        def make_cache(self):
            return [Fp8KVCache(), ArraysCache(size=1)]

    single_promoted = gen_module._make_cache(_DummyHybrid(), [0])
    assert isinstance(single_promoted[0], BatchFp8KVCache)


def test_block_disk_store_and_validator_accept_fp8_kv(tmp_path: Path):
    """cache_record_validator and BlockDiskStore serialize/validate Fp8KVCache and RotatingFp8KVCache."""
    from vmlx_engine.block_disk_store import BlockDiskStore
    from vmlx_engine.cache_record_validator import validate_cache_record

    c_full = Fp8KVCache()
    c_rot = RotatingFp8KVCache(max_size=64, keep=4)
    _fill_fp8_cache(c_full, 16, seed=31)
    _fill_fp8_cache(c_rot, 16, seed=32)

    st_f = c_full.state
    st_r = c_rot.state
    block_data = [
        ("fp8_kv", (st_f[0], st_f[1]), (st_f[2], st_f[3]), c_full.meta_state),
        ("rotating_fp8_kv", (st_r[0], st_r[1]), (st_r[2], st_r[3]), c_rot.meta_state),
    ]
    ok, reason, _ = validate_cache_record(block_data, expected_num_layers=2)
    assert ok is True, reason

    store = BlockDiskStore(str(tmp_path / "blocks"), max_size_gb=0.5, expected_num_layers=2)
    try:
        blk_hash = hashlib.sha256(b"blk_fp8_001").digest()
        assert store.write_block_async(blk_hash, block_data, token_count=16) is True
        store.wait_for_blocks([blk_hash], timeout=10.0)
        loaded = store.read_block(blk_hash)
        assert loaded is not None
        assert loaded[0][0] == "fp8_kv"
        assert loaded[1][0] == "rotating_fp8_kv"
        k_deq = fp8_kv_dequantize(loaded[0][1][0], loaded[0][1][1], mx.bfloat16)
        k_orig = fp8_kv_dequantize(c_full.k_u8[..., :16, :], c_full.k_scales[..., :16], mx.bfloat16)
        assert mx.array_equal(k_deq, k_orig).item()
    finally:
        store.shutdown()


def test_glm_dflash2_ram_hit_marks_lookup_served_from_ram(tmp_path: Path, monkeypatch):
    """Tool-call continuation retained in RAM marks vmlx_lookup_served_from_ram=True while SSD flushes asynchronously."""
    from vmlx_engine.glm_dflash2 import PrefixDiskTier, PrefixStore
    from vmlx_engine.models.glm5_next.glm5_next import Glm5KDACache

    monkeypatch.setenv("VMLX_SSD_ONLY_RAM_RELEASE", "0")
    disk = PrefixDiskTier(tmp_path / "glm_ssd", 256 * 1024 * 1024, "glm-ram-test")
    try:
        store = PrefixStore(max_entries=2, max_bytes=128 * 1024 * 1024, disk=disk)
        kda = Glm5KDACache.from_state(
            [
                mx.zeros((1, 4, 8), dtype=mx.bfloat16),
                mx.zeros((1, 4, 8), dtype=mx.bfloat16),
                mx.zeros((1, 4, 8), dtype=mx.bfloat16),
                mx.zeros((1, 4, 8, 8), dtype=mx.float32),
            ],
            ("glm5_next_native_v1", "kda"),
        )
        hidden = mx.zeros((1, 4, 16), dtype=mx.bfloat16)
        logits = mx.zeros((1, 1, 32), dtype=mx.float32)
        mx.eval(*kda.state, hidden, logits)
        ids = [10, 20, 30, 40]
        store.put(ids, [kda], hidden, logits)
        assert store.last_persistence is not None
        assert getattr(store.last_persistence, "vmlx_lookup_served_from_ram", False) is True
        disk.flush()
    finally:
        disk.close()
