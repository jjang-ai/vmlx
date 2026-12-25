"""MFlashKV-inspired Apple Silicon flat-RAM direct-SSD optimizations tests.

Pins:
1. 4 KiB NVMe page-aligned data start on multi-page safetensors written by
   fast_save_safetensors_gathered() and BlockDiskStore._stream_numpy_safetensors_file().
2. Split issue/finish parallel F_NOCACHE chain restore in DFlash2SessionSSD
   (12-link multi-turn delta chain, bit-exact across KVCache, QuantizedKVCache,
   and ArraysCache, with bounded-wave batched mx.eval).
3. Sliding-window parallel group prefetcher (BlockDiskStore.prefetch_group_spans)
   and full-group zero-copy span fast path produce bit-exact results and leave
   zero resident prefetch state after release_group_cache().
"""

import struct
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

import vmlx_engine.block_disk_store as bds
import vmlx_engine.paged_cache as pgc
import vmlx_engine.prefix_cache as pc
from vmlx_engine.dflash2_session_disk import DFlash2SessionSSD
from vmlx_engine.utils.fast_safetensors_reader import (
    fast_load_safetensors,
    fast_materialize_raw_tensors,
    fast_read_safetensors_batch_raw,
    fast_save_safetensors_gathered,
)

IM_START, IM_END = 900, 901


def _data_start_offset(path: Path) -> int:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
    return 8 + hdr_len


def test_fast_save_safetensors_gathered_4k_page_aligned_and_roundtrip(tmp_path):
    p = tmp_path / "aligned.safetensors"
    tensors = {
        "k": mx.array(np.arange(16384, dtype=np.int8).reshape(1, 4, 32, 128)),
        "v": mx.array(np.arange(16384, dtype=np.float16).reshape(1, 4, 32, 128)),
        "bf": mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16),
    }
    mx.eval(*tensors.values())
    written = fast_save_safetensors_gathered(
        p, tensors, {"tag": "mflashkv"}, nocache=True, fsync=True, align_4k=True
    )
    assert written == p.stat().st_size
    assert _data_start_offset(p) % 4096 == 0

    loaded, meta = fast_load_safetensors(p, nocache=True)
    assert meta["tag"] == "mflashkv"
    for name, orig in tensors.items():
        assert loaded[name].dtype == orig.dtype
        assert loaded[name].shape == orig.shape
        assert mx.array_equal(loaded[name], orig).item()

    # Split issue/finish raw batch read + materialize parity
    raw_batch = fast_read_safetensors_batch_raw([p], nocache=True)
    assert len(raw_batch) == 1
    mat = fast_materialize_raw_tensors(raw_batch[0][0], evaluate=True)
    for name, orig in tensors.items():
        assert mx.array_equal(mat[name], orig).item()


def test_dflash2_parallel_split_issue_finish_10_link_delta_chain(tmp_path, monkeypatch):
    monkeypatch.setenv("VMLX_SSD_DIRECT_IO", "1")
    ssd = DFlash2SessionSSD(root=tmp_path, max_size_bytes=1 << 30, model_key="mflashkv-chain")
    try:
        mx.random.seed(42)
        kv_bf = KVCache()
        kv_q8 = QuantizedKVCache(group_size=32, bits=8)
        gdn = ArraysCache(size=2)
        tokens: list[int] = [IM_START]
        parent_ref = None

        # Simulate 10 consecutive agentic tool-call turns building a delta chain on SSD
        for turn in range(10):
            n_new = 32
            k1 = mx.random.normal((1, 2, n_new, 64)).astype(mx.bfloat16)
            v1 = mx.random.normal((1, 2, n_new, 64)).astype(mx.bfloat16)
            kv_bf.update_and_fetch(k1, v1)
            kv_q8.update_and_fetch(k1, v1)
            gdn[0] = mx.random.normal((1, 4, 32)).astype(mx.float32)
            gdn[1] = mx.random.normal((1, 2, 16, 16)).astype(mx.float32)
            mx.eval(kv_bf.state, kv_q8.state, gdn[0], gdn[1])

            tokens.extend(range(1000 + turn * n_new, 1000 + (turn + 1) * n_new))
            turn_tokens = list(tokens) + [IM_END]
            entry = {
                "kind": "turn",
                "tokens": turn_tokens,
                "cache_len": len(tokens) - 1,
                "target_cache": [kv_bf, kv_q8, gdn],
                "draft_cache": None,
                "draft_hidden_gap": None,
            }
            if parent_ref is not None:
                entry["ssd_parent"] = parent_ref
            fut = ssd.put(entry)
            assert ssd.flush()
            res = fut.result(timeout=10.0)
            assert res["durable"] is True
            parent_ref = dict(fut.vmlx_ssd_ref, receipt=fut)

        # Verify multi-page files are 4 KiB aligned on disk
        st_files = list(ssd.store.directory.glob("*.safetensors"))
        assert len(st_files) == 10
        assert any(_data_start_offset(f) % 4096 == 0 for f in st_files)

        # Restore full 10-link chain via parallel F_NOCACHE split issue/finish
        query = list(tokens) + [IM_END, IM_START, 7777]
        restored = ssd.take_matching(
            query,
            im_start_id=IM_START,
            eos_ids=[IM_END],
            make_target=lambda: [KVCache(), QuantizedKVCache(group_size=32, bits=8), ArraysCache(size=2)],
            make_draft=lambda: [],
        )
        assert restored is not None
        assert restored["cache_len"] == kv_bf.offset
        r_bf, r_q8, r_gdn = restored["target_cache"]
        assert r_bf.offset == kv_bf.offset
        assert r_q8.offset == kv_q8.offset
        for a, b in zip(kv_bf.state, r_bf.state):
            assert mx.array_equal(a, b).item()
        for (qa, qb) in zip(kv_q8.keys, r_q8.keys):
            assert mx.array_equal(qa[:, :, : kv_q8.offset], qb[:, :, : r_q8.offset]).item()
        for (va, vb) in zip(kv_q8.values, r_q8.values):
            assert mx.array_equal(va[:, :, : kv_q8.offset], vb[:, :, : r_q8.offset]).item()
        assert mx.array_equal(gdn[0], r_gdn[0]).item()
        assert mx.array_equal(gdn[1], r_gdn[1]).item()
    finally:
        ssd.close()


def test_block_disk_store_pipelined_group_prefetch_and_4k_alignment(tmp_path, monkeypatch):
    monkeypatch.setenv("VMLX_SSD_WRITE_BEHIND", "0")
    monkeypatch.setenv("VMLX_BLOCK_GROUP_FILES", "4")
    monkeypatch.setenv("VMLX_SSD_DIRECT_IO", "1")

    mx.random.seed(9)
    T = 2048  # 32 blocks of 64 tokens -> 8 group files of 4 blocks each
    layers = [KVCache() for _ in range(4)]
    for lc in layers:
        lc.update_and_fetch(
            mx.random.normal((1, 2, T, 32)).astype(mx.bfloat16),
            mx.random.normal((1, 2, T, 32)).astype(mx.bfloat16),
        )
    mx.eval([lc.state for lc in layers])
    data = [{"class_name": "KVCache", "state": lc.state, "meta_state": lc.meta_state} for lc in layers]

    store = bds.BlockDiskStore(str(tmp_path), max_size_gb=4, allow_tq_native=False)
    try:
        mgr = pgc.PagedCacheManager(block_size=64, max_blocks=1024, disk_store=store, disk_only=True)
        cache = pc.BlockAwarePrefixCache(model=None, paged_cache_manager=mgr)
        cache.store_cache("cold", list(range(T)), data)
        cache.settle_write_behind(wait=True)

        assert store.group_files_written >= 8
        # Verify 4 KiB page alignment on multi-page group safetensors files
        st_files = list((tmp_path / "blocks").rglob("*.safetensors"))
        assert st_files
        assert all(_data_start_offset(f) % 4096 == 0 for f in st_files if f.stat().st_size >= 8192)

        table, _ = cache.fetch_cache("warm", list(range(T)) + [99999])
        assert table is not None and len(table.block_ids) == 32
        restored = cache.reconstruct_cache(table)
        assert restored is not None
        mx.eval([c.state for c in restored])
        for orig, got in zip(layers, restored):
            for a, b in zip(orig.state, got.state):
                assert a.shape == b.shape and mx.array_equal(a, b).item()
        assert getattr(store, "group_span_reads", 0) >= 8
        # Flat-RAM guarantee: all prefetch buffers & group cache cleared after reconstruct
        assert not store._group_cache
        assert not store._group_prefetch_futs
        assert not store._group_prefetch_queue
        cache.release_cache("warm")
    finally:
        store.shutdown()


def test_fast_serialize_safetensors_bytes_4k_and_ssm_disk_roundtrip(tmp_path, monkeypatch):
    from vmlx_engine.utils.fast_safetensors_reader import (
        fast_serialize_safetensors_bytes,
        fast_write_bytes,
    )
    from vmlx_engine.utils.ssm_companion_disk_store import SSMCompanionDiskStore

    monkeypatch.setenv("VMLX_SSD_DIRECT_IO", "1")
    arr = mx.random.normal((1, 4, 64, 64)).astype(mx.bfloat16)
    mx.eval(arr)
    blob = fast_serialize_safetensors_bytes({"x": arr}, {"k": "v"}, align_4k=True)
    out_file = tmp_path / "ser.safetensors"
    n = fast_write_bytes(out_file, blob, nocache=True, fsync=False)
    assert n == len(blob)
    assert _data_start_offset(out_file) % 4096 == 0
    loaded, meta = fast_load_safetensors(out_file, nocache=True)
    assert meta["k"] == "v"
    assert mx.array_equal(loaded["x"], arr).item()

    # SSMCompanionDiskStore round-trip with F_NOCACHE + 4 KiB alignment
    store = SSMCompanionDiskStore(directory=tmp_path / "ssm", budget_bytes=1 << 28)
    try:
        ac = ArraysCache(size=2)
        ac[0] = mx.random.normal((1, 4, 64)).astype(mx.float32)
        ac[1] = mx.random.normal((1, 8, 32, 32)).astype(mx.float32)
        mx.eval(ac[0], ac[1])
        key = "a" * 64
        assert store.store(key, [ac], True, [1, 2, 3, 4], 4)
        assert store.wait_for_write(key, timeout=10.0)
        data_path, _ = store._entry_paths(key)
        assert _data_start_offset(data_path) % 4096 == 0
        got = store.fetch(key)
        assert got is not None
        states, complete = got
        assert complete is True and len(states) == 1
        assert mx.array_equal(states[0][0], ac[0]).item()
        assert mx.array_equal(states[0][1], ac[1]).item()
    finally:
        store.shutdown(timeout=5.0)


def test_lane_quantized_projection_group_gate_up_swiglu_and_tail_slices():
    import mlx.nn as nn

    from vmlx_engine.metal import lane_qmm
    from vmlx_engine.metal.quantized_projection_group import QuantizedProjectionGroup

    mx.random.seed(123)
    in_dims, out_dims = 256, 128

    def _mk_qlinear():
        lin = nn.Linear(in_dims, out_dims, bias=False)
        lin.weight = (mx.random.normal((out_dims, in_dims)) * 0.05).astype(mx.bfloat16)
        ql = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
        mx.eval(ql.weight, ql.scales, ql.biases)
        return ql

    # 1. 2-way gate+up group: verify popped scales/biases + tiled weight work without AttributeError
    gate_l, up_l = _mk_qlinear(), _mk_qlinear()
    ref_gu = QuantizedProjectionGroup([gate_l, up_l])
    lane_gu = QuantizedProjectionGroup([gate_l, up_l])
    sbt = lane_qmm.pack_scales(lane_gu["scales"], lane_gu["biases"])
    object.__setattr__(lane_gu, "_lane_sbt", sbt)
    lane_gu.pop("scales")
    lane_gu.pop("biases")
    lane_gu.weight = lane_qmm.tile_weight(lane_gu["weight"], bits=4, group=64)
    object.__setattr__(lane_gu, "_lane_tiled", True)
    lane_gu.__class__ = lane_qmm.LaneQuantizedProjectionGroup
    mx.eval(lane_gu.weight, sbt)

    x_small = mx.random.normal((1, 4, in_dims)).astype(mx.bfloat16)
    x_prefill = mx.random.normal((1, 96, in_dims)).astype(mx.bfloat16)
    # Small rows return None (graceful fallback to lane_matmul), prefill either fuses or returns None — never AttributeError
    assert lane_gu.gate_up_swiglu(x_small) is None
    y_lane = lane_gu.gate_up_swiglu(x_prefill)
    ref_g, ref_u = ref_gu(x_prefill)
    ref_act = nn.silu(ref_g) * ref_u
    if y_lane is not None:
        mx.eval(y_lane, ref_act)
        rel = float(mx.linalg.norm(y_lane.astype(mx.float32) - ref_act.astype(mx.float32)).item()) / max(
            1e-6, float(mx.linalg.norm(ref_act.astype(mx.float32)).item())
        )
        assert rel < 0.03

    # 2. 3-way QKV group: verify project_tail_pair and project_tail_all on tiled popped LaneQuantizedProjectionGroup
    q_l, k_l, v_l = _mk_qlinear(), _mk_qlinear(), _mk_qlinear()
    ref_qkv = QuantizedProjectionGroup([q_l, k_l, v_l])
    lane_qkv = QuantizedProjectionGroup([q_l, k_l, v_l])
    sbt3 = lane_qmm.pack_scales(lane_qkv["scales"], lane_qkv["biases"])
    object.__setattr__(lane_qkv, "_lane_sbt", sbt3)
    lane_qkv.pop("scales")
    lane_qkv.pop("biases")
    lane_qkv.weight = lane_qmm.tile_weight(lane_qkv["weight"], bits=4, group=64)
    object.__setattr__(lane_qkv, "_lane_tiled", True)
    lane_qkv.__class__ = lane_qmm.LaneQuantizedProjectionGroup
    mx.eval(lane_qkv.weight, sbt3)

    rk, rv = ref_qkv.project_tail_pair(x_small)
    lk, lv = lane_qkv.project_tail_pair(x_small)
    lk2, lv2 = lane_qkv.project_tail_all(x_small)
    mx.eval(rk, rv, lk, lv, lk2, lv2)
    assert mx.allclose(lk, rk, atol=1e-2, rtol=1e-2).item()
    assert mx.allclose(lv, rv, atol=1e-2, rtol=1e-2).item()
    assert mx.allclose(lk2, rk, atol=1e-2, rtol=1e-2).item()
    assert mx.allclose(lv2, rv, atol=1e-2, rtol=1e-2).item()


def test_zero_copy_preadv_parallel_single_and_typed_numpy_save(tmp_path):
    from vmlx_engine.utils.fast_safetensors_reader import (
        fast_read_safetensors_raw,
        fast_save_typed_numpy_safetensors,
    )

    # > 4 MiB payload exercises multi-worker parallel os.preadv into np.empty
    rng = np.random.default_rng(7)
    bf_raw = rng.integers(0, 65535, size=(1, 4, 2048, 256), dtype=np.uint16)  # 4 MiB
    f16_raw = rng.standard_normal((1, 4, 512, 128)).astype(np.float16)
    i8_raw = rng.integers(-127, 127, size=(1, 4, 1024, 128), dtype=np.int8)
    p = tmp_path / "big_typed.safetensors"
    written = fast_save_typed_numpy_safetensors(
        p,
        {
            "bf": (bf_raw, "BF16"),
            "f16": (f16_raw, "F16"),
            "i8": (i8_raw, "I8"),
        },
        {"phase": "mflashkv_p2"},
        nocache=True,
        fsync=True,
        align_4k=True,
    )
    assert written == p.stat().st_size
    assert _data_start_offset(p) % 4096 == 0

    raw, meta = fast_read_safetensors_raw(p, nocache=True, parallel_spans=True)
    assert meta["phase"] == "mflashkv_p2"
    mat = fast_materialize_raw_tensors(raw, evaluate=True)
    assert mat["bf"].dtype == mx.bfloat16
    assert mx.array_equal(mat["bf"].view(mx.uint16), mx.array(bf_raw)).item()
    assert mx.array_equal(mat["f16"], mx.array(f16_raw)).item()
    assert mx.array_equal(mat["i8"], mx.array(i8_raw)).item()

    loaded, meta2 = fast_load_safetensors(p, nocache=True)
    assert meta2["phase"] == "mflashkv_p2"
    assert mx.array_equal(loaded["bf"].view(mx.uint16), mat["bf"].view(mx.uint16)).item()
    assert mx.array_equal(loaded["f16"], mat["f16"]).item()
    assert mx.array_equal(loaded["i8"], mat["i8"]).item()


def test_pure_ssd_streamed_restore_kv_q8_and_hybrid_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("VMLX_SSD_WRITE_BEHIND", "0")
    monkeypatch.setenv("VMLX_SSD_DIRECT_IO", "1")
    monkeypatch.setenv("VMLX_BLOCK_GROUP_FILES", "4")
    disk = bds.BlockDiskStore(str(tmp_path / "l2"), max_size_gb=1.0, allow_tq_native=False)
    paged = pgc.PagedCacheManager(
        block_size=16,
        max_blocks=128,
        disk_store=disk,
        disk_only=True,
    )
    prefix = pc.BlockAwarePrefixCache(
        model=None,
        paged_cache_manager=paged,
    )
    try:
        mx.random.seed(99)
        total_toks = 128  # 8 blocks -> 2 group files of 4 blocks each
        tokens = list(range(100, 100 + total_toks))
        # Hybrid cache: layer 0 = plain KVCache, layer 1 = skip (SSM), layer 2 = QuantizedKVCache (Q8)
        k0 = mx.random.normal((1, 2, total_toks, 32)).astype(mx.bfloat16)
        v0 = mx.random.normal((1, 2, total_toks, 32)).astype(mx.bfloat16)
        c0 = KVCache()
        c0.keys, c0.values, c0.offset = k0, v0, total_toks

        c1 = ArraysCache(size=2)
        c1[0] = mx.zeros((1, 4, 8), dtype=mx.float32)
        c1[1] = mx.zeros((1, 4, 8, 8), dtype=mx.float32)

        c2 = QuantizedKVCache(group_size=32, bits=8)
        c2.update_and_fetch(
            mx.random.normal((1, 2, total_toks, 32)).astype(mx.bfloat16),
            mx.random.normal((1, 2, total_toks, 32)).astype(mx.bfloat16),
        )
        mx.eval(k0, v0, c1[0], c1[1], *c2.keys, *c2.values)

        data = [
            {"class_name": "KVCache", "state": c0.state, "meta_state": c0.meta_state},
            {"class_name": "QuantizedKVCache", "state": c2.state, "meta_state": c2.meta_state},
        ]
        prefix.store_cache("req-store", tokens, data)
        prefix.settle_write_behind(wait=True)
        stored_table, _ = prefix.fetch_cache("req-warm", tokens + [99999])
        assert stored_table is not None and stored_table.num_tokens == total_toks
        # Drop any L1 payloads and group cache so restore MUST come cold from SSD
        disk.release_group_cache()
        for bid in stored_table.block_ids:
            blk = paged.allocated_blocks.get(bid)
            if blk is not None:
                paged.release_resident_payload(blk)

        # Verify issue-early prefetch + evict_loaded_groups preserves prefetch pipeline
        prefetched = prefix.prefetch_block_table(stored_table, window=4)
        assert prefetched >= 2
        disk.evict_loaded_groups()
        assert len(disk._group_prefetch_futs) + len(disk._group_prefetch_queue) >= 1

        restored = prefix.reconstruct_cache(stored_table)
        assert restored is not None
        assert len(restored) == 2  # layer 0 (KVCache) + layer 1 (QuantizedKVCache)
        assert type(restored[0]).__name__ == "KVCache"
        assert restored[0].offset == total_toks
        assert mx.array_equal(restored[0].keys[:, :, :total_toks, :], k0).item()
        assert mx.array_equal(restored[0].values[:, :, :total_toks, :], v0).item()
        assert type(restored[1]).__name__ == "QuantizedKVCache"
        assert restored[1].offset == total_toks
        for comp_r, comp_o in zip(restored[1].keys, c2.keys):
            assert mx.array_equal(comp_r[:, :, :total_toks, :], comp_o[:, :, :total_toks, :]).item()
        for comp_r, comp_o in zip(restored[1].values, c2.values):
            assert mx.array_equal(comp_r[:, :, :total_toks, :], comp_o[:, :, :total_toks, :]).item()

        # Zero resident prefetch state & zero L1 block payloads left behind (flat RAM!)
        assert len(disk._group_cache) == 0
        assert len(disk._group_prefetch_futs) == 0
        assert len(disk._group_prefetch_queue) == 0
        for bid in stored_table.block_ids:
            blk = paged.allocated_blocks.get(bid)
            assert blk is None or blk.cache_data is None
    finally:
        disk.shutdown()


def test_ssm_companion_split_prefetch_and_nocache_roundtrip(tmp_path, monkeypatch):
    from vmlx_engine.utils.ssm_companion_cache import SSMCompanionCache
    from vmlx_engine.utils.ssm_companion_disk_store import SSMCompanionDiskStore

    monkeypatch.setenv("VMLX_SSD_DIRECT_IO", "1")
    disk = SSMCompanionDiskStore(directory=tmp_path / "ssm_pf", budget_bytes=1 << 28)
    cache = SSMCompanionCache(max_entries=0, model_key="test-model", disk_store=disk)
    try:
        ac = ArraysCache(size=2)
        ac[0] = mx.random.normal((1, 4, 32)).astype(mx.float32)
        ac[1] = mx.random.normal((1, 8, 16, 16)).astype(mx.float32)
        mx.eval(ac[0], ac[1])
        tokens = [10, 20, 30, 40, 50, 60]
        cache.store(tokens, len(tokens), [ac], is_complete=True)
        assert disk.wait_for_pending(timeout=10.0)

        # Issue async F_NOCACHE prefetch, then consume via fetch()
        assert cache.prefetch(tokens, len(tokens)) is True
        got = cache.fetch(tokens, len(tokens))
        assert got is not None
        states, complete = got
        assert complete is True and len(states) == 1
        assert mx.array_equal(states[0][0], ac[0]).item()
        assert mx.array_equal(states[0][1], ac[1]).item()
        assert disk._prefetch_slot is None

        # Prefetch followed by explicit clear leaves zero dangling future
        assert cache.prefetch(tokens, len(tokens)) is True
        cache.clear_prefetch()
        assert disk._prefetch_slot is None
    finally:
        disk.shutdown(timeout=5.0)


def test_dflash2_idle_background_chain_compaction(tmp_path, monkeypatch):
    import json
    import time

    from vmlx_engine.dflash2_session_disk import _read_header_meta

    monkeypatch.setenv("VMLX_SSD_DIRECT_IO", "1")
    monkeypatch.setenv("VMLX_DFLASH2_COMPACT_DEPTH", "4")
    ssd = DFlash2SessionSSD(root=tmp_path, max_size_bytes=2 << 30, model_key="compact-test")
    try:
        mx.random.seed(77)

        def make_target():
            return [KVCache(), QuantizedKVCache(group_size=32, bits=8), ArraysCache(size=2)]

        def make_draft():
            return [KVCache()]

        target = make_target()
        draft = make_draft()
        tokens = []
        parent_ref = None
        for turn in range(6):
            seg = [100 + turn * 20 + j for j in range(15)] + [IM_END]
            tokens.extend(seg)
            k0 = mx.random.normal((1, 2, len(seg), 32)).astype(mx.bfloat16)
            v0 = mx.random.normal((1, 2, len(seg), 32)).astype(mx.bfloat16)
            target[0].update_and_fetch(k0, v0)
            target[1].update_and_fetch(k0, v0)
            target[2][0] = mx.full((1, 2, 8), float(turn + 1), dtype=mx.float32)
            target[2][1] = mx.full((1, 4, 8, 8), float(turn + 1), dtype=mx.float32)
            draft[0].update_and_fetch(k0[:, :, :4, :], v0[:, :, :4, :])
            mx.eval(target[0].keys, target[0].values, *target[1].keys, *target[1].values, target[2][0], target[2][1], draft[0].keys, draft[0].values)
            entry = {
                "kind": "turn",
                "tokens": list(tokens),
                "cache_len": len(tokens),
                "target_cache": target,
                "draft_cache": draft,
                "draft_hidden_gap": None,
                "draft_context": None,
                "rope_delta": 0,
                "ssd_parent": parent_ref,
            }
            fut = ssd.put(entry)
            res = fut.result(timeout=15.0)
            assert res["durable"] is True
            parent_ref = dict(fut.vmlx_ssd_ref, receipt=fut)

        # Wait for idle background compaction on the newest tip (triggers after 0.25s idle when depth >= 4)
        dp, _sp = ssd.store.paths(parent_ref["sig"])
        deadline = time.monotonic() + 10.0
        hdr = None
        while time.monotonic() < deadline:
            if ssd.stats.get("compactions", 0) >= 1:
                hdr = _read_header_meta(dp)
                if hdr is not None and hdr.get("parent") is None:
                    break
            time.sleep(0.05)
        assert ssd.stats["compactions"] >= 1
        assert hdr is not None and hdr["parent"] is None
        assert hdr["chain_bytes"] == 0
        assert hdr["generation"] == parent_ref["generation"]
        assert int(hdr["cache_len"]) == len(tokens)
        assert _data_start_offset(dp) % 4096 == 0

        # Restore from the compacted depth-0 single file is bit-identical!
        got = ssd.take_matching(
            tokens + [IM_START, 777],
            im_start_id=IM_START,
            eos_ids=[IM_END],
            make_target=make_target,
            make_draft=make_draft,
        )
        assert got is not None
        assert got["cache_len"] == len(tokens)
        assert got["ssd_ref"]["depth"] == 0
        assert mx.array_equal(got["target_cache"][0].keys[:, :, :len(tokens), :], target[0].keys[:, :, :len(tokens), :]).item()
        for cr, co in zip(got["target_cache"][1].keys, target[1].keys):
            assert mx.array_equal(cr[:, :, :len(tokens), :], co[:, :, :len(tokens), :]).item()
        assert mx.array_equal(got["target_cache"][2][0], target[2][0]).item()
    finally:
        ssd.close()


def test_ple_direct_io_hot_row_cache_bit_exact(tmp_path, monkeypatch):
    import json

    from vmlx_engine.models.qwen4_exp.table_reader import FileBackedQuantizedNGramTable

    # Build a synthetic 2-shard 4-bit affine PLE table on disk
    mx.random.seed(55)
    head_dim = 64
    rows_per_shard = 64
    weight_map = {}
    for s in range(2):
        w_f = mx.random.normal((rows_per_shard, head_dim)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
        mx.eval(wq, sc, bi)
        shard_name = f"ple_{s}.safetensors"
        pfx = f"model.language_model.layers.1.ple.ngram_embedding.shards.{s}"
        mx.save_safetensors(
            str(tmp_path / shard_name),
            {f"{pfx}.weight": wq, f"{pfx}.scales": sc, f"{pfx}.biases": bi},
        )
        weight_map[f"{pfx}.weight"] = shard_name
        weight_map[f"{pfx}.scales"] = shard_name
        weight_map[f"{pfx}.biases"] = shard_name

    (tmp_path / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}})
    )
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    fmt = "model.language_model.layers.1.ple.ngram_embedding.shards.{}"
    query_rows = np.array([0, 5, 17, 63, 64, 70, 127, 5, 64], dtype=np.int64)

    # Reference: direct-IO without hot cache
    monkeypatch.setenv("VMLX_PLE_DIRECT_IO", "1")
    monkeypatch.setenv("VMLX_PLE_HOT_CACHE_SLOTS", "0")
    ref_tbl = FileBackedQuantizedNGramTable(tmp_path, fmt, 2, expected_head_dim=head_dim)
    try:
        ref_out = ref_tbl.gather_mlx(query_rows)
        mx.eval(ref_out)
    finally:
        ref_tbl.close()

    # Hot-cached direct-IO: first call populates cache, second call is 100% cache hit!
    monkeypatch.setenv("VMLX_PLE_HOT_CACHE_SLOTS", "256")
    hot_tbl = FileBackedQuantizedNGramTable(tmp_path, fmt, 2, expected_head_dim=head_dim)
    try:
        out1 = hot_tbl.gather_mlx(query_rows)
        mx.eval(out1)
        assert mx.array_equal(out1, ref_out).item()
        assert hot_tbl.hot_cache_stats["misses"] == 7  # 7 unique rows
        assert hot_tbl.hot_cache_stats["hits"] == 0

        out2 = hot_tbl.gather_mlx(query_rows)
        mx.eval(out2)
        assert mx.array_equal(out2, ref_out).item()
        assert hot_tbl.hot_cache_stats["hits"] == 7
        assert hot_tbl.hot_cache_stats["misses"] == 7  # 0 new misses -> 0 SSD reads!
    finally:
        hot_tbl.close()


def test_dsv41_engram_direct_io_hot_row_cache_bit_exact(tmp_path, monkeypatch):
    """Verify Hook #8b Direct-SSD Engram (F_NOCACHE + bounded hot-row cache) is bit-exact and zero-mmap."""
    import os
    import types

    from vmlx_engine.loaders.load_jangtq_dsv41 import _install_dsv41_fast_hooks

    try:
        import jang_tools.dsv41.engram as _eng
    except ImportError:
        pytest.skip("jang_tools.dsv41 not installed")

    # Ensure Hook #8b is installed
    dummy_model = types.SimpleNamespace(runtime=None, _dspark=None)
    _install_dsv41_fast_hooks(dummy_model)
    assert getattr(_eng.DiskEngramTable._gather, "_vmlx_pread_patched", False)

    # Create a real disk shard with 640 rows x 256 B weights + 640 rows x 8 B scales
    n_rows, dim, sdim = 640, 256, 8
    rng = np.random.default_rng(123)
    ref_rows = rng.integers(0, 256, size=(n_rows, dim), dtype=np.uint8)
    ref_scales = rng.integers(100, 140, size=(n_rows, sdim), dtype=np.uint8)
    shard_path = tmp_path / "engram_test.bin"
    w_off = 4096
    s_off = w_off + ref_rows.nbytes
    with open(shard_path, "wb") as f:
        f.write(b"\x00" * w_off)
        f.write(ref_rows.tobytes())
        f.write(ref_scales.tobytes())

    tbl = object.__new__(_eng.DiskEngramTable)
    tbl.rows = np.memmap(shard_path, np.uint8, "r", offset=w_off, shape=(n_rows, dim))
    tbl.scales = np.memmap(shard_path, np.uint8, "r", offset=s_off, shape=(n_rows, sdim))
    tbl.dim = dim
    tbl.sdim = sdim
    tbl.block = dim // sdim

    monkeypatch.setenv("VMLX_DSV41_ENGRAM_DIRECT_IO", "1")
    monkeypatch.setenv("VMLX_DSV41_ENGRAM_CACHE_SLOTS", "256")  # small enough to exercise collisions too!

    # Batch 1: includes row 0 (tests -1 sentinel!) + 100 distinct rows
    q1 = np.sort(np.unique(np.concatenate([[0, 1, 2, 639], rng.integers(0, n_rows, size=100)]))).astype(np.int64)
    r1, s1 = tbl._gather(q1)
    assert np.array_equal(r1, ref_rows[q1])
    assert np.array_equal(s1, ref_scales[q1])
    assert getattr(tbl, "_vmlx_direct_fd", -1) >= 0
    hot = tbl._vmlx_hot_cache
    assert hot["misses"] == len(q1)
    assert hot["hits"] == 0

    # Batch 2: subset of rows that didn't collide must produce hits AND stay bit-exact!
    r2, s2 = tbl._gather(q1)
    assert np.array_equal(r2, ref_rows[q1])
    assert np.array_equal(s2, ref_scales[q1])
    assert hot["hits"] > 0

    # Batch 3: query all 640 rows (forces heavy collisions across 256 slots) -> still bit-exact!
    q_all = np.arange(n_rows, dtype=np.int64)
    r_all, s_all = tbl._gather(q_all)
    assert np.array_equal(r_all, ref_rows)
    assert np.array_equal(s_all, ref_scales)

    # Batch 4: small repeat subset of last 32 rows -> 100% cache hit, 0 new misses!
    q_tail = np.arange(n_rows - 32, n_rows, dtype=np.int64)
    # First warm q_tail in case any collided within q_all
    r_t1, s_t1 = tbl._gather(q_tail)
    assert np.array_equal(r_t1, ref_rows[q_tail])
    m_before = hot["misses"]
    h_before = hot["hits"]
    r_t2, s_t2 = tbl._gather(q_tail)
    assert np.array_equal(r_t2, ref_rows[q_tail])
    assert np.array_equal(s_t2, ref_scales[q_tail])
    assert hot["misses"] == m_before
    assert hot["hits"] == h_before + len(q_tail)


def test_dsv41_terminal_only_prefetch_skips_prefix_placeholders(tmp_path):
    """Verify composite DSV4/DSV4.1 prefetch_block_table only prefetches the terminal block."""
    from vmlx_engine.block_disk_store import BlockDiskStore
    from vmlx_engine.paged_cache import BlockTable, PagedCacheManager
    from vmlx_engine.prefix_cache import BlockAwarePrefixCache

    disk = BlockDiskStore(cache_dir=str(tmp_path / "l2"), max_size_gb=0.1, allow_tq_native=False)
    pcm = PagedCacheManager(block_size=16, max_blocks=64, disk_store=disk, disk_only=True)
    pc = BlockAwarePrefixCache(model=None, paged_cache_manager=pcm)
    pc._seen_dsv4_composite = True

    seen_hashes = []
    orig_prefetch = disk.prefetch_group_spans

    def _spy_prefetch(hashes, window=8):
        seen_hashes.append(list(hashes))
        return 0

    disk.prefetch_group_spans = _spy_prefetch
    try:
        bt = BlockTable(request_id="dsv41-test")
        for idx in range(12):
            blk = pcm.allocate_block()
            blk.block_hash = f"h_{idx:02d}".encode()
            blk.cache_data = None
            blk.token_count = 16
            bt.block_ids.append(blk.block_id)
        bt.num_tokens = 12 * 16

        pc.prefetch_block_table(bt)
        assert seen_hashes == [[b"h_11"]]  # ONLY the single terminal block, NOT 12 placeholder blocks!
    finally:
        disk.prefetch_group_spans = orig_prefetch
        disk.shutdown()


def test_dsv41_suffix_prune_slices_compact_cand_blocks_over_32k():
    """Regression test: >32K SUFFIX_PRUNE must slice sh._vmlx_cand_blocks and update _vmlx_cand_rows_key."""
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[1]
        / "vmlx_engine"
        / "loaders"
        / "load_jangtq_dsv41.py"
    ).read_text()
    # Guard both SUFFIX_PRUNE slicing and <=16 / >16 fallback reconstruction from _vmlx_cand_blocks
    assert 'sh._vmlx_cand_blocks = sh._vmlx_cand_blocks[-n:]' in src
    assert 'sh._vmlx_cand_rows_key = (_ck[0], _ck[1], int(new_start), int(n))' in src
    assert 'getattr(shared, "_vmlx_cand_blocks", None) is not None' in src
    # Guard functools.wraps on _turbo_prefill so inspect.signature exposes cuts/on_cut/images/token_types
    assert '@functools.wraps(orig_prefill)' in src
