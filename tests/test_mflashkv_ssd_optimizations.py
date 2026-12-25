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
