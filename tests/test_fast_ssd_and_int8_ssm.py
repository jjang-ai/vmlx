"""Tests for Wave 5 single-pass contiguous safetensors reader, block-32 INT8 SSM compaction,
MiniMaxM3SparseCache delta chains, and default terminal-wait SSD caching."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache

from vmlx_engine.dflash2_session_disk import DFlash2SessionSSD
from vmlx_engine.glm_dflash2 import ssd_only_ram_release_enabled
from vmlx_engine.mllm_scheduler import _terminal_wait_ssd_cache_enabled
from vmlx_engine.models.minimax_m3.cache import MiniMaxM3SparseCache
from vmlx_engine.utils.fast_safetensors_reader import (
    can_compact_ssm_int8,
    dequantize_ssm_state_block32,
    fast_disk_read_enabled,
    fast_load_safetensors,
    quantize_ssm_state_block32,
)


def test_default_ssd_caching_policies(monkeypatch):
    monkeypatch.delenv("VMLX_TERMINAL_WAIT_SSD_CACHE", raising=False)
    monkeypatch.delenv("VMLINUX_TERMINAL_WAIT_SSD_CACHE", raising=False)
    monkeypatch.delenv("VMLX_SSD_ONLY_RAM_RELEASE", raising=False)
    monkeypatch.delenv("VMLX_DISK_CACHE_FAST_READ", raising=False)
    assert _terminal_wait_ssd_cache_enabled() is True
    assert ssd_only_ram_release_enabled() is True
    assert fast_disk_read_enabled() is True


def test_fast_load_safetensors_parity_and_fail_closed(tmp_path: Path):
    mx.random.seed(123)
    arrays = {
        "bf16": mx.random.normal((4, 64, 128)).astype(mx.bfloat16),
        "f16": mx.random.normal((2, 32, 64)).astype(mx.float16),
        "f32": mx.random.normal((1, 8, 128, 128)).astype(mx.float32),
        "i8": mx.array([-127, -1, 0, 1, 127], dtype=mx.int8),
        "u32": mx.array([1, 2, 3, 248046], dtype=mx.uint32),
        "bool": mx.array([True, False, True], dtype=mx.bool_),
    }
    mx.eval(*arrays.values())
    st_path = tmp_path / "sample.safetensors"
    mx.save_safetensors(str(st_path), arrays, {"vmlx_test": "ok"})

    got, meta = fast_load_safetensors(st_path, check_finite=True)
    ref, ref_meta = mx.load(str(st_path), return_metadata=True)
    assert meta == ref_meta
    assert set(got.keys()) == set(ref.keys())
    for k in ref:
        assert got[k].dtype == ref[k].dtype
        assert got[k].shape == ref[k].shape
        assert bool(mx.array_equal(got[k], ref[k]).item())

    # Fail-closed on corrupted out-of-bounds offset
    bad_path = tmp_path / "bad.safetensors"
    bad_hdr = json.dumps({"x": {"dtype": "F32", "shape": [10], "data_offsets": [0, 999999]}}).encode()
    bad_path.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 40)
    with pytest.raises(ValueError):
        fast_load_safetensors(bad_path)

    # Fail-closed on NaN when check_finite=True
    nan_path = tmp_path / "nan.safetensors"
    mx.save_safetensors(str(nan_path), {"bad": mx.array([1.0, float("nan")], dtype=mx.float32)})
    with pytest.raises(ValueError):
        fast_load_safetensors(nan_path, check_finite=True)


def test_block32_int8_ssm_compaction_ratio_and_accuracy():
    mx.random.seed(99)
    # Exact Qwen4 GDN recurrent state shape [1, 32, 128, 128]
    state = (mx.random.normal((1, 32, 128, 128)) * 0.25).astype(mx.float32)
    # Include an all-zero head to verify zero-block safety
    state = mx.concatenate([mx.zeros((1, 1, 128, 128), dtype=mx.float32), state[:, 1:]], axis=1)
    mx.eval(state)
    assert can_compact_ssm_int8(state)
    q, s = quantize_ssm_state_block32(state)
    restored = dequantize_ssm_state_block32(q, s)
    mx.eval(q, s, restored)

    ratio = state.nbytes / (q.nbytes + s.nbytes)
    assert abs(ratio - (4.0 / 1.0625)) < 0.01  # exact 3.76x (1 B int8 + 2/32 B fp16 scale)!
    assert bool(mx.all(mx.isfinite(restored)).item())
    assert float(mx.max(mx.abs(restored[:, 0])).item()) == 0.0
    rel_err = float(mx.max(mx.abs(restored - state)).item()) / float(mx.max(mx.abs(state)).item())
    assert rel_err < 0.01


@pytest.mark.parametrize("int8_ssm", ["0", "1"])
def test_dflash2_session_ssd_qwen4_delta_and_int8_roundtrip(tmp_path: Path, monkeypatch, int8_ssm: str):
    monkeypatch.setenv("VMLX_DISK_CACHE_INT8_SSM", int8_ssm)
    mx.random.seed(7)

    def make_qwen4_mini_cache():
        return [ArraysCache(size=2), MiniMaxM3SparseCache()]

    ssd = DFlash2SessionSSD(root=tmp_path, max_size_bytes=512 << 20, model_key="qwen4_test_v1")
    try:
        # Turn 1: 16 tokens
        c1 = make_qwen4_mini_cache()
        c1[0][0] = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
        c1[0][1] = mx.random.normal((1, 4, 128, 128)).astype(mx.float32)
        k1 = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
        v1 = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
        idx1 = mx.random.normal((1, 1, 16, 131)).astype(mx.float32)
        c1[1].update_and_fetch(k1, v1)
        c1[1].update_index(idx1)
        mx.eval(c1[0][0], c1[0][1], k1, v1, idx1)

        toks1 = list(range(100, 116)) + [248046]  # 17 tokens, cache_len = 16
        r1 = ssd.put({"kind": "turn", "tokens": toks1, "cache_len": 16, "target_cache": c1, "rope_delta": 0})
        res1 = r1.result(timeout=15)
        assert res1["durable"] is True

        # Turn 2: delta extending Turn 1 by 8 more tokens (total 24 cached rows)
        k2 = mx.random.normal((1, 2, 8, 64)).astype(mx.bfloat16)
        v2 = mx.random.normal((1, 2, 8, 64)).astype(mx.bfloat16)
        idx2 = mx.random.normal((1, 1, 8, 131)).astype(mx.float32)
        c1[1].update_and_fetch(k2, v2)
        c1[1].update_index(idx2)
        c1[0][1] = c1[0][1] * 0.9 + 0.01
        mx.eval(c1[0][1], k2, v2, idx2)

        toks2 = toks1 + list(range(200, 207)) + [248046]  # 25 tokens, cache_len = 24
        r2 = ssd.put({
            "kind": "turn",
            "tokens": toks2,
            "cache_len": 24,
            "target_cache": c1,
            "rope_delta": 0,
            "ssd_parent": dict(r1.vmlx_ssd_ref, receipt=r1),
        })
        res2 = r2.result(timeout=15)
        assert res2["durable"] is True
        assert ssd.stats["delta_writes"] == 1
    finally:
        ssd.close()

    # Simulated restart: fresh DFlash2SessionSSD instance with INT8 env OFF still restores INT8 snapshot!
    monkeypatch.setenv("VMLX_DISK_CACHE_INT8_SSM", "0")
    ssd2 = DFlash2SessionSSD(root=tmp_path, max_size_bytes=512 << 20, model_key="qwen4_test_v1")
    try:
        prompt = toks2 + [300, 301]
        hit = ssd2.take_matching(
            prompt,
            im_start_id=248045,
            eos_ids={248046},
            make_target=make_qwen4_mini_cache,
            make_draft=list,
        )
        assert hit is not None
        assert hit["cache_len"] == 24
        tc = hit["target_cache"]
        assert tc[1].offset == 24
        assert tc[1]._idx_offset == 24
        # Exact K/V/idx_keys bit-for-bit across delta chain!
        assert bool(mx.array_equal(tc[1].keys[:, :, :16, :], k1).item())
        assert bool(mx.array_equal(tc[1].keys[:, :, 16:24, :], k2).item())
        assert bool(mx.array_equal(tc[1].idx_keys[:, :, :16, :], idx1).item())
        assert bool(mx.array_equal(tc[1].idx_keys[:, :, 16:24, :], idx2).item())
        # Recurrent state matches exact (int8=0) or < 1% rel (int8=1)
        diff = float(mx.max(mx.abs(tc[0][1] - c1[0][1])).item())
        if int8_ssm == "0":
            assert diff == 0.0
        else:
            assert diff / float(mx.max(mx.abs(c1[0][1])).item()) < 0.01
    finally:
        ssd2.close()
