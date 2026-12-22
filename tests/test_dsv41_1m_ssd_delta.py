# SPDX-License-Identifier: Apache-2.0
"""Tests for 1M-context cache header/live validation and DeepSeek-V4.1 4K-delta SSD persistence."""

from __future__ import annotations

import json
import struct
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest


def _write_safetensors_header(path: Path, header: dict, total_data_size: int = 0) -> None:
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        if total_data_size > 0:
            f.write(b"\x00" * total_data_size)


def test_header_validator_accepts_1m_dsv41_prompt_cache_and_rejects_spoof(tmp_path):
    from vmlx_engine.cache_record_validator import (
        MAX_CACHE_OFFSET,
        validate_safetensors_header,
    )

    rows = 950_000
    hist_bytes = rows * 4
    pool_bytes = rows * 64 * 4  # (1, 950000, 64) uint32 = 243 MB
    p = tmp_path / "dsv41_950k_prompt.safetensors"
    _write_safetensors_header(
        p,
        {
            "__metadata__": {
                "2.0": "DeepseekV41Cache",
                "2.20": "DeepseekV41Cache",
            },
            "0.0": {
                "dtype": "I32",
                "shape": [rows],
                "data_offsets": [0, hist_bytes],
            },
            "20.1": {
                "dtype": "U32",
                "shape": [1, rows, 64],
                "data_offsets": [hist_bytes, hist_bytes + pool_bytes],
            },
        },
        total_data_size=hist_bytes + pool_bytes,
    )
    ok, reason = validate_safetensors_header(str(p))
    assert ok, reason

    # Over MAX_CACHE_OFFSET must still reject even for DeepseekV41Cache.
    p_over = tmp_path / "dsv41_over.safetensors"
    over_rows = MAX_CACHE_OFFSET + 1
    _write_safetensors_header(
        p_over,
        {
            "__metadata__": {"2.0": "DeepseekV41Cache"},
            "0.0": {
                "dtype": "I32",
                "shape": [over_rows],
                "data_offsets": [0, over_rows * 4],
            },
        },
        total_data_size=over_rows * 4,
    )
    ok, reason = validate_safetensors_header(str(p_over))
    assert not ok and "dim" in reason.lower()

    # Without DeepseekV41Cache metadata, "0.0" > 256K must still reject.
    p_spoof = tmp_path / "spoof_950k.safetensors"
    _write_safetensors_header(
        p_spoof,
        {
            "0.0": {
                "dtype": "I32",
                "shape": [rows],
                "data_offsets": [0, hist_bytes],
            },
        },
        total_data_size=hist_bytes,
    )
    ok, reason = validate_safetensors_header(str(p_spoof))
    assert not ok and "dim" in reason.lower()


def test_header_and_live_validator_accept_long_ctx_q8_and_m3_kv(tmp_path):
    from vmlx_engine.cache_record_validator import (
        validate_live_cache,
        validate_safetensors_header,
    )

    seq = 524_288
    # Header check for QuantizedKVCache at 524K tokens (axis -2 = seq).
    packed_bytes = 1 * 2 * seq * 32 * 4  # (1, 2, 524288, 32) U32 = 134 MB
    p = tmp_path / "q8_524k.safetensors"
    _write_safetensors_header(
        p,
        {
            "__metadata__": {"2.0": "QuantizedKVCache"},
            "0.0.0": {
                "dtype": "U32",
                "shape": [1, 2, seq, 32],
                "data_offsets": [0, packed_bytes],
            },
        },
        total_data_size=packed_bytes,
    )
    ok, reason = validate_safetensors_header(str(p))
    assert ok, reason

    # Non-sequence axis overflow must still fail.
    p_bad = tmp_path / "q8_bad_dim.safetensors"
    _write_safetensors_header(
        p_bad,
        {
            "__metadata__": {"2.0": "QuantizedKVCache"},
            "0.0.0": {
                "dtype": "U32",
                "shape": [1, seq, 8, 32],
                "data_offsets": [0, 1 * seq * 8 * 32 * 4],
            },
        },
        total_data_size=1 * seq * 8 * 32 * 4,
    )
    ok, reason = validate_safetensors_header(str(p_bad))
    assert not ok and "dim" in reason.lower()

    # Live check for consistent 524K Q8 tuple.
    stub = lambda shape, itemsize=2: types.SimpleNamespace(shape=shape, itemsize=itemsize)
    q_ok = (stub((1, 2, seq, 32), 4), stub((1, 2, seq, 2), 2), stub((1, 2, seq, 2), 2))
    layer = types.SimpleNamespace(
        keys=q_ok,
        values=q_ok,
        offset=seq,
        group_size=64,
        bits=8,
    )
    ok, reason, _ = validate_live_cache([layer], source="test:live-q8-524k")
    assert ok, reason


def _make_dsv41_cache(n_tok: int):
    from jang_tools.dsv4_1.mlx_model import DeepseekV41Cache, _SeqState

    seq = _SeqState()
    seq.pos = n_tok
    seq.history = np.arange(n_tok, dtype=np.int64) % 32768
    seq.dspark_tail = (
        mx.ones((1, 4, 16), dtype=mx.bfloat16) * mx.array(float(n_tok % 17), dtype=mx.bfloat16),
        max(0, n_tok - 4),
    )

    # 3 layers mimicking DSV4.1: layer 0 (window+hist+dsp), layer 1 (ratio=2 pools), layer 2 (ratio=1 pools)
    layers = []
    for idx, ratio in ((0, 0), (1, 2), (2, 1)):
        c = DeepseekV41Cache(seq=seq, idx=idx, ratio=ratio)
        c.window = (
            mx.arange(128 * 16, dtype=mx.float32).reshape(1, 128, 16).astype(mx.bfloat16)
            + mx.array(float(idx + (n_tok % 13)), dtype=mx.bfloat16)
        )
        if ratio > 0:
            rows = n_tok // ratio
            for q, d_packed, d_g in ((c.compress_kv, 8, 1), (c.index_k, 4, 1)):
                q.wq = mx.arange(rows * d_packed, dtype=mx.uint32).reshape(1, rows, d_packed) + idx
                q.scales = mx.ones((1, rows, d_g), dtype=mx.bfloat16) * mx.array(0.25, dtype=mx.bfloat16)
                q.biases = mx.ones((1, rows, d_g), dtype=mx.bfloat16) * mx.array(-0.5, dtype=mx.bfloat16)
                q.n = rows
                q.D = d_packed * 8
            if ratio == 2 and (n_tok % 2 == 1):
                c.pend_kv = mx.ones((1, 1, 16), dtype=mx.bfloat16)
                c.pend_score = mx.ones((1, 1, 1), dtype=mx.float32)
        layers.append(c)
    mx.eval(*[a for c in layers for a in c.state])
    return layers


def _assert_dsv41_equal(orig, restored):
    assert len(orig) == len(restored)
    for c0, c1 in zip(orig, restored):
        assert type(c1).__name__ == "DeepseekV41Cache"
        assert c0.offset == c1.offset
        assert c0._idx == c1._idx
        assert c0._ratio == c1._ratio
        assert mx.array_equal(c0.window, c1.window).item()
        for q0, q1 in ((c0.compress_kv, c1.compress_kv), (c0.index_k, c1.index_k)):
            assert q0.n == q1.n
            if q0.n > 0:
                assert mx.array_equal(q0.wq[:, : q0.n], q1.wq[:, : q1.n]).item()
                assert mx.array_equal(q0.scales[:, : q0.n], q1.scales[:, : q1.n]).item()
                assert mx.array_equal(q0.biases[:, : q0.n], q1.biases[:, : q1.n]).item()
        if c0.pend_kv is not None:
            assert mx.array_equal(c0.pend_kv, c1.pend_kv).item()
        if c0._idx == 0:
            assert np.array_equal(c0._seq.history, c1._seq.history)
            assert c0._seq.dspark_tail[1] == c1._seq.dspark_tail[1]
            assert mx.array_equal(c0._seq.dspark_tail[0], c1._seq.dspark_tail[0]).item()


@pytest.mark.parametrize("use_pool", [False, True])
def test_dsv41_delta_blocks_roundtrip_and_multiturn_reuse(tmp_path, use_pool):
    from vmlx_engine.disk_cache import DiskCacheManager

    cache_dir = tmp_path / "cache"
    pool_dir = tmp_path / "pool" if use_pool else None

    mgr = DiskCacheManager(
        str(cache_dir),
        max_size_gb=1.0,
        pool_root=str(pool_dir) if pool_dir else None,
        pool_max_size_gb=1.0 if pool_dir else 0.0,
        pool_model_key="dsv41-test",
        delta_block_size=256,
    )
    try:
        # Turn 1: 257 tokens -> 1 full block (256) + tail_len=1 (ratio=2 layer has 0 tail rows!)
        toks1 = list(range(100, 100 + 257))
        c1 = _make_dsv41_cache(257)
        assert mgr.store(toks1, c1)
        mgr._write_queue.join()
        assert mgr.delta_blocks_written == 1

        # Turn 2: 600 tokens extending Turn 1 -> 2 full blocks (reuses blk 0, writes ONLY blk 1!)
        toks2 = toks1 + list(range(5000, 5000 + (600 - 257)))
        c2 = _make_dsv41_cache(600)
        assert mgr.store(toks2, c2)
        mgr._write_queue.join()
        assert mgr.delta_blocks_written == 2
        assert mgr.delta_blocks_reused == 1

        # Turn 3: 700 tokens extending Turn 2 -> still 2 full blocks (writes 0 new blocks, reuses 2!)
        toks3 = toks2 + list(range(9000, 9000 + (700 - 600)))
        c3 = _make_dsv41_cache(700)
        assert mgr.store(toks3, c3)
        mgr._write_queue.join()
        assert mgr.delta_blocks_written == 2
        assert mgr.delta_blocks_reused == 3
    finally:
        mgr.shutdown()

    # Cold restart: new DiskCacheManager instance must restore all 3 turns bit-exactly from SSD!
    mgr2 = DiskCacheManager(
        str(cache_dir),
        max_size_gb=1.0,
        pool_root=str(pool_dir) if pool_dir else None,
        pool_max_size_gb=1.0 if pool_dir else 0.0,
        pool_model_key="dsv41-test",
        delta_block_size=256,
    )
    try:
        r1 = mgr2.fetch(toks1)
        assert r1 is not None
        _assert_dsv41_equal(c1, r1)

        r2 = mgr2.fetch(toks2)
        assert r2 is not None
        _assert_dsv41_equal(c2, r2)

        r3 = mgr2.fetch(toks3)
        assert r3 is not None
        _assert_dsv41_equal(c3, r3)
    finally:
        mgr2.shutdown()
