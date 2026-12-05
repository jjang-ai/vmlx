# SPDX-License-Identifier: Apache-2.0
"""Tests for FastGPUSampler, media URL security guards, disk-cache batched eviction, and streaming marker view."""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import pytest

from vmlx_engine.disk_cache import DiskCacheManager
from vmlx_engine.metal.fast_gpu_sampler import (
    fast_gpu_sample_top_k,
    supports_fast_gpu_sampler,
)
from vmlx_engine.reasoning.think_parser import delta_safe_reasoning_marker_view
from vmlx_engine.sampling import _compact_top_k_acceptance_logprobs, make_sampler
from vmlx_engine.utils.media_url_security import (
    reject_file_scheme,
    validate_remote_media_url,
)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_fast_gpu_sampler_exact_top1_and_filtering(dtype):
    # Construct logits where exact top-3 are known and all others are tiny.
    V = 65536
    logits = mx.full((2, V), -20.0, dtype=mx.float32)
    # Row 0: token 42000 dominates (>99.9%), token 17 is second.
    # Row 1: token 55555 has logit 10.0, token 123 has 9.0, token 7 has 1.0 (filtered by min_p=0.1).
    row0 = mx.zeros((V,), dtype=mx.float32) - 20.0
    row1 = mx.zeros((V,), dtype=mx.float32) - 20.0
    row0 = row0.at[42000].add(30.0).at[17].add(15.0)
    row1 = row1.at[55555].add(30.0).at[123].add(29.0).at[7].add(21.0)
    logits = mx.stack([row0, row1], axis=0).astype(dtype)
    mx.eval(logits)

    assert supports_fast_gpu_sampler(V, 20, dtype)

    # With top_p=0.5, row 0 must always select 42000; with min_p=0.1, row 1 can only select 55555 or 123 (never 7).
    seen_r0 = set()
    seen_r1 = set()
    for s in range(32):
        toks = fast_gpu_sample_top_k(
            logits,
            temp=1.0,
            top_k=20,
            top_p=0.95,
            min_p=0.1,
            seed_u32=mx.array([s + 1, s * 7 + 3], dtype=mx.uint32),
        )
        mx.eval(toks)
        assert toks.shape == (2,)
        seen_r0.add(int(toks[0].item()))
        seen_r1.add(int(toks[1].item()))
    assert seen_r0 == {42000}
    assert seen_r1 <= {55555, 123}
    assert 55555 in seen_r1 and 123 in seen_r1


def test_fast_gpu_sampler_matches_exact_categorical_distribution_248k():
    """Verify empirical distribution on Qwen4 V=248,320 matches exact full-vocab top_k+top_p probabilities."""
    V = 248320
    # 5 hot tokens with exact known logits, background at -30
    hot_ids = [11, 50001, 123456, 200000, 248319]
    hot_vals = [10.0, 9.6, 9.2, 8.5, 5.0]
    row = mx.full((V,), -30.0, dtype=mx.float32)
    for idx, val in zip(hot_ids, hot_vals):
        row = row.at[idx].add(val + 30.0)
    logits = row.reshape(1, V).astype(mx.bfloat16)
    mx.eval(logits)

    # Compute exact expected probabilities via _compact_top_k_acceptance_logprobs
    lp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
    exact_lp = _compact_top_k_acceptance_logprobs(lp, temp=0.8, top_p=0.92, top_k=20, min_p=0.05)
    exact_probs = mx.exp(exact_lp)[0]
    mx.eval(exact_probs)
    expected = {i: float(exact_probs[i].item()) for i in hot_ids}
    # Token 248319 (logit 5.0 vs max 10.0, exp(-5)=0.0067 < min_p=0.05) must be 0.0
    assert expected[248319] == 0.0

    # Sample 400 independent draws via make_sampler(seed=...) in one batched call
    batched = mx.broadcast_to(logits, (400, V))
    mx.eval(batched)
    out = fast_gpu_sample_top_k(
        batched,
        temp=0.8,
        top_k=20,
        top_p=0.92,
        min_p=0.05,
        seed_u32=mx.array([12345, 67890], dtype=mx.uint32),
    )
    mx.eval(out)
    counts = Counter(int(x) for x in out.tolist())
    assert 248319 not in counts
    for tid in hot_ids[:-1]:
        emp = counts[tid] / 400.0
        assert abs(emp - expected[tid]) < 0.08, f"tid={tid} emp={emp:.3f} exp={expected[tid]:.3f}"

    # Deterministic seeded make_sampler check
    s1 = make_sampler(temp=0.8, top_p=0.95, top_k=20, min_p=0.05, seed=99)
    s2 = make_sampler(temp=0.8, top_p=0.95, top_k=20, min_p=0.05, seed=99)
    seq1 = [int(s1(logits).item()) for _ in range(8)]
    seq2 = [int(s2(logits).item()) for _ in range(8)]
    assert seq1 == seq2


def test_media_url_security_blocks_file_and_ssrf(monkeypatch):
    monkeypatch.delenv("VMLX_ALLOW_PRIVATE_MEDIA_URLS", raising=False)
    with pytest.raises(ValueError, match="file://"):
        reject_file_scheme("file:///etc/passwd")
    for bad in (
        "file:///Users/eric/Desktop/secret.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/v1/models",
        "http://[::1]:8080/a.png",
        "http://localhost/img.png",
        "http://10.0.5.1/img.png",
        "http://192.168.1.1/img.png",
        "ftp://example.com/a.png",
    ):
        with pytest.raises(ValueError):
            validate_remote_media_url(bad)

    # Public URL passes validation
    assert validate_remote_media_url("https://example.com/img.png") == "https://example.com/img.png"

    # Explicit opt-in permits private URLs (but NEVER file://)
    monkeypatch.setenv("VMLX_ALLOW_PRIVATE_MEDIA_URLS", "1")
    assert validate_remote_media_url("http://127.0.0.1:8000/img.png") == "http://127.0.0.1:8000/img.png"
    with pytest.raises(ValueError, match="file://"):
        validate_remote_media_url("file:///etc/passwd")


def test_disk_cache_batched_eviction_and_active_chain_protection(tmp_path: Path):
    cache = DiskCacheManager(cache_dir=tmp_path, max_size_gb=0.0001)  # ~100 KiB limit
    try:
        conn = cache._pool.get()
        try:
            now = time.time()
            # Insert 45 fake entries (exceeds batch size 32) totaling ~225 KiB
            for i in range(45):
                h = f"hash_{i:03d}"
                fname = f"{h}.safetensors"
                (tmp_path / fname).write_bytes(b"x" * 5120)
                conn.execute(
                    "INSERT INTO cache_entries (token_hash, file_name, num_tokens, file_size, created_at, last_accessed, cache_type) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (h, fname, 10, 5120, now + i, now + i, "system"),
                )
            conn.commit()
        finally:
            cache._pool.put(conn)

        # Protect the very oldest hash (hash_000) as an active main-chat chain
        cache.protect_hash("hash_000")
        cache._evict_if_needed()

        assert cache._total_size() <= cache.max_size_bytes
        # Protected hash_000 must survive while unprotected hash_001..hash_024 were evicted!
        assert (tmp_path / "hash_000.safetensors").exists()
        assert not (tmp_path / "hash_001.safetensors").exists()
        cache.unprotect_hash("hash_000")
    finally:
        cache.shutdown()


def test_delta_safe_reasoning_marker_view_fast_path_and_splits():
    markers = ("<think>", "</think>", "<thinking>", "</thinking>")
    # Plain prose with no '<' emits immediately with zero holdback
    sp, sc, sd = delta_safe_reasoning_marker_view("Hello ", "Hello world!", markers)
    assert (sp, sc, sd) == ("Hello ", "Hello world!", "world!")
    # Partial marker at tail is held until resolved
    sp, sc, sd = delta_safe_reasoning_marker_view("Hello ", "Hello <thi", markers)
    assert sd == ""
    sp, sc, sd = delta_safe_reasoning_marker_view("Hello <thi", "Hello <this is fine", markers)
    assert sd == "<this is fine"
