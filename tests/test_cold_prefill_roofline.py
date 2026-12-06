# SPDX-License-Identifier: Apache-2.0
"""Parity tests for fused QSA Lightning Indexer (NAX + Metal 3), warp-parallel
QSA radix top-K selector, and 33..255 / >128K sparse QSA prefill admission."""

from __future__ import annotations

import math
import numpy as np
import mlx.core as mx
import pytest

from vmlx_engine.metal.dsa_index_scores_mpp import qsa_index_scores_fused
from vmlx_engine.metal.qwen4_qsa_select import qwen4_qsa_select, qwen4_qsa_select_rows
from vmlx_engine.metal import qwen4_sparse_fused_prefill


def _gpu_available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("s_q,n_blk", [(33, 65), (64, 513), (256, 2048)])
def test_qsa_fused_indexer_parity(dtype, s_q, n_blk):
    mx.random.seed(101 + s_q)
    H, D = 4, 128
    scale = D ** -0.5
    q = (mx.random.normal((1, s_q, H, D)) * 0.5).astype(dtype)
    k = (mx.random.normal((1, n_blk, D)) * 0.5).astype(dtype)
    mx.eval(q, k)

    got = qsa_index_scores_fused(q, k, scale=scale)
    assert got is not None and got.shape == (1, s_q, n_blk) and got.dtype == mx.float32
    ref = mx.maximum(mx.einsum("bshd,bnd->bshn", q.astype(mx.float32), k.astype(mx.float32)), 0.0).sum(axis=2) * scale
    mx.eval(got, ref)

    tol = 5e-3 if dtype == mx.bfloat16 else 2e-3
    max_diff = float(mx.abs(got - ref).max())
    assert max_diff < tol, f"dtype={dtype} S={s_q} P={n_blk}: max_diff={max_diff}"


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
def test_qsa_radix_select_exact_ties_and_ncb():
    rng = np.random.default_rng(77)
    # Include exact ties, negatives, zeros, -inf, and NaN
    n = 4096
    k = 512
    arr = rng.normal(size=(1, 1, n)).astype(np.float32)
    arr[0, 0, 10:80] = 1.25  # heavy exact tie block
    arr[0, 0, 200] = -np.inf
    arr[0, 0, 201] = np.nan
    scores = mx.array(arr)
    got = qwen4_qsa_select(scores, k=k, enabled=True)
    assert got is not None
    mx.eval(got)
    got_ids = np.asarray(got[0, 0], dtype=np.int32)

    # Exact CPU reference: NaN treated as lowest, ties broken by ascending index, output chronological
    clean = np.where(np.isnan(arr[0, 0]), -np.inf, arr[0, 0])
    # Sort descending by value, ascending by index
    order = sorted(range(n), key=lambda i: (-float(clean[i]), i))
    ref_ids = np.array(sorted(order[:k]), dtype=np.int32)
    assert np.array_equal(got_ids, ref_ids)

    # Multi-row with causal ncb bound (including ncb < k and ncb > k)
    arr2 = rng.normal(size=(1, 6, 2048)).astype(np.float32)
    arr2[0, 3, 50:120] = 0.5
    ncb = mx.array([100, 512, 600, 1024, 1500, 2048], dtype=mx.int32)
    got2 = qwen4_qsa_select_rows(mx.array(arr2), ncb, k=k, enabled=True)
    assert got2 is not None
    mx.eval(got2)
    for r in range(6):
        bound = int(ncb[r].item())
        g_row = np.asarray(got2[0, r], dtype=np.int32)
        if bound <= k:
            assert np.array_equal(g_row, np.arange(k, dtype=np.int32))
        else:
            row_vals = arr2[0, r, :bound]
            ord_r = sorted(range(bound), key=lambda i: (-float(row_vals[i]), i))
            ref_r = np.array(sorted(ord_r[:k]), dtype=np.int32)
            assert np.array_equal(g_row, ref_r)


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
def test_qsa_sparse_prefill_dead_zone_s64():
    rows, total = 64, 4096
    offset = total - rows
    positions = mx.arange(offset, total)
    complete = (positions + 1) // 4
    ids = (mx.arange(512)[None] * complete[:, None] // 512).astype(mx.int32)
    valid = mx.ones(ids.shape, dtype=mx.bool_)
    q = (mx.random.normal((1, 24, rows, 256)) * 0.2).astype(mx.float16)
    k = (mx.random.normal((1, 2, total, 256)) * 0.2).astype(mx.float16)
    v = (mx.random.normal((1, 2, total, 256)) * 0.2).astype(mx.float16)
    mx.eval(q, k, v, ids, valid)

    assert qwen4_sparse_fused_prefill.supported(
        q, k, v, ids, valid, pos_start=offset, total_tokens=total, scale=0.0625
    )
    out = qwen4_sparse_fused_prefill.attention(
        q, k, v, ids, valid, pos_start=offset, total_tokens=total, scale=0.0625
    )
    mx.eval(out)
    assert out.shape == q.shape and bool(mx.all(mx.isfinite(out)))
