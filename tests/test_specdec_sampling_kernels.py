# SPDX-License-Identifier: Apache-2.0
"""Parity and timing tests for native-dtype dflash2_topk (K<=64), fused dflash2_topk_lse,
sparse top-K sampled tree/chain SpecInfer verification, GPU draft-subset penalties,
and _TreeWidthChooser stale-tree decay & counterfactual recovery."""

from __future__ import annotations

import time
import mlx.core as mx
import pytest

from vmlx_engine.metal.dflash2_gpu_accept import (
    sample_sparse_topk_token,
    sparse_topk_target_probs,
    verify_chain_sampled_with_draft_probs_sparse_fast,
    verify_tree_sampled_topk_fast,
)
from vmlx_engine.metal.dflash2_penalties import (
    GPUHistoryTracker,
    apply_metal_draft_subset_penalties,
)
from vmlx_engine.models.inkling2.dflash2_kernels import dflash2_topk, dflash2_topk_lse
from vmlx_engine.qwen4_dflash2 import _TreeWidthChooser


def _gpu_available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("k", [1, 16, 20, 32, 64])
def test_dflash2_topk_and_lse_exact_parity(dtype, k):
    mx.random.seed(123 + k)
    P, V = 4, 65536
    logits = (mx.random.normal((1, P, V)) * 2.0).astype(dtype)
    mx.eval(logits)

    tk = dflash2_topk(logits, k)
    assert tk is not None
    vals, ids = tk
    mx.eval(vals, ids)

    # Exact reference in FP32
    ref_f32 = logits[0].astype(mx.float32)
    ref_order = mx.argsort(-ref_f32, axis=-1)[:, :k]
    ref_vals = mx.take_along_axis(ref_f32, ref_order, axis=-1)
    mx.eval(ref_order, ref_vals)

    assert float(mx.abs(vals[0] - ref_vals).max()) < 1e-5
    # Verify exact sorted order & values match for every extracted index
    gathered = mx.take_along_axis(ref_f32, ids[0], axis=-1)
    mx.eval(gathered)
    assert float(mx.abs(gathered - ref_vals).max()) < 1e-5

    # Fused Top-K + full-vocab safe logSumExp
    inv_t = 1.0 / 0.7
    res = dflash2_topk_lse(logits, k, inv_t)
    assert res is not None
    lse_ids, lse_lps = res
    mx.eval(lse_ids, lse_lps)
    scaled_ref = ref_f32 * inv_t
    ref_lse = mx.logsumexp(scaled_ref, axis=-1, keepdims=True)
    ref_top_lps = mx.take_along_axis(scaled_ref, lse_ids, axis=-1) - ref_lse
    mx.eval(ref_top_lps)
    assert float(mx.abs(lse_lps - ref_top_lps).max()) < 2e-4


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
def test_sparse_topk_target_probs_matches_reference_distribution():
    import dflash.model_mlx as runtime

    mx.random.seed(55)
    S, V = 16, 248320
    logits = (mx.random.normal((1, S, V)) * 2.5).astype(mx.float16)
    mx.eval(logits)

    for top_p, min_p in ((1.0, 0.0), (0.95, 0.0), (0.9, 0.05)):
        sp = sparse_topk_target_probs(logits, temperature=0.7, top_p=top_p, top_k=20, min_p=min_p)
        assert sp is not None
        ids, probs = sp
        mx.eval(ids, probs)

        # Reference dense distribution
        ref = runtime._sampling_probs(logits, 0.7, top_p=top_p, top_k=20)[0]
        if min_p > 0.0:
            th = min_p * mx.max(ref, axis=-1, keepdims=True)
            ref = mx.where(ref >= th, ref, 0.0)
            ref = ref / mx.sum(ref, axis=-1, keepdims=True)
        # Scatter sparse onto dense and compare
        dense_sp = mx.put_along_axis(mx.zeros_like(ref), ids, probs, axis=-1)
        mx.eval(ref, dense_sp)
        max_diff = float(mx.abs(dense_sp - ref).max())
        assert max_diff < 1e-4, f"top_p={top_p} min_p={min_p} max_diff={max_diff}"

    # Verify tree and chain acceptance + single-token sample run cleanly
    tree_tokens = [10] + [int(ids[0, 0].item()), int(ids[0, 1].item()), int(ids[1, 0].item())]
    tree_parents = [-1, 0, 0, 1]
    path, emitted = verify_tree_sampled_topk_fast(tree_tokens, tree_parents, ids[:4], probs[:4])
    assert len(path) >= 1 and len(emitted) == len(path)

    acc, bonus = verify_chain_sampled_with_draft_probs_sparse_fast(
        [int(ids[0, 0].item()), int(ids[1, 0].item())], ids[:3], probs[:3], probs[:2], ids[:2]
    )
    assert 0 <= acc <= 2 and 0 <= bonus < V

    tok = sample_sparse_topk_token(logits[:, :1, :], 0.7, top_p=0.95, top_k=20)
    assert tok is not None and tok.shape == (1, 1)


@pytest.mark.skipif(not _gpu_available(), reason="Apple Metal GPU required")
def test_draft_subset_penalties_exact_parity():
    V = 1000
    prefix, suffix = 400, 700
    gap = suffix - prefix
    C = prefix + (V - suffix)
    logits = mx.linspace(-2.0, 2.0, 2 * C, dtype=mx.float32).reshape(1, 2, C)
    history = [5, 5, 10, 705, 850]  # 705 -> col 405, 850 -> col 550
    tracker = GPUHistoryTracker(V, repetition_window=3)
    out = apply_metal_draft_subset_penalties(
        logits, tracker, history, prefix=prefix, gap=gap,
        presence_penalty=0.5, frequency_penalty=0.25, repetition_penalty=1.2,
    )
    assert out is not None
    mx.eval(logits, out)
    # Token 5 (col 5): count=2, not in last 3 ([10, 705, 850]) -> val - 0.5 - 0.5
    v5 = float(logits[0, 0, 5].item())
    assert abs(float(out[0, 0, 5].item()) - (v5 - 1.0)) < 1e-4
    # Token 705 (col 405): count=1, in last 3 -> (val - 0.75) penalized by 1.2
    v705 = float(logits[0, 0, 405].item())
    exp705 = (v705 - 0.75) * 1.2 if (v705 - 0.75) < 0 else (v705 - 0.75) / 1.2
    assert abs(float(out[0, 0, 405].item()) - exp705) < 1e-4
    # Unseen token 100 (col 100): untouched
    assert abs(float(out[0, 0, 100].item()) - float(logits[0, 0, 100].item())) < 1e-5


def test_tree_width_chooser_recovers_from_narrow_saturation():
    cost = {4: 0.012, 8: 0.015, 12: 0.019, 16: 0.024, "warm": {4, 8, 12, 16}}
    ch = _TreeWidthChooser((4, 8, 12, 16), cost=cost)
    # Phase 1: hard prose at w=12 and w=16 (only 2 tokens accepted -> drops to w=4)
    for _ in range(8):
        ch.observe(16, 2, 0.024, tree_kept_rows=[0, 1])
        ch.observe(12, 2, 0.019, tree_kept_rows=[0, 1])
    for _ in range(6):
        ch.observe(4, 2, 0.012, tree_kept_rows=[0, 1])
    assert ch._best_width() == 4
    # Phase 2: easy code burst saturating w=4 (4/4 tokens accepted!) -> stale w=8..16 must decay & recover!
    for _ in range(8):
        ch.observe(4, 4, 0.012, tree_kept_rows=[0, 1, 2, 3])
    assert ch._best_width() > 4, f"Stale wider rungs starved at w={ch._best_width()}"
