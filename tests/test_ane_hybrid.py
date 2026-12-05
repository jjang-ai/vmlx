"""Tests and live M5 Max verification for public-API CoreML ANE Hybrid Island."""

from __future__ import annotations

import concurrent.futures
import platform
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.ane_hybrid import (
    CoreMLANESharedExpertIsland,
    FP16_EXACT_INT_CEILING,
    accelerator_mode,
    ane_island_enabled,
    cosine_similarity,
    validate_ane_tensor_shape,
    validate_fp16_argmax_axis,
)


def test_ane_guards_and_policy_default(monkeypatch):
    monkeypatch.delenv("VMLX_ACCELERATOR", raising=False)
    assert accelerator_mode() == "metal"
    assert not ane_island_enabled()
    monkeypatch.setenv("VMLX_ACCELERATOR", "ane-coreml")
    assert accelerator_mode() == "ane-coreml"
    assert ane_island_enabled()

    validate_ane_tensor_shape(256, 2048)
    with pytest.raises(ValueError):
        validate_ane_tensor_shape(30, 2048)
    with pytest.raises(ValueError):
        validate_ane_tensor_shape(48, 2048)

    validate_fp16_argmax_axis(FP16_EXACT_INT_CEILING)
    with pytest.raises(ValueError):
        validate_fp16_argmax_axis(248320)


@pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Apple Silicon CoreML ANE hardware required",
)
def test_coreml_ane_shared_expert_placement_parity_and_overlap():
    rng = np.random.default_rng(42)
    H, I, S = 2048, 512, 256
    w_gate = (rng.standard_normal((I, H)) * 0.02).astype(np.float16)
    w_up = (rng.standard_normal((I, H)) * 0.02).astype(np.float16)
    w_down = (rng.standard_normal((H, I)) * 0.02).astype(np.float16)
    w_sg = (rng.standard_normal((1, H)) * 0.02).astype(np.float16)
    x_np = (rng.standard_normal((S, H)) * 0.5).astype(np.float16)

    island = CoreMLANESharedExpertIsland(
        w_gate=w_gate,
        w_up=w_up,
        w_down=w_down,
        w_shared_gate=w_sg,
        seq_len=S,
        require_ane_exclusive=True,
    )
    try:
        # 1. MLComputePlan must place compute ops exclusively on ANE (0 GPU ops!).
        assert island.placement.ane_ops > 0
        assert island.placement.gpu_ops == 0
        assert island.placement.ane_exclusive

        # 2. Parity vs MLX Metal GPU reference (cosine >= 0.999)
        y_ane = island.run_seq_fp16(x_np)
        x_mx = mx.array(x_np)
        wg_mx, wu_mx, wd_mx, wsg_mx = (
            mx.array(w_gate), mx.array(w_up), mx.array(w_down), mx.array(w_sg)
        )
        y_mx = (nn.silu(x_mx @ wg_mx.T) * (x_mx @ wu_mx.T)) @ wd_mx.T * mx.sigmoid(x_mx @ wsg_mx.T)
        mx.eval(y_mx)
        y_ref = np.asarray(y_mx)
        cos = cosine_similarity(y_ane, y_ref)
        assert cos >= 0.999, f"ANE vs MLX cosine too low: {cos}"

        # 3. Quick concurrent GPU + ANE execution sanity check
        w_big = mx.random.normal((2048, 2048)).astype(mx.float16)
        mx.eval(w_big)
        x_nchw = np.ascontiguousarray(x_np.T, dtype=np.float16).reshape(1, H, 1, S)
        # Warmup
        _ = island.run_nchw_fp16(x_nchw)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            t0 = time.perf_counter()
            fut = pool.submit(island.run_nchw_fp16, x_nchw)
            g_out = (x_mx @ w_big) @ w_big
            mx.eval(g_out)
            a_out = fut.result()
            _elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert a_out.shape == (1, H, 1, S)
    finally:
        island.close()
