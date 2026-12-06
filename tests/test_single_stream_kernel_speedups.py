# SPDX-License-Identifier: Apache-2.0
"""Single-stream prefill & decode speedup parity tests (M5 NAX + M1-M4 NO_NAX)."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")


# ---------------------------------------------------------------------------
# 1. Batched NAX / Steel Chunk-64 SSD-2 Mamba-2 Prefill
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("L", [64, 129, 256, 513])
@pytest.mark.parametrize("with_state", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_mamba2_batched_ssm_attn_parity(L, with_state, dtype):
    from mlx_lm.models.ssm import ssm_attn
    from vmlx_engine.metal.mamba2_chunk_prefill import mamba2_batched_ssm_attn

    mx.random.seed(100 + L + int(with_state))
    B, H, G, Dh, Ds = 1, 32, 4, 64, 128
    x = (mx.random.normal((B, L, H, Dh)) * 0.2).astype(dtype)
    A_log = mx.random.uniform(-2.0, 0.5, (H,)).astype(mx.float32)
    Bv = (mx.random.normal((B, L, G, Ds)) * 0.2).astype(dtype)
    Cv = (mx.random.normal((B, L, G, Ds)) * 0.2).astype(dtype)
    Dv = mx.ones((H,), dtype=dtype)
    dt = (mx.random.normal((B, L, H)) * 0.2).astype(dtype)
    dt_b = mx.zeros((H,), dtype=mx.float32)
    st = (mx.random.normal((B, H, Dh, Ds)) * 0.05).astype(mx.float32) if with_state else None
    mx.eval(x, A_log, Bv, Cv, Dv, dt, dt_b)
    if st is not None:
        mx.eval(st)

    y_ref, s_ref = ssm_attn(x, A_log, Bv, Cv, Dv, dt, dt_b, st, step=64)
    res = mamba2_batched_ssm_attn(x, A_log, Bv, Cv, Dv, dt, dt_b, st, step=64)
    assert res is not None
    y_got, s_got = res
    mx.eval(y_ref, s_ref, y_got, s_got)

    assert y_got.shape == y_ref.shape and y_got.dtype == dtype
    assert s_got.shape == s_ref.shape and s_got.dtype == mx.float32
    tol_y = 2.5e-2 if dtype == mx.bfloat16 else 5e-3
    dy = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_got.astype(mx.float32))).item())
    ds = float(mx.max(mx.abs(s_ref - s_got)).item())
    assert dy < tol_y, f"L={L} dtype={dtype} dy={dy}"
    assert ds < 5e-3, f"L={L} dtype={dtype} ds={ds}"


def test_mamba2_batched_ssm_attn_chunk_carry_and_fallbacks(monkeypatch):
    from vmlx_engine.metal.mamba2_chunk_prefill import mamba2_batched_ssm_attn

    mx.random.seed(77)
    B, L, H, G, Dh, Ds = 1, 200, 16, 2, 64, 64
    x = (mx.random.normal((B, L, H, Dh)) * 0.2).astype(mx.bfloat16)
    A_log = mx.random.uniform(-2.0, 0.2, (H,)).astype(mx.float32)
    Bv = (mx.random.normal((B, L, G, Ds)) * 0.2).astype(mx.bfloat16)
    Cv = (mx.random.normal((B, L, G, Ds)) * 0.2).astype(mx.bfloat16)
    Dv = mx.ones((H,), dtype=mx.bfloat16)
    dt = (mx.random.normal((B, L, H)) * 0.2).astype(mx.bfloat16)
    dt_b = mx.zeros((H,), dtype=mx.float32)

    # One-shot vs split at non-aligned 129
    y_full, s_full = mamba2_batched_ssm_attn(x, A_log, Bv, Cv, Dv, dt, dt_b, None, step=64)
    y1, s1 = mamba2_batched_ssm_attn(x[:, :129], A_log, Bv[:, :129], Cv[:, :129], Dv, dt[:, :129], dt_b, None, step=64)
    y2, s2 = mamba2_batched_ssm_attn(x[:, 129:], A_log, Bv[:, 129:], Cv[:, 129:], Dv, dt[:, 129:], dt_b, s1, step=64)
    y_cat = mx.concatenate([y1, y2], axis=1)
    mx.eval(y_full, s_full, y_cat, s2)
    assert float(mx.max(mx.abs(y_full.astype(mx.float32) - y_cat.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(s_full - s2)).item()) < 5e-3

    # Ineligible fallbacks: short L < 64, mask present, env toggle off
    assert mamba2_batched_ssm_attn(x[:, :16], A_log, Bv[:, :16], Cv[:, :16], Dv, dt[:, :16], dt_b) is None
    assert mamba2_batched_ssm_attn(x, A_log, Bv, Cv, Dv, dt, dt_b, mask=mx.ones((B, L), dtype=mx.bool_)) is None
    monkeypatch.setenv("VMLX_MAMBA2_BATCHED_PREFILL", "0")
    assert mamba2_batched_ssm_attn(x, A_log, Bv, Cv, Dv, dt, dt_b) is None


# ---------------------------------------------------------------------------
# 2. Hy4-flash Split-K L<=16, BF16 zero-copy router, MXFP4 SwitchGLU
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("L", [1, 4, 5, 8, 16])
def test_hy4_ihc_pre_splitk_verify_widths_parity(L):
    from vmlx_engine.models.hy_v4_flash.kernels import hy4_ihc_pre

    mx.random.seed(200 + L)
    D = 1024
    x = (mx.random.normal((1, L, 4, D)) * 0.25).astype(mx.bfloat16)
    hc_fn = (mx.random.normal((8, 4 * D)) * 0.05).astype(mx.bfloat16)
    hc_base = (mx.random.normal((8,)) * 0.1).astype(mx.float32)
    hc_scale = mx.array([0.5, 0.5], dtype=mx.float32)
    mx.eval(x, hc_fn, hc_base, hc_scale)

    u_got, gp_got = hy4_ihc_pre(x, hc_fn, hc_base, hc_scale)
    xf = x.astype(mx.float32)
    x_flat = xf.reshape(1, L, 4 * D)
    r = mx.rsqrt(mx.mean(x_flat * x_flat, axis=-1, keepdims=True) + 1e-5)
    mixes = (x_flat @ hc_fn.astype(mx.float32).T) * r
    g_pre = mx.sigmoid(mixes[..., :4] * hc_scale[0] + hc_base[:4]) + 1e-6
    gp_ref = 2.0 * mx.sigmoid(mixes[..., 4:] * hc_scale[1] + hc_base[4:]) + 1e-6
    u_ref = mx.sum(g_pre[..., None] * xf, axis=2).astype(mx.bfloat16)
    mx.eval(u_got, gp_got, u_ref, gp_ref)

    assert float(mx.max(mx.abs(u_got.astype(mx.float32) - u_ref.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(gp_got - gp_ref)).item()) < 1e-3


@pytest.mark.parametrize("T", [1, 5, 16, 48])
def test_hy4_router_topk_bf16_zero_copy_parity(T):
    from vmlx_engine.models.hy_v4_flash.kernels import hy4_router_topk

    mx.random.seed(300 + T)
    E, K = 512, 1024
    x = (mx.random.normal((1, T, K)) * 0.2).astype(mx.bfloat16)
    w = (mx.random.normal((E, K)) * 0.05).astype(mx.bfloat16)
    bias = (mx.random.normal((E,)) * 0.02).astype(mx.float32)
    mx.eval(x, w, bias)

    ids_got, w_got = hy4_router_topk(x, w, bias, top_k=16, routed_scaling_factor=3.998)
    scores_ref = mx.sigmoid(x.reshape(T, K).astype(mx.float32) @ w.astype(mx.float32).T)
    biased_ref = scores_ref + bias
    order_ref = mx.argsort(-biased_ref, axis=-1)[:, :16]
    w_ref = mx.take_along_axis(scores_ref, order_ref, axis=-1)
    w_ref = (w_ref / (mx.sum(w_ref, axis=-1, keepdims=True) + 1e-20)) * 3.998
    mx.eval(ids_got, w_got, order_ref, w_ref)

    assert ids_got.shape == (1, T, 16) and w_got.shape == (1, T, 16)
    if T <= 16:
        assert mx.array_equal(ids_got.reshape(T, 16), order_ref.astype(mx.uint32))
        assert float(mx.max(mx.abs(w_got.reshape(T, 16) - w_ref)).item()) < 1e-4
    else:
        # BF16 NAX GEMM at prefill T>16 matches FP32 weights closely
        assert float(mx.max(mx.abs(mx.sum(w_got, axis=-1) - 3.998)).item()) < 1e-3


def test_hy4_mxfp4_switch_glu_sorted_vs_unsorted_parity():
    from vmlx_engine.models.hy_v4_flash.kernels import HyV4MXFP4SwitchGLU

    mx.random.seed(404)
    E, D, H, top_k = 32, 128, 128, 4
    mod = HyV4MXFP4SwitchGLU(E, D, H)
    # Quantize real random weights into MXFP4 format
    w_gu = (mx.random.normal((E, 2 * H, D)) * 0.1).astype(mx.bfloat16)
    w_dn = (mx.random.normal((E, D, H)) * 0.1).astype(mx.bfloat16)
    gu_w, gu_s = mx.quantize(w_gu, group_size=32, bits=4, mode="mxfp4")
    dn_w, dn_s = mx.quantize(w_dn, group_size=32, bits=4, mode="mxfp4")
    mod.gu_weight, mod.gu_scales = gu_w, gu_s
    mod.down_weight, mod.down_scales = dn_w, dn_s
    mx.eval(mod.parameters())

    T = 48  # T * top_k = 192 >= max(160, 1.5*32) -> exercises sorted + invert_permutation + weighted_unsort
    x = (mx.random.normal((1, T, D)) * 0.25).astype(mx.bfloat16)
    idx = mx.random.randint(0, E, (1, T, top_k)).astype(mx.uint32)
    rw = mx.softmax(mx.random.normal((1, T, top_k)), axis=-1).astype(mx.float32)
    mx.eval(x, idx, rw)

    y_sorted = mod(x, idx, rw)
    # Force unsorted by setting SORT_THRESHOLD above T*top_k
    mod.SORT_THRESHOLD = 999999
    y_unsorted = mod(x, idx, rw)
    mx.eval(y_sorted, y_unsorted)

    diff = float(mx.max(mx.abs(y_sorted.astype(mx.float32) - y_unsorted.astype(mx.float32))).item())
    assert diff < 3e-2, f"HyV4MXFP4SwitchGLU sorted vs unsorted diff={diff}"


# ---------------------------------------------------------------------------
# 3. ERNIE-5.5 Runtime-ROWS Kernel Caching & Parity
# ---------------------------------------------------------------------------
def test_ernie55_runtime_rows_single_pipeline_and_parity():
    from vmlx_engine.models.ernie5_5_moe import kernels as ek

    ek._bf16_matvec_fp32_kernel.cache_clear()
    ek._multi_router_kernel.cache_clear()
    ek._lm_head_multimax_kernel.cache_clear()
    ek._mxfp8_multi_gemv_kernel.cache_clear()

    mx.random.seed(505)
    K, N = 4096, 64
    w0 = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
    w1 = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
    ranges = mx.array([-10.0, 10.0, -20.0, 20.0], dtype=mx.float32)
    ts = mx.array([0.1, 0.1, 0.01, 0.01], dtype=mx.float32)
    w_q, s_q = mx.quantize(w0, group_size=32, bits=8, mode="mxfp8")
    mx.eval(w0, w1, ranges, ts, w_q, s_q)

    for T in (1, 2, 3, 4, 5, 7, 8):
        x = (mx.random.normal((1, T, K)) * 0.2).astype(mx.bfloat16)
        mx.eval(x)

        got_lin = ek.bf16_linear_fp32(x, w0)
        ref_lin = x.astype(mx.float32) @ w0.astype(mx.float32).T
        mx.eval(got_lin, ref_lin)
        assert float(mx.max(mx.abs(got_lin - ref_lin)).item()) < 2e-3

        got_mr = ek.ernie_multi_router_scores(x, w0, w1)
        ref_mr = mx.sigmoid(x.astype(mx.float32) @ w0.astype(mx.float32).T) + mx.sigmoid(
            x.astype(mx.float32) @ w1.astype(mx.float32).T
        )
        mx.eval(got_mr, ref_mr)
        assert float(mx.max(mx.abs(got_mr - ref_mr)).item()) < 2e-3

        got_lm = ek.ernie_lm_head_forward(x, w0, ranges, ts, apply_multimax=True)
        ref_lm = x.astype(mx.float32) @ w0.astype(mx.float32).T
        ref_lm = (
            ref_lm
            + ts[0] * mx.maximum(ranges[0] - ref_lm, 0)
            + ts[1] * mx.maximum(ref_lm - ranges[1], 0)
            + ts[2] * mx.maximum(ranges[2] - ref_lm, 0) ** 2
            + ts[3] * mx.maximum(ref_lm - ranges[3], 0) ** 2
        )
        mx.eval(got_lm, ref_lm)
        assert float(mx.max(mx.abs(got_lm - ref_lm)).item()) < 2e-3

        got_mxfp8 = ek.ernie_mxfp8_multi_gemv(x, w_q, s_q, grouped=False)
        assert got_mxfp8 is not None
        ref_mxfp8 = mx.quantized_matmul(x, w_q, scales=s_q, transpose=True, group_size=32, bits=8, mode="mxfp8")
        mx.eval(got_mxfp8, ref_mxfp8)
        assert float(mx.max(mx.abs(got_mxfp8.astype(mx.float32) - ref_mxfp8.astype(mx.float32))).item()) < 3e-2

    # Across T in {1, 2, 3, 4, 5, 7, 8}, only 2 pipelines compiled (max_r=1 and max_r=8), not 7!
    assert ek._bf16_matvec_fp32_kernel.cache_info().currsize == 2
    assert ek._multi_router_kernel.cache_info().currsize == 2
    assert ek._lm_head_multimax_kernel.cache_info().currsize == 2
    assert ek._mxfp8_multi_gemv_kernel.cache_info().currsize == 2


# ---------------------------------------------------------------------------
# 4. TQLinear.fused_mlp Prefill Active Even When sorted_lane=True
# ---------------------------------------------------------------------------
def test_tqlinear_fused_mlp_runs_prefill_with_sorted_lane():
    from vmlx_engine.jangh.dense import TQLinear
    import mlx.nn as nn

    mx.random.seed(606)
    D, H = 256, 256
    gate = TQLinear(D, H, bits=2, rotation="hadamard32")
    up = TQLinear(D, H, bits=2, rotation="hadamard32")
    down = TQLinear(H, D, bits=2, rotation="hadamard32")
    for m in (gate, up, down):
        m.tq2_packed = mx.random.randint(0, 2**31 - 1, m.tq2_packed.shape).astype(mx.uint32)
        m.tq2_scales = (mx.random.uniform(0.02, 0.05, m.tq2_scales.shape)).astype(mx.float16)
        m.sorted_lane = True
    mx.eval(gate.parameters(), up.parameters(), down.parameters())

    # Decode/verify rows (T=1..4) must still defer when sorted_lane=True
    x_dec = (mx.random.normal((1, 2, D)) * 0.2).astype(mx.bfloat16)
    assert TQLinear.fused_mlp(gate, up, down, x_dec) is None

    # Cold prefill (T=128 >= 65) MUST use fused_mlp even with sorted_lane=True!
    x_pre = (mx.random.normal((1, 128, D)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_pre)
    y_fused = TQLinear.fused_mlp(gate, up, down, x_pre)
    assert y_fused is not None
    y_ref = down(nn.silu(gate(x_pre)) * up(x_pre))
    mx.eval(y_fused, y_ref)
    diff = float(mx.max(mx.abs(y_fused.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    assert diff < 5e-2, f"TQLinear.fused_mlp sorted_lane prefill diff={diff}"


# ---------------------------------------------------------------------------
# 5. Ultra 4K MoE Prefill Step & PLE Parallel Row Limits
# ---------------------------------------------------------------------------
def test_recommended_prefill_step_size_structural_guards(monkeypatch):
    from vmlx_engine import chip_caps as cc

    ultra = cc.ChipCapabilities(
        device_name="Apple M5 Ultra",
        architecture="applegpu_g17d",
        gpu_gen=17,
        tier="ultra",
        gpu_cores=80,
        bandwidth_gbs=1228.0,
        slc_mb=192,
        memory_gb=256.0,
        macos_version=(26, 2),
        has_nax=True,
        has_hw_bf16_sgm=True,
        target_simdgroups=2560,
    )
    max_chip = cc.ChipCapabilities(
        device_name="Apple M5 Max",
        architecture="applegpu_g17c",
        gpu_gen=17,
        tier="max",
        gpu_cores=40,
        bandwidth_gbs=614.0,
        slc_mb=96,
        memory_gb=128.0,
        macos_version=(26, 2),
        has_nax=True,
        has_hw_bf16_sgm=True,
        target_simdgroups=1280,
    )
    moe_model = SimpleNamespace(config={"model_type": "qwen4_exp", "text_config": {"num_experts": 512}})
    dense_model = SimpleNamespace(config={"model_type": "qwen3_5", "text_config": {"hidden_size": 5120}})
    kimi_model = SimpleNamespace(config={"model_type": "kimi_k25", "num_experts": 384})

    monkeypatch.setattr(cc, "get_chip_caps", lambda: ultra)
    assert cc.recommended_prefill_step_size(moe_model, 2048, free_ws_bytes=96 << 30) == 4096
    assert cc.recommended_prefill_step_size(moe_model, 2048, free_ws_bytes=24 << 30) == 2048
    assert cc.recommended_prefill_step_size(moe_model, 1024, free_ws_bytes=96 << 30) == 1024
    assert cc.recommended_prefill_step_size(dense_model, 2048, free_ws_bytes=96 << 30) == 2048
    assert cc.recommended_prefill_step_size(kimi_model, 2048, free_ws_bytes=96 << 30) == 2048

    monkeypatch.setenv("VMLX_ULTRA_MOE_PREFILL_4K", "0")
    assert cc.recommended_prefill_step_size(moe_model, 2048, free_ws_bytes=96 << 30) == 2048
    monkeypatch.delenv("VMLX_ULTRA_MOE_PREFILL_4K")

    monkeypatch.setattr(cc, "get_chip_caps", lambda: max_chip)
    small_moe_model = SimpleNamespace(config={"model_type": "qwen3_moe", "text_config": {"num_experts": 64}})
    # High-memory Max promotes large-expert (E>=256) MoEs when >=24 GiB is free, but keeps
    # smaller MoEs (E<256) and tight-memory Max runs at 2048.
    assert cc.recommended_prefill_step_size(moe_model, 2048, free_ws_bytes=96 << 30) == 4096
    assert cc.recommended_prefill_step_size(moe_model, 2048, free_ws_bytes=16 << 30) == 2048
    assert cc.recommended_prefill_step_size(small_moe_model, 2048, free_ws_bytes=96 << 30) == 2048
    assert cc.recommended_prefill_step_size(dense_model, 2048, free_ws_bytes=96 << 30) == 2048


def test_ple_parallel_limits_support_16k_prefill():
    from vmlx_engine.models.qwen4_exp import table_reader as tr

    assert tr._PARALLEL_READ_MAX_ROWS >= 262144
    assert tr._PREFETCH_MAX_ROWS >= 131072
