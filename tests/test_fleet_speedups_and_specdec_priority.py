# SPDX-License-Identifier: Apache-2.0
"""Regression tests for fleet Metal kernels and speculative decoding priority."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest


def _fp8_e4m3fn_lut() -> mx.array:
    """Bit-exact float32 LUT matching FP8 E4M3FN decode_e4m3x4."""
    u = np.arange(256, dtype=np.uint32)
    mag = u & 127
    normal_bits = (mag << 20) + (120 << 23)
    normal = normal_bits.view(np.float32)
    sub = (mag & 7).astype(np.float32) * (1.0 / 512.0)
    val = np.where(mag < 8, sub, normal)
    val = np.where(mag == 127, np.nan, val)
    bits = val.view(np.uint32) | ((u & 128) << 24)
    return mx.array(bits.view(np.float32), dtype=mx.float32)


def _reference_fp8_block_switch(
    x: mx.array,
    w_u8: mx.array,
    scales_f32: mx.array,
    indices: mx.array,
) -> mx.array:
    """Exact float32 reference for FP8 E4M3 [128,128] block-scaled SwitchLinear."""
    lut = _fp8_e4m3fn_lut()
    e_cnt, n, k = (int(v) for v in w_u8.shape)
    w_f32 = lut[w_u8.astype(mx.uint32)]
    s_exp = mx.repeat(mx.repeat(scales_f32, 128, axis=1), 128, axis=2)[:, :n, :k]
    w_deq = (w_f32 * s_exp).astype(mx.float32)

    m_inner = int(x.shape[-2])
    out_batch = mx.broadcast_shapes(x.shape[:-2], indices.shape)
    out_shape = (*out_batch, m_inner, n)
    m_out = int(np.prod(out_batch)) * m_inner
    x2 = mx.broadcast_to(x, (*out_batch, m_inner, k)).reshape(m_out, k).astype(mx.float32)
    idx_b = mx.broadcast_to(indices[..., None], (*out_batch, m_inner)).reshape(m_out).astype(mx.int32)
    rows = []
    for i in range(m_out):
        ei = int(idx_b[i].item())
        rows.append(x2[i] @ w_deq[ei].T)
    return mx.stack(rows, axis=0).reshape(out_shape).astype(x.dtype)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("case", ["decode_bcast", "decode_direct", "prefill_unsorted", "prefill_sorted"])
def test_fp8_block_switch_metal_matches_reference(dtype, case):
    from vmlx_engine.metal.fp8_scaled import _fp8_block_switch_metal

    rng = np.random.default_rng(101 + hash((str(dtype), case)) % 1000)
    E, N, K = 6, 256, 256
    # Restrict FP8 bytes to finite non-NaN E4M3FN encodings (magnitude in [0..125], random sign).
    mag = rng.integers(0, 126, size=(E, N, K), dtype=np.uint8)
    sign = (rng.integers(0, 2, size=(E, N, K), dtype=np.uint8) << 7)
    raw_bytes = mag | sign
    w_u8 = mx.array(raw_bytes, dtype=mx.uint8)
    w_u32 = w_u8.view(mx.uint32)
    scales_f32 = mx.array(rng.uniform(0.002, 0.008, size=(E, (N + 127) // 128, (K + 127) // 128)).astype(np.float32))

    if case == "decode_bcast":
        # SwitchGLU gate/up shape: x=(B, 1, 1, K), indices=(B, top_k)
        x = mx.array(rng.normal(0.0, 0.4, size=(2, 1, 1, K)).astype(np.float32)).astype(dtype)
        indices = mx.array(rng.integers(0, E, size=(2, 4), dtype=np.uint32))
        sorted_indices = False
    elif case == "decode_direct":
        # SwitchGLU down shape: x=(B, top_k, 1, K), indices=(B, top_k)
        x = mx.array(rng.normal(0.0, 0.4, size=(3, 4, 1, K)).astype(np.float32)).astype(dtype)
        indices = mx.array(rng.integers(0, E, size=(3, 4), dtype=np.uint32))
        sorted_indices = False
    elif case == "prefill_unsorted":
        x = mx.array(rng.normal(0.0, 0.3, size=(40, 1, 1, K)).astype(np.float32)).astype(dtype)
        indices = mx.array(rng.integers(0, E, size=(40, 2), dtype=np.uint32))
        sorted_indices = False
    else:
        x = mx.array(rng.normal(0.0, 0.3, size=(96, 1, K)).astype(np.float32)).astype(dtype)
        idx_np = np.sort(rng.integers(0, E, size=(96,), dtype=np.uint32))
        indices = mx.array(idx_np)
        sorted_indices = True

    got = _fp8_block_switch_metal(
        x, w_u32, scales_f32, indices,
        output_dims=N, input_dims=K, num_experts=E, sorted_indices=sorted_indices,
    )
    ref = _reference_fp8_block_switch(x, w_u8, scales_f32, indices)
    mx.eval(got, ref)
    assert got.shape == ref.shape
    assert got.dtype == dtype
    g_np = np.array(got.astype(mx.float32))
    r_np = np.array(ref.astype(mx.float32))
    atol = 8e-2 if dtype == mx.bfloat16 else 2e-2
    rtol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert np.allclose(g_np, r_np, rtol=rtol, atol=atol), (
        f"{case} ({dtype}) max_abs={float(np.abs(g_np - r_np).max())}"
    )


def test_fp8_block_switch_m1_m2_bf16_mma_fallback(monkeypatch):
    from vmlx_engine import chip_caps as cc
    from vmlx_engine.metal.fp8_scaled import _fp8_block_switch_metal

    m2_caps = cc.ChipCapabilities(
        device_name="Apple M2 Max",
        architecture="applegpu_g14c",
        gpu_gen=14,
        tier="max",
        gpu_cores=38,
        bandwidth_gbs=400.0,
        slc_mb=48,
        memory_gb=64.0,
        macos_version=(15, 4),
        has_nax=False,
        has_hw_bf16_sgm=False,
        target_simdgroups=1216,
    )
    monkeypatch.setattr(cc, "get_chip_caps", lambda: m2_caps)

    rng = np.random.default_rng(77)
    E, N, K = 4, 128, 128
    raw_bytes = rng.integers(0, 126, size=(E, N, K), dtype=np.uint8) | (
        rng.integers(0, 2, size=(E, N, K), dtype=np.uint8) << 7
    )
    w_u8 = mx.array(raw_bytes, dtype=mx.uint8)
    w_u32 = w_u8.view(mx.uint32)
    scales_f32 = mx.full((E, 1, 1), 0.005, dtype=mx.float32)
    x = mx.array(rng.normal(0.0, 0.3, size=(80, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    indices = mx.array(rng.integers(0, E, size=(80,), dtype=np.uint32))

    got = _fp8_block_switch_metal(
        x, w_u32, scales_f32, indices,
        output_dims=N, input_dims=K, num_experts=E, sorted_indices=False,
    )
    ref = _reference_fp8_block_switch(x, w_u8, scales_f32, indices)
    mx.eval(got, ref)
    max_diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    assert max_diff < 6e-2, f"M1/M2 float32-MMA fallback max_diff={max_diff}"


@pytest.mark.parametrize("qkv_dtype", [mx.float16, mx.bfloat16])
def test_mixed_dtype_gdn_kernels_accept_f32_params(qkv_dtype):
    """Mixed-dtype (FP16/BF16 qkv + FP32 weights/gates/state) unlocks all GDN fused kernels."""
    from vmlx_engine.metal.gdn_conv_decode import (
        gdn_conv_silu_qknorm_decode,
        gdn_conv_silu_qknorm_prefill,
        gdn_fused_ba_g,
    )
    from vmlx_engine.metal.qwen4_gdn_verify_window import (
        gdn_fused_step,
        gdn_fused_step_eligible,
        gdn_verify_window,
        gdn_verify_window_eligible,
    )

    mx.random.seed(42)
    B, HK, HV, D, TAPS = 1, 4, 8, 128, 4
    C = (2 * HK + HV) * D
    VW = HV * D

    # 1. Decode/verify fused step + verify window with FP32 b/a/conv_weight/A_log/dt_bias/norm_weight.
    S = 3
    qkv = (mx.random.normal((B, S, C)) * 0.2).astype(qkv_dtype)
    z = (mx.random.normal((B, S, VW)) * 0.2).astype(qkv_dtype)
    b = (mx.random.normal((B, S, HV)) * 0.2).astype(mx.float32)
    a = (mx.random.normal((B, S, HV)) * 0.2).astype(mx.float32)
    conv_state = (mx.random.normal((B, TAPS - 1, C)) * 0.1).astype(qkv_dtype)
    conv_weight = (mx.random.normal((C, TAPS, 1)) * 0.1).astype(mx.float32)
    A_log = (mx.random.normal((HV,)) * 0.1 - 1.0).astype(mx.float32)
    dt_bias = (mx.random.normal((HV,)) * 0.1).astype(mx.float32)
    rec_state = (mx.random.normal((B, HV, D, D)) * 0.05).astype(mx.float32)
    norm_weight = mx.ones((D,), dtype=mx.float32)

    assert gdn_fused_step_eligible(
        qkv, z, b, a, conv_state, conv_weight, A_log, dt_bias,
        rec_state, norm_weight, 1e-6, num_k_heads=HK, num_v_heads=HV,
    )
    out, next_cs, next_rs = gdn_fused_step(
        qkv, z, b, a, conv_state, conv_weight, A_log, dt_bias,
        rec_state, norm_weight, 1e-6, num_k_heads=HK, num_v_heads=HV, output_gate="silu",
    )
    assert gdn_verify_window_eligible(
        qkv, z, b, a, conv_state, conv_weight, A_log, dt_bias,
        rec_state, norm_weight, 1e-6, num_k_heads=HK, num_v_heads=HV,
    )
    v_out, v_cs, v_rs, state_snaps, conv_snaps = gdn_verify_window(
        qkv, z, b, a, conv_state, conv_weight, A_log, dt_bias,
        rec_state, norm_weight, 1e-6, num_k_heads=HK, num_v_heads=HV, output_gate="silu",
    )
    mx.eval(out, next_cs, next_rs, v_out, v_cs, v_rs, state_snaps, conv_snaps)
    assert out.shape == (B, S, VW) and v_out.shape == (B, S, VW)
    assert state_snaps.shape == (B, S - 1, HV, D, D)
    assert conv_snaps.shape == (B, S - 1, TAPS - 1, C)
    assert float(mx.abs(out.astype(mx.float32) - v_out.astype(mx.float32)).max().item()) < 1e-3

    # 2. Conv+SiLU+QKNorm decode & prefill + fused ba/g with FP32 weight/gates.
    dec_res = gdn_conv_silu_qknorm_decode(
        qkv, conv_state, conv_weight, num_k_heads=HK, num_v_heads=HV, head_dim=D,
    )
    assert dec_res is not None
    q_d, k_d, v_d, cs_d = dec_res

    qkv_pre = (mx.random.normal((B, 24, C)) * 0.2).astype(qkv_dtype)
    pre_res = gdn_conv_silu_qknorm_prefill(
        qkv_pre, conv_state, conv_weight, num_k_heads=HK, num_v_heads=HV, head_dim=D,
    )
    assert pre_res is not None
    q_p, k_p, v_p, cs_p = pre_res

    ba_res = gdn_fused_ba_g(a, b, A_log, dt_bias)
    assert ba_res is not None
    g_out, beta_out = ba_res
    mx.eval(q_d, k_d, v_d, cs_d, q_p, k_p, v_p, cs_p, g_out, beta_out)
    assert q_p.shape == (B, 24, HK, D) and v_p.shape == (B, 24, HV, D)
    assert g_out.dtype == mx.float32 and beta_out.dtype == mx.float32


def test_jangt_prefill_runtime_w_and_no_shares_single_pso():
    """Runtime W and outlier count NO reuse one Metal PSO across shapes and small E < 7."""
    from vmlx_engine.jangt import prefill as jtp

    jtp._kernel.cache_clear()
    jtp._kernel_out.cache_clear()
    jtp._kernel_single_out.cache_clear()
    jtp._kernel_steel.cache_clear()

    rng = np.random.default_rng(314)
    K_rate = 2
    for Kin, N, E, NO in [(128, 128, 3, 0), (256, 128, 4, 4), (384, 128, 5, 16)]:
        W = (Kin * K_rate) // 32
        packed = mx.array(rng.integers(0, 2**32, size=(E, N, W), dtype=np.uint64).astype(np.uint32))
        scale = mx.full((E, N), 0.05, dtype=mx.float32)
        P = {"K": K_rate, "packed": packed, "scale": scale}
        M = 20
        x = mx.array(rng.normal(0.0, 0.3, size=(M, Kin)).astype(np.float32)).astype(mx.bfloat16)
        idx = mx.array(np.sort(rng.integers(0, E, size=(M,), dtype=np.uint32)))

        y_steel = jtp.gather_qmm_sorted_jt_steel(x, P, idx)
        mx.eval(y_steel)
        assert y_steel.shape == (M, N)

        if mx.metal.is_available():
            from vmlx_engine.chip_caps import has_nax

            if has_nax():
                y_nax = jtp.gather_qmm_sorted_jt(x, P, idx)
                mx.eval(y_nax)
                assert y_nax.shape == (M, N)
                diff = float(mx.abs(y_nax.astype(mx.float32) - y_steel.astype(mx.float32)).max().item())
                assert diff < 5e-2, f"NAX vs Steel mismatch Kin={Kin} E={E}: {diff}"

                if NO > 0:
                    ocol = mx.array(np.broadcast_to(np.arange(NO, dtype=np.int32), (E, NO)).copy())
                    wout = mx.array(rng.normal(0.0, 0.1, size=(E, N, NO)).astype(np.float16))
                    P_out = {**P, "n_out": NO, "ocol": ocol, "wout": wout}
                    xo = x[:, :NO]
                    y_gu = jtp.gather_gate_up_sorted_jt(x, xo, P_out, P_out, idx)
                    y_dn = jtp.gather_down_sorted_jt(x, x, P_out, idx)
                    mx.eval(y_gu, y_dn)
                    assert y_gu.shape == (M, N) and y_dn.shape == (M, N)

    # One single PSO cached per kernel family across all (Kin, W, NO) combinations!
    assert jtp._kernel_steel.cache_info().currsize == 1
    if jtp._kernel.cache_info().currsize:
        assert jtp._kernel.cache_info().currsize == 1
    if jtp._kernel_out.cache_info().currsize:
        assert jtp._kernel_out.cache_info().currsize == 1
    if jtp._kernel_single_out.cache_info().currsize:
        assert jtp._kernel_single_out.cache_info().currsize == 1


def test_dense_speed_first_families_and_mtp_promote_hysteresis():
    from vmlx_engine import dflash2_runtime as dr
    from vmlx_engine import mllm_batch_generator as mbg

    for mt in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_6_text", "qwen3_8_text"):
        assert mt in dr.DENSE_SPEED_FIRST_FAMILIES
        assert dr.verify_scope_enabled(mt) is False
        assert dr.jangh_dense_speed_first(mt) is True

    # Promotion hysteresis allows a winning higher rung (e.g. +5% faster) to promote cleanly.
    assert mbg._NATIVE_MTP_PROMOTE_HYSTERESIS == pytest.approx(1.02)
    assert mbg._NATIVE_MTP_REENTRY_HYSTERESIS == pytest.approx(1.10)


def test_specdec_strict_priority_dflash2_over_dspark_dfly2_lilicorr_over_native_mtp():
    """Verify strict backend priority DFlash2 > DFly2 / DSpark / LiLiCorr > Native MTP across Python runtime."""
    from vmlx_engine import cli, scheduler, server
    from vmlx_engine.dspark import runtime as dspark_rt
    from vmlx_engine.models import mllm as mllm_mod
    from vmlx_engine.models import nemotron_bolt_vl
    from vmlx_engine.models.hy_v4_flash import loader as hy4_loader

    # 1. Scheduler checks DSpark BEFORE native MTP runtime when selecting generator.
    sched_src = inspect.getsource(scheduler.Scheduler._create_batch_generator)
    pos_dspark = sched_src.find("_vmlx_dspark_runtime")
    pos_dsv41_dspark = sched_src.find("_dspark")
    pos_mtp = sched_src.find("model_has_native_mtp_runtime")
    assert pos_dspark != -1 and pos_mtp != -1 and pos_dspark < pos_mtp
    assert pos_dsv41_dspark != -1 and pos_dsv41_dspark < pos_mtp

    # 2. DFlash2 disables lower-priority speculative paths in loaders, mllm, and CLI.
    cli_src = inspect.getsource(cli)
    for env_key in ("VMLX_DSPARK", "VMLX_DFLY2", "HY4_DISABLE_DFLY2", "VMLX_NEMOTRON_LILICORR"):
        assert env_key in cli_src
    assert "is_dflash2_enabled" in inspect.getsource(dspark_rt)
    assert "is_dflash2_enabled" in inspect.getsource(hy4_loader)
    assert "is_dflash2_enabled" in inspect.getsource(mllm_mod.MLXMultimodalLM.load)

    # 3. Nemotron Bolt defaults LiLiCorr ON when lilicorr/ exists, unless DFlash2 is active.
    bolt_src = inspect.getsource(nemotron_bolt_vl)
    assert 'os.environ.get("VMLX_NEMOTRON_LILICORR", "1")' in bolt_src
    assert "_dflash2_active" in bolt_src

    # 4. /health never lets DSpark overwrite active DFlash2 speculative telemetry.
    srv_src = inspect.getsource(server.health)
    assert "dspark_info = None" in srv_src
    assert "if not _dflash2_spec_active:" in srv_src
