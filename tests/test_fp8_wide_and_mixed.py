# SPDX-License-Identifier: Apache-2.0
"""Tests for universal wide FP8, FP8-attention, and mixed FP8+MXFP4 / FP8+NVFP4 detection & execution."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.metal.fp8_scaled import (
    FP8BlockLinear,
    FP8BlockSwitchLinear,
    FP8ScaledLinear,
    ScaledNVFP4Linear,
    ScaledNVFP4SwitchLinear,
    _cpu_decode_fp8,
    fp8_scaled_matmul,
    mlx_supports_native_fp8_block,
    try_repack_block128_scales_to_e8m0,
)
from vmlx_engine.utils.fp8_format_detector import inspect_fp8_and_mixed_checkpoint
from vmlx_engine.utils.fp8_loader import apply_universal_fp8_weights, finalize_fp8_modules


def _write_fake_safetensors(path: Path, header_entries: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file with exact header dtypes/shapes (including F8_E4M3/F8_E5M2/F8_E8M0)."""
    dtype_bytes = {
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "F8_E8M0": 1,
        "U8": 1,
        "U32": 4,
        "F16": 2,
        "BF16": 2,
        "F32": 4,
    }
    header: dict = {}
    offset = 0
    for name, (dtype, shape) in header_entries.items():
        n_elem = int(np.prod(shape)) if shape else 1
        n_bytes = n_elem * dtype_bytes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n_bytes]}
        offset += n_bytes
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * offset)


def test_detect_mixed_fp8_nvfp4_and_fp8_attention_without_name_regex(tmp_path: Path):
    """Detection must work purely from config.json + safetensors headers on an opaque folder name."""
    opaque_dir = tmp_path / "opaque_bundle_xyz"
    opaque_dir.mkdir()
    (opaque_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "quantization_config": {
                    "quant_method": "modelopt",
                    "kv_cache_scheme": {"num_bits": 8, "type": "float"},
                    "config_groups": {
                        "group_0": {"weights": {"block_structure": [128, 128]}},
                        "group_1": {"weights": {"group_size": 16}},
                    },
                },
            }
        )
    )
    _write_fake_safetensors(
        opaque_dir / "model.safetensors",
        {
            # Block-128 FP8 attention projection
            "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [256, 256]),
            "model.layers.0.self_attn.q_proj.weight_scale_inv": ("F32", [2, 2]),
            "model.layers.0.self_attn.q_proj.input_scale": ("F32", [1]),
            # Per-channel E5M2 projection
            "model.layers.0.self_attn.o_proj.weight": ("F8_E5M2", [256, 256]),
            "model.layers.0.self_attn.o_proj.weight_scale": ("F32", [256, 1]),
            # FP8 attention KV scales
            "model.layers.0.self_attn.k_scale": ("F32", [1]),
            "model.layers.0.self_attn.v_scale": ("F32", [1]),
            # NVFP4 routed expert with ModelOpt weight_scale_2
            "model.layers.0.mlp.switch_mlp.gate_proj.weight_packed": ("U8", [4, 256, 128]),
            "model.layers.0.mlp.switch_mlp.gate_proj.weight_scale": ("F8_E4M3", [4, 256, 16]),
            "model.layers.0.mlp.switch_mlp.gate_proj.weight_scale_2": ("F32", [4]),
            "model.layers.0.mlp.switch_mlp.gate_proj.input_global_scale": ("F32", [4]),
        },
    )

    profile = inspect_fp8_and_mixed_checkpoint(opaque_dir)
    assert profile.weight_scheme == "mixed_fp8_nvfp4"
    assert profile.has_fp8_weights is True
    assert profile.has_fp8_e5m2_weights is True
    assert profile.has_nvfp4_weights is True
    assert profile.has_fp8_attention_kv is True
    assert profile.kv_cache_scheme == "fp8_e4m3"
    assert len(profile.kv_scale_keys) == 2
    assert len(profile.activation_scale_keys) == 2
    assert profile.modules["model.layers.0.self_attn.q_proj"].scheme == "fp8_block128"
    assert profile.modules["model.layers.0.self_attn.o_proj"].scheme == "fp8_e5m2_channel"
    nv_spec = profile.modules["model.layers.0.mlp.switch_mlp.gate_proj"]
    assert nv_spec.scheme == "nvfp4"
    assert nv_spec.global_scale_mode == "mul"
    assert nv_spec.is_stacked_moe is True
    assert profile.needs_universal_fp8_loader is True


def test_detect_mixed_fp8_mxfp4_and_ocp_mxfp8(tmp_path: Path):
    opaque_dir = tmp_path / "mxfp_mix_001"
    opaque_dir.mkdir()
    (opaque_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    _write_fake_safetensors(
        opaque_dir / "model.safetensors",
        {
            # OCP MXFP8 linear
            "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [256, 256]),
            "model.layers.0.self_attn.q_proj.weight_scale_inv": ("F8_E8M0", [256, 8]),
            # Row-wise [1, 128] FP8 linear
            "model.layers.0.self_attn.k_proj.weight": ("F8_E4M3", [128, 256]),
            "model.layers.0.self_attn.k_proj.scale_inv": ("BF16", [128, 2]),
            # OCP MXFP4 linear
            "model.layers.0.mlp.gate_proj.weight_packed": ("U8", [512, 128]),
            "model.layers.0.mlp.gate_proj.weight_scale": ("F8_E8M0", [512, 8]),
        },
    )
    profile = inspect_fp8_and_mixed_checkpoint(opaque_dir)
    assert profile.weight_scheme == "mixed_fp8_mxfp4"
    assert profile.has_ocp_mxfp8 is True
    assert profile.has_mxfp4_weights is True
    assert profile.modules["model.layers.0.self_attn.q_proj"].scheme == "ocp_mxfp8"
    assert profile.modules["model.layers.0.self_attn.k_proj"].scheme == "fp8_row_group"
    assert profile.modules["model.layers.0.self_attn.k_proj"].block_k == 128
    assert profile.modules["model.layers.0.mlp.gate_proj"].scheme == "mxfp4"


def test_fp8_e4m3_and_e5m2_all_codes_and_layouts_match_f64_oracle():
    """Verify Metal vectorized decode/prefill matches CPU float64 oracle for all layouts & encodings."""
    mx.random.seed(7)
    N, K = 256, 512
    # Cover every finite code point in [0..126] and [128..254]
    rng = np.random.default_rng(7)
    finite_e4m3 = np.concatenate([np.arange(0, 127, dtype=np.uint8), np.arange(128, 255, dtype=np.uint8)])
    finite_e5m2 = np.concatenate([np.arange(0, 124, dtype=np.uint8), np.arange(128, 252, dtype=np.uint8)])

    for is_e5m2, pool in ((False, finite_e4m3), (True, finite_e5m2)):
        w_u8_np = rng.choice(pool, size=(N, K)).astype(np.uint8)
        w_u8 = mx.array(w_u8_np, dtype=mx.uint8)
        w_u32 = mx.view(w_u8, mx.uint32)
        w_f64 = np.asarray(_cpu_decode_fp8(w_u8, is_e5m2=is_e5m2)).astype(np.float64)

        configs = [
            (0, N, K, mx.array([0.05], dtype=mx.float32)),
            (1, 1, K, mx.array(rng.uniform(0.01, 0.08, (N, 1)).astype(np.float32))),
            (2, 1, 128, mx.array(rng.uniform(0.01, 0.08, (N, K // 128)).astype(np.float32))),
            (3, 128, 128, mx.array(rng.uniform(0.01, 0.08, (N // 128, K // 128)).astype(np.float32))),
        ]
        for mode, bn, bk, sc in configs:
            sc_np = np.asarray(sc, dtype=np.float64)
            if mode == 0:
                w_scaled = w_f64 * sc_np.reshape(())
            elif mode == 1:
                w_scaled = w_f64 * sc_np.reshape(N, 1)
            elif mode == 2:
                w_scaled = w_f64 * np.repeat(sc_np, bk, axis=-1)[:, :K]
            else:
                w_scaled = w_f64 * np.repeat(np.repeat(sc_np, bn, axis=-2), bk, axis=-1)[:N, :K]

            for M in (1, 4, 8, 24):
                x = (mx.random.normal((M, K)) * 0.25).astype(mx.float16)
                y = fp8_scaled_matmul(x, w_u32, sc, mode=mode, block_n=bn, block_k=bk, is_e5m2=is_e5m2)
                mx.eval(y)
                ref = np.asarray(x.astype(mx.float32), dtype=np.float64) @ w_scaled.T
                got = np.asarray(y.astype(mx.float32), dtype=np.float64)
                max_ref = max(1.0, float(np.max(np.abs(ref))))
                max_err = float(np.max(np.abs(got - ref)))
                assert np.all(np.isfinite(got))
                assert max_err <= 5e-3 * max_ref, f"e5m2={is_e5m2} mode={mode} M={M} err={max_err} ref={max_ref}"


def test_fp8_block_linear_and_switch_native_nax_and_pow2_repack():
    """Verify FP8BlockLinear & FP8BlockSwitchLinear hit MLX PR #5017 native fp8 and lossless pow2 mxfp8."""
    assert mlx_supports_native_fp8_block(), "Synced MLX build must support mode='fp8'"
    mx.random.seed(11)
    N, K = 256, 256
    w_u8 = mx.random.randint(0, 120, (N, K), dtype=mx.uint8)
    w_u32 = mx.view(w_u8, mx.uint32)

    # 1. Arbitrary float scales -> native MLX mode='fp8'
    lin = FP8BlockLinear(K, N)
    lin.weight = w_u32
    lin.scales = mx.array([[0.03, 0.07], [0.05, 0.09]], dtype=mx.float32)
    lin.finalize_weights()
    assert lin._use_native_fp8 is True
    assert lin._mxfp8_scales is None
    x = mx.random.normal((4, K)).astype(mx.bfloat16)
    y = lin(x)
    ref = mx.quantized_matmul(x, w_u32, lin.scales, None, transpose=True, group_size=128, bits=8, mode="fp8")
    mx.eval(y, ref)
    assert mx.array_equal(y, ref).item()

    # 2. Exact power-of-2 scales -> lossless zero-copy MXFP8 repack
    lin_p2 = FP8BlockLinear(K, N)
    lin_p2.weight = w_u32
    lin_p2.scales = mx.array([[0.25, 0.5], [0.125, 1.0]], dtype=mx.float32)
    e8m0 = try_repack_block128_scales_to_e8m0(lin_p2.scales, N, K)
    assert e8m0 is not None and e8m0.shape == (N, K // 32)
    lin_p2.finalize_weights()
    assert lin_p2._mxfp8_scales is not None
    y_p2 = lin_p2(x)
    ref_p2 = mx.quantized_matmul(x, w_u32, lin_p2.scales, None, transpose=True, group_size=128, bits=8, mode="fp8")
    mx.eval(y_p2, ref_p2)
    err = float(mx.max(mx.abs(y_p2.astype(mx.float32) - ref_p2.astype(mx.float32))).item())
    assert err <= 1e-1 * max(1.0, float(mx.max(mx.abs(ref_p2.astype(mx.float32))).item()))

    # 3. Routed MoE FP8BlockSwitchLinear
    E = 4
    sw = FP8BlockSwitchLinear(K, N, E)
    sw.weight = mx.view(mx.random.randint(0, 100, (E, N, K), dtype=mx.uint8), mx.uint32)
    sw.scales = mx.full((E, 2, 2), 0.03, dtype=mx.float32)
    sw.finalize_weights()
    assert sw._use_native_fp8 is True
    idx = mx.array([[0, 2], [1, 3]], dtype=mx.uint32)
    xe = mx.random.normal((2, 1, 1, K)).astype(mx.bfloat16)
    ye = sw(xe, idx)
    mx.eval(ye)
    assert ye.shape == (2, 2, 1, N)
    assert bool(mx.all(mx.isfinite(ye)).item())


def test_scaled_nvfp4_linear_and_switch_with_global_scales():
    mx.random.seed(19)
    K, N, E = 256, 128, 4
    w_f = (mx.random.normal((N, K)) * 0.5).astype(mx.bfloat16)
    wq, ws = mx.quantize(w_f, group_size=16, bits=4, mode="nvfp4")
    lin = ScaledNVFP4Linear(K, N)
    lin.weight = wq
    lin.scales = ws
    lin.global_scale = mx.array(0.25, dtype=mx.float32)
    x = mx.random.normal((3, K)).astype(mx.bfloat16)
    y = lin(x)
    ref = (mx.quantized_matmul(x, wq, ws, None, transpose=True, group_size=16, bits=4, mode="nvfp4") * 0.25).astype(x.dtype)
    mx.eval(y, ref)
    assert mx.array_equal(y, ref).item()

    sw = ScaledNVFP4SwitchLinear(K, N, E)
    w_ef = (mx.random.normal((E, N, K)) * 0.5).astype(mx.bfloat16)
    wq_e, ws_e = mx.quantize(w_ef, group_size=16, bits=4, mode="nvfp4")
    sw.weight = wq_e
    sw.scales = ws_e
    sw.global_scale = mx.array([0.25, 0.5, 0.75, 1.25], dtype=mx.float32)
    idx = mx.array([[0, 3], [1, 2]], dtype=mx.uint32)
    xe = mx.random.normal((2, 1, 1, K)).astype(mx.bfloat16)
    ye = sw(xe, idx)
    mx.eval(ye)
    assert ye.shape == (2, 2, 1, N)
    assert bool(mx.all(mx.isfinite(ye)).item())


def test_apply_universal_fp8_weights_binds_kv_scales_and_rewrites_modules(tmp_path: Path):
    """End-to-end check that apply_universal_fp8_weights binds k_scale/v_scale & strips input_scale."""

    class MiniAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(128, 128, bias=False)
            self.o_proj = nn.Linear(128, 128, bias=False)

    class MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = MiniAttn()

    bundle = tmp_path / "mini_fp8"
    bundle.mkdir()
    (bundle / "config.json").write_text(json.dumps({"model_type": "llama"}))
    _write_fake_safetensors(
        bundle / "model.safetensors",
        {
            "self_attn.q_proj.weight": ("F8_E4M3", [128, 128]),
            "self_attn.q_proj.weight_scale_inv": ("F32", [1, 1]),
            "self_attn.q_proj.input_scale": ("F32", [1]),
            "self_attn.o_proj.weight": ("F8_E5M2", [128, 128]),
            "self_attn.o_proj.weight_scale": ("F32", [128, 1]),
            "self_attn.k_scale": ("F32", [1]),
            "self_attn.v_scale": ("F32", [1]),
        },
    )
    profile = inspect_fp8_and_mixed_checkpoint(bundle)
    model = MiniModel()
    raw_weights = {
        "self_attn.q_proj.weight": mx.random.randint(0, 100, (128, 128), dtype=mx.uint8),
        "self_attn.q_proj.weight_scale_inv": mx.array([[0.03]], dtype=mx.float32),
        "self_attn.q_proj.input_scale": mx.array([0.5], dtype=mx.float32),
        "self_attn.o_proj.weight": mx.random.randint(0, 100, (128, 128), dtype=mx.uint8),
        "self_attn.o_proj.weight_scale": mx.full((128, 1), 0.04, dtype=mx.float32),
        "self_attn.k_scale": mx.array([0.125], dtype=mx.float32),
        "self_attn.v_scale": mx.array([0.25], dtype=mx.float32),
    }
    rewritten = apply_universal_fp8_weights(model, raw_weights, profile)
    model.load_weights(list(rewritten.items()), strict=True)
    counts = finalize_fp8_modules(model)
    assert isinstance(model.self_attn.q_proj, FP8BlockLinear)
    assert isinstance(model.self_attn.o_proj, FP8ScaledLinear)
    assert model.self_attn.o_proj.is_e5m2 is True
    assert float(model.self_attn._vmlx_k_scale.item()) == pytest.approx(0.125)
    assert float(model.self_attn._vmlx_v_scale.item()) == pytest.approx(0.25)
    assert counts["native_fp8_block"] == 1
    assert counts["metal_fp8_scaled"] == 1
    x = mx.random.normal((2, 128)).astype(mx.bfloat16)
    y = model.self_attn.o_proj(model.self_attn.q_proj(x))
    mx.eval(y)
    assert y.shape == (2, 128) and bool(mx.all(mx.isfinite(y)).item())


def test_mlx_native_mixed_mxfp8_plus_affine_defers_to_mlx_loader_and_fp8_embedding(tmp_path: Path):
    """Mixed MLX-packed mxfp8 + affine bundles expose ocp_mxfp8 profile while letting mlx_lm load overrides."""
    from vmlx_engine.metal.fp8_scaled import FP8Embedding, ScaledNVFP4Embedding

    mlx_bundle = tmp_path / "lfm_mxfp8_affine_mix"
    mlx_bundle.mkdir()
    (mlx_bundle / "config.json").write_text(
        json.dumps(
            {
                "model_type": "lfm2_moe",
                "quantization": {
                    "group_size": 32,
                    "bits": 8,
                    "mode": "mxfp8",
                    "model.layers.2.feed_forward.gate": {"group_size": 64, "bits": 8},
                },
            }
        )
    )
    _write_fake_safetensors(
        mlx_bundle / "model.safetensors",
        {
            "model.embed_tokens.weight": ("U32", [1024, 64]),
            "model.embed_tokens.scales": ("U8", [1024, 8]),
            "model.layers.2.feed_forward.gate.weight": ("U32", [32, 64]),
            "model.layers.2.feed_forward.gate.scales": ("BF16", [32, 4]),
            "model.layers.2.feed_forward.gate.biases": ("BF16", [32, 4]),
            "model.layers.2.feed_forward.switch_mlp.gate_proj.weight": ("U32", [32, 128, 64]),
            "model.layers.2.feed_forward.switch_mlp.gate_proj.scales": ("U8", [32, 128, 8]),
        },
    )
    prof = inspect_fp8_and_mixed_checkpoint(mlx_bundle)
    assert prof.weight_scheme == "ocp_mxfp8"
    assert prof.has_ocp_mxfp8 is True
    assert prof.is_mlx_native_checkpoint is True
    assert prof.needs_universal_fp8_loader is False

    # Also verify FP8Embedding & ScaledNVFP4Embedding lookup + tied as_linear
    emb = FP8Embedding(64, 128, mode=3, block_n=128, block_k=128)
    emb.weight = mx.view(mx.random.randint(0, 90, (64, 128), dtype=mx.uint8), mx.uint32)
    emb.scales = mx.array([[0.05]], dtype=mx.float32)
    emb.finalize_weights()
    ids = mx.array([[1, 5, 19]], dtype=mx.int32)
    h = emb(ids)
    logits = emb.as_linear(h)
    mx.eval(h, logits)
    assert h.shape == (1, 3, 128)
    assert logits.shape == (1, 3, 64)

    nv_emb = ScaledNVFP4Embedding(64, 128)
    wq, ws = mx.quantize(mx.random.normal((64, 128)).astype(mx.bfloat16), group_size=16, bits=4, mode="nvfp4")
    nv_emb.weight = wq
    nv_emb.scales = ws
    nv_emb.global_scale = mx.array(0.5, dtype=mx.float32)
    h_nv = nv_emb(ids)
    lg_nv = nv_emb.as_linear(h_nv)
    mx.eval(h_nv, lg_nv)
    assert h_nv.shape == (1, 3, 128)
    assert lg_nv.shape == (1, 3, 64)
