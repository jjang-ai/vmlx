# SPDX-License-Identifier: Apache-2.0
"""Tests for universal M1-M5 + M5 NAX diffusion/video Metal megakernels & TiledVAEDecode."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from vmlx_engine.metal.diffusion_fastpath import (
    cached_3d_rope_cos_sin,
    fused_adaln_gate_residual,
    fused_adaln_modulate,
    fused_split_geglu,
    fused_split_swiglu,
    install_tiled_vae_decode,
    optimize_diffusion_model,
    should_use_tiled_vae,
    tiled_vae_decode,
)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_fused_split_swiglu_and_geglu_parity(dtype: mx.Dtype) -> None:
    mx.random.seed(1)
    x = (mx.random.normal((2, 64, 512)) * 0.5).astype(dtype)
    g, u = mx.split(x, 2, axis=-1)

    got_swi = fused_split_swiglu(x)
    ref_swi = nn.silu(g) * u
    got_ge = fused_split_geglu(x)
    ref_ge = nn.gelu_approx(g) * u
    mx.eval(got_swi, ref_swi, got_ge, ref_ge)

    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(mx.max(mx.abs(got_swi.astype(mx.float32) - ref_swi.astype(mx.float32))).item()) < tol
    assert float(mx.max(mx.abs(got_ge.astype(mx.float32) - ref_ge.astype(mx.float32))).item()) < tol


@pytest.mark.parametrize("dtype,mod_seq", [(mx.bfloat16, 1), (mx.float16, 1), (mx.bfloat16, 32), (mx.float32, 1)])
def test_fused_adaln_modulate_and_gate_residual_parity(dtype: mx.Dtype, mod_seq: int) -> None:
    mx.random.seed(7 + mod_seq)
    B, S, C = 2, 32, 256
    x = (mx.random.normal((B, S, C)) * 0.4).astype(dtype)
    res = (mx.random.normal((B, S, C)) * 0.4).astype(dtype)
    shift = (mx.random.normal((B, mod_seq, C)) * 0.2).astype(dtype)
    scale = (mx.random.normal((B, mod_seq, C)) * 0.2).astype(dtype)
    gate = (mx.random.normal((B, mod_seq, C)) * 0.2).astype(dtype)

    got_mod = fused_adaln_modulate(x, shift, scale)
    ref_mod = x * (1.0 + scale) + shift
    got_res = fused_adaln_gate_residual(res, x, gate)
    ref_res = res + gate * x
    mx.eval(got_mod, ref_mod, got_res, ref_res)

    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(mx.max(mx.abs(got_mod.astype(mx.float32) - ref_mod.astype(mx.float32))).item()) < tol
    assert float(mx.max(mx.abs(got_res.astype(mx.float32) - ref_res.astype(mx.float32))).item()) < tol


def test_cached_3d_rope_cos_sin_shapes_and_caching() -> None:
    cos1, sin1 = cached_3d_rope_cos_sin(4, 8, 8, dim_t=32, dim_h=48, dim_w=48, dtype=mx.bfloat16)
    cos2, sin2 = cached_3d_rope_cos_sin(4, 8, 8, dim_t=32, dim_h=48, dim_w=48, dtype=mx.bfloat16)
    assert cos1.shape == (4 * 8 * 8, 64)
    assert sin1.shape == (4 * 8 * 8, 64)
    assert cos1 is cos2 and sin1 is sin2


def test_tiled_vae_decode_seamless_identity_and_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Linear 2x upscaling stub (exact seam check: tiled output must equal direct output!)
    def fake_decode(z: mx.array) -> mx.array:
        # NCHW [B, C, H, W] -> repeat 2x spatially
        return mx.repeat(mx.repeat(z, 2, axis=2), 2, axis=3)

    mx.random.seed(19)
    latents = mx.random.normal((1, 4, 48, 48)).astype(mx.float32)
    ref = fake_decode(latents)
    got = tiled_vae_decode(fake_decode, latents, tile_latent_size=24, overlap_latent=4, scale_factor=2)
    mx.eval(ref, got)
    assert got.shape == ref.shape
    assert float(mx.max(mx.abs(ref - got)).item()) < 1e-5

    # Policy check: > 1024px auto-enables; <= 1024px on 64+ GB Mac stays off; 16 GB Mac enables > 512px
    monkeypatch.delenv("VMLX_TILED_VAE", raising=False)
    assert should_use_tiled_vae(256, 256, scale_factor=8) is True  # 2048px
    monkeypatch.setenv("VMLX_EMULATE_WORKING_SET_MB", "10922")
    assert should_use_tiled_vae(128, 128, scale_factor=8) is True  # 1024px on 16GB Mac
    assert should_use_tiled_vae(64, 64, scale_factor=8) is False   # 512px on 16GB Mac


def test_optimize_diffusion_model_fuses_generic_dit_mlp_and_wraps_vae() -> None:
    class _MiniGeGLUMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = "gelu"
            self.gate_proj = nn.Linear(64, 128, bias=False)
            self.up_proj = nn.Linear(64, 128, bias=False)
            self.down_proj = nn.Linear(128, 64, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))

    class _FakeVAE:
        def decode(self, z):
            return z

    class _FakeDiTPipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = _MiniGeGLUMLP()
            self.vae = _FakeVAE()

    pipe = _FakeDiTPipeline()
    x = mx.random.normal((1, 16, 64)).astype(mx.bfloat16)
    ref = pipe.dit(x)
    mx.eval(ref)

    stats = optimize_diffusion_model(pipe, model_class="MiniMaxH3")
    assert stats["swiglu_fused"] == 1
    assert stats["tiled_vae"] == 1
    assert getattr(pipe.vae, "_vmlx_tiled_vae_wrapped", False) is True

    got = pipe.dit(x)
    mx.eval(got)
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) < 5e-2
