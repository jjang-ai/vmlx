# SPDX-License-Identifier: Apache-2.0
"""High-performance native FP8 and scaled NVFP4 linear / MoE modules on Apple Silicon.

Execution hierarchy (fastest verified native path first):
1. Lossless zero-copy power-of-2 block-128 E4M3 -> MLX ``mxfp8`` (no weight copy,
   only expanding the tiny ``[N/128, K/128]`` scale grid to E8M0 ``[N, K/32]``).
2. MLX native ``mode="fp8"`` (``ml-explore/mlx#5017`` + M5 NAX ``fp_qmm_t_nax`` /
   ``fp_qmv_nax`` / ``fp_qmv_fast`` / ``fp_gather_qmm_t_nax`` / ``fp_gather_qmm_rhs_nax``)
   for arbitrary-float-scale ``[128, 128]`` E4M3 dense and routed MoE weights.
3. Vectorized Metal ``mx.fast.metal_kernel`` kernels (inspired by TREX Wave F1-A
   ``scaled_float.metal``) with 16-byte ``uint4`` loads, 4-stream FMA unrolling,
   single scale apply per block/row/tensor, and multi-row decode (M=1..8) for:
   - per-channel FP8 (E4M3 & IEEE E5M2),
   - per-tensor FP8 (E4M3 & IEEE E5M2),
   - row-wise group FP8 ``[1, bk]`` (``bk in {32, 64, 128, 256}``, E4M3 & E5M2),
   - arbitrary block FP8 when ``K % 128 != 0`` or on older MLX builds lacking ``mode="fp8"``.
4. Universal ``ScaledNVFP4Linear`` & ``ScaledNVFP4SwitchLinear`` wrapping native MLX
   ``mode="nvfp4"`` (``group_size=16, bits=4``) with exact per-tensor / per-expert
   ``weight_scale_2`` or ``1 / weight_global_scale`` epilogue scaling.
"""
from __future__ import annotations

import logging
import math
from functools import lru_cache
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def mlx_supports_native_fp8_block() -> bool:
    """Probe once whether the active MLX runtime supports ``mode="fp8"`` (PR #5017)."""
    try:
        x = mx.zeros((1, 128), dtype=mx.bfloat16)
        w = mx.zeros((128, 32), dtype=mx.uint32)
        s = mx.ones((1, 1), dtype=mx.float32)
        y = mx.quantized_matmul(x, w, s, None, transpose=True, group_size=128, bits=8, mode="fp8")
        mx.eval(y)
        return y.shape == (1, 128)
    except Exception:
        return False


def try_repack_block128_scales_to_e8m0(scales: mx.array, n: int, k: int) -> Optional[mx.array]:
    """If every block-128 scale is a positive finite exact power of 2 in E8M0 range,
    return a lossless ``uint8`` E8M0 scale array of shape ``(..., n, k // 32)``; else None.

    Weight bytes are NEVER copied: the caller reuses the exact same ``uint32`` E4M3 buffer
    with MLX ``mode="mxfp8"``. Mirrors TREX Wave F1-A ``try_repack_fp8_128_to_mxfp8``.
    """
    if k % 32 != 0:
        return None
    s_np = np.asarray(scales.astype(mx.float32))
    if s_np.size == 0 or not np.all(np.isfinite(s_np)) or not np.all(s_np > 0.0):
        return None
    bits = s_np.view(np.uint32)
    # Exact IEEE-754 float32 power of 2 has zero mantissa bits (bits & 0x7FFFFF == 0)
    # and exponent in [1, 254] (all representable in E8M0 with bias 127).
    if np.any((bits & 0x007FFFFF) != 0):
        return None
    exps = (bits >> 23) & 0xFF
    if np.any((exps == 0) | (exps == 255)):
        return None
    e8m0_blocks = exps.astype(np.uint8)  # [..., ceil(N/128), ceil(K/128)]
    # Repeat each [128, 128] block into [128, 4] group-32 tiles and slice to exact (n, k // 32).
    rep_n = np.repeat(e8m0_blocks, 128, axis=-2)[..., :n, :]
    rep_nk = np.repeat(rep_n, 4, axis=-1)[..., :, : k // 32]
    return mx.array(np.ascontiguousarray(rep_nk), dtype=mx.uint8)


# ---------------------------------------------------------------------------
# Vectorized Metal kernels for general FP8 (E4M3 & E5M2) layouts
# ---------------------------------------------------------------------------

_FP8_DECODE_HEADER = r"""
inline float4 decode_e4m3x4(uint packed) {
  uint4 u = uint4(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu, (packed >> 24) & 0xFFu);
  uint4 mag = u & 127u;
  float4 normal = as_type<float4>((mag << 20) + uint4(120u << 23));
  float4 sub = float4(mag & 7u) * (1.0f / 512.0f);
  float4 val = select(normal, sub, mag < 8u);
  val = select(val, float4(NAN), mag == 127u);
  return as_type<float4>(as_type<uint4>(val) | ((u & 128u) << 24));
}

inline float4 decode_e5m2x4(uint packed) {
  uint4 u = uint4(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu, (packed >> 24) & 0xFFu);
  uint4 sign = (u & 128u) << 24;
  uint4 exp5 = (u >> 2) & 31u;
  uint4 man2 = u & 3u;
  // Normal: bias 15 -> 127 (+112)
  float4 normal = as_type<float4>(sign | ((exp5 + 112u) << 23) | (man2 << 21));
  // Subnormal: exp5 == 0 -> man2 * 2^-16
  float4 sub = as_type<float4>(as_type<uint4>(float4(man2) * (1.0f / 65536.0f)) | sign);
  // Inf/NaN: exp5 == 31
  float4 special = as_type<float4>(sign | uint4(0x7F800000u) | (man2 << 21));
  float4 val = select(normal, sub, exp5 == 0u);
  return select(val, special, exp5 == 31u);
}

inline float4 decode_fp8x4(uint packed, bool is_e5m2) {
  return is_e5m2 ? decode_e5m2x4(packed) : decode_e4m3x4(packed);
}
"""

# Multi-row (M=1..8) vectorized FP8 matvec: reads each weight row ONCE across all M rows,
# using 16-byte uint4 loads (16 FP8 bytes/lane = 512 weights per SIMD iteration) with 4 FMA streams.
_FP8_MV_SRC = r"""
  constexpr uint ROWS = ROWS_V;
  constexpr uint BK = BK_V;
  constexpr uint BN = BN_V;
  constexpr bool IS_E5M2 = E5M2_V;
  constexpr uint MODE = MODE_V; // 0=tensor, 1=channel, 2=row_group, 3=block2d

  const uint n_idx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint N = params[0];
  const uint K = params[1];
  const uint SK = params[2];
  if (n_idx >= N) return;

  const uint K_u32 = K >> 2;
  const size_t w_base = (size_t)n_idx * K_u32;

  float acc[ROWS];
  #pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r) acc[r] = 0.0f;

  if constexpr (MODE == 0 || MODE == 1) {
    // Per-tensor or per-channel: ZERO scale reads inside K loop; multiply once at epilogue.
    uint k4 = lane * 4u; // uint32 index (4 uint32 = 16 FP8 elements per lane)
    for (; k4 + 3u < K_u32; k4 += 128u) {
      float4 w0 = decode_fp8x4(w[w_base + k4], IS_E5M2);
      float4 w1 = decode_fp8x4(w[w_base + k4 + 1u], IS_E5M2);
      float4 w2 = decode_fp8x4(w[w_base + k4 + 2u], IS_E5M2);
      float4 w3 = decode_fp8x4(w[w_base + k4 + 3u], IS_E5M2);
      uint col = k4 << 2;
      #pragma clang loop unroll(full)
      for (uint r = 0; r < ROWS; ++r) {
        size_t x_off = (size_t)r * K + col;
        float4 x0 = float4(x[x_off], x[x_off + 1u], x[x_off + 2u], x[x_off + 3u]);
        float4 x1 = float4(x[x_off + 4u], x[x_off + 5u], x[x_off + 6u], x[x_off + 7u]);
        float4 x2 = float4(x[x_off + 8u], x[x_off + 9u], x[x_off + 10u], x[x_off + 11u]);
        float4 x3 = float4(x[x_off + 12u], x[x_off + 13u], x[x_off + 14u], x[x_off + 15u]);
        acc[r] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
      }
    }
    // Tail for K not multiple of 512 (still multiple of 4)
    for (uint t = (K_u32 & ~127u) + lane; t < K_u32; t += 32u) {
      float4 wv = decode_fp8x4(w[w_base + t], IS_E5M2);
      uint col = t << 2;
      #pragma clang loop unroll(full)
      for (uint r = 0; r < ROWS; ++r) {
        size_t x_off = (size_t)r * K + col;
        float4 xv = float4(x[x_off], x[x_off + 1u], x[x_off + 2u], x[x_off + 3u]);
        acc[r] += dot(xv, wv);
      }
    }
    float s = (MODE == 0) ? float(scales[0]) : float(scales[n_idx]);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
      float v = simd_sum(acc[r]) * s;
      if (lane == 0u) y[(size_t)r * N + n_idx] = static_cast<T>(v);
    }
  } else {
    // Block or row-group FP8: accumulate unscaled within each BK block, scale once per block.
    const uint s_row = (MODE == 2) ? n_idx : (n_idx / BN);
    const size_t sc_base = (size_t)s_row * SK;
    const uint blk_u32 = BK >> 2;
    for (uint b_idx = 0; b_idx < SK; ++b_idx) {
      const uint start_u32 = b_idx * blk_u32;
      const uint end_u32 = min(start_u32 + blk_u32, K_u32);
      float blk_acc[ROWS];
      #pragma clang loop unroll(full)
      for (uint r = 0; r < ROWS; ++r) blk_acc[r] = 0.0f;
      for (uint u = start_u32 + lane; u < end_u32; u += 32u) {
        float4 wv = decode_fp8x4(w[w_base + u], IS_E5M2);
        uint col = u << 2;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < ROWS; ++r) {
          size_t x_off = (size_t)r * K + col;
          float4 xv = float4(x[x_off], x[x_off + 1u], x[x_off + 2u], x[x_off + 3u]);
          blk_acc[r] += dot(xv, wv);
        }
      }
      float s = float(scales[sc_base + b_idx]);
      #pragma clang loop unroll(full)
      for (uint r = 0; r < ROWS; ++r) {
        acc[r] += blk_acc[r] * s;
      }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
      float v = simd_sum(acc[r]);
      if (lane == 0u) y[(size_t)r * N + n_idx] = static_cast<T>(v);
    }
  }
"""


_FP8_DEQUANT_SRC = r"""
  constexpr bool IS_E5M2 = E5M2_V;
  constexpr uint MODE = MODE_V;
  constexpr uint BN = BN_V;
  constexpr uint BK = BK_V;

  const uint u = thread_position_in_grid.x;
  const uint n_idx = thread_position_in_grid.y;
  const uint N = params[0];
  const uint K_u32 = params[1] >> 2;
  const uint SK = params[2];
  if (n_idx >= N || u >= K_u32) return;

  float4 wv = decode_fp8x4(w[(size_t)n_idx * K_u32 + u], IS_E5M2);
  float s;
  if constexpr (MODE == 0) {
    s = float(scales[0]);
  } else if constexpr (MODE == 1) {
    s = float(scales[n_idx]);
  } else {
    uint s_row = (MODE == 2) ? n_idx : (n_idx / BN);
    uint s_col = (u << 2) / BK;
    s = float(scales[(size_t)s_row * SK + s_col]);
  }
  wv *= s;
  device T* dst = out + (size_t)n_idx * (K_u32 << 2) + (u << 2);
  dst[0] = static_cast<T>(wv.x);
  dst[1] = static_cast<T>(wv.y);
  dst[2] = static_cast<T>(wv.z);
  dst[3] = static_cast<T>(wv.w);
"""


@lru_cache(maxsize=None)
def _fp8_mv_kernel(rows: int, mode: int, bn: int, bk: int, is_e5m2: bool):
    src = (
        _FP8_MV_SRC.replace("ROWS_V", str(rows))
        .replace("MODE_V", str(mode))
        .replace("BN_V", str(max(1, bn)))
        .replace("BK_V", str(max(4, bk)))
        .replace("E5M2_V", "true" if is_e5m2 else "false")
    )
    return mx.fast.metal_kernel(
        name=f"vmlx_fp8_mv_r{rows}_m{mode}_bn{bn}_bk{bk}_{'e5m2' if is_e5m2 else 'e4m3'}",
        input_names=["x", "w", "scales", "params"],
        output_names=["y"],
        source=src,
        header=_FP8_DECODE_HEADER,
    )


@lru_cache(maxsize=None)
def _fp8_dequant_kernel(mode: int, bn: int, bk: int, is_e5m2: bool):
    src = (
        _FP8_DEQUANT_SRC.replace("MODE_V", str(mode))
        .replace("BN_V", str(max(1, bn)))
        .replace("BK_V", str(max(4, bk)))
        .replace("E5M2_V", "true" if is_e5m2 else "false")
    )
    return mx.fast.metal_kernel(
        name=f"vmlx_fp8_dq_m{mode}_bn{bn}_bk{bk}_{'e5m2' if is_e5m2 else 'e4m3'}",
        input_names=["w", "scales", "params"],
        output_names=["out"],
        source=src,
        header=_FP8_DECODE_HEADER,
    )


@lru_cache(maxsize=16)
def _unit_mxfp8_scales(n: int, k: int) -> mx.array:
    """Shared E8M0=1.0 (exponent 127) scale array so per-tensor/per-channel E4M3 prefill
    hits hardware M5 NAX `mode='mxfp8'` with zero `[N, K]` BF16 dequant buffer spike."""
    s = mx.full((n, k // 32), 127, dtype=mx.uint8)
    mx.eval(s)
    return s


def fp8_scaled_matmul(
    x: mx.array,
    w_u32: mx.array,
    scales_f32: mx.array,
    *,
    mode: int,
    block_n: int,
    block_k: int,
    is_e5m2: bool = False,
) -> mx.array:
    """Fast FP8 matmul ``x @ dequant(w, scales).T`` across decode (M=1..8) and prefill (M>8).

    ``mode``: 0=per-tensor, 1=per-channel, 2=row-group [1, bk], 3=2D block [bn, bk].
    """
    lead = x.shape[:-1]
    k = int(x.shape[-1])
    n = int(w_u32.shape[0])
    m = int(math.prod(lead)) if lead else 1
    x2 = x.reshape(m, k)
    sk = int(scales_f32.shape[-1]) if scales_f32.ndim >= 2 else 1

    if mx.metal.is_available() and k % 4 == 0 and 1 <= m <= 8:
        kern = _fp8_mv_kernel(m, mode, block_n, block_k, is_e5m2)
        params = mx.array([n, k, sk], dtype=mx.uint32)
        n_groups = (n + 3) // 4
        y2 = kern(
            inputs=[x2, w_u32, scales_f32.reshape(-1), params],
            template=[("T", x.dtype)],
            grid=(n_groups * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[x.dtype],
        )[0]
        return y2.reshape(*lead, n)

    # Zero-dequant hardware M5 NAX `mxfp8` prefill for per-tensor & per-channel E4M3 (BF16/FP32):
    # avoids materializing any `[N, K]` dequantized weight matrix (saves up to 1.2 GiB on lm_head!).
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and not is_e5m2
        and mode in (0, 1)
        and k % 32 == 0
        and x.dtype in (mx.bfloat16, mx.float32)
    ):
        unit_s = _unit_mxfp8_scales(n, k)
        y2 = mx.quantized_matmul(
            x2, w_u32, unit_s, None, transpose=True, group_size=32, bits=8, mode="mxfp8"
        )
        s_out = scales_f32.reshape(1, 1 if mode == 0 else n).astype(x.dtype)
        return (y2 * s_out).reshape(*lead, n)

    # Large-M prefill: dequantize directly in Metal into activation dtype and hit M5 NAX dense GEMM.
    if mx.metal.is_available() and k % 4 == 0:
        dq = _fp8_dequant_kernel(mode, block_n, block_k, is_e5m2)
        params = mx.array([n, k, sk], dtype=mx.uint32)
        k_u32 = k // 4
        w_mat = dq(
            inputs=[w_u32, scales_f32.reshape(-1), params],
            template=[("T", x.dtype)],
            grid=(k_u32, n, 1),
            threadgroup=(min(256, k_u32), 1, 1),
            output_shapes=[(n, k)],
            output_dtypes=[x.dtype],
        )[0]
        return (x2 @ w_mat.T).reshape(*lead, n)

    # Pure-MLX fallback (non-Metal / tiny K)
    w_bytes = mx.view(w_u32, mx.uint8).reshape(n, k)
    if not is_e5m2 and hasattr(mx, "from_fp8"):
        w_f = mx.from_fp8(w_bytes, dtype=mx.float32)
    else:
        w_f = _cpu_decode_fp8(w_bytes, is_e5m2=is_e5m2)
    if mode == 0:
        w_f = w_f * scales_f32.reshape(())
    elif mode == 1:
        w_f = w_f * scales_f32.reshape(n, 1)
    else:
        s_rep = mx.repeat(scales_f32, block_k, axis=-1)[:, :k]
        if mode == 3:
            s_rep = mx.repeat(s_rep, block_n, axis=-2)[:n, :]
        w_f = w_f * s_rep
    return (x2 @ w_f.astype(x.dtype).T).reshape(*lead, n)


def _cpu_decode_fp8(u8: mx.array, *, is_e5m2: bool) -> mx.array:
    arr = np.asarray(u8, dtype=np.uint8)
    u = arr.astype(np.uint32)
    sign = (u & 128) << 24
    if not is_e5m2:
        mag = u & 127
        normal = ((mag << 20) + (120 << 23)).view(np.float32)
        sub = (mag & 7).astype(np.float32) * (1.0 / 512.0)
        val = np.where(mag < 8, sub, normal)
        val = np.where(mag == 127, np.nan, val)
        out = (val.view(np.uint32) | sign).view(np.float32)
    else:
        exp5 = (u >> 2) & 31
        man2 = u & 3
        normal = (sign | ((exp5 + 112) << 23) | (man2 << 21)).view(np.float32)
        sub = ((man2.astype(np.float32) * (1.0 / 65536.0)).view(np.uint32) | sign).view(np.float32)
        special = (sign | 0x7F800000 | (man2 << 21)).view(np.float32)
        out = np.where(exp5 == 0, sub, np.where(exp5 == 31, special, normal))
    return mx.array(out, dtype=mx.float32)


# ---------------------------------------------------------------------------
# Drop-in MLX nn.Module replacements for FP8 & Scaled NVFP4
# ---------------------------------------------------------------------------


class FP8BlockLinear(nn.Module):
    """Block-scaled [128, 128] E4M3 Linear powered by MLX PR #5017 + M5 NAX (zero load dequant)."""

    is_fp8_linear = True

    def __init__(self, input_dims: int, output_dims: int, *, bias: bool = False):
        super().__init__()
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.group_size = 128
        self.bits = 8
        self.mode = "fp8"
        self.weight = mx.zeros((output_dims, input_dims // 4), dtype=mx.uint32)
        self.scales = mx.ones((math.ceil(output_dims / 128), math.ceil(input_dims / 128)), dtype=mx.float32)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.bfloat16)
        self._mxfp8_scales: Optional[mx.array] = None
        self._native_fp8_checked = False
        self._use_native_fp8 = False
        self.freeze()

    def finalize_weights(self) -> None:
        """Promote lossless power-of-2 scales to zero-copy MXFP8, else select MLX native mode='fp8'."""
        if self.weight.dtype == mx.uint8:
            self.weight = mx.view(self.weight, mx.uint32)
        e8m0 = try_repack_block128_scales_to_e8m0(self.scales, self.output_dims, self.input_dims)
        if e8m0 is not None:
            self._mxfp8_scales = e8m0
            self.mode = "mxfp8"
            self.group_size = 32
        else:
            self._use_native_fp8 = (self.input_dims % 128 == 0) and mlx_supports_native_fp8_block()
        self._native_fp8_checked = True

    def __call__(self, x: mx.array) -> mx.array:
        if not self._native_fp8_checked:
            self.finalize_weights()
        if self._mxfp8_scales is not None:
            y = mx.quantized_matmul(
                x, self.weight, self._mxfp8_scales, None, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
        elif self._use_native_fp8:
            y = mx.quantized_matmul(
                x, self.weight, self.scales, None, transpose=True, group_size=128, bits=8, mode="fp8"
            )
        else:
            y = fp8_scaled_matmul(
                x, self.weight, self.scales.astype(mx.float32), mode=3, block_n=128, block_k=128, is_e5m2=False
            )
        if "bias" in self:
            y = y + self.bias
        return y


class FP8BlockSwitchLinear(nn.Module):
    """Block-scaled [128, 128] E4M3 routed MoE SwitchLinear using MLX PR #5017 + M5 NAX gather_qmm."""

    is_fp8_switch_linear = True

    def __init__(self, input_dims: int, output_dims: int, num_experts: int, *, bias: bool = False):
        super().__init__()
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.num_experts = int(num_experts)
        self.group_size = 128
        self.bits = 8
        self.mode = "fp8"
        self.weight = mx.zeros((num_experts, output_dims, input_dims // 4), dtype=mx.uint32)
        self.scales = mx.ones(
            (num_experts, math.ceil(output_dims / 128), math.ceil(input_dims / 128)),
            dtype=mx.float32,
        )
        if bias:
            self.bias = mx.zeros((num_experts, output_dims), dtype=mx.bfloat16)
        self._mxfp8_scales: Optional[mx.array] = None
        self._native_fp8_checked = False
        self._use_native_fp8 = False
        self.freeze()

    def finalize_weights(self) -> None:
        if self.weight.dtype == mx.uint8:
            self.weight = mx.view(self.weight, mx.uint32)
        e8m0 = try_repack_block128_scales_to_e8m0(self.scales, self.output_dims, self.input_dims)
        if e8m0 is not None:
            self._mxfp8_scales = e8m0
            self.mode = "mxfp8"
            self.group_size = 32
        else:
            self._use_native_fp8 = (self.input_dims % 128 == 0) and mlx_supports_native_fp8_block()
        self._native_fp8_checked = True

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        if not self._native_fp8_checked:
            self.finalize_weights()
        if self._mxfp8_scales is not None:
            y = mx.gather_qmm(
                x,
                self.weight,
                self._mxfp8_scales,
                None,
                rhs_indices=indices,
                transpose=True,
                group_size=32,
                bits=8,
                mode="mxfp8",
                sorted_indices=sorted_indices,
            )
        elif self._use_native_fp8:
            y = mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                None,
                rhs_indices=indices,
                transpose=True,
                group_size=128,
                bits=8,
                mode="fp8",
                sorted_indices=sorted_indices,
            )
        else:
            # Fallback per-expert dispatch for unaligned-K or older MLX
            outs = []
            flat_x = x.reshape(-1, self.input_dims)
            flat_idx = indices.reshape(-1).tolist()
            for r, e in enumerate(flat_idx):
                outs.append(
                    fp8_scaled_matmul(
                        flat_x[r : r + 1],
                        self.weight[e],
                        self.scales[e].astype(mx.float32),
                        mode=3,
                        block_n=128,
                        block_k=128,
                    )
                )
            y = mx.concatenate(outs, axis=0).reshape(*x.shape[:-1], self.output_dims)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[indices], -2)
        return y


class FP8ScaledLinear(nn.Module):
    """General FP8 Linear for per-tensor, per-channel, row-wise [1, bk], and E5M2 checkpoints."""

    is_fp8_linear = True

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        mode: int,
        block_n: int,
        block_k: int,
        is_e5m2: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.fp8_mode = int(mode)  # 0=tensor, 1=channel, 2=row_group, 3=block2d
        self.block_n = int(block_n)
        self.block_k = int(block_k)
        self.is_e5m2 = bool(is_e5m2)
        self.weight = mx.zeros((output_dims, input_dims // 4), dtype=mx.uint32)
        if mode == 0:
            s_shape = (1,)
        elif mode == 1:
            s_shape = (output_dims, 1)
        elif mode == 2:
            s_shape = (output_dims, math.ceil(input_dims / max(1, block_k)))
        else:
            s_shape = (math.ceil(output_dims / max(1, block_n)), math.ceil(input_dims / max(1, block_k)))
        self.scales = mx.ones(s_shape, dtype=mx.float32)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.bfloat16)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        w = mx.view(self.weight, mx.uint32) if self.weight.dtype == mx.uint8 else self.weight
        y = fp8_scaled_matmul(
            x,
            w,
            self.scales.astype(mx.float32),
            mode=self.fp8_mode,
            block_n=self.block_n,
            block_k=self.block_k,
            is_e5m2=self.is_e5m2,
        )
        if "bias" in self:
            y = y + self.bias
        return y


class ScaledNVFP4Linear(nn.QuantizedLinear):
    """Native MLX NVFP4 Linear with optional ModelOpt ``weight_scale_2`` or CT ``1 / weight_global_scale``."""

    def __init__(self, input_dims: int, output_dims: int, *, bias: bool = False):
        super().__init__(input_dims, output_dims, bias=bias, group_size=16, bits=4, mode="nvfp4")
        self.global_scale = mx.ones((), dtype=mx.float32)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.quantized_matmul(
            x, self.weight, self.scales, None, transpose=True, group_size=16, bits=4, mode="nvfp4"
        )
        y = (y * self.global_scale).astype(y.dtype)
        if "bias" in self:
            y = y + self.bias
        return y


def _build_scaled_nvfp4_switch_linear_cls():
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    class _ScaledNVFP4SwitchLinear(QuantizedSwitchLinear):
        """Native MLX NVFP4 SwitchLinear with per-expert ``global_scale`` ([E] F32 post-multiply)."""

        def __init__(self, input_dims: int, output_dims: int, num_experts: int, *, bias: bool = False):
            super().__init__(
                input_dims, output_dims, num_experts, bias=bias, group_size=16, bits=4, mode="nvfp4"
            )
            self.global_scale = mx.ones((num_experts,), dtype=mx.float32)
            self.freeze()

        def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
            y = super().__call__(x, indices, sorted_indices=sorted_indices)
            gs = self.global_scale[indices]
            while gs.ndim < y.ndim:
                gs = mx.expand_dims(gs, axis=-1)
            return (y * gs).astype(y.dtype)

    return _ScaledNVFP4SwitchLinear


_SCALED_NVFP4_SWITCH_CLS = None


def ScaledNVFP4SwitchLinear(input_dims: int, output_dims: int, num_experts: int, *, bias: bool = False):
    global _SCALED_NVFP4_SWITCH_CLS
    if _SCALED_NVFP4_SWITCH_CLS is None:
        _SCALED_NVFP4_SWITCH_CLS = _build_scaled_nvfp4_switch_linear_cls()
    return _SCALED_NVFP4_SWITCH_CLS(input_dims, output_dims, num_experts, bias=bias)


class ScaledNVFP4Embedding(nn.QuantizedEmbedding):
    """Native MLX NVFP4 Embedding + tied `as_linear` with global float scale."""

    def __init__(self, num_embeddings: int, dims: int):
        super().__init__(num_embeddings, dims, group_size=16, bits=4, mode="nvfp4")
        self.global_scale = mx.ones((), dtype=mx.float32)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        y = super().__call__(x)
        return (y * self.global_scale).astype(y.dtype)

    def as_linear(self, x: mx.array) -> mx.array:
        y = super().as_linear(x)
        return (y * self.global_scale).astype(y.dtype)


class FP8Embedding(nn.Module):
    """Compact FP8 Embedding supporting both token lookup and tied `as_linear` on M5 NAX."""

    is_fp8_embedding = True

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        *,
        mode: int = 3,
        block_n: int = 128,
        block_k: int = 128,
        is_e5m2: bool = False,
    ):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.dims = int(dims)
        self.fp8_mode = int(mode)
        self.block_n = int(block_n)
        self.block_k = int(block_k)
        self.is_e5m2 = bool(is_e5m2)
        self.weight = mx.zeros((num_embeddings, dims // 4), dtype=mx.uint32)
        if mode == 0:
            s_shape = (1,)
        elif mode == 1:
            s_shape = (num_embeddings, 1)
        elif mode == 2:
            s_shape = (num_embeddings, math.ceil(dims / max(1, block_k)))
        else:
            s_shape = (math.ceil(num_embeddings / max(1, block_n)), math.ceil(dims / max(1, block_k)))
        self.scales = mx.ones(s_shape, dtype=mx.float32)
        self._mxfp8_scales: Optional[mx.array] = None
        self._use_native_fp8 = False
        self._checked = False
        self.freeze()

    def finalize_weights(self) -> None:
        if self.weight.dtype == mx.uint8:
            self.weight = mx.view(self.weight, mx.uint32)
        if self.fp8_mode == 3 and self.block_n == 128 and self.block_k == 128 and not self.is_e5m2:
            e8m0 = try_repack_block128_scales_to_e8m0(self.scales, self.num_embeddings, self.dims)
            if e8m0 is not None:
                self._mxfp8_scales = e8m0
            else:
                self._use_native_fp8 = (self.dims % 128 == 0) and mlx_supports_native_fp8_block()
        self._checked = True

    def __call__(self, x: mx.array) -> mx.array:
        w = mx.view(self.weight, mx.uint32) if self.weight.dtype == mx.uint8 else self.weight
        w_rows = w[x]
        u8 = mx.view(w_rows, mx.uint8).reshape(*x.shape, self.dims)
        if not self.is_e5m2 and hasattr(mx, "from_fp8"):
            emb = mx.from_fp8(u8, dtype=mx.float32)
        else:
            emb = _cpu_decode_fp8(u8, is_e5m2=self.is_e5m2)
        sc = self.scales.astype(mx.float32)
        if self.fp8_mode == 0:
            emb = emb * sc.reshape(())
        elif self.fp8_mode == 1:
            emb = emb * sc.reshape(self.num_embeddings)[x][..., None]
        elif self.fp8_mode == 2:
            s_g = sc[x]
            emb = emb * mx.repeat(s_g, self.block_k, axis=-1)[..., : self.dims]
        else:
            s_g = sc[x // max(1, self.block_n)]
            emb = emb * mx.repeat(s_g, self.block_k, axis=-1)[..., : self.dims]
        return emb.astype(mx.bfloat16)

    def as_linear(self, x: mx.array) -> mx.array:
        if not self._checked:
            self.finalize_weights()
        if self._mxfp8_scales is not None:
            return mx.quantized_matmul(
                x, self.weight, self._mxfp8_scales, None, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
        if self._use_native_fp8:
            return mx.quantized_matmul(
                x, self.weight, self.scales, None, transpose=True, group_size=128, bits=8, mode="fp8"
            )
        return fp8_scaled_matmul(
            x,
            self.weight,
            self.scales.astype(mx.float32),
            mode=self.fp8_mode,
            block_n=self.block_n,
            block_k=self.block_k,
            is_e5m2=self.is_e5m2,
        )
