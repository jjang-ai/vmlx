# SPDX-License-Identifier: Apache-2.0
"""Pure Metal 3 multi-row BF16 GEMV for speculative verification (M = 2..10, M1-M5 Ultra).

Why:
  At M = 2..10 verify rows on wide BF16 projections (e.g. HY4-Flash 30 SWA layers:
  linear_gate 16384x3072, o_proj 3072x16384, q_b_proj 16384x1024), MLX's generic matmul
  switches from its bandwidth-optimal M=1 gemv (~1,050 GB/s on M5 Ultra) to a BM=64
  tiled gemm padded with 54..62 zero rows (~590-780 GB/s), wasting 3.5-6.0 ms per verify.

How:
  Reads each BF16 weight matrix ONCE across all R verify rows using coalesced 16-byte
  (vec<bfloat16_t, 4> x 2 = 8 bf16 elems/lane = 256 elems/simdgroup) loads and
  compile-time unrolled R_EXACT register accumulators (zero thread-local spills,
  zero MPP pipeline switches, bit-close FP32 accumulation).
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

_OFF_VALUES = {"0", "false", "off", "no"}

_BF16_MULTI_GEMV_SRC = r"""
  // Grid: (ceil(N / (4 * RPS)) * 128, 1, 1), TG: (128, 1, 1) -> 4 simdgroups, RPS rows/sg.
  // Reads weight ONCE across all R_EXACT rows (256 K-elements per inner step).
  const uint sg   = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row0 = threadgroup_position_in_grid.x * (4u * uint(RPS)) + sg * uint(RPS);
  if (row0 >= uint(N)) return;
  const uint r_valid = metal::min(uint(RPS), uint(N) - row0);

  float acc[R_EXACT][RPS];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) {
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < uint(RPS); ++p) {
      acc[r][p] = 0.0f;
    }
  }

  const device bfloat16_t* wbase = weight + (size_t)row0 * uint(K);
  const uint lane_k = lane * 8u;

  for (uint base = 0u; base < uint(K); base += 256u) {
    const uint k = base + lane_k;
    float4 xlo[R_EXACT];
    float4 xhi[R_EXACT];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < uint(R_EXACT); ++r) {
      const device bfloat16_t* xp = x + (size_t)r * uint(K) + k;
      xlo[r] = float4(*(const device vec<bfloat16_t, 4>*)(xp));
      xhi[r] = float4(*(const device vec<bfloat16_t, 4>*)(xp + 4u));
    }
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < uint(RPS); ++p) {
      if (p < r_valid) {
        const device bfloat16_t* wp = wbase + (size_t)p * uint(K) + k;
        float4 wlo = float4(*(const device vec<bfloat16_t, 4>*)(wp));
        float4 whi = float4(*(const device vec<bfloat16_t, 4>*)(wp + 4u));
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < uint(R_EXACT); ++r) {
          acc[r][p] += dot(xlo[r], wlo) + dot(xhi[r], whi);
        }
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) {
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < uint(RPS); ++p) {
      float s = simd_sum(acc[r][p]);
      if (lane == 0u && p < r_valid) {
        out[(size_t)r * uint(N) + row0 + p] = static_cast<bfloat16_t>(s);
      }
    }
  }
"""


@lru_cache(maxsize=64)
def _bf16_multi_gemv_kernel(r_exact: int, rps: int, K: int, N: int):
    return mx.fast.metal_kernel(
        name=f"vmlx_bf16_mgemv_r{r_exact}_p{rps}_k{K}_n{N}",
        input_names=["x", "weight"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_BF16_MULTI_GEMV_SRC,
        ensure_row_contiguous=True,
    )


def bf16_multi_gemv_enabled() -> bool:
    return os.environ.get("VMLX_BF16_MULTI_GEMV", "1").strip().lower() not in _OFF_VALUES


def bf16_multi_gemv(x: mx.array, weight: mx.array) -> Optional[mx.array]:
    """Multi-row BF16 GEMV: x [..., R, K] @ weight [N, K].T -> [..., R, N] for R = 2..10.

    Returns None when ineligible so callers fall back cleanly to `nn.Linear`.
    """
    if not bf16_multi_gemv_enabled():
        return None
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if weight.ndim != 2 or x.ndim < 2:
        return None
    if x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16:
        return None
    lead = x.shape[:-1]
    K = int(x.shape[-1])
    R = int(x.size) // K
    N = int(weight.shape[0])
    max_r = 8 if N >= 8192 else 7
    if (
        not (2 <= R <= max_r)
        or K != int(weight.shape[1])
        or (K % 256) != 0
        or (N % 8) != 0
        or N * K < 4_000_000
    ):
        return None
    rps = 2 if R <= 6 else 1
    n_tg = (N + 4 * rps - 1) // (4 * rps)
    out = _bf16_multi_gemv_kernel(R, rps, K, N)(
        inputs=[x.reshape(R, K), weight],
        template=[("R_EXACT", R), ("RPS", rps), ("K", K), ("N", N)],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, N)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(*lead, N)


def fast_bf16_linear(mod, x: mx.array) -> mx.array:
    """Drop-in wrapper for nn.Linear that routes M=2..10 wide BF16 verify through bf16_multi_gemv."""
    if type(mod) is nn.Linear and "bias" not in mod and x.dtype == mx.bfloat16 and mod.weight.dtype == mx.bfloat16:
        y = bf16_multi_gemv(x, mod.weight)
        if y is not None:
            return y
    return mod(x)
