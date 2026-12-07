# SPDX-License-Identifier: Apache-2.0
"""Occupancy-preserving dispatch for narrow-output dense projections at small batch sizes.

On Apple Silicon GPUs, MLX's dense ``matmul`` transitions at ``M >= 16`` from its
high-occupancy split-K GEMV to a tiled ``BN=64`` GEMM. For narrow-output projections
(``N <= 512``, ``K >= 1024``) — such as hyper-connection down-projections, MoE routers,
and sparse-attention indexers — ``ceil(N / 64) <= 8`` tiles severely under-occupy
40-to-80-core GPUs when ``16 <= M <= 24``. Splitting the input into two ``<= 12``-row
halves keeps MLX on its split-K GEMV path with exact arithmetic and zero extra memory.
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn


_NARROW_MULTI_GEMV_SRC = r"""
  // Single-dispatch weight-first zero-spill uint4 (8x f16/bf16) multi-GEMV for M in 16..24,
  // narrow N <= 512, K % 256 == 0: reads W ONCE instead of 2x split GEMV + concat!
  const uint sgi  = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row  = threadgroup_position_in_grid.x * uint(NSG) + sgi;
  if (row >= uint(N)) return;

  const uint KW8 = uint(K) >> 3;
  float acc[R_EXACT];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) acc[r] = 0.0f;

  const device uint4* w_row = reinterpret_cast<const device uint4*>(w) + size_t(row) * KW8;
  const device uint4* x_u4  = reinterpret_cast<const device uint4*>(x);

  for (uint k8 = 0u; k8 < KW8; k8 += 32u) {
    const uint4 wr = w_row[k8 + lane];
    const float4 w0 = float4(as_type<vec<T, 4>>(wr.xy));
    const float4 w1 = float4(as_type<vec<T, 4>>(wr.zw));
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < uint(R_EXACT); ++r) {
      const uint4 xr = x_u4[size_t(r) * KW8 + k8 + lane];
      acc[r] += dot(w0, float4(as_type<vec<T, 4>>(xr.xy)))
              + dot(w1, float4(as_type<vec<T, 4>>(xr.zw)));
    }
  }

  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) {
    float tot = simd_sum(acc[r]);
    if (lane == 0u) {
      out[size_t(r) * uint(N) + row] = T(tot);
    }
  }
"""


@lru_cache(maxsize=64)
def _narrow_multi_gemv_kernel(r_exact: int, nsg: int, k: int, n: int, dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_narrow_u4_gemv_r{r_exact}_s{nsg}_k{k}_n{n}_{dn}",
        input_names=["x", "w"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_NARROW_MULTI_GEMV_SRC,
        ensure_row_contiguous=True,
    )


def _narrow_multi_gemv(x2: mx.array, weight: mx.array, rows: int, n: int, k: int) -> mx.array | None:
    if (k % 256) != 0 or not (16 <= rows <= 24) or not mx.metal.is_available():
        return None
    dn = "f16" if x2.dtype == mx.float16 else "bf16"
    nsg = 2
    n_tg = (n + nsg - 1) // nsg
    return _narrow_multi_gemv_kernel(rows, nsg, k, n, dn)(
        inputs=[x2, weight],
        template=[("T", x2.dtype), ("R_EXACT", rows), ("NSG", nsg), ("K", k), ("N", n)],
        grid=(n_tg * (nsg * 32), 1, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x2.dtype],
    )[0]


def narrow_linear_split_enabled() -> bool:
    return os.environ.get("VMLX_NARROW_LINEAR_SPLIT", "1").strip().lower() not in {
        "", "0", "false", "no", "off",
    }


def _should_split_narrow(rows: int, n: int, k: int, dtype: mx.Dtype) -> bool:
    if not (16 <= rows <= 24 and 1 <= n <= 512 and k >= 1024):
        return False
    if dtype not in (mx.float16, mx.bfloat16):
        return False
    if not narrow_linear_split_enabled():
        return False
    return mx.default_device() == mx.gpu


def narrow_matmul(x: mx.array, weight: mx.array) -> mx.array:
    """Evaluate ``x @ weight.T`` while avoiding the ``M in 16..24`` narrow-N tiled cliff."""
    if x.ndim >= 2 and weight.ndim == 2:
        k = int(x.shape[-1])
        n = int(weight.shape[0])
        rows = int(x.size) // k if k > 0 else 0
        if _should_split_narrow(rows, n, k, x.dtype) and weight.dtype == x.dtype:
            from .row_exact_qmv import row_exact_scope_active

            if not row_exact_scope_active():
                lead = x.shape[:-1]
                x2 = x.reshape(rows, k)
                fused = _narrow_multi_gemv(x2, weight, rows, n, k)
                if fused is not None:
                    return fused.reshape(*lead, n)
                half = rows // 2
                wt = weight.T
                y = mx.concatenate([x2[:half] @ wt, x2[half:] @ wt], axis=0)
                return y.reshape(*lead, n)
    return x @ weight.T


def narrow_linear(module: Any, x: mx.array) -> mx.array:
    """Call dense ``nn.Linear`` (or fallback ``module(x)``), replacing ``M in 16..24`` narrow-N cliff."""
    if type(module) is nn.Linear and x.ndim >= 2:
        w = module.weight
        if w.ndim == 2:
            k = int(x.shape[-1])
            n = int(w.shape[0])
            rows = int(x.size) // k if k > 0 else 0
            if _should_split_narrow(rows, n, k, x.dtype) and w.dtype == x.dtype:
                from .row_exact_qmv import row_exact_scope_active

                if not row_exact_scope_active():
                    lead = x.shape[:-1]
                    x2 = x.reshape(rows, k)
                    fused = _narrow_multi_gemv(x2, w, rows, n, k)
                    if fused is not None:
                        if "bias" in module:
                            fused = fused + module.bias
                        return fused.reshape(*lead, n)
                    half = rows // 2
                    wt = w.T
                    y = mx.concatenate([x2[:half] @ wt, x2[half:] @ wt], axis=0)
                    if "bias" in module:
                        y = y + module.bias
                    return y.reshape(*lead, n)
    return module(x)


__all__ = ["narrow_linear", "narrow_linear_split_enabled", "narrow_matmul"]
