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

import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn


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
                half = rows // 2
                wt = weight.T
                y = mx.concatenate([x2[:half] @ wt, x2[half:] @ wt], axis=0)
                return y.reshape(*lead, n)
    return x @ weight.T


def narrow_linear(module: Any, x: mx.array) -> mx.array:
    """Call dense ``nn.Linear`` (or fallback ``module(x)``), splitting ``M in 16..24`` narrow-N."""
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
                    half = rows // 2
                    wt = w.T
                    y = mx.concatenate([x2[:half] @ wt, x2[half:] @ wt], axis=0)
                    if "bias" in module:
                        y = y + module.bias
                    return y.reshape(*lead, n)
    return module(x)


__all__ = ["narrow_linear", "narrow_linear_split_enabled", "narrow_matmul"]
