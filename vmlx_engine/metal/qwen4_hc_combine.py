"""Opt-in Qwen single-row residual combine with the stock rounding boundary.

Unlike a fused multiply-add, the product is rounded to the input dtype before
adding the residual. Projection, normalization and reduction math is untouched.
"""

import logging
import os
from functools import lru_cache

import mlx.core as mx

_OBSERVED = False


def exact_hc_combine_requested() -> bool:
    return os.environ.get("VMLX_QWEN4_EXACT_HC_COMBINE", "1").strip().lower() not in {
        "", "0", "false", "no", "off"
    }


_MAX_ROWS = 64


@lru_cache(maxsize=16)
def _kernel(streams: int, hidden: int):
    return mx.fast.metal_kernel(
        name=f"vmlx_qwen4_exact_hc_combine_v2_h{streams}_d{hidden}",
        input_names=["residual", "block", "inject"],
        output_names=["output"],
        source=f"""
            {{
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            uint i = thread_position_in_grid.x;
            uint r = thread_position_in_grid.y;
            if (i >= {streams * hidden}u) return;
            uint stream = i / {hidden}u;
            uint feature = i % {hidden}u;
            size_t out_idx = (size_t)r * {streams * hidden}u + i;
            T product = T(float(block[(size_t)r * {hidden}u + feature]) * float(inject[(size_t)r * {streams}u + stream]));
            output[out_idx] = T(float(residual[out_idx]) + float(product));
            }}
        """,
        ensure_row_contiguous=True,
    )


def exact_hc_combine(residual, block, inject, *, enabled: bool):
    """Return the exact 1..64-row (B*S) candidate, or None for the unchanged stock path."""
    if not enabled or residual.ndim != 3 or block.ndim != 3 or inject.ndim != 3:
        return None
    b, s, ch = residual.shape
    rows = int(b) * int(s)
    if b < 1 or not (1 <= rows <= _MAX_ROWS) or block.shape[:2] != (b, s) or inject.shape[:2] != (b, s):
        return None
    streams, hidden = int(inject.shape[-1]), int(block.shape[-1])
    if streams <= 0 or hidden <= 0 or ch != streams * hidden:
        return None
    if residual.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return None
    if block.dtype != residual.dtype or inject.dtype != residual.dtype:
        return None
    result = _kernel(streams, hidden)(
        inputs=[residual, block, inject],
        template=[("T", residual.dtype)],
        grid=(streams * hidden, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[tuple(residual.shape)],
        output_dtypes=[residual.dtype],
    )[0]
    global _OBSERVED
    if not _OBSERVED:
        logging.getLogger(__name__).info(
            "Qwen exact HC combine active: rows=%d streams=%d hidden=%d dtype=%s",
            rows, streams, hidden, residual.dtype,
        )
        _OBSERVED = True
    return result
