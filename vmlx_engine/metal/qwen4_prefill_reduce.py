"""Experimental FP16 Flash prefill epilogue; native projections are unchanged."""

from __future__ import annotations

import copy
import functools
import importlib.metadata
import os

import mlx.core as mx
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchGLU,
    _gather_sort,
)


_STATUS = {
    "observation": "submitted_only",
    "dispatch_calls": 0,
    "dispatched_rows": 0,
    "maximum_rows": 0,
}


def status() -> dict:
    """Detached process-lifetime submission metadata, not GPU completion."""
    return {**copy.deepcopy(_STATUS), "requested": requested()}


def _record_submission(switch, x, scores, output):
    rows = x.size // 2560
    _STATUS.update(
        dispatch_calls=_STATUS["dispatch_calls"] + 1,
        dispatched_rows=_STATUS["dispatched_rows"] + rows,
        maximum_rows=max(_STATUS["maximum_rows"], rows),
        last_rows=rows,
        last_input_dtype=str(x.dtype),
        last_score_dtype=str(scores.dtype),
        last_output_dtype=str(output.dtype),
        projections={
            name: {"bits": getattr(switch, name).bits,
                   "group_size": getattr(switch, name).group_size}
            for name in ("up_proj", "gate_proj", "down_proj")
        },
    )


def requested() -> bool:
    return os.environ.get("VMLX_QWEN4_PREFILL_REDUCE", "1").strip().lower() not in {
        "", "0", "false", "no", "off"
    }


def _available() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


@functools.lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_prefill_reduce_v2",
        input_names=["Y", "INV", "S"],
        output_names=["OUT"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        compile_options={"math_mode": "safe"},
        source=r"""
const uint i = thread_position_in_grid.x;
if (i >= (uint)ROWS * (uint)H) return;
const uint row = i / (uint)H, col = i % (uint)H;
float acc = 0.0f;
for (uint route = 0u; route < (uint)TOP_K; ++route) {
    const uint source = INV[(size_t)row * (uint)TOP_K + route];
    if (source >= (uint)ROWS * (uint)TOP_K) { OUT[i] = T(NAN); return; }
    acc += float(Y[(size_t)source * (uint)H + col]) * float(S[(size_t)row * (uint)TOP_K + route]);
}
OUT[i] = T(acc);
""",
        ensure_row_contiguous=True,
    )


def weighted_unsort(y, inverse, scores, *, hidden: int = 2560, top_k: int = 10):
    """Internal sorted-down ABI; callers establish bounds before projecting."""
    rows = scores.size // top_k
    return _kernel()(
        inputs=[y, inverse.astype(mx.uint32), scores],
        template=[("T", scores.dtype), ("ROWS", rows), ("H", hidden), ("TOP_K", top_k)],
        grid=(rows * hidden, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*scores.shape[:-1], hidden)],
        output_dtypes=[scores.dtype],
    )[0]


def prefill_reduce(switch, x, indices, scores):
    """Return candidate weighted output, or None before any tensor operation.

    Only the default native affine SwitchGLU route is admitted. Decode, custom
    JANGH, training, mixed activation dtypes and unknown layouts stay native.
    """
    if not requested() or not _available():
        return None
    if type(switch) is not SwitchGLU or switch.training or x.ndim not in (2, 3):
        return None
    hidden = int(x.shape[-1])
    top_k = int(indices.shape[-1]) if indices.ndim == x.ndim else 0
    if (
        hidden not in (2048, 2560)
        or top_k not in (8, 10)
        or x.size // hidden <= 32
        or x.size >= 2**31
        or x.dtype not in (mx.float16, mx.bfloat16)
        or indices.shape != (*x.shape[:-1], top_k)
        or indices.dtype not in (mx.int32, mx.uint32)
        or scores.shape != indices.shape
        or scores.dtype != x.dtype
    ):
        return None
    inter = int(getattr(switch.gate_proj, "output_dims", 0))
    if inter <= 0:
        return None
    for projection, input_dims, output_dims in (
        (switch.up_proj, hidden, inter),
        (switch.gate_proj, hidden, inter),
        (switch.down_proj, inter, hidden),
    ):
        if (
            type(projection) is not QuantizedSwitchLinear
            or projection.mode != "affine"
            or "bias" in projection
            or projection.weight.dtype != mx.uint32
            or projection.weight.ndim != 3
            or projection.input_dims != input_dims
            or projection.output_dims != output_dims
            or projection.scales.dtype != x.dtype
            or projection.biases is None
            or projection.biases.dtype != x.dtype
        ):
            return None
    expanded, sorted_ids, inverse = _gather_sort(mx.expand_dims(x, (-2, -3)), indices)
    up = switch.up_proj(expanded, sorted_ids, sorted_indices=True)
    gate = switch.gate_proj(expanded, sorted_ids, sorted_indices=True)
    down = switch.down_proj(
        switch.activation(up, gate), sorted_ids, sorted_indices=True
    )
    output = weighted_unsort(down, inverse, scores, hidden=hidden, top_k=top_k)
    _record_submission(switch, x, scores, output)
    return output
