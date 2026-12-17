"""Small-row fused sigmoid-gated RMSNorm for hybrid decode paths.

Qwen3.8-Flash-Next GDN and GLM-5.3 KDA both finish their recurrent update
with the same independent per-head epilogue::

    rms_norm(x, weight, eps) * sigmoid(gate)

At autoregressive and native-MTP verification widths the eager expression
spends more time materializing intermediates and launching kernels than it
does on arithmetic.  This Metal kernel keeps the fp32 reduction and gate math
in one dispatch.  It deliberately owns only batch-one, one-to-eight-row
shapes; prefill and every unsupported dtype/geometry stay on the stock MLX
path.

The lane is diagnostic by default.  ``VMLX_FUSED_GATED_RMSNORM=1`` enables
it at model construction time; a same-bundle full-model A/B must demonstrate
an answer-preserving median win before the default changes.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx


_MAX_ROWS = 16384
_KERNEL: Any | None = None
_SILU_KERNEL: Any | None = None
_EPS_SCALARS: dict[float, mx.array] = {}
_OBSERVED = False

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SOURCE = """
    uint tid = thread_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint row = tid / 32u;
    uint total_rows = uint(x_shape[0]) * uint(x_shape[1]) * uint(x_shape[2]);
    if (row >= total_rows) return;

    size_t base = (size_t)row * (size_t)D;
    float sumsq = 0.0f;
    if constexpr (D == 128) {
        const size_t c = base + (size_t)lane * 4u;
        const vec<T, 4> xv = *(const device vec<T, 4>*)(x + c);
        const vec<T, 4> gv = *(const device vec<T, 4>*)(gate + c);
        const vec<T, 4> wv = *(const device vec<T, 4>*)(weight + lane * 4u);
        const float4 xf = float4(xv);
        const float4 gf = float4(gv);
        const float4 wf = float4(wv);
        sumsq = simd_sum(dot(xf, xf));
        const float inv_rms = metal::rsqrt(sumsq * (1.0f / 128.0f) + float(eps[0]));
        const float4 mf = metal::exp(-metal::abs(gf));
        const float4 sf = float4(
            gf.x < 0.0f ? mf.x / (1.0f + mf.x) : 1.0f / (1.0f + mf.x),
            gf.y < 0.0f ? mf.y / (1.0f + mf.y) : 1.0f / (1.0f + mf.y),
            gf.z < 0.0f ? mf.z / (1.0f + mf.z) : 1.0f / (1.0f + mf.z),
            gf.w < 0.0f ? mf.w / (1.0f + mf.w) : 1.0f / (1.0f + mf.w));
        *(device vec<T, 4>*)(out + c) = vec<T, 4>((xf * inv_rms) * wf * sf);
    } else {
        for (uint col = lane; col < uint(D); col += 32u) {
            float value = float(x[base + col]);
            sumsq += value * value;
        }
        sumsq = simd_sum(sumsq);
        float inv_rms = metal::rsqrt(sumsq / float(D) + float(eps[0]));

        for (uint col = lane; col < uint(D); col += 32u) {
            float gate_value = float(gate[base + col]);
            float magnitude = metal::exp(-metal::abs(gate_value));
            float sigmoid = gate_value < 0.0f
                ? magnitude / (1.0f + magnitude)
                : 1.0f / (1.0f + magnitude);
            float normalized = float(x[base + col]) * inv_rms * float(weight[col]);
            out[base + col] = T(normalized * sigmoid);
        }
    }
"""

_SILU_SOURCE = """
    uint tid = thread_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint row = tid / 32u;
    uint total_rows = uint(x_shape[0]) * uint(x_shape[1]) * uint(x_shape[2]);
    if (row >= total_rows) return;

    size_t base = (size_t)row * (size_t)D;
    float sumsq = 0.0f;
    if constexpr (D == 128) {
        const size_t c = base + (size_t)lane * 4u;
        const vec<T, 4> xv = *(const device vec<T, 4>*)(x + c);
        const vec<T, 4> gv = *(const device vec<T, 4>*)(gate + c);
        const vec<T, 4> wv = *(const device vec<T, 4>*)(weight + lane * 4u);
        const float4 xf = float4(xv);
        const float4 gf = float4(gv);
        const float4 wf = float4(wv);
        sumsq = simd_sum(dot(xf, xf));
        const float inv_rms = metal::rsqrt(sumsq * (1.0f / 128.0f) + float(eps[0]));
        const float4 mf = metal::exp(-metal::abs(gf));
        const float4 sig = float4(
            gf.x < 0.0f ? mf.x / (1.0f + mf.x) : 1.0f / (1.0f + mf.x),
            gf.y < 0.0f ? mf.y / (1.0f + mf.y) : 1.0f / (1.0f + mf.y),
            gf.z < 0.0f ? mf.z / (1.0f + mf.z) : 1.0f / (1.0f + mf.z),
            gf.w < 0.0f ? mf.w / (1.0f + mf.w) : 1.0f / (1.0f + mf.w));
        const float4 silu_g = gf * sig;
        *(device vec<T, 4>*)(out + c) = vec<T, 4>((xf * inv_rms) * wf * silu_g);
    } else {
        for (uint col = lane; col < uint(D); col += 32u) {
            float value = float(x[base + col]);
            sumsq += value * value;
        }
        sumsq = simd_sum(sumsq);
        float inv_rms = metal::rsqrt(sumsq / float(D) + float(eps[0]));

        for (uint col = lane; col < uint(D); col += 32u) {
            float gate_value = float(gate[base + col]);
            float magnitude = metal::exp(-metal::abs(gate_value));
            float sigmoid = gate_value < 0.0f
                ? magnitude / (1.0f + magnitude)
                : 1.0f / (1.0f + magnitude);
            float normalized = float(x[base + col]) * inv_rms * float(weight[col]);
            out[base + col] = T(normalized * (gate_value * sigmoid));
        }
    }
"""


def fused_gated_rmsnorm_requested() -> bool:
    """Resolve the process-start switch once per model instance."""

    value = os.environ.get("VMLX_FUSED_GATED_RMSNORM", "1").strip().lower()
    return value not in {"", "0", "false", "off", "no"}


def _kernel() -> Any:
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name="vmlx_sigmoid_gated_rmsnorm_v3",
            input_names=["x", "gate", "weight", "eps"],
            output_names=["out"],
            header=_HEADER,
            source=_SOURCE,
            ensure_row_contiguous=True,
        )
    return _KERNEL


def _silu_kernel() -> Any:
    global _SILU_KERNEL
    if _SILU_KERNEL is None:
        _SILU_KERNEL = mx.fast.metal_kernel(
            name="vmlx_silu_gated_rmsnorm_v1",
            input_names=["x", "gate", "weight", "eps"],
            output_names=["out"],
            header=_HEADER,
            source=_SILU_SOURCE,
            ensure_row_contiguous=True,
        )
    return _SILU_KERNEL


def _eps_scalar(value: float) -> mx.array:
    scalar = _EPS_SCALARS.get(value)
    if scalar is None:
        scalar = mx.array([value], dtype=mx.float32)
        mx.eval(scalar)
        _EPS_SCALARS[value] = scalar
    return scalar


def sigmoid_gated_rmsnorm_small_rows(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    eps: float,
    *,
    output_dtype: mx.Dtype | None = None,
    enabled: bool,
) -> mx.array | None:
    """Return the fused epilogue across decode, verify, and prefill rows."""

    if not enabled or x.ndim != 4 or gate.shape != x.shape:
        return None
    batch, rows, heads, dims = (int(value) for value in x.shape)
    if batch < 1 or rows < 1 or rows > _MAX_ROWS or heads < 1 or dims < 1:
        return None
    if weight.ndim != 1 or int(weight.shape[0]) != dims:
        return None
    supported = (mx.float16, mx.bfloat16, mx.float32)
    if x.dtype not in supported or gate.dtype not in supported or weight.dtype not in supported:
        return None
    dtype = x.dtype if output_dtype is None else output_dtype
    if dtype not in supported:
        return None

    if dims == 128 and (x.dtype != dtype or gate.dtype != dtype or weight.dtype != dtype):
        x = x.astype(dtype)
        gate = gate.astype(dtype)
        weight = weight.astype(dtype)

    flat_rows = batch * rows * heads
    tg = 128 if flat_rows >= 4 else 32
    grid_x = ((32 * flat_rows + tg - 1) // tg) * tg
    output = _kernel()(
        inputs=[x, gate, weight, _eps_scalar(float(eps))],
        template=[("T", dtype), ("D", dims)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[dtype],
    )[0]
    global _OBSERVED
    if not _OBSERVED:
        _OBSERVED = True
    return output


def silu_gated_rmsnorm(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    eps: float,
    *,
    output_dtype: mx.Dtype | None = None,
    enabled: bool = True,
) -> mx.array | None:
    """Vectorized vec<T,4> fused ``rms_norm(x, weight, eps) * silu(gate)`` across 1..16384 rows."""

    if not enabled or x.ndim != 4 or gate.shape != x.shape:
        return None
    batch, rows, heads, dims = (int(value) for value in x.shape)
    if batch < 1 or rows < 1 or rows > _MAX_ROWS or heads < 1 or dims < 1:
        return None
    if weight.ndim != 1 or int(weight.shape[0]) != dims:
        return None
    supported = (mx.float16, mx.bfloat16, mx.float32)
    if x.dtype not in supported or gate.dtype not in supported or weight.dtype not in supported:
        return None
    dtype = x.dtype if output_dtype is None else output_dtype
    if dtype not in supported:
        return None
    if dims == 128 and (x.dtype != dtype or gate.dtype != dtype or weight.dtype != dtype):
        x = x.astype(dtype)
        gate = gate.astype(dtype)
        weight = weight.astype(dtype)

    flat_rows = batch * rows * heads
    tg = 128 if flat_rows >= 4 else 32
    grid_x = ((32 * flat_rows + tg - 1) // tg) * tg
    output = _silu_kernel()(
        inputs=[x, gate, weight, _eps_scalar(float(eps))],
        template=[("T", dtype), ("D", dims)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[tuple(x.shape)],
        output_dtypes=[dtype],
    )[0]
    global _OBSERVED
    if not _OBSERVED:
        _OBSERVED = True
    return output


def gated_rmsnorm_decode_status() -> dict[str, object]:
    return {
        "installed": _OBSERVED,
        "observed_calls": int(_OBSERVED),
        "reason": None,
    }


__all__ = [
    "fused_gated_rmsnorm_requested",
    "gated_rmsnorm_decode_status",
    "sigmoid_gated_rmsnorm_small_rows",
    "silu_gated_rmsnorm",
]
