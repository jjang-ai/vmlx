"""Single-token Qwen GDN depthwise-convolution/state-shift fusion.

Qwen4-Exp and the vendored Qwen3.5 hybrid runtime share the exact K4
depthwise-convolution/state layout, but keep separate selection flags and
runtime telemetry so a proof on one family never enables or attests the other.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

_OBSERVED = False
_QWEN35_OBSERVED = False


_MAX_ROWS = 16


def fused_gdn_conv_requested() -> bool:
    value = os.environ.get("VMLX_QWEN4_FUSED_GDN_CONV", "1").strip().lower()
    return value not in {"", "0", "false", "off", "no"}


def fused_qwen35_gdn_conv_requested() -> bool:
    value = os.environ.get("VMLX_QWEN35_FUSED_GDN_CONV", "1").strip().lower()
    return value not in {"", "0", "false", "off", "no"}


@lru_cache(maxsize=64)
def _kernel(channels: int, kernel_size: int, fuse_silu: bool):
    activation = (
        "(T)(acc / (1.0f + metal::exp(-acc)))" if fuse_silu else "(T)acc"
    )
    win = kernel_size - 1
    source = f"""
        uint channel = thread_position_in_grid.x;
        if (channel >= {channels}u) return;

        const uint S = (uint)STEPS;
        constexpr uint WIN = {win}u;
        constexpr uint K = {kernel_size}u;
        float w[K];
        for (uint tap = 0u; tap < K; ++tap) {{
            w[tap] = (float)weight[(size_t)channel * K + tap];
        }}
        float hist[WIN];
        for (uint tap = 0u; tap < WIN; ++tap) {{
            hist[tap] = (float)state[(size_t)tap * {channels}u + channel];
        }}
        for (uint s = 0u; s < S; ++s) {{
            float cur = (float)token[(size_t)s * {channels}u + channel];
            float acc = 0.0f;
            for (uint tap = 0u; tap < WIN; ++tap) {{
                acc += hist[tap] * w[tap];
            }}
            acc += cur * w[WIN];
            convolved[(size_t)s * {channels}u + channel] = {activation};
            for (uint tap = 0u; tap + 1u < WIN; ++tap) {{
                hist[tap] = hist[tap + 1u];
            }}
            if (WIN > 0u) hist[WIN - 1u] = cur;
        }}
        for (uint tap = 0u; tap < WIN; ++tap) {{
            next_state[(size_t)tap * {channels}u + channel] = (T)hist[tap];
        }}
"""
    return mx.fast.metal_kernel(
        name=(
            f"vmlx_qwen_gdn_conv_v2_k{kernel_size}_c{channels}_"
            f"{'silu' if fuse_silu else 'linear'}"
        ),
        input_names=["state", "token", "weight"],
        output_names=["next_state", "convolved"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=source,
        ensure_row_contiguous=True,
    )


def _gdn_conv_decode(
    qkv: mx.array,
    state: mx.array,
    weight: mx.array,
    *,
    enabled: bool,
    fuse_silu: bool,
) -> tuple[mx.array, mx.array] | None:
    """Return ``(silu(conv), next_state)`` for B=1, S=1..16 decode/verify."""

    if not enabled:
        return None
    if qkv.ndim != 3 or int(qkv.shape[0]) != 1 or not (1 <= int(qkv.shape[1]) <= _MAX_ROWS):
        return None
    steps = int(qkv.shape[1])
    channels = int(qkv.shape[-1])
    if state.ndim != 3 or tuple(state.shape[:1]) != (1,):
        return None
    kernel_size = int(state.shape[1]) + 1
    if kernel_size < 2 or int(state.shape[2]) != channels:
        return None
    if tuple(weight.shape) != (channels, kernel_size, 1):
        return None
    if qkv.dtype not in (mx.float16, mx.bfloat16):
        return None
    if state.dtype != qkv.dtype or weight.dtype != qkv.dtype:
        return None

    next_state, convolved = _kernel(channels, kernel_size, fuse_silu)(
        inputs=[state, qkv, weight],
        template=[("T", qkv.dtype), ("STEPS", steps)],
        grid=(channels, 1, 1),
        threadgroup=(min(256, channels), 1, 1),
        output_shapes=[tuple(state.shape), tuple(qkv.shape)],
        output_dtypes=[qkv.dtype, qkv.dtype],
    )
    activated = convolved if fuse_silu else convolved * mx.sigmoid(convolved)
    return activated, next_state


def qwen4_gdn_conv_decode(
    qkv: mx.array,
    state: mx.array,
    weight: mx.array,
    *,
    enabled: bool | None = None,
) -> tuple[mx.array, mx.array] | None:
    if enabled is None:
        enabled = fused_gdn_conv_requested()
    result = _gdn_conv_decode(
        qkv, state, weight, enabled=enabled, fuse_silu=True
    )
    if result is not None:
        global _OBSERVED
        _OBSERVED = True
    return result


def qwen35_gdn_conv_decode(
    qkv: mx.array,
    state: mx.array,
    weight: mx.array,
    *,
    enabled: bool | None = None,
) -> tuple[mx.array, mx.array] | None:
    if enabled is None:
        enabled = fused_qwen35_gdn_conv_requested()
    result = _gdn_conv_decode(
        qkv, state, weight, enabled=enabled, fuse_silu=False
    )
    if result is not None:
        global _QWEN35_OBSERVED
        _QWEN35_OBSERVED = True
    return result


def qwen4_gdn_conv_status() -> dict[str, object]:
    return {
        "installed": _OBSERVED,
        "observed_calls": int(_OBSERVED),
        "reason": None,
    }


def qwen35_gdn_conv_status() -> dict[str, object]:
    return {
        "installed": _QWEN35_OBSERVED,
        "observed_calls": int(_QWEN35_OBSERVED),
        "reason": None,
    }


__all__ = [
    "fused_gdn_conv_requested",
    "fused_qwen35_gdn_conv_requested",
    "qwen35_gdn_conv_decode",
    "qwen35_gdn_conv_status",
    "qwen4_gdn_conv_decode",
    "qwen4_gdn_conv_status",
]
