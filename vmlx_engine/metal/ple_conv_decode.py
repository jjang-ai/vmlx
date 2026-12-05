"""Single-token Qwen4 PLE dilated-convolution/state-shift fusion."""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

_OBSERVED = False


_MAX_ROWS = 16


def fused_ple_conv_requested() -> bool:
    value = os.environ.get("VMLX_QWEN4_FUSED_PLE_CONV", "1").strip().lower()
    return value not in {"", "0", "false", "off", "no"}


@lru_cache(maxsize=32)
def _kernel(channels: int, kernel_size: int, dilation: int):
    state_length = (kernel_size - 1) * dilation
    source = f"""
        uint channel = thread_position_in_grid.x;
        if (channel >= {channels}u) return;

        const uint S = (uint)STEPS;
        constexpr uint K = {kernel_size}u;
        constexpr uint DIL = {dilation}u;
        constexpr uint SLEN = {state_length}u;
        float w[K];
        for (uint tap = 0u; tap < K; ++tap) {{
            w[tap] = float(weight[(size_t)channel * K + tap]);
        }}
        // full[p] = p < SLEN ? state[p] : token[p - SLEN]
        for (uint s = 0u; s < S; ++s) {{
            float acc = 0.0f;
            for (uint tap = 0u; tap < K; ++tap) {{
                uint pos = s + tap * DIL;
                float v = (pos < SLEN)
                    ? float(state[(size_t)pos * {channels}u + channel])
                    : float(token[(size_t)(pos - SLEN) * {channels}u + channel]);
                acc += v * w[tap];
            }}
            convolved[(size_t)s * {channels}u + channel] = T(acc / (1.0f + metal::exp(-acc)));
        }}
        for (uint p = 0u; p < SLEN; ++p) {{
            uint src = S + p;
            next_state[(size_t)p * {channels}u + channel] = (src < SLEN)
                ? state[(size_t)src * {channels}u + channel]
                : token[(size_t)(src - SLEN) * {channels}u + channel];
        }}
"""
    return mx.fast.metal_kernel(
        name=(
            f"vmlx_qwen4_ple_conv_v2_k{kernel_size}_d{dilation}_c{channels}"
        ),
        input_names=["state", "token", "weight"],
        output_names=["next_state", "convolved"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=source,
        ensure_row_contiguous=True,
    )


def qwen4_ple_conv_decode(
    x: mx.array,
    state: mx.array,
    weight: mx.array,
    *,
    dilation: int,
    enabled: bool | None = None,
) -> tuple[mx.array, mx.array] | None:
    """Return ``(silu(conv), next_state)`` for B=1, S=1..16 PLE decode/verify."""

    if enabled is None:
        enabled = fused_ple_conv_requested()
    if not enabled or x.ndim != 3 or int(x.shape[0]) != 1 or not (1 <= int(x.shape[1]) <= _MAX_ROWS):
        return None
    steps = int(x.shape[1])
    channels = int(x.shape[-1])
    if state.ndim != 3 or tuple(state.shape[:1]) != (1,):
        return None
    if weight.ndim != 2 or int(weight.shape[0]) != channels:
        return None
    kernel_size = int(weight.shape[1])
    if kernel_size < 2 or dilation < 1:
        return None
    state_length = (kernel_size - 1) * dilation
    if tuple(state.shape[1:]) != (state_length, channels):
        return None
    if x.dtype not in (mx.float16, mx.bfloat16):
        return None
    if state.dtype != x.dtype or weight.dtype != x.dtype:
        return None

    next_state, convolved = _kernel(channels, kernel_size, dilation)(
        inputs=[state, x, weight],
        template=[("T", x.dtype), ("STEPS", steps)],
        grid=(channels, 1, 1),
        threadgroup=(min(256, channels), 1, 1),
        output_shapes=[tuple(state.shape), tuple(x.shape)],
        output_dtypes=[x.dtype, x.dtype],
    )
    global _OBSERVED
    if not _OBSERVED:
        _OBSERVED = True
    return convolved, next_state


def qwen4_ple_conv_status() -> dict[str, object]:
    return {
        "installed": _OBSERVED,
        "observed_calls": int(_OBSERVED),
        "reason": None,
    }


__all__ = [
    "fused_ple_conv_requested",
    "qwen4_ple_conv_decode",
    "qwen4_ple_conv_status",
]
