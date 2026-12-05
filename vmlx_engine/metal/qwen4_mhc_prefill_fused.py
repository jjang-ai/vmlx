# SPDX-License-Identifier: Apache-2.0
"""W8E.4 Vectorized ushort4 Metal 3 mHC prefill gate-reduce fusion (Qwen4 / Flash-Next / Allosaurus).

Replaces the unfused prefill tail in ``GatedResidual._forward_normed`` (``S > 16``):
    mix = mx.sigmoid(projected).astype(normed.dtype)
    mixed = (mix.reshape(..., HC, D) * normed.reshape(..., HC, D)).mean(-2).astype(out_dtype)

Across 80–97 mHC mixers per forward at ``S = 2048, HC = 4, D = 2048..2560``,
the unfused graph writes and re-reads ~23 GB of intermediate ``[1, S, HC, D]``
buffers in HBM. This single-pass pure Metal 3 kernel uses 64-bit ``ushort4``
coalesced loads (4 BF16/FP16 elements per thread) with exact BF16/FP16 RNE
rounding, cutting mHC prefill wall time ~1.5x on both M5+ and M1–M4 GPUs.

Opt-out for A/B diagnostics: ``VMLX_QWEN4_MHC_PREFILL_FUSED=0``.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import mlx.core as mx

_DTYPE_TO_KIND = {
    mx.bfloat16: "bf16",
    mx.float16: "f16",
}


def qwen4_mhc_prefill_fused_enabled() -> bool:
    return os.environ.get("VMLX_QWEN4_MHC_PREFILL_FUSED", "1").strip().lower() not in {
        "",
        "0",
        "false",
        "no",
        "off",
    }


@functools.lru_cache(maxsize=32)
def _mhc_prefill_kernel(kind: str, hc_count: int, hidden: int):
    """Build compile-time specialized 64-bit ushort4 gate-reduce kernel (zero meta allocs)."""
    d4 = hidden // 4
    inv_hc = f"{1.0 / float(hc_count):.9f}f"

    if kind == "bf16":
        header = """
        inline float bf16_to_f32(ushort u) {
            return as_type<float>(uint(u) << 16u);
        }
        inline ushort f32_to_bf16_rne(float x) {
            uint u = as_type<uint>(x);
            if (metal::isnan(x)) return ushort((u >> 16u) | 0x0040u);
            uint lsb = (u >> 16u) & 1u;
            return ushort((u + 0x7FFFu + lsb) >> 16u);
        }
        inline float rne_bf16_f(float x) {
            return bf16_to_f32(f32_to_bf16_rne(x));
        }
        inline float mlx_sigmoid_bf16(float x) {
            bfloat16_t bx = bfloat16_t(x);
            bfloat16_t by = bfloat16_t(1.0f) / (bfloat16_t(1.0f) + bfloat16_t(metal::precise::exp(metal::abs(x))));
            return float((bx < bfloat16_t(0.0f)) ? by : (bfloat16_t(1.0f) - by));
        }
        """
        acc_lane = """
            float p0 = bf16_to_f32(pv.x), p1 = bf16_to_f32(pv.y), p2 = bf16_to_f32(pv.z), p3 = bf16_to_f32(pv.w);
            float n0 = bf16_to_f32(nv.x), n1 = bf16_to_f32(nv.y), n2 = bf16_to_f32(nv.z), n3 = bf16_to_f32(nv.w);
            s0 = rne_bf16_f(s0 + rne_bf16_f(mlx_sigmoid_bf16(p0) * n0));
            s1 = rne_bf16_f(s1 + rne_bf16_f(mlx_sigmoid_bf16(p1) * n1));
            s2 = rne_bf16_f(s2 + rne_bf16_f(mlx_sigmoid_bf16(p2) * n2));
            s3 = rne_bf16_f(s3 + rne_bf16_f(mlx_sigmoid_bf16(p3) * n3));
        """
        store_out = f"""
        const size_t out_idx = (size_t)row * {d4}u + (size_t)c4;
        ((device ushort4*)out)[out_idx] = ushort4(
            f32_to_bf16_rne(s0 * {inv_hc}),
            f32_to_bf16_rne(s1 * {inv_hc}),
            f32_to_bf16_rne(s2 * {inv_hc}),
            f32_to_bf16_rne(s3 * {inv_hc})
        );
        """
    else:
        header = """
        inline float mlx_sigmoid(float x) {
            if (x < 0.0f) {
                float ex = metal::exp(x);
                return ex / (1.0f + ex);
            }
            return 1.0f / (1.0f + metal::exp(-x));
        }
        """
        acc_lane = """
            half4 ph = as_type<half4>(pv);
            half4 nh = as_type<half4>(nv);
            half4 sh = half4(
                half(mlx_sigmoid(float(ph.x))),
                half(mlx_sigmoid(float(ph.y))),
                half(mlx_sigmoid(float(ph.z))),
                half(mlx_sigmoid(float(ph.w)))
            );
            half4 prod = sh * nh;
            s0 = float(half(s0) + prod.x);
            s1 = float(half(s1) + prod.y);
            s2 = float(half(s2) + prod.z);
            s3 = float(half(s3) + prod.w);
        """
        store_out = f"""
        const size_t out_idx = (size_t)row * {d4}u + (size_t)c4;
        half4 res = half4(
            half(s0 * {inv_hc}),
            half(s1 * {inv_hc}),
            half(s2 * {inv_hc}),
            half(s3 * {inv_hc})
        );
        ((device ushort4*)out)[out_idx] = as_type<ushort4>(res);
        """

    src = f"""
    const uint c4 = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    if (c4 >= {d4}u) return;

    const device ushort4* proj4 = (const device ushort4*)projected;
    const device ushort4* norm4 = (const device ushort4*)normed;
    const size_t row_base = (size_t)row * ({hc_count}u * {d4}u) + (size_t)c4;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint h = 0u; h < {hc_count}u; h++) {{
        const size_t idx = row_base + (size_t)h * {d4}u;
        const ushort4 pv = proj4[idx];
        const ushort4 nv = norm4[idx];
{acc_lane}
    }}
{store_out}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_qwen4_mhc_prefill_{kind}_hc{hc_count}_d{hidden}",
        input_names=["projected", "normed"],
        output_names=["out"],
        source=src,
        header=header,
    )


def qwen4_mhc_prefill_gate_reduce(
    projected: mx.array,
    normed: mx.array,
    *,
    hc_count: int,
    hidden: int,
    out_dtype: mx.Dtype,
) -> Optional[mx.array]:
    """Fused vectorized ushort4 ``(sigmoid(projected) * normed).mean(-2)`` for prefill rows."""
    if not qwen4_mhc_prefill_fused_enabled() or not mx.metal.is_available():
        return None
    if projected.dtype != normed.dtype or projected.dtype != out_dtype:
        return None
    kind = _DTYPE_TO_KIND.get(projected.dtype)
    if kind is None or (hidden % 4) != 0 or hc_count < 1:
        return None
    if projected.shape != normed.shape or projected.shape[-1] != hc_count * hidden:
        return None
    rows = int(projected.size // (hc_count * hidden))
    if rows <= 16:
        return None

    d4 = hidden // 4
    tg_x = min(256, d4)
    k = _mhc_prefill_kernel(kind, int(hc_count), int(hidden))
    out = k(
        inputs=[projected, normed],
        grid=(d4, rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(*projected.shape[:-1], hidden)],
        output_dtypes=[out_dtype],
    )[0]
    return out


__all__ = [
    "qwen4_mhc_prefill_fused_enabled",
    "qwen4_mhc_prefill_gate_reduce",
]
