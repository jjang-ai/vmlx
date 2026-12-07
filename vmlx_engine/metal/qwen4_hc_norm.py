"""Guarded FP16/BF16 HC residual combine followed by grouped native-order RMS.

Fused boundary: the pending HC residual combine is read inside the norm
kernel across 1..16 rows and any hidden dimension divisible by 4 (up to 4096).
Reduction adapted from Apple MLX rms_norm.metal and normalization.cpp:
N_READS=4, H/4 threads per (row, stream), two SIMD sums, precise rsqrt,
activation-dtype norm output before the affine norm weight multiply.

Apple reduction license (MIT): Copyright (c) 2023-2024 Apple Inc.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from functools import lru_cache
import logging
import math
import os

import mlx.core as mx


_MAX_ROWS = 8192


def hc_combine_norm_requested():
    return os.environ.get("VMLX_QWEN4_HC_COMBINE_NORM", "1").strip().lower() not in {
        "", "0", "false", "no", "off"
    }


@lru_cache(maxsize=1)
def _compatible_runtime():
    """Pure Metal 2.4+ kernel works on Apple Silicon GPUs with MLX >= 0.32.2."""
    import importlib.metadata
    try:
        version = importlib.metadata.version("mlx")
        parts = tuple(int(p) for p in version.split(".")[:3] if p.isdigit())
        device = str(mx.device_info().get("device_name") or "")
        return parts >= (0, 32, 2) and mx.metal.is_available() and ("Apple M" in device)
    except (importlib.metadata.PackageNotFoundError, RuntimeError):
        return False


def hc_combine_norm_eligible(residual, block, inject, weight, *, eps, group_size):
    """Metadata-only admission; supports B*S in 1..8192 for decode, verify, and prefill."""
    r_shape = getattr(residual, "shape", ())
    b_shape = getattr(block, "shape", ())
    i_shape = getattr(inject, "shape", ())
    w_shape = getattr(weight, "shape", ())
    if len(r_shape) != 3 or len(b_shape) != 3 or len(i_shape) != 3 or len(w_shape) != 1:
        return False
    b, s, ch = r_shape
    rows = int(b) * int(s)
    streams = int(i_shape[-1])
    if b < 1 or not (1 <= rows <= _MAX_ROWS) or streams < 1 or streams > 8:
        return False
    if group_size <= 0 or group_size % 4 != 0 or (group_size // 4) > 1024:
        return False
    if ch != streams * group_size:
        return False
    if b_shape != (b, s, group_size) or i_shape != (b, s, streams):
        return False
    if w_shape != (ch,):
        return False
    dtype = residual.dtype
    if dtype not in (mx.float16, mx.bfloat16):
        return False
    if block.dtype != dtype or inject.dtype != dtype or weight.dtype != dtype:
        return False
    return isinstance(eps, (int, float)) and math.isfinite(eps) and eps >= 0


_SOURCE = r'''
    {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    constexpr uint N_READS = 4u;
    uint group = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;
    uint feature = lid * N_READS;
    size_t row_ch = (size_t)row * (uint(C) * uint(H));
    size_t base = row_ch + (size_t)group * uint(H) + feature;
    size_t w_base = (size_t)group * uint(H) + feature;
    size_t blk_base = (size_t)row * uint(H) + feature;
    float inj_val = float(inject[(size_t)row * uint(C) + group]);
    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[32];
    const vec<T, 4> bv = *(const device vec<T, 4>*)(block + blk_base);
    const vec<T, 4> rv = *(const device vec<T, 4>*)(residual + base);
    float thread_x[4];
    vec<T, 4> cv;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        T product = T(float(bv[i]) * inj_val);
        T value = T(float(rv[i]) + float(product));
        cv[i] = value;
        float fv = float(value);
        thread_x[i] = fv;
        acc += fv * fv;
    }
    *(device vec<T, 4>*)(combined + base) = cv;
    acc = simd_sum(acc);
    if (simd_group == 0u) local_sums[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) local_sums[simd_group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0u) local_inv_mean[0] = metal::precise::rsqrt(acc / uint(axis_size[0]) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_m = local_inv_mean[0];
    const vec<T, 4> wv = *(const device vec<T, 4>*)(weight + w_base);
    vec<T, 4> outv;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        T normed = T(thread_x[i] * inv_m);
        outv[i] = T(float(normed) * float(wv[i]));
    }
    *(device vec<T, 4>*)(weighted + base) = outv;
    }
'''


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_hc_combine_norm_v3",
        input_names=["residual", "block", "inject", "weight", "eps", "axis_size"],
        output_names=["combined", "weighted"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=8)
def _epsilon(value):
    return mx.array([value], dtype=mx.float32)


@lru_cache(maxsize=16)
def _axis_size(group_size: int):
    return mx.array([int(group_size)], dtype=mx.uint32)


_OBSERVED = False


def hc_combine_norm(residual, block, inject, weight, *, eps, group_size, enabled):
    """Return (combined, weighted_norm), or None before any admitted dispatch.

    No evaluation, host readback, cache mutation or exception retry. An admitted
    kernel's errors propagate; the owning forward must not replay cache updates.
    """
    if (not enabled
            or not hc_combine_norm_eligible(residual, block, inject, weight,
                                           eps=eps, group_size=group_size)
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or not _compatible_runtime()):
        return None
    b, s, ch = residual.shape
    rows = int(b) * int(s)
    streams = int(inject.shape[-1])
    threads = int(group_size) // 4
    result = _kernel()(
        inputs=[residual, block, inject, weight, _epsilon(float(eps)), _axis_size(int(group_size))],
        template=[("T", residual.dtype), ("H", int(group_size)), ("C", streams)],
        grid=(streams * threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b, s, ch), (b, s, ch)],
        output_dtypes=[residual.dtype, residual.dtype],
    )
    global _OBSERVED
    if not _OBSERVED:
        logging.getLogger(__name__).info(
            "Qwen HC combine/norm fusion graph: rows=%d streams=%d hidden=%d "
            "dtype=%s native_rms_reads=4 threads=%d stream=caller",
            rows, streams, group_size, residual.dtype, threads,
        )
        _OBSERVED = True
    return tuple(result)


_COMBINE_RMS_SOURCE = r'''
    {
    constexpr uint N_READS = 4u;
    uint group = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;
    uint feature = lid * N_READS;
    size_t row_ch = (size_t)row * (uint(C) * uint(H));
    size_t base = row_ch + (size_t)group * uint(H) + feature;
    size_t blk_base = (size_t)row * uint(H) + feature;
    float inj_val = float(inject[(size_t)row * uint(C) + group]);
    threadgroup float local_sums[32];
    const vec<T, 4> bv = *(const device vec<T, 4>*)(block + blk_base);
    const vec<T, 4> rv = *(const device vec<T, 4>*)(residual + base);
    vec<T, 4> cv;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        T product = T(float(bv[i]) * inj_val);
        T value = T(float(rv[i]) + float(product));
        cv[i] = value;
        float fv = float(value);
        acc += fv * fv;
    }
    *(device vec<T, 4>*)(combined + base) = cv;
    acc = simd_sum(acc);
    if (simd_group == 0u) local_sums[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) local_sums[simd_group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0u) {
            inv_rms[(size_t)row * uint(C) + group] = metal::precise::rsqrt(acc / float(uint(H)) + eps[0]);
        }
    }
    }
'''


@lru_cache(maxsize=1)
def _combine_rms_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_hc_combine_rms_v1",
        input_names=["residual", "block", "inject", "eps"],
        output_names=["combined", "inv_rms"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_COMBINE_RMS_SOURCE,
        ensure_row_contiguous=True,
    )


def hc_combine_rms(residual, block, inject, *, eps, group_size, enabled=True):
    """Fused HC residual combine + compact FP32 inv_rms[B, S, C] (skips writing 64 MB normed)."""
    if (not enabled
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()):
        return None
    r_shape = getattr(residual, "shape", ())
    b_shape = getattr(block, "shape", ())
    i_shape = getattr(inject, "shape", ())
    if len(r_shape) != 3 or len(b_shape) != 3 or len(i_shape) != 3:
        return None
    b, s, ch = r_shape
    rows = int(b) * int(s)
    streams = int(i_shape[-1])
    if b < 1 or rows <= 16 or rows > 65536 or streams < 1 or streams > 8:
        return None
    if group_size <= 0 or group_size % 4 != 0 or (group_size // 4) > 1024:
        return None
    if ch != streams * group_size or b_shape != (b, s, group_size) or i_shape != (b, s, streams):
        return None
    dtype = residual.dtype
    if dtype not in (mx.float16, mx.bfloat16) or block.dtype != dtype or inject.dtype != dtype:
        return None
    threads = group_size // 4
    out_c, inv_rms = _combine_rms_kernel()(
        inputs=[residual, block, inject, _epsilon(float(eps))],
        template=[("T", dtype), ("H", int(group_size)), ("C", streams)],
        grid=(streams * threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[residual.shape, (b, s, streams)],
        output_dtypes=[dtype, mx.float32],
    )
    return out_c, inv_rms
