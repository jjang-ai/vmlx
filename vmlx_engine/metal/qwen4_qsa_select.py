"""Experimental QSA decode selection; score arithmetic is deliberately external.

Not wired into model execution until numerical and full-model cost qualification.
Radix selection avoids a full-row sort; the output is chronological, with equal
scores resolved by original index. No host readback or context-specific compile.
"""
from functools import lru_cache

import mlx.core as mx

_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
inline uint qsa_key(float value) {
    if (isnan(value)) return 0u;
    if (value == 0.0f) value = 0.0f;
    uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
"""
_SOURCE = r"""
uint tid = thread_index_in_threadgroup;
uint n = scores_shape[2];
threadgroup atomic_uint hist[2048];
threadgroup uint threshold;
threadgroup uint need;
threadgroup uint counts[256];
threadgroup uint equal_counts[256];
if (tid == 0) { threshold = 0; need = K; }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint pass = 0; pass < 4; ++pass) {
    for (uint group = 0; group < 8u; ++group)
        atomic_store_explicit(&hist[group * 256u + tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint shift = 24u - 8u * pass;
    uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8u));
    uint prefix = threshold;
    for (uint i = tid; i < n; i += 256u) {
        uint key = qsa_key(scores[i]);
        if ((key & mask) == prefix)
            atomic_fetch_add_explicit(&hist[(tid / 32u) * 256u + ((key >> shift) & 255u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bucket_total = 0;
    for (uint group = 0; group < 8u; ++group)
        bucket_total += atomic_load_explicit(&hist[group * 256u + tid], memory_order_relaxed);
    counts[tid] = bucket_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (int digit = 255; digit >= 0; --digit) {
            uint count = counts[digit];
            if (count >= need) { threshold |= uint(digit) << shift; break; }
            need -= count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint chunk = (n + 255u) / 256u;
uint begin = min(tid * chunk, n), end = min(begin + chunk, n);
uint greater = 0, equal = 0;
for (uint i = begin; i < end; ++i) {
    uint key = qsa_key(scores[i]);
    greater += key > threshold; equal += key == threshold;
}
counts[tid] = greater; equal_counts[tid] = equal;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    uint prior_equal = 0, prior_selected = 0;
    for (uint lane = 0; lane < 256u; ++lane) {
        uint eq = equal_counts[lane];
        uint selected_count = counts[lane] + min(eq, need - min(need, prior_equal));
        equal_counts[lane] = prior_equal;
        counts[lane] = prior_selected;
        prior_equal += eq; prior_selected += selected_count;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint position = counts[tid], eq_rank = equal_counts[tid];
for (uint i = begin; i < end; ++i) {
    uint key = qsa_key(scores[i]);
    bool take = key > threshold;
    if (key == threshold) { take = eq_rank < need; ++eq_rank; }
    if (take) selected[position++] = int(i);
}
"""


_ROWS_SOURCE = r"""
uint tid = thread_index_in_threadgroup;
uint row = threadgroup_position_in_grid.y;
uint total_rows = scores_shape[0] * scores_shape[1];
if (row >= total_rows) return;
uint full_n = scores_shape[2];
uint n = HAS_NCB ? min(full_n, uint(ncb[row % scores_shape[1]])) : full_n;
size_t row_base = (size_t)row * full_n;
device int* row_out = selected + (size_t)row * K;

if (n <= K) {
    for (uint i = tid; i < K; i += 256u) {
        row_out[i] = int(i);
    }
    return;
}

threadgroup atomic_uint hist[2048];
threadgroup uint threshold;
threadgroup uint need;
threadgroup uint counts[256];
threadgroup uint equal_counts[256];
if (tid == 0) { threshold = 0; need = K; }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint pass = 0; pass < 4; ++pass) {
    for (uint group = 0; group < 8u; ++group)
        atomic_store_explicit(&hist[group * 256u + tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint shift = 24u - 8u * pass;
    uint mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8u));
    uint prefix = threshold;
    for (uint i = tid; i < n; i += 256u) {
        uint key = qsa_key(scores[row_base + i]);
        if ((key & mask) == prefix)
            atomic_fetch_add_explicit(&hist[(tid / 32u) * 256u + ((key >> shift) & 255u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bucket_total = 0;
    for (uint group = 0; group < 8u; ++group)
        bucket_total += atomic_load_explicit(&hist[group * 256u + tid], memory_order_relaxed);
    counts[tid] = bucket_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (int digit = 255; digit >= 0; --digit) {
            uint count = counts[digit];
            if (count >= need) { threshold |= uint(digit) << shift; break; }
            need -= count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint chunk = (n + 255u) / 256u;
uint begin = min(tid * chunk, n), end = min(begin + chunk, n);
uint greater = 0, equal = 0;
for (uint i = begin; i < end; ++i) {
    uint key = qsa_key(scores[row_base + i]);
    greater += key > threshold; equal += key == threshold;
}
counts[tid] = greater; equal_counts[tid] = equal;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    uint prior_equal = 0, prior_selected = 0;
    for (uint lane = 0; lane < 256u; ++lane) {
        uint eq = equal_counts[lane];
        uint selected_count = counts[lane] + min(eq, need - min(need, prior_equal));
        equal_counts[lane] = prior_equal;
        counts[lane] = prior_selected;
        prior_equal += eq; prior_selected += selected_count;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint position = counts[tid], eq_rank = equal_counts[tid];
for (uint i = begin; i < end; ++i) {
    uint key = qsa_key(scores[row_base + i]);
    bool take = key > threshold;
    if (key == threshold) { take = eq_rank < need; ++eq_rank; }
    if (take) row_out[position++] = int(i);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qsa_radix_select", input_names=["scores"],
        output_names=["selected"], header=_HEADER, source=_SOURCE,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _rows_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qsa_radix_select_rows", input_names=["scores", "ncb"],
        output_names=["selected"], header=_HEADER, source=_ROWS_SOURCE,
        compile_options={"math_mode": "safe"},
        ensure_row_contiguous=True,
    )


_DUMMY_NCB = None


def qwen4_qsa_select(scores, *, k=512, enabled=False):
    """Return chronological [1,1,k] indices, or None for the stock path."""
    if not enabled or scores.ndim != 3 or scores.shape[:2] != (1, 1):
        return None
    if scores.dtype != mx.float32 or type(k) is not int or not 1 <= k < scores.shape[2]:
        return None
    return _kernel()(
        inputs=[scores], template=[("K", k)], grid=(256, 1, 1),
        threadgroup=(256, 1, 1), output_shapes=[(1, 1, k)],
        output_dtypes=[mx.int32],
    )[0]


def qwen4_qsa_select_rows(scores, ncb=None, *, k=512, enabled=True):
    """Return chronological [B, S, k] int32 indices with optional inline causal ncb[S] bound."""
    global _DUMMY_NCB
    if not enabled or scores.ndim != 3 or scores.dtype != mx.float32:
        return None
    b, s, n = (int(x) for x in scores.shape)
    if b < 1 or s < 1 or type(k) is not int or not 1 <= k < n:
        return None
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    has_ncb = ncb is not None
    if has_ncb:
        ncb_arr = ncb.astype(mx.int32) if ncb.dtype != mx.int32 else ncb
        if ncb_arr.ndim != 1 or int(ncb_arr.shape[0]) != s:
            return None
    else:
        if _DUMMY_NCB is None:
            _DUMMY_NCB = mx.zeros((1,), dtype=mx.int32)
        ncb_arr = _DUMMY_NCB
    return _rows_kernel()(
        inputs=[scores, ncb_arr],
        template=[("K", k), ("HAS_NCB", has_ncb)],
        grid=(256, b * s, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, s, k)],
        output_dtypes=[mx.int32],
    )[0]
