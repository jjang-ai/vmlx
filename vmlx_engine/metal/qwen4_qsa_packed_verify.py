"""Direct two-pass Metal sparse QSA attention for AR decode & verify (S=1..16).

When context length T exceeds the QSA block budget (T > 2048, ratio=4, K_BLK=512),
each query attends ONLY to its <= 512 selected four-token blocks plus its 0..3
causal tail tokens (<= 2051 KV tokens total), independent of T up to 1M tokens.

Unlike the dense additive-mask path (which allocates a [1, 1, S, T] mask and scans
all T tokens), this kernel reads only the selected blocks and causal tail directly
from the KV cache in two tiny passes:
  - Pass 1 (``partials``): partitions the selected blocks across P=16 partitions.
    One threadgroup per (kv_head, row s, partition p) with G = H_q / H_kv simdgroups
    reuses K and V across all G query heads (G=8 for Qwen4-35B-A3B, G=12 for
    Qwen3.8-Flash-Next).
  - Pass 2 (``finish``): one simdgroup per (row s, query head) reduces the P=16
    partials via register ``simd_max``/``simd_sum``/``simd_shuffle`` (zero barriers).

Pure standard Metal 2.4+; works across all Apple Silicon GPUs (M1-M5) in fp16/bf16.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import mlx.core as mx

logger = logging.getLogger(__name__)
_OBSERVED = False

_MAX_ROWS = 16
_PARTITIONS = 16


def sparse_packed_qsa_requested() -> bool:
    return os.environ.get("VMLX_QWEN4_SPARSE_PACKED_QSA", "1").strip().lower() not in {
        "", "0", "false", "no", "off"
    }


_PARTIALS_SRC = r"""
    // Grid: (32 * G, S, H_KV * P), threadgroup: (32 * G, 1, 1)
    // D = 256 -> 8 floats per lane.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = threadgroup_position_in_grid.y;
    const uint z = threadgroup_position_in_grid.z;
    const uint kv = z / (uint)P;
    const uint part = z % (uint)P;
    const uint head = kv * (uint)G + sg;

    float query[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float sc = scale_arr[0];
    const size_t q_base = (size_t)head * q_strides[1] + (size_t)s * q_strides[2];
    for (uint j = 0u; j < 8u; ++j) {
        query[j] = sc * float(q[q_base + (size_t)(lane * 8u + j) * q_strides[3]]);
    }

    float max_score = -3.402823466e+38f;
    float sum_exp = 0.0f;

    const uint b_per_p = ((uint)K_BLK + (uint)P - 1u) / (uint)P;
    const uint b_start = part * b_per_p;
    const uint b_end = metal::min(b_start + b_per_p, (uint)K_BLK);
    const size_t kv_h_base_k = (size_t)kv * k_strides[1];
    const size_t kv_h_base_v = (size_t)kv * v_strides[1];
    const size_t k_t_stride = k_strides[2];
    const size_t v_t_stride = v_strides[2];
    const size_t k_d_stride = k_strides[3];
    const size_t v_d_stride = v_strides[3];

    for (uint bi = b_start; bi < b_end; ++bi) {
        const size_t sel_idx = (size_t)s * (uint)K_BLK + bi;
        if (!valid[sel_idx]) continue;
        const uint blk = uint(selected[sel_idx]);
        const uint tok0 = blk * 4u;
        for (uint off = 0u; off < 4u; ++off) {
            const uint pos = tok0 + off;
            const size_t ki = kv_h_base_k + (size_t)pos * k_t_stride;
            const size_t vi = kv_h_base_v + (size_t)pos * v_t_stride;
            float score = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                score = fma(query[j], float(k[ki + (size_t)(lane * 8u + j) * k_d_stride]), score);
            }
            score = simd_sum(score);
            const float new_max = metal::max(max_score, score);
            const float factor = metal::exp(max_score - new_max);
            const float exp_s = metal::exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_s;
            for (uint j = 0u; j < 8u; ++j) {
                acc[j] = acc[j] * factor + exp_s * float(v[vi + (size_t)(lane * 8u + j) * v_d_stride]);
            }
        }
    }

    // Final partition also processes the causal tail [tail_start, tail_end).
    if (part == (uint)P - 1u) {
        const uint tail_start = meta[s * 2u];
        const uint tail_end = meta[s * 2u + 1u];
        for (uint pos = tail_start; pos < tail_end; ++pos) {
            const size_t ki = kv_h_base_k + (size_t)pos * k_t_stride;
            const size_t vi = kv_h_base_v + (size_t)pos * v_t_stride;
            float score = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                score = fma(query[j], float(k[ki + (size_t)(lane * 8u + j) * k_d_stride]), score);
            }
            score = simd_sum(score);
            const float new_max = metal::max(max_score, score);
            const float factor = metal::exp(max_score - new_max);
            const float exp_s = metal::exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_s;
            for (uint j = 0u; j < 8u; ++j) {
                acc[j] = acc[j] * factor + exp_s * float(v[vi + (size_t)(lane * 8u + j) * v_d_stride]);
            }
        }
    }

    const size_t slot = ((size_t)s * (uint)H_Q + head) * (uint)P + part;
    if (lane == 0u) {
        sums[slot] = sum_exp;
        maxs[slot] = max_score;
    }
    const size_t pbase = slot * 256u + lane * 8u;
    for (uint j = 0u; j < 8u; ++j) {
        partials[pbase + j] = acc[j];
    }
"""


_FINISH_SRC = r"""
    // Grid: (32, S, H_Q), threadgroup: (32, 1, 1). P <= 32 (here P = 16).
    const uint lane = thread_index_in_simdgroup;
    const uint s = threadgroup_position_in_grid.y;
    const uint head = threadgroup_position_in_grid.z;
    const size_t slot0 = ((size_t)s * (uint)H_Q + head) * (uint)P;

    const float my_m = (lane < (uint)P) ? maxs[slot0 + lane] : -3.402823466e+38f;
    const float my_s = (lane < (uint)P) ? sums[slot0 + lane] : 0.0f;
    const float global_max = simd_max(my_m);
    const float my_w = (lane < (uint)P && my_s > 0.0f) ? metal::exp(my_m - global_max) : 0.0f;
    const float denom = simd_sum(my_w * my_s);
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint p = 0u; p < (uint)P; ++p) {
        const float wp = simd_shuffle(my_w, ushort(p));
        if (wp == 0.0f) continue;
        const size_t pbase = (slot0 + p) * 256u + lane * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            acc[j] = fma(wp, partials[pbase + j], acc[j]);
        }
    }
    // Output shape [1, H_Q, S, 256]
    const size_t obase = ((size_t)head * (uint)S + s) * 256u + lane * 8u;
    for (uint j = 0u; j < 8u; ++j) {
        out[obase + j] = T(acc[j] * inv_denom);
    }
"""


@lru_cache(maxsize=1)
def _partials_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_sparse_qsa_partials_v1",
        input_names=["q", "k", "v", "selected", "valid", "meta", "scale_arr"],
        output_names=["partials", "sums", "maxs"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_PARTIALS_SRC,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _finish_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_sparse_qsa_finish_v1",
        input_names=["partials", "sums", "maxs"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_FINISH_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _scale_arr(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def sparse_packed_qsa_supported(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    ratio: int,
    block_topk: int,
) -> bool:
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    if ratio != 4 or block_topk <= 0:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        return False
    b, h_q, s, d = q.shape
    bk, h_kv, t, dk = k.shape
    if b != 1 or bk != 1 or d != 256 or dk != 256:
        return False
    if not (1 <= s <= _MAX_ROWS) or t <= block_topk * ratio:
        return False
    if h_kv < 1 or h_q < h_kv or (h_q % h_kv) != 0 or (h_q // h_kv) > 16:
        return False
    if q.dtype not in (mx.float16, mx.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    return True


def sparse_packed_qsa_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    selected: mx.array,
    valid: mx.array,
    *,
    offset: int,
    scale: float,
) -> mx.array:
    """Compute exact sparse QSA attention reading only selected blocks + causal tail.

    Args:
        q: ``[1, H_q, S, 256]``
        k, v: ``[1, H_kv, T, 256]``
        selected: ``[S, K_BLK]`` int32 block indices
        valid: ``[S, K_BLK]`` bool mask of complete blocks ``< ncb(p)``
        offset: absolute token position of query row 0
        scale: attention scale (``256 ** -0.5``)
    """
    _, h_q, s, _ = q.shape
    _, h_kv, _, _ = k.shape
    k_blk = int(selected.shape[-1])
    groups = h_q // h_kv

    # Build tiny [S, 2] metadata directly (S <= 16) instead of 4 GPU ops (arange/div/mul/stack).
    meta = mx.array(
        [[((offset + 1 + i) // 4) * 4, offset + 1 + i] for i in range(s)],
        dtype=mx.uint32,
    )
    sel_i32 = selected if selected.dtype == mx.int32 else selected.astype(mx.int32)
    val_b = valid if valid.dtype == mx.bool_ else valid.astype(mx.bool_)

    partials, sums, maxs = _partials_kernel()(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(sel_i32),
            mx.contiguous(val_b),
            meta,
            _scale_arr(float(scale)),
        ],
        template=[
            ("G", groups),
            ("H_Q", h_q),
            ("P", _PARTITIONS),
            ("K_BLK", k_blk),
        ],
        grid=(32 * groups, s, h_kv * _PARTITIONS),
        threadgroup=(32 * groups, 1, 1),
        output_shapes=[
            (s, h_q, _PARTITIONS, 256),
            (s, h_q, _PARTITIONS),
            (s, h_q, _PARTITIONS),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    out = _finish_kernel()(
        inputs=[partials, sums, maxs],
        template=[("T", q.dtype), ("H_Q", h_q), ("S", s), ("P", _PARTITIONS)],
        grid=(32, s, h_q),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, h_q, s, 256)],
        output_dtypes=[q.dtype],
    )[0]
    global _OBSERVED
    if not _OBSERVED:
        _OBSERVED = True
        logger.info(
            "Qwen4 direct sparse QSA active: H_q=%d H_kv=%d S=%d T=%d blocks=%d partitions=%d dtype=%s",
            h_q, h_kv, s, int(k.shape[2]), k_blk, _PARTITIONS, q.dtype,
        )
    return out


__all__ = [
    "sparse_packed_qsa_attention",
    "sparse_packed_qsa_requested",
    "sparse_packed_qsa_supported",
]
