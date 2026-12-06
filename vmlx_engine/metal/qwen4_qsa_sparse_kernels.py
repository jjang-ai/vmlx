# SPDX-License-Identifier: Apache-2.0
"""Sparse QSA attention kernels for Qwen4 (Flash-Next) prefill on M5-class GPUs.

Qwen4's QSA indexer gives every query row up to 512 four-token blocks plus a
zero-to-three-token causal tail.  MLX's stock attention sees that selection as
a dense additive mask over the whole context, so it still multiplies every
query against every cached key.  The two kernels here touch only the selected
keys and reproduce MLX's arithmetic bit for bit:

``sparse_scores``
    The QK^T a stock unfused GQA attention would compute, but only for the
    selected keys: a ``[1, 2, 12, S, T]`` score tensor in the input dtype, -inf
    everywhere else.  Each score is a 16x32x16 matrix-unit MMA chain over the
    head dim in ascending 16-wide slices, the same chain MLX's NAX GEMM runs.
    Softmax and the probability-value product stay with MLX.

``sparse_online_attention``
    The whole attention in one pass with an online softmax, reproducing MLX's
    head-dim-split NAX attention for 256-wide heads: the scores are two
    128-dim partial sums added together, and 32-key tiles are visited in
    absolute order.  Tiles that hold no selected key are skipped; in the stock
    kernel those tiles are fully masked and change nothing.

Selection contract (both kernels): ``ids`` is a contiguous ``[1, 1, S, 512]``
uint32 buffer whose first ``min(512, (pos + 1) // 4)`` entries per row are
strictly ascending block ids (``pos`` = absolute query position); later
entries are ignored.  K/V are the logical cache views (length == context) and
may be strided slices of a larger buffer; Q may be a transposed view.

Fragment layout and the ``matmul2d`` descriptor follow MLX's own NAX helpers
(``mlx/backend/metal/kernels/steel/gemm/nax.h``).
"""

from __future__ import annotations

import hashlib
from functools import cache

import mlx.core as mx

QUERY_HEADS = 24
KV_HEADS = 2
GROUP = QUERY_HEADS // KV_HEADS        # 12 query heads per KV head
HEAD_DIM = 256
BLOCK = 4                               # tokens per QSA block
TOP_K = 512                             # selected blocks per row
CANDIDATES = TOP_K * BLOCK + BLOCK - 1  # 2051 slots: blocks then causal tail
SCORE_SIMDGROUPS = 4
ONLINE_SIMDGROUPS = 4                   # 2 form QK halves; each owns 256/4 output dims

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Fixed-trip loops over fragment arrays must unroll so the arrays stay in registers.
#define QSA_UNROLL _Pragma("clang loop unroll(full)")

// Lane -> (column, row) of a 16x16 matrix-unit fragment; element e of the
// lane's 8 sits at row (y + (e / 4) * 8), column (x + e % 4).
inline short2 qsa_frag_coord(uint lane) {
  const short quad = short(lane >> 2);
  const short row = (quad & 4) | ((short(lane) >> 1) & 3);
  const short col = ((quad & 2) | (short(lane) & 1)) * 4;
  return short2(col, row);
}

// C[16x32] += A[16x16] * B, B given as two 16x16 fragments (columns 0-15 and
// 16-31; stored transposed when TRANS_B).  MLX's NAX fragment MMA descriptor.
template <bool TRANS_B, typename A, typename B>
inline void qsa_mma(thread metal::vec<float, 8>& c0, thread metal::vec<float, 8>& c1,
                    thread const metal::vec<A, 8>& a,
                    thread const metal::vec<B, 8>& b0, thread const metal::vec<B, 8>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, TRANS_B, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto lhs = op.template get_left_input_cooperative_tensor<A, B, float>();
  auto rhs = op.template get_right_input_cooperative_tensor<A, B, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lhs)>,
      metal::remove_addrspace_t<decltype(rhs)>, float>();
  QSA_UNROLL for (short i = 0; i < 8; ++i) {
    lhs[i] = a[i];
    rhs[i] = b0[i];
    rhs[8 + i] = b1[i];
    acc[i] = c0[i];
    acc[8 + i] = c1[i];
  }
  op.run(lhs, rhs, acc);
  QSA_UNROLL for (short i = 0; i < 8; ++i) {
    c0[i] = acc[i];
    c1[i] = acc[8 + i];
  }
}

// One 16x16 input fragment from a row-major device matrix: this lane's two
// rows (y, y + 8) x four contiguous columns; rows at or past `rows_left`
// read as zero (MLX's load_rows).
template <typename T>
inline metal::vec<T, 8> qsa_load_frag(const device T* base, size_t row_stride, short2 fc,
                                      int rows_left) {
  // four contiguous elements at an offset that is a multiple of 4: one 8-byte load
  const device T* p = base + (size_t)fc.y * row_stride + fc.x;
  const metal::vec<T, 4> lo = fc.y < rows_left
      ? *(const device metal::vec<T, 4>*)p : metal::vec<T, 4>(T(0));
  const metal::vec<T, 4> hi = fc.y + 8 < rows_left
      ? *(const device metal::vec<T, 4>*)(p + 8 * row_stride) : metal::vec<T, 4>(T(0));
  return metal::vec<T, 8>(lo, hi);
}

// MLX fragment row reduction: in-lane pairs, then lanes ^1 and ^8.
template <bool IS_MAX>
inline void qsa_row_fold(thread const metal::vec<float, 8>& v, thread float* rows) {
  QSA_UNROLL for (short r = 0; r < 2; ++r) {
    float a = IS_MAX ? metal::max(v[4 * r], v[4 * r + 1]) : v[4 * r] + v[4 * r + 1];
    float b = IS_MAX ? metal::max(v[4 * r + 2], v[4 * r + 3]) : v[4 * r + 2] + v[4 * r + 3];
    float x = IS_MAX ? metal::max(a, b) : a + b;
    float y = simd_shuffle_xor(x, ushort(1));
    x = IS_MAX ? metal::max(x, y) : x + y;
    y = simd_shuffle_xor(x, ushort(8));
    x = IS_MAX ? metal::max(x, y) : x + y;
    rows[r] = IS_MAX ? metal::max(rows[r], x) : rows[r] + x;
  }
}
"""

# One threadgroup per (query row, KV head).  The 12 query rows (padded to 16)
# are staged once; each simdgroup then takes every SG-th group of 32 candidate
# slots, resolves their tokens lane-parallel and shares them with shuffles.
_SCORES = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint flat = thread_index_in_threadgroup;
  const int row = int(threadgroup_position_in_grid.x);
  const int kv = int(threadgroup_position_in_grid.y);
  const int rows = int(q_shape[2]);
  const int context = int(k_shape[2]);
  const int pos = q_offset + row;
  const int complete = (pos + 1) / 4;
  const int usable = min(512, complete);
  const short2 fc = qsa_frag_coord(lane);

  threadgroup T q_rows[16 * 256];
  for (uint i = flat; i < 16u * 256u; i += 32u * SG) {
    const int h = int(i / 256u), d = int(i % 256u);
    q_rows[i] = h < G
        ? q[(size_t)(kv * G + h) * q_strides[1] + (size_t)row * q_strides[2] + d]
        : T(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const T* keys = k + (size_t)kv * k_strides[1];
  device const uint* row_ids = ids + (size_t)row * 512;

  for (int grp = int(sg); grp * 32 < 2051; grp += SG) {
    const int slot = grp * 32 + int(lane);
    int token = -1;
    if (slot < 2048) {
      if (slot / 4 < usable) {
        const ulong cand = ulong(row_ids[slot / 4]) * 4ul + ulong(slot % 4);
        if (cand < ulong(context) && cand <= ulong(pos)) token = int(cand);
      }
    } else if (slot < 2051) {
      const int cand = complete * 4 + slot - 2048;
      if (cand < context && cand <= pos) token = cand;
    }
    // tokens of the four key rows this lane feeds into the B fragments
    int key_tok[4];
    QSA_UNROLL for (short r = 0; r < 4; ++r) key_tok[r] = simd_shuffle(token, ushort(fc.y + 8 * r));

    const size_t kstride = (size_t)k_strides[2];
    metal::vec<float, 8> lo = 0.0f, hi = 0.0f;
    QSA_UNROLL for (int c = 0; c < 16; ++c) {
      const int d = c * 16 + fc.x;
      const metal::vec<T, 8> a(
          *(const threadgroup metal::vec<T, 4>*)(q_rows + fc.y * 256 + d),
          *(const threadgroup metal::vec<T, 4>*)(q_rows + (fc.y + 8) * 256 + d));
      metal::vec<T, 4> part[4];
      QSA_UNROLL for (short r = 0; r < 4; ++r)
        part[r] = key_tok[r] >= 0
            ? *(const device metal::vec<T, 4>*)(keys + (size_t)key_tok[r] * kstride + d)
            : metal::vec<T, 4>(T(0));
      qsa_mma<true>(lo, hi, a, metal::vec<T, 8>(part[0], part[1]), metal::vec<T, 8>(part[2], part[3]));
    }

    QSA_UNROLL for (short j = 0; j < 4; ++j) {
      const int t_lo = simd_shuffle(token, ushort(fc.x + j));
      const int t_hi = simd_shuffle(token, ushort(16 + fc.x + j));
      QSA_UNROLL for (short r = 0; r < 2; ++r) {
        const int h = fc.y + r * 8;
        if (h >= G) continue;
        device T* dst = scores + ((size_t)(kv * G + h) * rows + row) * context;
        if (t_lo >= 0) dst[t_lo] = static_cast<T>(lo[r * 4 + j]);
        if (t_hi >= 0) dst[t_hi] = static_cast<T>(hi[r * 4 + j]);
      }
    }
  }
"""

# One threadgroup per (query row, KV head), four simdgroups.  All four
# simdgroups split the 256-wide head dimension evenly (64 dims = 4 fragments
# each) for BOTH QK^T and P@V, and pack 8 consecutive selected 4-token blocks
# (= 32 exact selected keys) into each 32-key MMA tile.  This bounds work at
# <= 65 tiles constant O(1) across any context length T = 4K..1M instead of
# scanning scattered 32-token tiles linearly with T.
_ONLINE = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  constexpr int FR = 4;                    // 4 x 16 = 64 dims per simdgroup (4 SGs = 256 dims)
  const int dim0 = int(sg) * 64;           // BOTH QK^T input slice AND P@V output slice
  const int row = int(threadgroup_position_in_grid.x);
  const int kv = int(threadgroup_position_in_grid.y);
  const int rows = int(q_shape[2]);
  const int context = int(k_shape[2]);
  const int pos = q_offset + row;
  const int complete = (pos + 1) / 4;
  const int usable = min(512, complete);
  const int tail_tokens = (pos + 1) % 4;
  const int n_full_tiles = (usable + 7) / 8;   // 8 four-token blocks = 32 keys per tile (<= 64 tiles)
  const int total_tiles = n_full_tiles + (tail_tokens > 0 ? 1 : 0);
  const float scale2 = scale * 1.44269504089f;
  const short2 fc = qsa_frag_coord(lane);

  // [tile parity][sg 0..3][32 lanes * 16 floats]: alternating buffers let one barrier per tile suffice
  threadgroup float partial[2][4][32 * 16];
  uint parity = 0;

  device const T* keys = k + (size_t)kv * k_strides[1] + dim0;
  device const T* values = v + (size_t)kv * v_strides[1] + dim0;
  const size_t kstride = (size_t)k_strides[2];
  const size_t vstride = (size_t)v_strides[2];
  device const uint* row_ids = ids + (size_t)row * 512;

  metal::vec<T, 8> qf[FR];
  QSA_UNROLL for (int c = 0; c < FR; ++c) {
    QSA_UNROLL for (short e = 0; e < 8; ++e) {
      const int h = fc.y + (e / 4) * 8;
      qf[c][e] = h < G
          ? q[(size_t)(kv * G + h) * q_strides[1] + (size_t)row * q_strides[2]
              + dim0 + c * 16 + fc.x + e % 4]
          : T(0);
    }
  }

  metal::vec<float, 8> acc[FR];
  QSA_UNROLL for (int i = 0; i < FR; ++i) acc[i] = 0.0f;
  float run_max[2] = {-metal::numeric_limits<float>::max(), -metal::numeric_limits<float>::max()};
  float denom[2] = {0.0f, 0.0f};

  for (int tile = 0; tile < total_tiles; ++tile) {
    int tok = -1;
    if (tile < n_full_tiles) {
      const int slot = tile * 32 + int(lane);
      const int bi = slot >> 2;
      if (bi < usable) {
        const ulong cand = ulong(row_ids[bi]) * 4ul + ulong(slot & 3);
        if (cand < ulong(context) && cand <= ulong(pos)) tok = int(cand);
      }
    } else if (int(lane) < tail_tokens) {
      const int cand = complete * 4 + int(lane);
      if (cand < context && cand <= pos) tok = cand;
    }
    const uint valid_mask = (uint)simd_ballot(tok >= 0).operator uint64_t();

    int ktok[4];
    QSA_UNROLL for (short r = 0; r < 4; ++r) {
      ktok[r] = simd_shuffle(tok, ushort(fc.y + 8 * r));
    }

    // Partial QK^T over this simdgroup's 64 dims (all 4 simdgroups active)
    metal::vec<float, 8> s0 = 0.0f, s1 = 0.0f;
    QSA_UNROLL for (int c = 0; c < FR; ++c) {
      const int d = c * 16 + fc.x;
      metal::vec<T, 4> kp[4];
      QSA_UNROLL for (short r = 0; r < 4; ++r) {
        kp[r] = ktok[r] >= 0
            ? *(const device metal::vec<T, 4>*)(keys + (size_t)ktok[r] * kstride + d)
            : metal::vec<T, 4>(T(0));
      }
      qsa_mma<true>(s0, s1, qf[c], metal::vec<T, 8>(kp[0], kp[1]), metal::vec<T, 8>(kp[2], kp[3]));
    }
    QSA_UNROLL for (short e = 0; e < 8; ++e) {
      partial[parity][sg][lane * 16 + e] = s0[e];
      partial[parity][sg][lane * 16 + 8 + e] = s1[e];
    }

    // Fetch this simdgroup's 64 output dims of V while partials land
    metal::vec<T, 8> vf[FR][2];
    QSA_UNROLL for (int i = 0; i < FR; ++i) {
      const int d = i * 16 + fc.x;
      metal::vec<T, 4> vp[4];
      QSA_UNROLL for (short r = 0; r < 4; ++r) {
        vp[r] = ktok[r] >= 0
            ? *(const device metal::vec<T, 4>*)(values + (size_t)ktok[r] * vstride + d)
            : metal::vec<T, 4>(T(0));
      }
      vf[i][0] = metal::vec<T, 8>(vp[0], vp[1]);
      vf[i][1] = metal::vec<T, 8>(vp[2], vp[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    QSA_UNROLL for (short e = 0; e < 8; ++e) {
      s0[e] = (partial[parity][0][lane * 16 + e] + partial[parity][1][lane * 16 + e])
            + (partial[parity][2][lane * 16 + e] + partial[parity][3][lane * 16 + e]);
      s1[e] = (partial[parity][0][lane * 16 + 8 + e] + partial[parity][1][lane * 16 + 8 + e])
            + (partial[parity][2][lane * 16 + 8 + e] + partial[parity][3][lane * 16 + 8 + e]);
    }
    parity ^= 1u;

    QSA_UNROLL for (short e = 0; e < 8; ++e) {
      const int col = fc.x + e % 4;
      const bool v0 = ((valid_mask >> col) & 1u) != 0u;
      const bool v1 = ((valid_mask >> (16 + col)) & 1u) != 0u;
      s0[e] = v0 ? s0[e] * scale2 : -INFINITY;
      s1[e] = v1 ? s1[e] * scale2 : -INFINITY;
    }

    float next_max[2] = {run_max[0], run_max[1]};
    qsa_row_fold<true>(s0, next_max);
    qsa_row_fold<true>(s1, next_max);
    QSA_UNROLL for (short e = 0; e < 8; ++e) {
      s0[e] = fast::exp2(s0[e] - next_max[e / 4]);
      s1[e] = fast::exp2(s1[e] - next_max[e / 4]);
    }
    float factor[2];
    QSA_UNROLL for (short r = 0; r < 2; ++r) {
      factor[r] = fast::exp2(run_max[r] - next_max[r]);
      run_max[r] = next_max[r];
      denom[r] *= factor[r];
    }
    qsa_row_fold<false>(s0, denom);
    qsa_row_fold<false>(s1, denom);
    QSA_UNROLL for (int i = 0; i < FR; ++i)
      QSA_UNROLL for (short e = 0; e < 8; ++e) acc[i][e] *= factor[e / 4];

    QSA_UNROLL for (int i = 0; i < FR; i += 2) {
      qsa_mma<false>(acc[i], acc[i + 1], s0, vf[i][0], vf[i + 1][0]);
      qsa_mma<false>(acc[i], acc[i + 1], s1, vf[i][1], vf[i + 1][1]);
    }
  }

  const float inv[2] = {1.f / denom[0], 1.f / denom[1]};
  QSA_UNROLL for (int i = 0; i < FR; ++i)
    QSA_UNROLL for (short e = 0; e < 8; ++e) {
      const int h = fc.y + (e / 4) * 8;
      if (h < G)
        out[((size_t)(kv * G + h) * rows + row) * 256 + dim0 + i * 16 + fc.x + e % 4] =
            static_cast<T>(acc[i][e] * inv[e / 4]);
    }
"""

# Identity of this file's kernel math for prefix-cache namespaces.
MATH_ABI = "qsa-sparse-nax-v1-" + hashlib.sha256(
    (_HEADER + _SCORES + _ONLINE).encode()).hexdigest()[:12]


def matrix_units_available() -> bool:
    """Whether MLX targets a GPU whose matmuls run on the NAX matrix units.

    Respects VMLX_EMULATE_NO_NAX=1, macOS >= 26.2, and future Apple GPU generations (g17+).
    """
    from ..chip_caps import has_nax

    return has_nax()


@cache
def _scores_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_qsa_sparse_scores",
        input_names=["q", "k", "ids", "q_offset"],
        output_names=["scores"],
        header=_HEADER,
        source=_SCORES,
        ensure_row_contiguous=False,
    )


@cache
def _online_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_qsa_sparse_online",
        input_names=["q", "k", "v", "ids", "scale", "q_offset"],
        output_names=["out"],
        header=_HEADER,
        source=_ONLINE,
        ensure_row_contiguous=False,
    )


def sparse_scores(q: mx.array, k: mx.array, ids: mx.array, q_offset: int,
                  scale: float) -> mx.array:
    """Scaled selected-key scores ``[1, hkv, G, S, T]``; -inf where not selected.

    ``q`` is scaled in its own dtype first (an MLX multiply), exactly as the
    stock unfused attention scales queries before its QK^T matmul.
    """
    hq, rows, context = int(q.shape[1]), int(q.shape[2]), int(k.shape[2])
    hkv = int(k.shape[1])
    group = hq // hkv
    scaled = q * mx.array(scale, dtype=q.dtype)
    return _scores_kernel()(
        inputs=[scaled, k, ids, int(q_offset)],
        template=[("T", q.dtype), ("SG", SCORE_SIMDGROUPS), ("G", group)],
        grid=(32 * SCORE_SIMDGROUPS * rows, hkv, 1),
        threadgroup=(32 * SCORE_SIMDGROUPS, 1, 1),
        output_shapes=[(1, hkv, group, rows, context)],
        output_dtypes=[q.dtype],
        init_value=-float("inf"),
    )[0]


_ONLINE_METAL3 = r"""
  // Pure Metal 3 sparse online attention for M1-M4 (no NAX MPP required):
  // G simdgroups per (kv_head, row) share L1-cached K/V across all G query heads.
  // Vectorized vec<T, 4> loads + 4-token block fast::exp2 online softmax (1 rescale per 4-token block)
  // over ONLY the <= 512 selected 4-token blocks + <= 3 causal tail tokens (<= 2051 keys constant O(1)).
  const uint lane = thread_index_in_simdgroup;
  const uint qh = thread_position_in_grid.x / 32u;
  const uint row = threadgroup_position_in_grid.y;
  const uint rows = (uint)q_shape[2];
  if (qh >= uint(HQ) || row >= rows) return;

  const uint kv = qh / uint(G);
  const uint context = (uint)k_shape[2];
  const uint pos = (uint)q_offset + row;
  const uint n_complete = (pos + 1u) / 4u;
  const uint n_sel = metal::min(512u, n_complete);
  const uint tail_start = n_complete * 4u;
  const float sc2 = scale * 1.4426950408889634f;

  const size_t q_base = (size_t)qh * q_strides[1] + (size_t)row * q_strides[2];
  const size_t k_head = (size_t)kv * k_strides[1];
  const size_t v_head = (size_t)kv * v_strides[1];
  const size_t k_s2 = (size_t)k_strides[2];
  const size_t v_s2 = (size_t)v_strides[2];
  const bool kv_contig = (k_strides[3] == 1 && v_strides[3] == 1);
  const device uint* row_ids = ids + (size_t)row * 512u;

  float4 q0, q1;
  if (q_strides[3] == 1) {
    q0 = float4(*(const device metal::vec<T, 4>*)(q + q_base + lane * 8u)) * sc2;
    q1 = float4(*(const device metal::vec<T, 4>*)(q + q_base + lane * 8u + 4u)) * sc2;
  } else {
    q0 = float4(float(q[q_base + (lane*8u+0u)*q_strides[3]]), float(q[q_base + (lane*8u+1u)*q_strides[3]]),
                float(q[q_base + (lane*8u+2u)*q_strides[3]]), float(q[q_base + (lane*8u+3u)*q_strides[3]])) * sc2;
    q1 = float4(float(q[q_base + (lane*8u+4u)*q_strides[3]]), float(q[q_base + (lane*8u+5u)*q_strides[3]]),
                float(q[q_base + (lane*8u+6u)*q_strides[3]]), float(q[q_base + (lane*8u+7u)*q_strides[3]])) * sc2;
  }
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float m_val = -3.402823466e+38f;
  float l_val = 0.0f;

  // 1. Selected 4-token blocks (4-token block online softmax: 1 rescale per block)
  for (uint bi = 0u; bi < n_sel; ++bi) {
    const uint t0 = row_ids[bi] * 4u;
    if (kv_contig && t0 + 3u <= pos && t0 + 3u < context) {
      const device T* kb = k + k_head + (size_t)t0 * k_s2 + lane * 8u;
      float s0 = simd_sum(dot(q0, float4(*(const device metal::vec<T, 4>*)(kb))) + dot(q1, float4(*(const device metal::vec<T, 4>*)(kb + 4u))));
      kb += k_s2;
      float s1 = simd_sum(dot(q0, float4(*(const device metal::vec<T, 4>*)(kb))) + dot(q1, float4(*(const device metal::vec<T, 4>*)(kb + 4u))));
      kb += k_s2;
      float s2 = simd_sum(dot(q0, float4(*(const device metal::vec<T, 4>*)(kb))) + dot(q1, float4(*(const device metal::vec<T, 4>*)(kb + 4u))));
      kb += k_s2;
      float s3 = simd_sum(dot(q0, float4(*(const device metal::vec<T, 4>*)(kb))) + dot(q1, float4(*(const device metal::vec<T, 4>*)(kb + 4u))));

      const float bmax = metal::max(metal::max(s0, s1), metal::max(s2, s3));
      const float m_new = metal::max(m_val, bmax);
      if (m_new > m_val) {
        const float fac = metal::fast::exp2(m_val - m_new);
        l_val *= fac; acc0 *= fac; acc1 *= fac;
        m_val = m_new;
      }
      const float e0 = metal::fast::exp2(s0 - m_val);
      const float e1 = metal::fast::exp2(s1 - m_val);
      const float e2 = metal::fast::exp2(s2 - m_val);
      const float e3 = metal::fast::exp2(s3 - m_val);
      l_val += (e0 + e1) + (e2 + e3);
      const device T* vb = v + v_head + (size_t)t0 * v_s2 + lane * 8u;
      acc0 = fma(e0, float4(*(const device metal::vec<T, 4>*)(vb)), acc0);
      acc1 = fma(e0, float4(*(const device metal::vec<T, 4>*)(vb + 4u)), acc1);
      vb += v_s2;
      acc0 = fma(e1, float4(*(const device metal::vec<T, 4>*)(vb)), acc0);
      acc1 = fma(e1, float4(*(const device metal::vec<T, 4>*)(vb + 4u)), acc1);
      vb += v_s2;
      acc0 = fma(e2, float4(*(const device metal::vec<T, 4>*)(vb)), acc0);
      acc1 = fma(e2, float4(*(const device metal::vec<T, 4>*)(vb + 4u)), acc1);
      vb += v_s2;
      acc0 = fma(e3, float4(*(const device metal::vec<T, 4>*)(vb)), acc0);
      acc1 = fma(e3, float4(*(const device metal::vec<T, 4>*)(vb + 4u)), acc1);
    } else {
      for (uint dt = 0u; dt < 4u; ++dt) {
        const uint t = t0 + dt;
        if (t > pos || t >= context) continue;
        float4 kv0, kv1, vv0, vv1;
        if (kv_contig) {
          const device T* kp = k + k_head + (size_t)t * k_s2 + lane * 8u;
          const device T* vp = v + v_head + (size_t)t * v_s2 + lane * 8u;
          kv0 = float4(*(const device metal::vec<T, 4>*)(kp));
          kv1 = float4(*(const device metal::vec<T, 4>*)(kp + 4u));
          vv0 = float4(*(const device metal::vec<T, 4>*)(vp));
          vv1 = float4(*(const device metal::vec<T, 4>*)(vp + 4u));
        } else {
          const size_t ki = k_head + (size_t)t * k_s2;
          const size_t vi = v_head + (size_t)t * v_s2;
          kv0 = float4(float(k[ki + (lane*8u+0u)*k_strides[3]]), float(k[ki + (lane*8u+1u)*k_strides[3]]),
                       float(k[ki + (lane*8u+2u)*k_strides[3]]), float(k[ki + (lane*8u+3u)*k_strides[3]]));
          kv1 = float4(float(k[ki + (lane*8u+4u)*k_strides[3]]), float(k[ki + (lane*8u+5u)*k_strides[3]]),
                       float(k[ki + (lane*8u+6u)*k_strides[3]]), float(k[ki + (lane*8u+7u)*k_strides[3]]));
          vv0 = float4(float(v[vi + (lane*8u+0u)*v_strides[3]]), float(v[vi + (lane*8u+1u)*v_strides[3]]),
                       float(v[vi + (lane*8u+2u)*v_strides[3]]), float(v[vi + (lane*8u+3u)*v_strides[3]]));
          vv1 = float4(float(v[vi + (lane*8u+4u)*v_strides[3]]), float(v[vi + (lane*8u+5u)*v_strides[3]]),
                       float(v[vi + (lane*8u+6u)*v_strides[3]]), float(v[vi + (lane*8u+7u)*v_strides[3]]));
        }
        float sc = simd_sum(dot(q0, kv0) + dot(q1, kv1));
        float m_new = metal::max(m_val, sc);
        if (m_new > m_val) {
          float fac = metal::fast::exp2(m_val - m_new);
          l_val *= fac; acc0 *= fac; acc1 *= fac;
          m_val = m_new;
        }
        float pv = metal::fast::exp2(sc - m_val);
        l_val += pv;
        acc0 = fma(pv, vv0, acc0);
        acc1 = fma(pv, vv1, acc1);
      }
    }
  }

  // 2. Causal incomplete tail [tail_start .. pos]
  for (uint t = tail_start; t <= pos && t < context; ++t) {
    float4 kv0, kv1, vv0, vv1;
    if (kv_contig) {
      const device T* kp = k + k_head + (size_t)t * k_s2 + lane * 8u;
      const device T* vp = v + v_head + (size_t)t * v_s2 + lane * 8u;
      kv0 = float4(*(const device metal::vec<T, 4>*)(kp));
      kv1 = float4(*(const device metal::vec<T, 4>*)(kp + 4u));
      vv0 = float4(*(const device metal::vec<T, 4>*)(vp));
      vv1 = float4(*(const device metal::vec<T, 4>*)(vp + 4u));
    } else {
      const size_t ki = k_head + (size_t)t * k_s2;
      const size_t vi = v_head + (size_t)t * v_s2;
      kv0 = float4(float(k[ki + (lane*8u+0u)*k_strides[3]]), float(k[ki + (lane*8u+1u)*k_strides[3]]),
                   float(k[ki + (lane*8u+2u)*k_strides[3]]), float(k[ki + (lane*8u+3u)*k_strides[3]]));
      kv1 = float4(float(k[ki + (lane*8u+4u)*k_strides[3]]), float(k[ki + (lane*8u+5u)*k_strides[3]]),
                   float(k[ki + (lane*8u+6u)*k_strides[3]]), float(k[ki + (lane*8u+7u)*k_strides[3]]));
      vv0 = float4(float(v[vi + (lane*8u+0u)*v_strides[3]]), float(v[vi + (lane*8u+1u)*v_strides[3]]),
                   float(v[vi + (lane*8u+2u)*v_strides[3]]), float(v[vi + (lane*8u+3u)*v_strides[3]]));
      vv1 = float4(float(v[vi + (lane*8u+4u)*v_strides[3]]), float(v[vi + (lane*8u+5u)*v_strides[3]]),
                   float(v[vi + (lane*8u+6u)*v_strides[3]]), float(v[vi + (lane*8u+7u)*v_strides[3]]));
    }
    float sc = simd_sum(dot(q0, kv0) + dot(q1, kv1));
    float m_new = metal::max(m_val, sc);
    if (m_new > m_val) {
      float fac = metal::fast::exp2(m_val - m_new);
      l_val *= fac; acc0 *= fac; acc1 *= fac;
      m_val = m_new;
    }
    float pv = metal::fast::exp2(sc - m_val);
    l_val += pv;
    acc0 = fma(pv, vv0, acc0);
    acc1 = fma(pv, vv1, acc1);
  }

  const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  device T* dst = out + ((size_t)qh * rows + row) * 256u + lane * 8u;
  *(device metal::vec<T, 4>*)(dst) = metal::vec<T, 4>(acc0 * inv);
  *(device metal::vec<T, 4>*)(dst + 4u) = metal::vec<T, 4>(acc1 * inv);
"""


@cache
def _online_metal3_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_qsa_sparse_online_m3_v2",
        input_names=["q", "k", "v", "ids", "scale", "q_offset"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_ONLINE_METAL3,
        ensure_row_contiguous=False,
    )


def sparse_online_attention(q: mx.array, k: mx.array, v: mx.array, ids: mx.array,
                            q_offset: int, scale: float) -> mx.array:
    """Fused sparse attention ``[1, HQ, S, 256]`` with an online softmax (NAX on M5, Metal 3 on M1-M4)."""
    hq, rows = int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[1])
    group = hq // hkv
    if not matrix_units_available():
        return _online_metal3_kernel()(
            inputs=[q, k, v, ids, float(scale), int(q_offset)],
            template=[("T", q.dtype), ("HQ", hq), ("G", group)],
            grid=(32 * hq, rows, 1),
            threadgroup=(32 * group, 1, 1),
            output_shapes=[(1, hq, rows, HEAD_DIM)],
            output_dtypes=[q.dtype],
        )[0]
    return _online_kernel()(
        inputs=[q, k, v, ids, float(scale), int(q_offset)],
        template=[("T", q.dtype), ("NSG", ONLINE_SIMDGROUPS), ("G", group)],
        grid=(32 * ONLINE_SIMDGROUPS * rows, hkv, 1),
        threadgroup=(32 * ONLINE_SIMDGROUPS, 1, 1),
        output_shapes=[(1, hq, rows, HEAD_DIM)],
        output_dtypes=[q.dtype],
    )[0]
