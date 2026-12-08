# SPDX-License-Identifier: Apache-2.0
"""DSA indexer pool scores on the M5 matrix units: out[q, k] = sum_h w[q, h] * relu(scale * Q[q, h, :] . K[k, :]).

WHY (DeepSeek-V4.1 long-context prefill, 2026-10-26)
----------------------------------------------------
The fp32 fused kernel (``dsa_index_scores.py``) runs its q.k products as 8x8 ``simdgroup_float8x8`` MMAs: 61 ms per
index layer per 2048-query chunk at 100k keys on the M5 Ultra (~27 TFLOPS), and ``simdgroup_half8x8`` fragments were
no faster (63 ms). The release computes these scores from bf16 operands, so the same function can run on the matrix
units (Metal 4 ``mpp::tensor_ops::matmul2d``): bf16 x bf16 products are exact in fp32 and the op accumulates in fp32.

HOW
---
One threadgroup of NSG simdgroups owns a TQ x TK (queries x keys) output tile. Per head h it runs one cooperative
[TQ x D] @ [D x TK] ``matmul2d`` into a destination cooperative tensor, then applies scale, relu and the head weight
w[q, h] (staged in threadgroup memory) element-wise in registers and adds into a second cooperative tensor that holds
the tile's running head sum. The [S, T] fp32 tile is written once; there is no [S, H, T] intermediate in device memory.
The last row/column tile is clamped to end at S / T (it overlaps its neighbour; overlapping cells are recomputed with
the same arithmetic), and per-threadgroup base pointers keep every tensor offset far below 2^31 at 1M keys.

Tile shape (M5 Ultra, S=2048, T=100k, H=32, D=128, bf16): TQ x TK x NSG = 16x256x4 14 ms (~119 TFLOPS); 32x128x4
18 ms; 16x512x8 16 ms; 16x128x4 22 ms; 64x128x4 43 ms; 128x128x4 75 ms. Wider per-thread tiles spill (16x512x2 and
16x1024x4 compute wrong results on this compiler, so the shape is fixed and the self-check in ``available()`` runs it).

ARITHMETIC
----------
Not bit-identical to the fp32 kernel: the operands are rounded to bf16 (exact for callers whose operands are bf16
values, as DeepSeek-V4.1's are) and the op's dot-product order is its own. Heads are summed 0..H-1 in fp32.
"""
from __future__ import annotations

import hashlib
import os

import mlx.core as mx

TQ, TK, NSG = 16, 256, 4

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_SOURCE = r"""
  const int S = int(q_shape[1]);
  const int T = int(k_shape[1]);
  const int c0 = min(int(threadgroup_position_in_grid.x) * TK, T - TK);
  const int r0 = min(int(threadgroup_position_in_grid.y) * TQ, S - TQ);
  const uint tid = thread_position_in_threadgroup.x;
  const float sc = scale[0];

  if constexpr (CAUSAL_MASK || HAS_CAND) {
    bool skip_tile = false;
    if constexpr (CAUSAL_MASK) {
      const int c_start = causal_meta[0];
      const int c_ratio = causal_meta[1];
      const int max_len = (c_start + (r0 + TQ - 1) + 1) / c_ratio;
      if (c0 >= max_len) skip_tile = true;
    }
    if constexpr (HAS_CAND) {
      if (!skip_tile) {
        threadgroup uint any_cand[1];
        if (tid == 0u) any_cand[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_any = 0u;
        const int c_start = CAUSAL_MASK ? causal_meta[0] : 0;
        const int c_ratio = CAUSAL_MASK ? causal_meta[1] : 1;
        // 128 threads check TQ*TK = 4096 bools (32 bools/thread = 8 ulong/uint4? safe byte loop in 8x4)
        for (uint idx = tid; idx < uint(TQ * TK); idx += uint(NSG * 32)) {
          const int rr = int(idx / uint(TK));
          const int cc = int(idx - uint(rr * TK));
          if (cand[(size_t)(r0 + rr) * (size_t)T + (size_t)(c0 + cc)]) {
            if constexpr (CAUSAL_MASK) {
              const int len_r = (c_start + r0 + rr + 1) / c_ratio;
              if (c0 + cc < len_r) { local_any = 1u; break; }
            } else {
              local_any = 1u; break;
            }
          }
        }
        if (simd_any(local_any != 0u)) {
          if (thread_index_in_simdgroup == 0u) any_cand[0] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_cand[0] == 0u) skip_tile = true;
      }
    }
    if (skip_tile) {
      for (uint idx = tid; idx < uint(TQ * TK); idx += uint(NSG * 32)) {
        const int rr = int(idx / uint(TK));
        const int cc = int(idx - uint(rr * TK));
        out[(size_t)(r0 + rr) * (size_t)T + (size_t)(c0 + cc)] = -INFINITY;
      }
      return;
    }
  }

  threadgroup float ws[TQ * H];                        // this tile's head weights, [TQ][H]
  for (uint i = tid; i < TQ * H; i += NSG * 32) ws[i] = float(w[(size_t)r0 * H + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(TQ, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  // Q rows r0.. as a [TQ][H*D] matrix (head h is columns h*D..h*D+D), K rows c0.. as [TK][D] (transposed operand).
  tensor<device elem_t, dextents<int32_t, 2>, tensor_inline> tQ(
      (device elem_t*)q + (size_t)r0 * (H * D), dextents<int32_t, 2>(H * D, TQ));
  tensor<device elem_t, dextents<int32_t, 2>, tensor_inline> tK(
      (device elem_t*)k + (size_t)c0 * D, dextents<int32_t, 2>(D, TK));
  auto b = tK.slice<D, TK>(0, 0);
  auto a0 = tQ.slice<D, TQ>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

  for (int h = 0; h < H; ++h) {
    auto a = tQ.slice<D, TQ>(h * D, 0);
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    #pragma unroll
    for (uint16_t i = 0; i < P.get_capacity(); ++i) {
      if (P.is_valid_element(i)) {
        const auto idx = P.get_multidimensional_index(i);      // (key column, query row) within the tile
        const float s = HAS_SCALE ? P[i] * sc : P[i];
        acc[i] += metal::max(s, 0.0f) * ws[idx[1] * H + h];
      }
    }
  }

  if constexpr (CAUSAL_MASK || HAS_CAND) {
    const int c_start = CAUSAL_MASK ? causal_meta[0] : 0;
    const int c_ratio = CAUSAL_MASK ? causal_meta[1] : 1;
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const int gr = r0 + int(idx[1]);
        const int gc = c0 + int(idx[0]);
        bool ok = true;
        if constexpr (CAUSAL_MASK) {
          const int len_r = (c_start + gr + 1) / c_ratio;
          if (gc >= len_r) ok = false;
        }
        if constexpr (HAS_CAND) {
          if (ok && !cand[(size_t)gr * (size_t)T + (size_t)gc]) ok = false;
        }
        if (!ok) acc[i] = -INFINITY;
      }
    }
  }

  // The tile's [TQ][TK] block of the [S][T] output (row stride T).
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(
      out + (size_t)r0 * T + c0, dextents<int32_t, 2>(TK, TQ), array<int32_t, 2>{1, T});
  acc.store(tO);
"""

_COMPILED: dict = {}
_DUMMY_CAUSAL_META: mx.array | None = None
_DUMMY_CAND: mx.array | None = None


def _get_dummy_mask_inputs():
    global _DUMMY_CAUSAL_META, _DUMMY_CAND
    if _DUMMY_CAUSAL_META is None:
        _DUMMY_CAUSAL_META = mx.array([0, 1], dtype=mx.int32)
        _DUMMY_CAND = mx.zeros((1,), dtype=mx.bool_)
        mx.eval(_DUMMY_CAUSAL_META, _DUMMY_CAND)
    return _DUMMY_CAUSAL_META, _DUMMY_CAND


def _kernel(elem: str, H: int, D: int, has_scale: bool, causal_mask: bool = False, has_cand: bool = False):
    key = (elem, H, D, has_scale, causal_mask, has_cand)
    run = _COMPILED.get(key)
    if run is None:
        consts = (f"  using elem_t = {elem};\n"
                  + "".join(f"  constexpr int {n} = {int(v)};\n"
                            for n, v in (("H", H), ("D", D), ("TQ", TQ), ("TK", TK), ("NSG", NSG),
                                         ("HAS_SCALE", int(has_scale)),
                                         ("CAUSAL_MASK", int(causal_mask)),
                                         ("HAS_CAND", int(has_cand)))))
        source = consts + _SOURCE
        name = f"vmlx_dsa_mpp_index_scores_{hashlib.sha256((_HEADER + source).encode()).hexdigest()[:16]}"
        run = _COMPILED[key] = mx.fast.metal_kernel(
            name=name,
            input_names=["q", "k", "w", "scale", "causal_meta", "cand"],
            output_names=["out"],
            source=source,
            header=_HEADER,
            ensure_row_contiguous=True,
        )
    return run


_ELEM = {mx.bfloat16: "bfloat", mx.float16: "half"}


def _launch(q, k, w, scale: float, *, causal_meta=None, cand=None):
    S, H, D = (int(d) for d in q.shape[1:])
    T = int(k.shape[1])
    use_causal = causal_meta is not None
    use_cand = cand is not None
    d_cm, d_cd = _get_dummy_mask_inputs()
    run = _kernel(_ELEM[q.dtype], H, D, scale != 1.0, use_causal, use_cand)
    return run(
        inputs=[
            q,
            k,
            w,
            mx.array([float(scale)], dtype=mx.float32),
            causal_meta if use_causal else d_cm,
            cand if use_cand else d_cd,
        ],
        grid=(-(-T // TK) * 32 * NSG, -(-S // TQ), 1),
        threadgroup=(32 * NSG, 1, 1),
        output_shapes=[(1, S, T)],
        output_dtypes=[mx.float32],
    )[0]


def mpp_index_requested() -> bool:
    return os.environ.get("VMLX_DSA_MPP_INDEX", "1").strip().lower() not in {"0", "false", "off", "no"}


_AVAILABLE = None


def available() -> bool:
    """Metal 4 tensor ops compile here and this kernel matches an fp32 reference (checked once per process),
    including clamped row/column tails."""
    global _AVAILABLE
    from ..chip_caps import has_nax

    if not has_nax():
        return False
    if _AVAILABLE is None:
        try:
            if mx.default_device() != mx.gpu or not mx.metal.is_available():
                raise RuntimeError("no Metal GPU")
            key = mx.random.key(7)
            k1, k2, k3 = mx.random.split(key, 3)
            S, T, H, D = 40, 600, 4, 128
            q = mx.random.normal((1, S, H, D), key=k1).astype(mx.bfloat16)
            kk = mx.random.normal((1, T, D), key=k2).astype(mx.bfloat16)
            w = mx.random.normal((1, S, H), key=k3)
            got = _launch(q, kk, w, 0.5)
            s = mx.einsum("bshd,btd->bsht", q.astype(mx.float32), kk.astype(mx.float32), stream=mx.cpu)
            ref = mx.sum(mx.maximum(s * 0.5, 0.0) * w[..., None], axis=2, stream=mx.cpu)
            err = (mx.abs(got - ref).max() / mx.maximum(mx.abs(ref).max(), 1e-6)).item()
            _AVAILABLE = bool(err < 1e-4)
        except Exception:
            _AVAILABLE = False
    return _AVAILABLE


def dsa_pool_index_scores_mpp(
    q: mx.array,
    pool_keys: mx.array,
    head_w: mx.array,
    scale: float,
    *,
    enabled: bool = True,
    causal_start: int | None = None,
    causal_ratio: int | None = None,
    cand_mask: mx.array | None = None,
):
    """q (1, S, H, D), pool_keys (1, P, D) — both bf16 or both fp16 — and head_w (1, S, H) fp32/bf16/fp16 ->
    (1, S, P) fp32 = sum_h head_w * relu(scale * q . pool_key), on the matrix units; None when not admitted (callers
    fall back to ``dsa_pool_index_scores`` / the stock path).

    When ``causal_start`` and ``causal_ratio`` (>0) are provided (and ``S >= TQ, P >= TK``), tiles strictly above the
    causal diagonal skip all matrix-unit work and write ``-inf`` directly, and in-tile entries with
    ``k >= (causal_start + q + 1) // causal_ratio`` (or ``cand_mask[q, k] == False``) are masked to ``-inf`` inline.
    """
    if not enabled or not mpp_index_requested():
        return None
    if q.ndim != 4 or pool_keys.ndim != 3 or head_w.ndim != 3:
        return None
    B, S, H, D = (int(d) for d in q.shape)
    if B != 1 or pool_keys.shape[0] != 1 or int(pool_keys.shape[2]) != D or tuple(head_w.shape) != (1, S, H):
        return None
    P = int(pool_keys.shape[1])
    if (q.dtype not in _ELEM or pool_keys.dtype != q.dtype
            or head_w.dtype not in (mx.float32, mx.bfloat16, mx.float16)):
        return None
    if D % 32 or D > 512 or not 1 <= H <= 256 or S < 1 or P < 1 or not float(scale) > 0.0:
        return None
    if not available():
        return None
    use_causal = causal_start is not None and causal_ratio is not None and int(causal_ratio) > 0
    use_cand = cand_mask is not None
    if use_cand:
        if cand_mask.ndim != 2 or tuple(cand_mask.shape) != (S, P) or cand_mask.dtype != mx.bool_:
            return None
    pad_s, pad_p = max(0, TQ - S), max(0, TK - P)
    if pad_s or pad_p:
        if use_causal or use_cand:
            return None
        qq = mx.pad(q, [(0, 0), (0, pad_s), (0, 0), (0, 0)]) if pad_s else q
        ww = mx.pad(head_w, [(0, 0), (0, pad_s), (0, 0)]) if pad_s else head_w
        kk = mx.pad(pool_keys, [(0, 0), (0, pad_p), (0, 0)]) if pad_p else pool_keys
        return _launch(qq, kk, ww, float(scale))[:, :S, :P]
    cm = mx.array([int(causal_start), int(causal_ratio)], dtype=mx.int32) if use_causal else None
    return _launch(q, pool_keys, head_w, float(scale), causal_meta=cm, cand=cand_mask)


# ---------------------------------------------------------------------------
# L = 1..16 Decode / Verify MPP kernel: runs Q[L, H, D] @ K[TK, D]^T directly
# on the M5 matrix units, reading each K[TK, D] tile ONCE from DRAM and reusing
# it across ALL L verify queries and H heads!
# Eliminates the [1, H, L, S] intermediate completely and cuts verify K DRAM
# reads by Lx (e.g. 6x-16x for DSpark/DFlash2/MTP verify!).
# ---------------------------------------------------------------------------
_DECODE_MPP_SOURCE = r"""
  const int S = int(k_shape[1]);
  const int c0 = min(int(threadgroup_position_in_grid.x) * TK, S - TK);
  const uint tid = thread_position_in_threadgroup.x;
  const float sc = scale[0];

  threadgroup float w_sh[LQ * H];
  for (uint i = tid; i < uint(LQ * H); i += 128u) w_sh[i] = float(w[i]);
  threadgroup float tile[TH * TK];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(TH, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  tensor<device elem_t, dextents<int32_t, 2>, tensor_inline> tK(
      (device elem_t*)k + (size_t)c0 * D, dextents<int32_t, 2>(D, TK));
  auto b = tK.slice<D, TK>(0, 0);

  for (int l = 0; l < LQ; ++l) {
    float my_sum = 0.0f;
    for (int h0 = 0; h0 < H; h0 += TH) {
      tensor<device elem_t, dextents<int32_t, 2>, tensor_inline> tQ(
          (device elem_t*)q + (size_t)(l * H + h0) * D, dextents<int32_t, 2>(D, TH));
      auto a = tQ.slice<D, TH>(0, 0);
      auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
      op.run(a, b, P);
      #pragma unroll
      for (uint16_t i = 0; i < P.get_capacity(); ++i) {
        if (P.is_valid_element(i)) {
          const auto idx = P.get_multidimensional_index(i);
          const float s = HAS_SCALE ? P[i] * sc : P[i];
          tile[idx[1] * TK + idx[0]] = metal::max(s, 0.0f) * w_sh[l * H + h0 + idx[1]];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // 128 threads each own 1 key column (TK == 128)
      for (int h = 0; h < TH; ++h) {
        my_sum += tile[h * TK + tid];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[(size_t)l * S + c0 + tid] = my_sum;
  }
"""

_DECODE_COMPILED: dict = {}


def _decode_mpp_kernel(elem: str, L: int, H: int, D: int, TH: int, has_scale: bool):
    key = (elem, L, H, D, TH, has_scale)
    run = _DECODE_COMPILED.get(key)
    if run is None:
        consts = (
            f"  using elem_t = {elem};\n"
            + "".join(
                f"  constexpr int {n} = {int(v)};\n"
                for n, v in (("LQ", L), ("H", H), ("D", D), ("TH", TH), ("TK", 128), ("NSG", 4), ("HAS_SCALE", int(has_scale)))
            )
        )
        source = consts + _DECODE_MPP_SOURCE
        name = f"vmlx_dsa_mpp_decode_{hashlib.sha256((_HEADER + source).encode()).hexdigest()[:16]}"
        run = _DECODE_COMPILED[key] = mx.fast.metal_kernel(
            name=name, input_names=["q", "k", "w", "scale"], output_names=["out"], source=source, header=_HEADER,
            ensure_row_contiguous=True,
        )
    return run


def dsa_decode_index_scores_mpp(
    q: mx.array,
    pool_keys: mx.array,
    head_w: mx.array,
    scale: float = 1.0,
    *,
    enabled: bool = True,
):
    """L = 1..16 zero-padding M5 MPP decode/verify indexer: q (1, L, H, D), k (1, S, D), w (1, L, H) -> (1, L, S) fp32."""
    if not enabled or not mpp_index_requested():
        return None
    if q.ndim != 4 or pool_keys.ndim != 3 or head_w.ndim != 3:
        return None
    B, L, H, D = (int(d) for d in q.shape)
    if B != 1 or not (1 <= L <= 16) or pool_keys.shape[0] != 1 or int(pool_keys.shape[2]) != D or tuple(head_w.shape) != (1, L, H):
        return None
    S = int(pool_keys.shape[1])
    if q.dtype not in _ELEM or pool_keys.dtype != q.dtype or head_w.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        return None
    if D % 32 or D > 512 or H < 16 or H % 16 != 0 or H > 256 or S < 1 or not float(scale) > 0.0:
        return None
    # Keep w_sh[L*H] <= 8 KB (plus tile[32*128]=16 KB <= 24 KB TG SRAM)
    if L * H > 2048:
        return None
    if not available():
        return None
    TH = 32 if (H % 32 == 0) else 16
    if S < 128:
        kk = mx.pad(pool_keys, [(0, 0), (0, 128 - S), (0, 0)])
        run = _decode_mpp_kernel(_ELEM[q.dtype], L, H, D, TH, float(scale) != 1.0)
        return run(
            inputs=[q, kk, head_w, mx.array([float(scale)], dtype=mx.float32)],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, L, 128)],
            output_dtypes=[mx.float32],
        )[0][:, :, :S]
    run = _decode_mpp_kernel(_ELEM[q.dtype], L, H, D, TH, float(scale) != 1.0)
    return run(
        inputs=[q, pool_keys, head_w, mx.array([float(scale)], dtype=mx.float32)],
        grid=(-(-S // 128) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, L, S)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# Weightless QSA Lightning Indexer (M5 NAX matmul2d + M1-M4 Metal 3 fallback):
#   out[s, n] = sum_{h=0..H-1} relu(q[s, h] . k[n]) * scale
# Eliminates [1, S, H, N_blk] FP32 DRAM materialization (1+ GB/layer at 128K!)
# across both M5 NAX and M1-M4 Metal 3 GPUs.
# ---------------------------------------------------------------------------
_QSA_NAX_SOURCE = r"""
  const int S = int(q_shape[1]);
  const int T = int(k_shape[1]);
  const int c0 = min(int(threadgroup_position_in_grid.x) * TK, T - TK);
  const int r0 = min(int(threadgroup_position_in_grid.y) * TQ, S - TQ);
  const float sc = scale[0];

  constexpr auto desc = matmul2d_descriptor(TQ, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  tensor<device elem_t, dextents<int32_t, 2>, tensor_inline> tQ(
      (device elem_t*)q + (size_t)r0 * (H * D), dextents<int32_t, 2>(H * D, TQ));
  tensor<device elem_t, dextents<int32_t, 2>, tensor_inline> tK(
      (device elem_t*)k + (size_t)c0 * D, dextents<int32_t, 2>(D, TK));
  auto b = tK.slice<D, TK>(0, 0);
  auto a0 = tQ.slice<D, TQ>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

  for (int h = 0; h < H; ++h) {
    auto a = tQ.slice<D, TQ>(h * D, 0);
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    #pragma unroll
    for (uint16_t i = 0; i < P.get_capacity(); ++i) {
      if (P.is_valid_element(i)) {
        acc[i] += metal::max(P[i], 0.0f);
      }
    }
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] *= sc;
  }

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(
      out + (size_t)r0 * T + c0, dextents<int32_t, 2>(TK, TQ), array<int32_t, 2>{1, T});
  acc.store(tO);
"""

_QSA_M3_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_QSA_M3_SOURCE = r"""
  // 4 SGs (128 threads) own TQ=16 x TK=32 output tile (2x2 SG layout -> 8x16 = 2 half8x8 tiles/SG).
  // Stages K_sh[32][32] ONCE per d0 slice and reuses across up to 4 query heads simultaneously!
  const int S = int(q_shape[1]);
  const int T = int(k_shape[1]);
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const int sg_r = int(sg >> 1u) * 8;
  const int sg_c = int(sg & 1u) * 16;
  const int r0 = int(threadgroup_position_in_grid.y) * 16;
  const int c0 = int(threadgroup_position_in_grid.x) * 32;
  if (r0 >= S || c0 >= T) return;
  const float sc = scale[0];

  constexpr int LD = 40;
  threadgroup half K_sh[32 * LD];
  threadgroup half Q_sh[4][16 * LD];
  threadgroup float P_sh[16 * 32];
  threadgroup float A_sh[16 * 32];

  for (uint i = tid; i < 16u * 32u; i += 128u) A_sh[i] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int h0 = 0; h0 < H; h0 += 4) {
    const int hb = min(4, H - h0);
    simdgroup_float8x8 acc0[4];
    simdgroup_float8x8 acc1[4];
    #pragma clang loop unroll(full)
    for (int hh = 0; hh < 4; ++hh) {
      acc0[hh] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc1[hh] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (int d0 = 0; d0 < D; d0 += 32) {
      // Load K[32, 32] ONCE using 64-bit vec<T, 4> loads (256 vec4 = 2 per thread!)
      for (uint idx4 = tid; idx4 < (32u * 32u) / 4u; idx4 += 128u) {
        const int c = int(idx4 >> 3u);
        const int dd = int((idx4 & 7u) * 4u);
        const int gc = c0 + c;
        if (gc < T) {
          const vec<ElemT, 4> v = *reinterpret_cast<const device vec<ElemT, 4>*>(k + (size_t)gc * D + d0 + dd);
          K_sh[c * LD + dd + 0] = half(v.x);
          K_sh[c * LD + dd + 1] = half(v.y);
          K_sh[c * LD + dd + 2] = half(v.z);
          K_sh[c * LD + dd + 3] = half(v.w);
        } else {
          K_sh[c * LD + dd + 0] = half(0.0h);
          K_sh[c * LD + dd + 1] = half(0.0h);
          K_sh[c * LD + dd + 2] = half(0.0h);
          K_sh[c * LD + dd + 3] = half(0.0h);
        }
      }
      // Load Q[hb, 16, 32] using vec<T, 4> loads (128 vec4/head = 1 per thread!)
      for (int hh = 0; hh < hb; ++hh) {
        const int r = int(tid >> 3u);
        const int dd = int((tid & 7u) * 4u);
        const int gr = r0 + r;
        if (gr < S) {
          const vec<ElemT, 4> v = *reinterpret_cast<const device vec<ElemT, 4>*>(
              q + ((size_t)gr * H + (h0 + hh)) * D + d0 + dd);
          Q_sh[hh][r * LD + dd + 0] = half(v.x);
          Q_sh[hh][r * LD + dd + 1] = half(v.y);
          Q_sh[hh][r * LD + dd + 2] = half(v.z);
          Q_sh[hh][r * LD + dd + 3] = half(v.w);
        } else {
          Q_sh[hh][r * LD + dd + 0] = half(0.0h);
          Q_sh[hh][r * LD + dd + 1] = half(0.0h);
          Q_sh[hh][r * LD + dd + 2] = half(0.0h);
          Q_sh[hh][r * LD + dd + 3] = half(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int dd = 0; dd < 32; dd += 8) {
        simdgroup_half8x8 b0, b1;
        simdgroup_load(b0, K_sh + (sg_c + 0) * LD + dd, LD, ulong2(0, 0), true);
        simdgroup_load(b1, K_sh + (sg_c + 8) * LD + dd, LD, ulong2(0, 0), true);
        #pragma clang loop unroll(full)
        for (int hh = 0; hh < 4; ++hh) {
          if (hh < hb) {
            simdgroup_half8x8 a;
            simdgroup_load(a, Q_sh[hh] + sg_r * LD + dd, LD);
            simdgroup_multiply_accumulate(acc0[hh], a, b0, acc0[hh]);
            simdgroup_multiply_accumulate(acc1[hh], a, b1, acc1[hh]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int hh = 0; hh < hb; ++hh) {
      simdgroup_store(acc0[hh], P_sh + sg_r * 32 + sg_c + 0, 32);
      simdgroup_store(acc1[hh], P_sh + sg_r * 32 + sg_c + 8, 32);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 16u * 32u; i += 128u) {
        A_sh[i] += metal::max(P_sh[i], 0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (uint i = tid; i < 16u * 32u; i += 128u) {
    const int r = int(i >> 5u);
    const int c = int(i & 31u);
    const int gr = r0 + r;
    const int gc = c0 + c;
    if (gr < S && gc < T) {
      out[(size_t)gr * T + gc] = A_sh[i] * sc;
    }
  }
"""

_QSA_NAX_COMPILED: dict = {}
_QSA_M3_COMPILED: dict = {}


def _qsa_nax_kernel(elem: str, H: int, D: int):
    key = (elem, H, D)
    run = _QSA_NAX_COMPILED.get(key)
    if run is None:
        consts = (
            f"  using elem_t = {elem};\n"
            + "".join(
                f"  constexpr int {n} = {int(v)};\n"
                for n, v in (("H", H), ("D", D), ("TQ", TQ), ("TK", TK), ("NSG", NSG))
            )
        )
        source = consts + _QSA_NAX_SOURCE
        name = f"vmlx_qsa_nax_index_{hashlib.sha256((_HEADER + source).encode()).hexdigest()[:16]}"
        run = _QSA_NAX_COMPILED[key] = mx.fast.metal_kernel(
            name=name,
            input_names=["q", "k", "scale"],
            output_names=["out"],
            source=source,
            header=_HEADER,
            ensure_row_contiguous=True,
        )
    return run


def _qsa_m3_kernel(H: int, D: int):
    key = (H, D)
    run = _QSA_M3_COMPILED.get(key)
    if run is None:
        consts = f"  constexpr int H = {int(H)};\n  constexpr int D = {int(D)};\n"
        source = consts + _QSA_M3_SOURCE
        name = f"vmlx_qsa_m3_index_h{H}_d{D}"
        run = _QSA_M3_COMPILED[key] = mx.fast.metal_kernel(
            name=name,
            input_names=["q", "k", "scale"],
            output_names=["out"],
            source=source,
            header=_QSA_M3_HEADER,
            ensure_row_contiguous=True,
        )
    return run


def qsa_index_scores_fused(
    q: mx.array,
    pool_keys: mx.array,
    scale: float,
    *,
    enabled: bool = True,
) -> mx.array | None:
    """Fused QSA Lightning Indexer ``sum_h relu(q . k) * scale`` -> ``[1, S, P]`` fp32.

    Uses Metal 4 NAX ``matmul2d`` on M5+ and ``simdgroup_half8x8`` on M1-M4,
    eliminating the ``[1, S, H, P]`` FP32 DRAM intermediate completely.
    """
    if not enabled or not mpp_index_requested():
        return None
    if os.environ.get("VMLX_QSA_FUSED_INDEXER", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    if q.ndim != 4 or pool_keys.ndim != 3:
        return None
    B, S, H, D = (int(d) for d in q.shape)
    if B != 1 or int(pool_keys.shape[0]) != 1 or int(pool_keys.shape[2]) != D:
        return None
    P = int(pool_keys.shape[1])
    if q.dtype not in _ELEM or pool_keys.dtype != q.dtype:
        return None
    if (D % 32) != 0 or D > 512 or not (1 <= H <= 64) or S < 1 or P < 1:
        return None

    sc_arr = mx.array([float(scale)], dtype=mx.float32)
    if available():
        pad_s, pad_p = max(0, TQ - S), max(0, TK - P)
        qq = mx.pad(q, [(0, 0), (0, pad_s), (0, 0), (0, 0)]) if pad_s else q
        kk = mx.pad(pool_keys, [(0, 0), (0, pad_p), (0, 0)]) if pad_p else pool_keys
        s_eff = S + pad_s
        p_eff = P + pad_p
        out = _qsa_nax_kernel(_ELEM[q.dtype], H, D)(
            inputs=[qq, kk, sc_arr],
            grid=(-(-p_eff // TK) * 32 * NSG, -(-s_eff // TQ), 1),
            threadgroup=(32 * NSG, 1, 1),
            output_shapes=[(1, s_eff, p_eff)],
            output_dtypes=[mx.float32],
        )[0]
        return out[:, :S, :P] if (pad_s or pad_p) else out

    out = _qsa_m3_kernel(H, D)(
        inputs=[q, pool_keys, sc_arr],
        template=[("ElemT", q.dtype)],
        grid=(-(-P // 32) * 128, -(-S // 16), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, S, P)],
        output_dtypes=[mx.float32],
    )[0]
    return out
