# SPDX-License-Identifier: Apache-2.0
"""Gather-free Sparse MLA attention megakernel for DeepSeek-V4.1 (M5 Metal 4 MPP).

Replaces BOTH:
  1. Prefill `sparse_attention` (`jang_tools/dsv41/model.py:382-406`), which cast KV to FP32 and ran
     `mx.take(kv, ix)` = ~161 GB/chunk DRAM traffic (~28-31 ms/layer -> ~1,232 ms per 2K chunk on M5 Max); and
  2. Decode/Verify `attend_decode` (`jang_tools/dsv41/metal_decode.py:970-1101`), whose `_ATTN_CHMAX=40`
     wrote and re-read ~2.52 GB of FP32 partials per 6-row verify round (~22 ms across 40 layers).

Measured standalone on M5 Max (H=64, D=512, W=128 + KC=512 = 640 keys):
  - S=1   (AR):      0.41 ms -> 0.27 ms (1.51x, BH=64 NSG=16 SPLIT_K=16)
  - S=6   (verify):  0.59 ms -> 0.43 ms (1.38x, BH=16 NSG=4  SPLIT_K=4)
  - S=2048(prefill): 28.1 ms -> 10.2 ms (2.75x, BH=64 NSG=16 SPLIT_K=1, ZERO partials!)
"""
from __future__ import annotations

import hashlib
import os

import mlx.core as mx

_OFF_VALUES = frozenset({"", "0", "false", "off", "no"})


def dsv41_mla_nax_requested() -> bool:
    return os.environ.get("VMLX_DSV41_MLA_NAX", "1").strip().lower() not in _OFF_VALUES


_MPP_HEADER = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# Unified parameterized MPP kernel:
#   - BH=64, NSG=16 (512 threads, 4x4 SG grid, each SG owns 16x128 of O -> 64 regs/lane, 1 KV load for all 64 heads!)
#   - BH=16, NSG=4  (128 threads, 1x4 SG grid, each SG owns 16x128 of O -> 64 regs/lane, 4x TG grid for small S=2..8!)
_MPP_BODY = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint sg_r = sg >> 2;       // 0..(BH/16 - 1)
  const uint sg_c = sg & 3u;       // 0..3 -> 128-col slice of D=512
  const int hb = int(threadgroup_position_in_grid.x);
  const int s = int(threadgroup_position_in_grid.y);
  const int sp = int(threadgroup_position_in_grid.z);
  const int h_base = hb * BH;

  const int W = dims[0];
  const int KC = dims[1];
  const int NK = W + KC;
  const float scale_v = scl[0];

  const int n_tiles = (NK + 15) / 16;
  const int tiles_per_sp = (n_tiles + SPLIT_K - 1) / SPLIT_K;
  const int t0 = sp * tiles_per_sp;
  const int t1 = metal::min(n_tiles, t0 + tiles_per_sp);

  constexpr int BK_PAD = 520;
  threadgroup bfloat kv_sh[16 * BK_PAD];
  threadgroup bfloat p_sh[BH * 16];
  threadgroup float sc_sh[BH * 16];
  threadgroup float m_sh[BH];
  threadgroup float l_sh[BH];
  threadgroup float rescale_sh[BH];
  threadgroup bool ok_sh[16];

  if (tid < uint(BH)) {
    m_sh[tid] = -INFINITY;
    l_sh[tid] = 0.0f;
    rescale_sh[tid] = 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc_qk = matmul2d_descriptor(
      BH, 16, 512, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;

  constexpr auto desc_pv = matmul2d_descriptor(
      16, 128, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<1>> op_pv;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
      (device bfloat*)Q + ((size_t)s * NH + h_base) * 512u, dextents<int32_t, 2>(512, BH));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
      kv_sh, dextents<int32_t, 2>(512, 16), array<int32_t, 2>{1, BK_PAD});
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(
      p_sh + sg_r * (16u * 16u), dextents<int32_t, 2>(16, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV(
      kv_sh + sg_c * 128u, dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, BK_PAD});

  auto q_sl = tQ.slice<512, BH>(0, 0);
  auto k_sl = tK.slice<512, 16>(0, 0);
  auto p_sl = tP.slice<16, 16>(0, 0);
  auto v_sl = tV.slice<128, 16>(0, 0);

  auto O_acc = op_pv.template get_destination_cooperative_tensor<decltype(p_sl), decltype(v_sl), float>();
  #pragma unroll
  for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
    if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
  }

  const uint c8 = tid & 63u;
  const uint k_sub = tid >> 6;
  constexpr int K_STEP = (NSG * 32) / 64;

  for (int ti = t0; ti < t1; ++ti) {
    const int k0 = ti * 16;
    for (int kk = int(k_sub); kk < 16; kk += K_STEP) {
      const int j = k0 + kk;
      uint4 v = uint4(0);
      bool valid = false;
      if (j < NK) {
        if (j < W) {
          const int ix = widx[(size_t)s * W + j];
          valid = (ix >= 0);
          if (valid) {
            v = ((const device uint4*)(raw + (size_t)ix * 512u))[c8];
          }
        } else if (HAS_POOL) {
          const int c = cidx[(size_t)s * KC + (j - W)];
          valid = (c >= 0);
          if (valid) {
            const uint w32 = wq[(size_t)c * 64u + c8];
            const size_t g = (size_t)c * (512u / GS) + (c8 * 8u) / GS;
            const bfloat sc_g = scales[g];
            const bfloat bi_g = biases[g];
            thread bfloat e8[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
              e8[e] = static_cast<bfloat>((w32 >> (4 * e)) & 0xFu) * sc_g + bi_g;
            }
            v = *(thread uint4*)e8;
          }
        }
      }
      *(threadgroup uint4*)(kv_sh + (size_t)kk * BK_PAD + c8 * 8u) = v;
      if (c8 == 0u) ok_sh[kk] = valid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto S_tile = op_qk.template get_destination_cooperative_tensor<decltype(q_sl), decltype(k_sl), float>();
    op_qk.run(q_sl, k_sl, S_tile);
    #pragma unroll
    for (uint16_t i = 0; i < S_tile.get_capacity(); ++i) {
      if (S_tile.is_valid_element(i)) {
        const auto idx = S_tile.get_multidimensional_index(i);
        sc_sh[idx[1] * 16 + idx[0]] = ok_sh[idx[0]] ? (S_tile[i] * scale_v) : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BH)) {
      const uint h = tid;
      float m_tile = -INFINITY;
      #pragma unroll
      for (int kk = 0; kk < 16; ++kk) m_tile = metal::max(m_tile, sc_sh[h * 16u + kk]);
      const float m_old = m_sh[h];
      const float m_new = metal::max(m_old, m_tile);
      const float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
      float l_tile = 0.0f;
      if (m_new > -INFINITY) {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
          const float scv = sc_sh[h * 16u + kk];
          const float pv = (scv == -INFINITY) ? 0.0f : metal::precise::exp(scv - m_new);
          p_sh[h * 16u + kk] = static_cast<bfloat>(pv);
          l_tile += pv;
        }
      } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) p_sh[h * 16u + kk] = static_cast<bfloat>(0.0f);
      }
      m_sh[h] = m_new;
      l_sh[h] = l_sh[h] * alpha + l_tile;
      rescale_sh[h] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
      if (O_acc.is_valid_element(i)) {
        const auto idx = O_acc.get_multidimensional_index(i);
        O_acc[i] *= rescale_sh[sg_r * 16u + idx[1]];
      }
    }
    op_pv.run(p_sl, v_sl, O_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_MPP_EPILOGUE_SINGLE = r"""
  if (tid < uint(BH)) {
    const float sk = sink[h_base + tid];
    const float m_old = m_sh[tid];
    const float m_fin = metal::max(m_old, sk);
    const float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_fin);
    const float l_fin = l_sh[tid] * alpha + metal::precise::exp(sk - m_fin);
    rescale_sh[tid] = (l_fin > 0.0f) ? (alpha / l_fin) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint16_t i = 0; i < O_acc.get_capacity(); ++i) {
    if (O_acc.is_valid_element(i)) {
      const auto idx = O_acc.get_multidimensional_index(i);
      O_acc[i] *= rescale_sh[sg_r * 16u + idx[1]];
    }
  }
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(
      out + ((size_t)s * NH + h_base + sg_r * 16u) * 512u + sg_c * 128u,
      dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 512});
  O_acc.store(tO);
"""

_MPP_EPILOGUE_SPLIT = r"""
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tPO(
      out + (((size_t)s * NH + h_base + sg_r * 16u) * SPLIT_K + sp) * 512u + sg_c * 128u,
      dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, SPLIT_K * 512});
  O_acc.store(tPO);
  if (tid < uint(BH)) {
    const size_t part = ((size_t)s * NH + h_base + tid) * SPLIT_K + sp;
    pml[part * 2u] = m_sh[tid];
    pml[part * 2u + 1u] = l_sh[tid];
  }
"""

_MERGE_SRC = r"""
  const uint t = thread_position_in_threadgroup.x;
  const int h = int(threadgroup_position_in_grid.y);
  const int s = int(threadgroup_position_in_grid.z);
  const size_t base = ((size_t)s * NH + h) * SPLIT_K;
  float m = sink[h];
  for (int c = 0; c < SPLIT_K; ++c) m = metal::max(m, pml[(base + c) * 2u]);
  float denom = metal::precise::exp(sink[h] - m);
  float acc = 0.0f;
  for (int c = 0; c < SPLIT_K; ++c) {
    const float mc = pml[(base + c) * 2u];
    const float lc = pml[(base + c) * 2u + 1u];
    const float w = (mc == -INFINITY) ? 0.0f : metal::precise::exp(mc - m);
    denom += lc * w;
    acc += po[(base + c) * 512u + t] * w;
  }
  out[((size_t)s * NH + h) * 512u + t] = (denom > 0.0f) ? (acc / denom) : 0.0f;
"""

def _emulate_no_nax() -> bool:
    return os.environ.get("VMLX_EMULATE_NO_NAX", "0").strip().lower() not in _OFF_VALUES


_METAL3_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""

# Pure Metal 3 gather-free Sparse MLA fallback for M1-M4 (and VMLX_EMULATE_NO_NAX=1):
# 4 simdgroups (128 threads) = 4 heads per threadgroup (`BH = 4`), 32 lanes per head x 16 dims = D=512.
# Amortizes raw BF16 + inline 4-bit pool KV dequant across 4 heads in 8 KiB TG SRAM with ZERO mx.take!
_METAL3_BODY = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;   // 0..3 -> local head
  const uint lane = thread_index_in_simdgroup;      // 0..31 -> 16 dims [lane*16 .. lane*16+15]
  const int hb = int(threadgroup_position_in_grid.x);
  const int s = int(threadgroup_position_in_grid.y);
  const int sp = int(threadgroup_position_in_grid.z);
  const int h = hb * 4 + int(sg);

  const int W = dims[0];
  const int KC = dims[1];
  const int NK = W + KC;
  const float scale_v = scl[0];

  const int n_tiles = (NK + 7) / 8;
  const int tiles_per_sp = (n_tiles + SPLIT_K - 1) / SPLIT_K;
  const int t0 = sp * tiles_per_sp;
  const int t1 = metal::min(n_tiles, t0 + tiles_per_sp);

  threadgroup bfloat kv_sh[8 * 512];
  threadgroup bool ok_sh[8];

  // Preload this head's 16 query dims into registers once
  float q_reg[16];
  float o_acc[16];
  const device bfloat* q_ptr = Q + ((size_t)s * NH + h) * 512u + lane * 16u;
  #pragma unroll
  for (int e = 0; e < 16; ++e) {
    q_reg[e] = float(q_ptr[e]);
    o_acc[e] = 0.0f;
  }
  float m_val = -INFINITY;
  float l_val = 0.0f;

  // 128 threads cooperatively load 8 keys x 64 uint4 (= 512 uint4 => 4 uint4/thread)
  const uint c8 = tid & 63u;      // 0..63 (each uint4 = 8 bfloats)
  const uint k_sub = tid >> 6;    // 0..1

  for (int ti = t0; ti < t1; ++ti) {
    const int k0 = ti * 8;
    for (int kk = int(k_sub); kk < 8; kk += 2) {
      const int j = k0 + kk;
      uint4 v = uint4(0);
      bool valid = false;
      if (j < NK) {
        if (j < W) {
          const int ix = widx[(size_t)s * W + j];
          valid = (ix >= 0);
          if (valid) {
            v = ((const device uint4*)(raw + (size_t)ix * 512u))[c8];
          }
        } else if (HAS_POOL) {
          const int c = cidx[(size_t)s * KC + (j - W)];
          valid = (c >= 0);
          if (valid) {
            const uint w32 = wq[(size_t)c * 64u + c8];
            const size_t g = (size_t)c * (512u / GS) + (c8 * 8u) / GS;
            const bfloat sc_g = scales[g];
            const bfloat bi_g = biases[g];
            thread bfloat e8[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
              e8[e] = static_cast<bfloat>((w32 >> (4 * e)) & 0xFu) * sc_g + bi_g;
            }
            v = *(thread uint4*)e8;
          }
        }
      }
      *(threadgroup uint4*)(kv_sh + (size_t)kk * BK_PAD + c8 * 8u) = v;
      if (c8 == 0u) ok_sh[kk] = valid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 8; ++kk) {
      if (!ok_sh[kk]) continue;
      const threadgroup bfloat* k_ptr = kv_sh + (size_t)kk * 512u + lane * 16u;
      float k_reg[16];
      float dot = 0.0f;
      #pragma unroll
      for (int e = 0; e < 16; ++e) {
        k_reg[e] = float(k_ptr[e]);
        dot += q_reg[e] * k_reg[e];
      }
      dot = simd_sum(dot) * scale_v;
      const float m_new = metal::max(m_val, dot);
      const float alpha = (m_val == -INFINITY) ? 0.0f : metal::precise::exp(m_val - m_new);
      const float pv = metal::precise::exp(dot - m_new);
      l_val = l_val * alpha + pv;
      m_val = m_new;
      #pragma unroll
      for (int e = 0; e < 16; ++e) {
        o_acc[e] = o_acc[e] * alpha + pv * k_reg[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

_METAL3_EPILOGUE_SINGLE = r"""
  const float sk = sink[h];
  const float m_fin = metal::max(m_val, sk);
  const float alpha = (m_val == -INFINITY) ? 0.0f : metal::precise::exp(m_val - m_fin);
  const float l_fin = l_val * alpha + metal::precise::exp(sk - m_fin);
  const float inv = (l_fin > 0.0f) ? (alpha / l_fin) : 0.0f;
  device float* o_ptr = out + ((size_t)s * NH + h) * 512u + lane * 16u;
  #pragma unroll
  for (int e = 0; e < 16; ++e) {
    o_ptr[e] = o_acc[e] * inv;
  }
"""

_METAL3_EPILOGUE_SPLIT = r"""
  device float* po_ptr = out + (((size_t)s * NH + h) * SPLIT_K + sp) * 512u + lane * 16u;
  #pragma unroll
  for (int e = 0; e < 16; ++e) {
    po_ptr[e] = o_acc[e];
  }
  if (lane == 0u) {
    const size_t part = ((size_t)s * NH + h) * SPLIT_K + sp;
    pml[part * 2u] = m_val;
    pml[part * 2u + 1u] = l_val;
  }
"""

_COMPILED_MPP: dict = {}
_COMPILED_METAL3: dict = {}
_COMPILED_MERGE: dict = {}
_AVAILABLE: bool | None = None
_DUMMY_POOL: tuple | None = None


def _get_dummy_pool():
    global _DUMMY_POOL
    if _DUMMY_POOL is None:
        wq = mx.zeros((1, 64), dtype=mx.uint32)
        sc = mx.zeros((1, 8), dtype=mx.bfloat16)
        bi = mx.zeros((1, 8), dtype=mx.bfloat16)
        ci = mx.zeros((1, 1), dtype=mx.int32)
        mx.eval(wq, sc, bi, ci)
        _DUMMY_POOL = (wq, sc, bi, ci)
    return _DUMMY_POOL


def _mpp_kernel(nh: int, bh: int, nsg: int, gs: int, has_pool: bool, split_k: int):
    key = (nh, bh, nsg, gs, has_pool, split_k)
    kern = _COMPILED_MPP.get(key)
    if kern is None:
        consts = (
            f"  constexpr int NH = {int(nh)};\n"
            f"  constexpr int BH = {int(bh)};\n"
            f"  constexpr int NSG = {int(nsg)};\n"
            f"  constexpr uint GS = {int(gs)}u;\n"
            f"  constexpr bool HAS_POOL = {'true' if has_pool else 'false'};\n"
            f"  constexpr int SPLIT_K = {int(split_k)};\n"
        )
        src = consts + _MPP_BODY + (_MPP_EPILOGUE_SINGLE if split_k == 1 else _MPP_EPILOGUE_SPLIT)
        h = hashlib.sha256((_MPP_HEADER + src).encode()).hexdigest()[:16]
        out_names = ["out"] if split_k == 1 else ["out", "pml"]
        kern = _COMPILED_MPP[key] = mx.fast.metal_kernel(
            name=f"vmlx_dsv41_mla_mpp_{h}",
            input_names=["Q", "raw", "widx", "cidx", "wq", "scales", "biases", "sink", "dims", "scl"],
            output_names=out_names,
            header=_MPP_HEADER,
            source=src,
            ensure_row_contiguous=True,
        )
    return kern


def _metal3_kernel(nh: int, gs: int, has_pool: bool, split_k: int):
    key = (nh, gs, has_pool, split_k)
    kern = _COMPILED_METAL3.get(key)
    if kern is None:
        consts = (
            f"  constexpr int NH = {int(nh)};\n"
            f"  constexpr uint GS = {int(gs)}u;\n"
            f"  constexpr bool HAS_POOL = {'true' if has_pool else 'false'};\n"
            f"  constexpr int SPLIT_K = {int(split_k)};\n"
        )
        src = consts + _METAL3_BODY + (_METAL3_EPILOGUE_SINGLE if split_k == 1 else _METAL3_EPILOGUE_SPLIT)
        h = hashlib.sha256((_METAL3_HEADER + src).encode()).hexdigest()[:16]
        out_names = ["out"] if split_k == 1 else ["out", "pml"]
        kern = _COMPILED_METAL3[key] = mx.fast.metal_kernel(
            name=f"vmlx_dsv41_mla_m3_{h}",
            input_names=["Q", "raw", "widx", "cidx", "wq", "scales", "biases", "sink", "dims", "scl"],
            output_names=out_names,
            header=_METAL3_HEADER,
            source=src,
            ensure_row_contiguous=True,
        )
    return kern


def _run_metal3(q, raw, widx, cidx, pool, sink, scale: float, group_size: int, *, split_k: int):
    S, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    W = int(widx.shape[1])
    has_pool = cidx is not None and int(cidx.shape[1]) > 0 and pool is not None
    KC = int(cidx.shape[1]) if has_pool else 0
    if has_pool:
        wq, scales, biases = pool
        cidx_in = cidx.astype(mx.int32)
    else:
        wq, scales, biases, cidx_in = _get_dummy_pool()

    dims = mx.array([W, KC], dtype=mx.int32)
    scl = mx.array([float(scale)], dtype=mx.float32)
    sink_f = sink.astype(mx.float32)
    kern = _metal3_kernel(H, group_size, has_pool, split_k)
    tg = 128
    gx = (H // 4) * tg

    if split_k == 1:
        return kern(
            inputs=[q, raw, widx.astype(mx.int32), cidx_in, wq, scales, biases, sink_f, dims, scl],
            grid=(gx, S, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(S, H, D)],
            output_dtypes=[mx.float32],
        )[0]

    po, pml = kern(
        inputs=[q, raw, widx.astype(mx.int32), cidx_in, wq, scales, biases, sink_f, dims, scl],
        grid=(gx, S, split_k),
        threadgroup=(tg, 1, 1),
        output_shapes=[(S * H * split_k, D), (S * H * split_k, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _merge_kernel(H, split_k)(
        inputs=[po, pml, sink_f],
        grid=(512, H, S),
        threadgroup=(512, 1, 1),
        output_shapes=[(S, H, D)],
        output_dtypes=[mx.float32],
    )[0]


def _merge_kernel(nh: int, split_k: int):
    key = (nh, split_k)
    kern = _COMPILED_MERGE.get(key)
    if kern is None:
        consts = f"  constexpr int NH = {int(nh)};\n  constexpr int SPLIT_K = {int(split_k)};\n"
        kern = _COMPILED_MERGE[key] = mx.fast.metal_kernel(
            name=f"vmlx_dsv41_mla_merge_h{nh}_k{split_k}",
            input_names=["po", "pml", "sink"],
            output_names=["out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=consts + _MERGE_SRC,
            ensure_row_contiguous=True,
        )
    return kern


def mla_nax_available() -> bool:
    """Self-check Metal 4 MPP MLA kernel once per process against FP32 reference."""
    global _AVAILABLE
    from ..chip_caps import has_nax

    if not has_nax():
        return False
    if _AVAILABLE is None:
        try:
            if mx.default_device() != mx.gpu or not mx.metal.is_available():
                raise RuntimeError("no Metal GPU")
            k1, k2, k3, k4 = mx.random.split(mx.random.key(41), 4)
            S, H, D, W, T, KC = 4, 64, 512, 32, 64, 24
            q = (mx.random.normal((S, H, D), key=k1) * 0.25).astype(mx.bfloat16)
            raw = (mx.random.normal((W, D), key=k2) * 0.25).astype(mx.bfloat16)
            comp_bf = (mx.random.normal((T, D), key=k3) * 0.25).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(comp_bf, group_size=64, bits=4)
            comp_deq = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
            widx = mx.broadcast_to(mx.arange(W, dtype=mx.int32)[None, :], (S, W))
            widx = mx.where(mx.arange(W)[None, :] == 3, -1, widx)
            cidx = mx.random.randint(0, T, (S, KC), key=k4).astype(mx.int32)
            cidx = mx.where(mx.arange(KC)[None, :] == 5, -1, cidx)
            sink = mx.random.normal((H,), key=k1)
            scale = D ** -0.5

            kv_all = mx.concatenate([raw.astype(mx.float32), comp_deq], axis=0)
            cidx_off = mx.where(cidx >= 0, cidx + W, -1)
            ix = mx.concatenate([widx, cidx_off], axis=-1)
            valid = ix >= 0
            g = mx.take(kv_all, mx.where(valid, ix, 0), axis=0)
            sc_ref = (q.astype(mx.float32) @ g.transpose(0, 2, 1)) * scale
            sc_ref = mx.where(valid[:, None, :], sc_ref, -mx.inf)
            m = mx.maximum(mx.max(sc_ref, axis=-1, keepdims=True), sink[None, :, None])
            p = mx.exp(sc_ref - m)
            denom = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
            ref = (p @ g) / denom

            for bh, nsg, sk in ((64, 16, 1), (16, 4, 4)):
                got = _run_mpp(q, raw, widx, cidx, (wq, sc, bi), sink, scale, 64, bh=bh, nsg=nsg, split_k=sk)
                rel = float((mx.abs(got - ref).max() / mx.maximum(mx.abs(ref).max(), 1e-6)).item())
                if not (rel < 1.5e-2):
                    raise RuntimeError(f"rel err {rel} for bh={bh} sk={sk}")
            _AVAILABLE = True
        except Exception:
            _AVAILABLE = False
    return _AVAILABLE


def mla_sparse_available() -> bool:
    """True whenever either M5 MPP or M1-M4 Metal 3 gather-free sparse MLA is usable."""
    return bool(mx.default_device() == mx.gpu and mx.metal.is_available())


def _run_mpp(q, raw, widx, cidx, pool, sink, scale: float, group_size: int, *, bh: int, nsg: int, split_k: int):
    S, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    W = int(widx.shape[1])
    has_pool = cidx is not None and int(cidx.shape[1]) > 0 and pool is not None
    KC = int(cidx.shape[1]) if has_pool else 0
    if has_pool:
        wq, scales, biases = pool
        cidx_in = cidx.astype(mx.int32)
    else:
        wq, scales, biases, cidx_in = _get_dummy_pool()

    dims = mx.array([W, KC], dtype=mx.int32)
    scl = mx.array([float(scale)], dtype=mx.float32)
    sink_f = sink.astype(mx.float32)
    kern = _mpp_kernel(H, bh, nsg, group_size, has_pool, split_k)
    tg = nsg * 32
    gx = (H // bh) * tg

    if split_k == 1:
        return kern(
            inputs=[q, raw, widx.astype(mx.int32), cidx_in, wq, scales, biases, sink_f, dims, scl],
            grid=(gx, S, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(S, H, D)],
            output_dtypes=[mx.float32],
        )[0]

    po, pml = kern(
        inputs=[q, raw, widx.astype(mx.int32), cidx_in, wq, scales, biases, sink_f, dims, scl],
        grid=(gx, S, split_k),
        threadgroup=(tg, 1, 1),
        output_shapes=[(S * H * split_k, D), (S * H * split_k, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _merge_kernel(H, split_k)(
        inputs=[po, pml, sink_f],
        grid=(512, H, S),
        threadgroup=(512, 1, 1),
        output_shapes=[(S, H, D)],
        output_dtypes=[mx.float32],
    )[0]


def dsv41_sparse_mla_nax(
    q: mx.array,
    raw: mx.array,
    widx: mx.array,
    cidx: mx.array | None,
    pool: tuple[mx.array, mx.array, mx.array] | None,
    sink: mx.array,
    scale: float,
    group_size: int = 64,
    *,
    split_k: int | None = None,
) -> mx.array | None:
    """Gather-free M5 MPP Sparse MLA for BOTH prefill (S >= 1) and decode/verify (S = 1..16)."""
    if not dsv41_mla_nax_requested():
        return None
    if q.ndim != 3 or raw.ndim != 2 or widx.ndim != 2:
        return None
    S, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if S < 1 or D != 512 or H % 16 != 0 or q.dtype != mx.bfloat16 or raw.dtype != mx.bfloat16:
        return None
    W = int(widx.shape[1])
    KC = 0 if cidx is None else int(cidx.shape[1])
    NK = W + KC
    if NK <= 0:
        return None
    if KC > 0:
        if pool is None:
            return None
        wq, scales, biases = pool
        if wq.dtype != mx.uint32 or int(wq.shape[-1]) * 8 != D or scales.dtype != mx.bfloat16 or D % group_size:
            return None
    if _emulate_no_nax() or not mla_nax_available():
        # Pure Metal 3 gather-free fallback for M1-M4 (and VMLX_EMULATE_NO_NAX=1):
        # eliminates 161 GB/chunk mx.take explosion on non-NAX Apple Silicon!
        if mx.default_device() != mx.gpu or not mx.metal.is_available() or H % 4 != 0:
            return None
        if split_k is not None:
            m3_sk = int(split_k)
        elif S >= 16 or NK <= 64:
            m3_sk = 1
        elif S == 1 and NK >= 256:
            m3_sk = 8
        elif S <= 8 and NK >= 128:
            m3_sk = 4
        else:
            m3_sk = 2
        return _run_metal3(q, raw, widx, cidx, pool, sink, float(scale), int(group_size), split_k=m3_sk)

    # Optimal schedule measured on M5 Max & M5 Ultra:
    # - Prefill (S >= 16) with H == 64: BH=32 NSG=8 SPLIT_K=1 (2x TG residency vs BH=64, zero partials)
    # - S == 1 AR with H == 64:         BH=64 NSG=16 SPLIT_K=16 (1 KV load for all 64 heads!)
    # - S == 2..15 verify with H == 64 & NK >= 256: BH=64 NSG=16 SPLIT_K=8 (4x fewer KV loads: 3.82 -> 2.45 ms!)
    if S >= 16:
        bh, nsg = (32, 8) if H == 64 else (16, 4)
        sk = 1 if split_k is None else int(split_k)
    elif H == 64 and NK >= 256:
        bh, nsg = 64, 16
        if split_k is None:
            sk = 16 if S == 1 else (8 if S <= 8 else 4)
        else:
            sk = int(split_k)
    elif S == 1 and H == 64 and NK >= 128:
        bh, nsg = 64, 16
        sk = 8 if split_k is None else int(split_k)
    else:
        bh, nsg = 16, 4
        if split_k is None:
            if NK <= 96:
                sk = 1
            elif S <= 8 and NK > 256:
                sk = 4
            else:
                sk = 2
        else:
            sk = int(split_k)

    return _run_mpp(q, raw, widx, cidx, pool, sink, float(scale), int(group_size), bh=bh, nsg=nsg, split_k=sk)
