# SPDX-License-Identifier: Apache-2.0
"""Pure Metal 3 multi-row decode & verify megakernels for DeepSeek-V4.1 (M1-M5 Ultra).

Eliminates:
  1. R-times redundant HBM reads of FP32 mHC weights (157 MB -> 944 MB at R=6) and
     BF16 router weights (157 MB -> 944 MB at R=6) via compile-time unrolled multi-row TGs.
  2. Dynamic-lane simd_shuffle AGX pipeline stalls inside the 20-iter Sinkhorn loop
     (replaced with algebraically identical constant-XOR butterfly shuffles).
  3. ~400 unfused shared-expert clamped-SwiGLU dispatches across 40L + 3L DSpark.
  4. ~280 transpose+concat+cast dispatches (~94 MB copies) in trailing-64 partial RoPE.
  5. 5x full-vocab 129K Markov scans (331 MB -> <0.65 MB) via Top-256 single-TG chain.
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Optional, Tuple

import mlx.core as mx

_OFF_VALUES = {"0", "false", "off", "no"}


# ---------------------------------------------------------------------------
# 1. Zero-Barrier 1-Simdgroup Multi-Row mHC Mix Decode
#    80 TGs (32 threads/TG, 256 elems/TG) -> 100% M5 Ultra occupancy, ZERO barriers!
#    Reads 157 MB FP32 hc_fn ONCE across all R=1..8 rows!
# ---------------------------------------------------------------------------
_HC_MIX_PLAIN_BRANCH = r"""
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < uint(R_EXACT); ++r) {
      const device bfloat16_t* xp = x + (size_t)r * (4u * uint(D)) + col;
      v0[r] = float4(*(const device vec<bfloat16_t, 4>*)(xp));
      v1[r] = float4(*(const device vec<bfloat16_t, 4>*)(xp + 4u));
    }
"""

_HC_MIX_EXPAND_BRANCH = r"""
    {
      #pragma clang fp contract(off)
      const uint k = col / uint(D);
      const uint d0 = col % uint(D);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < uint(R_EXACT); ++r) {
        float c0 = TF32 ? as_type<float>(as_type<uint>(comb[r * 16u + 0u * 4u + k]) & 0xFFFFE000u) : comb[r * 16u + 0u * 4u + k];
        float c1 = TF32 ? as_type<float>(as_type<uint>(comb[r * 16u + 1u * 4u + k]) & 0xFFFFE000u) : comb[r * 16u + 1u * 4u + k];
        float c2 = TF32 ? as_type<float>(as_type<uint>(comb[r * 16u + 2u * 4u + k]) & 0xFFFFE000u) : comb[r * 16u + 2u * 4u + k];
        float c3 = TF32 ? as_type<float>(as_type<uint>(comb[r * 16u + 3u * 4u + k]) & 0xFFFFE000u) : comb[r * 16u + 3u * 4u + k];
        const float pk = post[r * 4u + k];
        const device bfloat16_t* hp = h + (size_t)r * uint(D) + d0;
        const device bfloat16_t* xp0 = x + ((size_t)r * 4u + 0u) * uint(D) + d0;
        const device bfloat16_t* xp1 = x + ((size_t)r * 4u + 1u) * uint(D) + d0;
        const device bfloat16_t* xp2 = x + ((size_t)r * 4u + 2u) * uint(D) + d0;
        const device bfloat16_t* xp3 = x + ((size_t)r * 4u + 3u) * uint(D) + d0;
        device bfloat16_t* xop = xo + (size_t)r * (4u * uint(D)) + col;
        {
          float4 hv = float4(*(const device vec<bfloat16_t, 4>*)(hp));
          float4 r0 = float4(*(const device vec<bfloat16_t, 4>*)(xp0));
          float4 r1 = float4(*(const device vec<bfloat16_t, 4>*)(xp1));
          float4 r2 = float4(*(const device vec<bfloat16_t, 4>*)(xp2));
          float4 r3 = float4(*(const device vec<bfloat16_t, 4>*)(xp3));
          float4 p0 = c0 * r0, p1 = c1 * r1, p2 = c2 * r2, p3 = c3 * r3;
          float4 e = (p0 + p1) + (p2 + p3);
          float4 t = pk * hv;
          vec<bfloat16_t, 4> y = vec<bfloat16_t, 4>(t + e);
          *(device vec<bfloat16_t, 4>*)(xop) = y;
          v0[r] = float4(y);
        }
        {
          float4 hv = float4(*(const device vec<bfloat16_t, 4>*)(hp + 4u));
          float4 r0 = float4(*(const device vec<bfloat16_t, 4>*)(xp0 + 4u));
          float4 r1 = float4(*(const device vec<bfloat16_t, 4>*)(xp1 + 4u));
          float4 r2 = float4(*(const device vec<bfloat16_t, 4>*)(xp2 + 4u));
          float4 r3 = float4(*(const device vec<bfloat16_t, 4>*)(xp3 + 4u));
          float4 p0 = c0 * r0, p1 = c1 * r1, p2 = c2 * r2, p3 = c3 * r3;
          float4 e = (p0 + p1) + (p2 + p3);
          float4 t = pk * hv;
          vec<bfloat16_t, 4> y = vec<bfloat16_t, 4>(t + e);
          *(device vec<bfloat16_t, 4>*)(xop + 4u) = y;
          v1[r] = float4(y);
        }
      }
    }
"""

_HC_MIX_MULTIROW_TMPL = r"""
  // 1 simdgroup (32 threads) per TG, 256 elements/TG -> 80 TGs for 4*5120 -> 100% M5 Ultra occupancy, ZERO barriers!
  const uint j = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const uint col = 256u * j + 8u * lane;

  float4 v0[R_EXACT];
  float4 v1[R_EXACT];
__BRANCH__

  // Channel MIX (sum of squares)
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) {
    float s = simd_sum(dot(v0[r], v0[r]) + dot(v1[r], v1[r]));
    if (lane == 0u) {
      part[((size_t)r * uint(SLICES) + j) * (uint(MIX) + 1u) + uint(MIX)] = s;
    }
  }

  // Channels 0..MIX-1: read fn ONCE across all R_EXACT verify rows, ZERO barriers!
  for (uint m = 0u; m < uint(MIX); ++m) {
    const device float* fp = fn + (size_t)m * (4u * uint(D)) + col;
    float4 f0 = *(const device float4*)(fp);
    float4 f1 = *(const device float4*)(fp + 4u);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < uint(R_EXACT); ++r) {
      float s = simd_sum(dot(f0, v0[r]) + dot(f1, v1[r]));
      if (lane == 0u) {
        part[((size_t)r * uint(SLICES) + j) * (uint(MIX) + 1u) + m] = s;
      }
    }
  }
"""


@lru_cache(maxsize=32)
def _hc_mix_multirow_kernel(fused_expand: bool, r_exact: int):
    branch = _HC_MIX_EXPAND_BRANCH if fused_expand else _HC_MIX_PLAIN_BRANCH
    src = _HC_MIX_MULTIROW_TMPL.replace("__BRANCH__", branch)
    in_names = ["x", "fn", "h", "post", "comb"] if fused_expand else ["x", "fn"]
    out_names = ["xo", "part"] if fused_expand else ["part"]
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_hcmix1sg_{'exp' if fused_expand else 'pln'}_r{r_exact}",
        input_names=in_names,
        output_names=out_names,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


def dsv41_hc_mix_decode_fast(x, fn, h=None, post=None, comb=None, *, tf32: bool = False):
    """Zero-barrier 1-simdgroup multi-row replacement for jang_tools.dsv41.metal_decode.hc_mix_decode."""
    if x.ndim != 3 or x.shape[1] != 4 or x.dtype != mx.bfloat16:
        return None
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    R, hc, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n = hc * D
    if not (1 <= R <= 8) or (D % 256) != 0 or fn.shape != (24, n) or fn.dtype != mx.float32:
        return None
    if h is not None and (h.shape != (R, D) or h.dtype != mx.bfloat16):
        return None
    slices = n // 256
    tmpl = [("R_EXACT", R), ("D", D), ("MIX", 24), ("SLICES", slices), ("TF32", bool(tf32))]
    if h is None:
        part = _hc_mix_multirow_kernel(False, R)(
            inputs=[x, fn],
            template=tmpl,
            grid=(32 * slices, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(R, slices, 25)],
            output_dtypes=[mx.float32],
        )[0]
        return x, part
    xo, part = _hc_mix_multirow_kernel(True, R)(
        inputs=[x, fn, h, post.astype(mx.float32), comb.reshape(R, 16).astype(mx.float32)],
        template=tmpl,
        grid=(32 * slices, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(R, 4, D), (R, slices, 25)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return xo, part


# ---------------------------------------------------------------------------
# 2. Constant-XOR Sinkhorn hc_boundary_decode (ZERO dynamic-lane simd_shuffle!)
#    + Single-pass register-cached RMSNorm for D <= 6144 (reads xr ONCE!)
# ---------------------------------------------------------------------------
_HC_BOUNDARY_FAST_SRC = r"""
  const uint r = threadgroup_position_in_grid.y;
  const uint lid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const device bfloat16_t* xr = x + (size_t)r * (4u * uint(D));
  threadgroup float tmem[36];
  threadgroup float tot[25];

  if (lid <= 24u) {
    float s = 0.0f;
    for (int j = 0; j < SLICES; ++j) {
      s += part[((size_t)r * uint(SLICES) + uint(j)) * 25u + lid];
    }
    tot[lid] = s;
  }

  // Single-pass hc_pre + RMSNorm (for D <= 6144, each of 1024 threads caches <=6 floats in regs!)
  const float p0 = pre[r * 4u + 0u];
  const float p1 = pre[r * 4u + 1u];
  const float p2 = pre[r * 4u + 2u];
  const float p3 = pre[r * 4u + 3u];

  constexpr uint PER = (uint(D) + 1023u) / 1024u;
  bfloat16_t cached_x[PER];
  float acc = 0.0f;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < PER; ++i) {
    uint d = lid + i * 1024u;
    if (d < uint(D)) {
      float s = p0 * float(xr[0u * uint(D) + d]);
      s = p1 * float(xr[1u * uint(D) + d]) + s;
      s = p2 * float(xr[2u * uint(D) + d]) + s;
      s = p3 * float(xr[3u * uint(D) + d]) + s;
      bfloat16_t xv = static_cast<bfloat16_t>(s);
      cached_x[i] = xv;
      float xf = float(xv);
      acc += xf * xf;
    } else {
      cached_x[i] = bfloat16_t(0.0f);
    }
  }
  acc = simd_sum(acc);
  if (sg == 0u && lane < 32u) tmem[lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) tmem[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float total_acc = simd_sum(tmem[lane]);
    if (lane == 0u) tmem[32] = metal::precise::rsqrt(total_acc / float(D) + NORM_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = tmem[32];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < PER; ++i) {
    uint d = lid + i * 1024u;
    if (d < uint(D)) {
      xin[(size_t)r * uint(D) + d] = nw[d] * static_cast<bfloat16_t>(float(cached_x[i]) * inv);
    }
  }

  // Constant-XOR 4x4 Sinkhorn (ZERO dynamic-lane simd_shuffle stalls!)
  // Lanes 0..15 map to 4x4 cell (row = lane >> 2, col = lane & 3):
  //   - Row peers differ in bits 0,1 -> simd_shuffle_xor(x, 1), simd_shuffle_xor(x, 2)
  //   - Col peers differ in bits 2,3 -> simd_shuffle_xor(x, 4), simd_shuffle_xor(x, 8)
  if (sg == 0u) {
    const float rs = metal::precise::rsqrt(tot[24] * INV_N + RMS_EPS);
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    if (lane < 4u) {
      pre_out[r * 4u + lane] = 1.0f / (1.0f + metal::precise::exp(-((tot[lane] * rs) * s0 + base[lane]))) + EPS;
      post_out[r * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-((tot[4u + lane] * rs) * s1 + base[4u + lane])));
    }
    const uint cell = lane & 15u;
    float c = (tot[8u + cell] * rs) * s2 + base[8u + cell];
    // Row max (constant XOR butterfly)
    float mx_ = metal::max(c, simd_shuffle_xor(c, 1));
    mx_ = metal::max(mx_, simd_shuffle_xor(mx_, 2));
    c = metal::precise::exp(c - mx_);
    // Row sum
    float rsum = c + simd_shuffle_xor(c, 1);
    rsum = rsum + simd_shuffle_xor(rsum, 2);
    c = c / rsum + EPS;
    // Col sum
    float csum = c + simd_shuffle_xor(c, 4);
    csum = csum + simd_shuffle_xor(csum, 8);
    c = c / (csum + EPS);
    for (int it = 0; it < ITERS - 1; ++it) {
      rsum = c + simd_shuffle_xor(c, 1);
      rsum = rsum + simd_shuffle_xor(rsum, 2);
      c = c / (rsum + EPS);
      csum = c + simd_shuffle_xor(c, 4);
      csum = csum + simd_shuffle_xor(csum, 8);
      c = c / (csum + EPS);
    }
    if (lane < 16u) comb[r * 16u + lane] = c;
  }
"""


@lru_cache(maxsize=16)
def _hc_boundary_fast_kernel(norm_eps: float, rms_eps: float, hc_eps: float, iters: int, n_total: int):
    hdr = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"constant float NORM_EPS = {float(norm_eps)!r}f;\n"
        f"constant float RMS_EPS = {float(rms_eps)!r}f;\n"
        f"constant float EPS = {float(hc_eps)!r}f;\n"
        f"constant float INV_N = {1.0 / float(n_total)!r}f;\n"
        f"constant int ITERS = {int(iters)};\n"
    )
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_hc_bnd_xor_i{int(iters)}_n{int(n_total)}",
        input_names=["x", "part", "pre", "scale", "base", "nw"],
        output_names=["xin", "pre_out", "post_out", "comb"],
        header=hdr,
        source=_HC_BOUNDARY_FAST_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_hc_boundary_decode_fast(x, part, pre, scale, base, norm_w, norm_eps, rms_eps, hc_eps, iters):
    """Constant-XOR Sinkhorn + single-pass RMSNorm replacement for md.hc_boundary_decode."""
    if x.ndim != 3 or x.shape[1] != 4 or x.dtype != mx.bfloat16:
        return None
    R, hc, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if norm_w.shape != (D,) or norm_w.dtype != mx.bfloat16 or D > 8192 or (4 * D) % 1024 != 0:
        return None
    n = hc * D
    slices = int(part.shape[1])
    kern = _hc_boundary_fast_kernel(float(norm_eps), float(rms_eps), float(hc_eps), int(iters), n)
    xin, p, po, cb = kern(
        inputs=[x, part, pre.astype(mx.float32), scale.astype(mx.float32), base.astype(mx.float32), norm_w],
        template=[("D", D), ("SLICES", slices)],
        grid=(1024, R, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(R, D), (R, 4), (R, 4), (R, 16)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32, mx.float32],
    )
    return xin, p, po, cb.reshape(R, 4, 4)


# ---------------------------------------------------------------------------
# 3. Multi-Row Shared-Weight BF16 Router Logits (reads 157 MB gate.weight ONCE for R=1..8!)
# ---------------------------------------------------------------------------
_ROUTER_MULTIROW_SRC = r"""
  // Multi-row shared-weight BF16 router GEMV (R = 2..8): loads x[r] ONCE per 256-elem step
  // and shares BF16 weight[row] across all R verify rows (cuts 157 MB * R -> 157 MB!).
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row0 = threadgroup_position_in_grid.x * (4u * uint(RPS)) + sgi * uint(RPS);
  if (row0 >= uint(N)) return;

  float acc[R_EXACT][RPS];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) {
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < uint(RPS); ++p) {
      acc[r][p] = 0.0f;
    }
  }

  const uint r_valid = metal::min(uint(RPS), uint(N) - row0);
  const device bfloat16_t* wbase = weight + (size_t)row0 * uint(K);

  for (uint base = 0u; base < uint(K); base += 256u) {
    const uint k = base + lane * 8u;
    float4 xlo[R_EXACT];
    float4 xhi[R_EXACT];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < uint(R_EXACT); ++r) {
      const device bfloat16_t* xp = x + (size_t)r * uint(K) + k;
      xlo[r] = float4(*(const device vec<bfloat16_t, 4>*)(xp));
      xhi[r] = float4(*(const device vec<bfloat16_t, 4>*)(xp + 4u));
    }
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < uint(RPS); ++p) {
      if (p < r_valid) {
        const device bfloat16_t* wp = wbase + (size_t)p * uint(K) + k;
        float4 wlo = float4(*(const device vec<bfloat16_t, 4>*)(wp));
        float4 whi = float4(*(const device vec<bfloat16_t, 4>*)(wp + 4u));
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < uint(R_EXACT); ++r) {
          acc[r][p] += dot(xlo[r], wlo) + dot(xhi[r], whi);
        }
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint r = 0u; r < uint(R_EXACT); ++r) {
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < uint(RPS); ++p) {
      float s = simd_sum(acc[r][p]);
      if (lane == 0u && p < r_valid) {
        out[(size_t)r * uint(N) + row0 + p] = s;
      }
    }
  }
"""


@lru_cache(maxsize=48)
def _router_multirow_kernel(r_exact: int, rps: int, K: int, N: int):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_router8_r{r_exact}_p{rps}_k{K}_n{N}",
        input_names=["x", "weight"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_ROUTER_MULTIROW_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_router_logits_fast(x: mx.array, weight: mx.array) -> Optional[mx.array]:
    """Multi-row shared-weight BF16 router logits (reads gate.weight ONCE across R=2..8!)."""
    if x.ndim != 2 or weight.ndim != 2 or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    R, K = int(x.shape[0]), int(x.shape[1])
    N = int(weight.shape[0])
    if (
        not (2 <= R <= 8)
        or K != int(weight.shape[1])
        or (K % 256) != 0
        or (N % 16) != 0
        or N > 2048
        or x.dtype != mx.bfloat16
        or weight.dtype != mx.bfloat16
    ):
        return None
    rps = 4 if R <= 4 else 2
    n_tg = (N + 4 * rps - 1) // (4 * rps)
    return _router_multirow_kernel(R, rps, K, N)(
        inputs=[x, weight],
        template=[("R_EXACT", R), ("RPS", rps), ("K", K), ("N", N)],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, N)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# 4. Single-Dispatch Fused Clamped-SwiGLU (split [w1; w3] -> bf16)
# ---------------------------------------------------------------------------
_CLAMPED_SWIGLU_SPLIT_SRC = r"""
  const uint idx = thread_position_in_grid.x;
  const uint total = uint(x_shape[0]) * uint(I);
  if (idx >= total) return;
  const uint row = idx / uint(I);
  const uint col = idx % uint(I);
  const size_t base = (size_t)row * (2u * uint(I));
  float g = float(x[base + col]);
  float u = float(x[base + uint(I) + col]);
  if (LIM > 0.0f) {
    u = metal::clamp(u, -LIM, LIM);
    g = metal::min(g, LIM);
  }
  float sg = g / (1.0f + metal::exp(-g));
  out[idx] = static_cast<bfloat16_t>(sg * u);
"""


@lru_cache(maxsize=16)
def _clamped_swiglu_split_kernel(inter: int, limit: float, x_dn: str):
    hdr = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"constant float LIM = {float(limit)!r}f;\n"
    )
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_cswiglu_i{inter}_l{int(round(limit * 100))}_{x_dn}",
        input_names=["x"],
        output_names=["out"],
        header=hdr,
        source=_CLAMPED_SWIGLU_SPLIT_SRC,
        ensure_row_contiguous=True,
    )


_CLAMPED_SWIGLU_SPLIT_V8_SRC = r"""
  const uint col8 = thread_position_in_grid.x;
  const uint row = thread_position_in_grid.y;
  const uint I8 = uint(x_shape[1]) >> 4;
  if (col8 >= I8) return;
  const device vec<XT, 4>* gp = (const device vec<XT, 4>*)(x + (size_t)row * (size_t)x_shape[1]);
  const device vec<XT, 4>* up = gp + (I8 << 1);
  device vec<bfloat16_t, 4>* op = (device vec<bfloat16_t, 4>*)(out + (size_t)row * (size_t)(I8 << 3));
  #pragma unroll
  for (uint p = 0; p < 2u; ++p) {
    float4 g = float4(gp[(col8 << 1) + p]);
    float4 u = float4(up[(col8 << 1) + p]);
    if (LIM > 0.0f) {
      u = metal::clamp(u, float4(-LIM), float4(LIM));
      g = metal::min(g, float4(LIM));
    }
    op[(col8 << 1) + p] = vec<bfloat16_t, 4>((g / (1.0f + metal::fast::exp(-g))) * u);
  }
"""


@lru_cache(maxsize=16)
def _clamped_swiglu_split_v8_kernel(limit: float, x_dn: str):
    hdr = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"constant float LIM = {float(limit)!r}f;\n"
    )
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_cswiglu_v8_l{int(round(limit * 100))}_{x_dn}",
        input_names=["x"],
        output_names=["out"],
        header=hdr,
        source=_CLAMPED_SWIGLU_SPLIT_V8_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_clamped_swiglu_split_bf16(w13_out: mx.array, limit: float) -> Optional[mx.array]:
    """Single-dispatch fused clamped SwiGLU on concatenated [R, 2*I] output of [w1; w3] -> [R, I] bf16."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if w13_out.ndim != 2 or (w13_out.shape[1] % 2) != 0:
        return None
    if w13_out.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return None
    R, two_I = int(w13_out.shape[0]), int(w13_out.shape[1])
    I = two_I // 2
    x_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[w13_out.dtype]
    if R >= 16 and (I % 8) == 0:
        gx = ((I // 8 + 255) // 256) * 256
        return _clamped_swiglu_split_v8_kernel(float(limit), x_dn)(
            inputs=[w13_out],
            template=[("XT", w13_out.dtype)],
            grid=(gx, R, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(R, I)],
            output_dtypes=[mx.bfloat16],
        )[0]
    total = R * I
    return _clamped_swiglu_split_kernel(I, float(limit), x_dn)(
        inputs=[w13_out],
        template=[("I", I)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(R, I)],
        output_dtypes=[mx.bfloat16],
    )[0]


_GROUP_TRANSPOSE_V8_SRC = r"""
  const uint r8 = thread_position_in_grid.x;
  const uint s = thread_position_in_grid.y;
  const uint g = thread_position_in_grid.z;
  const uint G = uint(x_shape[0]);
  const uint S_v = uint(x_shape[1]);
  const uint R = uint(x_shape[2]);
  const uint R8 = R >> 3;
  if (r8 >= R8) return;
  const device uint4* src = (const device uint4*)(x + ((size_t)g * S_v + s) * R);
  device uint4* dst = (device uint4*)(out + ((size_t)s * G + g) * R);
  dst[r8] = src[r8];
"""


@lru_cache(maxsize=4)
def _group_transpose_v8_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_dsv41_group_tr_v8_bf16",
        input_names=["x"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_GROUP_TRANSPOSE_V8_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_group_transpose_bf16(og: mx.array) -> Optional[mx.array]:
    """Coalesced uint4 transpose [G, S, R] bf16/fp16 -> [S, G*R] contiguous."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if og.ndim != 3 or og.dtype not in (mx.bfloat16, mx.float16):
        return None
    G, S, R = int(og.shape[0]), int(og.shape[1]), int(og.shape[2])
    if S < 16 or (R % 8) != 0:
        return None
    r8 = R // 8
    tg = min(64, r8)
    gx = ((r8 + tg - 1) // tg) * tg
    return _group_transpose_v8_kernel()(
        inputs=[og],
        grid=(gx, S, G),
        threadgroup=(tg, 1, 1),
        output_shapes=[(S, G * R)],
        output_dtypes=[og.dtype],
    )[0]


_CLAMPED_SWIGLU_PAIR_SRC = r"""
  const uint idx = thread_position_in_grid.x;
  const uint total = uint(g_in_shape[0]) * uint(g_in_shape[1]);
  if (idx >= total) return;
  float g = float(g_in[idx]);
  float u = float(u_in[idx]);
  if (LIM > 0.0f) {
    u = metal::clamp(u, -LIM, LIM);
    g = metal::min(g, LIM);
  }
  float sg = g / (1.0f + metal::exp(-g));
  out[idx] = static_cast<bfloat16_t>(sg * u);
"""


@lru_cache(maxsize=16)
def _clamped_swiglu_pair_kernel(limit: float, x_dn: str):
    hdr = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"constant float LIM = {float(limit)!r}f;\n"
    )
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_cswiglu_pair_l{int(round(limit * 100))}_{x_dn}",
        input_names=["g_in", "u_in"],
        output_names=["out"],
        header=hdr,
        source=_CLAMPED_SWIGLU_PAIR_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_clamped_swiglu_pair_bf16(g_out: mx.array, u_out: mx.array, limit: float) -> Optional[mx.array]:
    """Single-dispatch fused clamped SwiGLU on separate (w1(x), w3(x)) [R, I] -> [R, I] bf16 (Affine JANG_2K)."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if g_out.ndim != 2 or g_out.shape != u_out.shape or g_out.dtype != u_out.dtype:
        return None
    if g_out.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return None
    x_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[g_out.dtype]
    total = int(g_out.size)
    return _clamped_swiglu_pair_kernel(float(limit), x_dn)(
        inputs=[g_out, u_out],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[g_out.shape],
        output_dtypes=[mx.bfloat16],
    )[0]


# ---------------------------------------------------------------------------
# 5. Zero-Transpose, Zero-Concat Trailing-64 Partial RoPE (traditional pairs)
#    Directly operates on [B, L, H, D] or [B, L, D] without 448-dim concat!
# ---------------------------------------------------------------------------
_PARTIAL_ROPE_SRC = r"""
  // Grid: x = D/2 threads (256 for D=512 -> 1 TG per (b, l, h) vector!)
  //       y = B * L * H vectors
  // Zero sequence-length recompiles: L and H come from meta[2], meta[3].
  // When OUT_GROUPS > 0 (B=1, H % OUT_GROUPS == 0), writes directly in [OUT_GROUPS, L, (H/OUT_GROUPS)*D]
  // grouped layout ready for grouped wo_a (eliminating the [L, H, D] -> [G, L, H/G*D] transpose copy!).
  const uint pair = thread_position_in_threadgroup.x;
  const uint vec_id = threadgroup_position_in_grid.y;
  if (pair >= uint(D) / 2u) return;

  const uint L_dyn = uint(meta[2]);
  const uint H_dyn = uint(meta[3]);
  const uint h_idx = vec_id % H_dyn;
  const uint l_idx = (vec_id / H_dyn) % L_dyn;
  const size_t base = (size_t)vec_id * uint(D) + pair * 2u;
  const float x0 = float(x[base]);
  const float x1 = float(x[base + 1u]);

  size_t obase = base;
  if (OUT_GROUPS > 0) {
    const uint h_per_g = H_dyn / uint(OUT_GROUPS);
    const uint g_idx = h_idx / h_per_g;
    const uint hg_idx = h_idx % h_per_g;
    obase = ((size_t)g_idx * L_dyn + l_idx) * (size_t)(h_per_g * uint(D)) + (size_t)hg_idx * uint(D) + pair * 2u;
  }

  const uint nope_pairs = (uint(D) - uint(RD)) / 2u;
  if (pair < nope_pairs) {
    out[obase] = OT(x0);
    out[obase + 1u] = OT(x1);
    return;
  }
  const uint rp = pair - nope_pairs;
  const float pos = (meta[0] + float(l_idx)) * meta[1];
  const float theta = pos / float(wavelen[rp]);
  float c;
  float s = metal::sincos(theta, c);
  out[obase] = OT(x0 * c - x1 * s);
  out[obase + 1u] = OT(x0 * s + x1 * c);
"""


@lru_cache(maxsize=64)
def _partial_rope_kernel(D: int, RD: int, in_dn: str, out_dn: str, out_groups: int = 0):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_prope_d{D}_r{RD}_{in_dn}_{out_dn}_g{out_groups}",
        input_names=["x", "wavelen", "meta"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_PARTIAL_ROPE_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_partial_rope_fast(
    x: mx.array,
    dim: int,
    start: int,
    step: int,
    wavelen: mx.array,
    *,
    out_dtype: Optional[mx.Dtype] = None,
    out_groups: int = 0,
) -> Optional[mx.array]:
    """Zero-transpose, zero-concat trailing-dim traditional RoPE on [B, L, H, D] or [B, L, D].
    When out_groups > 0 (B=1, 4D, H % out_groups == 0), emits [out_groups, L, (H/out_groups)*D] directly."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if x.ndim not in (3, 4):
        return None
    D = int(x.shape[-1])
    RD = int(dim)
    if D % 2 != 0 or RD % 2 != 0 or RD > D or (D // 2) > 1024:
        return None
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return None
    odt = x.dtype if out_dtype is None else out_dtype
    if odt not in (mx.bfloat16, mx.float16, mx.float32):
        return None
    if x.ndim == 4:
        B, L, H = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    else:
        B, L, H = int(x.shape[0]), int(x.shape[1]), 1
    og = int(out_groups)
    if og > 0:
        if x.ndim != 4 or B != 1 or (H % og) != 0:
            return None
        out_shape = (og, L, (H // og) * D)
    else:
        out_shape = x.shape
    in_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[x.dtype]
    out_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[odt]
    tg_x = D // 2
    meta = mx.array([float(start), float(step), float(L), float(H)], dtype=mx.float32)
    wl_f32 = wavelen if wavelen.dtype == mx.float32 else wavelen.astype(mx.float32)
    return _partial_rope_kernel(D, RD, in_dn, out_dn, og)(
        inputs=[x, wl_f32, meta],
        template=[("D", D), ("RD", RD), ("OT", odt), ("OUT_GROUPS", og)],
        grid=(tg_x, B * L * H, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[odt],
    )[0]


# ---------------------------------------------------------------------------
# 6. Single-TG Top-256 DSV4.1 Markov Chain (331 MB -> <0.65 MB, 10 -> 2 launches!)
#    Supports BOTH greedy and coupled Gumbel-max (noise + inv_temp)!
# ---------------------------------------------------------------------------
_DSV41_MARKOV_TOPK_SRC = r"""
  const uint tid  = thread_position_in_threadgroup.x;
  const uint sg   = tid >> 5;
  const uint lane = tid & 31u;
  const uint K_POS = uint(cand_vals_shape[0]);
  const uint N_CAND = uint(cand_vals_shape[1]);
  const float inv_temp = inv_t_arr[0];

  threadgroup float t_sh[256];
  threadgroup float sg_v[8];
  threadgroup uint  sg_i[8];
  threadgroup uint  cur_tok_sh;

  if (tid == 0u) cur_tok_sh = uint(seed_arr[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = 0u; p < K_POS; ++p) {
    const uint prev_tok = cur_tok_sh;
    float me_v = float(markov_emb[(size_t)prev_tok * 256u + tid]);
    t_sh[tid] = me_v;
    out_me[(size_t)p * 256u + tid] = me_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0 = lane * 8u;
    float4 tv_lo = float4(t_sh[d0 + 0u], t_sh[d0 + 1u], t_sh[d0 + 2u], t_sh[d0 + 3u]);
    float4 tv_hi = float4(t_sh[d0 + 4u], t_sh[d0 + 5u], t_sh[d0 + 6u], t_sh[d0 + 7u]);

    const device float* cv = cand_vals + (size_t)p * size_t(N_CAND);
    const device uint*  ci = cand_idxs + (size_t)p * size_t(N_CAND);

    float best_v = -1e38f;
    uint  best_i = 0u;
    for (uint c = sg; c < N_CAND; c += 8u) {
      const uint vid = ci[c];
      if (vid == 0xFFFFFFFFu) continue;
      const device bfloat16_t* wp = head_bf16 + (size_t)vid * 256u + d0;
      float4 w_lo = float4(*(const device vec<bfloat16_t, 4>*)(wp));
      float4 w_hi = float4(*(const device vec<bfloat16_t, 4>*)(wp + 4u));
      float dot_v = simd_sum(dot(tv_lo, w_lo) + dot(tv_hi, w_hi));
      if (lane == 0u) {
        float val = cv[c] + dot_v;
        if (HAS_NOISE) {
          val = val * inv_temp + cand_noise[(size_t)p * size_t(N_CAND) + c];
        }
        if (val > best_v || (val == best_v && vid < best_i)) {
          best_v = val;
          best_i = vid;
        }
      }
    }
    if (lane == 0u) {
      sg_v[sg] = best_v;
      sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float gv = sg_v[0];
      uint  gi = sg_i[0];
      for (uint s = 1u; s < 8u; ++s) {
        if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
          gv = sg_v[s];
          gi = sg_i[s];
        }
      }
      out_ids[p] = int(gi);
      cur_tok_sh = gi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""


_DUMMY_NOISE: Optional[mx.array] = None


@lru_cache(maxsize=4)
def _dsv41_markov_topk_kernel(has_noise: bool):
    in_names = ["cand_vals", "cand_idxs", "markov_emb", "head_bf16", "seed_arr", "inv_t_arr", "cand_noise"]
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_markov_topk_n{int(has_noise)}",
        input_names=in_names,
        output_names=["out_ids", "out_me"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_DSV41_MARKOV_TOPK_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_markov_topk_chain(
    logits: mx.array,
    markov_embed: mx.array,
    head_bf16: mx.array,
    seed_tok: int,
    noise: Optional[mx.array] = None,
    inv_temp: float = 1.0,
    *,
    top_k: int = 256,
) -> Optional[Tuple[mx.array, mx.array]]:
    """Exact global Top-256 radix prefilter + single-TG k-step Markov chain for DSV4.1.

    head_bf16 has shape [V, 256] (row-major by vocab id, matching last.markov_head!).
    """
    if os.environ.get("VMLX_DSV41_MARKOV_TOPK", "1").strip().lower() in _OFF_VALUES:
        return None
    if (
        not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or logits.ndim != 2
        or head_bf16.ndim != 2
        or int(head_bf16.shape[1]) != 256
        or head_bf16.dtype != mx.bfloat16
    ):
        return None
    K_pos, V = int(logits.shape[0]), int(logits.shape[1])
    k_sel = min(int(top_k), 256, V)
    if K_pos < 1 or k_sel < 1 or V <= k_sel:
        return None
    from vmlx_engine.metal.sparse_topk import metal_radix_topk

    lf32 = logits if logits.dtype == mx.float32 else logits.astype(mx.float32)
    has_noise = noise is not None
    if has_noise:
        nf32 = noise if noise.dtype == mx.float32 else noise.astype(mx.float32)
        prefilter = lf32 * float(inv_temp) + nf32
    else:
        nf32 = None
        prefilter = lf32
    cidxs = metal_radix_topk(prefilter, k_sel)
    if cidxs is None:
        return None
    cidxs_i32 = cidxs.astype(mx.int32)
    cvals = mx.take_along_axis(lf32, cidxs_i32, axis=-1)
    inputs = [
        cvals,
        cidxs.astype(mx.uint32),
        markov_embed if markov_embed.dtype == mx.bfloat16 else markov_embed.astype(mx.bfloat16),
        head_bf16,
        mx.array([int(seed_tok)], dtype=mx.int32),
        mx.array([float(inv_temp)], dtype=mx.float32),
    ]
    global _DUMMY_NOISE
    if has_noise:
        cnoise = mx.take_along_axis(nf32, cidxs_i32, axis=-1)
    else:
        if _DUMMY_NOISE is None:
            _DUMMY_NOISE = mx.zeros((1,), dtype=mx.float32)
        cnoise = _DUMMY_NOISE
    inputs.append(cnoise)
    out_ids, out_me = _dsv41_markov_topk_kernel(has_noise)(
        inputs=inputs,
        template=[("HAS_NOISE", bool(has_noise))],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(K_pos,), (K_pos, 256)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return out_ids, out_me


# ---------------------------------------------------------------------------
# 7. Super-Layer DSV4.1 Decode/Verify Hyperkernels:
#    (a) dsv41_qkv_norm_rope: q_norm(1280) + kv_norm(512) + kv trailing-64 RoPE (3 ops -> 1!)
#    (b) dsv41_mxfp8_wqb_rope: 128-bit u4_alu wq_b (32768x1280) + fused fwd_rope(q) on lane==0!
#    (c) dsv41_mxfp8_w13_clamped_swiglu: paired gate+up u4_alu + clamped SwiGLU epilogue (2 ops -> 1!)
#    (d) dsv41_mxfp8_w2_add_out: u4_alu w2 + residual add y + bf16 cast on lane==0 (4 ops -> 1!)
# ---------------------------------------------------------------------------
_DSV41_QKV_NORM_ROPE_SRC = r"""
  // Grid: (320, L, 1), TG: (320, 1, 1) -> 10 SGs per token row, 1 single barrier!
  // qkv [L, 1792] -> qr_out [L, 1280] (RMSNorm) + kv_out [L, 512] (RMSNorm + trailing-64 RoPE).
  const uint tid  = thread_position_in_threadgroup.x;
  const uint sg   = tid >> 5;
  const uint lane = tid & 31u;
  const uint row  = threadgroup_position_in_grid.y;

  const float start = meta[0];
  const float step  = meta[1];
  const float q_eps = meta[2];
  const float kv_eps = meta[3];

  using T4 = vec<T, 4>;
  const device T* in_row = qkv + size_t(row) * 1792u;

  // All 320 threads handle q_norm (1280 / 4 = 320 float4s = 10 SGs!)
  float4 qv = float4(*(const device T4*)(in_row + tid * 4u));
  float sg_q = simd_sum(dot(qv, qv));

  // Threads 0..127 (SGs 0..3) handle kv_norm (512 / 4 = 128 float4s!)
  float4 kvv = float4(0.0f);
  float sg_k = 0.0f;
  if (tid < 128u) {
    kvv = float4(*(const device T4*)(in_row + 1280u + tid * 4u));
    sg_k = simd_sum(dot(kvv, kvv));
  }

  threadgroup float red_q[10];
  threadgroup float red_k[4];
  if (lane == 0u) {
    red_q[sg] = sg_q;
    if (sg < 4u) red_k[sg] = sg_k;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot_q = 0.0f;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 10u; ++i) tot_q += red_q[i];
  float inv_q = metal::rsqrt(tot_q * (1.0f / 1280.0f) + q_eps);
  float4 qnw = float4(*(const device vec<NWT, 4>*)(q_nw + tid * 4u));
  *(device T4*)(qr_out + size_t(row) * 1280u + tid * 4u) = T4(qv * inv_q * qnw);

  if (tid < 128u) {
    float tot_k = red_k[0] + red_k[1] + red_k[2] + red_k[3];
    float inv_k = metal::rsqrt(tot_k * (1.0f / 512.0f) + kv_eps);
    float4 knw = float4(*(const device vec<NWT, 4>*)(kv_nw + tid * 4u));
    float4 kn = float4(T4(kvv * inv_k * knw));
    if (tid >= 112u) {
      const uint p0 = (tid - 112u) * 2u;
      const float pos = (start + float(row)) * step;
      float c0, c1;
      float s0 = metal::sincos(pos / wavelen[p0], c0);
      float s1 = metal::sincos(pos / wavelen[p0 + 1u], c1);
      float a0 = kn.x, b0 = kn.y, a1 = kn.z, b1 = kn.w;
      kn.x = a0 * c0 - b0 * s0;
      kn.y = a0 * s0 + b0 * c0;
      kn.z = a1 * c1 - b1 * s1;
      kn.w = a1 * s1 + b1 * c1;
    }
    *(device T4*)(kv_out + size_t(row) * 512u + tid * 4u) = T4(kn);
  }
"""


@lru_cache(maxsize=8)
def _dsv41_qkv_norm_rope_kernel(dn: str, nw_dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_qkv_norm_rope_{dn}_{nw_dn}",
        input_names=["qkv", "q_nw", "kv_nw", "wavelen", "meta"],
        output_names=["qr_out", "kv_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_DSV41_QKV_NORM_ROPE_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_qkv_norm_rope(
    qkv: mx.array,
    q_nw: mx.array,
    kv_nw: mx.array,
    wavelen: mx.array,
    start: int,
    step: int,
    q_eps: float,
    kv_eps: float,
) -> Optional[Tuple[mx.array, mx.array]]:
    """Single-dispatch q_norm(1280) + kv_norm(512) + trailing-64 partial RoPE for DSV4.1 (zero weight cast!)."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if qkv.ndim != 3 or int(qkv.shape[0]) != 1 or int(qkv.shape[2]) != 1792:
        return None
    if qkv.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return None
    if q_nw.shape != (1280,) or kv_nw.shape != (512,) or wavelen.shape != (32,):
        return None
    if q_nw.dtype != kv_nw.dtype or q_nw.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return None
    L = int(qkv.shape[1])
    dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[qkv.dtype]
    nw_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[q_nw.dtype]
    meta = mx.array([float(start), float(step), float(q_eps), float(kv_eps)], dtype=mx.float32)
    qr, kv = _dsv41_qkv_norm_rope_kernel(dn, nw_dn)(
        inputs=[
            qkv[0],
            q_nw,
            kv_nw,
            wavelen if wavelen.dtype == mx.float32 else wavelen.astype(mx.float32),
            meta,
        ],
        template=[("T", qkv.dtype), ("NWT", q_nw.dtype)],
        grid=(320, L, 1),
        threadgroup=(320, 1, 1),
        output_shapes=[(L, 1280), (L, 512)],
        output_dtypes=[qkv.dtype, qkv.dtype],
    )
    return qr[None, :, :], kv[None, :, :]


_DSV41_E4M3_ALU_HDR = """#include <metal_stdlib>
using namespace metal;

static inline float4 e4m3x4_f(uint p, float sc256) {
  ushort4 b = ushort4(p & 0xFFu, (p >> 8) & 0xFFu, (p >> 16) & 0xFFu, p >> 24);
  ushort4 v = b & ushort4(0x7Fu);
  ushort4 sg = (b & ushort4(0x80u)) << 8;
  ushort4 u = (v << 7) | (((v + ushort4(1u)) >> 7) << 14) | sg;
  return float4(as_type<half4>(u)) * sc256;
}
static inline float e8m0_256(uchar s) {
  uint u = (s == 0u) ? 0x400000u : (uint(s) << 23);
  return as_type<float>(u) * 256.0f;
}
"""


_DSV41_WQB_ROPE_SRC = r"""
  // Fused uint2 (256/step, zero tail branch!) 4-op ALU MXFP8 wq_b [H*512, K] + interleaved trailing-64 fwd_rope!
  // 2 SGs/TG: each SG computes one adjacent even/odd pair (row0, row0+1), hoisting float4 weights ONCE outside R!
  const uint sgi  = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint pair_id = threadgroup_position_in_grid.x * 2u + sgi;
  const uint row0 = pair_id * 2u;
  if (row0 >= uint(N)) return;

  const uint KW2 = uint(K) >> 3;   // K / 8 uint2s per row
  const uint NG  = uint(K) >> 5;   // K / 32 scales per row
  const uint lane_g = lane >> 2;   // 8 elems/lane -> 4 lanes share 1 32-elem UE8M0 scale

  float acc0[R_EXACT];
  float acc1[R_EXACT];
  #pragma clang loop unroll(full)
  for (uint v = 0u; v < uint(R_EXACT); ++v) { acc0[v] = 0.0f; acc1[v] = 0.0f; }

  const device uint2* w0p = (const device uint2*)(w) + size_t(row0) * KW2;
  const device uint2* w1p = w0p + KW2;
  const device uchar* s0p = scales + size_t(row0) * NG;
  const device uchar* s1p = s0p + NG;

  for (uint k0 = 0u; k0 < uint(K); k0 += 256u) {
    const uint k_lane = k0 + lane * 8u;
    const uint g_idx  = (k0 >> 5) + lane_g;
    const uint2 p0 = w0p[(k0 >> 3) + lane];
    const uint2 p1 = w1p[(k0 >> 3) + lane];
    const float sc0 = e8m0_256(s0p[g_idx]);
    const float sc1 = e8m0_256(s1p[g_idx]);
    const float4 wa0 = e4m3x4_f(p0.x, sc0), wa1 = e4m3x4_f(p0.y, sc0);
    const float4 wb0 = e4m3x4_f(p1.x, sc1), wb1 = e4m3x4_f(p1.y, sc1);
    #pragma clang loop unroll(full)
    for (uint v = 0u; v < uint(R_EXACT); ++v) {
      const device XT* xp = x + size_t(v) * uint(K) + k_lane;
      float4 x0 = float4(*(const device vec<XT, 4>*)(xp + 0u));
      float4 x1 = float4(*(const device vec<XT, 4>*)(xp + 4u));
      acc0[v] += dot(x0, wa0) + dot(x1, wa1);
      acc1[v] += dot(x0, wb0) + dot(x1, wb1);
    }
  }

  const uint d_in_h = row0 & 511u;
  const bool do_rope = (d_in_h >= 448u);
  const float wl = do_rope ? wavelen[(d_in_h - 448u) >> 1] : 1.0f;
  const float start = meta[0];
  const float step  = meta[1];

  #pragma clang loop unroll(full)
  for (uint v = 0u; v < uint(R_EXACT); ++v) {
    float a = simd_sum(acc0[v]);
    float b = simd_sum(acc1[v]);
    if (lane == 0u) {
      if (do_rope) {
        a = float(bfloat16_t(a));
        b = float(bfloat16_t(b));
        float c;
        float s = metal::sincos(((start + float(v)) * step) / wl, c);
        float na = a * c - b * s;
        float nb = a * s + b * c;
        a = na;
        b = nb;
      }
      out[size_t(v) * uint(N) + row0]      = bfloat16_t(a);
      out[size_t(v) * uint(N) + row0 + 1u] = bfloat16_t(b);
    }
  }
"""


@lru_cache(maxsize=64)
def _dsv41_wqb_rope_kernel(r_exact: int, K: int, N: int, x_dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_wqb_rope_r{r_exact}_k{K}_n{N}_{x_dn}",
        input_names=["x", "w", "scales", "wavelen", "meta"],
        output_names=["out"],
        header=_DSV41_E4M3_ALU_HDR,
        source=_DSV41_WQB_ROPE_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_mxfp8_wqb_rope(
    qr: mx.array,
    wq_b_mod,
    wavelen: mx.array,
    start: int,
    step: int,
    n_heads: int,
    head_dim: int = 512,
) -> Optional[mx.array]:
    """Single-dispatch MXFP8 wq_b + trailing-64 fwd_rope -> [1, R, n_heads, 512] BF16."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if (
        getattr(wq_b_mod, "mode", None) != "mxfp8"
        or getattr(wq_b_mod, "bits", None) != 8
        or getattr(wq_b_mod, "group_size", None) != 32
        or "bias" in wq_b_mod
        or qr.ndim != 3
        or int(qr.shape[0]) != 1
        or qr.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or head_dim != 512
        or wavelen.shape != (32,)
    ):
        return None
    R, K = int(qr.shape[1]), int(qr.shape[2])
    N = int(wq_b_mod.weight.shape[0])
    if not (1 <= R <= 8) or (K % 256) != 0 or N != n_heads * 512:
        return None
    x_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[qr.dtype]
    n_pairs = N // 2
    n_tg = (n_pairs + 1) // 2
    meta = mx.array([float(start), float(step)], dtype=mx.float32)
    out = _dsv41_wqb_rope_kernel(R, K, N, x_dn)(
        inputs=[
            qr[0],
            wq_b_mod.weight,
            wq_b_mod.scales,
            wavelen if wavelen.dtype == mx.float32 else wavelen.astype(mx.float32),
            meta,
        ],
        template=[("XT", qr.dtype), ("R_EXACT", R), ("K", K), ("N", N)],
        grid=(n_tg * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(R, N)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(1, R, n_heads, 512)


_DSV41_W13_SWIGLU_SRC = r"""
  // Fused uint2 (256/step, zero tail branch!) 4-op ALU MXFP8 w13 [2*I, K] + clamped SwiGLU epilogue!
  // 2 SGs/TG: each SG computes paired (gate=row, up=row+I), hoisting float4 weights ONCE outside R!
  const uint sgi  = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row  = threadgroup_position_in_grid.x * 2u + sgi;
  if (row >= uint(I)) return;

  const uint KW2 = uint(K) >> 3;
  const uint NG  = uint(K) >> 5;
  const uint lane_g = lane >> 2;

  float acc_g[R_EXACT];
  float acc_u[R_EXACT];
  #pragma clang loop unroll(full)
  for (uint v = 0u; v < uint(R_EXACT); ++v) { acc_g[v] = 0.0f; acc_u[v] = 0.0f; }

  const device uint2* wg = (const device uint2*)(w) + size_t(row) * KW2;
  const device uint2* wu = (const device uint2*)(w) + size_t(row + uint(I)) * KW2;
  const device uchar* sg = scales + size_t(row) * NG;
  const device uchar* su = scales + size_t(row + uint(I)) * NG;

  for (uint k0 = 0u; k0 < uint(K); k0 += 256u) {
    const uint k_lane = k0 + lane * 8u;
    const uint g_idx  = (k0 >> 5) + lane_g;
    const uint2 pg = wg[(k0 >> 3) + lane];
    const uint2 pu = wu[(k0 >> 3) + lane];
    const float scg = e8m0_256(sg[g_idx]);
    const float scu = e8m0_256(su[g_idx]);
    const float4 g0 = e4m3x4_f(pg.x, scg), g1 = e4m3x4_f(pg.y, scg);
    const float4 u0 = e4m3x4_f(pu.x, scu), u1 = e4m3x4_f(pu.y, scu);
    #pragma clang loop unroll(full)
    for (uint v = 0u; v < uint(R_EXACT); ++v) {
      const device XT* xp = x + size_t(v) * uint(K) + k_lane;
      float4 x0 = float4(*(const device vec<XT, 4>*)(xp + 0u));
      float4 x1 = float4(*(const device vec<XT, 4>*)(xp + 4u));
      acc_g[v] += dot(x0, g0) + dot(x1, g1);
      acc_u[v] += dot(x0, u0) + dot(x1, u1);
    }
  }

  const float lim = fparams[0];
  #pragma clang loop unroll(full)
  for (uint v = 0u; v < uint(R_EXACT); ++v) {
    float g = simd_sum(acc_g[v]);
    float u = simd_sum(acc_u[v]);
    if (lane == 0u) {
      if (lim > 0.0f) {
        g = metal::min(g, lim);
        u = metal::clamp(u, -lim, lim);
      }
      float sg_v = g / (1.0f + metal::exp(-g));
      out[size_t(v) * uint(I) + row] = bfloat16_t(sg_v * u);
    }
  }
"""


@lru_cache(maxsize=64)
def _dsv41_w13_swiglu_kernel(r_exact: int, K: int, I: int, x_dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_w13_swiglu_r{r_exact}_k{K}_i{I}_{x_dn}",
        input_names=["x", "w", "scales", "fparams"],
        output_names=["out"],
        header=_DSV41_E4M3_ALU_HDR,
        source=_DSV41_W13_SWIGLU_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_mxfp8_w13_clamped_swiglu(xf: mx.array, w13_mod, limit: float) -> Optional[mx.array]:
    """Single-dispatch MXFP8 shared expert [w1; w3] + clamped SwiGLU -> [R, I] BF16."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if (
        getattr(w13_mod, "mode", None) != "mxfp8"
        or getattr(w13_mod, "bits", None) != 8
        or getattr(w13_mod, "group_size", None) != 32
        or "bias" in w13_mod
        or xf.ndim != 2
        or xf.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    R, K = int(xf.shape[0]), int(xf.shape[1])
    two_i = int(w13_mod.weight.shape[0])
    if not (1 <= R <= 8) or (K % 256) != 0 or (two_i % 2) != 0:
        return None
    x_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[xf.dtype]
    I = two_i // 2
    n_tg = (I + 1) // 2
    return _dsv41_w13_swiglu_kernel(R, K, I, x_dn)(
        inputs=[xf, w13_mod.weight, w13_mod.scales, mx.array([float(limit)], dtype=mx.float32)],
        template=[("XT", xf.dtype), ("R_EXACT", R), ("K", K), ("I", I)],
        grid=(n_tg * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(R, I)],
        output_dtypes=[mx.bfloat16],
    )[0]


_DSV41_W2_ADD_SRC = r"""
  // Fused uint2 (256/step, zero tail branch!) 4-op ALU MXFP8 w2 [N, K] + residual add y_in (YT) -> OT!
  const uint sgi  = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row  = threadgroup_position_in_grid.x * 2u + sgi;
  if (row >= uint(N)) return;

  const uint KW2 = uint(K) >> 3;
  const uint NG  = uint(K) >> 5;
  const uint lane_g = lane >> 2;

  float acc[R_EXACT];
  #pragma clang loop unroll(full)
  for (uint v = 0u; v < uint(R_EXACT); ++v) acc[v] = 0.0f;

  const device uint2* wp = (const device uint2*)(w) + size_t(row) * KW2;
  const device uchar* sp = scales + size_t(row) * NG;

  for (uint k0 = 0u; k0 < uint(K); k0 += 256u) {
    const uint k_lane = k0 + lane * 8u;
    const uint g_idx  = (k0 >> 5) + lane_g;
    const uint2 p = wp[(k0 >> 3) + lane];
    const float sc = e8m0_256(sp[g_idx]);
    const float4 w0 = e4m3x4_f(p.x, sc), w1 = e4m3x4_f(p.y, sc);
    #pragma clang loop unroll(full)
    for (uint v = 0u; v < uint(R_EXACT); ++v) {
      const device XT* xp = x + size_t(v) * uint(K) + k_lane;
      float4 x0 = float4(*(const device vec<XT, 4>*)(xp + 0u));
      float4 x1 = float4(*(const device vec<XT, 4>*)(xp + 4u));
      acc[v] += dot(x0, w0) + dot(x1, w1);
    }
  }

  #pragma clang loop unroll(full)
  for (uint v = 0u; v < uint(R_EXACT); ++v) {
    float tot = simd_sum(acc[v]);
    if (lane == 0u) {
      const size_t idx = size_t(v) * uint(N) + row;
      out[idx] = OT(tot + float(y_in[idx]));
    }
  }
"""


@lru_cache(maxsize=64)
def _dsv41_w2_add_kernel(r_exact: int, K: int, N: int, x_dn: str, y_dn: str, o_dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_w2_add_r{r_exact}_k{K}_n{N}_{x_dn}_{y_dn}_{o_dn}",
        input_names=["x", "w", "scales", "y_in"],
        output_names=["out"],
        header=_DSV41_E4M3_ALU_HDR,
        source=_DSV41_W2_ADD_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_mxfp8_w2_add_out(
    h_sh: mx.array, w2_mod, y_routed: mx.array, out_dtype: mx.Dtype
) -> Optional[mx.array]:
    """Single-dispatch MXFP8 shared expert w2 + residual add y_routed -> [R, N] out_dtype."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if (
        getattr(w2_mod, "mode", None) != "mxfp8"
        or getattr(w2_mod, "bits", None) != 8
        or getattr(w2_mod, "group_size", None) != 32
        or "bias" in w2_mod
        or h_sh.ndim != 2
        or h_sh.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or y_routed.dtype not in (mx.float32, mx.bfloat16, mx.float16)
        or out_dtype not in (mx.float32, mx.bfloat16, mx.float16)
    ):
        return None
    R, K = int(h_sh.shape[0]), int(h_sh.shape[1])
    N = int(w2_mod.weight.shape[0])
    if not (1 <= R <= 8) or (K % 256) != 0 or y_routed.shape != (R, N):
        return None
    x_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[h_sh.dtype]
    y_dn = {mx.float32: "f32", mx.bfloat16: "bf16", mx.float16: "f16"}[y_routed.dtype]
    o_dn = {mx.float32: "f32", mx.bfloat16: "bf16", mx.float16: "f16"}[out_dtype]
    n_tg = (N + 1) // 2
    return _dsv41_w2_add_kernel(R, K, N, x_dn, y_dn, o_dn)(
        inputs=[h_sh, w2_mod.weight, w2_mod.scales, y_routed],
        template=[("XT", h_sh.dtype), ("R_EXACT", R), ("K", K), ("N", N), ("YT", y_routed.dtype), ("OT", out_dtype)],
        grid=(n_tg * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(R, N)],
        output_dtypes=[out_dtype],
    )[0]


# ---------------------------------------------------------------------------
# 8. Pure Metal 3 Shared-KV Split-K MLA Decode/Verify Kernel (M1-M5 Ultra)
#    Replaces attend_decode (CHMAX=40 -> 2.52 GB partials/step at R=6!):
#      - 4 SGs (128 threads, 4 heads/TG) cooperatively load & 4-bit-dequant 4 keys
#        into 4 KB kv_sh[4][512] -> 4x fewer KV loads/dequants, 1 barrier per 4 keys!
#      - SPLIT_K=4 (R>=2) / SPLIT_K=8 (R=1) -> 5-10x smaller FP32 partials!
#      - Optional fused trailing-64 inv_rope + [8, R, 4096] grouped BF16 output
#        directly into wo_a (eliminates 40 partial_rope dispatches + FP32 o copies!).
# ---------------------------------------------------------------------------
_DSV41_MLA_DEC_SPLIT_SRC = r"""
  // Grid: (256 * (NH / 8), SPLIT_K, S), threadgroup: (256, 1, 1).
  // 8 SGs (8 heads/TG) cooperatively load & 4-bit-dequant 8 keys into 8 KB kv_sh[8][512]:
  //   - 2x fewer KV loads, 4-bit dequants & barriers vs BH=4 (8x vs 16x across 64 heads)!
  //   - Optional inline causal window & contiguous-pool visibility (zero widx/cidx DRAM reads!).
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint h_base = threadgroup_position_in_grid.x * 8u;
  const uint sp = threadgroup_position_in_grid.y;
  const uint s = threadgroup_position_in_grid.z;
  const uint h = h_base + sgi;

  const uint W = uint(dims[0]);
  const uint KC = uint(dims[1]);
  const int start_pos = dims[2];
  const int base_raw = dims[3];
  const int ratio = dims[4];
  const uint NK = W + KC;
  const float scale = scl[0];

  const uint per = (NK + uint(SPLIT_K) - 1u) / uint(SPLIT_K);
  const uint k_lo = sp * per;
  const uint k_hi = metal::min(NK, k_lo + per);

  const device vec<bfloat16_t, 4>* qp =
      reinterpret_cast<const device vec<bfloat16_t, 4>*>(Q + ((size_t)s * uint(NH) + h) * 512u + lane * 16u);
  const float4 q0 = float4(qp[0]);
  const float4 q1 = float4(qp[1]);
  const float4 q2 = float4(qp[2]);
  const float4 q3 = float4(qp[3]);

  float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  threadgroup bfloat16_t kv_sh[8][512];
  threadgroup uchar ok_sh[8];

  const size_t wrow_off = (size_t)s * metal::max(W, 1u);
  const size_t crow_off = (size_t)s * metal::max(KC, 1u);
  const int pool_lim = (INLINE_POOL && ratio > 0) ? ((start_pos + int(s) + 1) / ratio) : 0;
  const uint g_idx = (lane * 16u) / uint(GS);
  constexpr uint NG = 512u / uint(GS);

  for (uint k0 = k_lo; k0 < k_hi; k0 += 8u) {
    const uint j = k0 + sgi;
    uchar ok = 0u;
    if (j < k_hi) {
      if (j < W) {
        int ix;
        if constexpr (INLINE_WIN) {
          const int wpos = (start_pos + int(s)) - int(W - 1u) + int(j);
          ix = (wpos < 0) ? -1 : (wpos - base_raw);
        } else {
          ix = widx[wrow_off + j];
        }
        if (ix >= 0) {
          ok = 1u;
          const device vec<bfloat16_t, 4>* rp =
              reinterpret_cast<const device vec<bfloat16_t, 4>*>(raw + (size_t)ix * 512u + lane * 16u);
          threadgroup vec<bfloat16_t, 4>* dp =
              reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&kv_sh[sgi][lane * 16u]);
          dp[0] = rp[0];
          dp[1] = rp[1];
          dp[2] = rp[2];
          dp[3] = rp[3];
        }
      } else {
        int ix;
        if constexpr (INLINE_POOL) {
          const int cj = int(j - W);
          ix = (cj < pool_lim) ? cj : -1;
        } else {
          ix = cidx[crow_off + (j - W)];
        }
        if (ix >= 0) {
          ok = 1u;
          const uint2 pk = reinterpret_cast<const device uint2*>(wq + (size_t)ix * 64u)[lane];
          const float sc = float(scales[(size_t)ix * NG + g_idx]);
          const float bi = float(biases[(size_t)ix * NG + g_idx]);
          const float4 fv0 = fma(float4(float(pk.x & 15u), float((pk.x >> 4) & 15u),
                                        float((pk.x >> 8) & 15u), float((pk.x >> 12) & 15u)), sc, bi);
          const float4 fv1 = fma(float4(float((pk.x >> 16) & 15u), float((pk.x >> 20) & 15u),
                                        float((pk.x >> 24) & 15u), float((pk.x >> 28) & 15u)), sc, bi);
          const float4 fv2 = fma(float4(float(pk.y & 15u), float((pk.y >> 4) & 15u),
                                        float((pk.y >> 8) & 15u), float((pk.y >> 12) & 15u)), sc, bi);
          const float4 fv3 = fma(float4(float((pk.y >> 16) & 15u), float((pk.y >> 20) & 15u),
                                        float((pk.y >> 24) & 15u), float((pk.y >> 28) & 15u)), sc, bi);
          threadgroup vec<bfloat16_t, 4>* dp =
              reinterpret_cast<threadgroup vec<bfloat16_t, 4>*>(&kv_sh[sgi][lane * 16u]);
          dp[0] = vec<bfloat16_t, 4>(fv0);
          dp[1] = vec<bfloat16_t, 4>(fv1);
          dp[2] = vec<bfloat16_t, 4>(fv2);
          dp[3] = vec<bfloat16_t, 4>(fv3);
        }
      }
    }
    if (lane == 0u) ok_sh[sgi] = ok;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 8u; ++t) {
      if (ok_sh[t] != 0u) {
        const threadgroup vec<bfloat16_t, 4>* kp =
            reinterpret_cast<const threadgroup vec<bfloat16_t, 4>*>(&kv_sh[t][lane * 16u]);
        const float4 k0v = float4(kp[0]);
        const float4 k1v = float4(kp[1]);
        const float4 k2v = float4(kp[2]);
        const float4 k3v = float4(kp[3]);
        const float dotv = (dot(q0, k0v) + dot(q1, k1v)) + (dot(q2, k2v) + dot(q3, k3v));
        const float score = simd_sum(dotv) * scale;
        const float m_new = metal::max(m, score);
        const float alpha = metal::exp(m - m_new);
        const float p = metal::exp(score - m_new);
        l = l * alpha + p;
        o0 = fma(k0v, p, o0 * alpha);
        o1 = fma(k1v, p, o1 * alpha);
        o2 = fma(k2v, p, o2 * alpha);
        o3 = fma(k3v, p, o3 * alpha);
        m = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const size_t slot = ((size_t)s * uint(NH) + h) * uint(SPLIT_K) + sp;
  device float4* op = reinterpret_cast<device float4*>(po + slot * 512u + lane * 16u);
  op[0] = o0;
  op[1] = o1;
  op[2] = o2;
  op[3] = o3;
  if (lane == 0u) {
    pml[slot * 2u + 0u] = m;
    pml[slot * 2u + 1u] = l;
  }
"""

_DSV41_MLA_DEC_MERGE_SRC = r"""
  // Grid: (256, NH, S), threadgroup: (256, 1, 1).
  // Each thread handles 2 adjacent dims (2*tid, 2*tid + 1) so trailing-64 inv_rope stays 100% register-local!
  const uint tid = thread_position_in_threadgroup.x;  // 0..255 -> dims (2*tid, 2*tid+1)
  const uint h = threadgroup_position_in_grid.y;
  const uint s = threadgroup_position_in_grid.z;
  const uint d0 = tid * 2u;

  const size_t base = ((size_t)s * uint(NH) + h) * uint(SPLIT_K);
  float m_all = sink[h];
  for (uint sp = 0u; sp < uint(SPLIT_K); ++sp) {
    m_all = metal::max(m_all, pml[(base + sp) * 2u + 0u]);
  }
  float l_all = metal::exp(sink[h] - m_all);
  float v0 = 0.0f, v1 = 0.0f;
  for (uint sp = 0u; sp < uint(SPLIT_K); ++sp) {
    const float ms = pml[(base + sp) * 2u + 0u];
    const float ls = pml[(base + sp) * 2u + 1u];
    if (ls > 0.0f) {
      const float w = metal::exp(ms - m_all);
      l_all += ls * w;
      const float2 pv = *(const device float2*)(po + (base + sp) * 512u + d0);
      v0 = fma(pv.x, w, v0);
      v1 = fma(pv.y, w, v1);
    }
  }
  const float inv_l = 1.0f / l_all;
  float a = v0 * inv_l;
  float b = v1 * inv_l;

  if constexpr (FUSE_INV_ROPE) {
    if (d0 >= 448u) {
      const float pos = (rmeta[0] + float(s)) * rmeta[1];
      const float wl = neg_wavelen[(d0 - 448u) >> 1];
      float c;
      const float sn = metal::sincos(pos / wl, c);
      const float na = a * c - b * sn;
      const float nb = a * sn + b * c;
      a = na;
      b = nb;
    }
  }

  if constexpr (OUT_GROUPS == 8) {
    const uint g = h >> 3;
    const uint sub_h = h & 7u;
    const uint S_tot = uint(rmeta[2]);
    device OT* dst = out + ((size_t)g * S_tot + (size_t)s) * 4096u + (size_t)sub_h * 512u + d0;
    dst[0] = OT(a);
    dst[1] = OT(b);
  } else {
    device OT* dst = out + ((size_t)s * uint(NH) + h) * 512u + d0;
    dst[0] = OT(a);
    dst[1] = OT(b);
  }
"""


@lru_cache(maxsize=16)
def _dsv41_mla_dec_split_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_dsv41_mla_dec_split_v4_bh8",
        input_names=["Q", "raw", "widx", "cidx", "wq", "scales", "biases", "dims", "scl"],
        output_names=["po", "pml"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_DSV41_MLA_DEC_SPLIT_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _dsv41_mla_dec_merge_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_dsv41_mla_dec_merge_v1",
        input_names=["po", "pml", "sink", "neg_wavelen", "rmeta"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_DSV41_MLA_DEC_MERGE_SRC,
        ensure_row_contiguous=True,
    )


_MLA_DEC_DUMMY_POOL: Optional[Tuple[mx.array, mx.array, mx.array, mx.array]] = None
_MLA_DEC_DUMMY_WL: Optional[mx.array] = None


def dsv41_decode_mla_split_s(
    q: mx.array,
    raw: mx.array,
    widx: Optional[mx.array],
    cidx: Optional[mx.array],
    pool: Optional[Tuple[mx.array, mx.array, mx.array]],
    sink: mx.array,
    scale: float,
    group_size: int,
    *,
    neg_wavelen: Optional[mx.array] = None,
    rope_start: int = 0,
    rope_step: int = 1,
    out_groups: int = 0,
    inline_window: Optional[Tuple[int, int, int]] = None,
    inline_pool: Optional[Tuple[int, int]] = None,
) -> Optional[mx.array]:
    """Pure Metal 3 Shared-KV Split-K MLA decode/verify (M1-M5 Ultra, ZERO MPP switches).

    When ``neg_wavelen`` and ``out_groups == 8`` are provided, fuses trailing-64 inverse RoPE
    and returns ``[8, S, 4096]`` BF16 directly for grouped ``wo_a``; otherwise returns
    ``[S, H, 512]`` float32 (matching ``attend_decode``).
    """
    global _MLA_DEC_DUMMY_POOL, _MLA_DEC_DUMMY_WL
    if os.environ.get("VMLX_DSV41_DECODE_MLA_FAST", "1").strip().lower() in _OFF_VALUES:
        return None
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if q.ndim != 3 or raw.ndim != 2 or q.dtype != mx.bfloat16 or raw.dtype != mx.bfloat16:
        return None
    S, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    use_inline_win = inline_window is not None
    if use_inline_win:
        start_pos, base_raw, W = int(inline_window[0]), int(inline_window[1]), int(inline_window[2])
    else:
        if widx is None:
            return None
        start_pos, base_raw, W = 0, 0, int(widx.shape[1])
    use_inline_pool = inline_pool is not None and pool is not None and int(inline_pool[0]) > 0 and int(inline_pool[1]) > 0
    if use_inline_pool:
        KC, ratio_v = int(inline_pool[0]), int(inline_pool[1])
    else:
        KC, ratio_v = (0 if (cidx is None or pool is None) else int(cidx.shape[1])), 0
    if S < 1 or S > 16 or D != 512 or (H % 8) != 0 or (W + KC) <= 0:
        return None
    if out_groups not in (0, 8) or (out_groups == 8 and H != 64):
        return None
    if _MLA_DEC_DUMMY_POOL is None:
        _MLA_DEC_DUMMY_POOL = (
            mx.zeros((2, D // 8), dtype=mx.uint32),
            mx.zeros((2, max(8, D // max(1, group_size))), dtype=mx.bfloat16),
            mx.zeros((2, max(8, D // max(1, group_size))), dtype=mx.bfloat16),
            mx.zeros((16, 8), dtype=mx.int32),
        )
        mx.eval(*_MLA_DEC_DUMMY_POOL)
    if KC > 0:
        wq, scales, biases = pool
        if (
            wq.dtype != mx.uint32
            or int(wq.shape[-1]) * 8 != D
            or scales.dtype != mx.bfloat16
            or biases.dtype != mx.bfloat16
            or (D % group_size) != 0
        ):
            return None
        cidx_in = _MLA_DEC_DUMMY_POOL[3][:S] if use_inline_pool else (cidx if cidx.dtype == mx.int32 else cidx.astype(mx.int32))
    else:
        wq, scales, biases, c_dum = _MLA_DEC_DUMMY_POOL
        cidx_in = c_dum[:S]

    NK = W + KC
    if S == 1:
        split_k = 8 if NK >= 128 else (4 if NK >= 32 else 2)
    else:
        split_k = 4 if NK >= 64 else 2

    widx_in = _MLA_DEC_DUMMY_POOL[3][:S] if use_inline_win else (widx if widx.dtype == mx.int32 else widx.astype(mx.int32))
    dims = mx.array([W, KC, start_pos, base_raw, ratio_v], dtype=mx.int32)
    scl = mx.array([float(scale)], dtype=mx.float32)

    po, pml = _dsv41_mla_dec_split_kernel()(
        inputs=[q, raw, widx_in, cidx_in, wq, scales, biases, dims, scl],
        template=[
            ("NH", H),
            ("GS", int(group_size)),
            ("SPLIT_K", int(split_k)),
            ("INLINE_WIN", bool(use_inline_win)),
            ("INLINE_POOL", bool(use_inline_pool)),
        ],
        grid=(256 * (H // 8), split_k, S),
        threadgroup=(256, 1, 1),
        output_shapes=[(S * H * split_k, D), (S * H * split_k, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )

    fuse_rope = neg_wavelen is not None
    if fuse_rope:
        wl_in = neg_wavelen if neg_wavelen.dtype == mx.float32 else neg_wavelen.astype(mx.float32)
    else:
        if _MLA_DEC_DUMMY_WL is None:
            _MLA_DEC_DUMMY_WL = mx.ones((32,), dtype=mx.float32)
            mx.eval(_MLA_DEC_DUMMY_WL)
        wl_in = _MLA_DEC_DUMMY_WL
    rmeta = mx.array([float(rope_start), float(rope_step), float(S)], dtype=mx.float32)
    out_dt = mx.bfloat16 if out_groups == 8 else mx.float32
    out_shape = (8, S, 4096) if out_groups == 8 else (S, H, D)
    return _dsv41_mla_dec_merge_kernel()(
        inputs=[po, pml, sink if sink.dtype == mx.float32 else sink.astype(mx.float32), wl_in, rmeta],
        template=[
            ("NH", H),
            ("SPLIT_K", int(split_k)),
            ("FUSE_INV_ROPE", bool(fuse_rope)),
            ("OUT_GROUPS", int(out_groups)),
            ("OT", out_dt),
        ],
        grid=(256, H, S),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dt],
    )[0]


# ---------------------------------------------------------------------------
# 9. Single-Dispatch Fused Engram Gate+Add (eliminates 4.8 GB FP32 traffic @ 4K!)
#    AND Single-Dispatch Fused Metal FP8 E4M3 x E8M0 Engram Gather-Dequant!
# ---------------------------------------------------------------------------
_DSV41_ENGRAM_GATE_ADD_SRC = r"""
  // Grid: (256 * HC, S, 1), threadgroup: (256, 1, 1).
  // One 256-thread TG per (t, s) stream: reads h[t, s], key[t, s], qk_w[s], value[t] ONCE!
  const uint s = threadgroup_position_in_grid.x;
  const uint t = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  constexpr uint D4 = uint(D) / 4u;
  constexpr uint PER = D4 / 256u;
  using T4 = vec<T, 4>;

  const device T4* hp = reinterpret_cast<const device T4*>(h + ((size_t)t * uint(HC) + s) * uint(D));
  const device T4* kp = reinterpret_cast<const device T4*>(kv + (size_t)t * (uint(HC) + 1u) * uint(D) + s * uint(D));
  const device T4* vp = reinterpret_cast<const device T4*>(kv + (size_t)t * (uint(HC) + 1u) * uint(D) + uint(HC) * uint(D));
  const device float4* wp = reinterpret_cast<const device float4*>(qk_w + (size_t)s * uint(D));
  device T4* op = reinterpret_cast<device T4*>(out + ((size_t)t * uint(HC) + s) * uint(D));

  float4 hf_reg[PER];
  float ss_h = 0.0f;
  float ss_k = 0.0f;
  float dot_hk = 0.0f;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < PER; ++j) {
    const uint d4 = tid + j * 256u;
    const float4 hv = float4(hp[d4]);
    const float4 kvv = float4(kp[d4]);
    const float4 wv = wp[d4];
    hf_reg[j] = hv;
    ss_h += dot(hv, hv);
    ss_k += dot(kvv, kvv);
    dot_hk += dot(hv * wv, kvv);
  }

  ss_h = simd_sum(ss_h);
  ss_k = simd_sum(ss_k);
  dot_hk = simd_sum(dot_hk);

  threadgroup float red_h[8];
  threadgroup float red_k[8];
  threadgroup float red_d[8];
  threadgroup float gate_sh;
  if (lane == 0u) {
    red_h[sg] = ss_h;
    red_k[sg] = ss_k;
    red_d[sg] = dot_hk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 8u; ++g) {
      th += red_h[g];
      tk += red_k[g];
      td += red_d[g];
    }
    const float eps = meta[0];
    const float inv_d = meta[1];
    const float inv_sqrt_d = meta[2];
    const float rstd = metal::precise::rsqrt(th * inv_d + eps) * metal::precise::rsqrt(tk * inv_d + eps);
    const float dval = td * rstd * inv_sqrt_d;
    const float ad = metal::abs(dval);
    const float sgn = (dval > 0.0f) ? 1.0f : ((dval < 0.0f) ? -1.0f : 0.0f);
    const float x_g = sgn * metal::sqrt(metal::max(ad, 1e-6f));
    float gate = 1.0f / (1.0f + metal::precise::exp(-x_g));
    if constexpr (HAS_MASK) {
      gate *= text_mask[t];
    }
    gate_sh = gate;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float gv = gate_sh;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < PER; ++j) {
    const uint d4 = tid + j * 256u;
    const float4 vv = float4(vp[d4]);
    op[d4] = T4(fma(gv, vv, hf_reg[j]));
  }
"""


@lru_cache(maxsize=8)
def _dsv41_engram_gate_add_kernel(D: int, HC: int, has_mask: bool, dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_engram_gate_add_d{D}_h{HC}_m{int(has_mask)}_{dn}",
        input_names=["h", "kv", "qk_w", "text_mask", "meta"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_DSV41_ENGRAM_GATE_ADD_SRC,
        ensure_row_contiguous=True,
    )


_ENGRAM_DUMMY_MASK: Optional[mx.array] = None
_ENGRAM_META_CACHE: dict[tuple[int, float], mx.array] = {}


def dsv41_engram_gate_add(
    h: mx.array,
    kv: mx.array,
    qk_weight_f32: mx.array,
    eps: float,
    text_mask: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """Single-dispatch fused Engram post-wkv RMSNorm + weighted dot + signed-sqrt sigmoid gate + add."""
    global _ENGRAM_DUMMY_MASK
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if h.ndim != 4 or kv.ndim != 3 or int(h.shape[0]) != 1 or int(kv.shape[0]) != 1:
        return None
    if h.dtype not in (mx.bfloat16, mx.float16) or kv.dtype != h.dtype:
        return None
    S, HC, D = int(h.shape[1]), int(h.shape[2]), int(h.shape[3])
    if (D % 1024) != 0 or D > 8192 or int(kv.shape[1]) != S or int(kv.shape[2]) != (HC + 1) * D:
        return None
    if tuple(qk_weight_f32.shape) != (HC, D) or qk_weight_f32.dtype != mx.float32:
        return None
    has_mask = text_mask is not None
    if has_mask:
        mask_in = text_mask.reshape(S).astype(mx.float32)
    else:
        if _ENGRAM_DUMMY_MASK is None:
            _ENGRAM_DUMMY_MASK = mx.ones((1,), dtype=mx.float32)
            mx.eval(_ENGRAM_DUMMY_MASK)
        mask_in = _ENGRAM_DUMMY_MASK
    mkey = (D, float(eps))
    meta = _ENGRAM_META_CACHE.get(mkey)
    if meta is None:
        meta = mx.array([float(eps), 1.0 / float(D), float(D) ** -0.5], dtype=mx.float32)
        mx.eval(meta)
        _ENGRAM_META_CACHE[mkey] = meta
    dn = "bf16" if h.dtype == mx.bfloat16 else "f16"
    return _dsv41_engram_gate_add_kernel(D, HC, has_mask, dn)(
        inputs=[h, kv, qk_weight_f32, mask_in, meta],
        template=[("T", h.dtype), ("D", D), ("HC", HC), ("HAS_MASK", bool(has_mask))],
        grid=(256 * HC, S, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, S, HC, D)],
        output_dtypes=[h.dtype],
    )[0]


_DSV41_ENGRAM_DEQ_SRC = r"""
  // Grid: (64, N_OUT, 1), threadgroup: (64, 1, 1) -> 1 TG per output row (256 FP8 -> 64 x float4 -> bf16)!
  // Each thread handles 4 contiguous FP8 elements (1 uint32 word), 8 threads share 1 E8M0 scale (block=32).
  const uint tid = thread_position_in_threadgroup.x;  // 0..63
  const uint out_row = threadgroup_position_in_grid.y;
  const uint u_row = uint(inv[out_row]);
  const uint p = ((const device uint*)(rr + (size_t)u_row * uint(DIM)))[tid];
  const uchar sc_byte = ss[(size_t)u_row * uint(SDIM) + (tid * 4u) / uint(BLK)];
  const float sc256 = e8m0_256(sc_byte);
  const float4 v = e4m3x4_f(p, sc256);
  ((device vec<bfloat16_t, 4>*)(out + (size_t)out_row * uint(DIM)))[tid] = vec<bfloat16_t, 4>(v);
"""


@lru_cache(maxsize=8)
def _dsv41_engram_deq_kernel(dim: int, sdim: int, blk: int):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_engram_deq_d{dim}_s{sdim}_b{blk}",
        input_names=["rr", "ss", "inv"],
        output_names=["out"],
        header=_DSV41_E4M3_ALU_HDR,
        source=_DSV41_ENGRAM_DEQ_SRC,
        ensure_row_contiguous=True,
    )


def dsv41_engram_dequant_fp8(rr: mx.array, ss: mx.array, inv: mx.array, shape: tuple[int, ...], block: int) -> Optional[mx.array]:
    """Single-dispatch Metal FP8 E4M3 x E8M0 gather-dequant for DiskEngramTable.finish -> (*shape, dim) bf16."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if rr.ndim != 2 or ss.ndim != 2 or rr.dtype != mx.uint8 or ss.dtype != mx.uint8:
        return None
    dim, sdim = int(rr.shape[1]), int(ss.shape[1])
    if (dim % 4) != 0 or (dim // 4) > 1024 or dim != sdim * int(block):
        return None
    n_out = int(inv.size)
    if n_out <= 0:
        return None
    tg_x = dim // 4
    inv_i32 = inv.reshape(n_out)
    if inv_i32.dtype != mx.int32:
        inv_i32 = inv_i32.astype(mx.int32)
    out = _dsv41_engram_deq_kernel(dim, sdim, int(block))(
        inputs=[rr, ss, inv_i32],
        template=[("DIM", dim), ("SDIM", sdim), ("BLK", int(block))],
        grid=(tg_x, n_out, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(n_out, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(*shape, dim)
