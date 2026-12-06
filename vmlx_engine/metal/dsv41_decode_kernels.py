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
          float4 e = (c0 * r0 + c1 * r1) + (c2 * r2 + c3 * r3);
          vec<bfloat16_t, 4> y = vec<bfloat16_t, 4>(pk * hv + e);
          *(device vec<bfloat16_t, 4>*)(xop) = y;
          v0[r] = float4(y);
        }
        {
          float4 hv = float4(*(const device vec<bfloat16_t, 4>*)(hp + 4u));
          float4 r0 = float4(*(const device vec<bfloat16_t, 4>*)(xp0 + 4u));
          float4 r1 = float4(*(const device vec<bfloat16_t, 4>*)(xp1 + 4u));
          float4 r2 = float4(*(const device vec<bfloat16_t, 4>*)(xp2 + 4u));
          float4 r3 = float4(*(const device vec<bfloat16_t, 4>*)(xp3 + 4u));
          float4 e = (c0 * r0 + c1 * r1) + (c2 * r2 + c3 * r3);
          vec<bfloat16_t, 4> y = vec<bfloat16_t, 4>(pk * hv + e);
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
    total = R * I
    return _clamped_swiglu_split_kernel(I, float(limit), x_dn)(
        inputs=[w13_out],
        template=[("I", I)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(R, I)],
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
  const uint pair = thread_position_in_threadgroup.x;
  const uint vec_id = threadgroup_position_in_grid.y;
  if (pair >= uint(D) / 2u) return;

  const uint L_dyn = uint(meta[2]);
  const uint H_dyn = uint(meta[3]);
  const uint l_idx = (vec_id / H_dyn) % L_dyn;
  const size_t base = (size_t)vec_id * uint(D) + pair * 2u;
  const float x0 = float(x[base]);
  const float x1 = float(x[base + 1u]);

  const uint nope_pairs = (uint(D) - uint(RD)) / 2u;
  if (pair < nope_pairs) {
    out[base] = OT(x0);
    out[base + 1u] = OT(x1);
    return;
  }
  const uint rp = pair - nope_pairs;
  const float pos = (meta[0] + float(l_idx)) * meta[1];
  const float theta = pos / float(wavelen[rp]);
  const float c = metal::cos(theta);
  const float s = metal::sin(theta);
  out[base] = OT(x0 * c - x1 * s);
  out[base + 1u] = OT(x0 * s + x1 * c);
"""


@lru_cache(maxsize=32)
def _partial_rope_kernel(D: int, RD: int, in_dn: str, out_dn: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_prope_d{D}_r{RD}_{in_dn}_{out_dn}",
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
) -> Optional[mx.array]:
    """Zero-transpose, zero-concat trailing-dim traditional RoPE on [B, L, H, D] or [B, L, D]."""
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
    in_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[x.dtype]
    out_dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[odt]
    tg_x = D // 2
    meta = mx.array([float(start), float(step), float(L), float(H)], dtype=mx.float32)
    wl_f32 = wavelen if wavelen.dtype == mx.float32 else wavelen.astype(mx.float32)
    return _partial_rope_kernel(D, RD, in_dn, out_dn)(
        inputs=[x, wl_f32, meta],
        template=[("D", D), ("RD", RD), ("OT", odt)],
        grid=(tg_x, B * L * H, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[x.shape],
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
