# SPDX-License-Identifier: Apache-2.0
"""Fused Apple Silicon Metal kernels for Hy4-flash (iHC, Clamped SwiGLU, Router Top-16, MXFP4 SwitchGLU)."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# 1. Fused FP32 Identity Hyper-Connections (iHC) Pre-Reduce & Post-Scatter
#    Exact match to Hy4-flash's 4-stream iHC (NO Sinkhorn-Knopp, NO comb matrix).
# ---------------------------------------------------------------------------
_IHC_PRE_SRC = r"""
  // Grid: (256, B * L, 1), TG: (256, 1, 1) (8 simdgroups).
  // x: [BL, 4, D] (T), hc_fn: [8, 4*D] (float), hc_base: [8] (float), hc_scale: [2] (float)
  // Computes:
  //   r = rsqrt(mean(fp32(x)^2) + rms_eps)
  //   mix[m] = dot(fp32(x_flat), hc_fn[m]) * r   (m = 0..7)
  //   g_pre[c]  = sigmoid(mix[c]   * hc_scale[0] + hc_base[c])   + hc_eps
  //   g_post[c] = hc_mag * sigmoid(mix[4+c] * hc_scale[1] + hc_base[4+c]) + hc_eps
  //   u[d] = T(sum_c g_pre[c] * fp32(x[c, d]))
  const uint tid  = thread_position_in_threadgroup.x;
  const uint sg   = tid >> 5;
  const uint lane = tid & 31u;
  const uint row  = threadgroup_position_in_grid.y;

  const uint D4 = uint(D) * 4u;
  const float rms_eps = params[0];
  const float hc_eps  = params[1];
  const float hc_mag  = params[2];

  const size_t x_base = size_t(row) * size_t(D4);

  // Pass 1: sum of squares over 4*D elements + dot products with all 8 rows of hc_fn!
  float sq = 0.0f;
  float dot8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = tid; i < D4; i += 256u) {
    float xv = float(x[x_base + i]);
    sq += xv * xv;
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
      dot8[m] = fma(xv, hc_fn[size_t(m) * size_t(D4) + i], dot8[m]);
    }
  }

  threadgroup float sg_sq[8];
  threadgroup float sg_dot[8][8];
  float s_sq = simd_sum(sq);
  if (lane == 0u) sg_sq[sg] = s_sq;
  #pragma unroll
  for (uint m = 0u; m < 8u; ++m) {
    float sd = simd_sum(dot8[m]);
    if (lane == 0u) sg_dot[m][sg] = sd;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float g_pre_sh[4];
  threadgroup float g_post_sh[4];
  if (tid == 0u) {
    float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]
                 + sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7];
    float r = 1.0f / metal::sqrt(tot_sq / float(D4) + rms_eps);
    float sc_pre  = hc_scale[0];
    float sc_post = hc_scale[1];
    for (uint c = 0u; c < 4u; ++c) {
      float m_pre = (sg_dot[c][0] + sg_dot[c][1] + sg_dot[c][2] + sg_dot[c][3]
                   + sg_dot[c][4] + sg_dot[c][5] + sg_dot[c][6] + sg_dot[c][7]) * r;
      float gp = 1.0f / (1.0f + metal::exp(-(m_pre * sc_pre + hc_base[c]))) + hc_eps;
      g_pre_sh[c] = gp;
      float m_post = (sg_dot[4u + c][0] + sg_dot[4u + c][1] + sg_dot[4u + c][2] + sg_dot[4u + c][3]
                    + sg_dot[4u + c][4] + sg_dot[4u + c][5] + sg_dot[4u + c][6] + sg_dot[4u + c][7]) * r;
      float go = hc_mag / (1.0f + metal::exp(-(m_post * sc_post + hc_base[4u + c]))) + hc_eps;
      g_post_sh[c] = go;
      g_post_out[size_t(row) * 4u + c] = go;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: collapse 4 streams -> u[row, 0..D-1]
  const float gp0 = g_pre_sh[0], gp1 = g_pre_sh[1], gp2 = g_pre_sh[2], gp3 = g_pre_sh[3];
  device T* u_row = u_out + size_t(row) * uint(D);
  for (uint d = tid; d < uint(D); d += 256u) {
    float acc = gp0 * float(x[x_base + 0u * uint(D) + d])
              + gp1 * float(x[x_base + 1u * uint(D) + d])
              + gp2 * float(x[x_base + 2u * uint(D) + d])
              + gp3 * float(x[x_base + 3u * uint(D) + d]);
    u_row[d] = T(acc);
  }
"""

_IHC_POST_SRC = r"""
  // Grid: (ceil(D/4/256)*256, B*L, 1), TG: (256, 1, 1).
  // out[row, c, d] = T(fp32(x[row, c, d]) + g_post[row, c] * fp32(y[row, d]))
  const uint d4  = thread_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint D4  = uint(D) >> 2;
  if (d4 >= D4) return;

  const uint d0 = d4 << 2;
  const size_t y_base = size_t(row) * uint(D) + d0;
  const float4 yv = float4(float(y[y_base]), float(y[y_base + 1u]), float(y[y_base + 2u]), float(y[y_base + 3u]));
  const size_t gp_base = size_t(row) * 4u;
  const size_t x_base = size_t(row) * size_t(4u * uint(D)) + d0;
  device T* o_row = out + size_t(row) * size_t(4u * uint(D)) + d0;

  #pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const size_t xb = x_base + size_t(c) * uint(D);
    const float4 xv = float4(float(x[xb]), float(x[xb + 1u]), float(x[xb + 2u]), float(x[xb + 3u]));
    const float4 rv = fma(float4(g_post[gp_base + c]), yv, xv);
    device T* oc = o_row + size_t(c) * uint(D);
    oc[0] = T(rv.x); oc[1] = T(rv.y); oc[2] = T(rv.z); oc[3] = T(rv.w);
  }
"""


# Zero-barrier 1-simdgroup Split-K iHC Pre-Reduce (with optional fused previous-sublayer Post-Scatter!):
# 48 TGs x 32 threads (256 elems/TG for 4*3072 = 12288) -> ZERO threadgroup barriers!
# When FUSED_POST=1: computes x_out = x + prev_g_post * prev_y AND dots with hc_fn in ONE pass,
# eliminating 42 hy4_ihc_post dispatches and 42x 4-stream HBM round-trips!
_IHC_PRE_PARTIAL_1SG_PLAIN = r"""
  const uint lane = thread_index_in_simdgroup; // 0..31
  const uint sp   = threadgroup_position_in_grid.x;
  const uint row  = threadgroup_position_in_grid.y;

  const uint D4 = uint(D) * 4u;
  const uint col = sp * 256u + lane * 8u;
  if (col >= D4) return;

  const size_t x_base = size_t(row) * size_t(D4) + col;
  float4 v0 = float4(*(const device vec<T, 4>*)(x + x_base));
  float4 v1 = float4(*(const device vec<T, 4>*)(x + x_base + 4u));

  float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
  const size_t p_base = (size_t(row) * uint(N_SPLITS) + size_t(sp)) * 9u;
  if (lane == 0u) part[p_base] = s_sq;

  #pragma clang loop unroll(full)
  for (uint m = 0u; m < 8u; ++m) {
    const device float* fp = hc_fn + size_t(m) * size_t(D4) + col;
    float4 f0 = *(const device float4*)(fp);
    float4 f1 = *(const device float4*)(fp + 4u);
    float sd = simd_sum(dot(v0, f0) + dot(v1, f1));
    if (lane == 0u) part[p_base + 1u + m] = sd;
  }
"""

_IHC_PRE_PARTIAL_1SG_FUSED = r"""
  const uint lane = thread_index_in_simdgroup; // 0..31
  const uint sp   = threadgroup_position_in_grid.x;
  const uint row  = threadgroup_position_in_grid.y;

  const uint D4 = uint(D) * 4u;
  const uint col = sp * 256u + lane * 8u;
  if (col >= D4) return;

  const size_t x_base = size_t(row) * size_t(D4) + col;
  const uint c = col / uint(D);
  const uint d0 = col % uint(D);
  const float gp = prev_gp[size_t(row) * 4u + c];
  const device T* yp = prev_y + size_t(row) * uint(D) + d0;
  float4 x0 = float4(*(const device vec<T, 4>*)(x + x_base));
  float4 x1 = float4(*(const device vec<T, 4>*)(x + x_base + 4u));
  float4 y0 = float4(*(const device vec<T, 4>*)(yp));
  float4 y1 = float4(*(const device vec<T, 4>*)(yp + 4u));
  vec<T, 4> o0 = vec<T, 4>(fma(float4(gp), y0, x0));
  vec<T, 4> o1 = vec<T, 4>(fma(float4(gp), y1, x1));
  *(device vec<T, 4>*)(x_out + x_base) = o0;
  *(device vec<T, 4>*)(x_out + x_base + 4u) = o1;
  float4 v0 = float4(o0);
  float4 v1 = float4(o1);

  float s_sq = simd_sum(dot(v0, v0) + dot(v1, v1));
  const size_t p_base = (size_t(row) * uint(N_SPLITS) + size_t(sp)) * 9u;
  if (lane == 0u) part[p_base] = s_sq;

  #pragma clang loop unroll(full)
  for (uint m = 0u; m < 8u; ++m) {
    const device float* fp = hc_fn + size_t(m) * size_t(D4) + col;
    float4 f0 = *(const device float4*)(fp);
    float4 f1 = *(const device float4*)(fp + 4u);
    float sd = simd_sum(dot(v0, f0) + dot(v1, f1));
    if (lane == 0u) part[p_base + 1u + m] = sd;
  }
"""

# Single-TG (256 threads) iHC Combine + Optional Fused RMSNorm:
# Each thread holds D/256 elements (12 elems = 3x vec4 for D=3072) in registers,
# reducing u_out and applying RMSNorm(u_out, norm_w, rms_eps) in ONE dispatch (-84 RMSNorms/step!).
_IHC_PRE_COMBINE_TAIL_PLAIN = r"""
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < VEC_PER_T; ++i) {
    const uint d4 = tid + i * 256u;
    const uint d = d4 << 2;
    if (d < uint(D)) {
      float4 v0 = float4(*(const device vec<T, 4>*)(x + x_base + 0u * uint(D) + d));
      float4 v1 = float4(*(const device vec<T, 4>*)(x + x_base + 1u * uint(D) + d));
      float4 v2 = float4(*(const device vec<T, 4>*)(x + x_base + 2u * uint(D) + d));
      float4 v3 = float4(*(const device vec<T, 4>*)(x + x_base + 3u * uint(D) + d));
      float4 u_f = gp0 * v0 + gp1 * v1 + gp2 * v2 + gp3 * v3;
      *(device vec<T, 4>*)(u_out + size_t(row) * uint(D) + d) = vec<T, 4>(u_f);
    }
  }
"""

_IHC_PRE_COMBINE_TAIL_NORM = r"""
  float4 cached[VEC_PER_T];
  float sq_acc = 0.0f;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < VEC_PER_T; ++i) {
    const uint d4 = tid + i * 256u;
    const uint d = d4 << 2;
    if (d < uint(D)) {
      float4 v0 = float4(*(const device vec<T, 4>*)(x + x_base + 0u * uint(D) + d));
      float4 v1 = float4(*(const device vec<T, 4>*)(x + x_base + 1u * uint(D) + d));
      float4 v2 = float4(*(const device vec<T, 4>*)(x + x_base + 2u * uint(D) + d));
      float4 v3 = float4(*(const device vec<T, 4>*)(x + x_base + 3u * uint(D) + d));
      vec<T, 4> u_t = vec<T, 4>(gp0 * v0 + gp1 * v1 + gp2 * v2 + gp3 * v3);
      float4 uf = float4(u_t);
      cached[i] = uf;
      sq_acc += dot(uf, uf);
    } else {
      cached[i] = float4(0.0f);
    }
  }
  threadgroup float sg_sq[8];
  float s_sq = simd_sum(sq_acc);
  if (lane == 0u) sg_sq[sg] = s_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot_u = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]
                + sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7];
    sg_sq[0] = metal::precise::rsqrt(tot_u / float(D) + rms_eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = sg_sq[0];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < VEC_PER_T; ++i) {
    const uint d4 = tid + i * 256u;
    const uint d = d4 << 2;
    if (d < uint(D)) {
      float4 nw = float4(*(const device vec<T, 4>*)(norm_w + d));
      *(device vec<T, 4>*)(u_out + size_t(row) * uint(D) + d) = vec<T, 4>(cached[i] * inv_rms * nw);
    }
  }
"""

_IHC_PRE_COMBINE_NORM_TMPL = r"""
  const uint tid  = thread_position_in_threadgroup.x; // 0..255
  const uint sg   = tid >> 5;
  const uint lane = tid & 31u;
  const uint row  = threadgroup_position_in_grid.y;
  const uint D4   = uint(D) * 4u;
  const uint n_splits = uint(N_SPLITS);
  const float rms_eps = params[0];
  const float hc_eps  = params[1];
  const float hc_mag  = params[2];

  threadgroup float g_pre_sh[4];
  threadgroup float tot_sh[9];
  if (tid < 9u) {
    float s = 0.0f;
    const size_t row_p = size_t(row) * size_t(n_splits) * 9u;
    for (uint sp = 0u; sp < n_splits; ++sp) {
      s += part[row_p + size_t(sp) * 9u + tid];
    }
    tot_sh[tid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float r = metal::precise::rsqrt(tot_sh[0] / float(D4) + rms_eps);
    float sc_pre  = hc_scale[0];
    float sc_post = hc_scale[1];
    for (uint c = 0u; c < 4u; ++c) {
      g_pre_sh[c] = 1.0f / (1.0f + metal::exp(-(tot_sh[1u + c] * r * sc_pre + hc_base[c]))) + hc_eps;
      g_post_out[size_t(row) * 4u + c] =
          hc_mag / (1.0f + metal::exp(-(tot_sh[5u + c] * r * sc_post + hc_base[4u + c]))) + hc_eps;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float gp0 = g_pre_sh[0], gp1 = g_pre_sh[1], gp2 = g_pre_sh[2], gp3 = g_pre_sh[3];
  const size_t x_base = size_t(row) * size_t(D4);
  constexpr uint VEC_PER_T = (uint(D) / 4u + 255u) / 256u; // 3 for D=3072
__TAIL__
"""


_IHC_PARAMS_CACHE: dict[tuple[float, float, float], mx.array] = {}
_SWIGLU_LIM_CACHE: dict[float, mx.array] = {}
_ROUTER_SCALE_CACHE: dict[float, mx.array] = {}


def _cached_ihc_params(rms_eps: float, hc_eps: float, hc_mag: float) -> mx.array:
    key = (float(rms_eps), float(hc_eps), float(hc_mag))
    arr = _IHC_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array([key[0], key[1], key[2]], dtype=mx.float32)
        if len(_IHC_PARAMS_CACHE) < 16:
            _IHC_PARAMS_CACHE[key] = arr
    return arr


@lru_cache(maxsize=8)
def _ihc_pre_kernel(dtype_name: str, D: int):
    return mx.fast.metal_kernel(
        name=f"hy4_ihc_pre_{dtype_name}_d{D}",
        input_names=["x", "hc_fn", "hc_base", "hc_scale", "params"],
        output_names=["u_out", "g_post_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_IHC_PRE_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _ihc_pre_partial_1sg_kernel(dtype_name: str, D: int, n_splits: int, fused_post: bool):
    in_names = ["x", "hc_fn", "prev_y", "prev_gp"] if fused_post else ["x", "hc_fn"]
    out_names = ["x_out", "part"] if fused_post else ["part"]
    src = _IHC_PRE_PARTIAL_1SG_FUSED if fused_post else _IHC_PRE_PARTIAL_1SG_PLAIN
    return mx.fast.metal_kernel(
        name=f"hy4_ihc_part1sg_{dtype_name}_d{D}_s{n_splits}_p{int(fused_post)}",
        input_names=in_names,
        output_names=out_names,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _ihc_pre_combine_norm_kernel(dtype_name: str, D: int, n_splits: int, apply_norm: bool):
    in_names = ["x", "part", "hc_base", "hc_scale", "params", "norm_w"] if apply_norm else ["x", "part", "hc_base", "hc_scale", "params"]
    tail = _IHC_PRE_COMBINE_TAIL_NORM if apply_norm else _IHC_PRE_COMBINE_TAIL_PLAIN
    return mx.fast.metal_kernel(
        name=f"hy4_ihc_combnorm_{dtype_name}_d{D}_s{n_splits}_n{int(apply_norm)}",
        input_names=in_names,
        output_names=["u_out", "g_post_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_IHC_PRE_COMBINE_NORM_TMPL.replace("__TAIL__", tail),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _ihc_post_kernel(dtype_name: str, D: int):
    return mx.fast.metal_kernel(
        name=f"hy4_ihc_post_{dtype_name}_d{D}",
        input_names=["x", "y", "g_post"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_IHC_POST_SRC,
        ensure_row_contiguous=True,
    )


def hy4_ihc_pre(
    x: mx.array,
    hc_fn: mx.array,
    hc_base: mx.array,
    hc_scale: mx.array,
    *,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    hc_magnitude: float = 2.0,
    norm_weight: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Fused FP32 4-stream iHC pre-reduce (+ optional fused RMSNorm!) and g_post."""
    B, L, C, D = x.shape
    if (
        C == 4
        and D % 256 == 0
        and 1 <= B * L <= 65535
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[x.dtype]
        params = _cached_ihc_params(rms_eps, hc_eps, hc_magnitude)
        x_2d = x.reshape(B * L, 4, D)
        fn_f32 = hc_fn if hc_fn.dtype == mx.float32 else hc_fn.astype(mx.float32)
        base_f32 = hc_base if hc_base.dtype == mx.float32 else hc_base.astype(mx.float32)
        scale_f32 = hc_scale if hc_scale.dtype == mx.float32 else hc_scale.astype(mx.float32)
        apply_norm = norm_weight is not None and D <= 4096
        if B * L <= 16 and D >= 1024:
            n_splits = (4 * int(D)) // 256  # 48 TGs for D=3072 -> zero barriers!
            (part,) = _ihc_pre_partial_1sg_kernel(dn, int(D), n_splits, False)(
                inputs=[x_2d, fn_f32],
                template=[("T", x.dtype), ("D", int(D)), ("N_SPLITS", n_splits)],
                grid=(32 * n_splits, B * L, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(B * L, n_splits, 9)],
                output_dtypes=[mx.float32],
            )
            c_in = [x_2d, part, base_f32, scale_f32, params, norm_weight] if apply_norm else [x_2d, part, base_f32, scale_f32, params]
            u, gp = _ihc_pre_combine_norm_kernel(dn, int(D), n_splits, apply_norm)(
                inputs=c_in,
                template=[("T", x.dtype), ("D", int(D)), ("N_SPLITS", n_splits)],
                grid=(256, B * L, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(B * L, D), (B * L, 4)],
                output_dtypes=[x.dtype, mx.float32],
            )
            return u.reshape(B, L, D), gp.reshape(B, L, 4)

        u, gp = _ihc_pre_kernel(dn, int(D))(
            inputs=[x_2d, fn_f32, base_f32, scale_f32, params],
            template=[("T", x.dtype), ("D", int(D))],
            grid=(256, B * L, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B * L, D), (B * L, 4)],
            output_dtypes=[x.dtype, mx.float32],
        )
        u_out = u.reshape(B, L, D)
        if norm_weight is not None:
            u_out = mx.fast.rms_norm(u_out, norm_weight, rms_eps)
        return u_out, gp.reshape(B, L, 4)

    xf = x.astype(mx.float32)
    x_flat = xf.reshape(B, L, C * D)
    r = mx.rsqrt(mx.mean(x_flat * x_flat, axis=-1, keepdims=True) + rms_eps)
    mixes = (x_flat @ hc_fn.astype(mx.float32).T) * r
    g_pre = mx.sigmoid(mixes[..., :C] * hc_scale[0].astype(mx.float32) + hc_base[:C].astype(mx.float32)) + hc_eps
    g_post = hc_magnitude * mx.sigmoid(
        mixes[..., C:] * hc_scale[1].astype(mx.float32) + hc_base[C:].astype(mx.float32)
    ) + hc_eps
    u = mx.sum(g_pre[..., None] * xf, axis=2).astype(x.dtype)
    if norm_weight is not None:
        u = mx.fast.rms_norm(u, norm_weight, rms_eps)
    return u, g_post


def hy4_ihc_post_and_pre(
    x: mx.array,
    prev_y: mx.array,
    prev_g_post: mx.array,
    hc_fn: mx.array,
    hc_base: mx.array,
    hc_scale: mx.array,
    *,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    hc_magnitude: float = 2.0,
    norm_weight: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Fused Post-Scatter + next-sublayer iHC Pre-Reduce (+ RMSNorm) in 2 dispatches (was 4!).

    Returns `(updated_hidden_hc, u_normed, next_g_post)`.
    """
    B, L, C, D = x.shape
    if (
        C == 4
        and D % 256 == 0
        and 1 <= B * L <= 16
        and D >= 1024
        and x.dtype == prev_y.dtype
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[x.dtype]
        params = _cached_ihc_params(rms_eps, hc_eps, hc_magnitude)
        n_splits = (4 * int(D)) // 256
        x_2d = x.reshape(B * L, 4, D)
        y_2d = prev_y.reshape(B * L, D)
        gp_2d = prev_g_post if prev_g_post.dtype == mx.float32 else prev_g_post.astype(mx.float32)
        gp_2d = gp_2d.reshape(B * L, 4)
        fn_f32 = hc_fn if hc_fn.dtype == mx.float32 else hc_fn.astype(mx.float32)
        base_f32 = hc_base if hc_base.dtype == mx.float32 else hc_base.astype(mx.float32)
        scale_f32 = hc_scale if hc_scale.dtype == mx.float32 else hc_scale.astype(mx.float32)
        x_out, part = _ihc_pre_partial_1sg_kernel(dn, int(D), n_splits, True)(
            inputs=[x_2d, fn_f32, y_2d, gp_2d],
            template=[("T", x.dtype), ("D", int(D)), ("N_SPLITS", n_splits)],
            grid=(32 * n_splits, B * L, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(B * L, 4, D), (B * L, n_splits, 9)],
            output_dtypes=[x.dtype, mx.float32],
        )
        apply_norm = norm_weight is not None and D <= 4096
        c_in = [x_out, part, base_f32, scale_f32, params, norm_weight] if apply_norm else [x_out, part, base_f32, scale_f32, params]
        u, gp = _ihc_pre_combine_norm_kernel(dn, int(D), n_splits, apply_norm)(
            inputs=c_in,
            template=[("T", x.dtype), ("D", int(D)), ("N_SPLITS", n_splits)],
            grid=(256, B * L, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B * L, D), (B * L, 4)],
            output_dtypes=[x.dtype, mx.float32],
        )
        return x_out.reshape(B, L, 4, D), u.reshape(B, L, D), gp.reshape(B, L, 4)

    x_out = hy4_ihc_post(x, prev_y, prev_g_post)
    u, gp = hy4_ihc_pre(
        x_out, hc_fn, hc_base, hc_scale,
        rms_eps=rms_eps, hc_eps=hc_eps, hc_magnitude=hc_magnitude, norm_weight=norm_weight,
    )
    return x_out, u, gp


def hy4_ihc_post(x: mx.array, y: mx.array, g_post: mx.array) -> mx.array:
    """Single-dispatch FP32 4-stream iHC post-scatter residual update."""
    B, L, C, D = x.shape
    if (
        C == 4
        and D % 4 == 0
        and 1 <= B * L <= 65535
        and x.dtype == y.dtype
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[x.dtype]
        grid_x = (((D // 4) + 255) // 256) * 256
        out = _ihc_post_kernel(dn, int(D))(
            inputs=[x.reshape(B * L, 4, D), y.reshape(B * L, D), g_post.astype(mx.float32).reshape(B * L, 4)],
            template=[("T", x.dtype), ("D", int(D))],
            grid=(grid_x, B * L, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B * L, 4, D)],
            output_dtypes=[x.dtype],
        )[0]
        return out.reshape(B, L, 4, D)
    return (x.astype(mx.float32) + g_post[..., None] * y.astype(mx.float32)[..., None, :]).astype(x.dtype)


# ---------------------------------------------------------------------------
# 2. Fused Hy4-flash Clamped SwiGLU (silu(clamp(gate, max=10)) * clamp(up, -10, 10))
# ---------------------------------------------------------------------------
_CLAMPED_SWIGLU_SRC = r"""
  const uint idx = thread_position_in_grid.x;
  const uint H = uint(gate_up_shape[1]) >> 1;
  const uint total = uint(gate_up_shape[0]) * H;
  if (idx >= total) return;
  const uint row = idx / H;
  const uint col = idx - row * H;
  const float lim = limit_buf[0];
  const size_t r_base = size_t(row) * size_t(2u * H);
  float g = metal::min(float(gate_up[r_base + col]), lim);
  float u = metal::clamp(float(gate_up[r_base + H + col]), -lim, lim);
  float sg = g / (1.0f + metal::exp(-g));
  out[idx] = T(sg * u);
"""


@lru_cache(maxsize=4)
def _clamped_swiglu_kernel(dtype_name: str):
    return mx.fast.metal_kernel(
        name=f"hy4_clamped_swiglu_{dtype_name}",
        input_names=["gate_up", "limit_buf"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_CLAMPED_SWIGLU_SRC,
        ensure_row_contiguous=True,
    )


def hy4_clamped_swiglu(gate_up: mx.array, limit: float = 10.0) -> mx.array:
    """Exact Hy4-flash routed-expert clamped SwiGLU on fused [..., 2*H] gate_up tensor."""
    lead = gate_up.shape[:-1]
    H = int(gate_up.shape[-1]) // 2
    if (
        gate_up.size > 0
        and gate_up.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        rows = int(gate_up.size) // (2 * H)
        dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[gate_up.dtype]
        lkey = float(limit)
        lim_arr = _SWIGLU_LIM_CACHE.get(lkey)
        if lim_arr is None:
            lim_arr = mx.array([lkey], dtype=mx.float32)
            if len(_SWIGLU_LIM_CACHE) < 16:
                _SWIGLU_LIM_CACHE[lkey] = lim_arr
        out = _clamped_swiglu_kernel(dn)(
            inputs=[gate_up.reshape(rows, 2 * H), lim_arr],
            template=[("T", gate_up.dtype)],
            grid=(((rows * H + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, H)],
            output_dtypes=[gate_up.dtype],
        )[0]
        return out.reshape(*lead, H)
    g = mx.minimum(gate_up[..., :H].astype(mx.float32), limit)
    u = mx.clip(gate_up[..., H:].astype(mx.float32), -limit, limit)
    return (nn.silu(g) * u).astype(gate_up.dtype)


# ---------------------------------------------------------------------------
# 2b. Fused Unclamped Split SwiGLU & Fused Sigmoid-Mul (eliminates ~183 dispatches/step!)
# ---------------------------------------------------------------------------
_SWIGLU_SPLIT_SRC = r"""
  const uint idx = thread_position_in_grid.x;
  const uint H = uint(gate_up_shape[1]) >> 1;
  const uint total = uint(gate_up_shape[0]) * H;
  if (idx >= total) return;
  const uint row = idx / H;
  const uint col = idx - row * H;
  const size_t r_base = size_t(row) * size_t(2u * H);
  float g = float(gate_up[r_base + col]);
  float u = float(gate_up[r_base + H + col]);
  out[idx] = T((g / (1.0f + metal::exp(-g))) * u);
"""

_SIGMOID_MUL_SRC = r"""
  const uint i4 = thread_position_in_grid.x;
  const uint N4 = uint(a_shape[0]) >> 2;
  if (i4 >= N4) return;
  const uint base = i4 << 2;
  float4 av = float4(*(const device vec<T, 4>*)(a + base));
  float4 gv = float4(*(const device vec<T, 4>*)(gate + base));
  float4 sv = 1.0f / (1.0f + metal::exp(-gv));
  *(device vec<T, 4>*)(out + base) = vec<T, 4>(av * sv);
"""


@lru_cache(maxsize=4)
def _swiglu_split_kernel(dn: str):
    return mx.fast.metal_kernel(
        name=f"hy4_swiglu_split_{dn}",
        input_names=["gate_up"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SWIGLU_SPLIT_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _sigmoid_mul_kernel(dn: str):
    return mx.fast.metal_kernel(
        name=f"hy4_sigmoid_mul_{dn}",
        input_names=["a", "gate"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SIGMOID_MUL_SRC,
        ensure_row_contiguous=True,
    )


def hy4_swiglu_split(gate_up: mx.array) -> mx.array:
    """Single-dispatch unclamped SwiGLU on packed [..., 2*H] gate_up."""
    lead = gate_up.shape[:-1]
    H = int(gate_up.shape[-1]) // 2
    if (
        gate_up.size > 0
        and gate_up.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        rows = int(gate_up.size) // (2 * H)
        dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[gate_up.dtype]
        out = _swiglu_split_kernel(dn)(
            inputs=[gate_up.reshape(rows, 2 * H)],
            template=[("T", gate_up.dtype)],
            grid=(((rows * H + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, H)],
            output_dtypes=[gate_up.dtype],
        )[0]
        return out.reshape(*lead, H)
    return nn.silu(gate_up[..., :H]) * gate_up[..., H:]


def hy4_sigmoid_mul(a: mx.array, gate: mx.array) -> mx.array:
    """Single-dispatch a * sigmoid(gate) with vec4 coalesced loads."""
    if (
        a.size > 0
        and a.size % 4 == 0
        and a.dtype == gate.dtype
        and a.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        n = int(a.size)
        dn = {mx.bfloat16: "bf16", mx.float16: "f16", mx.float32: "f32"}[a.dtype]
        out = _sigmoid_mul_kernel(dn)(
            inputs=[a.reshape(n), gate.reshape(n)],
            template=[("T", a.dtype)],
            grid=((((n // 4) + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[a.dtype],
        )[0]
        return out.reshape(a.shape)
    return a * mx.sigmoid(gate)


# ---------------------------------------------------------------------------
# 3. Zero-Barrier 1-Simdgroup Fused Hy4-flash MoE Router Top-16
#    Fuses sigmoid(logits) + bias + top-16 + renorm * scale with 0 barriers
#    and compile-time unrolled register masking (0 Dead-End #21 spills!).
# ---------------------------------------------------------------------------
_HY4_ROUTER_TOPK_SRC = r"""
  // 1 simdgroup (32 threads) per token row; 4 rows per 128-thread TG; 16 experts/lane = 512 experts!
  // ZERO threadgroup barriers, fused sigmoid, compile-time unrolled register masking!
  const uint sg   = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row  = threadgroup_position_in_grid.x * 4u + sg;
  if (row >= uint(logits_shape[0])) return;

  const device float* lg = logits + size_t(row) * 512u;
  float r_sc[16];
  float k_sc[16];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; ++i) {
    const uint e = lane + i * 32u;
    const float s = 1.0f / (1.0f + metal::exp(-lg[e]));
    r_sc[i] = s;
    k_sc[i] = s + bias[e];
  }

  uint  picked_i[TOPK];
  float picked_r[TOPK];
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < uint(TOPK); ++k) {
    float bv = -INFINITY;
    uint  be = 0u;
    float br = 0.0f;
    int   bi = -1;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
      if (k_sc[i] > bv) {
        bv = k_sc[i];
        be = lane + i * 32u;
        br = r_sc[i];
        bi = int(i);
      }
    }
    const float gmax = simd_max(bv);
    const uint  win_e = simd_min((bv == gmax) ? be : 0xFFFFFFFFu);
    const uint  win_lane = win_e & 31u;
    const float win_r = simd_sum((lane == win_lane) ? br : 0.0f);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
      if (lane == win_lane && int(i) == bi) {
        k_sc[i] = -INFINITY;
      }
    }
    picked_i[k] = win_e;
    picked_r[k] = win_r;
  }

  if (lane == 0u) {
    float denom = 1e-20f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < uint(TOPK); ++k) denom += picked_r[k];
    const float sc = scale_buf[0];
    const float inv_d = NORM ? (sc / denom) : sc;
    device uint*  oi = out_ids + size_t(row) * uint(TOPK);
    device float* ow = out_w   + size_t(row) * uint(TOPK);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < uint(TOPK); ++k) {
      oi[k] = picked_i[k];
      ow[k] = picked_r[k] * inv_d;
    }
  }
"""


@lru_cache(maxsize=8)
def _hy4_router_topk_kernel(top_k: int, norm: bool):
    return mx.fast.metal_kernel(
        name=f"hy4_router_topk1sg_k{top_k}_n{int(norm)}",
        input_names=["logits", "bias", "scale_buf"],
        output_names=["out_ids", "out_w"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_HY4_ROUTER_TOPK_SRC,
        ensure_row_contiguous=True,
    )


def hy4_router_topk(
    x: mx.array,
    gate_weight: mx.array,
    bias: mx.array,
    *,
    top_k: int = 16,
    routed_scaling_factor: float = 3.998,
    norm_topk_prob: bool = True,
) -> Tuple[mx.array, mx.array]:
    """Exact Hy4-flash FP32 sigmoid router + bias top-K + pre-bias renorm * routed_scaling_factor."""
    lead = x.shape[:-1]
    K = int(x.shape[-1])
    E = int(gate_weight.shape[0])
    x_raw = x.reshape(-1, K)
    T = int(x_raw.shape[0])
    logits = None
    if (
        1 <= T <= 16
        and gate_weight.dtype == mx.bfloat16
        and K % 8 == 0
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        from vmlx_engine.metal.nemotron_bf16_router import nemotron_bf16_logits

        x_bf = x_raw if x_raw.dtype == mx.bfloat16 else x_raw.astype(mx.bfloat16)
        logits = nemotron_bf16_logits(x_bf, gate_weight, max_rows=16)
    if logits is None:
        if T > 16 and gate_weight.dtype == mx.bfloat16:
            x_bf = x_raw if x_raw.dtype == mx.bfloat16 else x_raw.astype(mx.bfloat16)
            logits = (x_bf @ gate_weight.T).astype(mx.float32)
        else:
            x2 = x_raw.astype(mx.float32)
            logits = x2 @ gate_weight.astype(mx.float32).T
    if (
        E == 512
        and 1 <= top_k <= 32
        and 1 <= T <= 65535
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        skey = float(routed_scaling_factor)
        sc_arr = _ROUTER_SCALE_CACHE.get(skey)
        if sc_arr is None:
            sc_arr = mx.array([skey], dtype=mx.float32)
            if len(_ROUTER_SCALE_CACHE) < 16:
                _ROUTER_SCALE_CACHE[skey] = sc_arr
        n_tg = (T + 3) // 4
        ids, w = _hy4_router_topk_kernel(int(top_k), bool(norm_topk_prob))(
            inputs=[
                logits if logits.dtype == mx.float32 else logits.astype(mx.float32),
                bias if bias.dtype == mx.float32 else bias.astype(mx.float32),
                sc_arr,
            ],
            template=[("TOPK", int(top_k)), ("NORM", bool(norm_topk_prob))],
            grid=(n_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, int(top_k)), (T, int(top_k))],
            output_dtypes=[mx.uint32, mx.float32],
        )
        return ids.reshape(*lead, int(top_k)), w.reshape(*lead, int(top_k))
    scores = mx.sigmoid(logits)
    ids = mx.argpartition(-(scores + bias.astype(mx.float32)), kth=top_k - 1, axis=-1)[..., :top_k]
    w = mx.take_along_axis(scores, ids, axis=-1)
    if norm_topk_prob:
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
    w = w * float(routed_scaling_factor)
    return ids.astype(mx.uint32).reshape(*lead, int(top_k)), w.reshape(*lead, int(top_k))


# ---------------------------------------------------------------------------
# 4. Native MXFP4 / BF16 Routed SwitchGLU for Hy4-flash LatentMoE
#    Latent width 1536 -> 2*1536 gate_up -> clamped SwiGLU(10.0) -> 1536 down
# ---------------------------------------------------------------------------
class HyV4MXFP4SwitchGLU(nn.Module):
    """Native MXFP4 (bits=4, group_size=32, UE8M0) fused routed SwitchGLU for Hy4-flash."""

    SORT_THRESHOLD = 64

    def __init__(
        self,
        num_experts: int,
        latent_dim: int,
        intermediate_dim: int,
        *,
        swiglu_limit: float = 10.0,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.latent_dim = int(latent_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.swiglu_limit = float(swiglu_limit)
        self.gu_weight = mx.zeros((num_experts, 2 * intermediate_dim, latent_dim // 8), dtype=mx.uint32)
        self.gu_scales = mx.zeros((num_experts, 2 * intermediate_dim, latent_dim // 32), dtype=mx.uint8)
        self.down_weight = mx.zeros((num_experts, latent_dim, intermediate_dim // 8), dtype=mx.uint32)
        self.down_scales = mx.zeros((num_experts, latent_dim, intermediate_dim // 32), dtype=mx.uint8)
        self.freeze()

    def __call__(self, x: mx.array, indices: mx.array, route_weights: mx.array) -> mx.array:
        dtype = x.dtype
        lead = x.shape[:-1]
        K_in = int(x.shape[-1])
        top_k = int(indices.shape[-1])
        T = int(x.size) // K_in

        x2 = x.reshape(T, K_in)
        idx_2d = indices.reshape(T, top_k).astype(mx.uint32)
        rw_2d = route_weights.reshape(T, top_k).astype(mx.float32)

        # Sorting expert assignments enables MLX's native hardware mxfp4 batched gather_qmm
        # (measured -1.20 ms at R=6 and -2.38 ms at R=10 across 41 layers on M5 Ultra).
        if T * top_k >= self.SORT_THRESHOLD:
            from vmlx_engine.jangh import kernels as jh_kernels

            order = mx.argsort(idx_2d.reshape(-1))
            inv_order = jh_kernels.invert_permutation(order)
            tok_idx = order // top_k
            sorted_exp = idx_2d.reshape(-1)[order]
            x_sorted = x2[tok_idx][:, None, :]
            gu = mx.gather_qmm(
                x_sorted,
                self.gu_weight,
                scales=self.gu_scales,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=True,
            )[:, 0, :]
            act = hy4_clamped_swiglu(gu, self.swiglu_limit)
            down = mx.gather_qmm(
                act[:, None, :],
                self.down_weight,
                scales=self.down_scales,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=True,
            )[:, 0, :]
            fused_out = jh_kernels.weighted_unsort(down, inv_order, rw_2d, dtype)
            if fused_out is not None:
                return fused_out.reshape(*lead, K_in)
            down = down[inv_order].reshape(T, top_k, K_in)
        else:
            x_exp = x2[:, None, None, :]
            gu = mx.gather_qmm(
                x_exp,
                self.gu_weight,
                scales=self.gu_scales,
                rhs_indices=idx_2d,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=False,
            )[:, :, 0, :]
            act = hy4_clamped_swiglu(gu, self.swiglu_limit)
            down = mx.gather_qmm(
                act[:, :, None, :],
                self.down_weight,
                scales=self.down_scales,
                rhs_indices=idx_2d,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=False,
            )[:, :, 0, :]

        out = mx.sum(down.astype(mx.float32) * rw_2d[..., None], axis=1).astype(dtype)
        return out.reshape(*lead, K_in)


class HyV4DenseSwitchGLU(nn.Module):
    """BF16 / FP8-repacked SwitchGLU for Hy4-flash (`tencent/Hy4-flash` / `-FP8` / unit tests)."""

    def __init__(
        self,
        num_experts: int,
        latent_dim: int,
        intermediate_dim: int,
        *,
        swiglu_limit: float = 10.0,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.latent_dim = int(latent_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.swiglu_limit = float(swiglu_limit)
        self.gu_weight = mx.zeros((num_experts, 2 * intermediate_dim, latent_dim), dtype=mx.bfloat16)
        self.down_weight = mx.zeros((num_experts, latent_dim, intermediate_dim), dtype=mx.bfloat16)

    def __call__(self, x: mx.array, indices: mx.array, route_weights: mx.array) -> mx.array:
        dtype = x.dtype
        lead = x.shape[:-1]
        K_in = int(x.shape[-1])
        top_k = int(indices.shape[-1])
        T = int(x.size) // K_in

        x2 = x.reshape(T, K_in)
        idx_2d = indices.reshape(T, top_k).astype(mx.uint32)
        rw_2d = route_weights.reshape(T, top_k).astype(mx.float32)

        gu = mx.gather_mm(
            x2[:, None, None, :],
            self.gu_weight.swapaxes(-1, -2),
            rhs_indices=idx_2d,
        )[:, :, 0, :]
        act = hy4_clamped_swiglu(gu, self.swiglu_limit)
        down = mx.gather_mm(
            act[:, :, None, :],
            self.down_weight.swapaxes(-1, -2),
            rhs_indices=idx_2d,
        )[:, :, 0, :]
        out = mx.sum(down.astype(mx.float32) * rw_2d[..., None], axis=1).astype(dtype)
        return out.reshape(*lead, K_in)
