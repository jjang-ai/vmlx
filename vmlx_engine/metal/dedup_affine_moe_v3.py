# SPDX-License-Identifier: Apache-2.0
"""Direct-indexed deduplicated 4-bit affine MoE kernels (M1-M5 pure Metal 3).

Provides two zero-sort / low-dispatch affine Q4 MoE paths that run across all
Apple Silicon GPUs (M1-M5) with native float16/bfloat16 activations and
independent float16/bfloat16 scales & biases (zero FP32 metadata promotion):

1. ``direct_moe_dedup_slots`` / ``direct_moe_dedup_reduced`` (``2 <= rows``,
   ``n_tok <= 256``, ``E <= 512``, ``K % 512 == 0``, ``GS in {64, 128}``):
   - Single-TG zero-atomic TG-SRAM counting sort + ``simd_prefix_exclusive_sum``
     + 1-tile-per-active-expert planner (eliminates ``argsort`` / ``invert`` /
     ``take(x)`` / ``scatter_unsort`` and hot-expert weight re-reads).
   - 8-SG/TG (256-thread) 2-col/SG ``uint2`` 64-bit fused ``gate + up + SwiGLU``
     kernel reading original L1-hot ``X[slot / ROUTES]`` directly and writing
     ``act[slot, col]`` in original ``(row, route)`` order.
   - 8-SG/TG (256-thread) 4-col/SG ``uint2`` 64-bit ``down`` kernel with
     register-hoisted ``K == 512`` weights and ``vec<T, 4>`` coalesced stores
     writing ``out[slot, col]`` in original ``(row, route)`` order so callers
     can fuse weighted reduction and shared-expert sigmoid gate addition into
     a single final dispatch.

2. ``q4_fast_decode_reduced`` (``rows in {1, 2}``, ``K % 512 == 0``,
   ``GS in {64, 128}``):
   - Vectorized ``uint2`` 64-bit + ``vec<T, 4>`` fused ``gate + up + SwiGLU``
     (2 cols/SG) and fused weighted ``down`` reduction (4 cols/SG) with strict
     bit-exact row independence (``R=1 == R=2``).
"""

from __future__ import annotations

import functools
import os
from typing import Any

import mlx.core as mx


_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_DIRECT_PLAN_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n_tok = uint(inds_shape[0]);

    threadgroup ushort tg_cnt[E_MAX];
    threadgroup ushort tg_off[E_MAX];
    threadgroup ushort tg_tbase[E_MAX];
    threadgroup ushort tg_rank[256];
    threadgroup uint sg_cnt_tot[8];
    threadgroup uint sg_tile_tot[8];
    threadgroup uint pass_tot[2];

    for (uint e = tid; e < uint(E_MAX); e += 256u) {
      tg_cnt[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      for (uint i = 0u; i < n_tok; ++i) {
        const uint e = uint(inds[i]);
        const ushort r = tg_cnt[e];
        tg_cnt[e] = r + 1u;
        tg_rank[i] = r;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint running_cnt = 0u;
    uint running_tiles = 0u;
    for (uint base = 0u; base < uint(E_MAX); base += 256u) {
      const uint e = base + tid;
      const uint c = uint(tg_cnt[e]);
      const uint nt = (c > 0u) ? 1u : 0u;

      const uint c_exc = simd_prefix_exclusive_sum(c);
      const uint t_exc = simd_prefix_exclusive_sum(nt);
      if (lane == 31u) {
        sg_cnt_tot[sg] = c_exc + c;
        sg_tile_tot[sg] = t_exc + nt;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg == 0u) {
        const uint sc = (lane < 8u) ? sg_cnt_tot[lane] : 0u;
        const uint st = (lane < 8u) ? sg_tile_tot[lane] : 0u;
        const uint sc_exc = simd_prefix_exclusive_sum(sc);
        const uint st_exc = simd_prefix_exclusive_sum(st);
        if (lane < 8u) {
          sg_cnt_tot[lane] = sc_exc;
          sg_tile_tot[lane] = st_exc;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint off_e = running_cnt + sg_cnt_tot[sg] + c_exc;
      const uint tbase_e = running_tiles + sg_tile_tot[sg] + t_exc;
      tg_off[e] = ushort(off_e);
      tg_tbase[e] = ushort(tbase_e);
      if (tid == 255u) {
        pass_tot[0] = off_e + c;
        pass_tot[1] = tbase_e + nt;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      running_cnt = pass_tot[0];
      running_tiles = pass_tot[1];
    }

    if (tid == 0u) {
      tile_total[0] = running_tiles;
    }
    if (tid < n_tok) {
      const uint e = uint(inds[tid]);
      sorted_slots[uint(tg_off[e]) + uint(tg_rank[tid])] = tid;
    }
    for (uint e = tid; e < uint(E_MAX); e += 256u) {
      const uint c = uint(tg_cnt[e]);
      if (c > 0u) {
        const uint tb = uint(tg_tbase[e]);
        tile_expert[tb] = e;
        tile_start[tb] = uint(tg_off[e]);
        tile_count[tb] = c;
      }
    }
"""

_DEDUP_PAIR_SWIGLU_Q4_V3_SRC = r"""
    const uint tile = threadgroup_position_in_grid.y;
    if (tile >= tile_total[0]) return;
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const int col0 = int(threadgroup_position_in_grid.x) * 16 + int(sg) * 2;
    if (col0 >= N) return;
    const uint e = tile_expert[tile];
    const int r0 = int(tile_start[tile]);
    const int cnt = int(tile_count[tile]);

    constexpr int K_PACKED_2 = K / 16;
    constexpr int KSG = K / GS;
    constexpr int K_STEPS = K / 512;
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gw);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(uw);
    const size_t e_wbase = ((size_t)e * N + (size_t)col0) * K_PACKED_2;
    const size_t e_sbase = ((size_t)e * N + (size_t)col0) * KSG;

    if (cnt == 1) {
      const uint slot0 = sorted_slots[r0];
      const uint row0 = slot0 / uint(ROUTES);
      float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      const device vec<T, 4>* xp_base = reinterpret_cast<const device vec<T, 4>*>(X + (size_t)row0 * K);
      for (int ks = 0; ks < K_STEPS; ++ks) {
        const int w2_idx = ks * 32 + int(lane);
        const int g_idx = (w2_idx * 16) / GS;
        const float4 a0 = float4(xp_base[w2_idx * 4 + 0]);
        const float4 a1 = float4(xp_base[w2_idx * 4 + 1]);
        const float4 a2 = float4(xp_base[w2_idx * 4 + 2]);
        const float4 a3 = float4(xp_base[w2_idx * 4 + 3]);
        const float xsum = ((a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w))
                         + ((a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w));

        const size_t w0 = e_wbase + (size_t)w2_idx;
        const size_t s0 = e_sbase + (size_t)g_idx;
        {
          const uint2 gww = gw2[w0];
          const float d0 = fma(float((gww.x >> 0u) & 15u), a0.x, fma(float((gww.x >> 4u) & 15u), a0.y,
                           fma(float((gww.x >> 8u) & 15u), a0.z, fma(float((gww.x >> 12u) & 15u), a0.w,
                           fma(float((gww.x >> 16u) & 15u), a1.x, fma(float((gww.x >> 20u) & 15u), a1.y,
                           fma(float((gww.x >> 24u) & 15u), a1.z, float((gww.x >> 28u) & 15u) * a1.w)))))));
          const float d1 = fma(float((gww.y >> 0u) & 15u), a2.x, fma(float((gww.y >> 4u) & 15u), a2.y,
                           fma(float((gww.y >> 8u) & 15u), a2.z, fma(float((gww.y >> 12u) & 15u), a2.w,
                           fma(float((gww.y >> 16u) & 15u), a3.x, fma(float((gww.y >> 20u) & 15u), a3.y,
                           fma(float((gww.y >> 24u) & 15u), a3.z, float((gww.y >> 28u) & 15u) * a3.w)))))));
          g0 = fma(float(gs[s0]), d0 + d1, fma(float(gb[s0]), xsum, g0));
          const uint2 uww = uw2[w0];
          const float e0 = fma(float((uww.x >> 0u) & 15u), a0.x, fma(float((uww.x >> 4u) & 15u), a0.y,
                           fma(float((uww.x >> 8u) & 15u), a0.z, fma(float((uww.x >> 12u) & 15u), a0.w,
                           fma(float((uww.x >> 16u) & 15u), a1.x, fma(float((uww.x >> 20u) & 15u), a1.y,
                           fma(float((uww.x >> 24u) & 15u), a1.z, float((uww.x >> 28u) & 15u) * a1.w)))))));
          const float e1 = fma(float((uww.y >> 0u) & 15u), a2.x, fma(float((uww.y >> 4u) & 15u), a2.y,
                           fma(float((uww.y >> 8u) & 15u), a2.z, fma(float((uww.y >> 12u) & 15u), a2.w,
                           fma(float((uww.y >> 16u) & 15u), a3.x, fma(float((uww.y >> 20u) & 15u), a3.y,
                           fma(float((uww.y >> 24u) & 15u), a3.z, float((uww.y >> 28u) & 15u) * a3.w)))))));
          u0 = fma(float(us[s0]), e0 + e1, fma(float(ub[s0]), xsum, u0));
        }
        {
          const size_t w1 = w0 + K_PACKED_2;
          const size_t s1 = s0 + KSG;
          const uint2 gww = gw2[w1];
          const float d0 = fma(float((gww.x >> 0u) & 15u), a0.x, fma(float((gww.x >> 4u) & 15u), a0.y,
                           fma(float((gww.x >> 8u) & 15u), a0.z, fma(float((gww.x >> 12u) & 15u), a0.w,
                           fma(float((gww.x >> 16u) & 15u), a1.x, fma(float((gww.x >> 20u) & 15u), a1.y,
                           fma(float((gww.x >> 24u) & 15u), a1.z, float((gww.x >> 28u) & 15u) * a1.w)))))));
          const float d1 = fma(float((gww.y >> 0u) & 15u), a2.x, fma(float((gww.y >> 4u) & 15u), a2.y,
                           fma(float((gww.y >> 8u) & 15u), a2.z, fma(float((gww.y >> 12u) & 15u), a2.w,
                           fma(float((gww.y >> 16u) & 15u), a3.x, fma(float((gww.y >> 20u) & 15u), a3.y,
                           fma(float((gww.y >> 24u) & 15u), a3.z, float((gww.y >> 28u) & 15u) * a3.w)))))));
          g1 = fma(float(gs[s1]), d0 + d1, fma(float(gb[s1]), xsum, g1));
          const uint2 uww = uw2[w1];
          const float e0 = fma(float((uww.x >> 0u) & 15u), a0.x, fma(float((uww.x >> 4u) & 15u), a0.y,
                           fma(float((uww.x >> 8u) & 15u), a0.z, fma(float((uww.x >> 12u) & 15u), a0.w,
                           fma(float((uww.x >> 16u) & 15u), a1.x, fma(float((uww.x >> 20u) & 15u), a1.y,
                           fma(float((uww.x >> 24u) & 15u), a1.z, float((uww.x >> 28u) & 15u) * a1.w)))))));
          const float e1 = fma(float((uww.y >> 0u) & 15u), a2.x, fma(float((uww.y >> 4u) & 15u), a2.y,
                           fma(float((uww.y >> 8u) & 15u), a2.z, fma(float((uww.y >> 12u) & 15u), a2.w,
                           fma(float((uww.y >> 16u) & 15u), a3.x, fma(float((uww.y >> 20u) & 15u), a3.y,
                           fma(float((uww.y >> 24u) & 15u), a3.z, float((uww.y >> 28u) & 15u) * a3.w)))))));
          u1 = fma(float(us[s1]), e0 + e1, fma(float(ub[s1]), xsum, u1));
        }
      }
      g0 = simd_sum(g0); u0 = simd_sum(u0);
      g1 = simd_sum(g1); u1 = simd_sum(u1);
      if (lane == 0u) {
        if (CLAMP) {
          const float L = lim[0];
          g0 = metal::min(g0, L); u0 = metal::clamp(u0, -L, L);
          g1 = metal::min(g1, L); u1 = metal::clamp(u1, -L, L);
        }
        const size_t ob = (size_t)slot0 * N + (size_t)col0;
        act[ob] = T((g0 / (1.0f + metal::fast::exp(-g0))) * u0);
        act[ob + 1] = T((g1 / (1.0f + metal::fast::exp(-g1))) * u1);
      }
      return;
    }

    if (cnt == 2) {
      const uint slot0 = sorted_slots[r0];
      const uint slot1 = sorted_slots[r0 + 1];
      const uint rows2[2] = {slot0 / uint(ROUTES), slot1 / uint(ROUTES)};
      float g_acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
      float u_acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
      for (int ks = 0; ks < K_STEPS; ++ks) {
        const int w2_idx = ks * 32 + int(lane);
        const int k_base = w2_idx * 16;
        const int g_idx = k_base / GS;
        float4 xa[2], xb[2], xc[2], xd[2];
        float xsum[2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
          const device vec<T, 4>* xp = reinterpret_cast<const device vec<T, 4>*>(X + (size_t)rows2[r] * K + (size_t)k_base);
          xa[r] = float4(xp[0]); xb[r] = float4(xp[1]); xc[r] = float4(xp[2]); xd[r] = float4(xp[3]);
          xsum[r] = ((xa[r].x + xa[r].y + xa[r].z + xa[r].w) + (xb[r].x + xb[r].y + xb[r].z + xb[r].w))
                  + ((xc[r].x + xc[r].y + xc[r].z + xc[r].w) + (xd[r].x + xd[r].y + xd[r].z + xd[r].w));
        }
        #pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
          const size_t w_off = e_wbase + (size_t)c * K_PACKED_2 + (size_t)w2_idx;
          const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
          const uint2 gww = gw2[w_off];
          const float gsv = float(gs[s_off]), gbv = float(gb[s_off]);
          const float gx0 = float((gww.x >> 0u) & 15u), gx1 = float((gww.x >> 4u) & 15u);
          const float gx2 = float((gww.x >> 8u) & 15u), gx3 = float((gww.x >> 12u) & 15u);
          const float gx4 = float((gww.x >> 16u) & 15u), gx5 = float((gww.x >> 20u) & 15u);
          const float gx6 = float((gww.x >> 24u) & 15u), gx7 = float((gww.x >> 28u) & 15u);
          const float gy0 = float((gww.y >> 0u) & 15u), gy1 = float((gww.y >> 4u) & 15u);
          const float gy2 = float((gww.y >> 8u) & 15u), gy3 = float((gww.y >> 12u) & 15u);
          const float gy4 = float((gww.y >> 16u) & 15u), gy5 = float((gww.y >> 20u) & 15u);
          const float gy6 = float((gww.y >> 24u) & 15u), gy7 = float((gww.y >> 28u) & 15u);
          #pragma clang loop unroll(full)
          for (int r = 0; r < 2; ++r) {
            const float d0 = fma(gx0, xa[r].x, fma(gx1, xa[r].y, fma(gx2, xa[r].z, fma(gx3, xa[r].w,
                             fma(gx4, xb[r].x, fma(gx5, xb[r].y, fma(gx6, xb[r].z, gx7 * xb[r].w)))))));
            const float d1 = fma(gy0, xc[r].x, fma(gy1, xc[r].y, fma(gy2, xc[r].z, fma(gy3, xc[r].w,
                             fma(gy4, xd[r].x, fma(gy5, xd[r].y, fma(gy6, xd[r].z, gy7 * xd[r].w)))))));
            g_acc[c][r] = fma(gsv, d0 + d1, fma(gbv, xsum[r], g_acc[c][r]));
          }
          const uint2 uww = uw2[w_off];
          const float usv = float(us[s_off]), ubv = float(ub[s_off]);
          const float ux0 = float((uww.x >> 0u) & 15u), ux1 = float((uww.x >> 4u) & 15u);
          const float ux2 = float((uww.x >> 8u) & 15u), ux3 = float((uww.x >> 12u) & 15u);
          const float ux4 = float((uww.x >> 16u) & 15u), ux5 = float((uww.x >> 20u) & 15u);
          const float ux6 = float((uww.x >> 24u) & 15u), ux7 = float((uww.x >> 28u) & 15u);
          const float uy0 = float((uww.y >> 0u) & 15u), uy1 = float((uww.y >> 4u) & 15u);
          const float uy2 = float((uww.y >> 8u) & 15u), uy3 = float((uww.y >> 12u) & 15u);
          const float uy4 = float((uww.y >> 16u) & 15u), uy5 = float((uww.y >> 20u) & 15u);
          const float uy6 = float((uww.y >> 24u) & 15u), uy7 = float((uww.y >> 28u) & 15u);
          #pragma clang loop unroll(full)
          for (int r = 0; r < 2; ++r) {
            const float d0 = fma(ux0, xa[r].x, fma(ux1, xa[r].y, fma(ux2, xa[r].z, fma(ux3, xa[r].w,
                             fma(ux4, xb[r].x, fma(ux5, xb[r].y, fma(ux6, xb[r].z, ux7 * xb[r].w)))))));
            const float d1 = fma(uy0, xc[r].x, fma(uy1, xc[r].y, fma(uy2, xc[r].z, fma(uy3, xc[r].w,
                             fma(uy4, xd[r].x, fma(uy5, xd[r].y, fma(uy6, xd[r].z, uy7 * xd[r].w)))))));
            u_acc[c][r] = fma(usv, d0 + d1, fma(ubv, xsum[r], u_acc[c][r]));
          }
        }
      }
      const uint slots2[2] = {slot0, slot1};
      #pragma clang loop unroll(full)
      for (int c = 0; c < 2; ++c) {
        const int col = col0 + c;
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
          float gv = simd_sum(g_acc[c][r]);
          float uv = simd_sum(u_acc[c][r]);
          if (lane == 0u) {
            if (CLAMP) {
              const float L = lim[0];
              gv = metal::min(gv, L);
              uv = metal::clamp(uv, -L, L);
            }
            act[(size_t)slots2[r] * N + (size_t)col] =
                T((gv / (1.0f + metal::fast::exp(-gv))) * uv);
          }
        }
      }
      return;
    }

    // cnt >= 3: loop over 4-slot batches; expert weights stay L1-resident across chunks.
    for (int base = 0; base < cnt; base += 4) {
      const int rem = min(4, cnt - base);
      float g_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      float u_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      const uint s0 = sorted_slots[r0 + base];
      const uint s1 = (rem > 1) ? sorted_slots[r0 + base + 1] : s0;
      const uint s2 = (rem > 2) ? sorted_slots[r0 + base + 2] : s1;
      const uint s3 = (rem > 3) ? sorted_slots[r0 + base + 3] : s2;
      const uint slots4[4] = {s0, s1, s2, s3};
      const uint rows4[4] = {
        s0 / uint(ROUTES), s1 / uint(ROUTES), s2 / uint(ROUTES), s3 / uint(ROUTES)
      };

      for (int ks = 0; ks < K_STEPS; ++ks) {
        const int w2_idx = ks * 32 + int(lane);
        const int k_base = w2_idx * 16;
        const int g_idx = k_base / GS;

        uint2 gw_c[2], uw_c[2];
        float gs_c[2], gb_c[2], us_c[2], ub_c[2];
        #pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
          const size_t w_off = e_wbase + (size_t)c * K_PACKED_2 + (size_t)w2_idx;
          const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
          gw_c[c] = gw2[w_off]; uw_c[c] = uw2[w_off];
          gs_c[c] = float(gs[s_off]); gb_c[c] = float(gb[s_off]);
          us_c[c] = float(us[s_off]); ub_c[c] = float(ub[s_off]);
        }

        #pragma clang loop unroll(full)
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
          float4 fx0[4], fx1[4];
          float xsum[4];
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            const device vec<T, 4>* xp = reinterpret_cast<const device vec<T, 4>*>(
                X + (size_t)rows4[r] * K + (size_t)(k_base + half_idx * 8));
            fx0[r] = float4(xp[0]); fx1[r] = float4(xp[1]);
            xsum[r] = (fx0[r].x + fx0[r].y + fx0[r].z + fx0[r].w)
                    + (fx1[r].x + fx1[r].y + fx1[r].z + fx1[r].w);
          }
          #pragma clang loop unroll(full)
          for (int c = 0; c < 2; ++c) {
            const uint32_t gww = (half_idx == 0) ? gw_c[c].x : gw_c[c].y;
            const float gw0 = float((gww >>  0u) & 15u), gw1 = float((gww >>  4u) & 15u);
            const float gw2_ = float((gww >>  8u) & 15u), gw3 = float((gww >> 12u) & 15u);
            const float gw4 = float((gww >> 16u) & 15u), gw5 = float((gww >> 20u) & 15u);
            const float gw6 = float((gww >> 24u) & 15u), gw7 = float((gww >> 28u) & 15u);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              const float dot = fma(gw0, fx0[r].x, fma(gw1, fx0[r].y,
                                fma(gw2_, fx0[r].z, fma(gw3, fx0[r].w,
                                fma(gw4, fx1[r].x, fma(gw5, fx1[r].y,
                                fma(gw6, fx1[r].z, gw7 * fx1[r].w)))))));
              g_acc[c][r] = fma(gs_c[c], dot, fma(gb_c[c], xsum[r], g_acc[c][r]));
            }
            const uint32_t uww = (half_idx == 0) ? uw_c[c].x : uw_c[c].y;
            const float uw0 = float((uww >>  0u) & 15u), uw1 = float((uww >>  4u) & 15u);
            const float uw2_ = float((uww >>  8u) & 15u), uw3 = float((uww >> 12u) & 15u);
            const float uw4 = float((uww >> 16u) & 15u), uw5 = float((uww >> 20u) & 15u);
            const float uw6 = float((uww >> 24u) & 15u), uw7 = float((uww >> 28u) & 15u);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              const float dot = fma(uw0, fx0[r].x, fma(uw1, fx0[r].y,
                                fma(uw2_, fx0[r].z, fma(uw3, fx0[r].w,
                                fma(uw4, fx1[r].x, fma(uw5, fx1[r].y,
                                fma(uw6, fx1[r].z, uw7 * fx1[r].w)))))));
              u_acc[c][r] = fma(us_c[c], dot, fma(ub_c[c], xsum[r], u_acc[c][r]));
            }
          }
        }
      }

      #pragma clang loop unroll(full)
      for (int c = 0; c < 2; ++c) {
        const int col = col0 + c;
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          if (r < rem) {
            float gv = simd_sum(g_acc[c][r]);
            float uv = simd_sum(u_acc[c][r]);
            if (lane == 0u) {
              if (CLAMP) {
                const float L = lim[0];
                gv = metal::min(gv, L);
                uv = metal::clamp(uv, -L, L);
              }
              act[(size_t)slots4[r] * N + (size_t)col] =
                  T((gv / (1.0f + metal::fast::exp(-gv))) * uv);
            }
          }
        }
      }
    }
"""

_DEDUP_DOWN_Q4_V3_SRC = r"""
    const uint tile = threadgroup_position_in_grid.y;
    if (tile >= tile_total[0]) return;
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const int col0 = int(threadgroup_position_in_grid.x) * 32 + int(sg) * 4;
    if (col0 >= N) return;
    const uint e = tile_expert[tile];
    const int r0 = int(tile_start[tile]);
    const int cnt = int(tile_count[tile]);

    constexpr int K_PACKED_2 = K / 16;
    constexpr int KSG = K / GS;
    constexpr int K_STEPS = K / 512;
    const device uint2* dw2 = reinterpret_cast<const device uint2*>(dw);
    const size_t e_wbase = ((size_t)e * N + (size_t)col0) * K_PACKED_2;
    const size_t e_sbase = ((size_t)e * N + (size_t)col0) * KSG;

    if (cnt == 1) {
      const uint slot0 = sorted_slots[r0];
      float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const device vec<T, 4>* xp_base = reinterpret_cast<const device vec<T, 4>*>(act + (size_t)slot0 * K);
      for (int ks = 0; ks < K_STEPS; ++ks) {
        const int w2_idx = ks * 32 + int(lane);
        const int g_idx = (w2_idx * 16) / GS;
        const float4 a0 = float4(xp_base[w2_idx * 4 + 0]);
        const float4 a1 = float4(xp_base[w2_idx * 4 + 1]);
        const float4 a2 = float4(xp_base[w2_idx * 4 + 2]);
        const float4 a3 = float4(xp_base[w2_idx * 4 + 3]);
        const float xsum = ((a0.x + a0.y + a0.z + a0.w) + (a1.x + a1.y + a1.z + a1.w))
                         + ((a2.x + a2.y + a2.z + a2.w) + (a3.x + a3.y + a3.z + a3.w));

        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const size_t w_off = e_wbase + (size_t)c * K_PACKED_2 + (size_t)w2_idx;
          const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
          const uint2 dww = dw2[w_off];
          const float d0 = fma(float((dww.x >> 0u) & 15u), a0.x, fma(float((dww.x >> 4u) & 15u), a0.y,
                           fma(float((dww.x >> 8u) & 15u), a0.z, fma(float((dww.x >> 12u) & 15u), a0.w,
                           fma(float((dww.x >> 16u) & 15u), a1.x, fma(float((dww.x >> 20u) & 15u), a1.y,
                           fma(float((dww.x >> 24u) & 15u), a1.z, float((dww.x >> 28u) & 15u) * a1.w)))))));
          const float d1 = fma(float((dww.y >> 0u) & 15u), a2.x, fma(float((dww.y >> 4u) & 15u), a2.y,
                           fma(float((dww.y >> 8u) & 15u), a2.z, fma(float((dww.y >> 12u) & 15u), a2.w,
                           fma(float((dww.y >> 16u) & 15u), a3.x, fma(float((dww.y >> 20u) & 15u), a3.y,
                           fma(float((dww.y >> 24u) & 15u), a3.z, float((dww.y >> 28u) & 15u) * a3.w)))))));
          vals[c] = fma(float(ds[s_off]), d0 + d1, fma(float(db[s_off]), xsum, vals[c]));
        }
      }
      #pragma clang loop unroll(full)
      for (int c = 0; c < 4; ++c) vals[c] = simd_sum(vals[c]);
      if (lane == 0u) {
        reinterpret_cast<device vec<T, 4>*>(out + (size_t)slot0 * N + (size_t)col0)[0] =
            vec<T, 4>(T(vals[0]), T(vals[1]), T(vals[2]), T(vals[3]));
      }
      return;
    }

    if (cnt == 2) {
      const uint slot0 = sorted_slots[r0];
      const uint slot1 = sorted_slots[r0 + 1];
      const uint slots2[2] = {slot0, slot1};
      float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      for (int ks = 0; ks < K_STEPS; ++ks) {
        const int w2_idx = ks * 32 + int(lane);
        const int k_base = w2_idx * 16;
        const int g_idx = k_base / GS;
        float4 xa[2], xb[2], xc[2], xd[2];
        float xsum[2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
          const device vec<T, 4>* xp = reinterpret_cast<const device vec<T, 4>*>(act + (size_t)slots2[r] * K + (size_t)k_base);
          xa[r] = float4(xp[0]); xb[r] = float4(xp[1]); xc[r] = float4(xp[2]); xd[r] = float4(xp[3]);
          xsum[r] = ((xa[r].x + xa[r].y + xa[r].z + xa[r].w) + (xb[r].x + xb[r].y + xb[r].z + xb[r].w))
                  + ((xc[r].x + xc[r].y + xc[r].z + xc[r].w) + (xd[r].x + xd[r].y + xd[r].z + xd[r].w));
        }
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const size_t w_off = e_wbase + (size_t)c * K_PACKED_2 + (size_t)w2_idx;
          const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
          const uint2 dww = dw2[w_off];
          const float dsv = float(ds[s_off]), dbv = float(db[s_off]);
          const float dx0 = float((dww.x >> 0u) & 15u), dx1 = float((dww.x >> 4u) & 15u);
          const float dx2 = float((dww.x >> 8u) & 15u), dx3 = float((dww.x >> 12u) & 15u);
          const float dx4 = float((dww.x >> 16u) & 15u), dx5 = float((dww.x >> 20u) & 15u);
          const float dx6 = float((dww.x >> 24u) & 15u), dx7 = float((dww.x >> 28u) & 15u);
          const float dy0 = float((dww.y >> 0u) & 15u), dy1 = float((dww.y >> 4u) & 15u);
          const float dy2 = float((dww.y >> 8u) & 15u), dy3 = float((dww.y >> 12u) & 15u);
          const float dy4 = float((dww.y >> 16u) & 15u), dy5 = float((dww.y >> 20u) & 15u);
          const float dy6 = float((dww.y >> 24u) & 15u), dy7 = float((dww.y >> 28u) & 15u);
          #pragma clang loop unroll(full)
          for (int r = 0; r < 2; ++r) {
            const float d0 = fma(dx0, xa[r].x, fma(dx1, xa[r].y, fma(dx2, xa[r].z, fma(dx3, xa[r].w,
                             fma(dx4, xb[r].x, fma(dx5, xb[r].y, fma(dx6, xb[r].z, dx7 * xb[r].w)))))));
            const float d1 = fma(dy0, xc[r].x, fma(dy1, xc[r].y, fma(dy2, xc[r].z, fma(dy3, xc[r].w,
                             fma(dy4, xd[r].x, fma(dy5, xd[r].y, fma(dy6, xd[r].z, dy7 * xd[r].w)))))));
            acc[c][r] = fma(dsv, d0 + d1, fma(dbv, xsum[r], acc[c][r]));
          }
        }
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < 2; ++r) {
        const float v0 = simd_sum(acc[0][r]), v1 = simd_sum(acc[1][r]);
        const float v2 = simd_sum(acc[2][r]), v3 = simd_sum(acc[3][r]);
        if (lane == 0u) {
          reinterpret_cast<device vec<T, 4>*>(out + (size_t)slots2[r] * N + (size_t)col0)[0] =
              vec<T, 4>(T(v0), T(v1), T(v2), T(v3));
        }
      }
      return;
    }

    // cnt >= 3 with K_STEPS == 1 (K == 512): hoist all 4 weight columns into registers ONCE!
    if (K_STEPS == 1) {
      const int w2_idx = int(lane);
      const int g_idx = (w2_idx * 16) / GS;
      uint2 dw_c[4];
      float ds_c[4], db_c[4];
      #pragma clang loop unroll(full)
      for (int c = 0; c < 4; ++c) {
        const size_t w_off = e_wbase + (size_t)c * K_PACKED_2 + (size_t)w2_idx;
        const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
        dw_c[c] = dw2[w_off];
        ds_c[c] = float(ds[s_off]);
        db_c[c] = float(db[s_off]);
      }
      for (int base = 0; base < cnt; base += 4) {
        const int rem = min(4, cnt - base);
        const uint s0 = sorted_slots[r0 + base];
        const uint s1 = (rem > 1) ? sorted_slots[r0 + base + 1] : s0;
        const uint s2 = (rem > 2) ? sorted_slots[r0 + base + 2] : s1;
        const uint s3 = (rem > 3) ? sorted_slots[r0 + base + 3] : s2;
        const uint slots4[4] = {s0, s1, s2, s3};
        float acc[4][4];
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) acc[c][r] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
          float4 fx0[4], fx1[4];
          float xsum[4];
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            const device vec<T, 4>* xp = reinterpret_cast<const device vec<T, 4>*>(
                act + (size_t)slots4[r] * K + (size_t)(w2_idx * 16 + half_idx * 8));
            fx0[r] = float4(xp[0]); fx1[r] = float4(xp[1]);
            xsum[r] = (fx0[r].x + fx0[r].y + fx0[r].z + fx0[r].w)
                    + (fx1[r].x + fx1[r].y + fx1[r].z + fx1[r].w);
          }
          #pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            const uint32_t dww = (half_idx == 0) ? dw_c[c].x : dw_c[c].y;
            const float dw0 = float((dww >>  0u) & 15u), dw1 = float((dww >>  4u) & 15u);
            const float dw2_ = float((dww >>  8u) & 15u), dw3 = float((dww >> 12u) & 15u);
            const float dw4 = float((dww >> 16u) & 15u), dw5 = float((dww >> 20u) & 15u);
            const float dw6 = float((dww >> 24u) & 15u), dw7 = float((dww >> 28u) & 15u);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              const float dot = fma(dw0, fx0[r].x, fma(dw1, fx0[r].y,
                                fma(dw2_, fx0[r].z, fma(dw3, fx0[r].w,
                                fma(dw4, fx1[r].x, fma(dw5, fx1[r].y,
                                fma(dw6, fx1[r].z, dw7 * fx1[r].w)))))));
              acc[c][r] = fma(ds_c[c], dot, fma(db_c[c], xsum[r], acc[c][r]));
            }
          }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          if (r < rem) {
            const float v0 = simd_sum(acc[0][r]), v1 = simd_sum(acc[1][r]);
            const float v2 = simd_sum(acc[2][r]), v3 = simd_sum(acc[3][r]);
            if (lane == 0u) {
              reinterpret_cast<device vec<T, 4>*>(out + (size_t)slots4[r] * N + (size_t)col0)[0] =
                  vec<T, 4>(T(v0), T(v1), T(v2), T(v3));
            }
          }
        }
      }
      return;
    }

    // cnt >= 3 with K_STEPS > 1: loop 4-slot batches; weights stay L1-resident across chunks.
    for (int base = 0; base < cnt; base += 4) {
      const int rem = min(4, cnt - base);
      float acc[4][4];
      #pragma clang loop unroll(full)
      for (int c = 0; c < 4; ++c) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) acc[c][r] = 0.0f;
      }
      const uint s0 = sorted_slots[r0 + base];
      const uint s1 = (rem > 1) ? sorted_slots[r0 + base + 1] : s0;
      const uint s2 = (rem > 2) ? sorted_slots[r0 + base + 2] : s1;
      const uint s3 = (rem > 3) ? sorted_slots[r0 + base + 3] : s2;
      const uint slots4[4] = {s0, s1, s2, s3};

      for (int ks = 0; ks < K_STEPS; ++ks) {
        const int w2_idx = ks * 32 + int(lane);
        const int k_base = w2_idx * 16;
        const int g_idx = k_base / GS;

        uint2 dw_c[4];
        float ds_c[4], db_c[4];
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
          const size_t w_off = e_wbase + (size_t)c * K_PACKED_2 + (size_t)w2_idx;
          const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
          dw_c[c] = dw2[w_off];
          ds_c[c] = float(ds[s_off]);
          db_c[c] = float(db[s_off]);
        }

        #pragma clang loop unroll(full)
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
          float4 fx0[4], fx1[4];
          float xsum[4];
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) {
            const device vec<T, 4>* xp = reinterpret_cast<const device vec<T, 4>*>(
                act + (size_t)slots4[r] * K + (size_t)(k_base + half_idx * 8));
            fx0[r] = float4(xp[0]); fx1[r] = float4(xp[1]);
            xsum[r] = (fx0[r].x + fx0[r].y + fx0[r].z + fx0[r].w)
                    + (fx1[r].x + fx1[r].y + fx1[r].z + fx1[r].w);
          }
          #pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            const uint32_t dww = (half_idx == 0) ? dw_c[c].x : dw_c[c].y;
            const float dw0 = float((dww >>  0u) & 15u), dw1 = float((dww >>  4u) & 15u);
            const float dw2_ = float((dww >>  8u) & 15u), dw3 = float((dww >> 12u) & 15u);
            const float dw4 = float((dww >> 16u) & 15u), dw5 = float((dww >> 20u) & 15u);
            const float dw6 = float((dww >> 24u) & 15u), dw7 = float((dww >> 28u) & 15u);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
              const float dot = fma(dw0, fx0[r].x, fma(dw1, fx0[r].y,
                                fma(dw2_, fx0[r].z, fma(dw3, fx0[r].w,
                                fma(dw4, fx1[r].x, fma(dw5, fx1[r].y,
                                fma(dw6, fx1[r].z, dw7 * fx1[r].w)))))));
              acc[c][r] = fma(ds_c[c], dot, fma(db_c[c], xsum[r], acc[c][r]));
            }
          }
        }
      }

      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        if (r < rem) {
          const float v0 = simd_sum(acc[0][r]), v1 = simd_sum(acc[1][r]);
          const float v2 = simd_sum(acc[2][r]), v3 = simd_sum(acc[3][r]);
          if (lane == 0u) {
            reinterpret_cast<device vec<T, 4>*>(out + (size_t)slots4[r] * N + (size_t)col0)[0] =
                vec<T, 4>(T(v0), T(v1), T(v2), T(v3));
          }
        }
      }
    }
"""

_DIRECT_WEIGHTED_SUM_SRC = r"""
    const uint d = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint rows = uint(scores_shape[0]);
    const uint routes = uint(scores_shape[1]);
    const uint D = uint(down_slots_shape[2]);
    if (d >= D || row >= rows) return;
    const size_t rbase = (size_t)row * (size_t)routes;
    float acc = 0.0f;
    for (uint k = 0u; k < routes; ++k) {
      acc = fma(float(down_slots[(rbase + k) * (size_t)D + (size_t)d]), float(scores[rbase + k]), acc);
    }
    out[(size_t)row * (size_t)D + (size_t)d] = static_cast<OutT>(acc);
"""

_PAIR_Q4_FAST_V2_SRC = r"""
    const uint route_row = threadgroup_position_in_grid.y;
    const uint row = route_row / uint(ROUTES);
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const uint col0 = threadgroup_position_in_grid.x * 8u + uint(sg) * 2u;
    if (col0 >= uint(EXPERT_DIM)) return;

    const uint e = uint(inds[route_row]);
    constexpr uint K_PACKED_2 = uint(INPUT_DIM) / 16u;
    constexpr uint KSG = uint(INPUT_DIM) / uint(GROUP_SIZE);
    constexpr uint K_STEPS = uint(INPUT_DIM) / 512u;
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gw);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(uw);
    const size_t e_wbase = (size_t(e) * uint(EXPERT_DIM) + size_t(col0)) * K_PACKED_2;
    const size_t e_sbase = (size_t(e) * uint(EXPERT_DIM) + size_t(col0)) * KSG;
    const device vec<T, 4>* xp_base = reinterpret_cast<const device vec<T, 4>*>(x + size_t(row) * uint(INPUT_DIM));

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint ks = 0u; ks < K_STEPS; ++ks) {
      const uint w2_idx = ks * 32u + uint(lane);
      const uint g_idx = (w2_idx * 16u) / uint(GROUP_SIZE);
      const vec<T, 4> a0 = xp_base[w2_idx * 4u + 0u];
      const vec<T, 4> a1 = xp_base[w2_idx * 4u + 1u];
      const vec<T, 4> a2 = xp_base[w2_idx * 4u + 2u];
      const vec<T, 4> a3 = xp_base[w2_idx * 4u + 3u];
      const float x0 = float(a0.x), x1 = float(a0.y), x2 = float(a0.z), x3 = float(a0.w);
      const float x4 = float(a1.x), x5 = float(a1.y), x6 = float(a1.z), x7 = float(a1.w);
      const float x8 = float(a2.x), x9 = float(a2.y), x10 = float(a2.z), x11 = float(a2.w);
      const float x12 = float(a3.x), x13 = float(a3.y), x14 = float(a3.z), x15 = float(a3.w);
      const float xsum = ((x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7))
                       + ((x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15));

      const size_t w0 = e_wbase + size_t(w2_idx);
      const size_t s0 = e_sbase + size_t(g_idx);
      {
        const uint2 gww = gw2[w0];
        const float d0 = fma(float((gww.x >> 0u) & 15u), x0, fma(float((gww.x >> 4u) & 15u), x1,
                         fma(float((gww.x >> 8u) & 15u), x2, fma(float((gww.x >> 12u) & 15u), x3,
                         fma(float((gww.x >> 16u) & 15u), x4, fma(float((gww.x >> 20u) & 15u), x5,
                         fma(float((gww.x >> 24u) & 15u), x6, float((gww.x >> 28u) & 15u) * x7)))))));
        const float d1 = fma(float((gww.y >> 0u) & 15u), x8, fma(float((gww.y >> 4u) & 15u), x9,
                         fma(float((gww.y >> 8u) & 15u), x10, fma(float((gww.y >> 12u) & 15u), x11,
                         fma(float((gww.y >> 16u) & 15u), x12, fma(float((gww.y >> 20u) & 15u), x13,
                         fma(float((gww.y >> 24u) & 15u), x14, float((gww.y >> 28u) & 15u) * x15)))))));
        g0 = fma(float(gs[s0]), d0 + d1, fma(float(gb[s0]), xsum, g0));
        const uint2 uww = uw2[w0];
        const float e0 = fma(float((uww.x >> 0u) & 15u), x0, fma(float((uww.x >> 4u) & 15u), x1,
                         fma(float((uww.x >> 8u) & 15u), x2, fma(float((uww.x >> 12u) & 15u), x3,
                         fma(float((uww.x >> 16u) & 15u), x4, fma(float((uww.x >> 20u) & 15u), x5,
                         fma(float((uww.x >> 24u) & 15u), x6, float((uww.x >> 28u) & 15u) * x7)))))));
        const float e1 = fma(float((uww.y >> 0u) & 15u), x8, fma(float((uww.y >> 4u) & 15u), x9,
                         fma(float((uww.y >> 8u) & 15u), x10, fma(float((uww.y >> 12u) & 15u), x11,
                         fma(float((uww.y >> 16u) & 15u), x12, fma(float((uww.y >> 20u) & 15u), x13,
                         fma(float((uww.y >> 24u) & 15u), x14, float((uww.y >> 28u) & 15u) * x15)))))));
        u0 = fma(float(us[s0]), e0 + e1, fma(float(ub[s0]), xsum, u0));
      }
      if (col0 + 1u < uint(EXPERT_DIM)) {
        const size_t w1 = w0 + K_PACKED_2;
        const size_t s1 = s0 + KSG;
        const uint2 gww = gw2[w1];
        const float d0 = fma(float((gww.x >> 0u) & 15u), x0, fma(float((gww.x >> 4u) & 15u), x1,
                         fma(float((gww.x >> 8u) & 15u), x2, fma(float((gww.x >> 12u) & 15u), x3,
                         fma(float((gww.x >> 16u) & 15u), x4, fma(float((gww.x >> 20u) & 15u), x5,
                         fma(float((gww.x >> 24u) & 15u), x6, float((gww.x >> 28u) & 15u) * x7)))))));
        const float d1 = fma(float((gww.y >> 0u) & 15u), x8, fma(float((gww.y >> 4u) & 15u), x9,
                         fma(float((gww.y >> 8u) & 15u), x10, fma(float((gww.y >> 12u) & 15u), x11,
                         fma(float((gww.y >> 16u) & 15u), x12, fma(float((gww.y >> 20u) & 15u), x13,
                         fma(float((gww.y >> 24u) & 15u), x14, float((gww.y >> 28u) & 15u) * x15)))))));
        g1 = fma(float(gs[s1]), d0 + d1, fma(float(gb[s1]), xsum, g1));
        const uint2 uww = uw2[w1];
        const float e0 = fma(float((uww.x >> 0u) & 15u), x0, fma(float((uww.x >> 4u) & 15u), x1,
                         fma(float((uww.x >> 8u) & 15u), x2, fma(float((uww.x >> 12u) & 15u), x3,
                         fma(float((uww.x >> 16u) & 15u), x4, fma(float((uww.x >> 20u) & 15u), x5,
                         fma(float((uww.x >> 24u) & 15u), x6, float((uww.x >> 28u) & 15u) * x7)))))));
        const float e1 = fma(float((uww.y >> 0u) & 15u), x8, fma(float((uww.y >> 4u) & 15u), x9,
                         fma(float((uww.y >> 8u) & 15u), x10, fma(float((uww.y >> 12u) & 15u), x11,
                         fma(float((uww.y >> 16u) & 15u), x12, fma(float((uww.y >> 20u) & 15u), x13,
                         fma(float((uww.y >> 24u) & 15u), x14, float((uww.y >> 28u) & 15u) * x15)))))));
        u1 = fma(float(us[s1]), e0 + e1, fma(float(ub[s1]), xsum, u1));
      }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
      float gv0 = float(T(g0)), uv0 = float(T(u0));
      float gv1 = float(T(g1)), uv1 = float(T(u1));
      if (CLAMP) {
        const float L = float(lim[0]);
        gv0 = metal::min(gv0, L); uv0 = metal::clamp(uv0, -L, L);
        gv1 = metal::min(gv1, L); uv1 = metal::clamp(uv1, -L, L);
      }
      const size_t ob = size_t(route_row) * uint(EXPERT_DIM) + size_t(col0);
      act[ob] = T((gv0 / (1.0f + metal::fast::exp(-gv0))) * uv0);
      if (col0 + 1u < uint(EXPERT_DIM)) {
        act[ob + 1u] = T((gv1 / (1.0f + metal::fast::exp(-gv1))) * uv1);
      }
    }
"""

_DOWN_Q4_FAST_V2_SRC = r"""
    const uint row = threadgroup_position_in_grid.y;
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const uint col0 = threadgroup_position_in_grid.x * 16u + uint(sg) * 4u;
    if (col0 >= uint(INPUT_DIM)) return;

    constexpr uint K_PACKED_2 = uint(EXPERT_DIM) / 16u;
    constexpr uint KSG = uint(EXPERT_DIM) / uint(GROUP_SIZE);
    constexpr uint K_STEPS = uint(EXPERT_DIM) / 512u;
    const device uint2* dw2 = reinterpret_cast<const device uint2*>(dw);
    float weighted[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < uint(ROUTES); ++k) {
      const uint e = uint(inds[row * uint(ROUTES) + k]);
      const float sc_r = float(scores[row * uint(ROUTES) + k]);
      const size_t e_wbase = (size_t(e) * uint(INPUT_DIM) + size_t(col0)) * K_PACKED_2;
      const size_t e_sbase = (size_t(e) * uint(INPUT_DIM) + size_t(col0)) * KSG;
      const device vec<T, 4>* ap_base = reinterpret_cast<const device vec<T, 4>*>(
          act + (size_t(row) * uint(ROUTES) + k) * uint(EXPERT_DIM));

      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint ks = 0u; ks < K_STEPS; ++ks) {
        const uint w2_idx = ks * 32u + uint(lane);
        const uint g_idx = (w2_idx * 16u) / uint(GROUP_SIZE);
        const vec<T, 4> a0 = ap_base[w2_idx * 4u + 0u];
        const vec<T, 4> a1 = ap_base[w2_idx * 4u + 1u];
        const vec<T, 4> a2 = ap_base[w2_idx * 4u + 2u];
        const vec<T, 4> a3 = ap_base[w2_idx * 4u + 3u];
        const float x0 = float(a0.x), x1 = float(a0.y), x2 = float(a0.z), x3 = float(a0.w);
        const float x4 = float(a1.x), x5 = float(a1.y), x6 = float(a1.z), x7 = float(a1.w);
        const float x8 = float(a2.x), x9 = float(a2.y), x10 = float(a2.z), x11 = float(a2.w);
        const float x12 = float(a3.x), x13 = float(a3.y), x14 = float(a3.z), x15 = float(a3.w);
        const float xsum = ((x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7))
                         + ((x8 + x9 + x10 + x11) + (x12 + x13 + x14 + x15));

        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
          if (col0 + c < uint(INPUT_DIM)) {
            const size_t w_off = e_wbase + size_t(c) * K_PACKED_2 + size_t(w2_idx);
            const size_t s_off = e_sbase + size_t(c) * KSG + size_t(g_idx);
            const uint2 dww = dw2[w_off];
            const float d0 = fma(float((dww.x >> 0u) & 15u), x0, fma(float((dww.x >> 4u) & 15u), x1,
                             fma(float((dww.x >> 8u) & 15u), x2, fma(float((dww.x >> 12u) & 15u), x3,
                             fma(float((dww.x >> 16u) & 15u), x4, fma(float((dww.x >> 20u) & 15u), x5,
                             fma(float((dww.x >> 24u) & 15u), x6, float((dww.x >> 28u) & 15u) * x7)))))));
            const float d1 = fma(float((dww.y >> 0u) & 15u), x8, fma(float((dww.y >> 4u) & 15u), x9,
                             fma(float((dww.y >> 8u) & 15u), x10, fma(float((dww.y >> 12u) & 15u), x11,
                             fma(float((dww.y >> 16u) & 15u), x12, fma(float((dww.y >> 20u) & 15u), x13,
                             fma(float((dww.y >> 24u) & 15u), x14, float((dww.y >> 28u) & 15u) * x15)))))));
            acc[c] = fma(float(ds[s_off]), d0 + d1, fma(float(db[s_off]), xsum, acc[c]));
          }
        }
      }
      #pragma clang loop unroll(full)
      for (uint c = 0u; c < 4u; ++c) {
        weighted[c] = fma(sc_r, simd_sum(acc[c]), weighted[c]);
      }
    }
    if (lane == 0u) {
      const size_t ob = size_t(row) * uint(INPUT_DIM) + size_t(col0);
      if (col0 + 0u < uint(INPUT_DIM)) out[ob + 0u] = T(weighted[0]);
      if (col0 + 1u < uint(INPUT_DIM)) out[ob + 1u] = T(weighted[1]);
      if (col0 + 2u < uint(INPUT_DIM)) out[ob + 2u] = T(weighted[2]);
      if (col0 + 3u < uint(INPUT_DIM)) out[ob + 3u] = T(weighted[3]);
    }
"""


_HAS_METAL: bool | None = None


def _gpu_ready() -> bool:
    global _HAS_METAL
    if _HAS_METAL is None:
        _HAS_METAL = bool(mx.metal.is_available())
    return _HAS_METAL and mx.default_device() == mx.gpu


def direct_dedup_enabled() -> bool:
    return os.environ.get("VMLX_DEDUP_AFFINE_MOE_DIRECT", "1").strip().lower() not in {
        "", "0", "false", "no", "off",
    }


def q4_fast_decode_enabled() -> bool:
    return os.environ.get("VMLX_Q4_FAST_MOE_DECODE", "1").strip().lower() not in {
        "", "0", "false", "no", "off",
    }


@functools.lru_cache(maxsize=1)
def _direct_plan_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_dedup_moe_direct_plan_r4",
        input_names=["inds"],
        output_names=["tile_expert", "tile_start", "tile_count", "tile_total", "sorted_slots"],
        header=_HEADER,
        source=_DIRECT_PLAN_SRC,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _dedup_pair_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_dedup_moe_pair_swiglu_q4_v3",
        input_names=[
            "X", "gw", "gs", "gb", "uw", "us", "ub",
            "tile_expert", "tile_start", "tile_count", "tile_total", "sorted_slots", "lim",
        ],
        output_names=["act"],
        header=_HEADER,
        source=_DEDUP_PAIR_SWIGLU_Q4_V3_SRC,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _dedup_down_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_dedup_moe_down_q4_v3",
        input_names=[
            "act", "dw", "ds", "db",
            "tile_expert", "tile_start", "tile_count", "tile_total", "sorted_slots",
        ],
        output_names=["out"],
        header=_HEADER,
        source=_DEDUP_DOWN_Q4_V3_SRC,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _direct_weighted_sum_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_switchglu_direct_weighted_sum",
        input_names=["down_slots", "scores"],
        output_names=["out"],
        header=_HEADER,
        source=_DIRECT_WEIGHTED_SUM_SRC,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _pair_q4_fast_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_q4_pair_swiglu_fast_v2",
        input_names=["x", "gw", "gs", "gb", "uw", "us", "ub", "inds", "lim"],
        output_names=["act"],
        header=_HEADER,
        source=_PAIR_Q4_FAST_V2_SRC,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _down_q4_fast_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_q4_weighted_down_fast_v2",
        input_names=["act", "dw", "ds", "db", "inds", "scores"],
        output_names=["out"],
        header=_HEADER,
        source=_DOWN_Q4_FAST_V2_SRC,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=8)
def _lim_buf(val: float) -> mx.array:
    return mx.array([float(val)], dtype=mx.float32)


def _swiglu_spec(switch: Any) -> tuple[bool, float | None]:
    """Return ``(ok, swiglu_limit)`` if ``switch.activation`` is SwiGLU."""
    act = getattr(switch, "activation", None)
    if act is None:
        return False, None
    cls_name = type(act).__name__
    if cls_name != "SwiGLU":
        return False, None
    lim = getattr(act, "swiglu_limit", None)
    if lim is None:
        return True, None
    lim_f = float(lim)
    return (True, lim_f) if lim_f >= 0.0 else (False, None)


def _q4_projections_ok(switch: Any) -> tuple[Any, Any, Any, int, int, int] | None:
    """Validate Q4 affine SwitchGLU projections and return ``(gate, up, down, input_dim, expert_dim, num_experts)``."""
    gate = getattr(switch, "gate_proj", None)
    up = getattr(switch, "up_proj", None)
    down = getattr(switch, "down_proj", None)
    if gate is None or up is None or down is None:
        return None
    for p in (gate, up, down):
        if p.__class__.__name__ != "QuantizedSwitchLinear":
            return None
        if getattr(p, "mode", "affine") != "affine" or "bias" in p:
            return None
        if int(getattr(p, "bits", -1)) != 4:
            return None
        if int(getattr(p, "group_size", -1)) not in (64, 128):
            return None
        if p.weight.dtype != mx.uint32 or p.weight.ndim != 3:
            return None
        if p.biases is None or p.scales.dtype not in (mx.float16, mx.bfloat16) or p.biases.dtype != p.scales.dtype:
            return None
    if int(gate.group_size) != int(up.group_size):
        return None
    if gate.scales.dtype != up.scales.dtype or gate.scales.dtype != down.scales.dtype:
        return None
    input_dim = int(gate.input_dims)
    expert_dim = int(gate.output_dims)
    num_experts = int(gate.weight.shape[0])
    if (
        int(up.input_dims) != input_dim
        or int(up.output_dims) != expert_dim
        or int(down.input_dims) != expert_dim
        or int(down.output_dims) != input_dim
    ):
        return None
    if input_dim % 512 != 0 or expert_dim % 512 != 0:
        return None
    if num_experts <= 0 or num_experts > 512:
        return None
    return gate, up, down, input_dim, expert_dim, num_experts


def direct_moe_dedup_slots(
    switch: Any,
    x: mx.array,
    indices: mx.array,
) -> mx.array | None:
    """Direct zero-sort deduplicated Q4 MoE returning ``[rows, routes, input_dim]`` in original order.

    Eligible for ``2 <= rows``, ``2 <= n_tok <= 256``, ``E <= 512``,
    ``input_dim % 512 == 0``, ``expert_dim % 512 == 0``, ``bits == 4``,
    ``group_size in {64, 128}``, ``x.dtype in {float16, bfloat16}``.
    """
    if not direct_dedup_enabled() or not _gpu_ready():
        return None
    if getattr(switch, "training", False):
        return None
    if x.dtype not in (mx.float16, mx.bfloat16) or indices.dtype not in (mx.uint32, mx.int32):
        return None
    act_ok, lim = _swiglu_spec(switch)
    if not act_ok:
        return None
    projs = _q4_projections_ok(switch)
    if projs is None:
        return None
    gate, up, down, input_dim, expert_dim, num_experts = projs
    if int(x.shape[-1]) != input_dim:
        return None
    routes = int(indices.shape[-1])
    rows = int(x.size) // input_dim
    n_tok = int(indices.size)
    if rows < 2 or routes <= 0 or n_tok != rows * routes or n_tok < 2 or n_tok > 256:
        return None

    x2 = x.reshape(rows, input_dim)
    inds_flat = indices.reshape(n_tok)
    e_max = 256 if num_experts <= 256 else 512
    t_expert, t_start, t_count, t_total, s_slots = _direct_plan_kernel()(
        inputs=[inds_flat],
        template=[("E_MAX", e_max)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tok,), (n_tok,), (n_tok,), (1,), (n_tok,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )

    lim_arr = _lim_buf(0.0 if lim is None else lim)
    grid_y = min(n_tok, num_experts)
    pair_grid_x = ((expert_dim + 15) // 16) * 256
    act = _dedup_pair_kernel()(
        inputs=[
            x2, gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            t_expert, t_start, t_count, t_total, s_slots, lim_arr,
        ],
        template=[
            ("T", x.dtype),
            ("K", input_dim),
            ("N", expert_dim),
            ("GS", int(gate.group_size)),
            ("ROUTES", routes),
            ("CLAMP", 1 if lim is not None else 0),
        ],
        grid=(pair_grid_x, grid_y, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tok, expert_dim)],
        output_dtypes=[x.dtype],
    )[0]

    down_grid_x = ((input_dim + 31) // 32) * 256
    down_slots = _dedup_down_kernel()(
        inputs=[
            act, down.weight, down.scales, down.biases,
            t_expert, t_start, t_count, t_total, s_slots,
        ],
        template=[
            ("T", x.dtype),
            ("K", expert_dim),
            ("N", input_dim),
            ("GS", int(down.group_size)),
        ],
        grid=(down_grid_x, grid_y, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tok, input_dim)],
        output_dtypes=[x.dtype],
    )[0]
    return down_slots.reshape(rows, routes, input_dim)


def direct_weighted_sum(
    down_slots: mx.array,
    scores: mx.array,
    output_shape: tuple[int, ...],
) -> mx.array:
    """Reduce ``[rows, routes, D]`` direct slots by ``scores`` into ``output_shape``."""
    rows, routes, d = int(down_slots.shape[0]), int(down_slots.shape[1]), int(down_slots.shape[2])
    scores_2d = scores.reshape(rows, routes)
    tg_x = min(256, d)
    grid_x = ((d + tg_x - 1) // tg_x) * tg_x
    out = _direct_weighted_sum_kernel()(
        inputs=[down_slots, scores_2d],
        template=[("OutT", down_slots.dtype)],
        grid=(grid_x, rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(rows, d)],
        output_dtypes=[down_slots.dtype],
    )[0]
    return out.reshape(output_shape)


def direct_moe_dedup_reduced(
    switch: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array,
) -> mx.array | None:
    """Direct zero-sort deduplicated Q4 MoE + weighted reduction into ``x.shape``."""
    slots = direct_moe_dedup_slots(switch, x, indices)
    if slots is None:
        return None
    return direct_weighted_sum(slots, scores, x.shape)


def q4_fast_decode_reduced(
    switch: Any,
    x: mx.array,
    indices: mx.array,
    scores: mx.array,
    *,
    max_rows: int = 2,
) -> mx.array | None:
    """Fast vectorized Q4 MoE for 1..2 rows with bit-exact row independence."""
    if not q4_fast_decode_enabled() or not _gpu_ready():
        return None
    if getattr(switch, "training", False):
        return None
    if x.dtype not in (mx.float16, mx.bfloat16) or indices.dtype not in (mx.uint32, mx.int32):
        return None
    act_ok, lim = _swiglu_spec(switch)
    if not act_ok:
        return None
    projs = _q4_projections_ok(switch)
    if projs is None:
        return None
    gate, up, down, input_dim, expert_dim, _num_experts = projs
    if int(x.shape[-1]) != input_dim:
        return None
    routes = int(indices.shape[-1])
    rows = int(x.size) // input_dim
    if not (1 <= rows <= max_rows) or routes <= 0 or int(indices.size) != rows * routes or int(scores.size) != rows * routes:
        return None

    x2 = x.reshape(rows, input_dim)
    inds_flat = indices.reshape(rows * routes)
    scores_flat = scores.reshape(rows * routes)
    lim_arr = _lim_buf(0.0 if lim is None else lim)

    pair_grid_x = ((expert_dim + 7) // 8) * 128
    act = _pair_q4_fast_kernel()(
        inputs=[
            x2, gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            inds_flat, lim_arr,
        ],
        template=[
            ("T", x.dtype),
            ("CLAMP", 1 if lim is not None else 0),
            ("GROUP_SIZE", int(gate.group_size)),
            ("INPUT_DIM", input_dim),
            ("EXPERT_DIM", expert_dim),
            ("ROUTES", routes),
        ],
        grid=(pair_grid_x, rows * routes, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows * routes, expert_dim)],
        output_dtypes=[x.dtype],
    )[0]

    down_grid_x = ((input_dim + 15) // 16) * 128
    out = _down_q4_fast_kernel()(
        inputs=[act, down.weight, down.scales, down.biases, inds_flat, scores_flat],
        template=[
            ("T", x.dtype),
            ("GROUP_SIZE", int(down.group_size)),
            ("INPUT_DIM", input_dim),
            ("EXPERT_DIM", expert_dim),
            ("ROUTES", routes),
        ],
        grid=(down_grid_x, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, input_dim)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(x.shape)


__all__ = [
    "direct_dedup_enabled",
    "direct_moe_dedup_reduced",
    "direct_moe_dedup_slots",
    "direct_weighted_sum",
    "q4_fast_decode_enabled",
    "q4_fast_decode_reduced",
]
