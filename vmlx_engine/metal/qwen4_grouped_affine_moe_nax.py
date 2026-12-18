# SPDX-License-Identifier: Apache-2.0
"""Wave 21 Metal 4 NAX zero-TG-staging grouped affine MoE verify kernel (4-bit / 8-bit, R=2..16).

For speculative verify windows (`R = 8..16`, e.g. Qwen4-35B-A3B DFlash2), buckets active
`(token, slot)` routes by expert ID via `_direct_plan_kernel` (single 256-thread TG) and
streams 4-bit (`uint4b_format`) or 8-bit (`uint8_t`) weights directly from device memory
into M5 NAX hardware `matmul2d(16, 32, 64)` cooperative tensors with ZERO threadgroup
weight staging.

Wave 21 optimizations:
  - `need_hi = (count > 8u)`: >99% of active experts serve `<= 8` verify tokens, skipping
    the upper 8 rows of scale/bias FMA and packing BOTH `Cg` and `Cu` reductions into a
    single threadgroup barrier (1 barrier instead of 3).
  - Vectorized `vec<T, 2>` activation loads into `X_sh`/`A_sh`.
  - Supports both `float16` (`half`) and `bfloat16` (`bfloat`) activations natively.
  - Emits unreduced `down_slots[rows, routes, input_dim]` so callers can fuse weighted sum
    + shared-expert sigmoid gate addition in one final epilogue launch.

Opt-out: ``VMLX_QWEN4_GROUPED_NAX_MOE=0``.
"""
from __future__ import annotations

import functools
import logging
import os
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

_MPP_HEADER = (
    "#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
)

_T_MSL = {mx.bfloat16: "bfloat", mx.float16: "half"}


def grouped_nax_moe_enabled() -> bool:
    return os.environ.get("VMLX_QWEN4_GROUPED_NAX_MOE", "1").strip().lower() not in {
        "", "0", "false", "no", "off",
    }


def _nax_ready() -> bool:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    from ..chip_caps import has_nax

    return bool(has_nax())


@functools.lru_cache(maxsize=32)
def _nax_pair_kernel(
    t_msl: str,
    bits: int,
    group_size: int,
    input_dim: int,
    expert_dim: int,
    routes: int,
    clamp: bool,
):
    elem_type = "uint8_t" if bits == 8 else "uint4b_format"
    ptr_type = "uint8_t" if bits == 8 else "uchar"
    bytes_per_row = f"{input_dim}u" if bits == 8 else f"({input_dim}u / 2u)"
    scale_shift = " >> 1" if group_size == 128 else ""
    clamp_src = (
        "const float L = float(lim[0]); gv = metal::min(gv, L); uv = metal::clamp(uv, -L, L);"
        if clamp
        else ""
    )
    src = f"""
    const uint b_idx = threadgroup_position_in_grid.y;
    if (b_idx >= tile_total[0]) return;
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const uint tid = sg * 32u + lane;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr int SK = 4;
    constexpr int KG = {input_dim} / 64;
    constexpr int KSG = {input_dim} / {group_size};
    const int n0 = int(threadgroup_position_in_grid.x) * 32;
    const uint e = tile_expert[b_idx];
    const uint start = tile_start[b_idx];
    const uint count = tile_count[b_idx];
    if (count == 0u || count > 16u) return;

    threadgroup uint tok_sh[16];
    threadgroup uint flat_sh[16];
    if (tid < count) {{
      const uint fslot = sorted_slots[start + tid];
      flat_sh[tid] = fslot;
      tok_sh[tid] = fslot / {routes}u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup {t_msl} X_sh[SK][16 * 64];
    threadgroup float xs_sh[SK][16];
    for (uint m = count; m < 16u; ++m) {{
      X_sh[sg][m * 64u + lane * 2u] = {t_msl}(0.0f);
      X_sh[sg][m * 64u + lane * 2u + 1u] = {t_msl}(0.0f);
      if (lane == 0u) xs_sh[sg][m] = 0.0f;
    }}

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup {t_msl}, dextents<int32_t, 2>, tensor_inline> tA(
        X_sh[sg], dextents<int32_t, 2>(64, 16));
    const size_t w_base = ((size_t)e * {expert_dim}u + uint(n0)) * {bytes_per_row};
    tensor<device {elem_type}, dextents<int32_t, 2>, tensor_inline> tBg(
        (device {ptr_type}*)gw + w_base, dextents<int32_t, 2>({input_dim}, 32));
    tensor<device {elem_type}, dextents<int32_t, 2>, tensor_inline> tBu(
        (device {ptr_type}*)uw + w_base, dextents<int32_t, 2>({input_dim}, 32));

    float Cg[16], Cu[16];
    for (int i = 0; i < 16; ++i) {{ Cg[i] = 0.0f; Cu[i] = 0.0f; }}

    const bool need_hi = (count > 8u);
    const int g_begin = (sg * KG) / SK;
    const int g_end = ((sg + 1) * KG) / SK;
    for (int g = g_begin; g < g_end; ++g) {{
      for (uint m = 0u; m < count; ++m) {{
        const size_t xoff = (size_t)tok_sh[m] * {input_dim}u + uint(g) * 64u + lane * 2u;
        const vec<{t_msl}, 2> v2 = *(const device vec<{t_msl}, 2>*)(x + xoff);
        *(threadgroup vec<{t_msl}, 2>*)(X_sh[sg] + m * 64u + lane * 2u) = v2;
        const float ssum = simd_sum(float(v2.x) + float(v2.y));
        if (lane == 0u) xs_sh[sg][m] = ssum;
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float xs0 = xs_sh[sg][fm];
      const float xs1 = need_hi ? xs_sh[sg][fm + 8] : 0.0f;
      const uint sg_idx = uint(g{scale_shift});
      {{
        auto bg = tBg.slice(g * 64, 0);
        auto Pg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(bg), float>();
        op.run(tA, bg, Pg);
        for (int f = 0; f < 2; ++f) {{
          float sc[4], bi[4];
          for (int j = 0; j < 4; ++j) {{
            const size_t so = ((size_t)e * {expert_dim}u + uint(n0 + f * 16 + fn + j)) * KSG + sg_idx;
            sc[j] = float(gs[so]); bi[j] = float(gb[so]);
          }}
          for (int j = 0; j < 4; ++j) {{
            const int idx0 = f * 8 + j;
            Cg[idx0] = fma(sc[j], Pg[idx0], fma(bi[j], xs0, Cg[idx0]));
          }}
          if (need_hi) {{
            for (int j = 0; j < 4; ++j) {{
              const int idx1 = f * 8 + 4 + j;
              Cg[idx1] = fma(sc[j], Pg[idx1], fma(bi[j], xs1, Cg[idx1]));
            }}
          }}
        }}
      }}
      {{
        auto bu = tBu.slice(g * 64, 0);
        auto Pu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(bu), float>();
        op.run(tA, bu, Pu);
        for (int f = 0; f < 2; ++f) {{
          float sc[4], bi[4];
          for (int j = 0; j < 4; ++j) {{
            const size_t so = ((size_t)e * {expert_dim}u + uint(n0 + f * 16 + fn + j)) * KSG + sg_idx;
            sc[j] = float(us[so]); bi[j] = float(ub[so]);
          }}
          for (int j = 0; j < 4; ++j) {{
            const int idx0 = f * 8 + j;
            Cu[idx0] = fma(sc[j], Pu[idx0], fma(bi[j], xs0, Cu[idx0]));
          }}
          if (need_hi) {{
            for (int j = 0; j < 4; ++j) {{
              const int idx1 = f * 8 + 4 + j;
              Cu[idx1] = fma(sc[j], Pu[idx1], fma(bi[j], xs1, Cu[idx1]));
            }}
          }}
        }}
      }}
    }}

    threadgroup float part[(SK - 1) * 16 * 32];
    if (!need_hi) {{
      if (sg > 0) {{
        for (int f = 0; f < 2; ++f) {{
          for (int j = 0; j < 4; ++j) {{
            const int sl = f * 4 + j;
            part[((sg - 1) * 16 + sl) * 32 + lane] = Cg[f * 8 + j];
            part[((sg - 1) * 16 + 8 + sl) * 32 + lane] = Cu[f * 8 + j];
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {{
        for (int s2 = 1; s2 < SK; ++s2) {{
          for (int f = 0; f < 2; ++f) {{
            for (int j = 0; j < 4; ++j) {{
              const int sl = f * 4 + j;
              Cg[f * 8 + j] += part[((s2 - 1) * 16 + sl) * 32 + lane];
              Cu[f * 8 + j] += part[((s2 - 1) * 16 + 8 + sl) * 32 + lane];
            }}
          }}
        }}
        if (fm < int(count)) {{
          const size_t row_out = (size_t)flat_sh[fm] * {expert_dim}u + uint(n0);
          for (int f = 0; f < 2; ++f) {{
            for (int j = 0; j < 4; ++j) {{
              const int idx = f * 8 + j;
              float gv = float({t_msl}(Cg[idx]));
              float uv = float({t_msl}(Cu[idx]));
              {clamp_src}
              const float activated = (gv / (1.0f + metal::fast::exp(-gv))) * uv;
              act[row_out + uint(f * 16 + fn + j)] = {t_msl}(activated);
            }}
          }}
        }}
      }}
    }} else {{
      if (sg > 0) for (int i = 0; i < 16; ++i) part[((sg - 1) * 16 + i) * 32 + lane] = Cg[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) for (int s2 = 1; s2 < SK; ++s2) for (int i = 0; i < 16; ++i) Cg[i] += part[((s2 - 1) * 16 + i) * 32 + lane];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg > 0) for (int i = 0; i < 16; ++i) part[((sg - 1) * 16 + i) * 32 + lane] = Cu[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {{
        for (int s2 = 1; s2 < SK; ++s2) for (int i = 0; i < 16; ++i) Cu[i] += part[((s2 - 1) * 16 + i) * 32 + lane];
        for (int r = 0; r < 2; ++r) {{
          const int m = fm + 8 * r;
          if (m < int(count)) {{
            const size_t row_out = (size_t)flat_sh[m] * {expert_dim}u + uint(n0);
            for (int f = 0; f < 2; ++f) {{
              for (int j = 0; j < 4; ++j) {{
                const int idx = f * 8 + r * 4 + j;
                float gv = float({t_msl}(Cg[idx]));
                float uv = float({t_msl}(Cu[idx]));
                {clamp_src}
                const float activated = (gv / (1.0f + metal::fast::exp(-gv))) * uv;
                act[row_out + uint(f * 16 + fn + j)] = {t_msl}(activated);
              }}
            }}
          }}
        }}
      }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_aff_grp_nax_pair_{t_msl}_b{bits}_g{group_size}_d{input_dim}_e{expert_dim}_r{routes}_c{int(clamp)}",
        input_names=[
            "x", "gw", "gs", "gb", "uw", "us", "ub",
            "tile_expert", "tile_start", "tile_count", "tile_total", "sorted_slots", "lim",
        ],
        output_names=["act"],
        header=_MPP_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=32)
def _nax_down_kernel(
    t_msl: str,
    bits: int,
    group_size: int,
    input_dim: int,
    expert_dim: int,
):
    elem_type = "uint8_t" if bits == 8 else "uint4b_format"
    ptr_type = "uint8_t" if bits == 8 else "uchar"
    bytes_per_row = f"{expert_dim}u" if bits == 8 else f"({expert_dim}u / 2u)"
    scale_shift = " >> 1" if group_size == 128 else ""
    src = f"""
    const uint b_idx = threadgroup_position_in_grid.y;
    if (b_idx >= tile_total[0]) return;
    const ushort lane = thread_index_in_simdgroup;
    const ushort sg = simdgroup_index_in_threadgroup;
    const uint tid = sg * 32u + lane;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr int SK = 2;
    constexpr int KG = {expert_dim} / 64;
    constexpr int KSG = {expert_dim} / {group_size};
    const int n0 = int(threadgroup_position_in_grid.x) * 32;
    const uint e = tile_expert[b_idx];
    const uint start = tile_start[b_idx];
    const uint count = tile_count[b_idx];
    if (count == 0u || count > 16u) return;

    threadgroup uint flat_sh[16];
    if (tid < count) {{
      flat_sh[tid] = sorted_slots[start + tid];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup {t_msl} A_sh[SK][16 * 64];
    threadgroup float xs_sh[SK][16];
    for (uint m = count; m < 16u; ++m) {{
      A_sh[sg][m * 64u + lane * 2u] = {t_msl}(0.0f);
      A_sh[sg][m * 64u + lane * 2u + 1u] = {t_msl}(0.0f);
      if (lane == 0u) xs_sh[sg][m] = 0.0f;
    }}

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup {t_msl}, dextents<int32_t, 2>, tensor_inline> tA(
        A_sh[sg], dextents<int32_t, 2>(64, 16));
    const size_t w_base = ((size_t)e * {input_dim}u + uint(n0)) * {bytes_per_row};
    tensor<device {elem_type}, dextents<int32_t, 2>, tensor_inline> tBd(
        (device {ptr_type}*)dw + w_base, dextents<int32_t, 2>({expert_dim}, 32));

    float C[16];
    for (int i = 0; i < 16; ++i) C[i] = 0.0f;

    const bool need_hi = (count > 8u);
    const int g_begin = (sg * KG) / SK;
    const int g_end = ((sg + 1) * KG) / SK;
    for (int g = g_begin; g < g_end; ++g) {{
      for (uint m = 0u; m < count; ++m) {{
        const size_t aoff = (size_t)flat_sh[m] * {expert_dim}u + uint(g) * 64u + lane * 2u;
        const vec<{t_msl}, 2> v2 = *(const device vec<{t_msl}, 2>*)(act + aoff);
        *(threadgroup vec<{t_msl}, 2>*)(A_sh[sg] + m * 64u + lane * 2u) = v2;
        const float ssum = simd_sum(float(v2.x) + float(v2.y));
        if (lane == 0u) xs_sh[sg][m] = ssum;
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float xs0 = xs_sh[sg][fm];
      const float xs1 = need_hi ? xs_sh[sg][fm + 8] : 0.0f;
      const uint sg_idx = uint(g{scale_shift});
      auto bd = tBd.slice(g * 64, 0);
      auto P = op.template get_destination_cooperative_tensor<decltype(tA), decltype(bd), float>();
      op.run(tA, bd, P);
      for (int f = 0; f < 2; ++f) {{
        float sc[4], bi[4];
        for (int j = 0; j < 4; ++j) {{
          const size_t so = ((size_t)e * {input_dim}u + uint(n0 + f * 16 + fn + j)) * KSG + sg_idx;
          sc[j] = float(ds[so]); bi[j] = float(db[so]);
        }}
        for (int j = 0; j < 4; ++j) {{
          const int idx0 = f * 8 + j;
          C[idx0] = fma(sc[j], P[idx0], fma(bi[j], xs0, C[idx0]));
        }}
        if (need_hi) {{
          for (int j = 0; j < 4; ++j) {{
            const int idx1 = f * 8 + 4 + j;
            C[idx1] = fma(sc[j], P[idx1], fma(bi[j], xs1, C[idx1]));
          }}
        }}
      }}
    }}

    threadgroup float part[16 * 32];
    if (!need_hi) {{
      if (sg == 1) {{
        for (int f = 0; f < 2; ++f) {{
          for (int j = 0; j < 4; ++j) {{
            part[(f * 4 + j) * 32 + lane] = C[f * 8 + j];
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0 && fm < int(count)) {{
        const size_t row_out = (size_t)flat_sh[fm] * {input_dim}u + uint(n0);
        for (int f = 0; f < 2; ++f) {{
          for (int j = 0; j < 4; ++j) {{
            const float sum = C[f * 8 + j] + part[(f * 4 + j) * 32 + lane];
            out[row_out + uint(f * 16 + fn + j)] = {t_msl}(sum);
          }}
        }}
      }}
    }} else {{
      if (sg == 1) for (int i = 0; i < 16; ++i) part[i * 32 + lane] = C[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {{
        for (int i = 0; i < 16; ++i) C[i] += part[i * 32 + lane];
        for (int r = 0; r < 2; ++r) {{
          const int m = fm + 8 * r;
          if (m < int(count)) {{
            const size_t row_out = (size_t)flat_sh[m] * {input_dim}u + uint(n0);
            for (int f = 0; f < 2; ++f) {{
              for (int j = 0; j < 4; ++j) {{
                out[row_out + uint(f * 16 + fn + j)] = {t_msl}(C[f * 8 + r * 4 + j]);
              }}
            }}
          }}
        }}
      }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_aff_grp_nax_dn_{t_msl}_b{bits}_g{group_size}_d{input_dim}_e{expert_dim}",
        input_names=[
            "act", "dw", "ds", "db",
            "tile_expert", "tile_start", "tile_count", "tile_total", "sorted_slots",
        ],
        output_names=["out"],
        header=_MPP_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def grouped_nax_moe_slots(
    gate: Any,
    up: Any,
    down: Any,
    x2: mx.array,
    t_expert: mx.array,
    t_start: mx.array,
    t_count: mx.array,
    t_total: mx.array,
    s_slots: mx.array,
    *,
    rows: int,
    routes: int,
    input_dim: int,
    expert_dim: int,
    num_experts: int,
    lim: float | None = None,
    lim_arr: mx.array,
    min_rows: int = 10,
) -> mx.array | None:
    """Return `[rows, routes, input_dim]` via Wave 21 NAX zero-TG-staging grouped MoE, or None."""
    if not grouped_nax_moe_enabled() or not _nax_ready():
        return None
    if not (min_rows <= rows <= 16):
        return None
    t_msl = _T_MSL.get(x2.dtype)
    if t_msl is None:
        return None
    g_bits = int(getattr(gate, "bits", -1))
    u_bits = int(getattr(up, "bits", -1))
    d_bits = int(getattr(down, "bits", -1))
    g_gs = int(getattr(gate, "group_size", -1))
    u_gs = int(getattr(up, "group_size", -1))
    d_gs = int(getattr(down, "group_size", -1))
    if g_bits != u_bits or g_bits not in (4, 8) or d_bits not in (4, 8):
        return None
    if g_gs != u_gs or g_gs not in (64, 128) or d_gs not in (64, 128):
        return None
    if (input_dim % 256) != 0 or (expert_dim % 128) != 0 or (expert_dim % 32) != 0:
        return None
    if (input_dim // 64) < 4 or (expert_dim // 64) < 2:
        return None
    n_tok = rows * routes
    if n_tok > 256:
        return None
    grid_y = min(n_tok, num_experts)

    pair_k = _nax_pair_kernel(
        t_msl, g_bits, g_gs, input_dim, expert_dim, routes, lim is not None
    )
    act = pair_k(
        inputs=[
            x2, gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            t_expert, t_start, t_count, t_total, s_slots, lim_arr,
        ],
        grid=((expert_dim // 32) * 128, grid_y, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tok, expert_dim)],
        output_dtypes=[x2.dtype],
    )[0]

    down_k = _nax_down_kernel(t_msl, d_bits, d_gs, input_dim, expert_dim)
    down_slots = down_k(
        inputs=[
            act, down.weight, down.scales, down.biases,
            t_expert, t_start, t_count, t_total, s_slots,
        ],
        grid=((input_dim // 32) * 64, grid_y, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_tok, input_dim)],
        output_dtypes=[x2.dtype],
    )[0]
    return down_slots.reshape(rows, routes, input_dim)


__all__ = ["grouped_nax_moe_enabled", "grouped_nax_moe_slots"]
