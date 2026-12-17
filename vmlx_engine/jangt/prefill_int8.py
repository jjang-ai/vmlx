"""M5+ NAX INT8xINT8 -> INT32 JANGT expert-sorted prefill kernels (vMLX, INTERNAL).

Because JANGT routed expert inputs are blockwise Hadamard-128 rotated (``H128(x * s)``), activations are
near-Gaussian with no channel outliers. Symmetric per-row INT8 activation quantization + constant-scale
INT8 decoding of the 12-bit Gaussian trellis state (``Q = 55.0``, ``max |q| <= 125.6 < 127``) runs native
``mpp::tensor_ops::matmul2d<int8_t, int8_t, int32_t>`` with:

- fused H128 rotation + symmetric INT8 quantization (1 launch, half TG SRAM, char4 stores);
- 8-SG split gate/up (SGs 0..3 Gate, SGs 4..7 Up) with cached ``ulong2`` indirect ``src_rows`` load
  (zero ``[M, K]`` gather copy), optional shared layer-wide ``gateOutliers`` (1..4), and optional inline
  cooperative 8-SG Hadamard-32 butterfly epilogue (for mixed ``JANGT gu + JANGH dn`` layers);
- 4-SG single-projection down with direct device-memory ``tA`` (5 KB TG SRAM, zero ``Xsh`` copy) and
  TG-hoisted per-expert ``downOutliers`` (1..16).

Opt-out: ``VMLX_JANGT_PREFILL_INT8=0`` reverts to the BF16 NAX trellis prefill kernel.
Guarded by ``nax_available()`` so non-NAX GPUs (M1-M4 / ``VMLX_EMULATE_NO_NAX=1``) never call this module.
"""
from __future__ import annotations

import functools
import os

import mlx.core as mx

from vmlx_engine.jangh import kernels as JK
from vmlx_engine.jangt import moe_kernels as MK
from vmlx_engine.jangt import v2l as VL
from vmlx_engine.jangt.v2core import MASK, ORB

_OFF_VALUES = frozenset({"0", "false", "off", "no"})

# Fixed trellis quantization scale: across all 4096 12-bit states (|raw| < 2.0, isd <= 1.14),
# |(raw - mu) * isd| <= 2.283, so Q = 55.0 keeps |q| <= 125.6 <= 127 with zero saturation.
WEIGHT_QUANT_SCALE = 55.0
WEIGHT_INV_SCALE = 1.0 / 55.0

_TNAME = {mx.bfloat16: "bfloat16_t", mx.float16: "half", mx.float32: "float"}

_MPP_HEADER = """\
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""


def enabled() -> bool:
    """True when INT8 NAX JANGT prefill is enabled on this GPU."""
    if not JK.nax_available():
        return False
    raw = os.environ.get("VMLX_JANGT_PREFILL_INT8")
    if raw is None:
        return True
    return raw.strip().lower() not in _OFF_VALUES


def _tag(K) -> str:
    return str(K).replace(".", "p")


def _pad_idx(idx_sorted: mx.array) -> mx.array:
    idx = mx.contiguous(idx_sorted.astype(mx.uint32))
    n = int(idx.size)
    if n < 8:
        idx = mx.concatenate([idx, mx.broadcast_to(idx[n - 1 :], (8 - n,))])
    return idx


# ---------------------------------------------------------------------------
# 1. Fused H128 rotation + per-row symmetric INT8 quantization
# ---------------------------------------------------------------------------

def _rot_quant_source(width: int, per_row_signs: bool) -> str:
    sidx = "sidx[r]" if per_row_signs else "0u"
    return f"""
  constexpr uint K = {width}u;
  constexpr uint NBLK = K / 128u;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = sg * 32u + lane;
  const uint r = threadgroup_position_in_grid.y;
  if (r >= uint(x_shape[0])) return;

  threadgroup half rot_tg[K];
  threadgroup float sg_max[8];

  const device float* sv = s + size_t({sidx}) * K;
  const size_t row_off = size_t(r) * K;
  float local_max = 0.0f;

  for (uint blk = sg; blk < NBLK; blk += 8u) {{
    const uint base = blk * 128u + lane * 4u;
    float v[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {{
      v[i] = float(x[row_off + base + i]) * sv[base + i];
    }}
    {{ float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }}
    {{ float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }}
    for (uint d = 1u; d < 32u; d <<= 1u) {{
      bool upper = (lane & d) != 0u;
      #pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {{
        float o = simd_shuffle_xor(v[i], d);
        v[i] = upper ? (o - v[i]) : (v[i] + o);
      }}
    }}
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {{
      const float rv = clamp(v[i] * 0.08838834764831845f, -65504.0f, 65504.0f);
      rot_tg[base + i] = half(rv);
      local_max = max(local_max, abs(rv));
    }}
  }}

  float sm = simd_max(local_max);
  if (lane == 0u) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float rmax = sg_max[0];
  #pragma clang loop unroll(full)
  for (int i = 1; i < 8; ++i) rmax = max(rmax, sg_max[i]);
  const float safe_max = max(rmax, 1e-8f);
  const float inv_sc = 127.0f / safe_max;
  if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

  const threadgroup half4* rh4 = reinterpret_cast<const threadgroup half4*>(rot_tg);
  device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
  constexpr uint K4 = K / 4u;
  for (uint c4 = tid; c4 < K4; c4 += 256u) {{
    float4 fv = clamp(rint(float4(rh4[c4]) * inv_sc), -127.0f, 127.0f);
    dst4[c4] = char4(fv);
  }}
"""


@functools.lru_cache(maxsize=None)
def _rot_quant_kernel(width: int, in_tname: str, per_row_signs: bool):
    name = f"vmlx_jt_rot_q8_v2_k{width}_{in_tname}_{1 if per_row_signs else 0}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "s", "sidx"] if per_row_signs else ["x", "s"],
        output_names=["xq", "xscale"],
        source=_rot_quant_source(width, per_row_signs),
        ensure_row_contiguous=True,
    )


def rotate_and_quantize(
    x: mx.array,
    signs: mx.array,
    row_experts: mx.array | None = None,
) -> tuple[mx.array, mx.array] | None:
    """Fused H128(x * signs) + per-row symmetric INT8 quantization (1 dispatch)."""
    if x.ndim != 2:
        return None
    rows, width = int(x.shape[0]), int(x.shape[1])
    # TG SRAM holds half rot_tg[width] (<= 12 KB for width <= 6144).
    if rows <= 0 or width % 128 != 0 or width > 6144 or x.dtype not in _TNAME:
        return None
    per_row = row_experts is not None
    k = _rot_quant_kernel(width, _TNAME[x.dtype], per_row)
    inputs = [mx.contiguous(x), mx.contiguous(signs.astype(mx.float32))]
    if per_row:
        inputs.append(mx.contiguous(row_experts.astype(mx.uint32)))
    xq, xscale = k(
        inputs=inputs,
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width), (rows,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return xq, xscale


# ---------------------------------------------------------------------------
# 2. INT8xINT8 -> INT32 NAX Expert-Aligned Trellis Prefill Kernel (v3)
# ---------------------------------------------------------------------------

def _decode16_int8_source(K) -> str:
    mu, isd = VL.code_stats(12, K)
    so = VL.step_offsets(K, 9)
    mult = int(VL.MULTS[K])
    mask = (1 << 12) - 1
    m2 = MASK | (MASK << 16)
    o2 = ORB | (ORB << 16)
    load = MK._window_load(K, 12, lambda i: "r[wi]" if i == 0 else f"r[wi + {i}]")
    steps = []
    for j in range(4):
        ex0 = MK._step_extract(int(so[2 * j]), 12)
        ex1 = MK._step_extract(int(so[2 * j + 1]), 12)
        steps.append(
            f"{{ uint s0 = ({ex0}) & {mask}u; uint s1 = ({ex1}) & {mask}u;"
            f" half2 v0 = fma(as_type<half2>(((s0 * {mult}u) & {m2}u) | {o2}u), hq_sc, hq_bs);"
            f" half2 v1 = fma(as_type<half2>(((s1 * {mult}u) & {m2}u) | {o2}u), hq_sc, hq_bs);"
            f" d4[{j}] = char4(char2(rint(v0)), char2(rint(v1))); }}"
        )
    return f"""\
static inline void jt_dec16_i8(const device uint32_t* r, uint b, threadgroup int8_t* d) {{
  const half2 hq_sc = half2(half(({float(isd[0])}f) * {WEIGHT_QUANT_SCALE}f), half(({float(isd[1])}f) * {WEIGHT_QUANT_SCALE}f));
  const half2 hq_bs = half2(half(-({float(mu[0])}f) * ({float(isd[0])}f) * {WEIGHT_QUANT_SCALE}f), half(-({float(mu[1])}f) * ({float(isd[1])}f) * {WEIGHT_QUANT_SCALE}f));
  uint wi = b >> 5; uint sh = b & 31u; (void)sh;
  {load}
  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
  {" ".join(steps)}
}}
"""


def _activation_helper(act: str, alpha) -> str:
    variant = MK.check_act(act)
    if variant == "bailing":
        return """\
static inline float jt_act(float g, float u, float lim) {
  float sg = g / (1.0f + metal::fast::exp(-g));
  if (lim > 0.0f) { sg = min(sg, lim); u = clamp(u, -lim, lim); }
  return sg * u;
}
"""
    expr = MK.act_value_metal(variant, alpha, "g", "u", 0.0)
    return f"""\
static inline float jt_act(float g, float u, float lim) {{
  if (lim > 0.0f) {{ g = min(g, lim); u = clamp(u, -lim, lim); }}
  return {expr};
}}
"""


def _kernel_source(
    K,
    words: int,
    out_type: str,
    fused: bool,
    has_src_rows: bool,
    gate_outliers: int,
    down_outliers: int,
    rotate_h32: bool,
) -> str:
    pl16 = MK._lane_bits(K)
    row_scale_expr = "xscale[src_rows[y_row + row]]" if has_src_rows else "xscale[y_row + row]"
    bn = 64

    if fused:
        smem_decl = """\
  threadgroup uchar smem[16384];
  threadgroup int8_t* Xsh = reinterpret_cast<threadgroup int8_t*>(smem);
  threadgroup int8_t* Wg  = Xsh + BM * PAD;
  threadgroup int8_t* Wu  = Wg  + BN * PAD;"""
    else:
        smem_decl = """\
  threadgroup uchar smem[5120];
  threadgroup int8_t* Wg = reinterpret_cast<threadgroup int8_t*>(smem);"""

    if has_src_rows:
        t_a_type = "tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>"
        x_prep = """\
  const int r0 = int(ltid >> 2u);
  const uint c0 = (ltid & 3u) << 4u;
  const bool v0 = r0 < tgp_bm;
  const device int8_t* xp0 = v0 ? (x + size_t(src_rows[y_row + r0]) * K + c0) : x;
  threadgroup ulong2* xd0 = reinterpret_cast<threadgroup ulong2*>(Xsh + r0 * PAD + c0);"""
        x_load_in_loop = """\
    *xd0 = v0 ? *reinterpret_cast<const device ulong2*>(xp0 + k0) : ulong2(0ul);"""
        t_a_decl = """\
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(Xsh + tm * PAD, dextents<int32_t, 2>(PAD, 32));"""
        t_a_in_loop = ""
    else:
        t_a_type = "tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>"
        x_prep = """\
  const int valid_m = min(32, max(0, M - (y_row + int(tm))));"""
        x_load_in_loop = ""
        t_a_decl = ""
        t_a_in_loop = """\
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
          const_cast<device int8_t*>(x) + size_t(y_row + tm) * K + k0,
          dextents<int32_t, 2>(K, valid_m));"""

    if fused and gate_outliers > 0:
        gate_outl_setup = f"""\
  threadgroup float tg_xo[64 * {gate_outliers}];
  for (int q = int(ltid); q < tgp_bm * {gate_outliers}; q += 256) {{
    const int rr = q / {gate_outliers};
    const int oj = q % {gate_outliers};
    tg_xo[q] = xo[size_t(src_rows[y_row + rr]) * {gate_outliers}u + uint(oj)];
  }}"""
        gate_outl_add_gate = f"""\
        const size_t wb = (size_t(index) * N + (y_col + col)) * {gate_outliers}u;
        #pragma clang loop unroll(full)
        for (int oj = 0; oj < {gate_outliers}; ++oj) {{
          gv = fma(tg_xo[row * {gate_outliers} + oj], float(wog[wb + oj]), gv);
        }}"""
        gate_outl_add_up = f"""\
        const size_t wb = (size_t(index) * N + (y_col + col)) * {gate_outliers}u;
        #pragma clang loop unroll(full)
        for (int oj = 0; oj < {gate_outliers}; ++oj) {{
          uv = fma(tg_xo[row * {gate_outliers} + oj], float(wou[wb + oj]), uv);
        }}"""
    else:
        gate_outl_setup = ""
        gate_outl_add_gate = ""
        gate_outl_add_up = ""

    if (not fused) and down_outliers > 0:
        down_outl_setup = f"""\
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup int* tg_oc = reinterpret_cast<threadgroup int*>(smem);
  threadgroup float* tg_h = reinterpret_cast<threadgroup float*>(smem + 64);
  if (int(ltid) < {down_outliers}) {{
    tg_oc[ltid] = ocol[size_t(index) * {down_outliers}u + ltid];
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int q = int(ltid); q < tgp_bm * {down_outliers}; q += 128) {{
    const int rr = q / {down_outliers};
    const int oj = q % {down_outliers};
    const int oc = tg_oc[oj];
    tg_h[q] = (oc >= 0) ? float(h_raw[size_t(y_row + rr) * K + uint(oc)]) : 0.0f;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);"""
        down_outl_add = f"""\
        const size_t wb = (size_t(index) * N + (y_col + col)) * {down_outliers}u;
        #pragma clang loop unroll(full)
        for (int oj = 0; oj < {down_outliers}; ++oj) {{
          val = fma(tg_h[row * {down_outliers} + oj], float(wout[wb + oj]), val);
        }}"""
    else:
        down_outl_setup = ""
        down_outl_add = ""

    if fused and rotate_h32:
        epilogue = f"""\
  {gate_outl_setup}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* G_ep = reinterpret_cast<threadgroup float*>(smem);
  if (!is_up && sg_active) {{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
      auto idx2 = acc.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = {row_scale_expr} * {WEIGHT_INV_SCALE}f;
        float gv = float(acc[i]) * (xsc * sg[size_t(index) * N + (y_col + col)]);
        {gate_outl_add_gate}
        G_ep[row * 64 + col] = gv;
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up && sg_active) {{
    const float lim_v = lim[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
      auto idx2 = acc.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = {row_scale_expr} * {WEIGHT_INV_SCALE}f;
        const float gv = G_ep[row * 64 + col];
        float uv = float(acc[i]) * (xsc * su[size_t(index) * N + (y_col + col)]);
        {gate_outl_add_up}
        G_ep[row * 64 + col] = jt_act(gv, uv, lim_v);
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {{
    const uint col_half = sgi & 1u;
    const int gcol = y_col + int(col_half * 32u + lane);
    if (gcol < N) {{
      for (int r = int(sgi >> 1u); r < tgp_bm; r += 4) {{
        float v = G_ep[r * 64 + int(col_half * 32u + lane)];
        #pragma clang loop unroll(full)
        for (ushort st = 1; st < 32; st <<= 1) {{
          float o = simd_shuffle_xor(v, st);
          v = (lane & st) ? (o - v) : (v + o);
        }}
        y[size_t(y_row + r) * N + gcol] = {out_type}(v * 0.17677669529663687f);
      }}
    }}
  }}"""
    elif fused:
        epilogue = f"""\
  {gate_outl_setup}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* G_ep = reinterpret_cast<threadgroup float*>(smem);
  if (!is_up && sg_active) {{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
      auto idx2 = acc.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = {row_scale_expr} * {WEIGHT_INV_SCALE}f;
        float gv = float(acc[i]) * (xsc * sg[size_t(index) * N + (y_col + col)]);
        {gate_outl_add_gate}
        G_ep[row * 64 + col] = gv;
      }}
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up && sg_active) {{
    const float lim_v = lim[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
      auto idx2 = acc.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = {row_scale_expr} * {WEIGHT_INV_SCALE}f;
        const float gv = G_ep[row * 64 + col];
        float uv = float(acc[i]) * (xsc * su[size_t(index) * N + (y_col + col)]);
        {gate_outl_add_up}
        y[size_t(y_row + row) * N + (y_col + col)] = {out_type}(jt_act(gv, uv, lim_v));
      }}
    }}
  }}"""
    else:
        epilogue = f"""\
  {down_outl_setup}
  if (sg_active) {{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
      auto idx2 = acc.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = {row_scale_expr} * {WEIGHT_INV_SCALE}f;
        float val = float(acc[i]) * (xsc * sg[size_t(index) * N + (y_col + col)]);
        {down_outl_add}
        y[size_t(y_row + row) * N + (y_col + col)] = {out_type}(val);
      }}
    }}
  }}"""

    if fused:
        decode_setup = f"""\
  const bool is_up = (sgi >= 4u);
  const uint sub_tid = ltid & 127u;
  const uint bi = sub_tid >> 1u;
  const uint hf = sub_tid & 1u;
  const bool w_ok = int(bi) < tgp_bn;
  const device uint32_t* rw = w_ok ? ((is_up ? wu : wg) + (size_t(index) * N + (y_col + bi)) * {words}u) : wg;
  threadgroup int8_t* W_dst = (is_up ? Wu : Wg) + bi * PAD + hf * 32u;"""
        sg_mapping = """\
  const uint sub_sgi = sgi & 3u;
  const uint tm = (sub_sgi / 2u) * 32u;
  const uint tn = (sub_sgi % 2u) * 32u;"""
        tw_expr = "(is_up ? Wu : Wg) + tn * PAD"
    else:
        decode_setup = f"""\
  const uint bi = ltid >> 1u;
  const uint hf = ltid & 1u;
  const bool w_ok = int(bi) < tgp_bn;
  const device uint32_t* rw = w_ok ? (wg + (size_t(index) * N + (y_col + bi)) * {words}u) : wg;
  threadgroup int8_t* W_dst = Wg + bi * PAD + hf * 32u;"""
        sg_mapping = """\
  const uint tm = (sgi / 2u) * 32u;
  const uint tn = (sgi % 2u) * 32u;"""
        tw_expr = "Wg + tn * PAD"

    tg_threads = 256 if fused else 128
    return f"""
  constexpr int BM = 64, BN = {bn}, BK = 64, PAD = 80;
  const int M = meta[0], N = meta[1], K = meta[2], EXPERTS = meta[3], SEGMENTS = meta[4];
  const uint3 tid = threadgroup_position_in_grid;
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint ltid = sgi * 32u + lane;

  if (int(tid.y) >= tile_offsets[SEGMENTS]) return;
  int seg_lo = 0, seg_hi = SEGMENTS;
  while (seg_lo < seg_hi) {{
    const int mid = (seg_lo + seg_hi) / 2;
    if (tile_offsets[mid + 1] <= int(tid.y)) seg_lo = mid + 1; else seg_hi = mid;
  }}
  const int y_row = expert_offsets[seg_lo] + (int(tid.y) - tile_offsets[seg_lo]) * BM;
  const int row_end = expert_offsets[seg_lo + 1];
  const int y_col = int(tid.x) * BN;
  const int tgp_bm = min(BM, row_end - y_row);
  const int tgp_bn = min(BN, N - y_col);
  const uint index = indices[y_row];

  if (index >= uint(EXPERTS)) {{
    for (int q = int(ltid); q < tgp_bm * tgp_bn; q += {tg_threads}) {{
      y[size_t(y_row + q / tgp_bn) * N + (y_col + q % tgp_bn)] = {out_type}(as_type<float>(0x7fc00000u));
    }}
    return;
  }}

{smem_decl}
{decode_setup}
{sg_mapping}
  const bool sg_active = (int(tm) < tgp_bm) && (int(tn) < tgp_bn);
{x_prep}

  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
{t_a_decl}
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tW({tw_expr}, dextents<int32_t, 2>(PAD, 32));
  auto acc = op.template get_destination_cooperative_tensor<{t_a_type}, decltype(tW), int32_t>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

  uint bp = hf * {2 * pl16}u;
  for (int k0 = 0; k0 < K; k0 += BK) {{
{x_load_in_loop}
    if (w_ok) {{
      jt_dec16_i8(rw, bp, W_dst);
      jt_dec16_i8(rw, bp + {pl16}u, W_dst + 16u);
    }} else {{
      threadgroup ulong* w8 = reinterpret_cast<threadgroup ulong*>(W_dst);
      w8[0] = 0ul; w8[1] = 0ul; w8[2] = 0ul; w8[3] = 0ul;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {{
{t_a_in_loop}
      op.run(tA, tW, acc);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bp += {4 * pl16}u;
  }}

{epilogue}
"""


@functools.lru_cache(maxsize=None)
def _kernel(
    K,
    words: int,
    out_tname: str,
    fused: bool,
    has_src_rows: bool,
    gate_outliers: int,
    down_outliers: int,
    rotate_h32: bool,
    act: str,
    alpha,
):
    eff_act = MK.check_act(act) if fused else "silu"
    eff_alpha = MK.act_param(eff_act, alpha) if fused else 0.0
    act_sfx = MK.act_tag(eff_act, 0.0, eff_alpha) if fused else ""
    name = (
        f"vmlx_jt_pf_i8_v3_K{_tag(K)}_w{words}_{out_tname}"
        f"_f{1 if fused else 0}_sr{1 if has_src_rows else 0}"
        f"_go{gate_outliers}_do{down_outliers}_r{1 if rotate_h32 else 0}{act_sfx}"
    )
    inputs = [
        "x", "xscale", "wg", "sg", "wu", "su",
        "indices", "meta", "lim", "expert_offsets", "tile_offsets",
    ]
    if has_src_rows:
        inputs.append("src_rows")
    if fused and gate_outliers > 0:
        inputs += ["xo", "wog", "wou"]
    if (not fused) and down_outliers > 0:
        inputs += ["h_raw", "ocol", "wout"]
    header = _MPP_HEADER + _decode16_int8_source(K) + "\n" + _activation_helper(eff_act, eff_alpha) + "\n"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=_kernel_source(
            K, words, out_tname, fused, has_src_rows, gate_outliers, down_outliers, rotate_h32
        ),
        ensure_row_contiguous=False,
    )


def project_gate_up_int8(
    x: mx.array,
    signs: mx.array,
    source_rows: mx.array,
    Pg: dict,
    Pu: dict,
    idx_sorted: mx.array,
    plan: tuple[mx.array, mx.array],
    *,
    shared_outlier_cols: mx.array | None = None,
    limit: float = 0.0,
    act: str = "silu",
    alpha=0.0,
    rotate_h32: bool = False,
    out_dtype=mx.bfloat16,
) -> mx.array | None:
    """Fused gate+up INT8 NAX trellis prefill with indirect ``source_rows`` and optional inline H32."""
    if not enabled() or plan is None:
        return None
    g_out = int(Pg["n_out"])
    u_out = int(Pu["n_out"])
    E, N, W = Pg["packed"].shape
    Kin = int(Pg["kin"])
    if (
        Pg["K"] != Pu["K"]
        or int(Pu["packed"].shape[2]) != W
        or Kin % 64 != 0
        or g_out != u_out
        or g_out > 4
        or (g_out > 0 and shared_outlier_cols is None)
        or (rotate_h32 and N % 32 != 0)
        or out_dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    rq = rotate_and_quantize(x, signs)
    if rq is None:
        return None
    xq, xscale = rq
    starts, tiles = plan
    M = int(idx_sorted.size)
    segments = int(E)
    meta = mx.array([M, N, Kin, E, segments], dtype=mx.int32)
    idx = _pad_idx(idx_sorted)
    k = _kernel(
        Pg["K"],
        int(W),
        _TNAME[out_dtype],
        True,
        True,
        g_out,
        0,
        bool(rotate_h32),
        MK.check_act(act),
        MK.act_param(MK.check_act(act), alpha),
    )
    inputs = [
        xq, xscale, Pg["packed"], Pg["scale"], Pu["packed"], Pu["scale"],
        idx, meta, mx.array([float(limit)], dtype=mx.float32),
        starts, tiles, mx.contiguous(source_rows.astype(mx.uint32)),
    ]
    if g_out > 0:
        xo = mx.contiguous(x[:, shared_outlier_cols].astype(mx.float32))
        wog, wou = Pg["wout"], Pu["wout"]
        if wou.dtype != wog.dtype:
            wou = wou.astype(wog.dtype)
        inputs += [xo, wog, wou]
    return k(
        inputs=inputs,
        grid=(((N + 63) // 64) * 256, (M + 63) // 64 + segments, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[out_dtype],
    )[0]


def project_down_int8(
    hidden: mx.array,
    signs: mx.array,
    P: dict,
    idx_sorted: mx.array,
    plan: tuple[mx.array, mx.array],
    *,
    out_dtype=mx.bfloat16,
) -> mx.array | None:
    """Single-projection INT8 NAX trellis down prefill with direct device ``tA`` (5 KB SRAM) + TG-hoisted outliers."""
    if not enabled() or plan is None:
        return None
    outl = int(P["n_out"])
    E, N, W = P["packed"].shape
    Kin = int(P["kin"])
    if (
        Kin % 64 != 0
        or outl > 16
        or out_dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    rq = rotate_and_quantize(hidden, signs, row_experts=idx_sorted)
    if rq is None:
        return None
    xq, xscale = rq
    starts, tiles = plan
    M = int(hidden.shape[0])
    segments = int(E)
    meta = mx.array([M, N, Kin, E, segments], dtype=mx.int32)
    idx = _pad_idx(idx_sorted)
    k = _kernel(
        P["K"],
        int(W),
        _TNAME[out_dtype],
        False,
        False,
        0,
        outl,
        False,
        "silu",
        0.0,
    )
    inputs = [
        xq, xscale, P["packed"], P["scale"], P["packed"], P["scale"],
        idx, meta, mx.array([0.0], dtype=mx.float32), starts, tiles,
    ]
    if outl > 0:
        h_raw = mx.contiguous(hidden if hidden.dtype == out_dtype else hidden.astype(out_dtype))
        ocol = mx.contiguous(P["ocol"].astype(mx.int32).reshape(-1))
        inputs += [h_raw, ocol, P["wout"]]
    return k(
        inputs=inputs,
        grid=(((N + 63) // 64) * 128, (M + 63) // 64 + segments, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[out_dtype],
    )[0]
