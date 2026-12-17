"""M5+ NAX INT8xINT8 -> INT32 JANGH (jh2/jh3/jh4) expert-sorted prefill kernel (vMLX, INTERNAL).

For mixed ``JANGT gu + JANGH H32 dn`` layers (e.g. 15/40 layers of DeepSeek-V4.1 1214 JANGHT1.4),
activations arriving from ``JANGTPrefillInt8Kernel`` (``rotate_h32=True``) are already Hadamard-32
rotated and have flat per-row dynamic range. Quantizing the odd-symmetric cubic codebook levels once
at kernel-build time into ``constant int8_t`` LUTs eliminates all FP math from the weight tile decoder
and runs native ``mpp::tensor_ops::matmul2d<int8_t, int8_t, int32_t>`` with direct device ``tA``
(5 KB TG SRAM) and register-direct ``get_multidimensional_index`` epilogue.

Opt-out: ``VMLX_JANGH_PREFILL_INT8=0`` reverts to the BF16 JANGH NAX prefill kernel.
Guarded by ``nax_available()`` so non-NAX GPUs (M1-M4 / ``VMLX_EMULATE_NO_NAX=1``) never call this module.
"""
from __future__ import annotations

import functools
import os

import mlx.core as mx

from vmlx_engine.jangh import kernels as JK
from vmlx_engine.jangh.format import cubic_params

_OFF_VALUES = frozenset({"0", "false", "off", "no"})
_TNAME = {mx.bfloat16: "bfloat16_t", mx.float16: "half", mx.float32: "float"}

_MPP_HEADER = """\
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""


def enabled() -> bool:
    """True when INT8 NAX JANGH prefill is enabled on this GPU."""
    if not JK.nax_available():
        return False
    raw = os.environ.get("VMLX_JANGH_PREFILL_INT8")
    if raw is None:
        return True
    return raw.strip().lower() not in _OFF_VALUES


def _pad_idx(idx_sorted: mx.array) -> mx.array:
    idx = mx.contiguous(idx_sorted.astype(mx.uint32))
    n = int(idx.size)
    if n < 8:
        idx = mx.concatenate([idx, mx.broadcast_to(idx[n - 1 :], (8 - n,))])
    return idx


# ---------------------------------------------------------------------------
# 1. Fast per-row symmetric INT8 quantization (no rotation; inputs already H32-rotated)
# ---------------------------------------------------------------------------

def _quant_rows_source(width: int) -> str:
    return f"""
  constexpr uint K = {width}u;
  constexpr uint K4 = K / 4u;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = sg * 32u + lane;
  const uint r = threadgroup_position_in_grid.y;
  if (r >= uint(x_shape[0])) return;

  threadgroup float sg_max[4];
  const size_t row_off = size_t(r) * K;
  float local_max = 0.0f;

  for (uint c4 = tid; c4 < K4; c4 += 128u) {{
    const uint base = c4 * 4u;
    const float v0 = float(x[row_off + base]);
    const float v1 = float(x[row_off + base + 1u]);
    const float v2 = float(x[row_off + base + 2u]);
    const float v3 = float(x[row_off + base + 3u]);
    local_max = max(local_max, max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
  }}

  float sm = simd_max(local_max);
  if (lane == 0u) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  const float safe_max = max(rmax, 1e-8f);
  const float inv_sc = 127.0f / safe_max;
  if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

  device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
  for (uint c4 = tid; c4 < K4; c4 += 128u) {{
    const uint base = c4 * 4u;
    float4 fv = float4(
        float(x[row_off + base]), float(x[row_off + base + 1u]),
        float(x[row_off + base + 2u]), float(x[row_off + base + 3u]));
    dst4[c4] = char4(clamp(rint(fv * inv_sc), -127.0f, 127.0f));
  }}
"""


@functools.lru_cache(maxsize=None)
def _quant_rows_kernel(width: int, in_tname: str):
    return mx.fast.metal_kernel(
        name=f"vmlx_jh_quant_i8_k{width}_{in_tname}",
        input_names=["x"],
        output_names=["xq", "xscale"],
        source=_quant_rows_source(width),
        ensure_row_contiguous=True,
    )


def quantize_rows_int8(x: mx.array) -> tuple[mx.array, mx.array] | None:
    if x.ndim != 2:
        return None
    rows, width = int(x.shape[0]), int(x.shape[1])
    if rows <= 0 or width <= 0 or width % 64 != 0 or x.dtype not in _TNAME:
        return None
    k = _quant_rows_kernel(width, _TNAME[x.dtype])
    xq, xscale = k(
        inputs=[mx.contiguous(x)],
        grid=(128, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width), (rows,)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return xq, xscale


# ---------------------------------------------------------------------------
# 2. Branchless Odd-Symmetric Int8 Codebook Decoders (bits = 2, 3, 4)
# ---------------------------------------------------------------------------

def _quantized_magnitudes(bits: int, alpha: float, beta: float) -> tuple[tuple[int, ...], float]:
    half_count = 1 << (bits - 1)
    levels = []
    for idx in range(half_count):
        u = float(idx) + 0.5
        levels.append(u * (alpha + beta * u * u))
    max_abs = max(levels[-1] if levels else 1.0, 1e-8)
    q_scale = 127.0 / max_abs
    mags = tuple(max(1, min(127, int(round(v * q_scale)))) for v in levels)
    return mags, max_abs / 127.0


def _decode_helper_source(bits: int, mags: tuple[int, ...]) -> str:
    if bits == 2:
        m0, m1 = mags[0], mags[1]
        return f"""\
constant int8_t jh_lut2[4] = {{ int8_t({-m1}), int8_t({-m0}), int8_t({m0}), int8_t({m1}) }};
static inline void jh_dec32_i8(const device uint32_t* r, threadgroup int8_t* d) {{
  const uint2 w = *reinterpret_cast<const device uint2*>(r);
  const uint w0 = w.x, w1 = w.y;
  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
  d4[0] = char4(jh_lut2[w0 & 3u], jh_lut2[(w0 >> 2) & 3u], jh_lut2[(w0 >> 4) & 3u], jh_lut2[(w0 >> 6) & 3u]);
  d4[1] = char4(jh_lut2[(w0 >> 8) & 3u], jh_lut2[(w0 >> 10) & 3u], jh_lut2[(w0 >> 12) & 3u], jh_lut2[(w0 >> 14) & 3u]);
  d4[2] = char4(jh_lut2[(w0 >> 16) & 3u], jh_lut2[(w0 >> 18) & 3u], jh_lut2[(w0 >> 20) & 3u], jh_lut2[(w0 >> 22) & 3u]);
  d4[3] = char4(jh_lut2[(w0 >> 24) & 3u], jh_lut2[(w0 >> 26) & 3u], jh_lut2[(w0 >> 28) & 3u], jh_lut2[(w0 >> 30) & 3u]);
  d4[4] = char4(jh_lut2[w1 & 3u], jh_lut2[(w1 >> 2) & 3u], jh_lut2[(w1 >> 4) & 3u], jh_lut2[(w1 >> 6) & 3u]);
  d4[5] = char4(jh_lut2[(w1 >> 8) & 3u], jh_lut2[(w1 >> 10) & 3u], jh_lut2[(w1 >> 12) & 3u], jh_lut2[(w1 >> 14) & 3u]);
  d4[6] = char4(jh_lut2[(w1 >> 16) & 3u], jh_lut2[(w1 >> 18) & 3u], jh_lut2[(w1 >> 20) & 3u], jh_lut2[(w1 >> 22) & 3u]);
  d4[7] = char4(jh_lut2[(w1 >> 24) & 3u], jh_lut2[(w1 >> 26) & 3u], jh_lut2[(w1 >> 28) & 3u], jh_lut2[(w1 >> 30) & 3u]);
}}
"""
    if bits == 3:
        m0, m1, m2, m3 = mags[0], mags[1], mags[2], mags[3]
        return f"""\
constant int8_t jh_lut3[8] = {{
  int8_t({-m3}), int8_t({-m2}), int8_t({-m1}), int8_t({-m0}),
  int8_t({m0}), int8_t({m1}), int8_t({m2}), int8_t({m3})
}};
static inline void jh_dec32_i8(const device uint32_t* r, threadgroup int8_t* d) {{
  const uint w0 = r[0], w1 = r[1], w2 = r[2];
  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
  d4[0] = char4(jh_lut3[w0 & 7u], jh_lut3[(w0 >> 3) & 7u], jh_lut3[(w0 >> 6) & 7u], jh_lut3[(w0 >> 9) & 7u]);
  d4[1] = char4(jh_lut3[(w0 >> 12) & 7u], jh_lut3[(w0 >> 15) & 7u], jh_lut3[(w0 >> 18) & 7u], jh_lut3[(w0 >> 21) & 7u]);
  d4[2] = char4(jh_lut3[(w0 >> 24) & 7u], jh_lut3[(w0 >> 27) & 7u], jh_lut3[((w0 >> 30) | (w1 << 2)) & 7u], jh_lut3[(w1 >> 1) & 7u]);
  d4[3] = char4(jh_lut3[(w1 >> 4) & 7u], jh_lut3[(w1 >> 7) & 7u], jh_lut3[(w1 >> 10) & 7u], jh_lut3[(w1 >> 13) & 7u]);
  d4[4] = char4(jh_lut3[(w1 >> 16) & 7u], jh_lut3[(w1 >> 19) & 7u], jh_lut3[(w1 >> 22) & 7u], jh_lut3[(w1 >> 25) & 7u]);
  d4[5] = char4(jh_lut3[(w1 >> 28) & 7u], jh_lut3[((w1 >> 31) | (w2 << 1)) & 7u], jh_lut3[(w2 >> 2) & 7u], jh_lut3[(w2 >> 5) & 7u]);
  d4[6] = char4(jh_lut3[(w2 >> 8) & 7u], jh_lut3[(w2 >> 11) & 7u], jh_lut3[(w2 >> 14) & 7u], jh_lut3[(w2 >> 17) & 7u]);
  d4[7] = char4(jh_lut3[(w2 >> 20) & 7u], jh_lut3[(w2 >> 23) & 7u], jh_lut3[(w2 >> 26) & 7u], jh_lut3[(w2 >> 29) & 7u]);
}}
"""
    if bits == 4:
        m = mags
        return f"""\
constant int8_t jh_lut4[16] = {{
  int8_t({-m[7]}), int8_t({-m[6]}), int8_t({-m[5]}), int8_t({-m[4]}),
  int8_t({-m[3]}), int8_t({-m[2]}), int8_t({-m[1]}), int8_t({-m[0]}),
  int8_t({m[0]}), int8_t({m[1]}), int8_t({m[2]}), int8_t({m[3]}),
  int8_t({m[4]}), int8_t({m[5]}), int8_t({m[6]}), int8_t({m[7]})
}};
static inline void jh_dec32_i8(const device uint32_t* r, threadgroup int8_t* d) {{
  const uint4 wv = *reinterpret_cast<const device uint4*>(r);
  const uint ws[4] = {{ wv.x, wv.y, wv.z, wv.w }};
  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
  #pragma clang loop unroll(full)
  for (uint wi = 0; wi < 4u; ++wi) {{
    const uint w = ws[wi];
    d4[wi * 2u]      = char4(jh_lut4[w & 15u], jh_lut4[(w >> 4) & 15u], jh_lut4[(w >> 8) & 15u], jh_lut4[(w >> 12) & 15u]);
    d4[wi * 2u + 1u] = char4(jh_lut4[(w >> 16) & 15u], jh_lut4[(w >> 20) & 15u], jh_lut4[(w >> 24) & 15u], jh_lut4[(w >> 28) & 15u]);
  }}
}}
"""
    raise ValueError(f"jangh prefill_int8 only supports bits in {{2, 3, 4}}, got {bits}")


def _kernel_source(bits: int, inv_scale: float, out_type: str) -> str:
    words_per_32 = bits
    words_per_64 = 2 * bits
    return f"""
  constexpr int BM = 64, BN = 64, BK = 64, PAD = 80;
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
    for (int q = int(ltid); q < tgp_bm * tgp_bn; q += 128) {{
      y[size_t(y_row + q / tgp_bn) * N + (y_col + q % tgp_bn)] = {out_type}(as_type<float>(0x7fc00000u));
    }}
    return;
  }}

  threadgroup int8_t Wg[BN * PAD];

  const uint bi = ltid >> 1u;
  const uint hf = ltid & 1u;
  const bool w_ok = int(bi) < tgp_bn;
  const int row_words = (K / 32) * {bits};
  const device uint32_t* rg = w_ok
      ? (wg + (size_t(index) * N + (y_col + bi)) * size_t(row_words) + hf * {words_per_32}u)
      : wg;

  const uint tm = (sgi / 2u) * 32u;
  const uint tn = (sgi % 2u) * 32u;
  const bool sg_active = (int(tm) < tgp_bm) && (int(tn) < tgp_bn);
  const int valid_m = min(32, max(0, M - (y_row + int(tm))));

  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tG(Wg + tn * PAD, dextents<int32_t, 2>(PAD, 32));
  auto accG = op.template get_destination_cooperative_tensor<
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>, decltype(tG), int32_t>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accG.get_capacity(); ++i) accG[i] = 0;

  for (int k0 = 0; k0 < K; k0 += BK) {{
    if (w_ok) {{
      jh_dec32_i8(rg, Wg + bi * PAD + hf * 32u);
    }} else {{
      threadgroup ulong* wg8 = reinterpret_cast<threadgroup ulong*>(Wg + bi * PAD + hf * 32u);
      wg8[0] = 0ul; wg8[1] = 0ul; wg8[2] = 0ul; wg8[3] = 0ul;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {{
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
          const_cast<device int8_t*>(x) + size_t(y_row + tm) * K + k0,
          dextents<int32_t, 2>(K, valid_m));
      op.run(tA, tG, accG);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rg += {words_per_64}u;
  }}

  if (sg_active) {{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accG.get_capacity(); ++i) {{
      auto idx2 = accG.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = xscale[y_row + row] * {inv_scale}f;
        const float wsc = float(sg[size_t(index) * N + (y_col + col)]);
        y[size_t(y_row + row) * N + (y_col + col)] = {out_type}(float(accG[i]) * (xsc * wsc));
      }}
    }}
  }}
"""


@functools.lru_cache(maxsize=None)
def _kernel(bits: int, mags: tuple[int, ...], inv_scale: float, out_tname: str):
    mag_key = "_".join(str(m) for m in mags)
    name = f"vmlx_jh_pf_i8_v3_b{bits}_{mag_key}_{out_tname}"
    header = _MPP_HEADER + _decode_helper_source(bits, mags) + "\n"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "xscale", "wg", "sg", "indices", "meta", "expert_offsets", "tile_offsets"],
        output_names=["y"],
        header=header,
        source=_kernel_source(bits, inv_scale, out_tname),
        ensure_row_contiguous=False,
    )


def project_down_int8(
    hidden: mx.array,
    packed: mx.array,
    scales: mx.array,
    bits: int,
    idx_sorted: mx.array,
    plan: tuple[mx.array, mx.array],
    *,
    out_dtype=mx.bfloat16,
) -> mx.array | None:
    """Single-projection INT8 NAX JANGH (jh2/jh3/jh4) down prefill on already-H32-rotated hidden."""
    if (
        not enabled()
        or plan is None
        or bits not in (2, 3, 4)
        or hidden.ndim != 2
        or int(hidden.shape[1]) % 64 != 0
        or packed.ndim != 3
        or scales.dtype != mx.float16
        or out_dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    M, Kin = int(hidden.shape[0]), int(hidden.shape[1])
    E, N = int(packed.shape[0]), int(packed.shape[1])
    if packed.shape != (E, N, (Kin // 32) * bits) or scales.shape != (E, N):
        return None
    q = quantize_rows_int8(hidden)
    if q is None:
        return None
    xq, xscale = q
    alpha, beta = cubic_params(bits)
    mags, inv_scale = _quantized_magnitudes(bits, alpha, beta)
    starts, tiles = plan
    segments = int(E)
    meta = mx.array([M, N, Kin, E, segments], dtype=mx.int32)
    idx = _pad_idx(idx_sorted)
    k = _kernel(bits, mags, inv_scale, _TNAME[out_dtype])
    return k(
        inputs=[xq, xscale, packed, scales, idx, meta, starts, tiles],
        grid=(((N + 63) // 64) * 128, (M + 63) // 64 + segments, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[out_dtype],
    )[0]


# ---------------------------------------------------------------------------
# 2. High-Occupancy Dual-Z INT8 NAX Gate+Up + Fused SiLU/H32/QuantI8 + Pre-Quant Down
# ---------------------------------------------------------------------------

def _dual_z_kernel_source(bits: int, inv_scale: float, out_type: str) -> str:
    words_per_32 = bits
    words_per_64 = 2 * bits
    return f"""
  constexpr int BM = 64, BN = 64, BK = 64, PAD = 80;
  const int M = meta[0], N = meta[1], K = meta[2], EXPERTS = meta[3], SEGMENTS = meta[4];
  const uint3 tid = threadgroup_position_in_grid;
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint ltid = sgi * 32u + lane;
  const uint z = tid.z; // 0 = gate, 1 = up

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

  const device uint32_t* w_base = (z == 0u) ? wg : wu;
  const device half* s_base = (z == 0u) ? sg : su;
  const size_t y_plane = size_t(z) * size_t(M) * size_t(N);

  if (index >= uint(EXPERTS)) {{
    for (int q = int(ltid); q < tgp_bm * tgp_bn; q += 128) {{
      y[y_plane + size_t(y_row + q / tgp_bn) * N + (y_col + q % tgp_bn)] = {out_type}(as_type<float>(0x7fc00000u));
    }}
    return;
  }}

  threadgroup int8_t Wg[BN * PAD];

  const uint bi = ltid >> 1u;
  const uint hf = ltid & 1u;
  const bool w_ok = int(bi) < tgp_bn;
  const int row_words = (K / 32) * {bits};
  const device uint32_t* rg = w_ok
      ? (w_base + (size_t(index) * N + (y_col + bi)) * size_t(row_words) + hf * {words_per_32}u)
      : w_base;

  const uint tm = (sgi / 2u) * 32u;
  const uint tn = (sgi % 2u) * 32u;
  const bool sg_active = (int(tm) < tgp_bm) && (int(tn) < tgp_bn);
  const int valid_m = min(32, max(0, M - (y_row + int(tm))));

  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tG(Wg + tn * PAD, dextents<int32_t, 2>(PAD, 32));
  auto accG = op.template get_destination_cooperative_tensor<
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>, decltype(tG), int32_t>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < accG.get_capacity(); ++i) accG[i] = 0;

  for (int k0 = 0; k0 < K; k0 += BK) {{
    if (w_ok) {{
      jh_dec32_i8(rg, Wg + bi * PAD + hf * 32u);
    }} else {{
      threadgroup ulong* wg8 = reinterpret_cast<threadgroup ulong*>(Wg + bi * PAD + hf * 32u);
      wg8[0] = 0ul; wg8[1] = 0ul; wg8[2] = 0ul; wg8[3] = 0ul;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {{
      tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
          const_cast<device int8_t*>(x) + size_t(y_row + tm) * K + k0,
          dextents<int32_t, 2>(K, valid_m));
      op.run(tA, tG, accG);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rg += {words_per_64}u;
  }}

  if (sg_active) {{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < accG.get_capacity(); ++i) {{
      auto idx2 = accG.get_multidimensional_index(i);
      const int col = int(tn) + int(idx2[0]);
      const int row = int(tm) + int(idx2[1]);
      if (row < tgp_bm && col < tgp_bn) {{
        const float xsc = xscale[y_row + row] * {inv_scale}f;
        const float wsc = float(s_base[size_t(index) * N + (y_col + col)]);
        y[y_plane + size_t(y_row + row) * N + (y_col + col)] = {out_type}(float(accG[i]) * (xsc * wsc));
      }}
    }}
  }}
"""


@functools.lru_cache(maxsize=None)
def _dual_z_kernel(bits: int, mags: tuple[int, ...], inv_scale: float, out_tname: str):
    mag_key = "_".join(str(m) for m in mags)
    name = f"vmlx_jh_pf_i8_dz_b{bits}_{mag_key}_{out_tname}"
    header = _MPP_HEADER + _decode_helper_source(bits, mags) + "\n"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "xscale", "wg", "sg", "wu", "su", "indices", "meta", "expert_offsets", "tile_offsets"],
        output_names=["y"],
        header=header,
        source=_dual_z_kernel_source(bits, inv_scale, out_tname),
        ensure_row_contiguous=False,
    )


def _silu_h32_quant_i8_source(width: int, in_tname: str, rotate_h32: bool) -> str:
    rot_code = """
    float p;
    p = simd_shuffle_xor(v, 1u);  v = ((lane & 1u)  != 0u) ? (p - v) : (v + p);
    p = simd_shuffle_xor(v, 2u);  v = ((lane & 2u)  != 0u) ? (p - v) : (v + p);
    p = simd_shuffle_xor(v, 4u);  v = ((lane & 4u)  != 0u) ? (p - v) : (v + p);
    p = simd_shuffle_xor(v, 8u);  v = ((lane & 8u)  != 0u) ? (p - v) : (v + p);
    p = simd_shuffle_xor(v, 16u); v = ((lane & 16u) != 0u) ? (p - v) : (v + p);
    v *= 0.1767766952966369f;
""" if rotate_h32 else ""
    return f"""
  constexpr uint N = {width}u;
  constexpr uint N_BLK = N / 32u;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint tid = sg * 32u + lane;
  const uint r = threadgroup_position_in_grid.y;
  const uint M = uint(meta[0]);
  if (r >= M) return;
  const float lim = lim_arr[0];

  const size_t plane = size_t(M) * N;
  const size_t row_off = size_t(r) * N;
  const device {in_tname}* gp = gu + row_off;
  const device {in_tname}* up = gu + plane + row_off;

  threadgroup float sg_max[4];
  float local_max = 0.0f;

  // Pass 1: compute SiLU(+H32) per 32-col block, find row max
  for (uint blk = sg; blk < N_BLK; blk += 4u) {{
    const uint c = blk * 32u + lane;
    float gv = float(gp[c]);
    float uv = float(up[c]);
    if (lim > 0.0f) {{
      gv = min(gv, lim);
      uv = clamp(uv, -lim, lim);
    }}
    float v = (gv / (1.0f + fast::exp(-gv))) * uv;
{rot_code}
    local_max = max(local_max, abs(v));
  }}
  float sm = simd_max(local_max);
  if (lane == 0u) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  const float safe_max = max(rmax, 1e-8f);
  const float inv_sc = 127.0f / safe_max;
  if (tid == 0u) hscale[r] = safe_max * (1.0f / 127.0f);

  // Pass 2: recompute from L1-resident gu (only 2*N*2 bytes!) and write quantized int8 directly
  for (uint blk = sg; blk < N_BLK; blk += 4u) {{
    const uint c = blk * 32u + lane;
    float gv = float(gp[c]);
    float uv = float(up[c]);
    if (lim > 0.0f) {{
      gv = min(gv, lim);
      uv = clamp(uv, -lim, lim);
    }}
    float v = (gv / (1.0f + fast::exp(-gv))) * uv;
{rot_code}
    hq[row_off + c] = int8_t(clamp(rint(v * inv_sc), -127.0f, 127.0f));
  }}
"""


@functools.lru_cache(maxsize=None)
def _silu_h32_quant_i8_kernel(width: int, in_tname: str, rotate_h32: bool):
    tag = "h32" if rotate_h32 else "raw"
    return mx.fast.metal_kernel(
        name=f"vmlx_jh_silu_{tag}_qi8_n{width}_{in_tname}",
        input_names=["gu", "meta", "lim_arr"],
        output_names=["hq", "hscale"],
        source=_silu_h32_quant_i8_source(width, in_tname, rotate_h32),
        ensure_row_contiguous=True,
    )


def project_mlp_int8(
    x_rot: mx.array,
    packed_g: mx.array,
    scales_g: mx.array,
    packed_u: mx.array,
    scales_u: mx.array,
    bits_gu: int,
    packed_d: mx.array,
    scales_d: mx.array,
    bits_d: int,
    idx_sorted: mx.array,
    plan: tuple[mx.array, mx.array],
    *,
    limit: float = 0.0,
    rotate_down: bool = True,
    out_dtype=mx.bfloat16,
) -> mx.array | None:
    """Full INT8 NAX JANGH MLP prefill (gate+up Dual-Z -> fused SiLU+H32+QuantI8 -> down INT8)."""
    if (
        not enabled()
        or plan is None
        or bits_gu not in (2, 3, 4)
        or bits_d not in (2, 3, 4)
        or x_rot.ndim != 2
        or int(x_rot.shape[1]) % 64 != 0
        or packed_g.ndim != 3
        or packed_u.shape != packed_g.shape
        or packed_d.ndim != 3
        or scales_g.dtype != mx.float16
        or scales_u.dtype != mx.float16
        or scales_d.dtype != mx.float16
        or out_dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    M, K = int(x_rot.shape[0]), int(x_rot.shape[1])
    E, I = int(packed_g.shape[0]), int(packed_g.shape[1])
    H = int(packed_d.shape[1])
    if I % 64 != 0:
        return None
    if (
        packed_g.shape != (E, I, (K // 32) * bits_gu)
        or packed_d.shape != (E, H, (I // 32) * bits_d)
        or scales_g.shape != (E, I)
        or scales_u.shape != (E, I)
        or scales_d.shape != (E, H)
    ):
        return None
    q = quantize_rows_int8(x_rot)
    if q is None:
        return None
    xq, xscale = q
    starts, tiles = plan
    segments = int(E)
    idx = _pad_idx(idx_sorted)
    tname = _TNAME[out_dtype]

    alpha_gu, beta_gu = cubic_params(bits_gu)
    mags_gu, inv_gu = _quantized_magnitudes(bits_gu, alpha_gu, beta_gu)
    meta_gu = mx.array([M, I, K, E, segments], dtype=mx.int32)
    k_dz = _dual_z_kernel(bits_gu, mags_gu, inv_gu, tname)
    gu_out = k_dz(
        inputs=[xq, xscale, packed_g, scales_g, packed_u, scales_u, idx, meta_gu, starts, tiles],
        grid=(((I + 63) // 64) * 128, (M + 63) // 64 + segments, 2),
        threadgroup=(128, 1, 1),
        output_shapes=[(2, M, I)],
        output_dtypes=[out_dtype],
    )[0]

    k_act = _silu_h32_quant_i8_kernel(I, tname, bool(rotate_down))
    hq, hscale = k_act(
        inputs=[gu_out, mx.array([M], dtype=mx.int32), mx.array([float(limit)], dtype=mx.float32)],
        grid=(128, M, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, I), (M,)],
        output_dtypes=[mx.int8, mx.float32],
    )

    alpha_d, beta_d = cubic_params(bits_d)
    mags_d, inv_d = _quantized_magnitudes(bits_d, alpha_d, beta_d)
    meta_d = mx.array([M, H, I, E, segments], dtype=mx.int32)
    k_dn = _kernel(bits_d, mags_d, inv_d, tname)
    return k_dn(
        inputs=[hq, hscale, packed_d, scales_d, idx, meta_d, starts, tiles],
        grid=(((H + 63) // 64) * 128, (M + 63) // 64 + segments, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(M, H)],
        output_dtypes=[out_dtype],
    )[0]
