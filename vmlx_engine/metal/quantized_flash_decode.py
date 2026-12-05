# SPDX-License-Identifier: Apache-2.0
"""Pure Metal 3 W8D.2 L1-Shared BK=4 Split-KV Flash-Decoding for affine Q4/Q8 QuantizedKVCache.

Architecture (NAX-free pure Metal 2.4/3, full speed on M1–M4 and M5+):
  1. Up to 8 SIMD groups (256 threads) per threadgroup share ONE ``(b, h_kv)`` KV head
     so all GQA query heads hit L1 data cache on every KV token (1 DRAM read per KV head).
  2. Folded affine bias arithmetic: precomputes ``q_sum[g]`` per quantization group
     once before the K loop so ``dot(q, q_k * ks + kb) = ks * dot(q, q_k) + kb * q_sum``
     (eliminating ``E`` adds/token) and accumulates a single scalar ``vb_acc += p * vb``
     per lane (added once to ``acc[0..E-1]`` at the end of the split!).
  3. Unrolled ``BK = 4`` keys per inner loop iteration (4× memory-level parallelism,
     1 softmax rescale per 4 keys, hardware ``metal::fast::exp2`` with pre-scaled
     ``scale * LOG2E``).
  4. Zero-copy strided slice support (``ensure_row_contiguous=False`` via explicit
     strides or contiguous fast path) and zero ``[B, H_q, L, T]`` score tensor in DRAM.

Opt-out for A/B diagnostics: ``VMLX_QUANTIZED_FLASH_DECODE=0``.
"""

from __future__ import annotations

import functools
import logging
import os
import sys
from typing import Any, Optional

import mlx.core as mx

logger = logging.getLogger(__name__)

_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256})
_SUPPORTED_BITS = frozenset({4, 8})
_SUPPORTED_GROUP_SIZES = frozenset({32, 64, 128})
_MAX_DECODE_ROWS = 16
_MIN_SEQ_LEN = 256
_MAX_SPLITS = 32
_LOG2E = 1.4426950408889634

_DTYPE_TO_MSL = {
    mx.float16: "half",
    mx.bfloat16: "bfloat16_t",
    mx.float32: "float",
}


def quantized_flash_decode_enabled() -> bool:
    return os.environ.get("VMLX_QUANTIZED_FLASH_DECODE", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _k_dot_code(u: int, d_dim: int, bits: int) -> str:
    """Folded-bias Q4/Q8 K dot product for token offset `u`: `ks * dot(q, q_k) + kb * q_sum`."""
    e = d_dim // 32
    lines: list[str] = []
    if bits == 4:
        if e == 2:
            lines.append(f"      const uint kw{u} = kw_p{u}[lane >> 2u] >> ((lane & 3u) * 8u);")
            lines.append(
                f"      float raw{u} = q_reg[0]*float(kw{u}&0xFu) + q_reg[1]*float((kw{u}>>4u)&0xFu);"
            )
        elif e == 4:
            lines.append(f"      const uint kw{u} = kw_p{u}[lane >> 1u] >> ((lane & 1u) * 16u);")
            lines.append(
                f"      float raw{u} = q_reg[0]*float(kw{u}&0xFu) + q_reg[1]*float((kw{u}>>4u)&0xFu)"
                f" + q_reg[2]*float((kw{u}>>8u)&0xFu) + q_reg[3]*float((kw{u}>>12u)&0xFu);"
            )
        else:
            lines.append(f"      const uint kw{u} = kw_p{u}[lane];")
            terms = " + ".join(
                f"q_reg[{i}]*float({'(kw'+str(u)+'>>'+str(i*4)+'u)&0xFu' if i else 'kw'+str(u)+'&0xFu'})"
                for i in range(8)
            )
            lines.append(f"      float raw{u} = {terms};")
    else:
        if e == 2:
            lines.append(f"      const uint kw{u} = kw_p{u}[lane >> 1u] >> ((lane & 1u) * 16u);")
            lines.append(
                f"      float raw{u} = q_reg[0]*float(kw{u}&0xFFu) + q_reg[1]*float((kw{u}>>8u)&0xFFu);"
            )
        elif e == 4:
            lines.append(f"      const uint kw{u} = kw_p{u}[lane];")
            lines.append(
                f"      float raw{u} = q_reg[0]*float(kw{u}&0xFFu) + q_reg[1]*float((kw{u}>>8u)&0xFFu)"
                f" + q_reg[2]*float((kw{u}>>16u)&0xFFu) + q_reg[3]*float((kw{u}>>24u)&0xFFu);"
            )
        else:
            lines.append(f"      const uint kw{u}a = kw_p{u}[lane * 2u];")
            lines.append(f"      const uint kw{u}b = kw_p{u}[lane * 2u + 1u];")
            lines.append(
                f"      float raw{u} = q_reg[0]*float(kw{u}a&0xFFu) + q_reg[1]*float((kw{u}a>>8u)&0xFFu)"
                f" + q_reg[2]*float((kw{u}a>>16u)&0xFFu) + q_reg[3]*float((kw{u}a>>24u)&0xFFu)"
                f" + q_reg[4]*float(kw{u}b&0xFFu) + q_reg[5]*float((kw{u}b>>8u)&0xFFu)"
                f" + q_reg[6]*float((kw{u}b>>16u)&0xFFu) + q_reg[7]*float((kw{u}b>>24u)&0xFFu);"
            )
    lines.append(
        f"      float s{u} = simd_sum(raw{u} * float(ks_p{u}[g_idx]) + q_sum_lane * float(kb_p{u}[g_idx]));"
    )
    return "\n".join(lines)


def _v_acc_code(u: int, d_dim: int, bits: int) -> str:
    """Folded-bias Q4/Q8 V accumulation: `ps = p * vs`, `acc[i] += ps * q_v[i]`, `vb_acc += p * vb`."""
    e = d_dim // 32
    lines: list[str] = [
        f"      const float ps{u} = p{u} * float(vs_p{u}[g_idx]);",
        f"      vb_acc = metal::fma(p{u}, float(vb_p{u}[g_idx]), vb_acc);",
    ]
    if bits == 4:
        if e == 2:
            lines.append(f"      const uint vw{u} = vw_p{u}[lane >> 2u] >> ((lane & 3u) * 8u);")
            lines.append(f"      acc[0] = metal::fma(ps{u}, float(vw{u}&0xFu), acc[0]);")
            lines.append(f"      acc[1] = metal::fma(ps{u}, float((vw{u}>>4u)&0xFu), acc[1]);")
        elif e == 4:
            lines.append(f"      const uint vw{u} = vw_p{u}[lane >> 1u] >> ((lane & 1u) * 16u);")
            lines.append(f"      acc[0] = metal::fma(ps{u}, float(vw{u}&0xFu), acc[0]);")
            lines.append(f"      acc[1] = metal::fma(ps{u}, float((vw{u}>>4u)&0xFu), acc[1]);")
            lines.append(f"      acc[2] = metal::fma(ps{u}, float((vw{u}>>8u)&0xFu), acc[2]);")
            lines.append(f"      acc[3] = metal::fma(ps{u}, float((vw{u}>>12u)&0xFu), acc[3]);")
        else:
            lines.append(f"      const uint vw{u} = vw_p{u}[lane];")
            for i in range(8):
                ex = f"(vw{u}>>{i*4}u)&0xFu" if i else f"vw{u}&0xFu"
                lines.append(f"      acc[{i}] = metal::fma(ps{u}, float({ex}), acc[{i}]);")
    else:
        if e == 2:
            lines.append(f"      const uint vw{u} = vw_p{u}[lane >> 1u] >> ((lane & 1u) * 16u);")
            lines.append(f"      acc[0] = metal::fma(ps{u}, float(vw{u}&0xFFu), acc[0]);")
            lines.append(f"      acc[1] = metal::fma(ps{u}, float((vw{u}>>8u)&0xFFu), acc[1]);")
        elif e == 4:
            lines.append(f"      const uint vw{u} = vw_p{u}[lane];")
            lines.append(f"      acc[0] = metal::fma(ps{u}, float(vw{u}&0xFFu), acc[0]);")
            lines.append(f"      acc[1] = metal::fma(ps{u}, float((vw{u}>>8u)&0xFFu), acc[1]);")
            lines.append(f"      acc[2] = metal::fma(ps{u}, float((vw{u}>>16u)&0xFFu), acc[2]);")
            lines.append(f"      acc[3] = metal::fma(ps{u}, float((vw{u}>>24u)&0xFFu), acc[3]);")
        else:
            lines.append(f"      const uint vw{u}a = vw_p{u}[lane * 2u];")
            lines.append(f"      const uint vw{u}b = vw_p{u}[lane * 2u + 1u];")
            lines.append(f"      acc[0] = metal::fma(ps{u}, float(vw{u}a&0xFFu), acc[0]);")
            lines.append(f"      acc[1] = metal::fma(ps{u}, float((vw{u}a>>8u)&0xFFu), acc[1]);")
            lines.append(f"      acc[2] = metal::fma(ps{u}, float((vw{u}a>>16u)&0xFFu), acc[2]);")
            lines.append(f"      acc[3] = metal::fma(ps{u}, float((vw{u}a>>24u)&0xFFu), acc[3]);")
            lines.append(f"      acc[4] = metal::fma(ps{u}, float(vw{u}b&0xFFu), acc[4]);")
            lines.append(f"      acc[5] = metal::fma(ps{u}, float((vw{u}b>>8u)&0xFFu), acc[5]);")
            lines.append(f"      acc[6] = metal::fma(ps{u}, float((vw{u}b>>16u)&0xFFu), acc[6]);")
            lines.append(f"      acc[7] = metal::fma(ps{u}, float((vw{u}b>>24u)&0xFFu), acc[7]);")
    return "\n".join(lines)


@functools.lru_cache(maxsize=64)
def _stage1_kernel(q_dt: str, s_dt: str, d_dim: int, bits: int, group_size: int, n_sg: int):
    """L1-shared GQA Stage-1 kernel: `n_sg` SIMD groups (up to 8 = 256 threads) per TG.

    All `n_sg` SIMD groups in the threadgroup share ONE `(b, h_kv)` KV head in L1
    cache, processing different `(q_head, q_row)` pairs in lockstep over the SAME
    `BK=4` token window with ZERO threadgroup memory and ZERO threadgroup barriers!
    """
    e = d_dim // 32
    packed_d = d_dim // (32 // bits)
    groups_d = d_dim // group_size

    k_bk4 = []
    v_bk4 = []
    for u in range(4):
        k_bk4.append(f"""
      const device uint* kw_p{u} = k_w + kw_bh + (size_t)(t + {u}u) * kw_ts;
      const device {s_dt}* ks_p{u} = k_s + ks_bh + (size_t)(t + {u}u) * ks_ts;
      const device {s_dt}* kb_p{u} = k_b + kb_bh + (size_t)(t + {u}u) * kb_ts;
{_k_dot_code(u, d_dim, bits)}""")
        v_bk4.append(f"""
      const device uint* vw_p{u} = v_w + vw_bh + (size_t)(t + {u}u) * vw_ts;
      const device {s_dt}* vs_p{u} = v_s + vs_bh + (size_t)(t + {u}u) * vs_ts;
      const device {s_dt}* vb_p{u} = v_b + vb_bh + (size_t)(t + {u}u) * vb_ts;
{_v_acc_code(u, d_dim, bits)}""")

    acc_rescale = " ".join(f"acc[{i}] *= alpha;" for i in range(e))

    src = f"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint sg = thread_position_in_threadgroup.y;
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint split = threadgroup_position_in_grid.z;

    const uint H_q = params[0];
    const uint H_kv = params[1];
    const uint L = params[2];
    const uint T = params[3];
    const uint num_splits = params[4];
    const uint is_causal = params[5];
    const uint q_tiles = params[6]; // ceil((gqa * L) / n_sg)
    const float scale_log2e = fparams[0];

    const uint qt = tg_y % q_tiles;
    const uint bh_kv = tg_y / q_tiles;
    const uint h_kv = bh_kv % H_kv;
    const uint b = bh_kv / H_kv;
    const uint gqa = H_q / H_kv;

    const uint gl = qt * {n_sg}u + sg;
    if (gl >= gqa * L) return;
    const uint h_local = gl / L;
    const uint q_row = gl % L;
    const uint h_q = h_kv * gqa + h_local;

    const uint t_limit = is_causal ? (T - L + q_row + 1u) : T;
    const uint chunk = (T + num_splits - 1u) / num_splits;
    const uint t_start = split * chunk;
    const uint t_end = metal::min(t_start + chunk, t_limit);

    const uint g_idx = (lane * {e}u) / {group_size}u;
    const size_t q_head_row = ((size_t)b * (size_t)H_q + (size_t)h_q) * (size_t)L + (size_t)q_row;
    const size_t q_base = (size_t)b * (size_t)q_strides[0] + (size_t)h_q * (size_t)q_strides[1] + (size_t)q_row * (size_t)q_strides[2] + (size_t)(lane * {e}u);

    float q_reg[{e}];
    float acc[{e}];
    float q_sum_lane = 0.0f;
    for (uint i = 0u; i < {e}u; i++) {{
      float qv = float(q[q_base + i]) * scale_log2e;
      q_reg[i] = qv;
      q_sum_lane += qv;
      acc[i] = 0.0f;
    }}

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float vb_acc = 0.0f;
    // Exact zero-copy strided base pointers (handles sliced QuantizedKVCache without copying!)
    const size_t kw_bh = (size_t)b * (size_t)k_w_strides[0] + (size_t)h_kv * (size_t)k_w_strides[1];
    const size_t ks_bh = (size_t)b * (size_t)k_s_strides[0] + (size_t)h_kv * (size_t)k_s_strides[1];
    const size_t kb_bh = (size_t)b * (size_t)k_b_strides[0] + (size_t)h_kv * (size_t)k_b_strides[1];
    const size_t vw_bh = (size_t)b * (size_t)v_w_strides[0] + (size_t)h_kv * (size_t)v_w_strides[1];
    const size_t vs_bh = (size_t)b * (size_t)v_s_strides[0] + (size_t)h_kv * (size_t)v_s_strides[1];
    const size_t vb_bh = (size_t)b * (size_t)v_b_strides[0] + (size_t)h_kv * (size_t)v_b_strides[1];
    const size_t kw_ts = (size_t)k_w_strides[2];
    const size_t ks_ts = (size_t)k_s_strides[2];
    const size_t kb_ts = (size_t)k_b_strides[2];
    const size_t vw_ts = (size_t)v_w_strides[2];
    const size_t vs_ts = (size_t)v_s_strides[2];
    const size_t vb_ts = (size_t)v_b_strides[2];

    uint t = t_start;
    for (; t + 3u < t_end; t += 4u) {{
{"".join(k_bk4)}
      float bmax = metal::max(metal::max(s0, s1), metal::max(s2, s3));
      float new_m = metal::max(m_run, bmax);
      if (new_m > m_run) {{
        float alpha = metal::isfinite(m_run) ? metal::fast::exp2(m_run - new_m) : 0.0f;
        l_run *= alpha;
        vb_acc *= alpha;
        {acc_rescale}
        m_run = new_m;
      }}
      float p0 = metal::fast::exp2(s0 - m_run);
      float p1 = metal::fast::exp2(s1 - m_run);
      float p2 = metal::fast::exp2(s2 - m_run);
      float p3 = metal::fast::exp2(s3 - m_run);
      l_run += (p0 + p1 + p2 + p3);
{"".join(v_bk4)}
    }}

    for (; t < t_end; t++) {{
      const device uint* kw_p0 = k_w + kw_bh + (size_t)t * kw_ts;
      const device {s_dt}* ks_p0 = k_s + ks_bh + (size_t)t * ks_ts;
      const device {s_dt}* kb_p0 = k_b + kb_bh + (size_t)t * kb_ts;
{_k_dot_code(0, d_dim, bits)}
      float new_m = metal::max(m_run, s0);
      if (new_m > m_run) {{
        float alpha = metal::isfinite(m_run) ? metal::fast::exp2(m_run - new_m) : 0.0f;
        l_run *= alpha;
        vb_acc *= alpha;
        {acc_rescale}
        m_run = new_m;
      }}
      float p0 = metal::fast::exp2(s0 - m_run);
      l_run += p0;
      const device uint* vw_p0 = v_w + vw_bh + (size_t)t * vw_ts;
      const device {s_dt}* vs_p0 = v_s + vs_bh + (size_t)t * vs_ts;
      const device {s_dt}* vb_p0 = v_b + vb_bh + (size_t)t * vb_ts;
{_v_acc_code(0, d_dim, bits)}
    }}

    const size_t part_idx = q_head_row * (size_t)num_splits + (size_t)split;
    const size_t o_base = part_idx * {d_dim}u + (size_t)(lane * {e}u);
    for (uint i = 0u; i < {e}u; i++) {{
      partial_o[o_base + i] = acc[i] + vb_acc;
    }}
    if (lane == 0u) {{
      partial_m[part_idx] = m_run;
      partial_l[part_idx] = l_run;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_qflash_w8d2_s1_{q_dt}_{s_dt}_d{d_dim}_b{bits}_g{group_size}_sg{n_sg}",
        input_names=["q", "k_w", "k_s", "k_b", "v_w", "v_s", "v_b", "params", "fparams"],
        output_names=["partial_o", "partial_m", "partial_l"],
        source=src,
        ensure_row_contiguous=False,
    )


@functools.lru_cache(maxsize=32)
def _stage2_kernel(out_dt: str, d_dim: int, has_sinks: bool):
    e = d_dim // 32
    sink_input = ["sinks"] if has_sinks else []
    sink_code = """
    const uint h_q = (bhl / L) % H_q;
    const float sk = float(sinks[h_q]) * 1.4426950408889634f;
    if (sk > g_max) g_max = sk;
    """ if has_sinks else ""
    sink_l_code = """
    if (metal::isfinite(sk) && metal::isfinite(g_max)) {
      g_l += metal::fast::exp2(sk - g_max);
    }
    """ if has_sinks else ""

    src = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint bhl = threadgroup_position_in_grid.y;
    const uint H_q = params[0];
    const uint L = params[2];
    const uint num_splits = params[4];

    const size_t base_ml = (size_t)bhl * (size_t)num_splits;
    float g_max = -INFINITY;
    for (uint s = 0u; s < num_splits; s++) {{
      float m = partial_m[base_ml + s];
      if (m > g_max) g_max = m;
    }}
    {sink_code}

    float acc[{e}];
    for (uint i = 0u; i < {e}u; i++) acc[i] = 0.0f;
    float g_l = 0.0f;

    if (metal::isfinite(g_max)) {{
      for (uint s = 0u; s < num_splits; s++) {{
        float m = partial_m[base_ml + s];
        float l = partial_l[base_ml + s];
        if (!metal::isfinite(m) || l <= 0.0f) continue;
        float w = metal::fast::exp2(m - g_max);
        g_l += l * w;
        const size_t o_base = (base_ml + s) * {d_dim}u + (size_t)(lane * {e}u);
        for (uint i = 0u; i < {e}u; i++) {{
          acc[i] = metal::fma(partial_o[o_base + i], w, acc[i]);
        }}
      }}
    }}
    {sink_l_code}

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const size_t out_base = (size_t)bhl * {d_dim}u + (size_t)(lane * {e}u);
    for (uint i = 0u; i < {e}u; i++) {{
      out[out_base + i] = {out_dt}(acc[i] * inv_l);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_qflash_w8d2_s2_{out_dt}_d{d_dim}_sk{int(has_sinks)}",
        input_names=["partial_o", "partial_m", "partial_l", "params", *sink_input],
        output_names=["out"],
        source=src,
    )


@functools.lru_cache(maxsize=256)
def _get_params(key: tuple[int, ...]) -> mx.array:
    # Keep lazy (no mx.eval) + LRU eviction so growing T never syncs every layer after 256 steps.
    return mx.array(list(key), dtype=mx.uint32)


@functools.lru_cache(maxsize=64)
def _get_fparams(scale_log2e: float) -> mx.array:
    return mx.array([scale_log2e], dtype=mx.float32)


def supports_quantized_flash_decode(
    queries: mx.array,
    q_keys: Any,
    q_values: Any,
    *,
    mask: Any,
    group_size: int,
    bits: int,
    mode: str = "affine",
) -> bool:
    if not quantized_flash_decode_enabled() or not mx.metal.is_available():
        return False
    if mode != "affine" or int(bits) not in _SUPPORTED_BITS or int(group_size) not in _SUPPORTED_GROUP_SIZES:
        return False
    if not (isinstance(q_keys, (tuple, list)) and len(q_keys) == 3 and isinstance(q_values, (tuple, list)) and len(q_values) == 3):
        return False
    if mask is not None and mask != "causal":
        return False
    if queries.ndim != 4 or queries.dtype not in _DTYPE_TO_MSL:
        return False
    B, H_q, L, D = (int(x) for x in queries.shape)
    if D not in _SUPPORTED_HEAD_DIMS or (D % int(group_size)) != 0:
        return False
    if not (1 <= L <= _MAX_DECODE_ROWS):
        return False
    kw, ks, kb = q_keys
    vw, vs, vb = q_values
    if kw.ndim != 4 or vw.ndim != 4 or kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
        return False
    if ks.dtype not in _DTYPE_TO_MSL or ks.dtype != kb.dtype or vs.dtype != ks.dtype or vb.dtype != ks.dtype:
        return False
    Bk, H_kv, T, packed_k = (int(x) for x in kw.shape)
    Bv, H_kv_v, Tv, packed_v = (int(x) for x in vw.shape)
    expected_packed = D // (32 // int(bits))
    if Bk != B or Bv != B or H_kv != H_kv_v or T != Tv or T < _MIN_SEQ_LEN:
        return False
    if packed_k != expected_packed or packed_v != expected_packed:
        return False
    if H_kv <= 0 or (H_q % H_kv) != 0:
        return False
    return True


def quantized_flash_decode(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    *,
    scale: float,
    mask: Any = None,
    group_size: int = 64,
    bits: int = 8,
    sinks: Optional[mx.array] = None,
) -> mx.array:
    """L1-shared GQA BK=4 Split-KV Q4/Q8 Flash-Decoding with folded affine bias."""
    B, H_q, L, D = (int(x) for x in queries.shape)
    kw, ks, kb = q_keys
    vw, vs, vb = q_values
    H_kv = int(kw.shape[1])
    T = int(kw.shape[2])
    gqa = H_q // H_kv
    gl_total = gqa * L
    n_sg = min(8, gl_total)
    q_tiles = (gl_total + n_sg - 1) // n_sg

    bhl = B * H_q * L
    n_tg_y = B * H_kv * q_tiles
    try:
        from ..chip_caps import get_chip_caps as _gcc
        _caps = _gcc()
        max_splits = _caps.scale_splits(
            n_tg_y,
            min_splits=4,
            max_splits=128 if _caps.is_ultra else 64,
            sg_per_tg=n_sg,
        )
    except Exception:
        max_splits = 16 if n_tg_y >= 32 else _MAX_SPLITS
    num_splits = min(max_splits, max(1, (T + 255) // 256))
    is_causal = 1 if (mask == "causal" and L > 1) else 0

    # Zero-copy strided inputs: pass sliced QuantizedKVCache tensors directly!
    params = _get_params((H_q, H_kv, L, T, num_splits, is_causal, q_tiles))
    fparams = _get_fparams(float(scale) * _LOG2E)

    q_dt = _DTYPE_TO_MSL[queries.dtype]
    s_dt = _DTYPE_TO_MSL[ks.dtype]
    k1 = _stage1_kernel(q_dt, s_dt, D, int(bits), int(group_size), n_sg)
    partial_o, partial_m, partial_l = k1(
        inputs=[queries, kw, ks, kb, vw, vs, vb, params, fparams],
        grid=(32, n_tg_y * n_sg, num_splits),
        threadgroup=(32, n_sg, 1),
        output_shapes=[(bhl, num_splits, D), (bhl, num_splits), (bhl, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )

    has_sinks = sinks is not None
    k2 = _stage2_kernel(q_dt, D, has_sinks)
    s2_inputs = [partial_o, partial_m, partial_l, params]
    if has_sinks:
        s2_inputs.append(mx.contiguous(sinks.astype(mx.float32)))
    out = k2(
        inputs=s2_inputs,
        grid=(32, bhl, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(bhl, D)],
        output_dtypes=[queries.dtype],
    )[0]
    return out.reshape(B, H_q, L, D)


_PATCHED_QSDPA = False


def install_quantized_flash_decode_hook() -> bool:
    """Wrap mlx_lm/mlx_vlm ``quantized_scaled_dot_product_attention`` (idempotent)."""
    global _PATCHED_QSDPA
    if _PATCHED_QSDPA:
        return True
    import importlib

    replaced: list[tuple[Any, Any]] = []

    def _wrap(orig_fn):
        if getattr(orig_fn, "_vmlx_qflash_wrapped", False):
            return orig_fn
        import inspect
        try:
            _sig_params = inspect.signature(orig_fn).parameters
            _accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values())
            _accepts_mode = _accepts_var_kw or "mode" in _sig_params
            _accepts_sinks = _accepts_var_kw or "sinks" in _sig_params
        except Exception:
            _accepts_mode = False
            _accepts_sinks = False

        def _qflash_aware_qsdpa(
            queries,
            q_keys,
            q_values,
            scale: float,
            mask,
            group_size: int = 64,
            bits: int = 8,
            mode: str = "affine",
            sinks=None,
        ):
            # Rule B: dispatch default-ON only in clock-matched winning regimes
            # (D==256 where W8D.2 beats MLX 1.15x-1.52x across 4K-128K, or long-ctx
            # T>=65536 where avoiding the [B,H,L,T] score buffer prevents OOM/thrash).
            _force = os.environ.get("VMLX_QUANTIZED_FLASH_DECODE", "1").strip().lower() == "force"
            if supports_quantized_flash_decode(
                queries,
                q_keys,
                q_values,
                mask=mask,
                group_size=group_size,
                bits=bits,
                mode=mode,
            ) and (
                _force
                or (int(queries.shape[-1]) == 256 and int(queries.shape[2]) <= 4)
                or int(q_keys[0].shape[2]) >= 65536
            ):
                return quantized_flash_decode(
                    queries,
                    q_keys,
                    q_values,
                    scale=scale,
                    mask=mask,
                    group_size=group_size,
                    bits=bits,
                    sinks=sinks,
                )
            _kw = {"scale": scale, "mask": mask, "group_size": group_size, "bits": bits}
            if _accepts_mode:
                _kw["mode"] = mode
            if sinks is not None and _accepts_sinks:
                _kw["sinks"] = sinks
            return orig_fn(queries, q_keys, q_values, **_kw)

        _qflash_aware_qsdpa._vmlx_qflash_wrapped = True
        return _qflash_aware_qsdpa

    for mod_name in ("mlx_lm.models.base", "mlx_vlm.models.base"):
        try:
            mod = importlib.import_module(mod_name)
            orig = getattr(mod, "quantized_scaled_dot_product_attention", None)
            if callable(orig):
                wrapped = _wrap(orig)
                if wrapped is not orig:
                    setattr(mod, "quantized_scaled_dot_product_attention", wrapped)
                    replaced.append((orig, wrapped))
        except Exception:
            continue

    if replaced:
        for m in list(sys.modules.values()):
            if m is None:
                continue
            cur = getattr(m, "quantized_scaled_dot_product_attention", None)
            if cur is None:
                continue
            for orig, wrapped in replaced:
                if cur is orig:
                    try:
                        setattr(m, "quantized_scaled_dot_product_attention", wrapped)
                    except Exception:
                        pass
        _PATCHED_QSDPA = True
    return _PATCHED_QSDPA


__all__ = [
    "install_quantized_flash_decode_hook",
    "quantized_flash_decode",
    "quantized_flash_decode_enabled",
    "supports_quantized_flash_decode",
]
