# SPDX-License-Identifier: Apache-2.0
"""Fused two-stage Metal GPU sampler (small top-K + exact full-vocab top_p / min_p + Philox Gumbel-max).

Replaces the 9-dispatch MLX sampling chain (argpartition + take + argsort +
logsumexp + exp + cumsum + where + categorical + take) with two lightweight
Metal dispatches that read the full vocabulary logits ONCE in coalesced loads:

  Stage 1 (`vmlx_sample_topk_s1`):
    128 threadgroups × 256 threads per batch row (32,768 threads, ≤10 elements
    per thread for V ≤ 327,680).  In a single DRAM pass each block computes:
      - exact block max `m_b` and exact block `sum_exp` `z_b = sum(exp(x - m_b))`
      - exact sorted block top-K `(logit, token_id)` pairs (compact ~22 KB buffer
        for V=248k, K=20 instead of multi-MB full-vocab temporaries).

  Stage 2 (`vmlx_sample_topk_s2`):
    1 threadgroup × 128 threads per batch row (1 thread per Stage-1 block):
      - exact global `M = max_b(m_b)` and `logZ = M + log(sum_b(z_b * exp(m_b - M)))`
      - exact 128-way merge to global sorted top-K `(logit, id)`
      - exact `min_p` (`logit >= top0 + log(min_p)`) and full-vocab `top_p`
        nucleus filter (`cum_before < top_p`, matching `sampling.py` bit-for-bit)
      - temperature scaling + Philox-4x32-10 Gumbel-max sampling using a lazy
        GPU-side 64-bit seed (zero CPU sync).

Works on all Apple Silicon GPUs (M1–M5, standard Metal 2.4+ ops only).
Opt-out for A/B diagnostics: ``VMLX_FAST_GPU_SAMPLER=0``.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional

import mlx.core as mx

FAST_GPU_SAMPLER_MAX_VOCAB = 327680
FAST_GPU_SAMPLER_MAX_TOP_K = 64
_N_BLOCKS = 128
_TG_S1 = 256
_MAX_ELEMS_PER_THREAD = (FAST_GPU_SAMPLER_MAX_VOCAB + _N_BLOCKS * _TG_S1 - 1) // (_N_BLOCKS * _TG_S1)  # 10

_DTYPE_TO_MSL = {
    mx.bfloat16: "bfloat16_t",
    mx.float16: "half",
    mx.float32: "float",
}


def fast_gpu_sampler_enabled() -> bool:
    return os.environ.get("VMLX_FAST_GPU_SAMPLER", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def supports_fast_gpu_sampler(vocab_size: int, top_k: int, dtype: mx.Dtype) -> bool:
    return (
        fast_gpu_sampler_enabled()
        and mx.metal.is_available()
        and dtype in _DTYPE_TO_MSL
        and 1 <= int(top_k) <= FAST_GPU_SAMPLER_MAX_TOP_K
        and 1 <= int(vocab_size) <= FAST_GPU_SAMPLER_MAX_VOCAB
    )


def supports_fast_gpu_temp_sampler(vocab_size: int, dtype: mx.Dtype) -> bool:
    return (
        fast_gpu_sampler_enabled()
        and mx.metal.is_available()
        and dtype in _DTYPE_TO_MSL
        and 1 <= int(vocab_size) <= FAST_GPU_SAMPLER_MAX_VOCAB
    )


@functools.lru_cache(maxsize=64)
def _stage1_kernel(in_dt: str, k_val: int):
    """Extract per-block (max, sum_exp) and exact sorted top-K in one DRAM pass."""
    src = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint blk = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint V = params[0];
    const uint chunk = (V + {_N_BLOCKS}u - 1u) / {_N_BLOCKS}u;
    const uint start = blk * chunk;
    const uint end = metal::min(start + chunk, V);

    const size_t row_base = (size_t)row * (size_t)V;

    float vals[{_MAX_ELEMS_PER_THREAD}];
    uint ids[{_MAX_ELEMS_PER_THREAD}];
    uint count = 0u;
    float local_max = -INFINITY;

    for (uint idx = start + tid; idx < end; idx += {_TG_S1}u) {{
      float v = float(logits[row_base + idx]);
      if (metal::isnan(v)) v = -INFINITY;
      vals[count] = v;
      ids[count] = idx;
      if (v > local_max) local_max = v;
      count++;
    }}

    // 1. Exact block max
    float sg_m = simd_max(local_max);
    threadgroup float s_red[8];
    if (lane == 0u) s_red[sgi] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float blk_max = -INFINITY;
    for (uint i = 0u; i < 8u; i++) {{
      if (s_red[i] > blk_max) blk_max = s_red[i];
    }}

    // 2. Exact block sum_exp relative to blk_max (zero extra DRAM reads)
    float local_sum = 0.0f;
    if (metal::isfinite(blk_max)) {{
      for (uint j = 0u; j < count; j++) {{
        local_sum += metal::exp(vals[j] - blk_max);
      }}
    }}
    float sg_s = simd_sum(local_sum);
    if (lane == 0u) s_red[sgi] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
      float blk_sum = 0.0f;
      for (uint i = 0u; i < 8u; i++) blk_sum += s_red[i];
      const size_t st_idx = ((size_t)row * {_N_BLOCKS}u + (size_t)blk) * 2u;
      blk_stats[st_idx] = blk_max;
      blk_stats[st_idx + 1u] = blk_sum;
    }}

    // 3. Exact sorted top-K extraction across the 256 threads in this block.
    // Track each thread's current best slot; refresh only when it wins.
    uint best_j = 0u;
    float cur_v = -INFINITY;
    uint cur_id = 0xFFFFFFFFu;
    for (uint j = 0u; j < count; j++) {{
      if (vals[j] > cur_v || (vals[j] == cur_v && ids[j] < cur_id)) {{
        cur_v = vals[j];
        cur_id = ids[j];
        best_j = j;
      }}
    }}

    threadgroup float tg_v[8];
    threadgroup uint tg_id[8];
    const size_t out_base = ((size_t)row * {_N_BLOCKS}u + (size_t)blk) * {k_val}u;

    for (uint k = 0u; k < {k_val}u; k++) {{
      // SIMD argmax with deterministic lowest-id tie break
      float bv = cur_v;
      uint bid = cur_id;
      for (uint off = 16u; off > 0u; off >>= 1) {{
        float ov = simd_shuffle_down(bv, off);
        uint oid = simd_shuffle_down(bid, off);
        if (ov > bv || (ov == bv && oid < bid)) {{
          bv = ov;
          bid = oid;
        }}
      }}
      if (lane == 0u) {{
        tg_v[sgi] = bv;
        tg_id[sgi] = bid;
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float win_v = tg_v[0];
      uint win_id = tg_id[0];
      for (uint i = 1u; i < 8u; i++) {{
        if (tg_v[i] > win_v || (tg_v[i] == win_v && tg_id[i] < win_id)) {{
          win_v = tg_v[i];
          win_id = tg_id[i];
        }}
      }}
      if (tid == 0u) {{
        blk_vals[out_base + k] = win_v;
        blk_ids[out_base + k] = win_id;
      }}
      if (cur_id == win_id && win_id != 0xFFFFFFFFu) {{
        vals[best_j] = -INFINITY;
        cur_v = -INFINITY;
        cur_id = 0xFFFFFFFFu;
        for (uint j = 0u; j < count; j++) {{
          if (vals[j] > cur_v || (vals[j] == cur_v && ids[j] < cur_id)) {{
            cur_v = vals[j];
            cur_id = ids[j];
            best_j = j;
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_sample_topk_s1_{in_dt}_k{k_val}",
        input_names=["logits", "params"],
        output_names=["blk_stats", "blk_vals", "blk_ids"],
        source=src,
    )


@functools.lru_cache(maxsize=64)
def _stage2_kernel(k_val: int):
    """128-way parallel merge + exact full-vocab top_p / min_p + Philox-4x32-10 Gumbel-max."""
    header = """
    inline float philox_u01(uint c0, uint c1, uint k0, uint k1) {
      uint x0 = c0, x1 = c1, x2 = 0x9E3779B9u, x3 = 0xBB67AE85u;
      uint key0 = k0, key1 = k1;
      for (uint r = 0u; r < 10u; r++) {
        uint hi0 = metal::mulhi(0xD2511F53u, x0);
        uint lo0 = 0xD2511F53u * x0;
        uint hi1 = metal::mulhi(0xCD9E8D57u, x2);
        uint lo1 = 0xCD9E8D57u * x2;
        uint nx0 = hi1 ^ x1 ^ key0;
        uint nx1 = lo1;
        uint nx2 = hi0 ^ x3 ^ key1;
        uint nx3 = lo0;
        x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
      }
      // Map to strictly open (0, 1) in float32 using top 24 bits
      return (float(x0 >> 9) + 0.5f) * (1.0f / 8388608.0f);
    }
    """
    src = f"""
    const uint tid = thread_index_in_threadgroup; // 0..127 (one per Stage-1 block)
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup; // 0..3
    const uint row = threadgroup_position_in_grid.y;

    const float inv_temp = fparams[0];
    const float top_p = fparams[1];
    const float log_min_p = fparams[2]; // -INFINITY when min_p == 0

    // 1. Exact global max M and global logsumexp logZ across 128 blocks
    const size_t st_idx = ((size_t)row * {_N_BLOCKS}u + (size_t)tid) * 2u;
    const float bm = blk_stats[st_idx];
    const float bs = blk_stats[st_idx + 1u];

    float sg_m = simd_max(bm);
    threadgroup float s_red[4];
    if (lane == 0u) s_red[sgi] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = s_red[0];
    for (uint i = 1u; i < 4u; i++) {{
      if (s_red[i] > M) M = s_red[i];
    }}

    float scaled_s = metal::isfinite(bm) && metal::isfinite(M) ? (bs * metal::exp(bm - M)) : 0.0f;
    float sg_s = simd_sum(scaled_s);
    if (lane == 0u) s_red[sgi] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float Z = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float logZ = M + metal::log(metal::max(Z, 1e-38f));

    // 2. 128-way merge to global exact sorted top-K
    const size_t blk_base = ((size_t)row * {_N_BLOCKS}u + (size_t)tid) * {k_val}u;
    uint pos = 0u;
    float cur_v = blk_vals[blk_base];
    uint cur_id = blk_ids[blk_base];

    threadgroup float tg_v[4];
    threadgroup uint tg_id[4];
    threadgroup float top_v[{k_val}];
    threadgroup uint top_id[{k_val}];

    for (uint k = 0u; k < {k_val}u; k++) {{
      float bv = cur_v;
      uint bid = cur_id;
      for (uint off = 16u; off > 0u; off >>= 1) {{
        float ov = simd_shuffle_down(bv, off);
        uint oid = simd_shuffle_down(bid, off);
        if (ov > bv || (ov == bv && oid < bid)) {{
          bv = ov;
          bid = oid;
        }}
      }}
      if (lane == 0u) {{
        tg_v[sgi] = bv;
        tg_id[sgi] = bid;
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float win_v = tg_v[0];
      uint win_id = tg_id[0];
      for (uint i = 1u; i < 4u; i++) {{
        if (tg_v[i] > win_v || (tg_v[i] == win_v && tg_id[i] < win_id)) {{
          win_v = tg_v[i];
          win_id = tg_id[i];
        }}
      }}
      if (tid == 0u) {{
        top_v[k] = win_v;
        top_id[k] = win_id;
      }}
      if (cur_id == win_id && win_id != 0xFFFFFFFFu) {{
        pos++;
        if (pos < {k_val}u) {{
          cur_v = blk_vals[blk_base + pos];
          cur_id = blk_ids[blk_base + pos];
        }} else {{
          cur_v = -INFINITY;
          cur_id = 0xFFFFFFFFu;
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // 3. Apply exact min_p + full-vocab top_p nucleus filter + Philox Gumbel-max
    if (tid == 0u) {{
      const uint k0 = seed[0];
      const uint k1 = seed[1];
      const float max_v = top_v[0];
      const float min_p_floor = metal::isfinite(log_min_p) ? (max_v + log_min_p) : -INFINITY;
      const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);

      float cum = 0.0f;
      float best_g = -INFINITY;
      uint chosen = top_id[0];

      for (uint k = 0u; k < {k_val}u; k++) {{
        const uint id = top_id[k];
        if (id == 0xFFFFFFFFu) break;
        const float lv = top_v[k];
        if (!metal::isfinite(lv)) break;
        const float prob = metal::exp(lv - logZ);
        const bool pass_min_p = (k == 0u) || (lv >= min_p_floor);
        const bool pass_top_p = (k == 0u) || (!use_top_p) || (cum < top_p);
        cum += prob;
        if (!pass_min_p || !pass_top_p) continue;
        const float u = philox_u01(row, k, k0, k1);
        const float g = lv * inv_temp - metal::log(-metal::log(u));
        if (g > best_g) {{
          best_g = g;
          chosen = id;
        }}
      }}
      out_tokens[row] = chosen;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_sample_topk_s2_k{k_val}",
        input_names=["blk_stats", "blk_vals", "blk_ids", "fparams", "seed"],
        output_names=["out_tokens"],
        source=src,
        header=header,
    )


_V_PARAM_CACHE: dict[int, mx.array] = {}
_FPARAM_CACHE: dict[tuple[float, float, float], mx.array] = {}


def _get_v_param(v: int) -> mx.array:
    arr = _V_PARAM_CACHE.get(v)
    if arr is None:
        arr = mx.array([v], dtype=mx.uint32)
        mx.eval(arr)
        if len(_V_PARAM_CACHE) < 64:
            _V_PARAM_CACHE[v] = arr
    return arr


def _get_fparams(inv_temp: float, top_p: float, log_min_p: float) -> mx.array:
    key = (inv_temp, top_p, log_min_p)
    arr = _FPARAM_CACHE.get(key)
    if arr is None:
        arr = mx.array([inv_temp, top_p, log_min_p], dtype=mx.float32)
        mx.eval(arr)
        if len(_FPARAM_CACHE) < 128:
            _FPARAM_CACHE[key] = arr
    return arr


def fast_gpu_sample_top_k(
    logits: mx.array,
    *,
    temp: float,
    top_k: int,
    top_p: float = 0.0,
    min_p: float = 0.0,
    seed_u32: Optional[mx.array] = None,
) -> mx.array:
    """Fused two-stage Metal GPU top-K (+ exact full-vocab top_p / min_p) sampler.

    Args:
        logits: Raw logits of shape ``(..., V)`` in bf16, fp16, or fp32.
        temp: Positive sampling temperature.
        top_k: Bounded top-K in ``[1, 64]``.
        top_p: Nucleus threshold in ``[0, 1]`` (0 or >=1 disables).
        min_p: Relative probability floor in ``[0, 1)`` (0 disables).
        seed_u32: Optional shape-``(2,)`` ``uint32`` array for Philox key; if
            omitted, drawn lazily from MLX's default GPU PRNG with zero sync.

    Returns:
        Sampled token IDs of shape ``logits.shape[:-1]`` with dtype ``uint32``.
    """
    orig_shape = logits.shape[:-1]
    V = int(logits.shape[-1])
    B = max(1, logits.size // V)
    k = min(int(top_k), V)
    x2 = logits.reshape(B, V)
    in_dt = _DTYPE_TO_MSL[x2.dtype]

    params = _get_v_param(V)
    s1 = _stage1_kernel(in_dt, k)
    blk_stats, blk_vals, blk_ids = s1(
        inputs=[x2, params],
        grid=(_N_BLOCKS * _TG_S1, B, 1),
        threadgroup=(_TG_S1, 1, 1),
        output_shapes=[(B, _N_BLOCKS, 2), (B, _N_BLOCKS, k), (B, _N_BLOCKS, k)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32],
    )

    log_min_p = math.log(min_p) if (0.0 < float(min_p) < 1.0) else -float("inf")
    fparams = _get_fparams(1.0 / float(temp), float(top_p or 0.0), log_min_p)
    if seed_u32 is None:
        seed_u32 = mx.random.randint(0, 0x7FFFFFFF, shape=(2,), dtype=mx.uint32)
    else:
        seed_u32 = seed_u32.reshape(2).astype(mx.uint32)

    s2 = _stage2_kernel(k)
    out = s2(
        inputs=[blk_stats, blk_vals, blk_ids, fparams, seed_u32],
        grid=(_N_BLOCKS, B, 1),
        threadgroup=(_N_BLOCKS, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.uint32],
    )[0]
    return out.reshape(orig_shape)


_PHILOX_HEADER = """
    inline float philox_u01(uint c0, uint c1, uint k0, uint k1) {
      uint x0 = c0, x1 = c1, x2 = 0x9E3779B9u, x3 = 0xBB67AE85u;
      uint key0 = k0, key1 = k1;
      for (uint r = 0u; r < 10u; r++) {
        uint hi0 = metal::mulhi(0xD2511F53u, x0);
        uint lo0 = 0xD2511F53u * x0;
        uint hi1 = metal::mulhi(0xCD9E8D57u, x2);
        uint lo1 = 0xCD9E8D57u * x2;
        uint nx0 = hi1 ^ x1 ^ key0;
        uint nx1 = lo1;
        uint nx2 = hi0 ^ x3 ^ key1;
        uint nx3 = lo0;
        x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
      }
      return (float(x0 >> 9) + 0.5f) * (1.0f / 8388608.0f);
    }
"""


@functools.lru_cache(maxsize=16)
def _temp_stage1_kernel(in_dt: str):
    """Single-pass full-vocab Philox Gumbel-max per block (zero exp/logsumexp)."""
    src = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint blk = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint V = params[0];
    const float inv_temp = fparams[0];
    const uint k0 = seed[0];
    const uint k1 = seed[1];

    const uint chunk = (V + {_N_BLOCKS}u - 1u) / {_N_BLOCKS}u;
    const uint start = blk * chunk;
    const uint end = metal::min(start + chunk, V);
    const size_t row_base = (size_t)row * (size_t)V;

    float best_g = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    for (uint idx = start + tid; idx < end; idx += {_TG_S1}u) {{
      float v = float(logits[row_base + idx]);
      if (metal::isfinite(v)) {{
        float u = philox_u01(row, idx, k0, k1);
        float g = v * inv_temp - metal::log(-metal::log(u));
        if (g > best_g || (g == best_g && idx < best_id)) {{
          best_g = g;
          best_id = idx;
        }}
      }}
    }}

    for (uint off = 16u; off > 0u; off >>= 1) {{
      float ov = simd_shuffle_down(best_g, off);
      uint oid = simd_shuffle_down(best_id, off);
      if (ov > best_g || (ov == best_g && oid < best_id)) {{
        best_g = ov;
        best_id = oid;
      }}
    }}

    threadgroup float tg_g[8];
    threadgroup uint tg_id[8];
    if (lane == 0u) {{
      tg_g[sgi] = best_g;
      tg_id[sgi] = best_id;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
      float wg = tg_g[0];
      uint wid = tg_id[0];
      for (uint i = 1u; i < 8u; i++) {{
        if (tg_g[i] > wg || (tg_g[i] == wg && tg_id[i] < wid)) {{
          wg = tg_g[i];
          wid = tg_id[i];
        }}
      }}
      const size_t out_idx = (size_t)row * {_N_BLOCKS}u + (size_t)blk;
      blk_g[out_idx] = wg;
      blk_id[out_idx] = wid;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"vmlx_sample_temp_s1_{in_dt}",
        input_names=["logits", "params", "fparams", "seed"],
        output_names=["blk_g", "blk_id"],
        source=src,
        header=_PHILOX_HEADER,
    )


@functools.lru_cache(maxsize=4)
def _temp_stage2_kernel():
    """128-way SIMD argmax over per-block Gumbel winners."""
    src = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const size_t idx = (size_t)row * {_N_BLOCKS}u + (size_t)tid;
    float best_g = blk_g[idx];
    uint best_id = blk_id[idx];

    for (uint off = 16u; off > 0u; off >>= 1) {{
      float ov = simd_shuffle_down(best_g, off);
      uint oid = simd_shuffle_down(best_id, off);
      if (ov > best_g || (ov == best_g && oid < best_id)) {{
        best_g = ov;
        best_id = oid;
      }}
    }}

    threadgroup float tg_g[4];
    threadgroup uint tg_id[4];
    if (lane == 0u) {{
      tg_g[sgi] = best_g;
      tg_id[sgi] = best_id;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {{
      float wg = tg_g[0];
      uint wid = tg_id[0];
      for (uint i = 1u; i < 4u; i++) {{
        if (tg_g[i] > wg || (tg_g[i] == wg && tg_id[i] < wid)) {{
          wg = tg_g[i];
          wid = tg_id[i];
        }}
      }}
      out_tokens[row] = (wid == 0xFFFFFFFFu) ? 0u : wid;
    }}
    """
    return mx.fast.metal_kernel(
        name="vmlx_sample_temp_s2",
        input_names=["blk_g", "blk_id"],
        output_names=["out_tokens"],
        source=src,
    )


def fast_gpu_sample_temp(
    logits: mx.array,
    *,
    temp: float,
    seed_u32: Optional[mx.array] = None,
) -> mx.array:
    """Single-pass Metal Philox Gumbel-max sampler for exact pure-temperature categorical sampling.

    Mathematically identical to ``categorical(logits / temp)`` (and shift-invariant
    so works identically on raw logits or log-probabilities), reading the full
    vocabulary from DRAM only ONCE with zero ``logsumexp`` or intermediate vocab arrays.
    """
    orig_shape = logits.shape[:-1]
    V = int(logits.shape[-1])
    B = max(1, logits.size // V)
    x2 = mx.contiguous(logits.reshape(B, V))
    in_dt = _DTYPE_TO_MSL[x2.dtype]

    params = _get_v_param(V)
    fparams = _get_fparams(1.0 / float(temp), 0.0, -float("inf"))
    if seed_u32 is None:
        seed_u32 = mx.random.randint(0, 0x7FFFFFFF, shape=(2,), dtype=mx.uint32)
    else:
        seed_u32 = seed_u32.reshape(2).astype(mx.uint32)

    s1 = _temp_stage1_kernel(in_dt)
    blk_g, blk_id = s1(
        inputs=[x2, params, fparams, seed_u32],
        grid=(_N_BLOCKS * _TG_S1, B, 1),
        threadgroup=(_TG_S1, 1, 1),
        output_shapes=[(B, _N_BLOCKS), (B, _N_BLOCKS)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    s2 = _temp_stage2_kernel()
    out = s2(
        inputs=[blk_g, blk_id],
        grid=(_N_BLOCKS, B, 1),
        threadgroup=(_N_BLOCKS, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.uint32],
    )[0]
    return out.reshape(orig_shape)
