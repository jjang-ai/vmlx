"""GLM-5.3 absorbed-MLA decode attention, dense or DSA-indexed, in two dispatches (2026-10-10).

Decode (one query token) attends 64 absorbed query heads (rank 512) to the shared latent cache. The stock path casts
the latent (dense) or a gathered copy of the selected rows (sparse DSA, 2048 rows) to fp32 every step and runs SDPA
with a materialized mask: fp32 accumulation is REQUIRED (bf16 accumulation over the 512-dim contraction drifts into
repetition loops), the fp32 copies are not. Here bf16 latent rows are read in place, by index, and accumulated in fp32:

  partial: threadgroup = 8 heads (one simdgroup each, 16 rank dims per lane) x one split of SPLIT rows; online softmax
           (m, l, acc[512]) per (split, head). Rows are latent[indices[r]] (dense: r), masked by valid[r] and
           indices[r] <= q_pos, exactly the stock mask.
  combine: per head, rescale the split partials by exp(m_s - M), sum, divide, store in the query dtype.
Same formula as mx.fast.scaled_dot_product_attention in fp32; summation order differs.
VMLX_GLM5_MLA_DECODE_ATTN=0 restores the stock SDPA path.
"""
from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

SPLIT = 128
_OBSERVED = 0


def _split() -> int:
    return int(os.environ.get("VMLX_GLM5_MLA_SPLIT", str(SPLIT)))


def mla_decode_attn_requested() -> bool:
    return os.environ.get("VMLX_GLM5_MLA_DECODE_ATTN", "1").strip().lower() not in {"", "0", "false", "off", "no"}


@lru_cache(maxsize=32)
def _partial(k_rank: int, v_rank: int, indexed: bool, split_rows: int = SPLIT, multi_q: bool = False):
    assert k_rank % 32 == 0 and v_rank % 32 == 0
    k_per = k_rank // 32
    v_per = v_rank // 32
    same_kv = (k_rank == v_rank) and (not multi_q)
    row = "(uint)indices[r]" if indexed else "r"
    if indexed:
        ok = "(valid[r] && (int)indices[r] <= q_pos[0])"
    elif multi_q:
        ok = "((int)r <= (past_len + (int)q_row))"
    else:
        ok = "true"
    v_load = (
        f"for (uint j = 0; j < {v_per}u; ++j) acc[j] = acc[j] * c + p * kv[j];"
        if k_rank == v_rank
        else f"device const T* vr = v_latent + (size_t)({row}) * {v_rank}u + lane * {v_per}u; for (uint j = 0; j < {v_per}u; ++j) acc[j] = acc[j] * c + p * (float)vr[j];"
    )
    q_row_decl = "const uint q_row = threadgroup_position_in_grid.z;" if multi_q else "const uint q_row = 0u;"
    past_decl = "const int past_len = meta[3]; const uint n_q = (uint)meta[4];" if multi_q else "const uint n_q = 1u;"
    q_idx = "((size_t)q_row * n_heads + h)" if multi_q else "(size_t)h"
    o_idx = "(((size_t)q_row * n_splits + split) * n_heads + h)" if multi_q else "((size_t)split * n_heads + h)"
    src = f"""
    const uint split = threadgroup_position_in_grid.x;
    const uint hg = threadgroup_position_in_grid.y;
    {q_row_decl}
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint h = hg * 8u + sg;
    const uint n_heads = (uint)meta[0], n_rows = (uint)meta[1], n_splits = (uint)meta[2];
    {past_decl}
    if (h >= n_heads || q_row >= n_q) return;
    const float scale = sc[0];
    float qv[{k_per}], acc[{v_per}];
    for (uint j = 0; j < {k_per}u; ++j) qv[j] = (float)q[{q_idx} * {k_rank}u + lane * {k_per}u + j] * scale;
    for (uint j = 0; j < {v_per}u; ++j) acc[j] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    const uint r0 = split * {split_rows}u, r1 = min(r0 + {split_rows}u, n_rows);
    for (uint r = r0; r < r1; ++r) {{
        if (!({ok})) continue;
        device const T* lr = latent + (size_t)({row}) * {k_rank}u + lane * {k_per}u;
        float kv[{k_per}];
        float d = 0.0f;
        for (uint j = 0; j < {k_per}u; ++j) {{ kv[j] = (float)lr[j]; d += qv[j] * kv[j]; }}
        d = simd_sum(d);
        float mn = max(m, d);
        float c = metal::exp(m - mn), p = metal::exp(d - mn);
        l = l * c + p;
        {v_load}
        m = mn;
    }}
    const size_t o = {o_idx};
    for (uint j = 0; j < {v_per}u; ++j) pacc[o * {v_rank}u + lane * {v_per}u + j] = acc[j];
    if (lane == 0u) {{ pm[o] = m; pl[o] = l; }}
"""
    in_names = ["q", "latent"] + ([] if k_rank == v_rank else ["v_latent"]) + ["sc", "meta"] + (["indices", "valid", "q_pos"] if indexed else [])
    return mx.fast.metal_kernel(
        name=f"vmlx_glm5_mla_decode_partial_kr{k_rank}_vr{v_rank}_s{split_rows}_{'idx' if indexed else ('mq' if multi_q else 'dense')}",
        input_names=in_names,
        output_names=["pm", "pl", "pacc"], header="#include <metal_stdlib>\nusing namespace metal;\n", source=src)


@lru_cache(maxsize=8)
def _combine(v_rank: int, multi_q: bool = False):
    q_decl = "const uint q_row = threadgroup_position_in_grid.y;" if multi_q else "const uint q_row = 0u;"
    base = "((size_t)q_row * n_splits + s) * n_heads + h" if multi_q else "(size_t)s * n_heads + h"
    out_idx = "((size_t)q_row * n_heads + h) * " if multi_q else "(size_t)h * "
    src = f"""
    const uint h = threadgroup_position_in_grid.x;
    {q_decl}
    const uint d = thread_index_in_threadgroup;
    const uint n_heads = (uint)meta[0], n_splits = (uint)meta[2];
    float M = -INFINITY;
    for (uint s = 0; s < n_splits; ++s) M = max(M, pm[{base}]);
    float L = 0.0f, a = 0.0f;
    for (uint s = 0; s < n_splits; ++s) {{
        const size_t o = {base};
        float w = (pm[o] == -INFINITY) ? 0.0f : metal::exp(pm[o] - M);
        L += pl[o] * w;
        a += pacc[o * {v_rank}u + d] * w;
    }}
    out[{out_idx}{v_rank}u + d] = (T)(L > 0.0f ? (a / L) : 0.0f);
"""
    return mx.fast.metal_kernel(name=f"vmlx_glm5_mla_decode_combine_vr{v_rank}{'_mq' if multi_q else ''}", input_names=["pm", "pl", "pacc", "meta"],
                                output_names=["out"], header="#include <metal_stdlib>\nusing namespace metal;\n", source=src)


def glm5_mla_decode_attn(
    q_eff,
    latent,
    scale: float,
    indices=None,
    valid=None,
    q_pos: int | None = None,
    *,
    v_latent=None,
    past_len: int | None = None,
):
    """Absorbed-MLA in-place bf16/fp16 decode & multi-row causal verify (T=1..16, symmetric or asymmetric K/V).

    q_eff: (1, H, T, K_R), latent: (1, 1, N, K_R), optional v_latent: (1, 1, N, V_R) [defaults to latent].
    Returns attended (1, H, T, V_R) in q_eff.dtype, or None when shapes are unsupported."""
    if q_eff.ndim != 4 or q_eff.shape[0] != 1 or latent.ndim != 4 or latent.shape[:2] != (1, 1):
        return None
    H, T_q, K_R = int(q_eff.shape[1]), int(q_eff.shape[2]), int(q_eff.shape[3])
    if not (1 <= T_q <= 16):
        return None
    if T_q > 1 and past_len is None:
        return None
    indexed = indices is not None
    if indexed and T_q != 1:
        return None
    v_src = latent if v_latent is None else v_latent
    if v_src.ndim != 4 or v_src.shape[:2] != (1, 1) or v_src.shape[2] != latent.shape[2]:
        return None
    V_R = int(v_src.shape[3])
    if (
        latent.shape[3] != K_R
        or K_R % 32
        or V_R % 32
        or K_R > 1024
        or V_R > 1024
        or q_eff.dtype not in (mx.bfloat16, mx.float16)
        or latent.dtype != q_eff.dtype
        or v_src.dtype != q_eff.dtype
    ):
        return None
    n = int(indices.shape[-1]) if indexed else int(latent.shape[2])
    if n == 0:
        return None
    multi_q = T_q > 1
    if multi_q and past_len is None:
        past_len = n - T_q
    sr = _split()
    splits = (n + sr - 1) // sr
    meta = mx.array([H, n, splits, int(past_len or 0), T_q], dtype=mx.int32)
    q_in = q_eff.transpose(0, 2, 1, 3).reshape(T_q * H, K_R) if multi_q else q_eff.reshape(H, K_R)
    inputs = [q_in, latent.reshape(-1, K_R)]
    if K_R != V_R:
        inputs.append(v_src.reshape(-1, V_R))
    inputs += [mx.array([scale], mx.float32), meta]
    if indexed:
        if valid is None or q_pos is None or indices.size != n:
            return None
        inputs += [indices.reshape(n).astype(mx.int32), valid.reshape(n).astype(mx.bool_), mx.array([int(q_pos)], mx.int32)]
    p_shapes = [(T_q, splits, H), (T_q, splits, H), (T_q, splits, H, V_R)] if multi_q else [(splits, H), (splits, H), (splits, H, V_R)]
    pm, pl, pacc = _partial(K_R, V_R, indexed, sr, multi_q)(
        inputs=inputs, template=[("T", q_eff.dtype)], grid=(splits * 256, (H + 7) // 8, T_q), threadgroup=(256, 1, 1),
        output_shapes=p_shapes, output_dtypes=[mx.float32] * 3)
    out = _combine(V_R, multi_q)(
        inputs=[pm, pl, pacc, meta], template=[("T", q_eff.dtype)],
        grid=(H * V_R, T_q, 1), threadgroup=(V_R, 1, 1),
        output_shapes=[(T_q, H, V_R) if multi_q else (H, V_R)], output_dtypes=[q_eff.dtype])[0]
    global _OBSERVED
    _OBSERVED += 1
    if multi_q:
        return out.reshape(1, T_q, H, V_R).transpose(0, 2, 1, 3)
    return out.reshape(1, H, 1, V_R)


__all__ = ["glm5_mla_decode_attn", "mla_decode_attn_requested"]
