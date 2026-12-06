# SPDX-License-Identifier: Apache-2.0
"""Fused DeepSeek-V4.1 mHC prefill kernels (hc_mix + Sinkhorn + hc_pre + RMSNorm, hc_post, and fused post+mix+norm).

Stock DSV4.1 prefill (S > 8) materializes an FP32 copy of all 4 streams (S x 4 x 5120 x 4B = 160 MB at S=2048),
runs (S x 20480) @ (20480 x 24), Sinkhorn, _hc_pre, RMSNorm, and _hc_post separately — ~179 ms per 1024-token chunk
(~350+ ms per 2048-token chunk across 40 layers x 2 sublayers).

Here:
  1. dsv41_mhc_mix_norm_prefill: reads x [1, S, 4, D] bf16 ONCE, computes RMS(flat(x)), projects against hc_fn [24, 4*D]
     (processing TOK=2 tokens per TG so hc_fn is reused 2x in registers + L2), runs SIMD-parallel 4x4 Sinkhorn to emit
     (pre_out, post_out, comb_out), and simultaneously collapses x with the INPUT pre_mix + applies RMSNorm -> xin [1, S, D].
  2. dsv41_mhc_post_prefill: vectorized 4-element-per-thread hc_post(h, residual, post, comb) in FP32 -> BF16.
  3. dsv41_mhc_post_mix_norm_prefill: fuses attn hc_post + ffn hc_mix_norm into ONE pass — writes updated x_ffn once
     while computing ffn (xin, f_pre, f_post, f_comb) directly from the freshly expanded stream values in registers!
"""
from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

_OFF_VALUES = frozenset({"", "0", "false", "off", "no"})


def dsv41_mhc_prefill_enabled() -> bool:
    return os.environ.get("VMLX_DSV41_MHC_PREFILL", "1").strip().lower() not in _OFF_VALUES


def _tok_per_tg() -> int:
    try:
        return max(1, min(4, int(os.environ.get("VMLX_DSV41_MHC_PREFILL_TOK", "2"))))
    except ValueError:
        return 2


@lru_cache(maxsize=8)
def _mix_norm_kernel(D: int, iters: int, TOK: int, fused_post: bool):
    """Fused (optional hc_post) + hc_mix + Sinkhorn + hc_pre(prev_pre) + RMSNorm for hc=4, TOK tokens/TG."""
    F = 4 * D
    TH = 512
    assert D % TH == 0 and F % TH == 0 and TOK <= TH // 32
    PER_D = D // TH  # 10 for D=5120
    PER_F = F // TH  # 40 for D=5120

    if fused_post:
        # Expand (h_prev, post_prev, comb_prev) into streams x -> xo in registers and write xo once!
        # Element index inside token k: s in [0..3], d = tid + j * TH (j in 0..PER_D-1).
        load_block = f"""
    float v[{TOK}][{PER_F}];
    for (uint k = 0; k < {TOK}u; ++k) {{
        const bool ok = t0 + k < nr;
        const uint tk = ok ? (t0 + k) : 0u;
        device const T* st = streams + (size_t)tk * {F}u;
        device const T* hp = h_prev + (size_t)tk * {D}u;
        device T* xo_p = xo + (size_t)tk * {F}u;
        float pv[4], cb[16];
        for (uint s = 0; s < 4u; ++s) pv[s] = ok ? post_prev[(size_t)tk * 4u + s] : 0.0f;
        for (uint i = 0; i < 16u; ++i) cb[i] = ok ? comb_prev[(size_t)tk * 16u + i] : 0.0f;
        float ss = 0.0f;
        for (uint j = 0; j < {PER_D}u; ++j) {{
            const uint d = tid + j * {TH}u;
            const float hv = ok ? (float)hp[d] : 0.0f;
            float r0 = ok ? (float)st[0u * {D}u + d] : 0.0f;
            float r1 = ok ? (float)st[1u * {D}u + d] : 0.0f;
            float r2 = ok ? (float)st[2u * {D}u + d] : 0.0f;
            float r3 = ok ? (float)st[3u * {D}u + d] : 0.0f;
            for (uint s = 0; s < 4u; ++s) {{
                const float e = (cb[0u * 4u + s] * r0 + cb[1u * 4u + s] * r1)
                              + (cb[2u * 4u + s] * r2 + cb[3u * 4u + s] * r3);
                const T out_v = static_cast<T>(pv[s] * hv + e);
                if (ok) xo_p[s * {D}u + d] = out_v;
                const float fv = ok ? (float)out_v : 0.0f;
                v[k][s * {PER_D}u + j] = fv;
                ss += fv * fv;
            }}
        }}
        ss = simd_sum(ss);
        if (lane == 0u) red[k][sg][0] = ss;
    }}
"""
        collapse_read = f"v[k][s * {PER_D}u + j]"
    else:
        load_block = f"""
    float v[{TOK}][{PER_F}];
    for (uint k = 0; k < {TOK}u; ++k) {{
        const bool ok = t0 + k < nr;
        const uint tk = ok ? (t0 + k) : 0u;
        device const T* st = streams + (size_t)tk * {F}u;
        float ss = 0.0f;
        for (uint s = 0; s < 4u; ++s) {{
            for (uint j = 0; j < {PER_D}u; ++j) {{
                const uint d = tid + j * {TH}u;
                const float fv = ok ? (float)st[s * {D}u + d] : 0.0f;
                v[k][s * {PER_D}u + j] = fv;
                ss += fv * fv;
            }}
        }}
        ss = simd_sum(ss);
        if (lane == 0u) red[k][sg][0] = ss;
    }}
"""
        collapse_read = f"v[k][s * {PER_D}u + j]"

    src = f"""
    const uint t0 = threadgroup_position_in_grid.x * {TOK}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nr = (uint)n_rows[0];
    threadgroup float red[{TOK}][{TH // 32}][24];
    threadgroup float mix[{TOK}][24];
    threadgroup float pre_v[{TOK}][4], post_v[{TOK}][4], mat[{TOK}][16];
    threadgroup float scal[{TOK}][2];
    {load_block}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {TOK}u) {{
        float tot = 0.0f;
        for (uint g = 0; g < {TH // 32}u; ++g) tot += red[tid][g][0];
        scal[tid][0] = metal::precise::rsqrt(tot / {float(F)!r}f + rms_eps[0]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[{TOK}];
    for (uint k = 0; k < {TOK}u; ++k) inv[k] = scal[k][0];
    float acc[{TOK}][24];
    for (uint k = 0; k < {TOK}u; ++k) for (uint r = 0; r < 24u; ++r) acc[k][r] = 0.0f;
    for (uint s = 0; s < 4u; ++s) {{
        for (uint j = 0; j < {PER_D}u; ++j) {{
            const uint f = s * {D}u + tid + j * {TH}u;
            const uint vi = s * {PER_D}u + j;
            float xv[{TOK}];
            for (uint k = 0; k < {TOK}u; ++k) xv[k] = v[k][vi] * inv[k];
            for (uint r = 0; r < 24u; ++r) {{
                const float w = hc_fn[(size_t)r * {F}u + f];
                for (uint k = 0; k < {TOK}u; ++k) acc[k][r] = fma(xv[k], w, acc[k][r]);
            }}
        }}
    }}
    for (uint k = 0; k < {TOK}u; ++k) for (uint r = 0; r < 24u; ++r) {{
        float p = simd_sum(acc[k][r]);
        if (lane == 0u) red[k][sg][r] = p;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {TOK * 24}u) {{
        const uint k = tid / 24u, r = tid % 24u;
        float tot = 0.0f;
        for (uint g = 0; g < {TH // 32}u; ++g) tot += red[k][g][r];
        mix[k][r] = tot;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < {TOK}u) {{
        const uint k = sg;
        const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2], eps = sink_eps[0];
        if (lane < 4u) {{
            pre_v[k][lane] = 1.0f / (1.0f + metal::precise::exp(-(mix[k][lane] * s0 + hc_base[lane]))) + eps;
            post_v[k][lane] = 2.0f / (1.0f + metal::precise::exp(-(mix[k][4u + lane] * s1 + hc_base[4u + lane])));
        }}
        const uint e = lane & 15u;
        float item = mix[k][8u + e] * s2 + hc_base[8u + e];
        float m = metal::max(item, simd_shuffle_xor(item, 1u));
        m = metal::max(m, simd_shuffle_xor(m, 2u));
        float ex = metal::precise::exp(item - m);
        float rs = ex + simd_shuffle_xor(ex, 1u);
        rs = rs + simd_shuffle_xor(rs, 2u);
        float c = ex / rs + eps;
        float cs = c + simd_shuffle_xor(c, 4u);
        cs = cs + simd_shuffle_xor(cs, 8u);
        c = c / (cs + eps);
        for (uint it = 1u; it < {iters}u; ++it) {{
            rs = c + simd_shuffle_xor(c, 1u);
            rs = rs + simd_shuffle_xor(rs, 2u);
            c = c / (rs + eps);
            cs = c + simd_shuffle_xor(c, 4u);
            cs = cs + simd_shuffle_xor(cs, 8u);
            c = c / (cs + eps);
        }}
        if (lane < 16u) mat[k][lane] = c;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < {TOK}u; ++k) {{
        if (t0 + k < nr) {{
            if (tid < 4u) {{
                pre_out[(size_t)(t0 + k) * 4u + tid] = pre_v[k][tid];
                post_out[(size_t)(t0 + k) * 4u + tid] = post_v[k][tid];
            }}
            if (tid < 16u) comb_out[(size_t)(t0 + k) * 16u + tid] = mat[k][tid];
        }}
    }}
    // Collapse x using the INPUT pre_in (previous sublayer's pre) + RMSNorm (matching DSV4.1 Block.__call__).
    float xc[{TOK}][{PER_D}];
    for (uint k = 0; k < {TOK}u; ++k) {{
        const bool ok = t0 + k < nr;
        const uint tk = ok ? (t0 + k) : 0u;
        float pin[4];
        for (uint s = 0; s < 4u; ++s) pin[s] = ok ? pre_in[(size_t)tk * 4u + s] : 0.0f;
        float s2 = 0.0f;
        for (uint j = 0; j < {PER_D}u; ++j) {{
            float a = 0.0f;
            for (uint s = 0; s < 4u; ++s) a += pin[s] * {collapse_read};
            const float c_bf = (float)static_cast<T>(a);
            xc[k][j] = c_bf;
            s2 += c_bf * c_bf;
        }}
        s2 = simd_sum(s2);
        if (lane == 0u) red[k][sg][0] = s2;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {TOK}u) {{
        float tot = 0.0f;
        for (uint g = 0; g < {TH // 32}u; ++g) tot += red[tid][g][0];
        scal[tid][1] = metal::precise::rsqrt(tot / {float(D)!r}f + norm_eps[0]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < {TOK}u; ++k) {{
        if (t0 + k >= nr) continue;
        const float rstd = scal[k][1];
        for (uint j = 0; j < {PER_D}u; ++j) {{
            const uint d = tid + j * {TH}u;
            normalized[(size_t)(t0 + k) * {D}u + d] = static_cast<T>((xc[k][j] * rstd) * (float)norm_weight[d]);
        }}
    }}
"""
    in_names = ["streams", "pre_in", "hc_fn", "hc_base", "hc_scale", "rms_eps", "sink_eps", "norm_weight", "norm_eps", "n_rows"]
    out_names = ["pre_out", "post_out", "comb_out", "normalized"]
    if fused_post:
        in_names = in_names + ["h_prev", "post_prev", "comb_prev"]
        out_names = ["xo"] + out_names
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_mhc_{'post_' if fused_post else ''}mix_norm_d{D}_i{iters}_t{TOK}",
        input_names=in_names,
        output_names=out_names,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _post_kernel(D: int):
    """Vectorized 4-element-per-thread hc_post(h, residual, post, comb) -> new_streams [1, S, 4, D] bf16."""
    assert D % 4 == 0
    D4 = D // 4
    src = f"""
    const uint gid = thread_position_in_grid.x;
    const uint t = gid / {D4}u;
    const uint d4 = gid - t * {D4}u;
    if (t >= (uint)n_rows[0]) return;
    const uint d0 = d4 * 4u;
    device const T* hp = h + (size_t)t * {D}u + d0;
    device const T* rp = residual + (size_t)t * {4 * D}u + d0;
    device T* op = out_s + (size_t)t * {4 * D}u + d0;
    float pv[4], cb[16];
    for (uint s = 0; s < 4u; ++s) pv[s] = post[(size_t)t * 4u + s];
    for (uint i = 0; i < 16u; ++i) cb[i] = comb[(size_t)t * 16u + i];
    float hv[4];
    float r0[4], r1[4], r2[4], r3[4];
    for (uint i = 0; i < 4u; ++i) {{
        hv[i] = (float)hp[i];
        r0[i] = (float)rp[0u * {D}u + i];
        r1[i] = (float)rp[1u * {D}u + i];
        r2[i] = (float)rp[2u * {D}u + i];
        r3[i] = (float)rp[3u * {D}u + i];
    }}
    for (uint s = 0; s < 4u; ++s) {{
        const float c0 = cb[0u * 4u + s], c1 = cb[1u * 4u + s], c2 = cb[2u * 4u + s], c3 = cb[3u * 4u + s];
        const float ps = pv[s];
        for (uint i = 0; i < 4u; ++i) {{
            const float e = (c0 * r0[i] + c1 * r1[i]) + (c2 * r2[i] + c3 * r3[i]);
            op[s * {D}u + i] = static_cast<T>(ps * hv[i] + e);
        }}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_mhc_post_d{D}",
        input_names=["h", "residual", "post", "comb", "n_rows"],
        output_names=["out_s"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


def dsv41_mhc_mix_norm_prefill(
    streams: mx.array,
    pre_in: mx.array,
    hc_fn: mx.array,
    hc_scale: mx.array,
    hc_base: mx.array,
    norm_weight: mx.array,
    norm_eps: float,
    rms_eps: float,
    sink_eps: float,
    iters: int,
):
    """(streams [1,S,4,D], pre_in [1,S,4]) -> (pre_out, post_out, comb_out, normalized [1,S,D]) or None."""
    if not dsv41_mhc_prefill_enabled():
        return None
    if streams.ndim != 4 or streams.shape[0] != 1 or streams.shape[2] != 4:
        return None
    if streams.dtype not in (mx.bfloat16, mx.float16):
        return None
    S, D = int(streams.shape[1]), int(streams.shape[3])
    if S < 2 or D % 512 != 0 or tuple(hc_fn.shape) != (24, 4 * D) or norm_weight.shape != (D,):
        return None
    tok = _tok_per_tg() if S >= 2 else 1
    n_tg = (S + tok - 1) // tok
    kern = _mix_norm_kernel(D, int(iters), tok, False)
    ins = [
        streams,
        pre_in.astype(mx.float32),
        hc_fn.astype(mx.float32),
        hc_base.astype(mx.float32),
        hc_scale.astype(mx.float32),
        mx.array([float(rms_eps)], dtype=mx.float32),
        mx.array([float(sink_eps)], dtype=mx.float32),
        norm_weight.astype(streams.dtype),
        mx.array([float(norm_eps)], dtype=mx.float32),
        mx.array([S], dtype=mx.int32),
    ]
    pre_out, post_out, comb_out, normalized = kern(
        inputs=ins,
        template=[("T", streams.dtype)],
        grid=(n_tg * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, S, 4), (1, S, 4), (1, S, 4, 4), (1, S, D)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, streams.dtype],
    )
    return pre_out, post_out, comb_out, normalized


def dsv41_mhc_post_mix_norm_prefill(
    h_prev: mx.array,
    residual: mx.array,
    post_prev: mx.array,
    comb_prev: mx.array,
    pre_in: mx.array,
    hc_fn: mx.array,
    hc_scale: mx.array,
    hc_base: mx.array,
    norm_weight: mx.array,
    norm_eps: float,
    rms_eps: float,
    sink_eps: float,
    iters: int,
):
    """Fused hc_post(h_prev, residual, post_prev, comb_prev) -> xo + hc_mix_norm(xo, pre_in, ...) in ONE pass!"""
    if not dsv41_mhc_prefill_enabled():
        return None
    if residual.ndim != 4 or residual.shape[0] != 1 or residual.shape[2] != 4:
        return None
    if residual.dtype not in (mx.bfloat16, mx.float16) or h_prev.dtype != residual.dtype:
        return None
    S, D = int(residual.shape[1]), int(residual.shape[3])
    if S < 2 or D % 512 != 0 or tuple(hc_fn.shape) != (24, 4 * D) or norm_weight.shape != (D,):
        return None
    tok = _tok_per_tg() if S >= 2 else 1
    n_tg = (S + tok - 1) // tok
    kern = _mix_norm_kernel(D, int(iters), tok, True)
    ins = [
        residual,
        pre_in.astype(mx.float32),
        hc_fn.astype(mx.float32),
        hc_base.astype(mx.float32),
        hc_scale.astype(mx.float32),
        mx.array([float(rms_eps)], dtype=mx.float32),
        mx.array([float(sink_eps)], dtype=mx.float32),
        norm_weight.astype(residual.dtype),
        mx.array([float(norm_eps)], dtype=mx.float32),
        mx.array([S], dtype=mx.int32),
        h_prev,
        post_prev.astype(mx.float32),
        comb_prev.astype(mx.float32),
    ]
    xo, pre_out, post_out, comb_out, normalized = kern(
        inputs=ins,
        template=[("T", residual.dtype)],
        grid=(n_tg * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, S, 4, D), (1, S, 4), (1, S, 4), (1, S, 4, 4), (1, S, D)],
        output_dtypes=[residual.dtype, mx.float32, mx.float32, mx.float32, residual.dtype],
    )
    return xo, pre_out, post_out, comb_out, normalized


def dsv41_mhc_post_prefill(h: mx.array, residual: mx.array, post: mx.array, comb: mx.array):
    """Vectorized hc_post(h [1,S,D], residual [1,S,4,D], post [1,S,4], comb [1,S,4,4]) -> [1,S,4,D]."""
    if not dsv41_mhc_prefill_enabled():
        return None
    if residual.ndim != 4 or residual.shape[0] != 1 or residual.shape[2] != 4:
        return None
    if residual.dtype not in (mx.bfloat16, mx.float16) or h.dtype != residual.dtype:
        return None
    S, D = int(residual.shape[1]), int(residual.shape[3])
    if S < 1 or D % 4 != 0 or h.shape != (1, S, D):
        return None
    n_threads = S * (D // 4)
    return _post_kernel(D)(
        inputs=[h, residual, post.astype(mx.float32), comb.astype(mx.float32), mx.array([S], dtype=mx.int32)],
        template=[("T", residual.dtype)],
        grid=(n_threads, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, S, 4, D)],
        output_dtypes=[residual.dtype],
    )[0]
