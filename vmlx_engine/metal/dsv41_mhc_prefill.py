# SPDX-License-Identifier: Apache-2.0
"""Fused NAX-backed DeepSeek-V4.1 mHC prefill kernels (S >= 2) + fused prefill router top-k.

Why:
  1. Scalar-TOK=2 mHC prefill re-read the 1.97 MB `hc_fn [24, 20480]` matrix 1,024 times per
     sublayer (~161 GB/chunk of L2/SLC traffic + 128-reg spills -> ~94 ms/2K chunk on M5 Ultra).
     Here: one vectorized `vec<T, 4>` coalesced pass computes `(optional hc_post -> xo) +
     inv_rms[S] + hc_pre + RMSNorm -> normalized`, followed by ONE MLX native NAX GEMM reading
     `hc_fn` once per sublayer + 1-thread/token exact Sinkhorn split.
  2. Prefill router (`S > 8`) in stock DSV4.1 cast `xf` and `gate.weight [384, 5120]` to FP32
     and ran 7 separate ops + full `argpartition` (~39.6 ms/2K chunk across 40L). Using native
     BF16 NAX GEMM + 1-dispatch Metal fused `sqrt(softplus(logits)) + bias + top-k + norm`
     cuts prefill routing to ~5 ms across 40L.
"""
from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

_OFF_VALUES = frozenset({"", "0", "false", "off", "no"})


def dsv41_mhc_prefill_enabled() -> bool:
    return os.environ.get("VMLX_DSV41_MHC_PREFILL", "1").strip().lower() not in _OFF_VALUES


@lru_cache(maxsize=8)
def _rms_collapse_norm_kernel(D: int, fused_post: bool):
    """One 256-thread TG per token with coalesced vec4 loads/stores:
    (optional hc_post -> xo) + flat inv_rms + hc_pre + RMSNorm -> normalized."""
    F = 4 * D
    TH = 256
    assert D % (TH * 4) == 0 and F % (TH * 4) == 0
    D4 = D // 4       # 1280 for D=5120
    PER_V4 = D4 // TH  # 5 vec4s (20 elems) per thread

    if fused_post:
        body = f"""
    const uint t = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    if (t >= (uint)n_rows[0]) return;

    threadgroup float red_f[8];
    threadgroup float red_c[8];
    threadgroup float rstd_sh[1];

    const device vec<T, 4>* st4 = (const device vec<T, 4>*)(streams + (size_t)t * {F}u);
    const device vec<T, 4>* hp4 = (const device vec<T, 4>*)(h_prev + (size_t)t * {D}u);
    device vec<T, 4>* xo4 = (device vec<T, 4>*)(xo + (size_t)t * {F}u);

    float pv[4], cb[16], pin[4];
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {{
        pv[s] = post_prev[(size_t)t * 4u + s];
        pin[s] = pre_in[(size_t)t * 4u + s];
    }}
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) cb[i] = comb_prev[(size_t)t * 16u + i];

    float4 xc[{PER_V4}];
    float ss_flat = 0.0f;
    float ss_col = 0.0f;
    #pragma unroll
    for (uint j = 0; j < {PER_V4}u; ++j) {{
        const uint d4 = tid + j * {TH}u;
        const float4 hv = float4(hp4[d4]);
        const float4 r0 = float4(st4[0u * {D4}u + d4]);
        const float4 r1 = float4(st4[1u * {D4}u + d4]);
        const float4 r2 = float4(st4[2u * {D4}u + d4]);
        const float4 r3 = float4(st4[3u * {D4}u + d4]);
        float4 a = float4(0.0f);
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {{
            const float4 e = (cb[0u * 4u + s] * r0 + cb[1u * 4u + s] * r1)
                           + (cb[2u * 4u + s] * r2 + cb[3u * 4u + s] * r3);
            const vec<T, 4> out_v = vec<T, 4>(pv[s] * hv + e);
            xo4[s * {D4}u + d4] = out_v;
            const float4 fv = float4(out_v);
            ss_flat += dot(fv, fv);
            a = fma(float4(pin[s]), fv, a);
        }}
        const float4 c_bf = float4(vec<T, 4>(a));
        xc[j] = c_bf;
        ss_col += dot(c_bf, c_bf);
    }}
    ss_flat = simd_sum(ss_flat);
    ss_col = simd_sum(ss_col);
    if (lane == 0u) {{ red_f[sg] = ss_flat; red_c[sg] = ss_col; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        float tf = 0.0f, tc = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {{ tf += red_f[g]; tc += red_c[g]; }}
        inv_rms[t] = metal::precise::rsqrt(tf / {float(F)!r}f + rms_eps[0]);
        rstd_sh[0] = metal::precise::rsqrt(tc / {float(D)!r}f + norm_eps[0]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 rstd = float4(rstd_sh[0]);
    const device vec<T, 4>* nw4 = (const device vec<T, 4>*)norm_weight;
    device vec<T, 4>* norm4 = (device vec<T, 4>*)(normalized + (size_t)t * {D}u);
    #pragma unroll
    for (uint j = 0; j < {PER_V4}u; ++j) {{
        const uint d4 = tid + j * {TH}u;
        norm4[d4] = vec<T, 4>((xc[j] * rstd) * float4(nw4[d4]));
    }}
"""
        in_names = ["streams", "pre_in", "rms_eps", "norm_weight", "norm_eps", "n_rows", "h_prev", "post_prev", "comb_prev"]
        out_names = ["xo", "inv_rms", "normalized"]
    else:
        body = f"""
    const uint t = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    if (t >= (uint)n_rows[0]) return;

    threadgroup float red_f[8];
    threadgroup float red_c[8];
    threadgroup float rstd_sh[1];

    const device vec<T, 4>* st4 = (const device vec<T, 4>*)(streams + (size_t)t * {F}u);
    float pin[4];
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) pin[s] = pre_in[(size_t)t * 4u + s];

    float4 xc[{PER_V4}];
    float ss_flat = 0.0f;
    float ss_col = 0.0f;
    #pragma unroll
    for (uint j = 0; j < {PER_V4}u; ++j) {{
        const uint d4 = tid + j * {TH}u;
        const float4 r0 = float4(st4[0u * {D4}u + d4]);
        const float4 r1 = float4(st4[1u * {D4}u + d4]);
        const float4 r2 = float4(st4[2u * {D4}u + d4]);
        const float4 r3 = float4(st4[3u * {D4}u + d4]);
        ss_flat += dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
        const float4 a = fma(float4(pin[0]), r0, fma(float4(pin[1]), r1, fma(float4(pin[2]), r2, float4(pin[3]) * r3)));
        const float4 c_bf = float4(vec<T, 4>(a));
        xc[j] = c_bf;
        ss_col += dot(c_bf, c_bf);
    }}
    ss_flat = simd_sum(ss_flat);
    ss_col = simd_sum(ss_col);
    if (lane == 0u) {{ red_f[sg] = ss_flat; red_c[sg] = ss_col; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        float tf = 0.0f, tc = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {{ tf += red_f[g]; tc += red_c[g]; }}
        inv_rms[t] = metal::precise::rsqrt(tf / {float(F)!r}f + rms_eps[0]);
        rstd_sh[0] = metal::precise::rsqrt(tc / {float(D)!r}f + norm_eps[0]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 rstd = float4(rstd_sh[0]);
    const device vec<T, 4>* nw4 = (const device vec<T, 4>*)norm_weight;
    device vec<T, 4>* norm4 = (device vec<T, 4>*)(normalized + (size_t)t * {D}u);
    #pragma unroll
    for (uint j = 0; j < {PER_V4}u; ++j) {{
        const uint d4 = tid + j * {TH}u;
        norm4[d4] = vec<T, 4>((xc[j] * rstd) * float4(nw4[d4]));
    }}
"""
        in_names = ["streams", "pre_in", "rms_eps", "norm_weight", "norm_eps", "n_rows"]
        out_names = ["inv_rms", "normalized"]

    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_mhc_v4_{'post_' if fused_post else ''}rms_col_norm_d{D}",
        input_names=in_names,
        output_names=out_names,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=body,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _sinkhorn_split_kernel(iters: int):
    """Exact hc=4 Sinkhorn split from raw `mix_raw [S, 24]` * `inv_rms [S]` (1 thread per token)."""
    src = f"""
    const uint t = thread_position_in_grid.x;
    if (t >= (uint)n_rows[0]) return;
    const float ir = inv_rms[t];
    const device float* m = mix_raw + (size_t)t * 24u;
    const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2], eps = sink_eps[0];
    for (uint j = 0; j < 4u; ++j) {{
        pre_out[(size_t)t * 4u + j] = 1.0f / (1.0f + metal::precise::exp(-(m[j] * ir * s0 + hc_base[j]))) + eps;
        post_out[(size_t)t * 4u + j] = 2.0f / (1.0f + metal::precise::exp(-(m[4u + j] * ir * s1 + hc_base[4u + j])));
    }}
    float c[16];
    for (uint i = 0; i < 16u; ++i) c[i] = m[8u + i] * ir * s2 + hc_base[8u + i];
    for (uint r = 0; r < 4u; ++r) {{
        float mx_ = c[r * 4u];
        for (uint k = 1u; k < 4u; ++k) mx_ = metal::max(mx_, c[r * 4u + k]);
        float sum = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {{ c[r * 4u + k] = metal::precise::exp(c[r * 4u + k] - mx_); sum += c[r * 4u + k]; }}
        for (uint k = 0u; k < 4u; ++k) c[r * 4u + k] = c[r * 4u + k] / sum + eps;
    }}
    for (uint k = 0; k < 4u; ++k) {{
        float cs = c[k] + c[4u + k] + c[8u + k] + c[12u + k];
        for (uint r = 0; r < 4u; ++r) c[r * 4u + k] = c[r * 4u + k] / (cs + eps);
    }}
    for (uint it = 1u; it < {int(iters)}u; ++it) {{
        for (uint r = 0; r < 4u; ++r) {{
            float rs = c[r * 4u] + c[r * 4u + 1u] + c[r * 4u + 2u] + c[r * 4u + 3u];
            for (uint k = 0; k < 4u; ++k) c[r * 4u + k] = c[r * 4u + k] / (rs + eps);
        }}
        for (uint k = 0; k < 4u; ++k) {{
            float cs = c[k] + c[4u + k] + c[8u + k] + c[12u + k];
            for (uint r = 0; r < 4u; ++r) c[r * 4u + k] = c[r * 4u + k] / (cs + eps);
        }}
    }}
    for (uint i = 0; i < 16u; ++i) comb_out[(size_t)t * 16u + i] = c[i];
"""
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_mhc_sinkhorn_i{int(iters)}",
        input_names=["mix_raw", "inv_rms", "hc_scale", "hc_base", "sink_eps", "n_rows"],
        output_names=["pre_out", "post_out", "comb_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _post_kernel(D: int, has_h2: bool = False):
    """Vectorized vec4-per-thread hc_post(h [+ h2], residual, post, comb) -> new_streams [1, S, 4, D]."""
    assert D % 4 == 0
    D4 = D // 4
    if has_h2:
        h_load = (
            f"const device vec<HT, 4>* hp4 = (const device vec<HT, 4>*)(h + (size_t)t * {D}u);\n"
            f"    const device vec<H2T, 4>* h2p4 = (const device vec<H2T, 4>*)(h2 + (size_t)t * {D}u);\n"
            f"    const float4 hv = float4(vec<T, 4>(float4(hp4[d4]) + float4(h2p4[d4])));"
        )
        in_names = ["h", "h2", "residual", "post", "comb", "n_rows"]
    else:
        h_load = (
            f"const device vec<HT, 4>* hp4 = (const device vec<HT, 4>*)(h + (size_t)t * {D}u);\n"
            f"    const float4 hv = float4(vec<T, 4>(hp4[d4]));"
        )
        in_names = ["h", "residual", "post", "comb", "n_rows"]
    src = f"""
    const uint gid = thread_position_in_grid.x;
    const uint t = gid / {D4}u;
    const uint d4 = gid - t * {D4}u;
    if (t >= (uint)n_rows[0]) return;
    {h_load}
    const device vec<T, 4>* rp4 = (const device vec<T, 4>*)(residual + (size_t)t * {4 * D}u);
    device vec<T, 4>* op4 = (device vec<T, 4>*)(out_s + (size_t)t * {4 * D}u);
    float pv[4], cb[16];
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) pv[s] = post[(size_t)t * 4u + s];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) cb[i] = comb[(size_t)t * 16u + i];
    const float4 r0 = float4(rp4[0u * {D4}u + d4]);
    const float4 r1 = float4(rp4[1u * {D4}u + d4]);
    const float4 r2 = float4(rp4[2u * {D4}u + d4]);
    const float4 r3 = float4(rp4[3u * {D4}u + d4]);
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {{
        const float4 e = (cb[0u * 4u + s] * r0 + cb[1u * 4u + s] * r1)
                       + (cb[2u * 4u + s] * r2 + cb[3u * 4u + s] * r3);
        op4[s * {D4}u + d4] = vec<T, 4>(pv[s] * hv + e);
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_mhc_post_v5_d{D}_h2{int(has_h2)}",
        input_names=in_names,
        output_names=["out_s"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


_HC_FN_T_CACHE: dict[tuple[int, str], tuple[mx.array, mx.array]] = {}


def _run_mix_gemm_and_split(
    streams_4d: mx.array,
    inv_rms: mx.array,
    hc_fn: mx.array,
    hc_scale: mx.array,
    hc_base: mx.array,
    sink_eps: float,
    iters: int,
):
    S = int(streams_4d.shape[1])
    flat = streams_4d.reshape(S, -1)
    ckey = (id(hc_fn), str(flat.dtype))
    cached = _HC_FN_T_CACHE.get(ckey)
    if cached is not None and cached[0] is hc_fn:
        w_t = cached[1]
    else:
        w_t = mx.contiguous(hc_fn.astype(flat.dtype).T)
        if len(_HC_FN_T_CACHE) > 256:
            _HC_FN_T_CACHE.clear()
        _HC_FN_T_CACHE[ckey] = (hc_fn, w_t)
    mix_raw = (flat @ w_t).astype(mx.float32)
    tpg = min(256, max(32, ((S + 31) // 32) * 32))
    gx = ((S + tpg - 1) // tpg) * tpg
    pre_out, post_out, comb_out = _sinkhorn_split_kernel(int(iters))(
        inputs=[
            mix_raw,
            inv_rms,
            hc_scale.astype(mx.float32),
            hc_base.astype(mx.float32),
            mx.array([float(sink_eps)], dtype=mx.float32),
            mx.array([S], dtype=mx.int32),
        ],
        grid=(gx, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(1, S, 4), (1, S, 4), (1, S, 4, 4)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return pre_out, post_out, comb_out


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
    if S < 2 or D % 1024 != 0 or tuple(hc_fn.shape) != (24, 4 * D) or norm_weight.shape != (D,):
        return None
    inv_rms, normalized = _rms_collapse_norm_kernel(D, False)(
        inputs=[
            streams,
            pre_in.astype(mx.float32),
            mx.array([float(rms_eps)], dtype=mx.float32),
            norm_weight.astype(streams.dtype),
            mx.array([float(norm_eps)], dtype=mx.float32),
            mx.array([S], dtype=mx.int32),
        ],
        template=[("T", streams.dtype)],
        grid=(S * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S,), (1, S, D)],
        output_dtypes=[mx.float32, streams.dtype],
    )
    pre_out, post_out, comb_out = _run_mix_gemm_and_split(
        streams, inv_rms, hc_fn, hc_scale, hc_base, sink_eps, iters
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
    """Fused hc_post(h_prev, residual, post_prev, comb_prev) -> xo + hc_mix_norm(xo, pre_in, ...) via NAX GEMM!"""
    if not dsv41_mhc_prefill_enabled():
        return None
    if residual.ndim != 4 or residual.shape[0] != 1 or residual.shape[2] != 4:
        return None
    if residual.dtype not in (mx.bfloat16, mx.float16) or h_prev.dtype != residual.dtype:
        return None
    S, D = int(residual.shape[1]), int(residual.shape[3])
    if S < 2 or D % 1024 != 0 or tuple(hc_fn.shape) != (24, 4 * D) or norm_weight.shape != (D,):
        return None
    xo, inv_rms, normalized = _rms_collapse_norm_kernel(D, True)(
        inputs=[
            residual,
            pre_in.astype(mx.float32),
            mx.array([float(rms_eps)], dtype=mx.float32),
            norm_weight.astype(residual.dtype),
            mx.array([float(norm_eps)], dtype=mx.float32),
            mx.array([S], dtype=mx.int32),
            h_prev,
            post_prev.astype(mx.float32),
            comb_prev.astype(mx.float32),
        ],
        template=[("T", residual.dtype)],
        grid=(S * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, S, 4, D), (S,), (1, S, D)],
        output_dtypes=[residual.dtype, mx.float32, residual.dtype],
    )
    pre_out, post_out, comb_out = _run_mix_gemm_and_split(
        xo, inv_rms, hc_fn, hc_scale, hc_base, sink_eps, iters
    )
    return xo, pre_out, post_out, comb_out, normalized


def dsv41_mhc_post_prefill(
    h: mx.array,
    residual: mx.array,
    post: mx.array,
    comb: mx.array,
    h2: Optional[mx.array] = None,
):
    """Vectorized hc_post(h [+ h2], residual [1,S,4,D], post [1,S,4], comb [1,S,4,4]) -> [1,S,4,D]."""
    if not dsv41_mhc_prefill_enabled():
        return None
    if residual.ndim != 4 or residual.shape[0] != 1 or residual.shape[2] != 4:
        return None
    allowed_h = (mx.bfloat16, mx.float16, mx.float32)
    if residual.dtype not in (mx.bfloat16, mx.float16) or h.dtype not in allowed_h:
        return None
    S, D = int(residual.shape[1]), int(residual.shape[3])
    if S < 1 or D % 4 != 0:
        return None
    if h.shape == (S, D):
        h = h.reshape(1, S, D)
    if h.shape != (1, S, D):
        return None
    n_threads = S * (D // 4)
    if h2 is not None:
        if h2.dtype not in allowed_h:
            return None
        if h2.shape == (S, D):
            h2 = h2.reshape(1, S, D)
        if h2.shape != (1, S, D):
            return None
        return _post_kernel(D, True)(
            inputs=[h, h2, residual, post.astype(mx.float32), comb.astype(mx.float32), mx.array([S], dtype=mx.int32)],
            template=[("T", residual.dtype), ("HT", h.dtype), ("H2T", h2.dtype)],
            grid=(n_threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, S, 4, D)],
            output_dtypes=[residual.dtype],
        )[0]
    return _post_kernel(D, False)(
        inputs=[h, residual, post.astype(mx.float32), comb.astype(mx.float32), mx.array([S], dtype=mx.int32)],
        template=[("T", residual.dtype), ("HT", h.dtype)],
        grid=(n_threads, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, S, 4, D)],
        output_dtypes=[residual.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Fused prefill sqrt(softplus(logits)) + bias + top-k + normalize + scale (any S >= 1, E <= 512)
# 1 simdgroup (32 lanes) per token: each lane owns E/32 experts, selects top-k via simd_max!
# Replaces 7 ops + full argpartition (39.6 ms -> ~4 ms across 40L at S=2048!).
@lru_cache(maxsize=16)
def _route_prefill_kernel(E: int, topk: int, norm_topk: bool, per_row_bias: bool):
    assert E % 32 == 0 and E <= 512 and 1 <= topk <= 16
    PER = E // 32
    bias_load = (
        f"bias[(size_t)row * {E}u + e]" if per_row_bias else "bias[e]"
    )
    norm_block = (
        f"""
    float wsum = 0.0f;
    for (int k = 0; k < {topk}; ++k) wsum += kw[k];
    const float inv_w = scale[0] / (wsum + 1e-20f);
    for (int k = 0; k < {topk}; ++k) kw[k] *= inv_w;
"""
        if (norm_topk and topk > 1)
        else f"""
    const float sc = scale[0];
    for (int k = 0; k < {topk}; ++k) kw[k] *= sc;
"""
    )
    src = f"""
    const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (row >= (uint)n_rows[0]) return;
    const device float* lg = logits + (size_t)row * {E}u;
    float sc_raw[{PER}];
    float sc_key[{PER}];
    #pragma unroll
    for (uint i = 0; i < {PER}u; ++i) {{
        const uint e = lane + i * 32u;
        const float x = lg[e];
        const float sp = (x > 20.0f) ? x : metal::log(1.0f + metal::exp(x));
        const float s = metal::sqrt(metal::max(sp, 0.0f));
        sc_raw[i] = s;
        sc_key[i] = s + {bias_load};
    }}
    int ki[{topk}];
    float kw[{topk}];
    #pragma unroll
    for (int k = 0; k < {topk}; ++k) {{
        float best_v = -INFINITY;
        uint best_e = 0u;
        float best_r = 0.0f;
        int best_i = -1;
        #pragma unroll
        for (uint i = 0; i < {PER}u; ++i) {{
            if (sc_key[i] > best_v) {{
                best_v = sc_key[i];
                best_e = lane + i * 32u;
                best_r = sc_raw[i];
                best_i = int(i);
            }}
        }}
        const float gmax = simd_max(best_v);
        const uint cand = (best_v == gmax) ? best_e : 0xFFFFFFFFu;
        const uint win_e = simd_min(cand);
        const uint win_lane = win_e & 31u;
        const float win_r = simd_sum((lane == win_lane) ? best_r : 0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < {PER}u; ++i) {{
            if (lane == win_lane && int(i) == best_i) {{
                sc_key[i] = -INFINITY;
            }}
        }}
        ki[k] = int(win_e);
        kw[k] = win_r;
    }}
    if (lane == 0u) {{
        {norm_block}
        device int* oi = out_idx + (size_t)row * {topk}u;
        device float* ow = out_w + (size_t)row * {topk}u;
        #pragma unroll
        for (int k = 0; k < {topk}; ++k) {{
            oi[k] = ki[k];
            ow[k] = kw[k];
        }}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vmlx_dsv41_route_e{E}_k{topk}_n{int(norm_topk)}_b{int(per_row_bias)}",
        input_names=["logits", "bias", "scale", "n_rows"],
        output_names=["out_idx", "out_w"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


_ROUTE_SCALE_CACHE: dict[float, mx.array] = {}
_ROUTE_NROWS_CACHE: dict[int, mx.array] = {}


def dsv41_route_topk_prefill(
    logits: mx.array,
    bias: mx.array,
    topk: int,
    route_scale: float,
    norm_topk: bool,
):
    """Fused sqrt(softplus(logits)) + bias + top-k + normalize + scale for any S >= 1."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    if logits.ndim != 2:
        return None
    R, E = int(logits.shape[0]), int(logits.shape[1])
    if R < 1 or E % 32 != 0 or E > 512 or not (1 <= topk <= 16):
        return None
    per_row_bias = (bias.ndim == 2 and int(bias.shape[0]) == R)
    if not per_row_bias and bias.ndim != 1:
        return None
    s_key = float(route_scale)
    scale_arr = _ROUTE_SCALE_CACHE.get(s_key)
    if scale_arr is None:
        scale_arr = mx.array([s_key], dtype=mx.float32)
        if len(_ROUTE_SCALE_CACHE) < 32:
            _ROUTE_SCALE_CACHE[s_key] = scale_arr
    nrows_arr = _ROUTE_NROWS_CACHE.get(R)
    if nrows_arr is None:
        nrows_arr = mx.array([R], dtype=mx.int32)
        if len(_ROUTE_NROWS_CACHE) < 64:
            _ROUTE_NROWS_CACHE[R] = nrows_arr
    n_tg = (R + 3) // 4
    idx, w = _route_prefill_kernel(E, int(topk), bool(norm_topk), per_row_bias)(
        inputs=[
            logits if logits.dtype == mx.float32 else logits.astype(mx.float32),
            bias if bias.dtype == mx.float32 else bias.astype(mx.float32),
            scale_arr,
            nrows_arr,
        ],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, int(topk)), (R, int(topk))],
        output_dtypes=[mx.int32, mx.float32],
    )
    return idx, w
