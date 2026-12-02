# SPDX-License-Identifier: Apache-2.0
"""One-dispatch Ling-3.0 / Ling-3.2 KDA decode middle:
conv + l2norm + clamped-softplus decay gate + recurrent update + gated RMSNorm.

Replaces ~19 dependent dispatches per KDA layer during batch-one decode over
all 35 KDA layers of Ling-3.2-Air (~665 GPU dispatches eliminated per token):
  phase 1 (384 threads): q/k/v short conv (W=4) + silu, rounded to T,
           shifted conv states; clamped-softplus decay gate
           g = max(-exp(A_log) * softplus(f_raw + dt_bias), lower_bound)
           and beta = sigmoid(b_raw);
  phase 2 (512 threads = 128 value columns x 4 key slices): S' = S * exp(g)
           read once coalesced along V; S_new = S' + beta * k * (v - kS')
           written once; o = (q * K^-0.5) . S_new;
  phase 3: gated RMSNorm o * rsqrt(mean(o^2) + eps) * o_norm * sigmoid(gate).

Set VMLX_LING3_FUSED_KDA_DECODE=0 to fall back to the multi-dispatch path.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

_OBSERVED = 0


def fused_ling3_kda_decode_requested() -> bool:
    return os.environ.get("VMLX_LING3_FUSED_KDA_DECODE", "1").strip().lower() not in {
        "",
        "0",
        "false",
        "off",
        "no",
    }


@lru_cache(maxsize=8)
def _kernel(H: int, K: int, W: int, lower_bound: float | None, rms_eps: float):
    assert K == 128 and W >= 2
    C = H * K
    clamp_stmt = (
        f"g = metal::max(g, {float(lower_bound)!r}f);"
        if lower_bound is not None
        else ""
    )
    lb_tag = "none" if lower_bound is None else str(float(lower_bound)).replace("-", "m").replace(".", "p")
    src = f"""
    const uint h = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float qv[{K}], kv[{K}], vv[{K}], eg[{K}];
    threadgroup float red[16][3];
    threadgroup float scal[4];
    threadgroup float pA[4][{K}], pB[4][{K}];
    threadgroup float ov[{K}];

    // ---- phase 1: conv (+silu, rounded to T) + clamped-softplus decay gate
    if (tid < {3 * K}u) {{
        const uint which = tid / {K}u;           // 0 q, 1 k, 2 v
        const uint i = tid % {K}u;
        const uint c = h * {K}u + i;
        device const T* tok = which == 0u ? q_tok : (which == 1u ? k_tok : v_tok);
        device const T* st = which == 0u ? q_state : (which == 1u ? k_state : v_state);
        device const T* wt = which == 0u ? q_w : (which == 1u ? k_w : v_w);
        device T* nx = which == 0u ? q_next : (which == 1u ? k_next : v_next);
        float acc = 0.0f;
        for (uint tap = 0; tap < {W - 1}u; ++tap)
            acc += (float)st[(size_t)tap * {C}u + c] * (float)wt[(size_t)c * {W}u + tap];
        float cur = (float)tok[c];
        acc += cur * (float)wt[(size_t)c * {W}u + {W - 1}u];
        for (uint tap = 0; tap < {W - 2}u; ++tap)
            nx[(size_t)tap * {C}u + c] = st[(size_t)(tap + 1u) * {C}u + c];
        nx[(size_t){W - 2}u * {C}u + c] = tok[c];
        float y = (float)(T)(acc / (1.0f + metal::exp(-acc)));
        if (which == 0u) qv[i] = y; else if (which == 1u) kv[i] = y; else vv[i] = y;
    }} else {{
        const uint i = tid - {3 * K}u;          // 0..127: Ling clamped-softplus decay gate
        const uint c = h * {K}u + i;
        float f = (float)f_raw[c] + (float)dt_bias[c];
        float sp = metal::log(1.0f + metal::exp(-metal::abs(f))) + metal::max(f, 0.0f);
        float g = -metal::exp((float)A_log[h]) * sp;
        {clamp_stmt}
        eg[i] = metal::exp(g);
        if (i == 0u) scal[0] = 1.0f / (1.0f + metal::exp(-(float)b_raw[h]));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // sums q.q, k.k, q.k (threads 0..127, 4 simdgroups)
    if (tid < {K}u) {{
        float a = qv[tid], b = kv[tid];
        float s0 = simd_sum(a * a), s1 = simd_sum(b * b), s2 = simd_sum(a * b);
        if (lane == 0u) {{ red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {{
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (uint j = 0; j < {K // 32}u; ++j) {{ s0 += red[j][0]; s1 += red[j][1]; s2 += red[j][2]; }}
        float iq = metal::rsqrt(s0 + 1e-6f), ik = metal::rsqrt(s1 + 1e-6f);
        scal[1] = iq * {float(K ** -0.5)!r}f;
        scal[2] = ik;
        scal[3] = s2 * iq * {float(K ** -0.5)!r}f * ik;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 2: recurrent update; thread = (value column vi, key slice ks)
    const uint vi = tid % {K}u;
    const uint ks = tid / {K}u;                 // 0..3
    const float qs = scal[1], kn = scal[2], beta = scal[0];
    float Sd[32];
    float a_part = 0.0f, b_part = 0.0f;
    const size_t sbase = (size_t)h * {K * K}u;
    for (uint j = 0; j < 32u; ++j) {{
        const uint kk = ks * 32u + j;
        float s = state[sbase + (size_t)kk * {K}u + vi] * eg[kk];
        Sd[j] = s;
        a_part += kv[kk] * kn * s;
        b_part += qv[kk] * qs * s;
    }}
    pA[ks][vi] = a_part; pB[ks][vi] = b_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kS = pA[0][vi] + pA[1][vi] + pA[2][vi] + pA[3][vi];
    const float corr = vv[vi] - kS;
    for (uint j = 0; j < 32u; ++j) {{
        const uint kk = ks * 32u + j;
        next_state[sbase + (size_t)kk * {K}u + vi] = Sd[j] + beta * kv[kk] * kn * corr;
    }}
    if (ks == 0u) ov[vi] = (pB[0][vi] + pB[1][vi] + pB[2][vi] + pB[3][vi]) + beta * corr * scal[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 3: gated RMSNorm over the head
    if (tid < {K}u) {{
        float o = ov[tid];
        float s = simd_sum(o * o);
        if (lane == 0u) red[sg][0] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < {K}u) {{
        float s = 0.0f;
        for (uint j = 0; j < {K // 32}u; ++j) s += red[j][0];
        float inv = metal::rsqrt(s / {float(K)}f + {float(rms_eps)!r}f);
        const uint c = h * {K}u + tid;
        float gte = (float)gate_raw[c];
        float y = (float)o_norm[tid] * (ov[tid] * inv) * (1.0f / (1.0f + metal::exp(-gte)));
        gated[c] = (T)y;
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vmlx_ling3_kda_fused_decode_h{H}_k{K}_w{W}_lb{lb_tag}",
        input_names=[
            "q_tok",
            "k_tok",
            "v_tok",
            "q_state",
            "k_state",
            "v_state",
            "q_w",
            "k_w",
            "v_w",
            "f_raw",
            "dt_bias",
            "A_log",
            "b_raw",
            "gate_raw",
            "o_norm",
            "state",
        ],
        output_names=["gated", "next_state", "q_next", "k_next", "v_next"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


def ling3_kda_fused_decode(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cq: mx.array | None,
    ck: mx.array | None,
    cv: mx.array | None,
    wq: mx.array,
    wk: mx.array,
    wv: mx.array,
    f_raw: mx.array,
    dt_bias: mx.array,
    A_log: mx.array,
    b_raw: mx.array,
    gate_raw: mx.array,
    o_norm: mx.array,
    state: mx.array | None,
    *,
    heads: int,
    key_dim: int,
    lower_bound: float | None,
    rms_eps: float,
    enabled: bool = True,
):
    """Return (gated [1,1,H*K], next_state, cq', ck', cv') or None to use stock path."""
    if not enabled or key_dim != 128 or state is None or cq is None or ck is None or cv is None:
        return None
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    C = heads * key_dim
    if (
        q.shape != (1, 1, C)
        or k.shape != q.shape
        or v.shape != q.shape
        or q.dtype != k.dtype
        or q.dtype != v.dtype
    ):
        return None
    if (
        q.dtype not in (mx.bfloat16, mx.float16)
        or state.dtype != mx.float32
        or tuple(state.shape) != (1, heads, key_dim, key_dim)
    ):
        return None
    if wq.ndim == 3:
        wq, wk, wv = (w_.reshape(w_.shape[0], -1) for w_ in (wq, wk, wv))
    W = int(wq.shape[1])
    if (
        tuple(wq.shape) != (C, W)
        or W < 2
        or tuple(cq.shape) != (1, W - 1, C)
        or cq.dtype != q.dtype
    ):
        return None
    if wq.dtype != q.dtype:
        wq, wk, wv = wq.astype(q.dtype), wk.astype(q.dtype), wv.astype(q.dtype)
    if f_raw.shape != (1, 1, C) or gate_raw.shape != (1, 1, C) or b_raw.shape != (1, 1, heads):
        return None
    if (
        dt_bias.size != C
        or A_log.shape != (heads,)
        or o_norm.shape != (key_dim,)
    ):
        return None

    outputs = _kernel(heads, key_dim, W, lower_bound, rms_eps)(
        inputs=[
            q,
            k,
            v,
            cq,
            ck,
            cv,
            wq,
            wk,
            wv,
            f_raw,
            dt_bias,
            A_log,
            b_raw,
            gate_raw,
            o_norm,
            state,
        ],
        template=[("T", q.dtype)],
        grid=(512 * heads, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, C), tuple(state.shape), tuple(cq.shape), tuple(ck.shape), tuple(cv.shape)],
        output_dtypes=[q.dtype, mx.float32, q.dtype, q.dtype, q.dtype],
    )
    global _OBSERVED
    _OBSERVED += 1
    return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]


def ling3_kda_fused_decode_status() -> dict[str, object]:
    return {
        "requested": fused_ling3_kda_decode_requested(),
        "observed_calls": _OBSERVED,
    }
