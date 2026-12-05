"""One-dispatch hyper-connection mix for Qwen3.8 Flash-Next (qwen4_exp) GatedResidual.

What it replaces (``GatedResidual._forward_normed`` after the fused down/inject GEMV):

    combined   = W_inj @ normed                       # [S, R + C]   (kept: one GEMV, row-invariant)
    mix        = combined[..., :R]                     # R = hc_lowrank = 320
    injection  = combined[..., R:]                     # C = hc_count  = 4
    s          = silu(mix / C)                         # fp16 per op
    up         = sigmoid(W_up @ s)                     # W_up [C*H, R], H = hidden = 2560
    mixed      = mean_g( up[g*H + d] * normed[g*H + d] ) over g = 0..C-1      -> [S, H]
    inject_w   = 2 * sigmoid(injection / C)                                    -> [S, C]

That tail is ~12 dependent MLX launches per call (take x2, divide, silu, GEMV, sigmoid, astype, multiply, mean, astype, divide,
sigmoid, multiply) on tiny tensors, so it is latency-bound, not bandwidth-bound (measured 2026-10-05: quantizing the HC weights to
q8/q6/q4 gave no speedup and cost 6-17 % top-1 agreement; rejected). This module computes the whole tail in ONE Metal dispatch.

Kernel layout: grid = (32 * H, S); one SIMD group per output column d of one row r. Each lane recomputes its slice of s (10 of 320
values, from the row's combined[:R]) — cheaper than a second dispatch. For each stream g the 32 lanes dot W_up[g*H + d, :] with s
(fp32 accumulation, simd_sum), lane 0 applies the per-op fp16 rounding of the original graph:
    dot -> half (GEMV output dtype)  ->  sigmoid computed in float, rounded once to half (MLX 0.32.3 sigmoid)
    -> half product with normed  ->  float sum over the C streams -> / C -> half
Lanes of the SIMD group with d == 0 also write inject_w = half(2 * half(sigmoid(half(inj / C)))).

Exactness contract: NOT bit-identical to the composed MLX graph (the up-GEMV reduction order differs from MLX's GEMV), so it changes
fp16 rounding of `mixed` by at most a few ULP. It IS row-invariant (every row is computed by the same code independent of S), and it
is used for decode (S=1) and native-MTP verify rows (S<=8) alike, so greedy Adaptive == AR is preserved. Quality is gated by
teacher-forced top-1 agreement / KL against the stock path on every supported bundle before the default may change.

Eligibility (else ``None`` -> stock path): Apple GPU, float16/bfloat16 activations, dense same-dtype W_up of shape [C*H, R],
R % 32 == 0, rows 1..8, C == 4. ``VMLX_QWEN4_HC_FUSED_MIX`` default ON; ``=0`` restores the composed graph.

Proof (M5 Max, MLX 0.32.3, 2026-10-05): in-process S=1 decode 4M 19.36 -> 18.17 ms, JANGH4 20.39 -> 19.16, Allosaurus 17.14 ->
15.90 (+6-8 % tok/s); served Adaptive at matched GPU clock 4M prose 57.7 -> 61.8, easy code 96.1 -> 99.5, JANGH4 prose
55.6 -> 57.5 / 56.2 -> 57.5, code 79.4 -> 83.2 / 82.9 -> 84.8; greedy Adaptive == AR 10/10 on 4M and JANGH4; distance to a float32
reference of the same tail equal to the stock graph's (closer in 4/6 prose/code cells).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import mlx.core as mx

logger = logging.getLogger(__name__)

_MAX_ROWS = 16
_STATUS = {"calls": 0, "q_calls": 0, "rejected": None, "observed": False, "q_observed": False}


def hc_fused_mix_requested() -> bool:
    return os.environ.get("VMLX_QWEN4_HC_FUSED_MIX", "1").strip().lower() not in {"0", "false", "no", "off"}


_SOURCE = r"""
    // threadgroup = (256, 1, 1) = 8 simdgroups handling 8 output columns d.
    // Cooperatively compute s_tg[ROWS][R] ONCE per threadgroup in TG SRAM
    // (<= 8 KB for ROWS=16, R=256) so register pressure stays < 32 regs/thread!
    uint lane = thread_index_in_simdgroup;
    uint lid = thread_position_in_threadgroup.x;
    uint d = thread_position_in_grid.x / 32u;
    constexpr uint Z_STRIDE = HAS_INJ ? (R + C) : R;
    constexpr uint PER_LANE = R / 32u;

    threadgroup T s_tg[ROWS * R];
    const uint total_s = (uint)ROWS * (uint)R;
    for (uint idx = lid; idx < total_s; idx += 256u) {
        uint r = idx / (uint)R;
        uint k = idx % (uint)R;
        T t = T(combined[(size_t)r * Z_STRIDE + k] / T(C));
        T sg = T(1.0f / (1.0f + metal::precise::exp(-float(t))));
        s_tg[idx] = T(t * sg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= H) return;

    float acc[ROWS];
    for (uint r = 0u; r < (uint)ROWS; ++r) acc[r] = 0.0f;

    for (uint g = 0u; g < C; ++g) {
        const device T* wrow = w_up + ((size_t)g * H + d) * R;
        float wv[PER_LANE];
        for (uint j = 0u; j < PER_LANE; ++j) {
            wv[j] = float(wrow[lane + 32u * j]);
        }
        for (uint r = 0u; r < (uint)ROWS; ++r) {
            const threadgroup T* sr = s_tg + r * (uint)R;
            float dot = 0.0f;
            for (uint j = 0u; j < PER_LANE; ++j) {
                dot = fma(wv[j], float(sr[lane + 32u * j]), dot);
            }
            dot = simd_sum(dot);
            T up = T(dot);
            T sg = T(1.0f / (1.0f + metal::precise::exp(-float(up))));
            const device T* nr = normed + (size_t)r * (C * H);
            T prod = T(sg * nr[(size_t)g * H + d]);
            acc[r] += float(prod);
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < (uint)ROWS; ++r) {
            mixed[(size_t)r * H + d] = T(acc[r] / float(C));
        }
    }
    if (HAS_INJ && d == 0u && lane < C) {
        for (uint r = 0u; r < (uint)ROWS; ++r) {
            const device T* zr = combined + (size_t)r * Z_STRIDE;
            T t = T(zr[R + lane] / T(C));
            T sg = T(1.0f / (1.0f + metal::precise::exp(-float(t))));
            inject[(size_t)r * C + lane] = T(T(2.0f) * sg);
        }
    }
"""


_Q_SOURCE = r"""
    // Affine quantized W_up (bits=4 or 8, group_size=32, 64, or 128, R % GS == 0).
    // Works for ANY R divisible by GS (e.g. R=256 Qwen4-35B, R=320 Allosaurus/Flash-Next!).
    // threadgroup = (256, 1, 1) = 8 simdgroups handling 8 output columns d.
    // Cooperatively computes s_tg[ROWS][R] ONCE per TG -> zero register spill at ROWS=1..16!
    uint lane = thread_index_in_simdgroup;
    uint lid = thread_position_in_threadgroup.x;
    uint d = thread_position_in_grid.x / 32u;
    constexpr uint Z_STRIDE = HAS_INJ ? (R + C) : R;
    constexpr uint PACK_WORDS = (R * BITS) / 32u;
    constexpr uint GROUPS = R / GS;
    constexpr uint VALS_PER_WORD = 32u / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;

    threadgroup T s_tg[ROWS * R];
    const uint total_s = (uint)ROWS * (uint)R;
    for (uint idx = lid; idx < total_s; idx += 256u) {
        uint r = idx / (uint)R;
        uint k = idx % (uint)R;
        T t = T(combined[(size_t)r * Z_STRIDE + k] / T(C));
        T sg = T(1.0f / (1.0f + metal::precise::exp(-float(t))));
        s_tg[idx] = T(t * sg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= H) return;

    float acc[ROWS];
    for (uint r = 0u; r < (uint)ROWS; ++r) acc[r] = 0.0f;

    for (uint g = 0u; g < C; ++g) {
        size_t row_idx = (size_t)g * H + d;
        const device uint32_t* wrow = w_up + row_idx * PACK_WORDS;
        const device ST* srow = w_scales + row_idx * GROUPS;
        const device ST* brow = w_biases + row_idx * GROUPS;

        float dot_r[ROWS];
        for (uint r = 0u; r < (uint)ROWS; ++r) dot_r[r] = 0.0f;

        // Coalesced word-strided walk: each 32-bit word holds VALS_PER_WORD contiguous
        // elements inside one quantization group (GS >= 32 is always a multiple of 4 and 8).
        for (uint widx = lane; widx < PACK_WORDS; widx += 32u) {
            uint k0 = widx * VALS_PER_WORD;
            uint grp = k0 / (uint)GS;
            float sc = float(srow[grp]);
            float bi = float(brow[grp]);
            uint32_t w = wrow[widx];
            float wv[VALS_PER_WORD];
            for (uint item = 0u; item < VALS_PER_WORD; ++item) {
                wv[item] = fma(sc, float((w >> (BITS * item)) & MASK), bi);
            }
            for (uint r = 0u; r < (uint)ROWS; ++r) {
                const threadgroup T* sr = s_tg + r * (uint)R + k0;
                float p = dot_r[r];
                for (uint item = 0u; item < VALS_PER_WORD; ++item) {
                    p = fma(float(sr[item]), wv[item], p);
                }
                dot_r[r] = p;
            }
        }
        for (uint r = 0u; r < (uint)ROWS; ++r) {
            float dot = simd_sum(dot_r[r]);
            T up = T(dot);
            T sg = T(1.0f / (1.0f + metal::precise::exp(-float(up))));
            const device T* nr = normed + (size_t)r * (C * H);
            T prod = T(sg * nr[(size_t)g * H + d]);
            acc[r] += float(prod);
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < (uint)ROWS; ++r) {
            mixed[(size_t)r * H + d] = T(acc[r] / float(C));
        }
    }
    if (HAS_INJ && d == 0u && lane < C) {
        for (uint r = 0u; r < (uint)ROWS; ++r) {
            const device T* zr = combined + (size_t)r * Z_STRIDE;
            T t = T(zr[R + lane] / T(C));
            T sg = T(1.0f / (1.0f + metal::precise::exp(-float(t))));
            inject[(size_t)r * C + lane] = T(T(2.0f) * sg);
        }
    }
"""


@lru_cache(maxsize=4)
def _kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_hc_mix_fused_v4",
        input_names=["combined", "normed", "w_up"],
        output_names=["mixed", "inject"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=4)
def _q_kernel():
    return mx.fast.metal_kernel(
        name="vmlx_qwen4_hc_mix_fused_quant_v4",
        input_names=["combined", "normed", "w_up", "w_scales", "w_biases"],
        output_names=["mixed", "inject"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_Q_SOURCE,
        ensure_row_contiguous=True,
    )


def _reason(combined, normed, w_up, hc_count, lowrank, hidden, *, use_combine: bool = True):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "no metal gpu"
    if hc_count != 4 or lowrank % 32 != 0:
        return f"geometry C={hc_count} R={lowrank}"
    if normed.dtype not in (mx.float16, mx.bfloat16) or combined.dtype != normed.dtype or w_up.dtype != normed.dtype:
        return f"dtype normed={normed.dtype} combined={combined.dtype} w_up={w_up.dtype}"
    if tuple(w_up.shape) != (hc_count * hidden, lowrank):
        return f"w_up shape {tuple(w_up.shape)}"
    expected_z = lowrank + hc_count if use_combine else lowrank
    if normed.shape[-1] != hc_count * hidden or combined.shape[-1] != expected_z:
        return "feature widths"
    rows = 1
    for dim in normed.shape[:-1]:
        rows *= int(dim)
    if not 1 <= rows <= _MAX_ROWS:
        return f"rows={rows}"
    return None


def _q_reason(combined, normed, w_up_mod, hc_count, lowrank, hidden, *, use_combine: bool = True):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return "no metal gpu"
    if hc_count != 4 or lowrank % 32 != 0:
        return f"geometry C={hc_count} R={lowrank}"
    if normed.dtype not in (mx.float16, mx.bfloat16) or combined.dtype != normed.dtype:
        return f"dtype normed={normed.dtype} combined={combined.dtype}"
    if getattr(w_up_mod, "mode", "affine") != "affine" or "bias" in w_up_mod:
        return "non-affine or biased"
    bits = int(getattr(w_up_mod, "bits", -1))
    gs = int(getattr(w_up_mod, "group_size", -1))
    if bits not in (4, 8) or gs not in (32, 64, 128):
        return f"quant bits={bits} gs={gs}"
    if lowrank % gs != 0 or (lowrank * bits) % 32 != 0:
        return f"lane alignment R={lowrank} bits={bits} gs={gs}"
    w = w_up_mod.weight
    sc = w_up_mod.scales
    bi = getattr(w_up_mod, "biases", None)
    if (
        bi is None
        or w.dtype != mx.uint32
        or sc.dtype not in (mx.float16, mx.bfloat16)
        or bi.dtype != sc.dtype
    ):
        return "quant tensor dtypes"
    if tuple(w.shape) != (hc_count * hidden, lowrank * bits // 32):
        return f"w_up shape {tuple(w.shape)}"
    if tuple(sc.shape) != (hc_count * hidden, lowrank // gs) or bi.shape != sc.shape:
        return "scales/biases shape"
    expected_z = lowrank + hc_count if use_combine else lowrank
    if normed.shape[-1] != hc_count * hidden or combined.shape[-1] != expected_z:
        return "feature widths"
    rows = 1
    for dim in normed.shape[:-1]:
        rows *= int(dim)
    if not 1 <= rows <= _MAX_ROWS:
        return f"rows={rows}"
    return None


def hc_mix_fused(
    combined,
    normed,
    w_up,
    *,
    hc_count: int,
    lowrank: int,
    hidden: int,
    use_combine: bool = True,
):
    """Return (mixed [..., H], inject_w [..., C]) (or (mixed, None)) from one Metal dispatch, or None."""
    reason = _reason(combined, normed, w_up, hc_count, lowrank, hidden, use_combine=use_combine)
    if reason is not None:
        if _STATUS["rejected"] != reason:
            _STATUS["rejected"] = reason
            logger.info("Qwen4 fused HC mix not used: %s", reason)
        return None
    lead = normed.shape[:-1]
    rows = 1
    for dim in lead:
        rows *= int(dim)
    z_width = lowrank + hc_count if use_combine else lowrank
    mixed, inject = _kernel()(
        inputs=[combined.reshape(rows, z_width), normed.reshape(rows, hc_count * hidden), w_up],
        template=[
            ("T", normed.dtype),
            ("H", hidden),
            ("R", lowrank),
            ("C", hc_count),
            ("ROWS", rows),
            ("HAS_INJ", 1 if use_combine else 0),
        ],
        grid=(32 * hidden, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc_count)],
        output_dtypes=[normed.dtype, normed.dtype],
    )
    _STATUS["calls"] += 1
    if not _STATUS["observed"]:
        _STATUS["observed"] = True
        logger.info("Qwen4 fused HC mix active: H=%d R=%d C=%d dtype=%s rows<=%d", hidden, lowrank, hc_count, normed.dtype, _MAX_ROWS)
    return (
        mixed.reshape(*lead, hidden),
        inject.reshape(*lead, hc_count) if use_combine else None,
    )


def hc_mix_fused_quantized(
    combined,
    normed,
    w_up_mod,
    *,
    hc_count: int,
    lowrank: int,
    hidden: int,
    use_combine: bool = True,
):
    """Affine-quantized (q4/q8 g32/g64) one-dispatch HC mix tail, or None."""
    reason = _q_reason(combined, normed, w_up_mod, hc_count, lowrank, hidden, use_combine=use_combine)
    if reason is not None:
        if _STATUS["rejected"] != reason:
            _STATUS["rejected"] = reason
            logger.info("Qwen4 fused quantized HC mix not used: %s", reason)
        return None
    lead = normed.shape[:-1]
    rows = 1
    for dim in lead:
        rows *= int(dim)
    z_width = lowrank + hc_count if use_combine else lowrank
    bits = int(w_up_mod.bits)
    gs = int(w_up_mod.group_size)
    mixed, inject = _q_kernel()(
        inputs=[
            combined.reshape(rows, z_width),
            normed.reshape(rows, hc_count * hidden),
            w_up_mod.weight,
            w_up_mod.scales,
            w_up_mod.biases,
        ],
        template=[
            ("T", normed.dtype),
            ("ST", w_up_mod.scales.dtype),
            ("H", hidden),
            ("R", lowrank),
            ("C", hc_count),
            ("BITS", bits),
            ("GS", gs),
            ("ROWS", rows),
            ("HAS_INJ", 1 if use_combine else 0),
        ],
        grid=(32 * hidden, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc_count)],
        output_dtypes=[normed.dtype, normed.dtype],
    )
    _STATUS["q_calls"] += 1
    if not _STATUS["q_observed"]:
        _STATUS["q_observed"] = True
        logger.info(
            "Qwen4 fused quantized HC mix active: H=%d R=%d C=%d q%d/g%d dtype=%s rows<=%d",
            hidden, lowrank, hc_count, bits, gs, normed.dtype, _MAX_ROWS,
        )
    return (
        mixed.reshape(*lead, hidden),
        inject.reshape(*lead, hc_count) if use_combine else None,
    )


def hc_mix_fused_status() -> dict:
    return {"requested": hc_fused_mix_requested(), **_STATUS}
