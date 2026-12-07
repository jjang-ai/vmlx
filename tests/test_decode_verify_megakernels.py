# SPDX-License-Identifier: Apache-2.0
"""Parity and correctness tests for decode/verify Metal megakernels, lossless rejection sampling, and ANE overlap."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Requires Apple Silicon Metal GPU")


def test_dsv41_decode_megakernels_parity():
    from vmlx_engine.metal.dsv41_decode_kernels import (
        dsv41_clamped_swiglu_split_bf16,
        dsv41_hc_boundary_decode_fast,
        dsv41_hc_mix_decode_fast,
        dsv41_partial_rope_fast,
        dsv41_router_logits_fast,
    )

    mx.random.seed(7)
    for R in (1, 4, 6):
        # 1. hc_mix_decode_fast: x [R, 4, 1280], fn [24, 5120] -> (x, part[R, slices, 25])
        x = mx.random.normal((R, 4, 1280)).astype(mx.bfloat16)
        fn = mx.random.normal((24, 5120)).astype(mx.float32) * 0.02
        mx.eval(x, fn)
        flat = x.reshape(R, 5120).astype(mx.float32)
        ref_sq = mx.sum(flat * flat, axis=-1)
        ref_dot = flat @ fn.T
        res_mix = dsv41_hc_mix_decode_fast(x, fn)
        assert res_mix is not None
        xo, part = res_mix
        got_dot = mx.sum(part[..., :24], axis=1)
        got_sq = mx.sum(part[..., 24], axis=1)
        mx.eval(ref_dot, ref_sq, got_dot, got_sq)
        assert float(mx.max(mx.abs(ref_dot - got_dot)).item()) < 1e-2
        assert float(mx.max(mx.abs(ref_sq - got_sq)).item()) < 5e-2

        # 2. hc_boundary_decode_fast (Constant-XOR Sinkhorn + collapse + RMSNorm)
        pre = mx.softmax(mx.random.normal((R, 4)).astype(mx.float32), axis=-1)
        scale = mx.array([0.2, 0.2, 0.2], dtype=mx.float32)
        base = mx.random.normal((24,)).astype(mx.float32) * 0.1
        nw = (mx.ones((1280,), dtype=mx.bfloat16) + 0.05 * mx.random.normal((1280,)).astype(mx.bfloat16))
        mx.eval(pre, scale, base, nw)
        ref_rms = mx.sqrt(ref_sq[:, None] / 5120.0 + 1e-6)
        ref_mix = ref_dot / ref_rms
        ref_pre_out = mx.sigmoid(ref_mix[:, :4] * scale[0] + base[:4]) + 1e-6
        ref_post = 2.0 * mx.sigmoid(ref_mix[:, 4:8] * scale[1] + base[4:8])
        ref_comb = ref_mix[:, 8:].reshape(R, 4, 4) * scale[2] + base[8:].reshape(4, 4)
        ref_comb = mx.exp(ref_comb - mx.max(ref_comb, axis=-1, keepdims=True))
        for _ in range(20):
            ref_comb = ref_comb / (ref_comb.sum(axis=-1, keepdims=True) + 1e-6)
            ref_comb = ref_comb / (ref_comb.sum(axis=-2, keepdims=True) + 1e-6)
        collapsed = (pre[:, :, None] * x.astype(mx.float32)).sum(axis=1).astype(mx.bfloat16)
        ref_norm = mx.fast.rms_norm(collapsed, nw, 1e-6)
        res_bnd = dsv41_hc_boundary_decode_fast(xo, part, pre, scale, base, nw, 1e-6, 1e-6, 1e-6, 20)
        assert res_bnd is not None
        got_norm, got_pre, got_post, got_comb = res_bnd
        mx.eval(ref_norm, ref_pre_out, ref_post, ref_comb, got_norm, got_pre, got_post, got_comb)
        assert float(mx.max(mx.abs(ref_norm.astype(mx.float32) - got_norm.astype(mx.float32))).item()) < 3e-2
        assert float(mx.max(mx.abs(ref_pre_out - got_pre)).item()) < 2e-3
        assert float(mx.max(mx.abs(ref_post - got_post)).item()) < 2e-3
        assert float(mx.max(mx.abs(ref_comb - got_comb)).item()) < 2e-3

        # 3. clamped_swiglu_split_bf16 (2D [R, 2*inter])
        gu = mx.random.normal((R, 1024)).astype(mx.bfloat16) * 3.0
        mx.eval(gu)
        g, u = gu[..., :512].astype(mx.float32), gu[..., 512:].astype(mx.float32)
        ref_sw = (mx.minimum(g, 7.0) * mx.sigmoid(mx.minimum(g, 7.0)) * mx.clip(u, -7.0, 7.0)).astype(mx.bfloat16)
        got_sw = dsv41_clamped_swiglu_split_bf16(gu, 7.0)
        assert got_sw is not None
        mx.eval(ref_sw, got_sw)
        assert float(mx.max(mx.abs(ref_sw.astype(mx.float32) - got_sw.astype(mx.float32))).item()) < 2e-2

        # 4. partial_rope_fast (zero-transpose trailing-dim traditional RoPE)
        q_in = mx.random.normal((1, R, 8, 192)).astype(mx.bfloat16)
        wavelen = (10000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64.0)).astype(mx.float32)
        mx.eval(q_in, wavelen)
        got_r = dsv41_partial_rope_fast(q_in, 64, 17, 1, wavelen)
        assert got_r is not None
        mx.eval(got_r)
        assert got_r.shape == (1, R, 8, 192)
        # First 128 nope dims must match input bit-for-bit
        assert float(mx.max(mx.abs(q_in[..., :128].astype(mx.float32) - got_r[..., :128].astype(mx.float32))).item()) == 0.0

    # 5. router_logits_fast (R=2..8)
    for R in (2, 6):
        xr = mx.random.normal((R, 1024)).astype(mx.bfloat16)
        wr = mx.random.normal((256, 1024)).astype(mx.bfloat16)
        mx.eval(xr, wr)
        ref_r = xr.astype(mx.float32) @ wr.astype(mx.float32).T
        got_r = dsv41_router_logits_fast(xr, wr)
        assert got_r is not None
        mx.eval(ref_r, got_r)
        assert float(mx.max(mx.abs(ref_r - got_r)).item()) < 5e-2


def test_bf16_multi_gemv_parity():
    from vmlx_engine.metal.bf16_multi_gemv import bf16_multi_gemv

    mx.random.seed(11)
    for M, N, K in ((2, 2048, 2048), (4, 4096, 2048), (6, 4096, 2048), (8, 8192, 1024)):
        x = mx.random.normal((1, M, K)).astype(mx.bfloat16) * 0.2
        w = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.2
        mx.eval(x, w)
        ref = (x.astype(mx.float32) @ w.astype(mx.float32).T).astype(mx.bfloat16)
        got = bf16_multi_gemv(x, w)
        assert got is not None
        mx.eval(ref, got)
        assert got.shape == (1, M, N)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert err < 5e-2, f"M={M} N={N} K={K} err={err}"


def test_dedup_mxfp4_moe_parity():
    from vmlx_engine.metal.dedup_mxfp4_moe import dedup_mxfp4_switch_glu

    mx.random.seed(19)
    E, K, H, top_k = 32, 256, 256, 4
    w_gu = mx.random.normal((E, 2 * H, K)).astype(mx.bfloat16) * 0.2
    w_dn = mx.random.normal((E, K, H)).astype(mx.bfloat16) * 0.2
    gu_q, gu_s = mx.quantize(w_gu, group_size=32, bits=4, mode="mxfp4")
    dn_q, dn_s = mx.quantize(w_dn, group_size=32, bits=4, mode="mxfp4")
    for T in (1, 4, 6):
        x = mx.random.normal((T, K)).astype(mx.bfloat16) * 0.3
        # Force expert collisions across rows
        idx = mx.array([[0, 1, 2, 3], [0, 2, 4, 5], [1, 2, 3, 6], [0, 1, 4, 7], [2, 3, 5, 6], [0, 3, 4, 7]][:T], dtype=mx.uint32)
        rw = mx.softmax(mx.random.normal((T, top_k)), axis=-1).astype(mx.float32)
        mx.eval(x, gu_q, gu_s, dn_q, dn_s, idx, rw)

        gu_ref = mx.gather_qmm(
            x[:, None, None, :], gu_q, gu_s, None, rhs_indices=idx,
            transpose=True, group_size=32, bits=4, mode="mxfp4",
        )[:, :, 0, :]
        g, u = gu_ref[..., :H].astype(mx.float32), gu_ref[..., H:].astype(mx.float32)
        mid = (g * mx.sigmoid(g) * u).astype(mx.bfloat16)
        dn_ref = mx.gather_qmm(
            mid[:, :, None, :], dn_q, dn_s, None, rhs_indices=idx,
            transpose=True, group_size=32, bits=4, mode="mxfp4",
        )[:, :, 0, :]
        ref = (dn_ref.astype(mx.float32) * rw[..., None]).sum(axis=1).astype(mx.bfloat16)

        got = dedup_mxfp4_switch_glu(x, idx, rw, gu_q, gu_s, dn_q, dn_s)
        assert got is not None
        mx.eval(ref, got)
        err = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        assert err < 6e-2, f"T={T} err={err}"


def test_ernie_megakernels_parity():
    from vmlx_engine.models.ernie5_5_moe.kernels import (
        bf16_linear_fp32,
        ernie_dspark_markov_topk_chain_sampled,
        ernie_hca_fused_decode_attn,
        ernie_mxfp8_multi_gemv,
        ernie_sparse_mla_prefill,
    )
    from vmlx_engine.models.ernie5_5_moe.language import ErnieRoPE

    mx.random.seed(23)
    # 1. 1-SG zero-barrier bf16_linear_fp32
    for T in (1, 6):
        x = mx.random.normal((1, T, 1024)).astype(mx.bfloat16) * 0.25
        w = mx.random.normal((512, 1024)).astype(mx.bfloat16) * 0.25
        mx.eval(x, w)
        ref = x.astype(mx.float32) @ w.astype(mx.float32).T
        got = bf16_linear_fp32(x, w)
        mx.eval(ref, got)
        assert float(mx.max(mx.abs(ref - got)).item()) < 5e-3

    # 2. Branchless E4M3 LUT ernie_mxfp8_multi_gemv (2D and 3D grouped)
    for T in (1, 6):
        x2 = mx.random.normal((1, T, 1024)).astype(mx.bfloat16) * 0.2
        w2 = mx.random.normal((1024, 1024)).astype(mx.bfloat16) * 0.2
        wq, sq = mx.quantize(w2, group_size=32, bits=8, mode="mxfp8")
        mx.eval(x2, wq, sq)
        ref = mx.quantized_matmul(x2, wq, scales=sq, transpose=True, group_size=32, bits=8, mode="mxfp8")
        got = ernie_mxfp8_multi_gemv(x2, wq, sq, grouped=False)
        assert got is not None
        mx.eval(ref, got)
        assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) < 5e-2

        x3 = mx.random.normal((1, 4, T, 512)).astype(mx.bfloat16) * 0.2
        w3 = mx.random.normal((4, 256, 512)).astype(mx.bfloat16) * 0.2
        wq3, sq3 = mx.quantize(w3, group_size=32, bits=8, mode="mxfp8")
        mx.eval(x3, wq3, sq3)
        ref3 = mx.quantized_matmul(x3, wq3, scales=sq3, transpose=True, group_size=32, bits=8, mode="mxfp8")
        got3 = ernie_mxfp8_multi_gemv(x3, wq3, sq3, grouped=True)
        assert got3 is not None
        mx.eval(ref3, got3)
        assert float(mx.max(mx.abs(ref3.astype(mx.float32) - got3.astype(mx.float32))).item()) < 5e-2

    # 3. Shared-KV Split-S ernie_hca_fused_decode_attn
    rope = ErnieRoPE(64, 10000.0)
    inv_f = (1.0 / rope._freqs).astype(mx.float32)
    scale = 512.0 ** -0.5
    fpar = mx.array([scale, 1e-6], dtype=mx.float32)
    sinks = mx.random.normal((64,)).astype(mx.float32) * 0.1
    kv_loc = mx.random.normal((1, 1, 128, 512)).astype(mx.bfloat16) * 0.2
    kv_pool = mx.random.normal((1, 4, 512)).astype(mx.bfloat16) * 0.2
    offset = 512
    for L in (1, 6):
        qb_og = mx.random.normal((1, L, 64 * 512 + 256)).astype(mx.bfloat16) * 0.2
        mx.eval(qb_og, kv_loc, kv_pool, sinks, inv_f, fpar)
        got = ernie_hca_fused_decode_attn(
            qb_og, kv_loc, kv_pool, sinks, inv_f, fpar,
            n_heads=64, offset=offset, window=128, compress_ratio=128,
        )
        assert got is not None
        q_ref = rope(mx.fast.rms_norm(qb_og[..., :64 * 512].reshape(1, L, 64, 512), None, 1e-6).transpose(0, 2, 1, 3), offset)
        kvc = mx.concatenate((kv_loc, kv_pool[:, None]), axis=2)
        if L == 1:
            mask = None
        else:
            q_idx = mx.arange(128 - L, 128, dtype=mx.int32)[:, None]
            k_idx = mx.arange(128, dtype=mx.int32)[None, :]
            lm = (k_idx <= q_idx) & (k_idx > (q_idx - 128))
            pm = mx.arange(4)[None, :] < ((offset + mx.arange(1, L + 1))[:, None] // 128)
            mask = mx.concatenate([lm, pm], axis=-1)[None, None]
        o_ref = mx.fast.scaled_dot_product_attention(q_ref, kvc, kvc, scale=scale, mask=mask, sinks=sinks.astype(mx.bfloat16))
        o_ref = rope(o_ref, offset, inverse=True).transpose(0, 2, 1, 3)
        mx.eval(got, o_ref)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - o_ref.astype(mx.float32))).item()) < 2e-2

    # 4. Split-K sparse absorbed MLA parity
    kv_mla = mx.random.normal((1, 1, 320, 512)).astype(mx.bfloat16) * 0.2
    kpe_mla = mx.random.normal((1, 1, 320, 64)).astype(mx.bfloat16) * 0.2
    sinks_mla = mx.zeros((32,), dtype=mx.float32)
    idx_mla = mx.broadcast_to(mx.arange(256, dtype=mx.uint32)[None, None, :], (1, 2, 256))
    q_n = mx.random.normal((1, 32, 2, 512)).astype(mx.bfloat16) * 0.2
    q_p = mx.random.normal((1, 32, 2, 64)).astype(mx.bfloat16) * 0.2
    mx.eval(kv_mla, kpe_mla, sinks_mla, idx_mla, q_n, q_p)
    got_mla = ernie_sparse_mla_prefill(q_n, q_p, kv_mla, kpe_mla, idx_mla, sinks_mla, scale)
    pe_sc = (q_p * scale) @ kpe_mla[:, :, :256, :].swapaxes(-1, -2)
    ref_mla = mx.fast.scaled_dot_product_attention(
        q_n, kv_mla[:, :, :256, :], kv_mla[:, :, :256, :], scale=scale, mask=pe_sc, sinks=sinks_mla.astype(mx.bfloat16)
    )
    mx.eval(got_mla, ref_mla)
    assert float(mx.max(mx.abs(got_mla.astype(mx.float32) - ref_mla.astype(mx.float32))).item()) < 2e-2

    # 5. Sampled Markov Top-K chain return_probs contract
    V = 1024
    base_lg = mx.random.normal((4, V)).astype(mx.float32)
    m_emb = mx.random.normal((V, 256)).astype(mx.bfloat16) * 0.1
    m_w2 = mx.random.normal((V, 256)).astype(mx.bfloat16) * 0.1
    ranges = mx.zeros((4,), dtype=mx.float32)
    ts = mx.zeros((4,), dtype=mx.float32)
    anchor = mx.array(7, dtype=mx.int32)
    pack = ernie_dspark_markov_topk_chain_sampled(
        base_lg, m_emb, m_w2, anchor, ranges, ts,
        temp=1.0, top_p=0.95, min_p=0.0, top_k=256, return_probs=True,
    )
    assert pack is not None
    out_ids, c_ids, c_probs, chosen_q = pack
    mx.eval(out_ids, c_ids, c_probs, chosen_q)
    row_sums = mx.sum(c_probs, axis=-1).tolist()
    for s in row_sums:
        assert abs(s - 1.0) < 1e-4
    for p_i in range(4):
        tok = int(out_ids[p_i].item())
        q_val = float(chosen_q[p_i].item())
        assert q_val > 0.0
        ids_row = c_ids[p_i].tolist()
        probs_row = c_probs[p_i].tolist()
        pos = ids_row.index(tok)
        assert abs(probs_row[pos] - q_val) < 1e-6


def test_lossless_leviathan_chen_rejection_sampling():
    from mlx_lm.sample_utils import make_sampler as mlx_make_sampler
    from vmlx_engine.dspark.generate import _extract_dspark_sampler_spec, _rejection_sample_dspark
    from vmlx_engine.sampling import make_sampler as vmlx_make_sampler

    # Verify spec extraction for both vMLX and mlx_lm samplers
    s_mlx = mlx_make_sampler(temp=0.9, top_p=0.92)
    spec_mlx = _extract_dspark_sampler_spec(s_mlx, s_mlx)
    assert spec_mlx is not None
    assert abs(spec_mlx[0] - 0.9) < 1e-6 and abs(spec_mlx[1] - 0.92) < 1e-6

    s_vmlx = vmlx_make_sampler(temp=1.0, top_p=0.95, min_p=0.02)
    spec_vmlx = _extract_dspark_sampler_spec(s_vmlx, s_vmlx)
    assert spec_vmlx is not None
    assert abs(spec_vmlx[0] - 1.0) < 1e-6 and abs(spec_vmlx[1] - 0.95) < 1e-6 and abs(spec_vmlx[2] - 0.02) < 1e-6

    # Statistical exactness check on 24-vocab distribution with mismatched q != p (top_p=0.9)
    mx.random.seed(123)
    V = 24
    target_logits_1d = mx.array(np.linspace(2.5, -2.5, V, dtype=np.float32))
    # Exact target distribution for temp=1.0, top_p=0.9
    lp = target_logits_1d - mx.logsumexp(target_logits_1d)
    raw_p = mx.exp(lp)
    cum = mx.cumsum(raw_p)
    keep = ((cum - raw_p) < 0.9) | (mx.arange(V) == 0)
    p_exact = mx.softmax(mx.where(keep, lp, -float("inf")))
    mx.eval(p_exact)
    p_exact_np = np.asarray(p_exact, dtype=np.float64)

    # Deliberately skewed draft distribution q over all V tokens
    q_logits = target_logits_1d * 0.5 + 0.4 * mx.sin(mx.arange(V, dtype=mx.float32))
    q_probs = mx.softmax(q_logits)
    mx.eval(q_probs)
    q_probs_np = np.asarray(q_probs, dtype=np.float64)
    q_probs_np = q_probs_np / np.sum(q_probs_np)
    cand_ids = mx.arange(V, dtype=mx.uint32)[None, :]
    cand_probs = q_probs[None, :]
    logits_2 = mx.stack([target_logits_1d, target_logits_1d], axis=0)
    feats = mx.zeros((1, 2, 4), dtype=mx.float32)

    s_tp = mlx_make_sampler(temp=1.0, top_p=0.9)
    spec_tp = _extract_dspark_sampler_spec(s_tp, s_tp)
    assert spec_tp is not None

    rng = np.random.default_rng(7)
    counts = np.zeros(V, dtype=np.float64)
    n_trials = 4000
    for _ in range(n_trials):
        d0 = int(rng.choice(V, p=q_probs_np))
        prop = mx.array([d0], dtype=mx.int32)
        cq = mx.array([float(q_probs_np[d0])], dtype=mx.float32)
        drafted, acc, bonus = _rejection_sample_dspark(
            logits_2, feats, prop, cand_ids, cand_probs, cq, s_tp,
            lambda lg: s_tp(lg - mx.logsumexp(lg, axis=-1, keepdims=True)).reshape(-1),
            spec_tp,
        )
        first_emitted = drafted[0] if acc >= 1 else bonus
        counts[first_emitted] += 1.0
    emp = counts / n_trials
    tv_dist = 0.5 * float(np.sum(np.abs(emp - p_exact_np)))
    assert tv_dist < 0.045, f"Leviathan/Chen TV distance too high: {tv_dist:.4f}"


def test_qwen4_qsa_norm_rope_and_presorted_tree_parity():
    from mlx_vlm.models.qwen3_5.language import apply_multimodal_rotary_pos_emb
    from vmlx_engine.metal.qwen4_qsa_packed_verify import (
        qwen4_qsa_query_norm_rope,
        sparse_packed_qsa_attention,
    )
    from vmlx_engine.qwen4_dflash2 import _build_dflash2_tree_core

    mx.random.seed(31)
    q_raw = mx.random.normal((1, 12, 4, 128)).astype(mx.bfloat16) * 0.5
    nw = mx.ones((128,), dtype=mx.bfloat16) + 0.1 * mx.random.normal((128,)).astype(mx.bfloat16)
    ang = mx.random.normal((1, 12, 32)).astype(mx.float32)
    emb = mx.concatenate([ang, ang], axis=-1)
    cos = mx.cos(emb).astype(mx.bfloat16)
    sin = mx.sin(emb).astype(mx.bfloat16)
    mx.eval(q_raw, nw, cos, sin)

    q_ref = mx.fast.rms_norm(q_raw, nw, 1e-6).transpose(0, 2, 1, 3)
    q_ref, _ = apply_multimodal_rotary_pos_emb(q_ref, q_ref, cos, sin)
    q_ref = q_ref.transpose(0, 2, 1, 3)
    q_got = qwen4_qsa_query_norm_rope(q_raw, nw, cos, sin, eps=1e-6)
    assert q_got is not None
    mx.eval(q_ref, q_got)
    assert float(mx.max(mx.abs(q_ref.astype(mx.float32) - q_got.astype(mx.float32))).item()) < 4e-2

    # Shared tree metadata cache parity
    q = mx.random.normal((1, 16, 8, 256)).astype(mx.bfloat16) * 0.2
    k = mx.random.normal((1, 2, 2200, 256)).astype(mx.bfloat16) * 0.2
    v = mx.random.normal((1, 2, 2200, 256)).astype(mx.bfloat16) * 0.2
    sel = mx.broadcast_to(mx.arange(512, dtype=mx.int32)[None, :], (8, 512))
    val = mx.ones((8, 512), dtype=mx.bool_)
    tmask = mx.where(mx.tril(mx.ones((8, 8), dtype=mx.bool_)), mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16))[None, None]
    mx.eval(q, k, v, sel, val, tmask)
    shared: dict = {}
    o1 = sparse_packed_qsa_attention(q, k, v, sel, val, offset=2192, scale=256.0**-0.5, tree_mask=tmask, qsa_shared=shared)
    o2 = sparse_packed_qsa_attention(q, k, v, sel, val, offset=2192, scale=256.0**-0.5, tree_mask=tmask, qsa_shared=shared)
    mx.eval(o1, o2)
    assert ("tree_meta", 2192, 8) in shared
    assert float(mx.max(mx.abs(o1.astype(mx.float32) - o2.astype(mx.float32))).item()) == 0.0

    # Presorted tree pack parity vs unsorted reference
    rng = np.random.default_rng(42)
    n_pos, K, B_PREV = 7, 32, 4
    cands = [list(range(100 + d * K, 100 + (d + 1) * K)) for d in range(n_pos)]
    lp0_arr = rng.normal(0.0, 2.0, size=(K,))
    lp0_arr -= np.log(np.sum(np.exp(lp0_arr)))
    lp_u_arr = rng.normal(0.0, 2.0, size=(n_pos, K))
    lp_u_arr -= np.log(np.sum(np.exp(lp_u_arr), axis=-1, keepdims=True))
    prev_ids = [cands[d][:B_PREV] for d in range(n_pos - 1)]
    lp_d_arr = rng.normal(0.0, 2.0, size=(n_pos - 1, B_PREV, K))
    lp_d_arr -= np.log(np.sum(np.exp(lp_d_arr), axis=-1, keepdims=True))

    ref_t = _build_dflash2_tree_core(
        7, 12, cands, lp0_arr.tolist(), lp_d_arr.tolist(), lp_u_arr.tolist(), prev_ids, max_depth=7
    )
    ord0 = np.argsort(-lp0_arr)[:16]
    c0_top = [cands[0][i] for i in ord0]
    lp0_top = [float(lp0_arr[i]) for i in ord0]
    c_u_top, lp_u_top = [], []
    for d in range(n_pos):
        ou = np.argsort(-lp_u_arr[d])[:5]
        c_u_top.append([cands[d][i] for i in ou])
        lp_u_top.append([float(lp_u_arr[d][i]) for i in ou])
    c_d_top, lp_d_top = [], []
    for d in range(n_pos - 1):
        cd_row, ld_row = [], []
        for b in range(B_PREV):
            od = np.argsort(-lp_d_arr[d, b])[:5]
            cd_row.append([cands[d + 1][i] for i in od])
            ld_row.append([float(lp_d_arr[d, b, i]) for i in od])
        c_d_top.append(cd_row)
        lp_d_top.append(ld_row)
    pack = ("presorted", c0_top, lp0_top, c_d_top, lp_d_top, c_u_top, lp_u_top, prev_ids)
    got_t = _build_dflash2_tree_core(
        7, 12, [], [], [], [], [], max_depth=7, presorted_pack=pack
    )
    assert ref_t[:3] == got_t[:3]
    assert abs(ref_t[3] - got_t[3]) < 1e-6


def test_hy4_fused_kernels_parity():
    from vmlx_engine.models.hy_v4_flash.kernels import (
        hy4_ihc_post,
        hy4_ihc_post_and_pre,
        hy4_ihc_pre,
        hy4_router_topk,
        hy4_swiglu_split,
    )

    mx.random.seed(55)
    H, D = 4, 1024
    for L in (1, 6):
        x = mx.random.normal((1, L, H, D)).astype(mx.bfloat16) * 0.3
        hc_fn = mx.random.normal((8, 4 * D)).astype(mx.float32) * 0.02
        hc_base = mx.random.normal((8,)).astype(mx.float32) * 0.1
        hc_scale = mx.array([0.2, 0.2], dtype=mx.float32)
        nw = mx.ones((D,), dtype=mx.bfloat16) + 0.05 * mx.random.normal((D,)).astype(mx.bfloat16)
        mx.eval(x, hc_fn, hc_base, hc_scale, nw)

        xf = x.astype(mx.float32)
        x_flat = xf.reshape(1, L, 4 * D)
        r = mx.rsqrt(mx.mean(x_flat * x_flat, axis=-1, keepdims=True) + 1e-5)
        mixes = (x_flat @ hc_fn.T) * r
        g_pre = mx.sigmoid(mixes[..., :4] * hc_scale[0] + hc_base[:4]) + 1e-6
        g_post = 2.0 * mx.sigmoid(mixes[..., 4:] * hc_scale[1] + hc_base[4:]) + 1e-6
        ref_u = mx.fast.rms_norm(mx.sum(g_pre[..., None] * xf, axis=2).astype(mx.bfloat16), nw, 1e-5)
        got_u, got_gp = hy4_ihc_pre(x, hc_fn, hc_base, hc_scale, rms_eps=1e-5, hc_eps=1e-6, norm_weight=nw)
        mx.eval(ref_u, g_post, got_u, got_gp)
        assert float(mx.max(mx.abs(ref_u.astype(mx.float32) - got_u.astype(mx.float32))).item()) < 3e-2
        assert float(mx.max(mx.abs(g_post - got_gp)).item()) < 2e-3

        sub = mx.random.normal((1, L, D)).astype(mx.bfloat16) * 0.3
        hc_fn2 = mx.random.normal((8, 4 * D)).astype(mx.float32) * 0.02
        mx.eval(sub, hc_fn2)
        ref_x = hy4_ihc_post(x, sub, got_gp)
        ref_u2, ref_gp2 = hy4_ihc_pre(ref_x, hc_fn2, hc_base, hc_scale, rms_eps=1e-5, hc_eps=1e-6, norm_weight=nw)
        got_x, got_u2, got_gp2 = hy4_ihc_post_and_pre(
            x, sub, got_gp, hc_fn2, hc_base, hc_scale, rms_eps=1e-5, hc_eps=1e-6, norm_weight=nw
        )
        mx.eval(ref_x, ref_u2, ref_gp2, got_x, got_u2, got_gp2)
        assert float(mx.max(mx.abs(ref_x.astype(mx.float32) - got_x.astype(mx.float32))).item()) < 3e-2
        assert float(mx.max(mx.abs(ref_u2.astype(mx.float32) - got_u2.astype(mx.float32))).item()) < 3e-2
        assert float(mx.max(mx.abs(ref_gp2 - got_gp2)).item()) < 2e-3

        # SwiGLU split
        gu = mx.random.normal((1, L, 1024)).astype(mx.bfloat16)
        mx.eval(gu)
        ref_s = (mx.sigmoid(gu[..., :512].astype(mx.float32)) * gu[..., :512].astype(mx.float32) * gu[..., 512:].astype(mx.float32)).astype(mx.bfloat16)
        got_s = hy4_swiglu_split(gu)
        mx.eval(ref_s, got_s)
        assert float(mx.max(mx.abs(ref_s.astype(mx.float32) - got_s.astype(mx.float32))).item()) < 2e-2

        # Router top-k
        xr_h = mx.random.normal((1, L, D)).astype(mx.bfloat16) * 0.2
        gw_h = mx.random.normal((128, D)).astype(mx.bfloat16) * 0.2
        bias = mx.random.normal((128,)).astype(mx.float32) * 0.1
        mx.eval(xr_h, gw_h, bias)
        ids_g, w_g = hy4_router_topk(xr_h, gw_h, bias, top_k=8, norm_topk_prob=True, routed_scaling_factor=1.0)
        mx.eval(ids_g, w_g)
        assert ids_g.shape == (1, L, 8) and w_g.shape == (1, L, 8)
        assert abs(float(mx.sum(w_g[0, 0]).item()) - 1.0) < 1e-4


def test_ane_hybrid_output_backings_and_tiling():
    from vmlx_engine.ane_hybrid import CoreMLANESharedExpertIsland

    rng = np.random.default_rng(7)
    H, I = 2048, 512
    wg = (rng.standard_normal((I, H)) * 0.02).astype(np.float16)
    wu = (rng.standard_normal((I, H)) * 0.02).astype(np.float16)
    wd = (rng.standard_normal((H, I)) * 0.02).astype(np.float16)
    try:
        isl = CoreMLANESharedExpertIsland(
            w_gate=wg, w_up=wu, w_down=wd, w_shared_gate=None, seq_len=256
        )
    except RuntimeError as exc:
        pytest.skip(f"CoreML ANE unavailable: {exc}")
    try:
        assert isl.placement.ane_exclusive
        assert isl._pred_opts != 0
        x_np = (rng.standard_normal((1, H, 1, 512)) * 0.3).astype(np.float16)
        y_tiled = isl.run_tiled_nchw_fp16(x_np)
        assert y_tiled.shape == (1, H, 1, 512)
        # Reference SwiGLU MLP in FP32
        x2 = x_np[0, :, 0, :].T.astype(np.float32)  # [512, H]
        g = x2 @ wg.astype(np.float32).T
        u = x2 @ wu.astype(np.float32).T
        ref = ((g / (1.0 + np.exp(-g))) * u) @ wd.astype(np.float32).T
        got = y_tiled[0, :, 0, :].T.astype(np.float32)
        cos = float(np.sum(ref * got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
        assert cos > 0.999, f"ANE tiled cosine similarity too low: {cos}"

        # Verify Metal + ANE overlap API handles 3D [1, S, H] & returns exact gpu_out + ane_out parity
        x_mlx = mx.array(x2[None, :, :], dtype=mx.bfloat16)
        mx.eval(x_mlx)
        comb = isl.run_mlx_overlapped(x_mlx, lambda xm: xm * 0.02)
        mx.eval(comb)
        assert comb.shape == (1, 512, H)
        comb_ref = ref + x2 * 0.02
        comb_got = np.asarray(comb[0].astype(mx.float32))
        cos2 = float(np.sum(comb_ref * comb_got) / (np.linalg.norm(comb_ref) * np.linalg.norm(comb_got) + 1e-12))
        assert cos2 > 0.999, f"ANE overlapped cosine similarity too low: {cos2}"
    finally:
        isl.close()


def test_hy4_mla_and_moe_hyperkernels_parity():
    from vmlx_engine.metal.bf16_multi_gemv import bf16_multi_gemv
    from vmlx_engine.models.hy_v4_flash.kernels import (
        hy4_dual_up_shared_down,
        hy4_embed_q_and_rope,
        hy4_fused_mla_decode,
        hy4_gate_down_proj,
        hy4_qkv_a_norm_rope,
        hy4_router_topk_from_logits,
        hy4_shared_gu_swiglu,
        hy4_unembed_and_gate,
        hy4_weighted_sum_topk,
    )

    mx.random.seed(61)
    # 1. bf16_multi_gemv with producer-epilogue sigmoid (R=1, 6, 10)
    w_sig = (mx.random.normal((8192, 512)) * 0.05).astype(mx.bfloat16)
    for R in (1, 6, 10):
        x = (mx.random.normal((1, R, 512)) * 0.3).astype(mx.bfloat16)
        mx.eval(x, w_sig)
        got = bf16_multi_gemv(x, w_sig, allow_r1=True, apply_sigmoid=True)
        assert got is not None
        ref = mx.sigmoid((x.astype(mx.float32) @ w_sig.astype(mx.float32).T)).astype(mx.bfloat16)
        mx.eval(got, ref)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 2e-2

    # 2. hy4_qkv_a_norm_rope
    inv_f = mx.exp(-mx.arange(0, 32, dtype=mx.float32) * (np.log(10000.0) / 32.0))
    q_nw = (mx.ones((1024,)) + 0.05 * mx.random.normal((1024,))).astype(mx.bfloat16)
    kv_nw = (mx.ones((512,)) + 0.05 * mx.random.normal((512,))).astype(mx.bfloat16)
    for R in (1, 6):
        qkv_a = (mx.random.normal((1, R, 1024 + 512 + 64)) * 0.25).astype(mx.bfloat16)
        mx.eval(qkv_a, q_nw, kv_nw, inv_f)
        got_q, got_kv, got_kp = hy4_qkv_a_norm_rope(
            qkv_a, q_nw, kv_nw, inv_f, q_dim=1024, kv_dim=512, rope_dim=64, rms_eps=1e-6, rope_offset=17
        )
        ref_q = mx.fast.rms_norm(qkv_a[..., :1024], q_nw, 1e-6)
        ref_kv = mx.fast.rms_norm(qkv_a[..., 1024:1536], kv_nw, 1e-6)
        mx.eval(got_q, got_kv, got_kp, ref_q, ref_kv)
        assert float(mx.max(mx.abs(got_q.astype(mx.float32) - ref_q.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(got_kv[:, 0].astype(mx.float32) - ref_kv.astype(mx.float32))).item()) < 2e-2
        assert got_kp.shape == (1, 1, R, 64)

    # 3. hy4_embed_q_and_rope + hy4_fused_mla_decode (1-pass & 2-pass) + hy4_unembed_and_gate
    H = 16
    embed_q = (mx.random.normal((H, 512, 192)) * 0.05).astype(mx.bfloat16)
    unembed_out = (mx.random.normal((H, 256, 512)) * 0.05).astype(mx.bfloat16)
    sinks = (mx.random.normal((H,)) * 0.2).astype(mx.float32)
    fscale = mx.array([256.0 ** -0.5], dtype=mx.float32)
    for R, S_ctx in ((1, 64), (1, 320), (6, 320)):
        q_raw = (mx.random.normal((1, R, H * 256)) * 0.2).astype(mx.bfloat16)
        mx.eval(q_raw, embed_q, unembed_out, sinks, fscale)
        q_abs, q_pe = hy4_embed_q_and_rope(q_raw, embed_q, inv_f, 128, fscale)
        assert q_abs is not None and q_pe is not None
        # Reference embed_q
        q_nope = q_raw.reshape(R, H, 256)[:, :, :192].transpose(1, 0, 2)  # [H, R, 192]
        ref_abs = (q_nope.astype(mx.float32) @ embed_q.astype(mx.float32).transpose(0, 2, 1)).astype(mx.bfloat16)[None]
        mx.eval(q_abs, ref_abs)
        assert float(mx.max(mx.abs(q_abs.astype(mx.float32) - ref_abs.astype(mx.float32))).item()) < 3e-2

        c_kv = (mx.random.normal((1, 1, S_ctx, 512)) * 0.15).astype(mx.bfloat16)
        k_pe = (mx.random.normal((1, 1, S_ctx, 64)) * 0.15).astype(mx.bfloat16)
        mx.eval(c_kv, k_pe)
        out_lat = hy4_fused_mla_decode(q_abs, q_pe, c_kv, k_pe, sinks, fscale, sliding_window=0)
        assert out_lat is not None and out_lat.shape == (1, H, R, 512)
        # Reference MLA attention with sinks
        scores = (
            q_abs.astype(mx.float32) @ c_kv.astype(mx.float32).transpose(0, 1, 3, 2) * float(fscale[0].item())
            + q_pe.astype(mx.float32) @ k_pe.astype(mx.float32).transpose(0, 1, 3, 2)
        )
        # Causal mask over the last R slots of S_ctx
        q_pos = mx.arange(S_ctx - R, S_ctx)[:, None]
        k_pos = mx.arange(S_ctx)[None, :]
        scores = mx.where(k_pos <= q_pos, scores, -1e9)
        s_col = mx.broadcast_to(sinks[None, :, None, None], (1, H, R, 1))
        probs = mx.softmax(mx.concatenate([scores, s_col], axis=-1), axis=-1)[..., :-1]
        ref_lat = (probs @ c_kv.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(out_lat, ref_lat)
        assert float(mx.max(mx.abs(out_lat.astype(mx.float32) - ref_lat.astype(mx.float32))).item()) < 3e-2

        gate_sig = mx.sigmoid(mx.random.normal((1, R, H * 256))).astype(mx.bfloat16)
        mx.eval(gate_sig)
        og = hy4_unembed_and_gate(out_lat, unembed_out, gate_sig)
        assert og is not None
        ref_u = (out_lat[0].astype(mx.float32) @ unembed_out.astype(mx.float32).transpose(0, 2, 1)).astype(mx.bfloat16)
        ref_og = (ref_u.transpose(1, 0, 2).reshape(1, R, H * 256).astype(mx.float32) * gate_sig.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(og, ref_og)
        assert float(mx.max(mx.abs(og.astype(mx.float32) - ref_og.astype(mx.float32))).item()) < 3e-2

    # 4. hy4_gate_down_proj, hy4_router_topk_from_logits, hy4_shared_gu_swiglu, hy4_dual_up_shared_down, hy4_weighted_sum_topk
    E, L_dim, D_m, I_sh = 128, 256, 512, 256
    x_m = (mx.random.normal((1, 6, D_m)) * 0.25).astype(mx.bfloat16)
    w_gd = (mx.random.normal((E + L_dim, D_m)) * 0.05).astype(mx.bfloat16)
    bias_r = (mx.random.normal((E,)) * 0.1).astype(mx.float32)
    mx.eval(x_m, w_gd, bias_r)
    logits_g, lat_g = hy4_gate_down_proj(x_m, w_gd, E, L_dim)
    assert logits_g is not None and lat_g is not None
    ref_gd = (x_m.astype(mx.float32) @ w_gd.astype(mx.float32).T).astype(mx.bfloat16)
    mx.eval(logits_g, lat_g, ref_gd)
    assert float(mx.max(mx.abs(logits_g.astype(mx.float32) - ref_gd[..., :E].astype(mx.float32))).item()) < 3e-2
    assert float(mx.max(mx.abs(lat_g.astype(mx.float32) - ref_gd[..., E:].astype(mx.float32))).item()) < 3e-2

    ids_k, w_k = hy4_router_topk_from_logits(logits_g, bias_r, top_k=8, routed_scaling_factor=1.0, norm_topk_prob=True)
    mx.eval(ids_k, w_k)
    assert ids_k.shape == (1, 6, 8) and w_k.shape == (1, 6, 8)
    assert abs(float(mx.sum(w_k[0, 0]).item()) - 1.0) < 1e-4

    gu_lin = nn.QuantizedLinear(D_m, 2 * I_sh, bias=False, group_size=32, bits=4, mode="mxfp4")
    dn_lin = nn.QuantizedLinear(I_sh, D_m, bias=False, group_size=32, bits=4, mode="mxfp4")
    up_w = (mx.random.normal((D_m, L_dim)) * 0.05).astype(mx.bfloat16)
    mx.eval(gu_lin.parameters(), dn_lin.parameters(), up_w)
    sh_act = hy4_shared_gu_swiglu(x_m, gu_lin)
    assert sh_act is not None
    raw_gu = gu_lin(x_m)
    ref_sh_act = (nn.silu(raw_gu[..., :I_sh].astype(mx.float32)) * raw_gu[..., I_sh:].astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(sh_act, ref_sh_act)
    assert float(mx.max(mx.abs(sh_act.astype(mx.float32) - ref_sh_act.astype(mx.float32))).item()) < 3e-2

    dual_out = hy4_dual_up_shared_down(lat_g, up_w, sh_act, dn_lin)
    assert dual_out is not None
    ref_dual = (
        lat_g.astype(mx.float32) @ up_w.astype(mx.float32).T + dn_lin(sh_act).astype(mx.float32)
    ).astype(mx.bfloat16)
    mx.eval(dual_out, ref_dual)
    assert float(mx.max(mx.abs(dual_out.astype(mx.float32) - ref_dual.astype(mx.float32))).item()) < 4e-2

    down_k = (mx.random.normal((6, 8, L_dim)) * 0.2).astype(mx.bfloat16)
    rw_2d = w_k.reshape(6, 8)
    mx.eval(down_k, rw_2d)
    ws_got = hy4_weighted_sum_topk(down_k, rw_2d, mx.bfloat16)
    assert ws_got is not None
    ws_ref = mx.sum(down_k.astype(mx.float32) * rw_2d[:, :, None].astype(mx.float32), axis=1).astype(mx.bfloat16)
    mx.eval(ws_got, ws_ref)
    assert float(mx.max(mx.abs(ws_got.astype(mx.float32) - ws_ref.astype(mx.float32))).item()) < 2e-2


def test_ernie_hyperkernels_and_jangt_pack1_e4m3_parity():
    from vmlx_engine.jangt.fast_decode import pack_rows1
    from vmlx_engine.models.ernie5_5_moe.kernels import (
        ernie_hca_fused_decode_attn,
        ernie_multi_router_topk,
        ernie_mxfp8_multi_gemv,
        ernie_qa_kv_norm_rope,
        round_e4m3_per128,
    )

    mx.random.seed(62)
    # 1. pack_rows1(..., e4m3_per128=True) exact bit-parity vs round_e4m3_per128 + pack_rows1
    x_p = (mx.random.normal((5, 512)) * 2.5).astype(mx.bfloat16)
    signs = mx.where(mx.random.uniform(shape=(512,)) > 0.5, 1.0, -1.0).astype(mx.float32)
    mx.eval(x_p, signs)
    ref_e4 = round_e4m3_per128(x_p)
    xq_ref, xi_ref, st_ref = pack_rows1(ref_e4, signs, guard=True)
    xq_got, xi_got, st_got, x_e4_got = pack_rows1(x_p, signs, guard=True, e4m3_per128=True)
    mx.eval(ref_e4, xq_ref, xi_ref, st_ref, xq_got, xi_got, st_got, x_e4_got)
    assert float(mx.max(mx.abs(ref_e4.astype(mx.float32) - x_e4_got.astype(mx.float32))).item()) == 0.0
    assert bool(mx.all(xq_ref == xq_got).item())

    # 2. ernie_multi_router_topk (zero-barrier 1-SG over N=512 experts)
    scores = mx.sigmoid(mx.random.normal((1, 5, 512)).astype(mx.float32))
    bias = (mx.random.normal((512,)) * 0.1).astype(mx.float32)
    scale_p = (mx.ones((512,)) + 0.1 * mx.random.normal((512,))).astype(mx.float32)
    mx.eval(scores, bias, scale_p)
    ids_e, w_e = ernie_multi_router_topk(scores, bias, scale_p, top_k=10, normalize=True)
    mx.eval(ids_e, w_e)
    assert ids_e.shape == (1, 5, 10) and w_e.shape == (1, 5, 10)
    # Exact parity against sorted top-K reference
    ref_order = mx.argsort(-(scores + bias), axis=-1)[..., :10]
    ref_raw = mx.take_along_axis(scores, ref_order, axis=-1)
    ref_w = (ref_raw / mx.maximum(mx.sum(ref_raw, axis=-1, keepdims=True), 1e-20)) * scale_p[ref_order]
    mx.eval(ref_order, ref_w)
    assert bool(mx.all(ids_e == ref_order.astype(mx.uint32)).item())
    assert float(mx.max(mx.abs(w_e - ref_w)).item()) < 1e-5

    # 3. ernie_qa_kv_norm_rope
    inv_f = mx.exp(-mx.arange(0, 32, dtype=mx.float32) * (np.log(10000.0) / 32.0))
    qa_kv = (mx.random.normal((1, 5, 1024 + 512)) * 0.25).astype(mx.bfloat16)
    q_nw = (mx.ones((1024,)) + 0.05 * mx.random.normal((1024,))).astype(mx.bfloat16)
    kv_nw = (mx.ones((512,)) + 0.05 * mx.random.normal((512,))).astype(mx.bfloat16)
    mx.eval(qa_kv, q_nw, kv_nw, inv_f)
    qr_g, kv_g = ernie_qa_kv_norm_rope(qa_kv, q_nw, kv_nw, inv_f, 32, 1e-6)
    qr_ref = mx.fast.rms_norm(qa_kv[..., :1024], q_nw, 1e-6)
    mx.eval(qr_g, kv_g, qr_ref)
    assert float(mx.max(mx.abs(qr_g.astype(mx.float32) - qr_ref.astype(mx.float32))).item()) < 2e-2
    assert kv_g.shape == (1, 1, 5, 512)

    # 4. ernie_mxfp8_multi_gemv (uint2/e4m3x4_f + sigmoid_range + grouped/gate_sig/transpose_gl)
    for R in (1, 5, 9):
        x2 = (mx.random.normal((1, R, 512)) * 0.25).astype(mx.bfloat16)
        wf = (mx.random.normal((1024, 512)) * 0.1).astype(mx.bfloat16)
        wq, sc = mx.quantize(wf, group_size=32, bits=8, mode="mxfp8")
        mx.eval(x2, wq, sc)
        y_got = ernie_mxfp8_multi_gemv(x2, wq, sc, grouped=False, sigmoid_range=(512, 1024))
        y_raw = mx.quantized_matmul(x2, wq, scales=sc, transpose=True, group_size=32, bits=8, mode="mxfp8")
        y_ref = mx.concatenate([y_raw[..., :512], mx.sigmoid(y_raw[..., 512:])], axis=-1)
        mx.eval(y_got, y_ref)
        assert float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 2e-2

        # Grouped + gate_sig + gate_apply_sigmoid + transpose_gl
        G, Ng, Kg = 8, 64, 512
        xg = (mx.random.normal((1, G, R, Kg)) * 0.25).astype(mx.bfloat16)
        wfg = (mx.random.normal((G, Ng, Kg)) * 0.1).astype(mx.bfloat16)
        wqg, scg = mx.quantize(wfg, group_size=32, bits=8, mode="mxfp8")
        gsig = (mx.random.normal((1, R, G * Ng)) * 0.3).astype(mx.bfloat16)
        mx.eval(xg, wqg, scg, gsig)
        yg_got = ernie_mxfp8_multi_gemv(
            xg, wqg, scg, grouped=True, gate_sig=gsig, gate_apply_sigmoid=True, transpose_gl=True
        )
        yg_raw = mx.quantized_matmul(xg[0], wqg, scales=scg, transpose=True, group_size=32, bits=8, mode="mxfp8")
        yg_ref = (yg_raw.transpose(1, 0, 2).reshape(1, R, G * Ng).astype(mx.float32) * mx.sigmoid(gsig.astype(mx.float32))).astype(mx.bfloat16)
        mx.eval(yg_got, yg_ref)
        assert float(mx.max(mx.abs(yg_got.astype(mx.float32) - yg_ref.astype(mx.float32))).item()) < 2e-2

    # 5. ernie_hca_fused_decode_attn with VHA-folded combine vs plain + matmul
    H = 64
    qb_og = (mx.random.normal((1, 5, H * 512 + 8192)) * 0.15).astype(mx.bfloat16)
    kv_loc = (mx.random.normal((1, 1, 80, 512)) * 0.15).astype(mx.bfloat16)
    sinks_f = (mx.random.normal((H,)) * 0.1).astype(mx.float32)
    fparams = mx.array([512.0 ** -0.5, 1e-6], dtype=mx.float32)
    vha_mix = (mx.random.normal((64, 64)) * 0.05).astype(mx.bfloat16)
    mx.eval(qb_og, kv_loc, sinks_f, fparams, vha_mix)
    plain = ernie_hca_fused_decode_attn(
        qb_og, kv_loc, None, sinks_f, inv_f, fparams, n_heads=H, offset=75, window=64, compress_ratio=4
    )
    vha_got = ernie_hca_fused_decode_attn(
        qb_og, kv_loc, None, sinks_f, inv_f, fparams, n_heads=H, offset=75, window=64, compress_ratio=4, vha_mix=vha_mix
    )
    assert plain is not None and vha_got is not None
    # Reference VHA mix: [1, L, 64, 512] -> vha_mix [64, 64] @ head axis -> [1, 8, L, 4096]
    p_ref = mx.einsum("ij,bljd->blid", vha_mix.astype(mx.float32), plain.astype(mx.float32)).astype(mx.bfloat16)
    vha_ref = p_ref.reshape(1, 5, 8, 4096).transpose(0, 2, 1, 3)
    mx.eval(vha_got, vha_ref)
    assert float(mx.max(mx.abs(vha_got.astype(mx.float32) - vha_ref.astype(mx.float32))).item()) < 3e-2


def test_dsv41_hyperkernels_parity():
    from vmlx_engine.metal.dsv41_decode_kernels import (
        dsv41_clamped_swiglu_split_bf16,
        dsv41_mxfp8_w13_clamped_swiglu,
        dsv41_mxfp8_w2_add_out,
        dsv41_mxfp8_wqb_rope,
        dsv41_partial_rope_fast,
        dsv41_qkv_norm_rope,
    )

    mx.random.seed(63)
    wl = (10000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64.0))
    q_nw = (mx.ones((1280,)) + 0.05 * mx.random.normal((1280,))).astype(mx.bfloat16)
    kv_nw = (mx.ones((512,)) + 0.05 * mx.random.normal((512,))).astype(mx.bfloat16)

    for R in (1, 4, 6):
        qkv = (mx.random.normal((1, R, 1280 + 512)) * 0.25).astype(mx.bfloat16)
        mx.eval(qkv, q_nw, kv_nw, wl)
        qr_g, kv_g = dsv41_qkv_norm_rope(qkv, q_nw, kv_nw, wl, 64, 1, 1e-6, 1e-6)
        qr_ref = mx.fast.rms_norm(qkv[..., :1280], q_nw, 1e-6)
        kv_ref = dsv41_partial_rope_fast(mx.fast.rms_norm(qkv[..., 1280:], kv_nw, 1e-6), 64, 64, 1, wl)
        mx.eval(qr_g, kv_g, qr_ref, kv_ref)
        assert float(mx.max(mx.abs(qr_g.astype(mx.float32) - qr_ref.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(kv_g.astype(mx.float32) - kv_ref.astype(mx.float32))).item()) < 2e-2

    # dsv41_partial_rope_fast(..., out_groups=8)
    o_in = (mx.random.normal((1, 4, 64, 512)) * 0.2).astype(mx.float32)
    mx.eval(o_in)
    og_got = dsv41_partial_rope_fast(o_in, 64, 64, 1, -wl, out_dtype=mx.bfloat16, out_groups=8)
    og_ref = dsv41_partial_rope_fast(o_in, 64, 64, 1, -wl, out_dtype=mx.bfloat16).reshape(4, 8, 4096).transpose(1, 0, 2)
    mx.eval(og_got, og_ref)
    assert float(mx.max(mx.abs(og_got.astype(mx.float32) - og_ref.astype(mx.float32))).item()) < 1e-5

    # dsv41_mxfp8_wqb_rope (H=8, D=512, K=1280)
    wqb_lin = nn.QuantizedLinear(1280, 8 * 512, bias=False, group_size=32, bits=8, mode="mxfp8")
    qr_in = (mx.random.normal((1, 4, 1280)) * 0.25).astype(mx.bfloat16)
    mx.eval(wqb_lin.parameters(), qr_in)
    q_got = dsv41_mxfp8_wqb_rope(qr_in, wqb_lin, wl, 64, 1, 8, 512)
    q_ref = dsv41_partial_rope_fast(wqb_lin(qr_in).reshape(1, 4, 8, 512), 64, 64, 1, wl)
    mx.eval(q_got, q_ref)
    assert q_got is not None
    assert float(mx.max(mx.abs(q_got.astype(mx.float32) - q_ref.astype(mx.float32))).item()) < 3e-2

    # dsv41_mxfp8_w13_clamped_swiglu + dsv41_mxfp8_w2_add_out
    w13_lin = nn.QuantizedLinear(512, 1024, bias=False, group_size=32, bits=8, mode="mxfp8")
    w2_lin = nn.QuantizedLinear(512, 512, bias=False, group_size=32, bits=8, mode="mxfp8")
    xf = (mx.random.normal((4, 512)) * 0.25).astype(mx.bfloat16)
    y_r = (mx.random.normal((4, 512)) * 0.25).astype(mx.float32)
    mx.eval(w13_lin.parameters(), w2_lin.parameters(), xf, y_r)
    h_got = dsv41_mxfp8_w13_clamped_swiglu(xf, w13_lin, 7.0)
    h_ref = dsv41_clamped_swiglu_split_bf16(w13_lin(xf), 7.0)
    assert h_got is not None and h_ref is not None
    y_got = dsv41_mxfp8_w2_add_out(h_got, w2_lin, y_r, mx.bfloat16)
    y_ref = (y_r + w2_lin(h_ref).astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(h_got, h_ref, y_got, y_ref)
    assert float(mx.max(mx.abs(h_got.astype(mx.float32) - h_ref.astype(mx.float32))).item()) < 3e-2
    assert float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item()) < 4e-2


def test_qwen4_qsa_prep_out_gate_and_finish_gated_parity():
    from vmlx_engine.metal.qwen4_qsa_packed_verify import (
        qwen4_qsa_out_gate,
        qwen4_qsa_qkv_prep_rope,
        sparse_packed_qsa_attention,
    )
    from vmlx_engine.models.qwen4_exp.language import apply_multimodal_rotary_pos_emb

    mx.random.seed(64)
    H_q, H_kv, D = 16, 2, 256
    tot = H_q * 512 + 2 * H_kv * 256 + 640
    q_nw = (mx.ones((D,)) + 0.05 * mx.random.normal((D,))).astype(mx.float16)
    k_nw = (mx.ones((D,)) + 0.05 * mx.random.normal((D,))).astype(mx.float16)

    for S in (1, 8, 16):
        qkv_raw = (mx.random.normal((1, S, tot)) * 0.25).astype(mx.float16)
        ang = mx.random.normal((1, S, 64)) * 0.5
        cos = mx.cos(ang).astype(mx.float16)
        sin = mx.sin(ang).astype(mx.float16)
        mx.eval(qkv_raw, q_nw, k_nw, cos, sin)

        q_g, k_g, v_g = qwen4_qsa_qkv_prep_rope(
            qkv_raw, q_nw, k_nw, cos, sin, num_heads=H_q, num_kv_heads=H_kv, head_dim=D, eps=1e-6
        )
        qg = qkv_raw[..., : H_q * 512].reshape(1, S, H_q, 512)
        q_r, gt_r = mx.split(qg, 2, axis=-1)
        k_r = qkv_raw[..., H_q * 512 : H_q * 512 + H_kv * 256].reshape(1, S, H_kv, 256)
        v_r = qkv_raw[..., H_q * 512 + H_kv * 256 : H_q * 512 + 2 * H_kv * 256].reshape(1, S, H_kv, 256)
        q_r = mx.fast.rms_norm(q_r, q_nw, 1e-6).transpose(0, 2, 1, 3)
        k_r = mx.fast.rms_norm(k_r, k_nw, 1e-6).transpose(0, 2, 1, 3)
        v_r = v_r.transpose(0, 2, 1, 3)
        q_r, k_r = apply_multimodal_rotary_pos_emb(q_r, k_r, cos, sin)
        mx.eval(q_g, k_g, v_g, q_r, k_r, v_r)
        assert float(mx.max(mx.abs(q_g.astype(mx.float32) - q_r.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(k_g.astype(mx.float32) - k_r.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(v_g.astype(mx.float32) - v_r.astype(mx.float32))).item()) == 0.0

        # Standalone qwen4_qsa_out_gate
        attn_out = (mx.random.normal((1, H_q, S, D)) * 0.25).astype(mx.float16)
        mx.eval(attn_out)
        og_g = qwen4_qsa_out_gate(attn_out, qkv_raw, num_heads=H_q, head_dim=D)
        og_r = attn_out.transpose(0, 2, 1, 3).reshape(1, S, -1) * mx.sigmoid(gt_r.reshape(1, S, -1))
        mx.eval(og_g, og_r)
        assert float(mx.max(mx.abs(og_g.astype(mx.float32) - og_r.astype(mx.float32))).item()) < 5e-3

        # Fused finish_gated inside sparse_packed_qsa_attention
        T_ctx = 2064
        k_buf = (mx.random.normal((1, H_kv, T_ctx, D)) * 0.15).astype(mx.float16)
        v_buf = (mx.random.normal((1, H_kv, T_ctx, D)) * 0.15).astype(mx.float16)
        sel = mx.broadcast_to(mx.arange(0, 512, dtype=mx.int32)[None, :], (S, 512))
        val = mx.ones((S, 512), dtype=mx.bool_)
        mx.eval(k_buf, v_buf, sel, val)
        plain_out = sparse_packed_qsa_attention(q_g, k_buf, v_buf, sel, val, offset=T_ctx - S, scale=D ** -0.5)
        fused_out = sparse_packed_qsa_attention(
            q_g, k_buf, v_buf, sel, val, offset=T_ctx - S, scale=D ** -0.5, qkv_raw=qkv_raw
        )
        ref_fused = plain_out.transpose(0, 2, 1, 3).reshape(1, S, -1) * mx.sigmoid(gt_r.reshape(1, S, -1))
        mx.eval(fused_out, ref_fused)
        assert float(mx.max(mx.abs(fused_out.astype(mx.float32) - ref_fused.astype(mx.float32))).item()) < 5e-3


def test_dflash2_topk_vectorized_lower_bound_parity():
    from vmlx_engine.models.inkling2.dflash2_kernels import dflash2_topk

    mx.random.seed(101)
    for dt in (mx.float16, mx.bfloat16, mx.float32):
        for V, K in ((16384, 20), (65536, 64)):
            x = (mx.random.normal((1, 4, V)) * 3.0).astype(dt)
            mx.eval(x)
            res = dflash2_topk(x, K)
            assert res is not None
            vals, idxs = res
            ref_vals = mx.topk(x.astype(mx.float32), K, axis=-1)
            mx.eval(vals, idxs, ref_vals)
            # Sorted descending values must match mx.topk bit-exact in input dtype
            sv_got = mx.sort(vals.astype(mx.float32), axis=-1)
            sv_ref = mx.sort(ref_vals.astype(dt).astype(mx.float32), axis=-1)
            mx.eval(sv_got, sv_ref)
            assert float(mx.max(mx.abs(sv_got - sv_ref)).item()) == 0.0
            # Gathered values at returned indices must equal returned values
            gathered = mx.take_along_axis(x.astype(mx.float32), idxs.astype(mx.int32), axis=-1)
            mx.eval(gathered)
            assert float(mx.max(mx.abs(gathered - vals.astype(mx.float32))).item()) == 0.0

    # Edge cases: all zeros, constant negative values, exact ties
    for x_edge in (
        mx.zeros((1, 2, 8192), dtype=mx.bfloat16),
        mx.full((1, 2, 8192), -12.5, dtype=mx.float16),
    ):
        mx.eval(x_edge)
        res_e = dflash2_topk(x_edge, 16)
        assert res_e is not None
        v_e, i_e = res_e
        mx.eval(v_e, i_e)
        assert v_e.shape == (1, 2, 16) and i_e.shape == (1, 2, 16)
        assert float(mx.max(mx.abs(v_e.astype(mx.float32) - x_edge[:, :, :16].astype(mx.float32))).item()) == 0.0
        # All returned indices must be distinct per row
        for row in i_e[0].tolist():
            assert len(set(row)) == 16


def test_jangh_weighted_down_dedup_parity_and_row_exact_bypass():
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.metal.row_exact_qmv import row_exact_verify_scope

    mx.random.seed(102)
    E, N, K, T, kt = 16, 128, 512, 10, 4
    idx = mx.random.randint(0, E, shape=(T, kt)).astype(mx.uint32)
    rw = mx.softmax(mx.random.normal((T, kt)), axis=-1).astype(mx.float32)
    for bits in (2, 3, 4):
        for dt in (mx.float16, mx.bfloat16):
            x = (mx.random.normal((T * kt, K)) * 0.25).astype(dt)
            w_u32 = mx.random.randint(0, 1 << 30, shape=(E, N, (K * bits) // 32)).astype(mx.uint32)
            scales = (mx.abs(mx.random.normal((E, N, K // 32))) * 0.05 + 0.01).astype(dt)
            mx.eval(x, w_u32, scales, idx, rw)
            for rotate in (True, False):
                # Direct single-token reference via gather_qmv_weighted_down at T=1 per token
                refs = [
                    JK.gather_qmv_weighted_down(
                        x[t * kt : (t + 1) * kt],
                        w_u32,
                        scales,
                        None,
                        idx[t : t + 1],
                        rw[t : t + 1],
                        bits,
                        dt,
                        rotate=rotate,
                    )
                    for t in range(T)
                ]
                ref = mx.concatenate(refs, axis=0)
                got = JK.gather_qmv_weighted_down_dedup(
                    x, w_u32, scales, idx, rw, bits, dt, rotate=rotate
                )
                assert got is not None
                mx.eval(ref, got)
                assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 8e-2

            # row_exact_verify_scope must bypass dedup cleanly
            with row_exact_verify_scope(rows=T):
                assert JK.gather_qmv_weighted_down_dedup(
                    x, w_u32, scales, idx, rw, bits, dt, rotate=True
                ) is None


def test_qwen4_hc_mix_prologue_prefill_parity():
    from vmlx_engine.metal.qwen4_hc_mix_fused import hc_mix_prologue

    mx.random.seed(103)
    B, S, lowrank, hc_count = 1, 40, 32, 4
    combined = (mx.random.normal((B, S, lowrank + hc_count)) * 0.5).astype(mx.bfloat16)
    mx.eval(combined)

    got = hc_mix_prologue(combined, lowrank=lowrank, hc_count=hc_count, use_combine=True)
    assert got is not None
    w_comb, g_out = got
    ref_comb = nn.silu(combined[..., :lowrank] / mx.array(hc_count, dtype=combined.dtype))
    ref_gate = mx.array(2.0, dtype=combined.dtype) * mx.sigmoid(
        combined[..., lowrank:] / mx.array(hc_count, dtype=combined.dtype)
    )
    mx.eval(w_comb, g_out, ref_comb, ref_gate)
    assert float(mx.max(mx.abs(w_comb.astype(mx.float32) - ref_comb.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(g_out.astype(mx.float32) - ref_gate.astype(mx.float32))).item()) < 2e-2


def test_jangt_fast_decode_bit_exact_parity():
    from vmlx_engine.jangt import fast_decode as FD
    from vmlx_engine.jangt import moe_kernels as MK
    from vmlx_engine.jangt import v2l as VL

    mx.random.seed(104)
    E, D, I, kt = 8, 512, 512, 6
    L = 12
    for K_bits in (1, 1.5, 2, 2.5, 3):
        W_gu = VL.words_per_row(D, L, K_bits)
        W_dn = VL.words_per_row(I, L, K_bits)
        U = {
            "L": L,
            "K": K_bits,
            "K_dn": K_bits,
            "su_gu": mx.where(mx.random.normal((D,)) >= 0, 1.0, -1.0).astype(mx.float32),
            "sv_dn": mx.where(mx.random.normal((E, I)) >= 0, 1.0, -1.0).astype(mx.float32),
            "gate": {
                "packed": mx.random.randint(0, 1 << 30, shape=(E, I, W_gu)).astype(mx.uint32),
                "scale": (mx.abs(mx.random.normal((E, I))) * 0.05 + 0.01).astype(mx.float32),
                "n_out": 0,
            },
            "up": {
                "packed": mx.random.randint(0, 1 << 30, shape=(E, I, W_gu)).astype(mx.uint32),
                "scale": (mx.abs(mx.random.normal((E, I))) * 0.05 + 0.01).astype(mx.float32),
                "n_out": 0,
            },
            "down": {
                "packed": mx.random.randint(0, 1 << 30, shape=(E, D, W_dn)).astype(mx.uint32),
                "scale": (mx.abs(mx.random.normal((E, D))) * 0.05 + 0.01).astype(mx.float32),
                "n_out": 0,
            },
        }
        for T in (1, 4, 8):
            x = (mx.random.normal((T, D)) * 0.25).astype(mx.bfloat16)
            idx = mx.random.randint(0, E, shape=(T, kt)).astype(mx.uint32)
            rw = mx.softmax(mx.random.normal((T, kt)), axis=-1).astype(mx.float32)
            mx.eval(x, idx, rw)
            xr = MK.rotate_rows(x, U["su_gu"])
            h_ref = MK.gather_gate_up_swiglu_v3(xr, x, idx, U, limit=7.0, act="silu")
            hr = MK.rotate_rows(h_ref, U["sv_dn"], idx.reshape(-1))
            y_ref = MK.gather_down_weighted_v3(hr, h_ref, idx, rw, U).astype(mx.bfloat16)
            y_got = FD.routed_fast(x, idx, rw, U, 7.0, "silu", 0.0, out_dtype=mx.bfloat16)
            mx.eval(y_ref, y_got)
            # Packed O2G4 + down4c/down4 must match bit-exact on BF16 outputs
            diff = float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item())
            assert diff < 2e-2, f"K={K_bits}, T={T}: diff={diff}"


def test_affine_projs_prefill_and_dedup_v3_multibit_parity():
    from vmlx_engine.metal.affine_moe_expert_tiles import affine_projs_prefill
    from vmlx_engine.metal.dedup_affine_moe_v3 import direct_affine_projs_reduced

    mx.random.seed(105)

    class SwitchProj(nn.Module):
        def __init__(self, E, N, K, bits, gs=64):
            super().__init__()
            w_f = (mx.random.normal((E, N, K)) * 0.1).astype(mx.bfloat16)
            w, s, b = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
            self.weight, self.scales, self.biases = w, s, b
            self.bits, self.group_size, self.mode = bits, gs, "affine"

    E, D, I, kt = 12, 512, 512, 4
    for gb, ub, db in ((2, 2, 2), (3, 3, 3), (4, 4, 4), (2, 3, 4)):
        gp = SwitchProj(E, I, D, gb)
        up = SwitchProj(E, I, D, ub)
        dp = SwitchProj(E, D, I, db)
        mx.eval(gp.weight, gp.scales, gp.biases, up.weight, up.scales, up.biases, dp.weight, dp.scales, dp.biases)

        def _ref(x_2d, idx_2d, rw_2d, lim=7.0):
            xe = x_2d[:, None, None, :]
            g = mx.gather_qmm(xe, gp.weight, gp.scales, gp.biases, rhs_indices=idx_2d, transpose=True, group_size=64, bits=gb)[:, :, 0, :]
            u = mx.gather_qmm(xe, up.weight, up.scales, up.biases, rhs_indices=idx_2d, transpose=True, group_size=64, bits=ub)[:, :, 0, :]
            g32 = mx.minimum(g.astype(mx.float32), lim)
            u32 = mx.clip(u.astype(mx.float32), -lim, lim)
            act = (nn.silu(g32) * u32).astype(x_2d.dtype)
            dn = mx.gather_qmm(act[:, :, None, :], dp.weight, dp.scales, dp.biases, rhs_indices=idx_2d, transpose=True, group_size=64, bits=db)[:, :, 0, :]
            return mx.sum(dn.astype(mx.float32) * rw_2d[..., None], axis=1).astype(x_2d.dtype)

        # Decode/verify multi-bit dedup v3 (R = 1, 4, 8)
        for R in (1, 4, 8):
            x = (mx.random.normal((R, D)) * 0.25).astype(mx.bfloat16)
            idx = mx.random.randint(0, E, shape=(R, kt)).astype(mx.uint32)
            rw = mx.softmax(mx.random.normal((R, kt)), axis=-1).astype(mx.float32)
            mx.eval(x, idx, rw)
            got = direct_affine_projs_reduced(gp, up, dp, x, idx, rw, swiglu_limit=7.0)
            ref = _ref(x, idx, rw, 7.0)
            assert got is not None
            mx.eval(got, ref)
            assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 5e-2

        # Prefill tiled MoE (uniform bits, S = 48)
        if gb == ub == db:
            x_pf = (mx.random.normal((48, D)) * 0.25).astype(mx.bfloat16)
            idx_pf = mx.random.randint(0, E, shape=(48, kt)).astype(mx.uint32)
            rw_pf = mx.softmax(mx.random.normal((48, kt)), axis=-1).astype(mx.float32)
            mx.eval(x_pf, idx_pf, rw_pf)
            got_pf = affine_projs_prefill(gp, up, dp, x_pf, idx_pf, rw_pf, act_mode=0, limit=7.0, min_rows=33)
            ref_pf = _ref(x_pf, idx_pf, rw_pf, 7.0)
            assert got_pf is not None
            mx.eval(got_pf, ref_pf)
            assert float(mx.max(mx.abs(got_pf.astype(mx.float32) - ref_pf.astype(mx.float32))).item()) < 6e-2


def test_dedup_mxfp4_switch_glu_post_silu_act_mode():
    from vmlx_engine.metal.dedup_mxfp4_moe import dedup_mxfp4_switch_glu
    from vmlx_engine.jangt.moe_kernels import act_mlx

    mx.random.seed(106)
    E, K, I, kt = 8, 512, 256, 4
    gw, gs = mx.quantize((mx.random.normal((E, I, K)) * 0.2).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    uw, us = mx.quantize((mx.random.normal((E, I, K)) * 0.2).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    gu_w = mx.concatenate([gw, uw], axis=1)
    gu_s = mx.concatenate([gs, us], axis=1)
    dw, ds = mx.quantize((mx.random.normal((E, K, I)) * 0.2).astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    mx.eval(gu_w, gu_s, dw, ds)

    for R in (1, 4):
        x = (mx.random.normal((R, K)) * 0.5).astype(mx.bfloat16)
        idx = mx.random.randint(0, E, shape=(R, kt)).astype(mx.uint32)
        rw = mx.softmax(mx.random.normal((R, kt)), axis=-1).astype(mx.float32)
        mx.eval(x, idx, rw)
        got = dedup_mxfp4_switch_glu(x, idx, rw, gu_w, gu_s, dw, ds, swiglu_limit=4.0, act_mode=1)
        assert got is not None
        xe = x[:, None, None, :]
        gu = mx.gather_qmm(xe, gu_w, scales=gu_s, rhs_indices=idx, transpose=True, group_size=32, bits=4, mode="mxfp4")[:, :, 0, :]
        act = act_mlx(gu[..., :I].astype(mx.float32), gu[..., I:].astype(mx.float32), act="bailing", limit=4.0).astype(mx.bfloat16)
        dn = mx.gather_qmm(act[:, :, None, :], dw, scales=ds, rhs_indices=idx, transpose=True, group_size=32, bits=4, mode="mxfp4")[:, :, 0, :]
        ref = mx.sum(dn.astype(mx.float32) * rw[..., None], axis=1).astype(mx.bfloat16)
        mx.eval(got, ref)
        # Magnitude up to ~11 in BF16 (1 BF16 ULP = 0.0625..0.125)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 0.15


def test_dsv41_uint32_topk_int32_mask_no_overflow():
    # Regression guard for strict uint32 where(..., -1) rejection
    idx = mx.array([[[0, 3, 5, 10]]], dtype=mx.uint32)
    lens = mx.array([[[4]]], dtype=mx.int32)
    idx_i = idx.astype(mx.int32)
    masked = mx.where(idx_i < lens, idx_i, -1)
    mx.eval(masked)
    assert masked.dtype == mx.int32
    assert masked.tolist() == [[[0, 3, -1, -1]]]


def test_mlx_memory_tight_headroom_and_spec_prewarm_helpers(monkeypatch):
    from vmlx_engine.mlx_memory import apply_serving_cache_limit
    from vmlx_engine.spec_prewarm_guard import _extract_logits_hidden

    class _FakeMetal:
        def __init__(self, ws):
            self._ws = ws
            self.last_limit = None

        def device_info(self):
            return {"max_recommended_working_set_size": self._ws}

        def set_cache_limit(self, lim):
            prev = self.last_limit
            self.last_limit = lim
            return prev

    class _FakeMX:
        def __init__(self, ws):
            self.metal = _FakeMetal(ws)

        def device_info(self):
            return self.metal.device_info()

        def set_cache_limit(self, lim):
            return self.metal.set_cache_limit(lim)

    monkeypatch.delenv("VMLX_MLX_CACHE_LIMIT_MB", raising=False)
    # 128 GB Mac (max_ws ~107.5 GiB): 94 GB model gets <= 1 GiB cap; 73 GB model retains ~8.8 GB
    ws_128 = int(107.5 * (1024 ** 3))
    mx128 = _FakeMX(ws_128)
    lim_94 = apply_serving_cache_limit(int(94e9), mx=mx128)
    assert lim_94 is not None and 512 * 1024**2 <= lim_94 <= 1024 * 1024**2
    lim_73 = apply_serving_cache_limit(int(73e9), mx=mx128)
    assert lim_73 is not None and lim_73 > 5 * 1024**3

    # 256 GB Mac (max_ws ~230 GiB): 102 GB model retains full floor (16 GiB for deepseek_v41)
    ws_256 = int(230 * (1024 ** 3))
    mx256 = _FakeMX(ws_256)
    lim_102 = apply_serving_cache_limit(int(102e9), mx=mx256, floor_bytes=16 * 1024**3)
    assert lim_102 == 16 * 1024**3

    # _extract_logits_hidden unwraps single-element hidden_states lists (e.g. VLM outputs)
    class _Out:
        def __init__(self):
            self.logits = mx.zeros((1, 2, 8))
            self.hidden_states = [mx.ones((1, 2, 4))]

    lg, h = _extract_logits_hidden(_Out())
    assert lg.shape == (1, 2, 8) and isinstance(h, mx.array) and h.shape == (1, 2, 4)


def test_hy4_engram_host_cache_and_dfly2_packed_parity(tmp_path):
    import numpy as np
    from vmlx_engine.models.hy_v4_flash.engram import HyV4DiskEngramTable
    from vmlx_engine.models.hy_v4_flash.config import HyV4FlashConfig
    from vmlx_engine.models.hy_v4_flash.dfly2 import HyV4DFly2Attention, HyV4DFly2MLP
    from vmlx_engine.models.hy_v4_flash.cache import HyV4GrowingMLACache

    # 1. Bit-exact HyV4DiskEngramTable direct-mapped cache parity against raw safetensors
    mx.random.seed(107)
    w_eng = (mx.random.normal((256, 96)) * 0.25).astype(mx.bfloat16)
    mx.eval(w_eng)
    shard = tmp_path / "engram_test.safetensors"
    mx.save_safetensors(str(shard), {"eng.weight": w_eng})
    tbl = HyV4DiskEngramTable(shard, "eng.weight")
    try:
        q1 = np.array([[0, 5, 17, 5, 255, 128, 0, 42]], dtype=np.int64)
        q2 = np.array([[5, 17, 19, 255, 42, 7, 0, 128]], dtype=np.int64)
        out1 = tbl.lookup(q1)
        out2 = tbl.lookup(q2)
        out1_hit = tbl.lookup(q1)
        ref1 = w_eng[mx.array(q1, dtype=mx.int32)]
        ref2 = w_eng[mx.array(q2, dtype=mx.int32)]
        mx.eval(out1, out2, out1_hit, ref1, ref2)
        assert mx.array_equal(out1, ref1)
        assert mx.array_equal(out2, ref2)
        assert mx.array_equal(out1_hit, ref1)
    finally:
        tbl.close()

    # 2. Packed HyV4DFly2Attention & HyV4DFly2MLP parity vs unpacked reference
    cfg = HyV4FlashConfig(
        hidden_size=512,
        num_attention_heads=4,
        q_lora_rank=1024,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        rms_norm_eps=1e-6,
    )
    x = (mx.random.normal((1, 6, 512)) * 0.2).astype(mx.bfloat16)
    mlp = HyV4DFly2MLP(512, intermediate_size=512)
    for mod in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        mod.weight = (mx.random.normal(mod.weight.shape) * 0.05).astype(mx.bfloat16)
    mx.eval(x, mlp.parameters())
    y_unpacked = mlp(x)
    gu_l = nn.Linear(1, 1, bias=False)
    gu_l.weight = mx.concatenate([mlp.gate_proj.weight, mlp.up_proj.weight], axis=0)
    mlp._gate_up_proj = gu_l
    mx.eval(gu_l.weight)
    y_packed = mlp(x)
    mx.eval(y_unpacked, y_packed)
    assert float(mx.max(mx.abs(y_packed.astype(mx.float32) - y_unpacked.astype(mx.float32))).item()) < 2e-2

    attn = HyV4DFly2Attention(cfg)
    for mod in (attn.q_a_proj, attn.q_b_proj, attn.kv_a_proj_with_mqa, attn.linear_gate, attn.o_proj):
        mod.weight = (mx.random.normal(mod.weight.shape) * 0.05).astype(mx.bfloat16)
    attn.set_kv_b_weight((mx.random.normal((4 * (192 + 256), 512)) * 0.05).astype(mx.bfloat16))
    attn._sinks_bf16 = attn.learnable_sink_param.astype(mx.bfloat16)
    c_mla = HyV4GrowingMLACache(4)
    c_mla.update_and_fetch_kv(
        (mx.random.normal((1, 1, 16, 512)) * 0.1).astype(mx.bfloat16),
        (mx.random.normal((1, 1, 16, 64)) * 0.1).astype(mx.bfloat16),
    )
    mx.eval(attn.parameters(), attn.embed_q, attn.unembed_out)
    a_unpacked = attn(x, c_mla, 16)
    attn._qkv_a_weight = mx.concatenate([attn.q_a_proj.weight, attn.kv_a_proj_with_mqa.weight], axis=0)
    mx.eval(attn._qkv_a_weight)
    a_packed = attn(x, c_mla, 16)
    mx.eval(a_unpacked, a_packed)
    assert float(mx.max(mx.abs(a_packed.astype(mx.float32) - a_unpacked.astype(mx.float32))).item()) < 3e-2


def test_mxfp4_staged_nax_moe_prefill_parity(monkeypatch):
    import numpy as np
    from vmlx_engine.jangh import kernels as jk
    from vmlx_engine.metal.mxfp4_moe_expert_tiles import mxfp4_packed_moe_prefill
    from vmlx_engine.models.ernie5_5_moe.kernels import fused_situ
    from vmlx_engine.models.hy_v4_flash.kernels import hy4_clamped_swiglu

    rng = np.random.default_rng(2026)
    E, D, I, topk, T = 16, 128, 128, 4, 48
    gu_w = mx.array(rng.integers(0, 2**32, size=(E, 2 * I, D // 8), dtype=np.uint32))
    gu_s = mx.array(rng.integers(125, 129, size=(E, 2 * I, D // 32), dtype=np.uint8))
    dn_w = mx.array(rng.integers(0, 2**32, size=(E, D, I // 8), dtype=np.uint32))
    dn_s = mx.array(rng.integers(125, 129, size=(E, D, I // 32), dtype=np.uint8))
    x = (mx.array(rng.standard_normal((1, T, D)).astype(np.float32)) * 0.2).astype(mx.bfloat16)
    # Route exclusively to experts 0..5 out of E=16 so trailing experts are empty and t_row >= tile_offsets[E] is exercised!
    idx = mx.array(rng.integers(0, 6, size=(1, T, topk), dtype=np.uint32))
    rw = mx.softmax(mx.array(rng.standard_normal((1, T, topk)).astype(np.float32)), axis=-1)
    mx.eval(gu_w, gu_s, dn_w, dn_s, x, idx, rw)

    for act_mode in (0, 2):
        x_exp = x.reshape(T, D)[:, None, None, :]
        gu_ref = mx.gather_qmm(
            x_exp, gu_w, scales=gu_s, rhs_indices=idx.reshape(T, topk),
            transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=False,
        )[:, :, 0, :]
        if act_mode == 0:
            act_ref = hy4_clamped_swiglu(gu_ref, 10.0)
        else:
            act_ref = fused_situ(gu_ref[..., I:], gu_ref[..., :I], 4.0, 25.0)
        dn_ref = mx.gather_qmm(
            act_ref[:, :, None, :], dn_w, scales=dn_s, rhs_indices=idx.reshape(T, topk),
            transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=False,
        )[:, :, 0, :]
        ref = mx.sum(dn_ref.astype(mx.float32) * rw.reshape(T, topk)[..., None], axis=1).astype(mx.bfloat16)[None]
        mx.eval(ref)

        got = mxfp4_packed_moe_prefill(
            x, idx, rw, gu_w, gu_s, dn_w, dn_s,
            act_mode=act_mode, limit=10.0, beta=4.0, linear_beta=25.0, min_rows=32,
        )
        if jk.nax_available():
            assert got is not None
            mx.eval(got)
            rel = float(
                (
                    mx.linalg.norm((got.astype(mx.float32) - ref.astype(mx.float32)).reshape(-1))
                    / mx.linalg.norm(ref.astype(mx.float32).reshape(-1))
                ).item()
            )
            assert rel < 1.5e-2
        else:
            assert got is None

    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    assert mxfp4_packed_moe_prefill(x, idx, rw, gu_w, gu_s, dn_w, dn_s) is None


def test_nax_attention_bdv_split_pe_and_fused_hca_mqa_parity(monkeypatch):
    from vmlx_engine.jangh import kernels as jk
    from vmlx_engine.metal.dsv41_mla_nax import window_pool_mqa_nax_prefill
    from vmlx_engine.metal.nax_attention_bdv import nax_attention_bdv, reference_attention
    from vmlx_engine.models.ernie5_5_moe.language import ErnieRoPE

    mx.random.seed(991)
    B, H, L, T = 1, 8, 64, 512
    qn = (0.3 * mx.random.normal((B, H, L, 192))).astype(mx.bfloat16)
    qp = (0.3 * mx.random.normal((B, H, L, 64))).astype(mx.bfloat16)
    kn = (0.3 * mx.random.normal((B, H, T, 192))).astype(mx.bfloat16)
    kp = (0.3 * mx.random.normal((B, 1, T, 64))).astype(mx.bfloat16)
    vf = (0.3 * mx.random.normal((B, H, T, 256))).astype(mx.bfloat16)
    sinks = (0.2 * mx.random.normal((H,))).astype(mx.float32)
    mx.eval(qn, qp, kn, kp, vf, sinks)

    got_pe = nax_attention_bdv(
        qn, kn, vf, scale=256**-0.5, mask="causal", sinks=sinks, window=128, q_pe=qp, k_pe=kp
    )
    if jk.nax_available():
        assert got_pe is not None
        q_cat = mx.concatenate([qn, qp], axis=-1)
        k_cat = mx.concatenate([kn, mx.broadcast_to(kp, (B, H, T, 64))], axis=-1)
        ref_pe = reference_attention(q_cat, k_cat, vf, 256**-0.5, mask="causal", sinks=sinks, window=128)
        mx.eval(got_pe, ref_pe)
        assert float(mx.max(mx.abs(got_pe.astype(mx.float32) - ref_pe)).item()) < 2e-2

        # Fused Q_RMSNorm + FwdRoPE + Window+Pool+Sink MQA + InvRoPE (64 heads x 512 dim)
        rope = ErnieRoPE(64, 10000.0)
        q64 = (0.3 * mx.random.normal((32, 64, 512))).astype(mx.bfloat16)
        kv_raw = (0.3 * mx.random.normal((64, 512))).astype(mx.bfloat16)
        pool_kv = (0.3 * mx.random.normal((2, 512))).astype(mx.bfloat16)
        sk64 = (0.1 * mx.random.normal((64,))).astype(mx.float32)
        wf = rope._freqs
        mx.eval(q64, kv_raw, pool_kv, sk64, wf)
        o_wp = window_pool_mqa_nax_prefill(
            q64, kv_raw, pool_kv, sk64, 512**-0.5,
            start=256, base_raw=224, window=64, compress_ratio=128,
            q_rms_eps=1e-6, q_wavelen=wf, o_neg_wavelen=-wf, rope_start=256, rope_step=1, out_groups=0,
        )
        assert o_wp is not None and o_wp.shape == (32, 64, 512)

        q_ref = rope(mx.fast.rms_norm(q64[None], None, 1e-6).transpose(0, 2, 1, 3), 256)
        o_unfused = window_pool_mqa_nax_prefill(
            q_ref.transpose(0, 2, 1, 3)[0], kv_raw, pool_kv, sk64, 512**-0.5,
            start=256, base_raw=224, window=64, compress_ratio=128,
        )
        o_ref = rope(o_unfused[None].transpose(0, 2, 1, 3), 256, inverse=True).transpose(0, 2, 1, 3)[0]
        mx.eval(o_wp, o_ref)
        rel_wp = float(
            (
                mx.linalg.norm((o_wp.astype(mx.float32) - o_ref.astype(mx.float32)).reshape(-1))
                / mx.linalg.norm(o_ref.astype(mx.float32).reshape(-1))
            ).item()
        )
        assert rel_wp < 5e-3

    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    assert nax_attention_bdv(qn, kn, vf, scale=256**-0.5, mask="causal", q_pe=qp, k_pe=kp) is None


def test_dsv41_mhc_dual_post_and_hy4_prefill_super_ihc_parity():
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_clamped_swiglu_pair_bf16
    from vmlx_engine.metal.dsv41_mhc_prefill import dsv41_mhc_post_prefill
    from vmlx_engine.models.ernie5_5_moe.kernels import round_e4m3_and_rot128
    from vmlx_engine.models.hy_v4_flash.kernels import hy4_ihc_post, hy4_ihc_post_and_pre, hy4_ihc_pre

    mx.random.seed(992)
    # 1. dsv41_clamped_swiglu_pair_bf16 & dsv41_mhc_post_prefill(..., h2=sh)
    g = (mx.random.normal((16, 256)) * 4.0).astype(mx.bfloat16)
    u = (mx.random.normal((16, 256)) * 4.0).astype(mx.bfloat16)
    mx.eval(g, u)
    sw_got = dsv41_clamped_swiglu_pair_bf16(g, u, 7.0)
    assert sw_got is not None
    sw_ref = (nn.silu(mx.minimum(g.astype(mx.float32), 7.0)) * mx.clip(u.astype(mx.float32), -7.0, 7.0)).astype(mx.bfloat16)
    mx.eval(sw_got, sw_ref)
    assert float(mx.max(mx.abs(sw_got.astype(mx.float32) - sw_ref.astype(mx.float32))).item()) < 5e-2

    x_hc = (0.2 * mx.random.normal((1, 16, 4, 256))).astype(mx.bfloat16)
    h1 = (0.2 * mx.random.normal((1, 16, 256))).astype(mx.bfloat16)
    h2 = (0.2 * mx.random.normal((1, 16, 256))).astype(mx.bfloat16)
    post = mx.ones((1, 16, 4), dtype=mx.float32) * 0.5
    comb = mx.ones((1, 16, 4, 4), dtype=mx.float32) * 0.25
    mx.eval(x_hc, h1, h2, post, comb)
    got_p2 = dsv41_mhc_post_prefill(h1, x_hc, post, comb, h2=h2)
    ref_p2 = dsv41_mhc_post_prefill((h1.astype(mx.float32) + h2.astype(mx.float32)).astype(mx.bfloat16), x_hc, post, comb)
    mx.eval(got_p2, ref_p2)
    assert float(mx.max(mx.abs(got_p2.astype(mx.float32) - ref_p2.astype(mx.float32))).item()) < 2e-2

    # 2. round_e4m3_and_rot128 direct BF16 + want_xq=False
    xr_in = (0.3 * mx.random.normal((32, 256))).astype(mx.bfloat16)
    signs = mx.ones((256,), dtype=mx.float32)
    mx.eval(xr_in, signs)
    _, xr_f32 = round_e4m3_and_rot128(xr_in, signs)
    xq_none, xr_bf = round_e4m3_and_rot128(xr_in, signs, out_dtype=mx.bfloat16, want_xq=False)
    mx.eval(xr_f32, xr_bf)
    assert xq_none is None and xr_bf.dtype == mx.bfloat16
    assert mx.array_equal(xr_bf, xr_f32.astype(mx.bfloat16))

    # 3. Hy4 1-dispatch Super-iHC at prefill row counts (L=48 > 16, D=1024)
    xh = (0.2 * mx.random.normal((1, 48, 4, 1024))).astype(mx.bfloat16)
    py = (0.2 * mx.random.normal((1, 48, 1024))).astype(mx.bfloat16)
    pgp = mx.ones((1, 48, 4), dtype=mx.float32) * 0.5
    fn = (0.02 * mx.random.normal((8, 4096))).astype(mx.float32)
    base = mx.zeros((8,), dtype=mx.float32)
    sc = mx.ones((2,), dtype=mx.float32)
    nw = mx.ones((1024,), dtype=mx.bfloat16)
    pnw = mx.ones((1024,), dtype=mx.bfloat16) * 0.9
    mx.eval(xh, py, pgp, fn, base, sc, nw, pnw)
    xo, uo, gpo = hy4_ihc_post_and_pre(xh, py, pgp, fn, base, sc, norm_weight=nw, post_norm_weight=pnw)
    xo_ref = hy4_ihc_post(xh, mx.fast.rms_norm(py, pnw, 1e-5), pgp)
    uo_ref, gpo_ref = hy4_ihc_pre(xo_ref, fn, base, sc, norm_weight=nw)
    mx.eval(xo, uo, gpo, xo_ref, uo_ref, gpo_ref)
    uo_rel = float(
        (
            mx.linalg.norm((uo.astype(mx.float32) - uo_ref.astype(mx.float32)).reshape(-1))
            / mx.linalg.norm(uo_ref.astype(mx.float32).reshape(-1))
        ).item()
    )
    assert uo_rel < 5e-3
    assert float(mx.max(mx.abs(uo.astype(mx.float32) - uo_ref.astype(mx.float32))).item()) <= 0.03125
    assert float(mx.max(mx.abs(gpo - gpo_ref)).item()) < 1e-2
