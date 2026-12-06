# SPDX-License-Identifier: Apache-2.0
"""Parity and correctness tests for decode/verify Metal megakernels, lossless rejection sampling, and ANE overlap."""

from __future__ import annotations

import math

import mlx.core as mx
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
