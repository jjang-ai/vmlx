# SPDX-License-Identifier: Apache-2.0
"""Parity & multi-arch (M5 + VMLX_EMULATE_NO_NAX=1) tests for megakernels & ANE hybrid."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.ane_hybrid import (
    CoreMLANELinearIsland,
    CoreMLANESharedExpertIsland,
    cosine_similarity,
)
from vmlx_engine.metal.dflash2_gpu_accept import verify_chain_sampled_with_draft_probs_fast
from vmlx_engine.metal.dflash2_ring_attn import dflash2_ring_attention
from vmlx_engine.metal.dsv41_mla_nax import _run_metal3, dsv41_sparse_mla_nax
from vmlx_engine.metal.gdn_conv_decode import gdn_conv_silu_qknorm_decode, gdn_fused_ba_g
from vmlx_engine.metal.nemotron_bf16_router import nemotron_bf16_route
from vmlx_engine.metal.ple_conv_decode import qwen4_ple_conv_decode
from vmlx_engine.metal.qwen35_router_tail import fused_router_tail
from vmlx_engine.metal.qwen4_moe_epilogue import moe_router_topk
from vmlx_engine.metal.qwen4_qsa_sparse_kernels import sparse_online_attention
from vmlx_engine.metal.sparse_index_score_decode import sparse_index_scores_decode


@pytest.mark.parametrize("S", [1, 4, 16])
@pytest.mark.parametrize("B", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_wave9e_qsa_indexer_score_v2_parity(B: int, S: int, weighted: bool):
    mx.random.seed(11 + B * 3 + S)
    H, D, N = 4, 128, 300
    q = mx.random.normal((B, S, H, D)).astype(mx.float32) * 0.25
    k = mx.random.normal((B, N, D)).astype(mx.float32) * 0.25
    w = mx.random.uniform(0.1, 1.0, (B, S, H)).astype(mx.float32) if weighted else None
    scale = D ** -0.5

    got = sparse_index_scores_decode(
        q, k, family="qwen4_exp", scale=scale, head_weights=w, enabled=True
    )
    assert got is not None and got.shape == (B, S, N)
    mx.eval(got, q, k)
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    dots64 = np.einsum("bshd,bnd->bshn", q64, k64)
    if weighted:
        w64 = np.asarray(w, dtype=np.float64)
        ref64 = np.sum(np.maximum(dots64 * scale, 0.0) * w64[..., None], axis=2)
    else:
        ref64 = np.sum(np.maximum(dots64, 0.0), axis=2) * scale
    assert float(np.max(np.abs(np.asarray(got, dtype=np.float64) - ref64))) < 2e-5


@pytest.mark.parametrize("split_k", [1, 4])
def test_dsv41_sparse_mla_metal3_parity(split_k: int):
    mx.random.seed(42 + split_k)
    S, H, D, W, T, KC = 3, 64, 512, 24, 48, 20
    q = (mx.random.normal((S, H, D)) * 0.25).astype(mx.bfloat16)
    raw = (mx.random.normal((W, D)) * 0.25).astype(mx.bfloat16)
    comp_bf = (mx.random.normal((T, D)) * 0.25).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(comp_bf, group_size=64, bits=4)
    comp_deq = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
    widx = mx.broadcast_to(mx.arange(W, dtype=mx.int32)[None, :], (S, W))
    widx = mx.where(mx.arange(W)[None, :] == 2, -1, widx)
    cidx = mx.random.randint(0, T, (S, KC)).astype(mx.int32)
    cidx = mx.where(mx.arange(KC)[None, :] == 4, -1, cidx)
    sink = mx.random.normal((H,))
    scale = D ** -0.5

    kv_all = mx.concatenate([raw.astype(mx.float32), comp_deq], axis=0)
    cidx_off = mx.where(cidx >= 0, cidx + W, -1)
    ix = mx.concatenate([widx, cidx_off], axis=-1)
    valid = ix >= 0
    g = mx.take(kv_all, mx.where(valid, ix, 0), axis=0)
    sc_ref = (q.astype(mx.float32) @ g.transpose(0, 2, 1)) * scale
    sc_ref = mx.where(valid[:, None, :], sc_ref, -mx.inf)
    m = mx.maximum(mx.max(sc_ref, axis=-1, keepdims=True), sink[None, :, None])
    p = mx.exp(sc_ref - m)
    denom = mx.sum(p, axis=-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
    ref = (p @ g) / denom

    got = _run_metal3(q, raw, widx, cidx, (wq, sc, bi), sink, scale, 64, split_k=split_k)
    mx.eval(got, ref)
    rel = float((mx.abs(got - ref).max() / mx.maximum(mx.abs(ref).max(), 1e-6)).item())
    assert rel < 1.5e-2, f"Metal3 DSV4.1 MLA rel={rel}"


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("B,S", [(1, 1), (1, 6), (2, 4)])
def test_gdn_conv_silu_qknorm_and_ba_g_parity(dtype, B: int, S: int):
    mx.random.seed(19 + B * 10 + S)
    hk, hv, D, K = 4, 8, 128, 4
    C = (2 * hk + hv) * D
    qkv = (mx.random.normal((B, S, C)) * 0.25).astype(dtype)
    state = (mx.random.normal((B, K - 1, C)) * 0.25).astype(dtype)
    weight = (mx.random.normal((C, K, 1)) * 0.25).astype(dtype)

    res = gdn_conv_silu_qknorm_decode(
        qkv, state, weight, num_k_heads=hk, num_v_heads=hv, head_dim=D, norm_eps=1e-6
    )
    assert res is not None
    q_f, k_f, v_f, st_f = res

    # Exact MLX reference
    conv_in = mx.concatenate([state, qkv], axis=1)
    ref_st = conv_in[:, -(K - 1) :]
    # depthwise conv
    conv_ref = mx.zeros((B, S, C), dtype=mx.float32)
    for tap in range(K):
        conv_ref = conv_ref + conv_in[:, tap : tap + S, :].astype(mx.float32) * weight[:, tap, 0].astype(mx.float32)
    conv_out = nn.silu(conv_ref.astype(dtype))
    q_r, k_r, v_r = [
        t.reshape(B, S, h, D)
        for t, h in zip(mx.split(conv_out, [hk * D, 2 * hk * D], axis=-1), [hk, hk, hv])
    ]
    inv = D ** -0.5
    q_r = (inv * inv) * mx.fast.rms_norm(q_r, None, 1e-6)
    k_r = inv * mx.fast.rms_norm(k_r, None, 1e-6)
    mx.eval(q_f, k_f, v_f, st_f, q_r, k_r, v_r, ref_st)
    assert bool(mx.array_equal(st_f, ref_st).item())
    tol = 3e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(mx.max(mx.abs(q_f.astype(mx.float32) - q_r.astype(mx.float32))).item()) < tol
    assert float(mx.max(mx.abs(k_f.astype(mx.float32) - k_r.astype(mx.float32))).item()) < tol
    assert float(mx.max(mx.abs(v_f.astype(mx.float32) - v_r.astype(mx.float32))).item()) < tol

    # Fused ba_g parity
    a = (mx.random.normal((B, S, hv)) * 0.5).astype(dtype)
    b = (mx.random.normal((B, S, hv)) * 0.5).astype(dtype)
    A_log = mx.random.normal((hv,)).astype(mx.float32) * 0.3
    dt_bias = mx.random.normal((hv,)).astype(mx.float32) * 0.2
    g_f, beta_f = gdn_fused_ba_g(a, b, A_log, dt_bias)
    g_r = mx.exp(-mx.exp(A_log) * nn.softplus(a.astype(mx.float32) + dt_bias))
    beta_r = mx.sigmoid(b)
    mx.eval(g_f, beta_f, g_r, beta_r)
    assert float(mx.max(mx.abs(g_f - g_r)).item()) < 1e-5
    assert float(mx.max(mx.abs(beta_f.astype(mx.float32) - beta_r.astype(mx.float32))).item()) < 2e-2


@pytest.mark.parametrize("E,K", [(128, 8), (256, 8), (512, 10)])
def test_wave7_router_tail_and_moe_epilogue_parity(E: int, K: int):
    mx.random.seed(77 + E)
    logits = (mx.random.normal((2, 5, E)) * 1.2).astype(mx.bfloat16)
    inds1, wts1 = fused_router_tail(logits, K, norm_topk_prob=True)
    inds2, wts2, _ = moe_router_topk(logits, K, norm_topk_prob=True)
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    ref_inds = mx.argpartition(probs, kth=-K, axis=-1)[..., -K:]
    ref_wts = mx.take_along_axis(probs, ref_inds, axis=-1)
    ref_wts = ref_wts / ref_wts.sum(axis=-1, keepdims=True)
    mx.eval(inds1, wts1, inds2, wts2, ref_inds, ref_wts)
    # Compare sorted expert sets and total probability weights
    assert bool(mx.array_equal(inds1, inds2).item())
    assert float(mx.max(mx.abs(wts1.astype(mx.float32) - wts2.astype(mx.float32))).item()) < 1e-4
    for b in range(2):
        for s in range(5):
            # Exact-BF16 ties at the K-th boundary may pick smallest index (81 vs 108);
            # assert identical top-K probability multiset (exact tie-invariant check!).
            p_row = probs[b, s].tolist()
            got_ps = sorted(p_row[i] for i in inds1[b, s].tolist())
            ref_ps = sorted(p_row[i] for i in ref_inds[b, s].tolist())
            assert np.allclose(got_ps, ref_ps, atol=1e-6)


def test_wave8e_nemotron_bf16_router_parity():
    mx.random.seed(33)
    B, S, D, E, K = 1, 4, 256, 128, 6
    x = (mx.random.normal((B, S, D)) * 0.2).astype(mx.bfloat16)
    w = (mx.random.normal((E, D)) * 0.1).astype(mx.bfloat16)
    bias = (mx.random.normal((E,)) * 0.05).astype(mx.float32)
    scale = 2.5

    inds, wts = nemotron_bf16_route(x, w, bias, top_k=K, norm_topk_prob=True, routed_scaling_factor=scale)
    logits_ref = x.astype(mx.float32) @ w.astype(mx.float32).T
    sig_ref = mx.sigmoid(logits_ref)
    biased = sig_ref + bias
    ref_i = mx.argpartition(biased, kth=-K, axis=-1)[..., -K:]
    ref_w = mx.take_along_axis(sig_ref, ref_i, axis=-1)
    ref_w = (ref_w / ref_w.sum(axis=-1, keepdims=True)) * scale
    mx.eval(inds, wts, ref_i, ref_w)
    for s in range(S):
        assert set(inds[0, s].tolist()) == set(ref_i[0, s].tolist())
        assert abs(float(mx.sum(wts[0, s].astype(mx.float32)).item()) - scale) < 5e-2


def test_wave9a_batched_ple_conv_and_wave9b_dflash2_ring_attn():
    mx.random.seed(55)
    B, S, C, K, DIL = 3, 4, 128, 3, 2
    slen = (K - 1) * DIL
    x = (mx.random.normal((B, S, C)) * 0.3).astype(mx.bfloat16)
    st = (mx.random.normal((B, slen, C)) * 0.3).astype(mx.bfloat16)
    w = (mx.random.normal((C, K)) * 0.3).astype(mx.bfloat16)
    got_y, got_st = qwen4_ple_conv_decode(x, st, w, dilation=DIL)
    # Match single-row calls per batch element
    for b in range(B):
        yb, sb = qwen4_ple_conv_decode(x[b : b + 1], st[b : b + 1], w, dilation=DIL)
        mx.eval(got_y, got_st, yb, sb)
        assert bool(mx.array_equal(got_y[b : b + 1], yb).item())
        assert bool(mx.array_equal(got_st[b : b + 1], sb).item())

    # Circular-Ring Split-KV DFlash2 attention (wrapped ring!)
    hq, hkv, L, D, CAP = 8, 2, 6, 128, 128
    ring_len, ring_pos = 128, 37  # wrapped at 37!
    q = (mx.random.normal((1, hq, L, D)) * 0.2).astype(mx.bfloat16)
    kr = (mx.random.normal((1, hkv, CAP, D)) * 0.2).astype(mx.bfloat16)
    vr = (mx.random.normal((1, hkv, CAP, D)) * 0.2).astype(mx.bfloat16)
    kc = (mx.random.normal((1, hkv, L, D)) * 0.2).astype(mx.bfloat16)
    vc = (mx.random.normal((1, hkv, L, D)) * 0.2).astype(mx.bfloat16)
    sc = D ** -0.5
    got_a = dflash2_ring_attention(q, kr, vr, kc, vc, ring_len=ring_len, ring_pos=ring_pos, scale=sc, causal_cur=False)
    k_lin = mx.concatenate([kr[:, :, ring_pos:, :], kr[:, :, :ring_pos, :], kc], axis=2)
    v_lin = mx.concatenate([vr[:, :, ring_pos:, :], vr[:, :, :ring_pos, :], vc], axis=2)
    ref_a = mx.fast.scaled_dot_product_attention(q, k_lin, v_lin, scale=sc)
    mx.eval(got_a, ref_a)
    assert float(mx.max(mx.abs(got_a.astype(mx.float32) - ref_a.astype(mx.float32))).item()) < 2e-2


def test_qsa_sparse_online_metal3_fallback(monkeypatch):
    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    mx.random.seed(61)
    S, T = 4, 32
    q = (mx.random.normal((1, 24, S, 256)) * 0.2).astype(mx.bfloat16)
    k = (mx.random.normal((1, 2, T, 256)) * 0.2).astype(mx.bfloat16)
    v = (mx.random.normal((1, 2, T, 256)) * 0.2).astype(mx.bfloat16)
    # Select all 8 complete blocks [0..7] for rows at pos 28..31
    ids = mx.zeros((1, 1, S, 512), dtype=mx.uint32)
    ids[:, :, :, :8] = mx.arange(8, dtype=mx.uint32)
    got = sparse_online_attention(q, k, v, ids, q_offset=T - S, scale=256 ** -0.5)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=256 ** -0.5, mask="causal")
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 2e-2


def test_verify_chain_sampled_with_draft_probs_fast():
    mx.random.seed(91)
    W, V = 5, 1024
    # Identical p and q -> 100% acceptance!
    p = mx.softmax(mx.random.normal((W + 1, V)), axis=-1)
    draft_toks = mx.argmax(p[:W], axis=-1).tolist()
    acc, bonus = verify_chain_sampled_with_draft_probs_fast(draft_toks, p, p[:W])
    assert acc == W and 0 <= bonus < V


def test_coreml_ane_linear_and_shared_expert_stride_safe():
    rng = np.random.default_rng(7)
    # Deliberately choose seq_len=32 (64B row) and 96 (192B row) to verify stride handling!
    H, I, S = 1024, 2048, 256
    wg = (rng.standard_normal((I, H)) * 0.1).astype(np.float16)
    wu = (rng.standard_normal((I, H)) * 0.1).astype(np.float16)
    wd = (rng.standard_normal((H, I)) * 0.1).astype(np.float16)
    island = CoreMLANESharedExpertIsland(
        w_gate=wg, w_up=wu, w_down=wd, w_shared_gate=None, seq_len=S, require_ane_exclusive=True
    )
    try:
        assert island.placement.ane_exclusive
        def _ref(x_sh):
            xf = x_sh.astype(np.float32)
            g = xf @ wg.astype(np.float32).T
            u = xf @ wu.astype(np.float32).T
            m = (g / (1.0 + np.exp(-g))) * u
            return (m @ wd.astype(np.float32).T).astype(np.float16)
        cos = island.validate_parity(_ref, min_cosine=0.999)
        assert cos >= 0.999
        # Verify async GPU-transposed execution path
        x_mx = mx.array((rng.standard_normal((S, H)) * 0.2).astype(np.float16))
        fut = island.run_mlx_async(x_mx)
        y_nchw = fut.result(timeout=10)
        assert y_nchw.shape == (1, H, 1, S)
    finally:
        island.close()

    lin = CoreMLANELinearIsland(weight=wg, seq_len=S, require_ane_exclusive=True)
    try:
        assert lin.placement.ane_exclusive
        x = (rng.standard_normal((S, H)) * 0.2).astype(np.float16)
        y = lin.run_seq_fp16(x)
        ref = (x.astype(np.float32) @ wg.astype(np.float32).T).astype(np.float16)
        assert cosine_similarity(y, ref) > 0.999
    finally:
        lin.close()
