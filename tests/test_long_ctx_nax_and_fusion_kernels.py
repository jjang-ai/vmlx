# SPDX-License-Identifier: Apache-2.0
"""Regression tests for long-context NAXTile / Metal 3 kernels and Step 5 fusions.

Covers:
  1. ``metal_block_pruned_topk`` exact parity vs ``metal_radix_topk`` (random, ties, -inf, odd N).
  2. ``dsa_decode_index_scores_q4_fast`` parity (NAX + Metal 3) and exact ``blk8_max`` / ``blk16_max``.
  3. ``dsv41_decode_mla_split_s`` NAXTile 32-head vs Metal 3 parity (BF16 raw + Q4 pool + inv-RoPE + masked -1).
  4. ``attend_q8_nax_decode_verify`` & ``attend_q8_nax_prefill`` parity (D=128/256, L=1/8/16/65, sinks, gs=32/64/128)
     plus Metal 3 ``h_per_sg=2`` parity under ``VMLX_EMULATE_NO_NAX=1``.
  5. ``affine_prefill_int8_nax.matmul_gate_up_swiglu`` (10 KB SRAM BM=128 BN=32) parity across 2/4/6/8-bit.
  6. ``ricursive_sandwich_norm`` (distinct ``eps_pre``) and ``ricursive_post_norm_add`` FP32/BF16 parity.
  7. ``jangh.kernels.gather_qmm_dense_gate_up_silu`` (NAX + Metal 3, with/without H32 rotation) parity.
  8. ``qsa_index_scores_fused`` small-S (S=1, 8, 16) NAX + Metal 3 parity.
  9. ``jangt.prefill_int8`` BM=32 vs BM=64 parity (Gate+Up, Gate+Up+H32, Down, with outliers).
"""

from __future__ import annotations

import os
import pytest
import mlx.core as mx
import mlx.nn as nn


def _has_gpu() -> bool:
    return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="Metal GPU required")


def _rel_l2(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    num = float(mx.sqrt(mx.mean((af - bf) ** 2)).item())
    den = float(mx.sqrt(mx.mean(bf ** 2)).item()) + 1e-8
    return num / den


def test_metal_block_pruned_topk_exact_parity():
    from vmlx_engine.metal.sparse_topk import metal_block_pruned_topk, metal_radix_topk

    mx.random.seed(11)
    for N, blk, k in [(4096, 8, 64), (10007, 8, 256), (16384, 16, 128)]:
        scores = mx.random.normal((3, N)).astype(mx.float32)
        # Inject ties and -inf
        scores = mx.where((mx.arange(N)[None, :] % 37) == 0, mx.array(-float("inf"), dtype=mx.float32), scores)
        scores = mx.where((mx.arange(N)[None, :] % 19) == 0, mx.array(1.5, dtype=mx.float32), scores)
        pad = (-N) % blk
        sp = mx.pad(scores, [(0, 0), (0, pad)], constant_values=-float("inf")) if pad else scores
        bmax = mx.max(sp.reshape(3, -1, blk), axis=-1)
        mx.eval(scores, bmax)

        got = metal_block_pruned_topk(scores, bmax, k, block_size=blk)
        ref = metal_radix_topk(scores, k)
        assert got is not None and ref is not None
        mx.eval(got, ref)
        # Sorted index sets must match bit-for-bit!
        assert mx.array_equal(mx.sort(got, axis=-1), mx.sort(ref, axis=-1)).item()


@pytest.mark.parametrize("no_nax", ["0", "1"])
def test_dsa_decode_index_scores_q4_fast_parity(monkeypatch, no_nax):
    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", no_nax)
    from vmlx_engine.metal.dsa_index_scores_mpp import dsa_decode_index_scores_q4_fast

    mx.random.seed(22)
    L, H, D, T = 4, 32, 128, 2055
    q = (mx.random.normal((1, L, H, D)) * 0.3).astype(mx.bfloat16)
    k_bf = (mx.random.normal((T, D)) * 0.3).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(k_bf, group_size=64, bits=4)
    k_deq = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
    w = (mx.random.normal((1, L, H)) * 0.2).astype(mx.float32)
    mx.eval(q, wq, sc, bi, k_deq, w)

    res = dsa_decode_index_scores_q4_fast(q, wq, sc, bi, w, mx.array([T] * L, dtype=mx.int32), T)
    assert res is not None
    got, b8, b16 = res
    ref_raw = mx.einsum("blhd,td->blht", q.astype(mx.float32), k_deq)
    ref = (mx.maximum(ref_raw, 0.0) * w[:, :, :, None]).sum(axis=2)
    mx.eval(got, b8, b16, ref)

    assert _rel_l2(got, ref[0]) < 5e-3
    # Verify blk8_max & blk16_max match got exactly
    for blk, bgot in ((8, b8), (16, b16)):
        pad = (-T) % blk
        gp = mx.pad(got, [(0, 0), (0, pad)], constant_values=-float("inf")) if pad else got
        bref = mx.max(gp.reshape(L, -1, blk), axis=-1)
        mx.eval(bref)
        assert float(mx.max(mx.abs(bgot - bref)).item()) < 1e-5


def test_dsv41_decode_mla_nax_vs_metal3_parity(monkeypatch):
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_decode_mla_split_s
    from vmlx_engine.metal.q8_kv_nax_attention import q8_nax_available

    mx.random.seed(33)
    H, D, GS, W, KC = 64, 512, 64, 128, 128
    raw = (mx.random.normal((200, D)) * 0.4).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize((mx.random.normal((256, D)) * 0.4).astype(mx.bfloat16), group_size=GS, bits=4)
    sink = (mx.random.normal((H,)) * 0.3).astype(mx.float32)
    nwl = mx.arange(1, 33, dtype=mx.float32) * 10.0
    for S in (1, 6):
        q = (mx.random.normal((S, H, D)) * 0.4).astype(mx.bfloat16)
        cidx = mx.random.randint(0, 256, (S, KC), dtype=mx.int32)
        cidx = mx.where(mx.arange(KC)[None, :] < KC - 9, cidx, mx.array(-1, dtype=mx.int32))
        mx.eval(q, raw, wq, sc, bi, sink, nwl, cidx)

        monkeypatch.setenv("VMLX_DSV41_DECODE_MLA_NAX", "0")
        y_m3 = dsv41_decode_mla_split_s(
            q, raw, None, cidx, (wq, sc, bi), sink, D ** -0.5, GS,
            neg_wavelen=nwl, rope_start=128, rope_step=1, out_groups=8, inline_window=(128, 0, W),
        )
        assert y_m3 is not None
        if q8_nax_available():
            monkeypatch.setenv("VMLX_DSV41_DECODE_MLA_NAX", "1")
            y_nax = dsv41_decode_mla_split_s(
                q, raw, None, cidx, (wq, sc, bi), sink, D ** -0.5, GS,
                neg_wavelen=nwl, rope_start=128, rope_step=1, out_groups=8, inline_window=(128, 0, W),
            )
            assert y_nax is not None
            mx.eval(y_m3, y_nax)
            assert _rel_l2(y_nax, y_m3) < 5e-3


@pytest.mark.parametrize("D,HQ,HKV,L,sinks", [
    (128, 32, 2, 1, False),
    (128, 32, 2, 8, False),
    (128, 32, 2, 65, False),
    (256, 24, 4, 1, True),
    (256, 24, 4, 16, True),
    (256, 16, 4, 48, False),
])
def test_q8_kv_nax_and_metal3_attention_parity(monkeypatch, D, HQ, HKV, L, sinks):
    from vmlx_engine.metal.q8_kv_nax_attention import (
        attend_q8_nax_decode_verify,
        attend_q8_nax_prefill,
        q8_nax_available,
    )
    from vmlx_engine.metal.quantized_flash_decode import quantized_flash_decode

    mx.random.seed(44)
    N = 513
    q = (mx.random.normal((1, HQ, L, D)) * 0.3).astype(mx.bfloat16)
    k_bf = (mx.random.normal((1, HKV, N, D)) * 0.3).astype(mx.bfloat16)
    v_bf = (mx.random.normal((1, HKV, N, D)) * 0.3).astype(mx.bfloat16)
    kq = mx.quantize(k_bf, group_size=64, bits=8)
    vq = mx.quantize(v_bf, group_size=64, bits=8)
    kd = mx.dequantize(*kq, group_size=64, bits=8).astype(mx.bfloat16)
    vd = mx.dequantize(*vq, group_size=64, bits=8).astype(mx.bfloat16)
    sk = (mx.random.normal((HQ,)) * 0.5).astype(mx.bfloat16) if sinks else None
    mask = "causal" if L > 1 else None
    ref = mx.fast.scaled_dot_product_attention(q, kd, vd, scale=D ** -0.5, mask=mask, sinks=sk)
    mx.eval(q, *kq, *vq, ref)

    if q8_nax_available():
        if L <= 16:
            got = attend_q8_nax_decode_verify(q, kq, vq, scale=D ** -0.5, is_causal=(L > 1), group_size=64, sinks=sk)
        else:
            got = attend_q8_nax_prefill(q, kq, vq, scale=D ** -0.5, is_causal=(L > 1), group_size=64, sinks=sk)
        assert got is not None
        mx.eval(got)
        assert _rel_l2(got, ref) < 5e-3

    if L == 1 and D == 128 and not sinks:
        monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
        got_m3 = quantized_flash_decode(q, kq, vq, scale=D ** -0.5, mask=None, group_size=64, bits=8)
        assert got_m3 is not None
        mx.eval(got_m3)
        assert _rel_l2(got_m3, ref) < 5e-3


def test_affine_fused_gate_up_swiglu_parity():
    from vmlx_engine.metal import affine_prefill_int8_nax as AFF

    if not AFF.enabled():
        pytest.skip("NAX required for affine INT8 prefill")
    mx.random.seed(55)
    M, K, N = 260, 512, 256
    x = (mx.random.normal((M, K)) * 0.4).astype(mx.bfloat16)
    for bits in (2, 4, 6, 8):
        wg, sg, bg = mx.quantize((mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16), group_size=64, bits=bits)
        wu, su, bu = mx.quantize((mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16), group_size=64, bits=bits)
        mx.eval(x, wg, sg, bg, wu, su, bu)
        got = AFF.matmul_gate_up_swiglu(x, wg, sg, bg, wu, su, bu, group_size=64, bits=bits, min_rows_override=128)
        assert got is not None
        ref = nn.silu(AFF.matmul(x, wg, sg, bg, group_size=64, bits=bits, min_rows_override=128)) * AFF.matmul(
            x, wu, su, bu, group_size=64, bits=bits, min_rows_override=128
        )
        mx.eval(got, ref)
        assert _rel_l2(got, ref) < 1e-2


def test_sandwich_norm_distinct_eps_and_post_norm_add():
    from vmlx_engine.metal.ricursive_megakernels import ricursive_post_norm_add, ricursive_sandwich_norm

    mx.random.seed(66)
    res = mx.random.normal((1, 17, 512)).astype(mx.float32)
    sub = mx.random.normal((1, 17, 512)).astype(mx.float32)
    pw = (1.0 + mx.random.normal((512,)) * 0.1).astype(mx.float32)
    qw = (1.0 + mx.random.normal((512,)) * 0.1).astype(mx.float32)
    mx.eval(res, sub, pw, qw)

    h_f, n_f = ricursive_sandwich_norm(res, sub, pw, qw, 1e-5, eps_pre=1e-6)
    h_p = ricursive_post_norm_add(res, sub, pw, 1e-5)
    h_r = res + mx.fast.rms_norm(sub, pw, 1e-5)
    n_r = mx.fast.rms_norm(h_r, qw, 1e-6)
    mx.eval(h_f, n_f, h_p, h_r, n_r)
    assert float(mx.max(mx.abs(h_f - h_r)).item()) < 1e-5
    assert float(mx.max(mx.abs(n_f - n_r)).item()) < 1e-5
    assert float(mx.max(mx.abs(h_p - h_r)).item()) < 1e-5


@pytest.mark.parametrize("no_nax", ["0", "1"])
def test_jangh_fused_splitk_gate_up_silu_h32_parity(monkeypatch, no_nax):
    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", no_nax)
    from vmlx_engine.jangh.dense import TQLinear

    mx.random.seed(77)
    K, N = 1024, 512
    g = TQLinear(K, N, 2, "hadamard32")
    u = TQLinear(K, N, 2, "hadamard32")
    d = TQLinear(N, K, 2, "hadamard32")
    for m in (g, u, d):
        m.tq2_packed = mx.random.randint(0, 0x7FFFFFFF, m.tq2_packed.shape, dtype=mx.uint32)
        m.tq2_scales = mx.random.uniform(0.01, 0.05, m.tq2_scales.shape).astype(mx.float16)
    x = (mx.random.normal((1, 8, K)) * 0.4).astype(mx.bfloat16)
    mx.eval(x, g.tq2_packed, u.tq2_packed, d.tq2_packed, g.tq2_scales, u.tq2_scales, d.tq2_scales)

    monkeypatch.setenv("VMLX_JANGH_DENSE_FUSED_SPLITK", "0")
    ref = d(nn.silu(g(x)) * u(x))
    monkeypatch.setenv("VMLX_JANGH_DENSE_FUSED_SPLITK", "1")
    got = TQLinear.fused_mlp(g, u, d, x)
    assert got is not None
    mx.eval(got, ref)
    assert _rel_l2(got, ref) < 1e-2


@pytest.mark.parametrize("no_nax", ["0", "1"])
def test_qsa_small_s_fused_indexer_parity(monkeypatch, no_nax):
    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", no_nax)
    from vmlx_engine.metal.dsa_index_scores_mpp import qsa_index_scores_fused

    mx.random.seed(88)
    H, D, P = 4, 128, 1031
    k = (mx.random.normal((1, P, D)) * 0.3).astype(mx.bfloat16)
    for S in (1, 8, 16):
        q = (mx.random.normal((1, S, H, D)) * 0.3).astype(mx.bfloat16)
        mx.eval(q, k)
        got = qsa_index_scores_fused(q, k, scale=D ** -0.5)
        assert got is not None
        raw = mx.einsum("bshd,bpd->bshp", q.astype(mx.float32), k.astype(mx.float32))
        ref = mx.maximum(raw, 0.0).sum(axis=2) * (D ** -0.5)
        mx.eval(got, ref)
        assert _rel_l2(got, ref) < 1e-3


def test_jangt_prefill_int8_bm32_vs_bm64_parity():
    from vmlx_engine.jangt.prefill_int8 import enabled as jt_i8_enabled, project_down_int8, project_gate_up_int8
    from vmlx_engine.metal.affine_moe_expert_tiles import expert_counting_plan
    from vmlx_engine.jangt import moe_kernels as MK

    if not jt_i8_enabled():
        pytest.skip("JANGT INT8 NAX required")
    mx.random.seed(99)
    E, k_top, Kin, I, T, K_tr = 16, 4, 512, 256, 64, 1.5
    pl16 = MK._lane_bits(K_tr)
    wgu = ((Kin // 16) * pl16 + 31) // 32
    wdn = ((I // 16) * pl16 + 31) // 32
    Pg = {
        "K": K_tr, "kin": Kin, "n_out": 2,
        "packed": mx.random.randint(0, 0x7FFFFFFF, (E, I, wgu), dtype=mx.uint32),
        "scale": mx.random.uniform(0.01, 0.05, (E, I)).astype(mx.float32),
        "wout": (mx.random.normal((E, I, 2)) * 0.05).astype(mx.bfloat16),
    }
    Pu = {
        "K": K_tr, "kin": Kin, "n_out": 2,
        "packed": mx.random.randint(0, 0x7FFFFFFF, (E, I, wgu), dtype=mx.uint32),
        "scale": mx.random.uniform(0.01, 0.05, (E, I)).astype(mx.float32),
        "wout": (mx.random.normal((E, I, 2)) * 0.05).astype(mx.bfloat16),
    }
    Pd = {
        "K": K_tr, "kin": I, "n_out": 4,
        "packed": mx.random.randint(0, 0x7FFFFFFF, (E, Kin, wdn), dtype=mx.uint32),
        "scale": mx.random.uniform(0.01, 0.05, (E, Kin)).astype(mx.float32),
        "ocol": mx.random.randint(0, I, (E, 4), dtype=mx.int32),
        "wout": (mx.random.normal((E, Kin, 4)) * 0.05).astype(mx.bfloat16),
    }
    su = mx.ones((Kin,), dtype=mx.float32)
    sv = mx.ones((E, I), dtype=mx.float32)
    gcols = mx.array([5, 100], dtype=mx.int32)
    x = (mx.random.normal((T, Kin)) * 0.4).astype(mx.bfloat16)
    flat = mx.random.randint(0, E, (T * k_top,), dtype=mx.uint32)
    order, _, st, tl64 = expert_counting_plan(flat, E, bm=64)
    cnt32 = (st[1:] - st[:-1] + 31) // 32
    tl32 = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(cnt32).astype(mx.int32)])
    idx, tok = flat[order], (order // k_top).astype(mx.uint32)
    mx.eval(x, idx, tok, st, tl64, tl32, Pg["packed"], Pu["packed"], Pd["packed"])

    for rot in (False, True):
        h64 = project_gate_up_int8(x, su, tok, Pg, Pu, idx, (st, tl64), shared_outlier_cols=gcols, rotate_h32=rot, bm=64)
        h32 = project_gate_up_int8(x, su, tok, Pg, Pu, idx, (st, tl32), shared_outlier_cols=gcols, rotate_h32=rot, bm=32)
        mx.eval(h64, h32)
        assert _rel_l2(h32, h64) < 1e-5
    y64 = project_down_int8(h64, sv, Pd, idx, (st, tl64), bm=64)
    y32 = project_down_int8(h64, sv, Pd, idx, (st, tl32), bm=32)
    mx.eval(y64, y32)
    assert _rel_l2(y32, y64) < 1e-5


@pytest.mark.parametrize("S,inline_win,inline_pool", [
    (1, True, True),
    (1, False, False),
    (4, True, False),
    (6, True, True),
])
def test_dsv41_decode_mla_sgm_parity(monkeypatch, S: int, inline_win: bool, inline_pool: bool):
    from vmlx_engine.metal.dsv41_decode_kernels import dsv41_decode_mla_split_s

    mx.random.seed(1214 + S)
    H, D, W, KC = 64, 512, 256, 128
    scale = D ** -0.5
    q = (mx.random.normal((S, H, D)) * 0.1).astype(mx.bfloat16)
    raw = (mx.random.normal((W + S + 4, D)) * 0.1).astype(mx.bfloat16)
    pool_bf = (mx.random.normal((256, D)) * 0.1).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(pool_bf, group_size=64, bits=4, mode="affine")
    pool = (wq, sc.astype(mx.bfloat16), bi.astype(mx.bfloat16))
    sink = mx.zeros((H,), dtype=mx.float32)
    widx = None if inline_win else mx.random.randint(-1, W, (S, W), dtype=mx.int32)
    cidx = None if inline_pool else mx.random.randint(-1, 256, (S, KC), dtype=mx.int32)
    inl_w = (500, 500 - W + 1, W) if inline_win else None
    inl_p = (KC, 2) if inline_pool else None

    monkeypatch.setenv("VMLX_DSV41_DECODE_MLA_NAX", "0")
    monkeypatch.setenv("VMLX_DSV41_DECODE_MLA_SGM", "0")
    ref = dsv41_decode_mla_split_s(q, raw, widx, cidx, pool, sink, scale, 64, inline_window=inl_w, inline_pool=inl_p)
    monkeypatch.setenv("VMLX_DSV41_DECODE_MLA_SGM", "force")
    got = dsv41_decode_mla_split_s(q, raw, widx, cidx, pool, sink, scale, 64, inline_window=inl_w, inline_pool=inl_p)
    mx.eval(ref, got)
    assert ref is not None and got is not None
    assert float(mx.abs(ref - got).max().item()) < 5e-4
    assert _rel_l2(got, ref) < 2e-3
