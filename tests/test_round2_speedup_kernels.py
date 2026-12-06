# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical parity tests for fused prefill, attention, MoE, and speculative kernels."""
from __future__ import annotations

import os

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="requires Apple Silicon Metal GPU",
)


def _cosine(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = float(mx.sum(af * bf))
    den = float(mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf))) + 1e-12
    return num / den


# ---------------------------------------------------------------------------
# 1. NAX uint8 x uint2b -> int32 2-bit prefill/verify kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("ternary", [False, True])
@pytest.mark.parametrize("M", [8, 64])
def test_nax_int8_2bit_prefill_accuracy(dtype, ternary, M):
    from vmlx_engine.metal import nax_int8_2bit_prefill as N2

    if not N2.available():
        pytest.skip("requires Apple10+ NAX int8x2b")

    mx.random.seed(11)
    K, N = 256, 256
    if ternary:
        w_vals = (mx.random.randint(0, 3, shape=(N, K)).astype(dtype) - 1.0) * 0.25
        wq, sc, bi = mx.quantize(w_vals, group_size=128, bits=2)
    else:
        w_f = (mx.random.normal((N, K)) * 0.25).astype(dtype)
        wq, sc, bi = mx.quantize(w_f, group_size=128, bits=2)
    x = (mx.random.normal((M, K)) * 0.25).astype(dtype)
    mx.eval(wq, sc, bi, x)

    meta = N2.prepare_weight_meta(wq, sc, bi, is_ternary=ternary)
    qa, sa_t, sqa_t = N2.quantize_activations_u8(x)
    got = N2.nax_u8_u2b_matmul(qa, sa_t, sqa_t, wq, meta, out_dtype=dtype)
    if ternary:
        # Reference for ternary: q in {0,1,2} -> (q - 1) * scale
        ref = mx.quantized_matmul(x, wq, scales=sc, biases=-sc, transpose=True, group_size=128, bits=2)
    else:
        ref = mx.quantized_matmul(x, wq, scales=sc, biases=bi, transpose=True, group_size=128, bits=2)
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert _cosine(got, ref) > 0.999


def test_nax_int8_2bit_respects_no_nax_emulation(monkeypatch):
    from vmlx_engine.metal import nax_int8_2bit_prefill as N2

    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    assert N2.available() is False


# ---------------------------------------------------------------------------
# 2. Expert-aligned Affine MoE Prefill (NAX and Metal 3 Steel parity)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("emulate_no_nax", ["0", "1"])
@pytest.mark.parametrize("bits_gu_dn", [(4, 4, 4), (2, 3, 2), (6, 6, 4), (8, 8, 8)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_affine_moe_expert_tiles_nax_and_metal3(monkeypatch, emulate_no_nax, bits_gu_dn, dtype):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
    from vmlx_engine.metal.affine_moe_expert_tiles import affine_switchglu_prefill

    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", emulate_no_nax)
    bg, bu, bd = bits_gu_dn
    mx.random.seed(23)
    E, H, I, T, K = 8, 128, 128, 72, 2

    def _mk_proj(in_d, out_d, bits, gs=64):
        p = QuantizedSwitchLinear(in_d, out_d, E, bias=False, group_size=gs, bits=bits, mode="affine")
        wf = (mx.random.normal((E, out_d, in_d)) * 0.1).astype(dtype)
        w, s, b = mx.quantize(wf, group_size=gs, bits=bits)
        p.weight, p.scales, p.biases = w, s, b
        return p

    sw = SwitchGLU(H, I, E, bias=False)
    sw.gate_proj = _mk_proj(H, I, bg)
    sw.up_proj = _mk_proj(H, I, bu)
    sw.down_proj = _mk_proj(I, H, bd)
    sw.eval()
    x = (mx.random.normal((1, T, H)) * 0.25).astype(dtype)
    ids = mx.random.randint(0, E, shape=(1, T, K), dtype=mx.uint32)
    scores = mx.softmax(mx.random.normal((1, T, K)), axis=-1).astype(dtype)
    mx.eval(x, ids, scores, sw.parameters())

    got = affine_switchglu_prefill(sw, x, ids, scores)
    assert got is not None
    ref = (sw(x, ids) * scores[..., None]).sum(axis=-2)
    mx.eval(got, ref)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert _cosine(got, ref) > 0.9998

    got_u = affine_switchglu_prefill(sw, x, ids, None)
    assert got_u is not None
    ref_u = sw(x, ids)
    mx.eval(got_u, ref_u)
    assert got_u.shape == ref_u.shape and _cosine(got_u, ref_u) > 0.9998


# ---------------------------------------------------------------------------
# 3. Direct-indexed NAX Sparse MLA Prefill (GLM-5.3 + ERNIE/HY4 with PE+sinks)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_glm5_and_ernie_sparse_mla_nax_prefill(dtype):
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.metal.glm5_sparse_mla_prefill import (
        ernie_sparse_mla_nax_prefill,
        glm5_sparse_mla_prefill,
    )
    from vmlx_engine.models.ernie5_5_moe.kernels import ernie_sparse_mla_prefill

    if not JK.nax_available():
        pytest.skip("requires Apple10+ NAX")

    mx.random.seed(37)
    H, L, S, K_sel = 64, 24, 128, 48
    scale = 192 ** -0.5

    q = (mx.random.normal((1, H, L, 512)) * 0.2).astype(dtype)
    lat = (mx.random.normal((1, 1, S, 512)) * 0.2).astype(dtype)
    idx = mx.random.randint(0, S, shape=(1, L, K_sel), dtype=mx.int32)
    valid = mx.random.uniform(shape=(1, L, K_sel)) > 0.2
    past = S - L
    mx.eval(q, lat, idx, valid)

    got = glm5_sparse_mla_prefill(q, lat, idx, valid, past=past, scale=scale)
    assert got is not None
    k_g = mx.take(lat[0, 0], mx.clip(idx[0], 0, S - 1), axis=0)
    q_t = q[0].transpose(1, 0, 2).astype(mx.float32)
    scores = (q_t @ k_g.astype(mx.float32).swapaxes(-1, -2)) * scale
    q_pos = (past + mx.arange(L))[:, None]
    eff_valid = valid[0] & (idx[0] >= 0) & (idx[0] <= q_pos) & (idx[0] < S)
    scores = mx.where(eff_valid[:, None, :], scores, -1e9)
    probs = mx.softmax(scores, axis=-1)
    probs = mx.where(mx.any(eff_valid, axis=-1)[:, None, None], probs, 0.0)
    ref = (probs @ k_g.astype(mx.float32)).transpose(1, 0, 2)[None].astype(dtype)
    mx.eval(got, ref)
    assert _cosine(got, ref) > 0.9999

    qpe = (mx.random.normal((1, H, L, 64)) * 0.2).astype(dtype)
    kpe = (mx.random.normal((1, 1, S, 64)) * 0.2).astype(dtype)
    idx_u = mx.where(valid, idx.astype(mx.uint32), mx.array(0xFFFFFFFF, dtype=mx.uint32))
    sinks = (mx.random.normal((H,)) * 1.2).astype(mx.float32)
    mx.eval(qpe, kpe, idx_u, sinks)

    got_e = ernie_sparse_mla_nax_prefill(q, qpe, lat, kpe, idx_u, sinks, scale, min_l=2)
    assert got_e is not None
    prev = os.environ.get("VMLX_GLM5_SPARSE_MLA_NAX_PREFILL")
    os.environ["VMLX_GLM5_SPARSE_MLA_NAX_PREFILL"] = "0"
    try:
        ref_e = ernie_sparse_mla_prefill(q, qpe, lat, kpe, idx_u, sinks, scale)
    finally:
        if prev is None:
            os.environ.pop("VMLX_GLM5_SPARSE_MLA_NAX_PREFILL", None)
        else:
            os.environ["VMLX_GLM5_SPARSE_MLA_NAX_PREFILL"] = prev
    mx.eval(got_e, ref_e)
    assert _cosine(got_e, ref_e) > 0.9999


# ---------------------------------------------------------------------------
# 4. Fused Triangular KDA Pairwise + 1-Launch NAX KDA Recurrence
# ---------------------------------------------------------------------------
def test_glm5_kda_pairwise_tri_and_recurrence():
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.metal.glm5_kda_pairwise_tri import kda_pairwise_tri
    from vmlx_engine.metal.glm5_kda_recurrence import kda_recurrence_nax

    mx.random.seed(51)
    B, H, NT, BT, D = 1, 8, 4, 64, 128
    qc = (mx.random.normal((B, H, NT, BT, D)) * 0.15).astype(mx.float32)
    kc = (mx.random.normal((B, H, NT, BT, D)) * 0.15).astype(mx.float32)
    gc = mx.cumsum(-mx.abs(mx.random.normal((B, H, NT, BT, D)) * 0.02), axis=-2).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((B, H, NT, BT))).astype(mx.float32)
    mx.eval(qc, kc, gc, beta)

    akk, aqk = kda_pairwise_tri(qc, kc, gc, beta)
    assert akk is not None and aqk is not None

    idx = mx.arange(BT)
    strict_lower = idx[:, None] > idx[None, :]
    lower_eq = idx[:, None] >= idx[None, :]
    diff_g = gc[..., :, None, :] - gc[..., None, :, :]
    exp_g = mx.exp(mx.where(lower_eq[None, None, None, :, :, None], diff_g, -1e9))
    ref_akk = -mx.sum(kc[..., :, None, :] * kc[..., None, :, :] * exp_g, axis=-1) * beta[..., :, None]
    ref_akk = mx.where(strict_lower, ref_akk, 0.0)
    ref_aqk = mx.sum(qc[..., :, None, :] * kc[..., None, :, :] * exp_g, axis=-1)
    ref_aqk = mx.where(lower_eq, ref_aqk, 0.0)
    mx.eval(akk, aqk, ref_akk, ref_aqk)
    assert float(mx.max(mx.abs(akk - ref_akk))) < 5e-4
    assert float(mx.max(mx.abs(aqk - ref_aqk))) < 5e-4

    if JK.nax_available():
        u = (mx.random.normal((B, H, NT, BT, D)) * 0.1).astype(mx.float32)
        w = (mx.random.normal((B, H, NT, BT, D)) * 0.1).astype(mx.float32)
        s0 = (mx.random.normal((B, H, D, D)) * 0.05).astype(mx.float32)
        mx.eval(u, w, s0)
        o, sf = kda_recurrence_nax(qc, kc, gc, w, u, aqk, s0)
        assert o is not None and sf is not None
        st = s0
        o_ref_l = []
        for t in range(NT):
            ut, wt, qt, kt, gt = u[:, :, t], w[:, :, t], qc[:, :, t], kc[:, :, t], gc[:, :, t]
            vt = ut - wt @ st
            gn = gt[:, :, -1:, :]
            qg = qt * mx.exp(gt)
            ot = qg @ st + aqk[:, :, t] @ vt
            o_ref_l.append(ot)
            kg = kt * mx.exp(gn - gt)
            st = st * mx.exp(gn.swapaxes(-1, -2)) + kg.swapaxes(-1, -2) @ vt
        o_ref = mx.stack(o_ref_l, axis=2)
        mx.eval(o, sf, o_ref, st)
        assert _cosine(o, o_ref) > 0.9999
        assert _cosine(sf, st) > 0.9999


def test_qsa_sparse_fused_prefill_hq16_bf16():
    from vmlx_engine.metal import qwen4_sparse_fused_prefill as fused

    rows, total = 256, 4096
    offset = total - rows
    q = mx.random.normal((1, 16, rows, 256), key=mx.random.key(91)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, total, 256), key=mx.random.key(92)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, total, 256), key=mx.random.key(93)).astype(mx.bfloat16)
    pos = mx.arange(offset, total)
    complete = (pos + 1) // 4
    ids = (mx.arange(512)[None] * complete[:, None] // 512).astype(mx.int32)
    valid = mx.ones(ids.shape, dtype=mx.bool_)
    sel = mx.put_along_axis(mx.zeros((rows, total // 4), dtype=mx.bool_), ids, mx.array(True), axis=-1)
    keep = mx.repeat(sel, 4, axis=-1)
    toks = mx.arange(total)[None]
    mask = mx.where((keep | (toks >= complete[:, None] * 4)) & (toks <= pos[:, None]), 0, -mx.inf).astype(mx.bfloat16)[None, None]
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask=mask, force_fused=True)
    got = fused.attention(q, k, v, ids, valid, pos_start=offset, total_tokens=total, scale=0.0625)
    mx.eval(ref, got)
    assert bool(mx.all(mx.isfinite(got)))
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) <= 5e-3


def test_affine_moe_geglu_expert_tiles():
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchGLU
    from vmlx_engine.metal.affine_moe_expert_tiles import affine_switchglu_prefill

    class GeGLU(nn.Module):
        def __call__(self, x, gate):
            return nn.gelu_approx(gate) * x

    mx.random.seed(99)
    sw = SwitchGLU(256, 128, 16, activation=GeGLU(), bias=False)
    sw.set_dtype(mx.float16)
    sw.eval()
    nn.quantize(sw, group_size=64, bits=4, mode="affine")
    x = (mx.random.normal((1, 64, 256)) * 0.1).astype(mx.float16)
    idx = mx.random.randint(0, 16, (1, 64, 4)).astype(mx.uint32)
    sc = mx.softmax(mx.random.normal((1, 64, 4)), axis=-1).astype(mx.float16)
    mx.eval(sw.parameters(), x, idx, sc)
    ref = (sw(x, idx) * sc[..., None]).sum(axis=-2)
    got = affine_switchglu_prefill(sw, x, idx, sc)
    assert got is not None
    mx.eval(ref, got)
    assert _cosine(got, ref) > 0.9999


def test_nax_d256_sliding_window_matches_rotating_cache():
    from mlx_lm.models.cache import RotatingKVCache
    from mlx_lm.models.base import create_attention_mask
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.metal.nax_attention_bdv import nax_attention_bdv

    if not JK.nax_available():
        pytest.skip("NAX required")
    c = RotatingKVCache(max_size=256)
    for step in range(3):
        q = (mx.random.normal((1, 8, 512, 256), key=mx.random.key(step * 5 + 1)) * 0.2).astype(mx.float16)
        k = (mx.random.normal((1, 4, 512, 256), key=mx.random.key(step * 5 + 2)) * 0.2).astype(mx.float16)
        v = (mx.random.normal((1, 4, 512, 256), key=mx.random.key(step * 5 + 3)) * 0.2).astype(mx.float16)
        mask = create_attention_mask(mx.zeros((1, 512, 1)), c, window_size=256)
        kk, vv = c.update_and_fetch(k, v)
        ref = mx.fast.scaled_dot_product_attention(q, kk, vv, scale=1.0, mask=mask)
        got = nax_attention_bdv(q, kk, vv, scale=1.0, mask="causal", window=256)
        assert got is not None
        mx.eval(ref, got)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) < 5e-3


# ---------------------------------------------------------------------------
# 5. Split-K Vectorized Ring FlashDecode + Clamped SwiGLU (Ripple / Ricursive)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("W,ring_idx", [(32, 12), (256, 100), (1024, 300), (2048, 777)])
def test_ricursive_splitk_ring_flash_decode_and_swiglu(W, ring_idx):
    from vmlx_engine.metal.ricursive_megakernels import (
        ricursive_clamped_swiglu,
        ring_temporal_sdpa_decode,
    )

    mx.random.seed(61)
    H, H_kv, D = 16, 4, 128
    q = (mx.random.normal((1, H, 1, D)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, H_kv, W, D)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((1, H_kv, W, D)) * 0.25).astype(mx.bfloat16)
    scale = D ** -0.5
    mx.eval(q, k, v)

    got = ring_temporal_sdpa_decode(q, k, v, ring_idx, scale)
    assert got is not None
    k_ref = mx.concatenate([k[:, :, ring_idx:, :], k[:, :, :ring_idx, :]], axis=2)
    v_ref = mx.concatenate([v[:, :, ring_idx:, :], v[:, :, :ring_idx, :]], axis=2)
    ref = mx.fast.scaled_dot_product_attention(q, k_ref, v_ref, scale=scale)
    mx.eval(got, ref)
    assert _cosine(got, ref) > 0.9998

    gate = (mx.random.normal((4, 512)) * 3.0).astype(mx.bfloat16)
    up = (mx.random.normal((4, 512)) * 3.0).astype(mx.bfloat16)
    got_sw = ricursive_clamped_swiglu(gate, up, 7.0)
    gf = mx.minimum(gate.astype(mx.float32), 7.0)
    uf = mx.clip(up.astype(mx.float32), -7.0, 7.0)
    ref_sw = (gf * mx.sigmoid(gf) * uf).astype(mx.bfloat16)
    mx.eval(got_sw, ref_sw)
    assert _cosine(got_sw, ref_sw) > 0.9999


# ---------------------------------------------------------------------------
# 6. NAX Split-Head Attention ((192, 128) and (256, 256))
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("qk_dim,v_dim,L,T", [(192, 128, 64, 128), (256, 256, 64, 512)])
def test_nax_attention_bdv_192_and_256(qk_dim, v_dim, L, T):
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.metal.nax_attention_bdv import nax_attention_bdv

    if not JK.nax_available():
        pytest.skip("requires Apple10+ NAX")
    mx.random.seed(71)
    q = (mx.random.normal((1, 8, L, qk_dim)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((1, 2, T, qk_dim)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((1, 2, T, v_dim)) * 0.25).astype(mx.bfloat16)
    scale = qk_dim ** -0.5
    mx.eval(q, k, v)

    got = nax_attention_bdv(q, k, v, scale=scale, mask="causal")
    assert got is not None
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    mx.eval(got, ref)
    assert _cosine(got, ref) > 0.9998


# ---------------------------------------------------------------------------
# 7. 1-Sync GPU Gumbel-Max Residual Speculative Accept (including zero-mass fallback)
# ---------------------------------------------------------------------------
def test_dflash2_gpu_accept_chain_and_zero_mass():
    from vmlx_engine.metal.dflash2_gpu_accept import (
        sample_residual_probs_gpu,
        verify_chain_sampled_fast,
        verify_chain_sampled_with_draft_probs_fast,
    )

    mx.random.seed(81)
    V = 256
    # Deterministic one-hot probs: draft matches first 2 tokens, rejects 3rd -> must emit target's 3rd token!
    p = mx.zeros((5, V), dtype=mx.float32)
    targets = [10, 20, 30, 40, 50]
    for i, tok in enumerate(targets):
        p[i, tok] = 1.0
    acc, emitted = verify_chain_sampled_fast([10, 20, 99, 40], p)
    assert acc == 2 and emitted == [10, 20, 30]

    # Zero-mass residual fallback (all probability mass on rejected token!)
    p_one = mx.zeros((V,), dtype=mx.float32)
    p_one[7] = 1.0
    tok_fb = sample_residual_probs_gpu(p_one, rejected_tokens=(7,))
    assert 0 <= tok_fb < V

    # Non-point-mass drafter identical distribution (p == q -> zero residual mass if rejected)
    logits = mx.random.normal((1, 4, V)).astype(mx.float32)
    probs = mx.softmax(logits, axis=-1)
    draft_ids = mx.argmax(probs[0, :3], axis=-1).tolist()
    acc_s, bon_s = verify_chain_sampled_with_draft_probs_fast(draft_ids, probs, draft_probs=probs[:, :3, :])
    assert 0 <= acc_s <= 3 and 0 <= bon_s < V
