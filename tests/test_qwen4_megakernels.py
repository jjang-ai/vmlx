"""Numerical parity tests for Step 5 generalized Qwen4 / Qwen3.5 Metal megakernels."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from vmlx_engine.metal.gdn_conv_decode import qwen35_gdn_conv_decode, qwen4_gdn_conv_decode
from vmlx_engine.metal.ple_conv_decode import qwen4_ple_conv_decode
from vmlx_engine.metal.qwen4_gdn_verify_window import (
    gdn_fused_step,
    gdn_fused_step_eligible,
    gdn_verify_window,
    gdn_verify_window_eligible,
)
from vmlx_engine.metal.qwen4_hc_combine import exact_hc_combine
from vmlx_engine.metal.qwen4_hc_mix_fused import hc_mix_fused, hc_mix_fused_quantized
from vmlx_engine.metal.qwen4_hc_norm import hc_combine_norm
from vmlx_engine.metal.qwen4_moe_epilogue import (
    moe_router_topk,
    shared_gate_add_fused,
    swiglu_split_fused,
)
from vmlx_engine.metal.qwen4_qsa_packed_verify import (
    sparse_packed_qsa_attention,
    sparse_packed_qsa_supported,
)


pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required"
)


@pytest.mark.parametrize("hidden", [2048, 2560])
@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_hc_combine_norm_parity(hidden: int, rows: int, dtype):
    mx.random.seed(0)
    streams = 4
    residual = (mx.random.normal((1, rows, streams * hidden)) * 0.25).astype(dtype)
    block = (mx.random.normal((1, rows, hidden)) * 0.25).astype(dtype)
    inject = (mx.random.normal((1, rows, streams)) * 0.5).astype(dtype)
    weight = (mx.random.normal((streams * hidden,)) * 0.25 + 1.0).astype(dtype)
    eps = 1e-6

    out = hc_combine_norm(
        residual, block, inject, weight, eps=eps, group_size=hidden, enabled=True
    )
    assert out is not None
    comb, weighted = out

    inj = block[..., None, :] * inject[..., :, None]
    ref_comb = (residual + inj.reshape(1, rows, streams * hidden)).astype(dtype)
    ref_norm = mx.fast.rms_norm(
        ref_comb.reshape(1, rows, streams, hidden), None, eps
    ).reshape(1, rows, streams * hidden)
    ref_weighted = (ref_norm * weight).astype(dtype)
    mx.eval(comb, weighted, ref_comb, ref_weighted)

    assert float(mx.abs(comb.astype(mx.float32) - ref_comb.astype(mx.float32)).max()) == 0.0
    max_diff = float(mx.abs(weighted.astype(mx.float32) - ref_weighted.astype(mx.float32)).max())
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert max_diff < tol


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("bits", [8, 4])
def test_hc_mix_fused_quantized_parity(rows: int, use_combine: bool, bits: int):
    mx.random.seed(1)
    hidden, lowrank, hc_count = 2048, 256, 4
    dtype = mx.float16
    z_dim = lowrank + hc_count if use_combine else lowrank
    combined = (mx.random.normal((1, rows, z_dim)) * 0.5).astype(dtype)
    normed = (mx.random.normal((1, rows, hc_count * hidden)) * 0.5).astype(dtype)

    lin = nn.Linear(lowrank, hc_count * hidden, bias=False)
    lin.weight = (mx.random.normal((hc_count * hidden, lowrank)) * 0.1).astype(dtype)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits, mode="affine")
    mx.eval(qlin.parameters())

    res = hc_mix_fused_quantized(
        combined,
        normed,
        qlin,
        hc_count=hc_count,
        lowrank=lowrank,
        hidden=hidden,
        use_combine=use_combine,
    )
    assert res is not None
    mixed, inject = res

    mix = combined[..., :lowrank]
    s = nn.silu(mix / hc_count)
    up = mx.sigmoid(qlin(s)).astype(dtype)
    ref_mixed = (
        up.reshape(1, rows, hc_count, hidden)
        * normed.reshape(1, rows, hc_count, hidden)
    ).mean(-2).astype(dtype)
    mx.eval(mixed, ref_mixed)
    assert float(mx.abs(mixed.astype(mx.float32) - ref_mixed.astype(mx.float32)).max()) < 5e-3
    if use_combine:
        ref_inj = (2.0 * mx.sigmoid(combined[..., lowrank:] / hc_count)).astype(dtype)
        mx.eval(inject, ref_inj)
        assert float(mx.abs(inject.astype(mx.float32) - ref_inj.astype(mx.float32)).max()) < 2e-3
    else:
        assert inject is None


@pytest.mark.parametrize("hk,hv,gate_kind", [(16, 32, "sigmoid"), (16, 48, "silu")])
@pytest.mark.parametrize("steps", [1, 4, 8])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_gdn_fused_step_parity(hk: int, hv: int, gate_kind: str, steps: int, dtype):
    from mlx_lm.models.gated_delta import gated_delta_update

    mx.random.seed(2)
    d = 128
    ch = (2 * hk + hv) * d
    vw = hv * d
    qkv = (mx.random.normal((1, steps, ch)) * 0.2).astype(dtype)
    z = (mx.random.normal((1, steps, vw)) * 0.5).astype(dtype)
    b = (mx.random.normal((1, steps, hv)) * 0.5).astype(dtype)
    a = (mx.random.normal((1, steps, hv)) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((1, 3, ch)) * 0.2).astype(dtype)
    conv_w = (mx.random.normal((ch, 4, 1)) * 0.2).astype(dtype)
    A_log = (mx.random.normal((hv,)) * 0.3).astype(mx.bfloat16)
    dt_bias = (mx.random.normal((hv,)) * 0.2).astype(mx.bfloat16)
    ssm_state = (mx.random.normal((1, hv, d, d)) * 0.05).astype(mx.float32)
    norm_w = (mx.random.normal((d,)) * 0.2 + 1.0).astype(dtype)
    eps = 1e-6

    assert gdn_fused_step_eligible(
        qkv, z, b, a, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, eps,
        num_k_heads=hk, num_v_heads=hv, emit_snapshots=False,
    )
    out, conv_out, state_out = gdn_fused_step(
        qkv, z, b, a, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, eps,
        num_k_heads=hk, num_v_heads=hv, output_gate=gate_kind,
    )

    # Stock reference
    conv_in = mx.concatenate([conv_state, qkv], axis=1)
    ref_conv_out = mx.contiguous(conv_in[:, -3:, :])
    conv_y = mx.zeros((1, steps, ch), dtype=mx.float32)
    for tap in range(4):
        conv_y = conv_y + conv_in[:, tap : tap + steps, :].astype(mx.float32) * conv_w[:, tap, 0].astype(mx.float32)
    conv_act = nn.silu(conv_y.astype(dtype))
    q, k, v = [
        t.reshape(1, steps, h, d)
        for t, h in zip(mx.split(conv_act, [hk * d, 2 * hk * d], axis=-1), [hk, hk, hv])
    ]
    inv_s = d ** -0.5
    q = (inv_s**2) * mx.fast.rms_norm(q, None, 1e-6)
    k = inv_s * mx.fast.rms_norm(k, None, 1e-6)
    ref_y, ref_state = gated_delta_update(q, k, v, a, b, A_log, dt_bias, ssm_state, None, use_kernel=True)
    ref_norm = mx.fast.rms_norm(ref_y, norm_w, eps).astype(mx.float32)
    z4 = z.reshape(1, steps, hv, d).astype(mx.float32)
    if gate_kind == "sigmoid":
        ref_out = (ref_norm * mx.sigmoid(z4)).astype(dtype).reshape(1, steps, vw)
    else:
        ref_out = (ref_norm * nn.silu(z4)).astype(dtype).reshape(1, steps, vw)

    mx.eval(out, conv_out, state_out, ref_out, ref_conv_out, ref_state)
    assert float(mx.abs(conv_out.astype(mx.float32) - ref_conv_out.astype(mx.float32)).max()) == 0.0
    tol = 3e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32)).max()) < tol
    assert float(mx.abs(state_out - ref_state).max()) < tol


@pytest.mark.parametrize("steps", [1, 8])
def test_gdn_and_ple_conv_multirow(steps: int):
    mx.random.seed(3)
    dtype = mx.float16
    ch = 512
    qkv = (mx.random.normal((1, steps, ch)) * 0.3).astype(dtype)
    st = (mx.random.normal((1, 3, ch)) * 0.3).astype(dtype)
    w = (mx.random.normal((ch, 4, 1)) * 0.2).astype(dtype)
    act, nxt = qwen4_gdn_conv_decode(qkv, st, w, enabled=True)
    full = mx.concatenate([st, qkv], axis=1)
    ref_y = sum(full[:, t : t + steps, :].astype(mx.float32) * w[:, t, 0].astype(mx.float32) for t in range(4))
    ref_act = nn.silu(ref_y).astype(dtype)
    mx.eval(act, nxt, ref_act)
    assert float(mx.abs(nxt.astype(mx.float32) - full[:, -3:, :].astype(mx.float32)).max()) == 0.0
    assert float(mx.abs(act.astype(mx.float32) - ref_act.astype(mx.float32)).max()) < 5e-3

    # PLE dilated conv (K=4, dilation=3 -> state_len=9)
    ple_st = (mx.random.normal((1, 9, ch)) * 0.3).astype(dtype)
    ple_w = (mx.random.normal((ch, 4)) * 0.2).astype(dtype)
    p_act, p_nxt = qwen4_ple_conv_decode(qkv, ple_st, ple_w, dilation=3, enabled=True)
    p_full = mx.concatenate([ple_st, qkv], axis=1)
    ref_py = sum(p_full[:, j * 3 : j * 3 + steps, :].astype(mx.float32) * ple_w[:, j].astype(mx.float32) for j in range(4))
    ref_pact = nn.silu(ref_py).astype(dtype)
    mx.eval(p_act, p_nxt, ref_pact)
    assert float(mx.abs(p_nxt.astype(mx.float32) - p_full[:, -9:, :].astype(mx.float32)).max()) == 0.0
    assert float(mx.abs(p_act.astype(mx.float32) - ref_pact.astype(mx.float32)).max()) < 5e-3


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("has_shared", [False, True])
def test_moe_epilogue_kernels(rows: int, has_shared: bool):
    mx.random.seed(4)
    E, K, H, I = 256, 8, 2048, 512
    dtype = mx.float16
    logits = (mx.random.normal((1, rows, E + (1 if has_shared else 0))) * 1.5).astype(dtype)
    inds, scores, sg = moe_router_topk(logits, K, norm_topk_prob=True, has_shared_gate=has_shared)
    gates = mx.softmax(logits[..., :E], axis=-1, precise=True)
    ref_inds = mx.argpartition(gates, kth=-K, axis=-1)[..., -K:]
    ref_scores = mx.take_along_axis(gates, ref_inds, axis=-1)
    ref_scores = ref_scores / ref_scores.sum(axis=-1, keepdims=True)
    mx.eval(inds, scores, ref_inds, ref_scores)
    for r in range(rows):
        # Exact tie-break aware check: sorted probabilities match and every chosen expert
        # has logit >= the K-th largest logit.
        got_ids = inds[0, r].tolist()
        ref_ids = ref_inds[0, r].tolist()
        got_probs = sorted(float(s) for s in scores[0, r].tolist())
        ref_probs = sorted(float(s) for s in ref_scores[0, r].tolist())
        assert len(set(got_ids)) == K
        for gp, rp in zip(got_probs, ref_probs):
            assert abs(gp - rp) < 2e-3
        kth_logit = sorted([float(v) for v in logits[0, r, :E].tolist()], reverse=True)[K - 1]
        for eid in got_ids:
            assert float(logits[0, r, eid]) >= kth_logit - 1e-6
    if has_shared:
        ref_sg = mx.sigmoid(logits[..., E:])
        mx.eval(sg, ref_sg)
        assert float(mx.abs(sg.astype(mx.float32) - ref_sg.astype(mx.float32)).max()) < 2e-3

    # swiglu_split_fused & shared_gate_add_fused
    gu = (mx.random.normal((1, rows, 2 * I)) * 0.5).astype(dtype)
    got_act = swiglu_split_fused(gu)
    ref_act = (nn.silu(gu[..., :I]) * gu[..., I:]).astype(dtype)
    mx.eval(got_act, ref_act)
    assert float(mx.abs(got_act.astype(mx.float32) - ref_act.astype(mx.float32)).max()) < 5e-3

    routed = (mx.random.normal((1, rows, H)) * 0.5).astype(dtype)
    shared = (mx.random.normal((1, rows, H)) * 0.5).astype(dtype)
    g_raw = (mx.random.normal((1, rows, 1)) * 0.5).astype(dtype)
    got_add = shared_gate_add_fused(routed, shared, g_raw, apply_sigmoid=True)
    ref_add = (routed + mx.sigmoid(g_raw) * shared).astype(dtype)
    mx.eval(got_add, ref_add)
    assert float(mx.abs(got_add.astype(mx.float32) - ref_add.astype(mx.float32)).max()) < 3e-3


@pytest.mark.parametrize("h_q", [16, 24])
@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_sparse_packed_qsa_attention_parity(h_q: int, rows: int, dtype):
    mx.random.seed(5)
    h_kv, d = 2, 256
    T = 4099  # > 2048, non-multiple of 4 to test causal tail!
    offset = T - rows
    scale = d ** -0.5

    q = (mx.random.normal((1, h_q, rows, d)) * 0.2).astype(dtype)
    k = (mx.random.normal((1, h_kv, T, d)) * 0.2).astype(dtype)
    v = (mx.random.normal((1, h_kv, T, d)) * 0.2).astype(dtype)

    num_blocks = T // 4
    k_blk = 512
    # Select 512 distinct complete blocks per row
    ncb = [(offset + s + 1) // 4 for s in range(rows)]
    sel_list = []
    val_list = []
    for s in range(rows):
        perm = mx.arange(0, k_blk * 2, 2, dtype=mx.int32)
        sel_list.append(perm)
        val_list.append(perm < ncb[s])
    selected = mx.stack(sel_list, axis=0)
    valid = mx.stack(val_list, axis=0)

    assert sparse_packed_qsa_supported(q, k, v, ratio=4, block_topk=k_blk)
    got = sparse_packed_qsa_attention(q, k, v, selected, valid, offset=offset, scale=scale)

    # Dense reference mask
    keep_blk = mx.zeros((1, rows, num_blocks), dtype=mx.bool_)
    keep_blk = mx.put_along_axis(keep_blk, selected[None], valid[None], axis=-1)
    keep_tok = mx.repeat(keep_blk[..., None], 4, axis=-1).reshape(1, rows, num_blocks * 4)
    if T > num_blocks * 4:
        keep_tok = mx.concatenate([keep_tok, mx.ones((1, rows, T - num_blocks * 4), dtype=mx.bool_)], axis=-1)
    ncb_mx = mx.array(ncb, dtype=mx.int32)
    tok_ids = mx.arange(T)
    tail = tok_ids[None, :] >= (ncb_mx * 4)[:, None]
    q_pos = mx.arange(offset, offset + rows)[:, None]
    causal = tok_ids[None, :] <= q_pos
    vis = (keep_tok | tail[None]) & causal[None]
    mask = mx.where(vis[:, None], mx.array(0.0, dtype=dtype), mx.array(-float("inf"), dtype=dtype))
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    mx.eval(got, ref)
    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    max_diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max())
    assert max_diff < tol
