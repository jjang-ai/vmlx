# SPDX-License-Identifier: Apache-2.0
"""Regression tests for zero-ramp DFlash2 startup, compact GDN tree verify, and fused Q4/HC/draft kernels."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest


def _ref_grouped_dynamic_conv(hidden: mx.array, dyn: mx.array, base_k: mx.array, group_size: int) -> mx.array:
    B, L, H = hidden.shape
    KS = base_k.shape[0]
    G = H // group_size
    out = mx.zeros_like(hidden, dtype=mx.float32)
    h_f = hidden.astype(mx.float32)
    b_f = base_k.astype(mx.float32)
    d_f = dyn.reshape(B, L, KS, G).astype(mx.float32)
    d_rep = mx.repeat(d_f, group_size, axis=-1)  # [B, L, KS, H]
    for off in range(KS):
        if off >= L:
            continue
        if off == 0:
            shifted = h_f
        else:
            pad = mx.zeros((B, off, H), dtype=mx.float32)
            shifted = mx.concatenate([pad, h_f[:, : L - off, :]], axis=1)
        out = out + shifted * (b_f[off][None, None, :] + d_rep[:, :, off, :])
    return out.astype(hidden.dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("ks", [2, 4])
@pytest.mark.parametrize("seq_len", [1, 8, 12, 16])
def test_dflash2_grouped_dynamic_conv_matches_reference(dtype, ks, seq_len):
    from vmlx_engine.metal.dflash2_fast_draft import dflash2_grouped_dynamic_conv

    mx.random.seed(42 + ks * 10 + seq_len)
    H, GS = 512, 16
    G = H // GS
    hidden = (mx.random.normal((1, seq_len, H)) * 0.25).astype(dtype)
    dyn = (mx.random.normal((1, seq_len, ks, G)) * 0.1).astype(dtype)
    base_k = (mx.random.normal((ks, H)) * 0.1).astype(dtype)
    mx.eval(hidden, dyn, base_k)

    got = dflash2_grouped_dynamic_conv(hidden, dyn, base_k, GS)
    ref = _ref_grouped_dynamic_conv(hidden, dyn, base_k, GS)
    assert got is not None
    mx.eval(got, ref)
    assert got.dtype == dtype
    tol = 5e-3 if dtype == mx.float16 else 2e-2
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff <= tol, f"max_diff={max_diff} > {tol}"


def test_prepare_dflash2_draft_prevents_fp32_cascade_and_aligns_scales():
    import dflash.model_mlx as dm
    from vmlx_engine.metal.dflash2_fast_draft import prepare_dflash2_draft

    mx.random.seed(7)
    cfg = dm.DFlashConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_target_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=1024,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rope_scaling=None,
        layer_types=("sliding_attention", "sliding_attention"),
        sliding_window=64,
        block_size=8,
        target_layer_ids=(0, 1),
        mask_token_id=10,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=16,
    )
    draft = dm.DFlash2DraftModel(cfg)
    # Convert drafter to bfloat16, then quantize linears with float16 scales to simulate
    # mixed bf16-norm + fp16-scales checkpoints (plus float16 target embeddings/taps!).
    draft.set_dtype(mx.bfloat16)
    nn.quantize(draft, group_size=64, bits=4)
    draft.fc.scales = draft.fc.scales.astype(mx.float16)
    draft.fc.biases = draft.fc.biases.astype(mx.float16)
    mx.eval(draft.parameters())

    emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    emb.weight = (emb.weight * 0.1).astype(mx.float16)
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    head.weight = (head.weight * 0.1).astype(mx.float16)
    mx.eval(emb.parameters(), head.parameters())
    draft.embed_tokens = emb
    draft.lm_head = head

    inp = mx.array([[5] + [10] * 11], dtype=mx.int32)
    th = (mx.random.normal((1, 4, cfg.hidden_size * 2)) * 0.1).astype(mx.float16)
    mx.eval(inp, th)

    # Before: float16 target + bfloat16 drafter silently promotes to float32
    ref_h = draft.hidden_states(inp, th, draft.make_cache(), 1)
    mx.eval(ref_h)
    assert ref_h.dtype == mx.float32

    # After: stays native bfloat16, compute_logits aligns to float16 head, zero NaNs!
    assert prepare_dflash2_draft(draft) is True
    assert prepare_dflash2_draft(draft) is True  # idempotent
    got_h = draft.hidden_states(inp, th, draft.make_cache(), 1)
    got_logits = draft.compute_logits(got_h)
    mx.eval(got_h, got_logits)
    assert got_h.dtype == mx.bfloat16
    assert got_logits.dtype == mx.float16
    assert not bool(mx.any(mx.isnan(got_h)).item())
    assert not bool(mx.any(mx.isnan(got_logits)).item())
    cos = float(
        (
            mx.sum(ref_h.astype(mx.float32) * got_h.astype(mx.float32))
            / (
                mx.sqrt(mx.sum(ref_h.astype(mx.float32) ** 2))
                * mx.sqrt(mx.sum(got_h.astype(mx.float32) ** 2))
                + 1e-8
            )
        ).item()
    )
    assert cos > 0.998, f"cosine similarity too low: {cos}"


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "parents",
    [
        [-1, 0, 1, 2, 3, 4, 5, 6],                                      # straight chain S=8
        [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 9, 4],                          # branching S=12
        [-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 2, 10, 5, 12, 0, 14],           # bushy multi-fork S=16
    ],
)
def test_gdn_verify_tree_compact_bit_exact_every_node(dtype, parents):
    from vmlx_engine.metal.qwen4_gdn_verify_window import (
        compute_tree_fork_plan,
        gdn_commit_path,
        gdn_verify_tree,
        gdn_verify_tree_compact,
    )

    mx.random.seed(123 + len(parents))
    S = len(parents)
    H_k, H_v, D_k, D_v, C_k = 16, 48, 128, 128, 4
    conv_dim = H_k * D_k * 2 + H_v * D_v
    qkv = (mx.random.normal((1, S, conv_dim)) * 0.1).astype(dtype)
    z = (mx.random.normal((1, S, H_v * D_v)) * 0.1).astype(dtype)
    b = (mx.random.normal((1, S, H_v)) * 0.1).astype(dtype)
    a = (mx.random.normal((1, S, H_v)) * 0.1).astype(dtype)
    conv_state = (mx.random.normal((1, C_k - 1, conv_dim)) * 0.1).astype(dtype)
    conv_w = (mx.random.normal((conv_dim, C_k, 1)) * 0.1).astype(dtype)
    A_log = (mx.random.normal((H_v,)) * 0.1).astype(mx.float32)
    dt_bias = (mx.random.normal((H_v,)) * 0.1).astype(dtype)
    ssm_state = (mx.random.normal((1, H_v, D_v, D_k)) * 0.05).astype(mx.float32)
    norm_w = mx.ones((D_v,), dtype=dtype)
    p_arr = mx.array(parents, dtype=mx.int32)
    mx.eval(qkv, z, b, a, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, p_arr)

    ref_out, ref_snaps, ref_convs = gdn_verify_tree(
        qkv, z, b, a, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, 1e-6, p_arr,
        num_k_heads=H_k, num_v_heads=H_v, output_gate="sigmoid",
    )
    ws_list, n_slots = compute_tree_fork_plan(parents)
    assert 1 <= n_slots <= S
    ws_arr = mx.array(ws_list, dtype=mx.int32)
    got_out, fork_states, got_convs = gdn_verify_tree_compact(
        qkv, z, b, a, conv_state, conv_w, A_log, dt_bias, ssm_state, norm_w, 1e-6,
        p_arr, ws_arr, n_slots,
        num_k_heads=H_k, num_v_heads=H_v, output_gate="sigmoid",
    )
    mx.eval(ref_out, ref_snaps, ref_convs, got_out, fork_states, got_convs)

    # Outputs and conv snapshots must be strictly bit-exact!
    assert float(mx.max(mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_convs.astype(mx.float32) - got_convs.astype(mx.float32))).item()) == 0.0

    # Every node's committed FP32 SSM state (both O(1) fork slots and suffix replay!) must be bit-exact!
    for nid in range(S):
        slot = ws_list[nid]
        if slot >= 0:
            got_st = fork_states[:, slot]
        else:
            tail = []
            cur = nid
            while cur >= 0 and ws_list[cur] < 0:
                tail.append(cur)
                cur = parents[cur]
            tail.reverse()
            base_st = ssm_state if cur < 0 else fork_states[:, ws_list[cur]]
            got_st = gdn_commit_path(
                qkv, b, a, conv_state, conv_w, A_log, dt_bias, base_st,
                p_arr, mx.array(tail, dtype=mx.int32),
                num_k_heads=H_k, num_v_heads=H_v,
            )
        ref_st = ref_snaps[:, nid]
        mx.eval(got_st, ref_st)
        diff = float(mx.max(mx.abs(got_st - ref_st)).item())
        assert diff == 0.0, f"node {nid} state diff={diff}"


@pytest.mark.parametrize("rows", [10, 12, 16])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_qwen4_hc_mix_fused_large_rows_nax_and_row_exact(rows, dtype):
    from vmlx_engine.metal.qwen4_hc_mix_fused import hc_mix_fused
    from vmlx_engine.metal.row_exact_qmv import row_exact_verify_scope

    mx.random.seed(99 + rows)
    H, R, C = 512, 256, 4
    combined = (mx.random.normal((1, rows, R + C)) * 0.2).astype(dtype)
    normed = (mx.random.normal((1, rows, C * H)) * 0.2).astype(dtype)
    w_up = (mx.random.normal((C * H, R)) * 0.05).astype(dtype)
    mx.eval(combined, normed, w_up)

    # Stock reference
    s = nn.silu((combined[..., :R] / C).astype(dtype))
    up = mx.sigmoid(mx.matmul(s, w_up.T)).astype(dtype)
    ref_mixed = (up.reshape(1, rows, C, H) * normed.reshape(1, rows, C, H)).mean(axis=-2).astype(dtype)
    ref_inj = (2.0 * mx.sigmoid((combined[..., R:] / C).astype(dtype))).astype(dtype)

    got_m, got_i = hc_mix_fused(combined, normed, w_up, hc_count=C, lowrank=R, hidden=H, use_combine=True)
    with row_exact_verify_scope(rows=rows):
        ex_m, ex_i = hc_mix_fused(combined, normed, w_up, hc_count=C, lowrank=R, hidden=H, use_combine=True)
    mx.eval(ref_mixed, ref_inj, got_m, got_i, ex_m, ex_i)

    tol = 5e-3 if dtype == mx.float16 else 2e-2
    assert float(mx.max(mx.abs(got_m.astype(mx.float32) - ref_mixed.astype(mx.float32))).item()) <= tol
    assert float(mx.max(mx.abs(got_i.astype(mx.float32) - ref_inj.astype(mx.float32))).item()) <= tol
    assert float(mx.max(mx.abs(ex_m.astype(mx.float32) - ref_mixed.astype(mx.float32))).item()) <= tol


@pytest.mark.parametrize("expert_dim", [512, 1024])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dedup_affine_moe_v3_unsplit_hot_experts(expert_dim, dtype):
    from mlx_lm.models.switch_layers import SwitchGLU
    from vmlx_engine.metal.dedup_affine_moe_v3 import direct_moe_dedup_slots

    mx.random.seed(555 + expert_dim)
    H, E, R, K = 512, 32, 16, 4
    sw = SwitchGLU(H, expert_dim, E)
    sw.set_dtype(dtype)
    nn.quantize(sw, group_size=64, bits=4)
    sw.eval()
    mx.eval(sw.parameters())

    # Force heavy hot-expert collisions (expert 0 hit by all 16 rows, expert 1 hit by 7 rows, plus cnt=1,2,3)
    inds_rows = []
    for r in range(R):
        e1 = 1 if r < 7 else (2 if r < 10 else (3 if r < 12 else (4 + r)))
        e2 = 20 + (r % 2)
        e3 = 25 + (r % 5)
        inds_rows.append([0, e1, e2, e3])
    inds = mx.array(inds_rows, dtype=mx.uint32)[None, :, :]
    x = (mx.random.normal((1, R, H)) * 0.25).astype(dtype)
    mx.eval(x, inds)

    got = direct_moe_dedup_slots(sw, x, inds)
    assert got is not None
    # Reference: per-slot quantized_matmul + SwiGLU
    ref_slots = []
    for r in range(R):
        xr = x[0, r : r + 1]
        for k_i in range(K):
            e = inds_rows[r][k_i]
            g = mx.quantized_matmul(
                xr, sw.gate_proj.weight[e], sw.gate_proj.scales[e], sw.gate_proj.biases[e],
                transpose=True, group_size=64, bits=4,
            )
            u = mx.quantized_matmul(
                xr, sw.up_proj.weight[e], sw.up_proj.scales[e], sw.up_proj.biases[e],
                transpose=True, group_size=64, bits=4,
            )
            act = (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(dtype)
            d = mx.quantized_matmul(
                act, sw.down_proj.weight[e], sw.down_proj.scales[e], sw.down_proj.biases[e],
                transpose=True, group_size=64, bits=4,
            )
            ref_slots.append(d[0])
    ref = mx.stack(ref_slots, axis=0).reshape(R, K, H)
    mx.eval(got, ref)
    tol = 2e-2 if dtype == mx.float16 else 8e-2
    max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert max_diff <= tol, f"max_diff={max_diff} > {tol}"


def test_tree_width_chooser_zero_ramp_saturation_and_ar_stability(monkeypatch):
    from vmlx_engine.qwen4_dflash2 import _TreeWidthChooser

    monkeypatch.setenv("VMLX_QWEN4_PROACTIVE_TREE", "0")
    cost = {
        4: 0.015,
        8: 0.019,
        12: 0.022,
        16: 0.027,
        "ar": 0.0095,
        "warm": {"ar", 4, 8, 12, 16},
        "prewarmed": True,
    }
    # 1. Easy code: Cycle 1 accepts >= 8 -> immediately jumps to w=16 on Cycle 2!
    c_easy = _TreeWidthChooser((4, 8, 12, 16), cost=dict(cost))
    assert c_easy.width == 12
    c_easy.observe(12, 10, 0.022)
    assert c_easy.width == 16

    # 2. Thinking -> easy code transition: saturating w=8 climbs immediately 8 -> 12 -> 16!
    c_trans = _TreeWidthChooser((4, 8, 12, 16), cost=dict(cost))
    c_trans.observe(12, 3, 0.022)  # drops to 8
    assert c_trans.width == 8
    c_trans.observe(8, 3, 0.019)
    c_trans.observe(8, 7, 0.019)   # saturates w=8 (>= 72%) -> steps up to 12!
    assert c_trans.width == 12
    c_trans.observe(12, 11, 0.022) # saturates w=12 -> steps up to 16!
    assert c_trans.width == 16

    # 3. Normal prose variance (~2.8 tok/cyc with occasional 1t) does NOT whipsaw into AR!
    c_prose = _TreeWidthChooser((4, 8, 12, 16), cost=dict(cost))
    for tok in (4, 3, 2, 1, 5, 3, 1, 1, 4, 3):
        mode, _ = c_prose.next_action()
        assert mode == "spec"
        c_prose.observe(c_prose.width, tok, cost[c_prose.width])

    # 4. Genuinely unspeculatable stream (1 tok/cyc everywhere) cleanly falls back to AR (Rule 0!)
    c_hard = _TreeWidthChooser((4, 8, 12, 16), cost=dict(cost))
    saw_ar = False
    for _ in range(20):
        mode, _ = c_hard.next_action()
        if mode == "ar":
            saw_ar = True
            break
        c_hard.observe(c_hard.width, 1, cost[c_hard.width])
    assert saw_ar is True


def test_proactive_tree_width_selection_and_calibration(monkeypatch):
    from vmlx_engine.qwen4_dflash2 import _TreeWidthChooser

    monkeypatch.setenv("VMLX_QWEN4_PROACTIVE_TREE", "1")
    widths = (4, 6, 8, 12, 15, 16)
    # Chip A (cliff at 16): prefers 15 on confident chains, shrinks to 4 on uncertain tokens.
    cost_cliff = {
        4: 0.013, 6: 0.015, 8: 0.017, 12: 0.020, 15: 0.0215, 16: 0.0255,
        "ar": 0.0095, "warm": {"ar", *widths}, "prewarmed": True,
    }
    ch_a = _TreeWidthChooser(widths, cost=dict(cost_cliff), temperature=0.0)
    assert ch_a.proactive is True
    # Uncertain prose token: marginal draft mass past w=4 is tiny -> picks w=4 immediately.
    low_exp = {4: 1.1, 6: 1.2, 8: 1.28, 12: 1.35, 15: 1.38, 16: 1.39}
    assert ch_a.select_proactive_width(low_exp) == 4
    # Confident easy-code chain: picks 15 on cliff chip!
    high_exp = {4: 2.9, 6: 4.8, 8: 6.7, 12: 10.4, 15: 13.1, 16: 13.9}
    assert ch_a.select_proactive_width(high_exp) == 15

    # Chip B (flat at 16, e.g. M5 Ultra): picks 16 on the exact same confident chain!
    cost_flat = {
        4: 0.0105, 6: 0.012, 8: 0.0138, 12: 0.0165, 15: 0.0182, 16: 0.0185,
        "ar": 0.0090, "warm": {"ar", *widths}, "prewarmed": True,
    }
    ch_b = _TreeWidthChooser(widths, cost=dict(cost_flat), temperature=0.0)
    assert ch_b.select_proactive_width(high_exp) == 16

    # Online gamma calibration moves smoothly downward when actual < predicted and upward when actual > predicted.
    g0 = ch_b.gamma
    for _ in range(8):
        ch_b.observe(8, 2, 0.014, predicted_drafts=3.5)
    assert ch_b.gamma < g0
    g_lo = ch_b.gamma
    for _ in range(12):
        ch_b.observe(16, 14, 0.019, predicted_drafts=9.0)
    assert ch_b.gamma > g_lo


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("rows", [1, 8, 15, 16, 20, 24, 32])
def test_narrow_linear_and_narrow_matmul_exact_match(dtype, rows, monkeypatch):
    from vmlx_engine.metal.narrow_matmul_fix import narrow_linear, narrow_matmul

    mx.random.seed(123 + rows)
    lin = nn.Linear(2048, 260, bias=False)
    lin.weight = (mx.random.normal((260, 2048)) * 0.05).astype(dtype)
    lin_b = nn.Linear(2048, 257, bias=True)
    lin_b.weight = (mx.random.normal((257, 2048)) * 0.05).astype(dtype)
    lin_b.bias = (mx.random.normal((257,)) * 0.05).astype(dtype)
    x = (mx.random.normal((1, rows, 2048)) * 0.2).astype(dtype)
    mx.eval(lin.weight, lin_b.weight, lin_b.bias, x)

    monkeypatch.setenv("VMLX_NARROW_LINEAR_SPLIT", "1")
    got = narrow_linear(lin, x)
    got_b = narrow_linear(lin_b, x)
    got_mm = narrow_matmul(x, lin.weight)
    ref = lin(x)
    ref_b = lin_b(x)
    mx.eval(got, got_b, got_mm, ref, ref_b)

    tol = 5e-3 if dtype == mx.float16 else 2e-2
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= tol
    assert float(mx.max(mx.abs(got_b.astype(mx.float32) - ref_b.astype(mx.float32))).item()) <= tol
    assert float(mx.max(mx.abs(got_mm.astype(mx.float32) - ref.astype(mx.float32))).item()) <= tol


def test_early_layer_submit_policy(monkeypatch):
    from vmlx_engine.metal.early_submit import early_layer_submit_enabled, early_submit_layer

    monkeypatch.delenv("VMLX_EARLY_LAYER_SUBMIT", raising=False)
    assert early_layer_submit_enabled(1) is True
    assert early_layer_submit_enabled(16) is True
    assert early_layer_submit_enabled(17) is False
    assert early_layer_submit_enabled(0) is False

    x = mx.ones((1, 4, 32), dtype=mx.float16) * 3.0
    early_submit_layer(x)
    mx.eval(x)
    assert float(x[0, 0, 0].item()) == 3.0

    monkeypatch.setenv("VMLX_EARLY_LAYER_SUBMIT", "0")
    assert early_layer_submit_enabled(1) is False


def test_compute_tree_fork_plan_stride4_checkpoints():
    from vmlx_engine.metal.qwen4_gdn_verify_window import compute_tree_fork_plan

    parents_16 = [-1] + list(range(15))
    ws, n_slots = compute_tree_fork_plan(parents_16, checkpoint_stride=4)
    # Checkpoints at stride 4 plus final leaf keep suffix replay <= 3 steps on any accepted length!
    assert ws[-1] >= 0
    assert n_slots <= 5
    for target_node in range(16):
        steps = 0
        cur = target_node
        while cur >= 0 and ws[cur] < 0:
            steps += 1
            cur = parents_16[cur]
        assert steps <= 3, f"node {target_node} needed {steps} replay steps"


def test_dspark_ar_fallback_prewarm_costs_and_env(monkeypatch):
    from vmlx_engine.dspark.generate import ARFallback
    from vmlx_engine.dspark.runtime import dspark_prewarm_enabled

    fb = ARFallback(prewarm_costs={"ar": 0.012, "widths": {4: 0.018, 8: 0.024}})
    assert fb.ar_seconds == pytest.approx(0.012)
    assert fb.width_seconds[4] == pytest.approx(0.018)
    assert fb.width_seconds[8] == pytest.approx(0.024)
    fb.rounds = 1
    # Already has warmed ar_seconds so step 2 does NOT force a cold AR seed step.
    assert fb.next_is_ar() is False

    monkeypatch.delenv("VMLX_DSPARK_PREWARM", raising=False)
    monkeypatch.delenv("VMLX_SPEC_LOAD_WARMUP", raising=False)
    assert dspark_prewarm_enabled() is True
    monkeypatch.setenv("VMLX_DSPARK_PREWARM", "0")
    assert dspark_prewarm_enabled() is False


def test_prewarm_opt_out_env(monkeypatch):
    from vmlx_engine.dflash2_runtime import prewarm_enabled

    monkeypatch.delenv("VMLX_DFLASH2_PREWARM", raising=False)
    monkeypatch.delenv("VMLX_SPEC_LOAD_WARMUP", raising=False)
    for fam in ("qwen4_moe", "qwen4_exp", "ricursive", "qwen3_5", "qwen3_5_moe", "lfm2_moe", "minimax_m3_vl", "gemma4"):
        assert prewarm_enabled(fam) is True
    assert prewarm_enabled("llama") is False

    monkeypatch.setenv("VMLX_SPEC_LOAD_WARMUP", "0")
    assert prewarm_enabled("qwen4_moe") is False
    assert prewarm_enabled("ricursive") is False
