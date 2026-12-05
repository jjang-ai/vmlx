"""Unit tests for Qwen4 DFlash2 components: Metal penalties, PromptLookup4Gram, and deterministic rejection."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from vmlx_engine.dflash2_sampling import DFlash2SamplingControls
from vmlx_engine.metal.dflash2_penalties import (
    GPUHistoryTracker,
    apply_metal_dflash2_penalties,
)
from vmlx_engine.qwen4_dflash2 import (
    PromptLookup4Gram,
    _rejection_sample_deterministic,
    is_qwen4_dflash2_target,
)


def _reference_penalties(
    logits: mx.array,
    history: list[int],
    drafts: list[int],
    *,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    repetition_context_size: int = 20,
) -> mx.array:
    """Pure-Python exact AR-step reference over each row r in [0..len(drafts)]."""
    out = logits.astype(mx.float32).tolist()
    V = len(out[0][0])
    for r in range(len(out[0])):
        prefix = list(history) + list(drafts[:r])
        counts: dict[int, int] = {}
        for tok in prefix:
            if 0 <= tok < V:
                counts[tok] = counts.get(tok, 0) + 1
        window = set(
            tok for tok in prefix[-repetition_context_size:] if 0 <= tok < V
        ) if repetition_penalty != 1.0 else set()
        row = out[0][r]
        for tok, cnt in counts.items():
            if presence_penalty:
                row[tok] -= presence_penalty
            if frequency_penalty:
                row[tok] -= frequency_penalty * cnt
        for tok in window:
            v = row[tok]
            row[tok] = v * repetition_penalty if v < 0.0 else v / repetition_penalty
    return mx.array(out, dtype=logits.dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("rows", [1, 4, 8, 12])
def test_metal_dflash2_penalties_linear_parity(dtype, rows):
    mx.random.seed(123 + rows)
    V = 2048
    logits = (mx.random.normal((1, rows, V)) * 2.0).astype(dtype)
    history = [5, 17, 5, 42, 99, 17, 5, 1001, 2047, 0, 5, 13, 17, 88, 99, 101, 102, 103, 104, 105, 5]
    drafts = [17, 5, 200, 17, 200, 5, 300, 300, 17, 105, 104][: rows - 1]
    drafts_arr = mx.array([drafts], dtype=mx.int32) if drafts else None

    tracker = GPUHistoryTracker(V, repetition_window=20)
    got = apply_metal_dflash2_penalties(
        logits,
        tracker,
        history,
        draft_tokens=drafts,
        presence_penalty=1.5,
        frequency_penalty=0.35,
        repetition_penalty=1.18,
    )
    ref = _reference_penalties(
        logits,
        history,
        drafts,
        presence_penalty=1.5,
        frequency_penalty=0.35,
        repetition_penalty=1.18,
        repetition_context_size=20,
    )
    mx.eval(got, ref)
    atol = 1e-2 if dtype == mx.bfloat16 else (2e-3 if dtype == mx.float16 else 1e-5)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= atol

    # Verify incremental tracker update matches fresh recompute on extended history!
    history2 = history + [17, 5, 777]
    drafts2 = [777, 5, 17][: rows - 1]
    got2 = apply_metal_dflash2_penalties(
        logits,
        tracker,
        history2,
        draft_tokens=drafts2,
        presence_penalty=1.5,
        frequency_penalty=0.35,
        repetition_penalty=1.18,
    )
    ref2 = _reference_penalties(
        logits,
        history2,
        drafts2,
        presence_penalty=1.5,
        frequency_penalty=0.35,
        repetition_penalty=1.18,
        repetition_context_size=20,
    )
    mx.eval(got2, ref2)
    assert float(mx.max(mx.abs(got2.astype(mx.float32) - ref2.astype(mx.float32))).item()) <= atol


def test_metal_dflash2_penalties_tree_ancestors_parity():
    mx.random.seed(999)
    V = 512
    # Tree of 5 nodes: 0 -> 1 -> 2, and 0 -> 3 -> 4 (drafts at nodes 1..4)
    # Row 0 sees history; row 1 sees [t1]; row 2 sees [t1, t2]; row 3 sees [t3]; row 4 sees [t3, t4]
    ancestors = [
        [],
        [11],
        [11, 22],
        [33],
        [33, 11],
    ]
    history = [11, 44, 55]
    logits = mx.random.normal((1, 5, V)).astype(mx.float32)
    tracker = GPUHistoryTracker(V, repetition_window=4)
    got = apply_metal_dflash2_penalties(
        logits,
        tracker,
        history,
        ancestors_matrix=ancestors,
        presence_penalty=1.5,
        frequency_penalty=0.25,
        repetition_penalty=1.15,
    )
    # Check each row independently against pure-Python single-row reference
    for r, extra in enumerate([[], [11], [11, 22], [33], [33, 11]]):
        ref_r = _reference_penalties(
            logits[:, r : r + 1, :],
            history + extra,
            [],
            presence_penalty=1.5,
            frequency_penalty=0.25,
            repetition_penalty=1.15,
            repetition_context_size=4,
        )
        mx.eval(got, ref_r)
        err = float(mx.max(mx.abs(got[:, r : r + 1, :] - ref_r)).item())
        assert err < 1e-5, f"Tree row {r} mismatch: {err}"


def test_dflash2_sampling_controls_uses_metal_parity():
    mx.random.seed(7)
    V = 1024
    logits = mx.random.normal((1, 6, V)).astype(mx.float16)
    history = [10, 20, 30, 10, 40, 50, 10]
    drafts = [20, 60, 20, 70, 10]
    ctrl = DFlash2SamplingControls(
        presence_penalty=1.5,
        frequency_penalty=0.2,
        repetition_penalty=1.1,
    )
    got = ctrl.process(logits, history, mx.array([drafts], dtype=mx.int32))
    ref = _reference_penalties(
        logits,
        history,
        drafts,
        presence_penalty=1.5,
        frequency_penalty=0.2,
        repetition_penalty=1.1,
        repetition_context_size=20,
    )
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 2e-3


def test_prompt_lookup_4gram():
    # Prefix contains a 10-token phrase followed by a continuation.
    phrase = [100, 101, 102, 103, 104, 105, 106, 107]
    continuation = [201, 202, 203, 204, 205, 206]
    tokens = [1, 2, 3] + phrase + continuation + [99, 98] + phrase
    lookup = PromptLookup4Gram(tokens)
    m = lookup.match(max_len=len(continuation), min_match=6)
    assert m == continuation
    # Extending with non-matching tokens produces None.
    lookup.extend([500, 501, 502, 503])
    assert lookup.match(max_len=10, min_match=6) is None


def test_rejection_sample_deterministic_boundaries():
    # Exact probability 1.0 on proposed tokens -> accept all + bonus from final row!
    V = 16
    probs = mx.zeros((1, 4, V), dtype=mx.float32)
    probs = probs.at[0, 0, 3].add(1.0)
    probs = probs.at[0, 1, 7].add(1.0)
    probs = probs.at[0, 2, 11].add(1.0)
    probs = probs.at[0, 3, 15].add(1.0)
    acc, bonus = _rejection_sample_deterministic([3, 7, 11], probs)
    assert acc == 3
    assert bonus == 15

    # Exact probability 0.0 on first proposed token -> reject at 0, residual draws only non-proposed token!
    probs2 = mx.zeros((1, 3, V), dtype=mx.float32)
    probs2 = probs2.at[0, 0, 9].add(1.0)
    probs2 = probs2.at[0, 1, 1].add(1.0)
    probs2 = probs2.at[0, 2, 2].add(1.0)
    acc2, bonus2 = _rejection_sample_deterministic([3, 1], probs2)
    assert acc2 == 0
    assert bonus2 == 9


def test_is_qwen4_dflash2_target_metadata_only():
    assert is_qwen4_dflash2_target(SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe")))
    assert is_qwen4_dflash2_target(SimpleNamespace(config=SimpleNamespace(model_type="qwen4_exp")))
    assert is_qwen4_dflash2_target(
        SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_moe_text")))
    )
    assert not is_qwen4_dflash2_target(SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5_moe")))
    assert not is_qwen4_dflash2_target(None)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("output_gate", ["sigmoid", "silu"])
def test_gdn_verify_tree_exact_path_parity(dtype, output_gate):
    from vmlx_engine.metal.qwen4_gdn_verify_window import gdn_fused_step, gdn_verify_tree

    mx.random.seed(77)
    HK, HV, D = 16, 32, 128
    C = (2 * HK + HV) * D
    # Branching 9-node tree:
    #   0 -> 1 -> 2 -> 3
    #        1 -> 4 -> 5
    #   0 -> 6 -> 7 -> 8
    parents = [-1, 0, 1, 2, 1, 4, 0, 6, 7]
    S = len(parents)

    qkv = (mx.random.normal((1, S, C)) * 0.2).astype(dtype)
    z = (mx.random.normal((1, S, HV * D)) * 0.2).astype(dtype)
    b = (mx.random.normal((1, S, HV)) * 0.3).astype(dtype)
    a = (mx.random.normal((1, S, HV)) * 0.3).astype(dtype)
    conv_state = (mx.random.normal((1, 3, C)) * 0.2).astype(dtype)
    conv_weight = (mx.random.normal((C, 4)) * 0.2).astype(dtype)
    A_log = (mx.random.normal((HV,)) * 0.2 - 1.0).astype(mx.float32)
    dt_bias = (mx.random.normal((HV,)) * 0.2).astype(mx.float32)
    rec_state = (mx.random.normal((1, HV, D, D)) * 0.05).astype(mx.float32)
    norm_w = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)

    out_tree, state_snaps, conv_snaps = gdn_verify_tree(
        qkv, z, b, a, conv_state, conv_weight, A_log, dt_bias, rec_state, norm_w, 1e-6,
        mx.array(parents, dtype=mx.int32),
        num_k_heads=HK, num_v_heads=HV, output_gate=output_gate,
    )
    mx.eval(out_tree, state_snaps, conv_snaps)

    # Verify EVERY root-to-leaf path against sequential linear gdn_fused_step!
    for path in ([0, 1, 2, 3], [0, 1, 4, 5], [0, 6, 7, 8]):
        p_idx = mx.array(path, dtype=mx.int32)
        out_ref, conv_ref, state_ref = gdn_fused_step(
            mx.take(qkv, p_idx, axis=1),
            mx.take(z, p_idx, axis=1),
            mx.take(b, p_idx, axis=1),
            mx.take(a, p_idx, axis=1),
            conv_state, conv_weight, A_log, dt_bias, rec_state, norm_w, 1e-6,
            num_k_heads=HK, num_v_heads=HV, output_gate=output_gate,
        )
        mx.eval(out_ref, conv_ref, state_ref)
        got_out = mx.take(out_tree, p_idx, axis=1)
        last = path[-1]
        assert float(mx.max(mx.abs(got_out.astype(mx.float32) - out_ref.astype(mx.float32))).item()) < 1e-4
        assert float(mx.max(mx.abs(conv_snaps[:, last].astype(mx.float32) - conv_ref.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(state_snaps[:, last] - state_ref)).item()) < 1e-5


def test_ngram_hasher_tree_exact_path_parity():
    import numpy as np
    from vmlx_engine.models.qwen4_exp.ngram import NGramHasher

    hasher = NGramHasher(vocab_size=248320, eos_token_id=248044, ngram_size=3, heads_per_ngram=8)
    prev = np.array([[10, 20]], dtype=np.int64)
    # Tree: 0->1->2, 0->3->4 (including an EOS token at node 3!)
    toks = np.array([[30, 40, 50, 248044, 60]], dtype=np.int64)
    parents = [-1, 0, 1, 0, 3]
    rows_tree, post_ctxs = hasher.hash_tree_tokens(toks, prev, parents)
    for path in ([0, 1, 2], [0, 3, 4]):
        seq = np.array([[int(toks[0, i]) for i in path]], dtype=np.int64)
        rows_ref = hasher.hash_tokens(seq, prev)
        for step, node in enumerate(path):
            assert np.array_equal(rows_tree[0, node], rows_ref[0, step])
        expected_ctx = np.concatenate([prev, seq], axis=1)[0, -2:].astype(np.int32)
        assert np.array_equal(post_ctxs[path[-1]], expected_ctx)


def test_tree_builder_and_verify_greedy_and_sampled_exact():
    from vmlx_engine.qwen4_dflash2 import (
        _verify_tree_greedy,
        _verify_tree_sampled,
        build_dflash2_tree,
    )

    # Build a 12-node tree from synthetic log-probs + calibrated lookup chain
    cands = [[100 + p * 10 + k for k in range(8)] for p in range(6)]
    lp0 = [-0.2, -1.8, -2.5, -3.5, -4.0, -5.0, -6.0, -7.0]
    lp_u = [[-0.25, -1.7, -2.6, -3.5, -4.0, -5.0, -6.0, -7.0] for _ in range(6)]
    lp_d = [[[-0.2, -1.8, -2.8, -3.5, -4.0, -5.0, -6.0, -7.0] for _ in range(4)] for _ in range(5)]
    prev_ids = [[cands[p][k] for k in range(4)] for p in range(5)]
    toks, parents, depths = build_dflash2_tree(
        42, 12, cands, lp0, lp_d, lp_u, prev_ids,
        lookup_chain=[100, 901, 902, 903], lookup_match_len=8, max_depth=6,
    )
    assert len(toks) == 12
    assert toks[0] == 42 and parents[0] == -1 and depths[0] == 0
    for i in range(1, len(toks)):
        assert 0 <= parents[i] < i
        assert depths[i] == depths[parents[i]] + 1
    # Lookup suffix 901, 902, 903 should be merged under node carrying 100!
    assert 901 in toks and 902 in toks and 903 in toks

    # Greedy walk along the lookup branch!
    idx_100 = toks.index(100)
    idx_901 = toks.index(901)
    idx_902 = toks.index(902)
    idx_903 = toks.index(903)
    target_argmax = [0] * len(toks)
    target_argmax[0] = 100
    target_argmax[idx_100] = 901
    target_argmax[idx_901] = 902
    target_argmax[idx_902] = 903
    target_argmax[idx_903] = 777
    path, emitted = _verify_tree_greedy(toks, parents, target_argmax)
    assert path == [0, idx_100, idx_901, idx_902, idx_903]
    assert emitted == [100, 901, 902, 903, 777]

    # Sampled tree exact distribution test on 1-level multi-child branching (root 0 -> children 1, 2, 3)!
    mx.random.seed(2026)
    t_toks = [0, 1, 2, 3]
    t_par = [-1, 0, 0, 0]
    p_dist = [0.10, 0.35, 0.25, 0.20, 0.10]  # V=5; children cover tokens 1,2,3 (mass 0.80)
    probs = mx.zeros((1, 4, 5), dtype=mx.float32)
    probs = probs.at[0, 0, :].add(mx.array(p_dist, dtype=mx.float32))
    # Leaf rows deterministically emit token 4
    for leaf in (1, 2, 3):
        probs = probs.at[0, leaf, 4].add(1.0)
    counts = [0] * 5
    N_DRAW = 2000
    for _ in range(N_DRAW):
        _, em = _verify_tree_sampled(t_toks, t_par, probs)
        counts[em[0]] += 1
    for tok_id, exp_p in enumerate(p_dist):
        obs_p = counts[tok_id] / N_DRAW
        assert abs(obs_p - exp_p) < 0.03, f"Token {tok_id}: obs={obs_p:.3f} vs exp={exp_p:.3f}"

