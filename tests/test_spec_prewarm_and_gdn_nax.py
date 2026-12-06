# SPDX-License-Identifier: Apache-2.0
"""Focused tests for load-time spec prewarm guards, S==0 drafter zero-copy,
DSpark 3D top-K / AR prewarm, NAX GDN prefill routing, and Metal 3 fused dual/SwiGLU."""

from __future__ import annotations

import gc
import weakref

import mlx.core as mx
import mlx.nn as nn
import pytest

from vmlx_engine.spec_prewarm_guard import (
    get_or_create_q4_proposal_head,
    model_resident_weight_bytes,
    physical_memory_bytes,
    preserve_dflash2_sensitive_predicate,
    prewarm_memory_budget_ok,
)


def test_prewarm_memory_budget_and_sensitive_predicate():
    phys = physical_memory_bytes()
    assert phys > 0

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 256, bias=False)
            self.candidate_selector = nn.Linear(256, 64, bias=False)
            self.attention_conv = nn.Linear(256, 64, bias=False)
            self.mlp_conv = nn.Linear(256, 64, bias=False)

    m = TinyModel()
    mx.eval(m.parameters())
    w_bytes = model_resident_weight_bytes(m)
    assert w_bytes >= 256 * 256 * 4
    ok, measured, total = prewarm_memory_budget_ok(m, factor=2.0)
    assert ok is True
    assert measured == w_bytes
    assert total == phys

    assert preserve_dflash2_sensitive_predicate("layers.0.self_attn.q_proj", m.proj) is True
    assert preserve_dflash2_sensitive_predicate("candidate_selector.0", m.candidate_selector) is False
    assert preserve_dflash2_sensitive_predicate("layers.0.attention_conv.proj", m.attention_conv) is False
    assert preserve_dflash2_sensitive_predicate("layers.0.mlp_conv.proj", m.mlp_conv) is False
    assert preserve_dflash2_sensitive_predicate("lm_head", m.proj) is False
    assert preserve_dflash2_sensitive_predicate("embed_tokens", m.proj) is False


def test_weak_keyed_chunked_q4_proposal_head():
    mx.random.seed(42)
    dense = nn.Linear(256, 512, bias=False)
    dense.weight = mx.random.normal((512, 256)).astype(mx.bfloat16) * 0.05
    q8 = nn.QuantizedLinear.from_linear(dense, group_size=64, bits=8, mode="affine")
    mx.eval(q8.parameters())

    # Below min_vocab threshold -> returns None
    assert get_or_create_q4_proposal_head(q8, min_vocab=100_000) is None

    # Eligible when min_vocab lowered -> builds Q4 and caches weakly
    q4_a = get_or_create_q4_proposal_head(q8, min_vocab=256, chunk_rows=128)
    assert q4_a is not None
    assert isinstance(q4_a, nn.QuantizedLinear)
    assert int(q4_a.bits) == 4
    q4_b = get_or_create_q4_proposal_head(q8, min_vocab=256, chunk_rows=128)
    assert q4_b is q4_a

    # Already <= 4 bits -> returns None
    assert get_or_create_q4_proposal_head(q4_a, min_vocab=256) is None

    # Numerical sanity against Q8 source
    x = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
    y_q8 = q8(x)
    y_q4 = q4_a(x)
    mx.eval(y_q8, y_q4)
    # Cosine similarity should be high (> 0.97)
    num = float(mx.sum(y_q8.astype(mx.float32) * y_q4.astype(mx.float32)).item())
    den = float(
        (
            mx.sqrt(mx.sum(y_q8.astype(mx.float32) ** 2))
            * mx.sqrt(mx.sum(y_q4.astype(mx.float32) ** 2))
        ).item()
    )
    assert num / max(den, 1e-8) > 0.97

    # Weak reference releases when source head is collected
    ref = weakref.ref(q4_a)
    del q4_a, q4_b, q8
    gc.collect()
    assert ref() is None


def test_dspark_drafter_3d_topk_matches_reference():
    from vmlx_engine.models.inkling2.dflash2_kernels import dflash2_topk

    mx.random.seed(7)
    logits = (mx.random.normal((4, 2048)) * 2.0).astype(mx.bfloat16)
    mx.eval(logits)
    res = dflash2_topk(logits[None], top_k=32)
    assert res is not None, "3-D [1, count, V] logits must use fused Metal dflash2_topk"
    top_vals, top_ids = res
    mx.eval(top_vals, top_ids)
    assert tuple(top_ids.shape) == (1, 4, 32)
    assert tuple(top_vals.shape) == (1, 4, 32)

    # Reference top-32 set per row must match exact argmax and top-k values
    ref_f32 = logits.astype(mx.float32)
    ref_top1 = mx.argmax(ref_f32, axis=-1).tolist()
    got_top1 = [int(top_ids[0, r, 0].item()) for r in range(4)]
    assert got_top1 == ref_top1
    for r in range(4):
        idx_ref = mx.argpartition(-ref_f32[r], kth=31)[:32]
        ref_set = set(int(i) for i in idx_ref.tolist())
        got_set = set(int(i) for i in top_ids[0, r].tolist())
        assert got_set == ref_set


def test_dspark_prewarm_seeds_ar_and_widths():
    from vmlx_engine.dspark.runtime import _WARMED_DSPARK_IDS, prewarm_dspark_runtime

    vocab = 256
    dim = 64

    class FakeTarget:
        def __init__(self):
            self.model = nn.Linear(dim, dim, bias=False)
            self.ar_calls = 0
            self.verify_calls = 0
            self.prefill_shapes: list[tuple[int, ...]] = []

        def make_cache(self):
            return {"pos": 0}

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return mx.zeros((*ids.shape, dim), dtype=mx.bfloat16)

        def prefill(self, ids: mx.array, cache, taps, prefill_step=None):
            self.prefill_shapes.append(tuple(ids.shape))
            assert ids.ndim == 2
            cache["pos"] += int(ids.shape[1])
            logits = mx.zeros((vocab,), dtype=mx.bfloat16)
            logits = mx.where(mx.arange(vocab) == 5, mx.array(10.0, dtype=mx.bfloat16), logits)
            feats = mx.zeros((1, int(ids.shape[1]), dim), dtype=mx.bfloat16)
            return logits, feats

        def ar_step(self, token: mx.array, cache, taps):
            self.ar_calls += 1
            cache["pos"] += 1
            logits = mx.zeros((vocab,), dtype=mx.bfloat16)
            logits = mx.where(mx.arange(vocab) == 7, mx.array(10.0, dtype=mx.bfloat16), logits)
            feats = mx.zeros((1, 1, dim), dtype=mx.bfloat16)
            return logits, feats

        def verify(self, rows: mx.array, cache, taps):
            self.verify_calls += 1
            n = int(rows.shape[1])
            cache["pos"] += n
            logits = mx.zeros((n, vocab), dtype=mx.bfloat16)
            logits = mx.where(mx.arange(vocab)[None, :] == 7, mx.array(10.0, dtype=mx.bfloat16), logits)
            feats = mx.zeros((1, n, dim), dtype=mx.bfloat16)
            return logits, feats, {"pos": cache["pos"] - n}

        def rollback(self, cache, sink, kept: int, total: int):
            if sink is not None:
                cache["pos"] = sink["pos"] + kept
            else:
                cache["pos"] -= total - kept

    class FakeDrafter:
        block = 4
        mask_token_id = 0
        target_layer_ids = (0,)

        def __init__(self):
            self.ctx_len = 0

        def reset(self, base: int = 0):
            self.ctx_len = base

        def add_context(self, feats: mx.array):
            self.ctx_len += int(feats.shape[1])

        def context_arrays(self):
            return []

        def draft_from_anchor(self, anchor: mx.array, k: int, sampler=None):
            return mx.full((k,), 7, dtype=mx.int32)

    t = FakeTarget()
    d = FakeDrafter()
    rt = {"kind": "dspark", "model_type": "fake_test", "target": t, "drafter": d, "max_draft": 4}
    costs = prewarm_dspark_runtime(rt)
    try:
        assert costs is not None
        assert t.ar_calls >= 3
        assert t.verify_calls >= 1
        assert t.prefill_shapes and t.prefill_shapes[0] == (1, 140)
        assert costs["ar"] is not None and costs["ar"] > 0.0
        assert isinstance(costs["widths"], dict) and len(costs["widths"]) >= 1
    finally:
        _WARMED_DSPARK_IDS.discard((id(t), id(d)))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("hk,hv", [(16, 32), (16, 48)])
def test_qwen4_gdn_nax_prefill_matches_packed_reference(dtype, hk, hv):
    from vmlx_engine.metal.gdn_packed import gated_delta_update as gdn_packed_prefill
    from vmlx_engine.metal.qwen4_gdn_tiled_prefill import qwen4_gated_delta_prefill
    from vmlx_engine.metal.row_exact_qmv import row_exact_verify_scope

    mx.random.seed(123)
    B, T, D = 1, 64, 128
    q = mx.random.normal((B, T, hk, D)).astype(dtype)
    k = mx.random.normal((B, T, hk, D)).astype(dtype)
    q = q / mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    v = (mx.random.normal((B, T, hv, D)) * 0.25).astype(dtype)
    a = mx.random.normal((B, T, hv)).astype(dtype)
    b = mx.random.normal((B, T, hv)).astype(dtype)
    A_log = mx.random.uniform(-2.0, 0.5, shape=(hv,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-0.5, 0.5, shape=(hv,)).astype(dtype)
    state = (mx.random.normal((B, hv, D, D)) * 0.05).astype(mx.float32)
    mx.eval(q, k, v, a, b, A_log, dt_bias, state)

    ref_y, ref_s = gdn_packed_prefill(q, k, v, a, b, A_log, dt_bias, state)
    got_y, got_s = qwen4_gated_delta_prefill(q, k, v, a, b, A_log, dt_bias, state)
    mx.eval(ref_y, ref_s, got_y, got_s)

    max_y = float(mx.max(mx.abs(got_y.astype(mx.float32) - ref_y.astype(mx.float32))).item())
    max_s = float(mx.max(mx.abs(got_s.astype(mx.float32) - ref_s.astype(mx.float32))).item())
    tol_y = 5e-3 if dtype == mx.bfloat16 else 2e-3
    tol_s = 5e-3 if dtype == mx.bfloat16 else 2e-3
    assert max_y < tol_y, f"output mismatch {max_y} >= {tol_y}"
    assert max_s < tol_s, f"state mismatch {max_s} >= {tol_s}"

    # Inside row_exact_verify_scope it must fall back to gdn_packed (bitwise exact)
    with row_exact_verify_scope(rows=64):
        ex_y, ex_s = qwen4_gated_delta_prefill(q, k, v, a, b, A_log, dt_bias, state)
        mx.eval(ex_y, ex_s)
        assert float(mx.max(mx.abs(ex_y - ref_y)).item()) == 0.0
        assert float(mx.max(mx.abs(ex_s - ref_s)).item()) == 0.0


def test_lane_qmm_fused_dual_and_swiglu_parity_and_row_exact_guard():
    from vmlx_engine.metal.lane_qmm import fused_dual, fused_gate_up_swiglu
    from vmlx_engine.metal.row_exact_qmv import row_exact_verify_scope

    mx.random.seed(99)
    l1 = nn.Linear(256, 256, bias=False)
    l2 = nn.Linear(256, 256, bias=False)
    l1.weight = mx.random.normal((256, 256)).astype(mx.bfloat16) * 0.05
    l2.weight = mx.random.normal((256, 256)).astype(mx.bfloat16) * 0.05
    q1 = nn.QuantizedLinear.from_linear(l1, group_size=64, bits=8, mode="affine")
    q2 = nn.QuantizedLinear.from_linear(l2, group_size=64, bits=8, mode="affine")
    x = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
    mx.eval(q1.parameters(), q2.parameters(), x)

    dual = fused_dual(x, q1, q2)
    assert dual is not None
    y1, y2 = dual
    r1, r2 = q1(x), q2(x)
    mx.eval(y1, y2, r1, r2)
    assert float(mx.max(mx.abs(y1.astype(mx.float32) - r1.astype(mx.float32))).item()) < 5e-2
    assert float(mx.max(mx.abs(y2.astype(mx.float32) - r2.astype(mx.float32))).item()) < 5e-2

    sw = fused_gate_up_swiglu(x, q1, q2)
    assert sw is not None
    r_sw = nn.silu(r1) * r2
    mx.eval(sw, r_sw)
    assert float(mx.max(mx.abs(sw.astype(mx.float32) - r_sw.astype(mx.float32))).item()) < 5e-2

    with row_exact_verify_scope(rows=4):
        assert fused_dual(x, q1, q2) is None
        assert fused_gate_up_swiglu(x, q1, q2) is None


def test_prewarm_enabled_text_subtypes_and_native_mtp_prewarm():
    from vmlx_engine.dflash2_runtime import prewarm_enabled
    from vmlx_engine.spec_prewarm_guard import _WARMED_NATIVE_MTP_IDS, prewarm_native_mtp_model

    assert prewarm_enabled("inkling2_loop_text") is True
    assert prewarm_enabled("glm5_next_text") is True
    assert prewarm_enabled("qwen4_exp_text") is True

    class FakeMTPModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(32, 32, bias=False)
            self.calls: list[tuple[int, int]] = []
            self.mtp_calls = 0

        def make_cache(self):
            return []

        def make_mtp_cache(self):
            return []

        def __call__(self, ids, cache=None, return_hidden=False, n_confirmed=0):
            s = int(ids.shape[1])
            self.calls.append((s, int(n_confirmed)))
            lg = mx.zeros((1, s, 64), dtype=mx.bfloat16)
            h = mx.zeros((1, s, 32), dtype=mx.bfloat16)
            return (lg, h) if return_hidden else lg

        def mtp_forward(self, hidden, next_tokens, mtp_cache, return_hidden=False):
            self.mtp_calls += 1
            lg = mx.zeros((1, 1, 64), dtype=mx.bfloat16)
            h = mx.zeros((1, 1, 32), dtype=mx.bfloat16)
            return (lg, h) if return_hidden else lg

    m = FakeMTPModel()
    try:
        assert prewarm_native_mtp_model(m) is True
        assert m.calls == [(140, 0), (1, 0), (4, 1)]
        assert m.mtp_calls == 3
    finally:
        _WARMED_NATIVE_MTP_IDS.discard(id(m))
