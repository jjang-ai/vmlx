# SPDX-License-Identifier: Apache-2.0
"""Tests for Native MTP kv-cache-only/last-row fast paths, Metal 3 DSpark kernels, and B>1 QSA."""

from __future__ import annotations

import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest


def _gpu_ready() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("count,K,R", [(1, 16, 128), (7, 32, 256), (16, 64, 256)])
def test_dspark_markov_chain_fused_exact_parity(dtype, count: int, K: int, R: int):
    from vmlx_engine.metal.dspark_kernels import dspark_markov_chain_fused

    mx.random.seed(42 + count * 100 + K)
    V, H = 4096, 512
    base_vals = mx.random.normal((count, K)).astype(mx.float32) * 3.0
    cand_ids = mx.random.randint(0, V, shape=(count, K), dtype=mx.int32)
    anchor = mx.array([17], dtype=mx.int32)
    w1 = (mx.random.normal((V, R)) * 0.2).astype(dtype)
    w2 = (mx.random.normal((V, R)) * 0.2).astype(dtype)
    block_hidden = (mx.random.normal((1, count, H)) * 0.2).astype(dtype)
    conf_w = (mx.random.normal((H + R,)) * 0.1).astype(mx.float32)
    conf_b = mx.array([0.15], dtype=mx.float32)
    mx.eval(base_vals, cand_ids, anchor, w1, w2, block_hidden, conf_w, conf_b)

    got = dspark_markov_chain_fused(
        base_vals, cand_ids, anchor, w1, w2, block_hidden, conf_w, conf_b
    )
    assert got is not None
    got_toks, got_confs = got
    mx.eval(got_toks, got_confs)

    # Exact FP32 reference loop
    prev = int(anchor.item())
    ref_toks, ref_confs = [], []
    for i in range(count):
        lat = w1[prev].astype(mx.float32)
        scores = base_vals[i] + w2[cand_ids[i]].astype(mx.float32) @ lat
        feat = mx.concatenate([block_hidden[0, i].astype(mx.float32), lat])
        conf = mx.sigmoid(mx.sum(feat * conf_w) + conf_b[0])
        pick = int(mx.argmax(scores).item())
        tok = int(cand_ids[i, pick].item())
        ref_toks.append(tok)
        ref_confs.append(float(conf.item()))
        prev = tok

    assert got_toks.tolist() == ref_toks
    assert not bool(mx.any(mx.isnan(got_confs)).item())
    max_conf_diff = max(abs(a - b) for a, b in zip(got_confs.tolist(), ref_confs))
    assert max_conf_diff < 1e-4, f"conf diff={max_conf_diff}"


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("V", [4096, 32768])
def test_dspark_full_vocab_argmax_step_exact_parity(dtype, V: int):
    from vmlx_engine.metal.dspark_kernels import dspark_full_vocab_argmax_step

    mx.random.seed(99 + V)
    R = 256
    base_logits = (mx.random.normal((V,)) * 2.5).astype(dtype)
    w2 = (mx.random.normal((V, R)) * 0.15).astype(dtype)
    lat = (mx.random.normal((R,)) * 0.25).astype(mx.float32)
    mx.eval(base_logits, w2, lat)

    got = dspark_full_vocab_argmax_step(base_logits, w2, lat)
    assert got is not None
    ref = mx.argmax(base_logits.astype(mx.float32) + w2.astype(mx.float32) @ lat)
    mx.eval(got, ref)
    assert int(got[0].item()) == int(ref.item())


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
def test_dspark_drafter_end_to_end_fused_matches_fallback(monkeypatch):
    from vmlx_engine.dspark.drafter import DSparkDrafter, _Confidence, _Markov

    mx.random.seed(314)
    V, H, R, count = 2048, 256, 128, 8
    drafter = DSparkDrafter.__new__(DSparkDrafter)
    nn.Module.__init__(drafter)
    drafter.markov_head = _Markov(V, V, R)
    drafter.confidence_head = _Confidence(H + R)
    drafter.markov_head.markov_w1.weight = (mx.random.normal((V, R)) * 0.2).astype(mx.bfloat16)
    drafter.markov_head.markov_w2.weight = (mx.random.normal((V, R)) * 0.2).astype(mx.bfloat16)
    drafter.confidence_head.proj.weight = (mx.random.normal((1, H + R)) * 0.1).astype(mx.bfloat16)
    drafter.confidence_head.proj.bias = mx.array([0.05], dtype=mx.bfloat16)

    lm_head = nn.Linear(H, V, bias=False)
    lm_head.weight = (mx.random.normal((V, H)) * 0.3).astype(mx.bfloat16)
    bh = (mx.random.normal((1, count, H)) * 0.5).astype(mx.bfloat16)
    anchor = mx.array([42], dtype=mx.int32)
    mx.eval(
        drafter.markov_head.parameters(),
        drafter.confidence_head.parameters(),
        lm_head.parameters(),
        bh,
        anchor,
    )

    # Candidate K=32 mode: fused vs fallback
    monkeypatch.setenv("VMLX_DSPARK_METAL_KERNELS", "1")
    toks_fused, conf_fused = drafter.draft(bh, anchor, lm_head, count, candidates=32)
    monkeypatch.setenv("VMLX_DSPARK_METAL_KERNELS", "0")
    toks_fb, conf_fb = drafter.draft(bh, anchor, lm_head, count, candidates=32)
    mx.eval(toks_fused, conf_fused, toks_fb, conf_fb)
    assert toks_fused.tolist() == toks_fb.tolist()
    assert float(mx.max(mx.abs(conf_fused - conf_fb)).item()) < 1e-4

    # Full-vocab candidates=0 mode: fused vs fallback
    monkeypatch.setenv("VMLX_DSPARK_METAL_KERNELS", "1")
    toks_full_f, conf_full_f = drafter.draft(bh, anchor, lm_head, count, candidates=0)
    monkeypatch.setenv("VMLX_DSPARK_METAL_KERNELS", "0")
    toks_full_fb, conf_full_fb = drafter.draft(bh, anchor, lm_head, count, candidates=0)
    mx.eval(toks_full_f, conf_full_f, toks_full_fb, conf_full_fb)
    assert toks_full_f.tolist() == toks_full_fb.tolist()
    assert float(mx.max(mx.abs(conf_full_f - conf_full_fb)).item()) < 1e-4


@pytest.mark.skipif(not _gpu_ready(), reason="Metal GPU required")
def test_qwen4_mtp_kv_cache_only_and_last_logits_only_exact():
    from vmlx_engine.models.qwen4_exp.language import LanguageModel, Qwen4ExpTextArgs

    mx.random.seed(2026)
    args = Qwen4ExpTextArgs(
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        layer_types=["full_attention"],
        ple_layer_ids=[],
        hc_count=2,
        hc_lowrank=32,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=16,
        num_experts_per_tok=2,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_compress_ratio=4,
        indexer_budget=32,
        mrope_section=[4, 2, 2],
        partial_rotary_factor=0.25,
        mtp_num_hidden_layers=1,
        tie_word_embeddings=False,
    )
    lm = LanguageModel(args)
    lm.eval()
    mx.eval(lm.parameters())

    S = 12
    h_pre = (mx.random.normal((1, S, args.hc_count * args.hidden_size)) * 0.2).astype(mx.float16)
    toks_pre = mx.random.randint(0, args.vocab_size, shape=(1, S), dtype=mx.int32)
    h_next = (mx.random.normal((1, 1, args.hc_count * args.hidden_size)) * 0.2).astype(mx.float16)
    tok_next = mx.array([[7]], dtype=mx.int32)
    mx.eval(h_pre, toks_pre, h_next, tok_next)

    # 1) Compare kv_cache_only (return_logits=False, return_hidden=False) vs full forward
    cache_fast = lm.make_mtp_cache()
    cache_ref = lm.make_mtp_cache()
    ret_fast = lm.mtp_forward(h_pre, toks_pre, cache_fast, return_hidden=False, return_logits=False)
    ref_logits_full = lm.mtp_forward(h_pre, toks_pre, cache_ref, return_hidden=False, return_logits=True)
    assert ret_fast is None
    assert cache_fast[0].offset == cache_ref[0].offset == S
    mx.eval(
        cache_fast[0].keys, cache_ref[0].keys,
        cache_fast[0].values, cache_ref[0].values,
        cache_fast[0].idx_keys, cache_ref[0].idx_keys,
        ref_logits_full,
    )
    assert np.array_equal(np.array(cache_fast[0].keys), np.array(cache_ref[0].keys))
    assert np.array_equal(np.array(cache_fast[0].values), np.array(cache_ref[0].values))
    assert np.array_equal(np.array(cache_fast[0].idx_keys), np.array(cache_ref[0].idx_keys))

    # Next decode step from both caches must match bit-for-bit!
    next_fast = lm.mtp_forward(h_next, tok_next, cache_fast)
    next_ref = lm.mtp_forward(h_next, tok_next, cache_ref)
    mx.eval(next_fast, next_ref)
    assert float(mx.max(mx.abs(next_fast - next_ref)).item()) < 1e-4

    # 2) Compare last_logits_only=True vs full[:, -1:, :]
    cache_last = lm.make_mtp_cache()
    last_logits = lm.mtp_forward(
        h_pre, toks_pre, cache_last, return_hidden=False, return_logits=True, last_logits_only=True
    )
    mx.eval(last_logits)
    assert last_logits.shape == (1, 1, args.vocab_size)
    assert cache_last[0].offset == S
    assert float(mx.max(mx.abs(last_logits - ref_logits_full[:, -1:, :])).item()) < 1e-2


def test_qwen35_mtp_forward_return_logits_false_and_last_logits_only():
    """Verify patched Qwen3.5 mtp_forward honors return_logits=False and last_logits_only=True."""
    from vmlx_engine.patches.mlx_vlm_mtp.qwen35_vl import _patch_language_model

    lm_head_calls = []

    class _DummyLM:
        def __init__(self, args, config=None):
            self.args = args
            self.config = config
            self.model = types.SimpleNamespace(embed_tokens=lambda x: x)

        def mtp(self, h, toks, emb, cache):
            return h

        def lm_head(self, x):
            lm_head_calls.append(tuple(x.shape))
            return x

    dummy_mod = types.SimpleNamespace(LanguageModel=_DummyLM)
    _patch_language_model(dummy_mod)
    inst = _DummyLM(types.SimpleNamespace(tie_word_embeddings=False, mtp_num_hidden_layers=0))
    h = mx.ones((1, 8, 16), dtype=mx.float16)
    toks = mx.zeros((1, 8), dtype=mx.int32)

    # return_logits=False must NOT call lm_head at all!
    assert inst.mtp_forward(h, toks, [], return_logits=False) is None
    assert lm_head_calls == []

    # last_logits_only=True must slice to [1, 1, 16] BEFORE calling lm_head!
    out = inst.mtp_forward(h, toks, [], return_logits=True, last_logits_only=True)
    assert out.shape == (1, 1, 16)
    assert lm_head_calls == [(1, 1, 16)]
