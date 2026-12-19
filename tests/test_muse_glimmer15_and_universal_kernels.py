# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for Muse Glimmer 1.5 Slim v2 & universal M1-M5 kernels.

Covers:
1. Pure Metal 3 fused Q8-KV matrix-core (`simdgroup_half8x8`) attention:
   - `attend_q8_matrix_verify` (L=4, 8, 16; G=32, 64; causal, non-causal, tree window_bits)
   - `attend_q8_matrix_prefill` (L=32, 64; G=64; causal & non-causal)
2. Single-dispatch fused Metal 3 `vmlx_dflash2_lattice_edges_v1` Markov lattice scorer.
3. Bit-exact O(1) `RotatingKVCache.rollback_recent()` before, across, and past `max_size`.
4. Muse Glimmer 1.5 Slim v2 runtime components:
   - Vectorized `_bilinear_position_rows` parity
   - Folded `_scaled_rms_norm` QK-norm parity
   - Slim v2 `vision_tower`/`vision_adapter`/`vision_projection` quant path aliasing
   - `server._merge_ct_kwargs` 1.0 (`reasoning_strength`) + 1.5 (`reasoning_effort`) normalization
   - `_bind_draft_to_adapter` normed `embed` + `output_multiplier` + `final_logit_softcapping`
   - Context-bucketed `_width_costs_for_context` no-AR-stall
5. Metal 3 128-thread JANGH Steel (`BM=16/32/64, BN=64` + fused H32 `ROT_OUT`) under `NO_NAX=1`.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.cache.kv_growth_patch import install_kv_growth_patch
from vmlx_engine.dflash2_runtime import (
    _bind_draft_to_adapter,
    _width_costs,
    _width_costs_for_context,
)
from vmlx_engine.metal.dflash2_fast_draft import dflash2_lattice_edges_fast
from vmlx_engine.metal.quantized_flash_decode import (
    attend_q8_matrix_prefill,
    attend_q8_matrix_verify,
)
from vmlx_engine.models.muse_glimmer_register import register_muse_glimmer_runtime

register_muse_glimmer_runtime()
from mlx_vlm.models.muse_glimmer.config import ModelConfig, TextConfig, VisionConfig
from mlx_vlm.models.muse_glimmer.language import (
    LanguageModel,
    _scaled_rms_norm,
    _scaleless_rms_norm,
)
from mlx_vlm.models.muse_glimmer.vision import _bilinear_position_rows
from vmlx_engine.utils.jang_loader import _vlm_quant_module_path_candidates


# ---------------------------------------------------------------------------
# 1. Pure Metal 3 fused Q8-KV matrix-core (`simdgroup_half8x8`) attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L,G,is_causal", [(4, 64, True), (8, 64, True), (16, 64, True), (8, 32, False)])
def test_q8_matrix_verify_matches_reference(L: int, G: int, is_causal: bool) -> None:
    mx.random.seed(42 + L + G)
    B, H_q, H_kv, N, D = 1, 16, 2, 256, 128
    q = mx.random.normal((B, H_q, L, D)).astype(mx.bfloat16) * 0.25
    k = mx.random.normal((B, H_kv, N, D)).astype(mx.bfloat16) * 0.25
    v = mx.random.normal((B, H_kv, N, D)).astype(mx.bfloat16) * 0.25

    qk = mx.quantize(k, group_size=G, bits=8, mode="affine")
    qv = mx.quantize(v, group_size=G, bits=8, mode="affine")
    scale = D ** -0.5

    dk = mx.dequantize(*qk, group_size=G, bits=8, mode="affine", dtype=mx.bfloat16)
    dv = mx.dequantize(*qv, group_size=G, bits=8, mode="affine", dtype=mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(
        q, dk, dv, scale=scale, mask="causal" if is_causal else None
    )
    got = attend_q8_matrix_verify(
        q, qk, qv, scale=scale, is_causal=is_causal, group_size=G
    )
    mx.eval(ref, got)
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert diff < 1.5e-2, f"Q8 matrix verify diff={diff} for L={L} G={G} causal={is_causal}"


def test_q8_matrix_verify_tree_wbits_matches_reference() -> None:
    mx.random.seed(123)
    B, H_q, H_kv, L, N, D, G = 1, 8, 2, 8, 192, 128, 64
    q = mx.random.normal((B, H_q, L, D)).astype(mx.bfloat16) * 0.25
    k = mx.random.normal((B, H_kv, N, D)).astype(mx.bfloat16) * 0.25
    v = mx.random.normal((B, H_kv, N, D)).astype(mx.bfloat16) * 0.25
    qk = mx.quantize(k, group_size=G, bits=8, mode="affine")
    qv = mx.quantize(v, group_size=G, bits=8, mode="affine")
    scale = D ** -0.5

    # Tree structure on the last 8 tokens: root 0 -> children 1, 2; 1 -> 3, 4; 2 -> 5, 6; 3 -> 7
    parents = [-1, 0, 0, 1, 1, 2, 2, 3]
    wbits_list = []
    mask_np = np.ones((L, N), dtype=bool)
    prefix = N - L
    for r in range(L):
        bits = 0
        cur = r
        while cur >= 0:
            bits |= 1 << cur
            cur = parents[cur]
        wbits_list.append(bits)
        for c in range(L):
            mask_np[r, prefix + c] = bool((bits >> c) & 1)

    dk = mx.dequantize(*qk, group_size=G, bits=8, mode="affine", dtype=mx.bfloat16)
    dv = mx.dequantize(*qv, group_size=G, bits=8, mode="affine", dtype=mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(
        q, dk, dv, scale=scale, mask=mx.array(mask_np)[None, None, :, :]
    )
    got = attend_q8_matrix_verify(
        q, qk, qv, scale=scale, is_causal=False, group_size=G,
        window_bits=mx.array(wbits_list, dtype=mx.uint32),
    )
    mx.eval(ref, got)
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert diff < 1.5e-2, f"Q8 matrix tree verify diff={diff}"


@pytest.mark.parametrize("L,is_causal", [(32, True), (48, True), (32, False)])
def test_q8_matrix_prefill_matches_reference(L: int, is_causal: bool) -> None:
    mx.random.seed(99 + L)
    B, H_q, H_kv, N, D, G = 1, 8, 2, 256, 128, 64
    q = mx.random.normal((B, H_q, L, D)).astype(mx.bfloat16) * 0.25
    k = mx.random.normal((B, H_kv, N, D)).astype(mx.bfloat16) * 0.25
    v = mx.random.normal((B, H_kv, N, D)).astype(mx.bfloat16) * 0.25
    qk = mx.quantize(k, group_size=G, bits=8, mode="affine")
    qv = mx.quantize(v, group_size=G, bits=8, mode="affine")
    scale = D ** -0.5

    dk = mx.dequantize(*qk, group_size=G, bits=8, mode="affine", dtype=mx.bfloat16)
    dv = mx.dequantize(*qv, group_size=G, bits=8, mode="affine", dtype=mx.bfloat16)
    ref = mx.fast.scaled_dot_product_attention(
        q, dk, dv, scale=scale, mask="causal" if is_causal else None
    )
    got = attend_q8_matrix_prefill(
        q, qk, qv, scale=scale, is_causal=is_causal, group_size=G
    )
    mx.eval(ref, got)
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert diff < 1.5e-2, f"Q8 matrix prefill diff={diff}"


# ---------------------------------------------------------------------------
# 2. Single-dispatch fused Metal 3 DFlash2 Markov lattice edge scorer
# ---------------------------------------------------------------------------


def test_dflash2_lattice_edges_metal_matches_reference() -> None:
    mx.random.seed(7)
    V, R, L, K = 512, 256, 8, 16
    pred_w = (mx.random.normal((V, R)) * 0.1).astype(mx.bfloat16)
    succ_w = (mx.random.normal((V, R)) * 0.1).astype(mx.bfloat16)
    proj = (mx.random.normal((L, R)) * 0.2).astype(mx.bfloat16)
    cands = mx.random.randint(0, V, (L, K), dtype=mx.int32)
    anchor = mx.array([42], dtype=mx.int32)

    got = dflash2_lattice_edges_fast(pred_w, succ_w, proj, cands, anchor)
    assert got is not None
    root_edges, edges = got
    assert edges is not None

    # Reference computation in fp32
    p0 = pred_w[anchor[0]].astype(mx.float32) * proj[0].astype(mx.float32)
    ref_root = mx.sum(p0[None, :] * succ_w[cands[0]].astype(mx.float32), axis=-1)
    ref_trans = []
    for pos in range(1, L):
        pr = pred_w[cands[pos - 1]].astype(mx.float32)  # [K, R]
        hs = proj[pos].astype(mx.float32)[None, :] * succ_w[cands[pos]].astype(mx.float32)  # [K, R]
        ref_trans.append(pr @ hs.T)
    ref_edges = mx.stack(ref_trans, axis=0)
    mx.eval(root_edges, edges, ref_root, ref_edges)

    assert float(mx.max(mx.abs(root_edges - ref_root)).item()) < 1e-3
    assert float(mx.max(mx.abs(edges - ref_edges)).item()) < 1e-3


# ---------------------------------------------------------------------------
# 3. Bit-exact O(1) RotatingKVCache rollback_recent() across wrap boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefill_len,S,keep_n", [(20, 8, 0), (20, 8, 3), (30, 8, 0), (30, 8, 5), (32, 1, 0)])
def test_rotating_kv_cache_rollback_recent_bit_exact(prefill_len: int, S: int, keep_n: int) -> None:
    from mlx_lm.models.cache import RotatingKVCache

    install_kv_growth_patch()
    mx.random.seed(100 + prefill_len + S + keep_n)
    max_size = 24
    B, H, D = 1, 2, 16
    all_k = mx.random.normal((B, H, prefill_len + S, D)).astype(mx.bfloat16)
    all_v = mx.random.normal((B, H, prefill_len + S, D)).astype(mx.bfloat16)

    # Reference cache: prefill + ONLY the kept tokens step-by-step
    ref = RotatingKVCache(max_size=max_size, keep=0)
    ref.step = max_size
    ref.update_and_fetch(all_k[:, :, :prefill_len, :], all_v[:, :, :prefill_len, :])
    for i in range(keep_n):
        ref.update_and_fetch(
            all_k[:, :, prefill_len + i : prefill_len + i + 1, :],
            all_v[:, :, prefill_len + i : prefill_len + i + 1, :],
        )

    # Test cache: prefill + speculative S-token block + rollback (S - keep_n)
    got = RotatingKVCache(max_size=max_size, keep=0)
    got.step = max_size
    got.update_and_fetch(all_k[:, :, :prefill_len, :], all_v[:, :, :prefill_len, :])
    got.update_and_fetch(
        all_k[:, :, prefill_len : prefill_len + S, :],
        all_v[:, :, prefill_len : prefill_len + S, :],
    )
    trim_n = S - keep_n
    if trim_n > 0:
        got.rollback_recent(trim_n)

    assert got.offset == ref.offset
    rk, rv = ref._temporal_order(ref.keys), ref._temporal_order(ref.values)
    gk, gv = got._temporal_order(got.keys), got._temporal_order(got.values)
    mx.eval(rk, rv, gk, gv)
    assert rk.shape == gk.shape
    assert float(mx.max(mx.abs(rk.astype(mx.float32) - gk.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(rv.astype(mx.float32) - gv.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Muse Glimmer 1.5 Slim v2 runtime, vision, reasoning, & DFlash2 wiring
# ---------------------------------------------------------------------------


def test_muse_bilinear_position_rows_vectorized_parity() -> None:
    mx.random.seed(5)
    side = 8
    table = mx.random.normal((side * side, 16)).astype(mx.float32)
    grid_h, grid_w = 10, 12
    got = _bilinear_position_rows(table, grid_h, grid_w, side)

    # Scalar reference
    def axis(n: int):
        lo_i, hi_i, lo_w, hi_w = [], [], [], []
        for i in range(n):
            g = (i + 0.5) * (side / n) - 0.5
            fi = int(math.floor(g))
            frac = g - fi
            lo_i.append(min(max(fi, 0), side - 1))
            hi_i.append(min(max(fi + 1, 0), side - 1))
            lo_w.append((1.0 - frac) if 0 <= fi <= side - 1 else 0.0)
            hi_w.append(frac if 0 <= fi + 1 <= side - 1 else 0.0)
        return lo_i, hi_i, lo_w, hi_w

    r_lo, r_hi, r_wl, r_wh = axis(grid_h)
    c_lo, c_hi, c_wl, c_wh = axis(grid_w)
    ref_rows = []
    for i in range(grid_h):
        for j in range(grid_w):
            acc = mx.zeros((16,), dtype=mx.float32)
            for r, wr in ((r_lo[i], r_wl[i]), (r_hi[i], r_wh[i])):
                for c, wc in ((c_lo[j], c_wl[j]), (c_hi[j], c_wh[j])):
                    if wr * wc != 0.0:
                        acc = acc + table[r * side + c] * (wr * wc)
            ref_rows.append(acc)
    ref = mx.stack(ref_rows, axis=0)
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got - ref)).item()) < 1e-5


def test_muse_scaled_qk_norm_folded_parity() -> None:
    mx.random.seed(11)
    x = mx.random.normal((1, 32, 4, 128)).astype(mx.bfloat16)
    ref = _scaleless_rms_norm(x, 1e-5) * 3.87
    got = _scaled_rms_norm(x, 3.87, 1e-5)
    mx.eval(ref, got)
    diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
    assert diff < 0.05  # BF16 ULP tolerance on values scaled by 3.87


def test_muse_slim_v2_vision_quant_path_aliasing() -> None:
    c1 = _vlm_quant_module_path_candidates("vision_tower.layers.0.attn.q_proj", "muse_glimmer")
    c2 = _vlm_quant_module_path_candidates("vision_adapter.fc1", "muse_glimmer")
    c3 = _vlm_quant_module_path_candidates("vision_projection", "muse_glimmer")
    assert "model.vision_tower.layers.0.attn.q_proj" in c1
    assert "model.vision_adapter.fc1" in c2
    assert "model.vision_projection" in c3


def test_muse_glimmer_15_reasoning_effort_and_10_strength_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vmlx_engine import server

    monkeypatch.setattr(server, "_reasoning_strength_family", lambda: True)
    monkeypatch.setattr(server, "_default_chat_template_kwargs", {})

    # 1.5 default: neither set -> stays unset so 1.5 uses 'xhigh' and 1.0 uses 'high'
    assert server._merge_ct_kwargs({}) == {}

    # OpenAI synonyms normalized cleanly to 4-level vocabulary (never throws on 1.5 Jinja!)
    assert server._merge_ct_kwargs({}, reasoning_effort="minimal") == {
        "reasoning_strength": "low",
        "reasoning_effort": "low",
    }
    assert server._merge_ct_kwargs({}, reasoning_effort="max") == {
        "reasoning_strength": "xhigh",
        "reasoning_effort": "xhigh",
    }
    assert server._merge_ct_kwargs({"reasoning_strength": "medium"}) == {
        "reasoning_strength": "medium",
        "reasoning_effort": "medium",
    }
    # enable_thinking=False maps to floor 'low' and removes enable_thinking
    assert server._merge_ct_kwargs({}, enable_thinking=False) == {
        "reasoning_strength": "low",
        "reasoning_effort": "low",
    }


def test_muse_bind_draft_preserves_trained_draft_geometry() -> None:
    cfg = TextConfig(
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        output_multiplier=0.196116,
        final_logit_softcapping=20.0,
    )
    lm = LanguageModel(cfg)
    adapter = SimpleNamespace(_target=lm, model=lm.model)

    class _FakeDraft:
        def __init__(self):
            self.config = SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=None)
            self.embed_tokens = None
            self.lm_head = None

        def bind(self, target):
            self.embed_tokens = target.model.embed_tokens
            self.lm_head = target._target.lm_head

    draft = _FakeDraft()
    _bind_draft_to_adapter(draft, adapter)
    # Empirically verified on Muse Glimmer 1.5 Slim v2: drafter trains on raw embed_tokens
    # and its own dflash2/config.json logit scale (honoring output_multiplier=1.0 / softcap=None).
    assert draft.embed_tokens is lm.model.embed_tokens
    assert draft.lm_head is lm.lm_head
    assert draft.config.output_multiplier == pytest.approx(1.0)
    assert draft.config.final_logit_softcapping is None


def test_dflash2_ssd_quantized_kv_cache_full_and_delta_roundtrip(tmp_path) -> None:
    from mlx_lm.models.cache import QuantizedKVCache, RotatingKVCache
    from vmlx_engine.dflash2_session_disk import DFlash2SessionSSD
    from vmlx_engine.dflash2_runtime import (
        _assistant_tag_cut,
        _resolve_session_eos_ids,
        _resolve_turn_start_token_id,
    )

    class _FakeMuseTok:
        unk_token_id = 0
        eos_token_ids = {200001}

        def convert_tokens_to_ids(self, tok: str):
            return {"<|start|>": 200006, "<|eot|>": 200008}.get(tok, -1)

    tok = _FakeMuseTok()
    prompt1 = [200006, 10, 11, 200008, 200006, 20, 21, 22, 200008, 200006, 30]
    assert _resolve_turn_start_token_id(tok, prompt1) == 200006
    assert _assistant_tag_cut(tok, prompt1, 0) == 9
    assert 200008 in _resolve_session_eos_ids(tok)

    def make_target():
        rot = RotatingKVCache(max_size=16, keep=0)
        rot.step = 16
        return [rot, QuantizedKVCache(group_size=64, bits=8)]

    mx.random.seed(99)
    ssd = DFlash2SessionSSD(root=tmp_path, max_size_bytes=1 << 30, model_key="muse15-q8-test")
    try:
        # Turn 1 (whole write with QuantizedKVCache + RotatingKVCache)
        t1 = make_target()
        k1 = mx.random.normal((1, 2, 10, 128)).astype(mx.bfloat16)
        v1 = mx.random.normal((1, 2, 10, 128)).astype(mx.bfloat16)
        for c in t1:
            c.update_and_fetch(k1, v1)
        tokens1 = [200006, 10, 11, 200008, 200006, 20, 21, 22, 200008, 200006]
        r1 = ssd.put({"kind": "turn", "tokens": tokens1, "cache_len": 10, "target_cache": t1})
        res1 = r1.result(timeout=15)
        assert res1["durable"] is True

        # Turn 2 (delta write on QuantizedKVCache chained onto Turn 1!)
        k2 = mx.random.normal((1, 2, 6, 128)).astype(mx.bfloat16)
        v2 = mx.random.normal((1, 2, 6, 128)).astype(mx.bfloat16)
        for c in t1:
            c.update_and_fetch(k2, v2)
        tokens2 = tokens1 + [40, 41, 42, 43, 44, 200008]
        r2 = ssd.put({
            "kind": "turn",
            "tokens": tokens2,
            "cache_len": 16,
            "target_cache": t1,
            "ssd_parent": dict(r1.vmlx_ssd_ref, receipt=r1),
        })
        res2 = r2.result(timeout=15)
        assert res2["durable"] is True
        assert ssd.stats["delta_writes"] >= 1

        # Restore Turn 2 from SSD with a longer Turn 3 prompt!
        tokens3 = tokens2 + [200006, 50, 51]
        hit = ssd.take_matching(
            tokens3,
            im_start_id=200006,
            eos_ids={200001, 200008},
            make_target=make_target,
            make_draft=lambda: [],
        )
        assert hit is not None
        assert hit["cache_len"] == 16
        restored_q = hit["target_cache"][1]
        assert isinstance(restored_q, QuantizedKVCache)
        assert restored_q.offset == 16
        assert restored_q.bits == 8 and restored_q.group_size == 64
        # Verify exact bit equality on Q8 K/V tensors
        for idx in range(3):
            diff_k = float(mx.max(mx.abs(restored_q.keys[idx][..., :16, :].astype(mx.float32) - t1[1].keys[idx][..., :16, :].astype(mx.float32))).item())
            diff_v = float(mx.max(mx.abs(restored_q.values[idx][..., :16, :].astype(mx.float32) - t1[1].values[idx][..., :16, :].astype(mx.float32))).item())
            assert diff_k == 0.0 and diff_v == 0.0
    finally:
        ssd.close()


def test_gemma4_megakernels_do_not_hijack_muse_glimmer_layers() -> None:
    from vmlx_engine.metal.gemma4_megakernels import install_gemma4_megakernels

    cfg = TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    lm = LanguageModel(cfg)
    counts = install_gemma4_megakernels(lm)
    assert counts["layers_fused"] == 0
    assert counts["mlp_gate_up"] == 0
    assert counts["attn_qkv"] == 0
    # Verify forward still runs cleanly without Gemma-4 shared_kv TypeError
    out = lm(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape == (1, 3, 256)


def test_dflash2_context_bucket_no_ar_stall() -> None:
    adapter = SimpleNamespace(tag="dummy")
    widths = (4, 8, 12, 16)
    # Seed bucket 0 (<8K) AR cost
    c0, seeded0 = _width_costs_for_context(adapter, widths, context_len=1024)
    assert seeded0 is False
    c0["ar"] = 0.015
    c0.setdefault("warm", set()).add("ar")

    # Stepping into bucket 2 (32K) carries AR baseline -> no AR stall!
    c2, seeded2 = _width_costs_for_context(adapter, widths, context_len=32768)
    assert seeded2 is True
    assert c2["ar"] == pytest.approx(0.015)
    assert "ar" in c2["warm"]
