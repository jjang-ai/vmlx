"""Regression & bit-exactness tests for Wave B P0 cache fixes and Qwen4/3.5 megakernels."""

from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn
import pytest

from vmlx_engine.cache.fp8_kv_cache import (
    BatchFp8KVCache,
    BatchRotatingFp8KVCache,
    Fp8KVCache,
    RotatingFp8KVCache,
)
from vmlx_engine.metal.bailing_router import bailing_group_topk_router
from vmlx_engine.metal.fp8_kv_attention import fp8_scaled_dot_product_attention
from vmlx_engine.metal.qwen4_moe_epilogue import (
    moe_router_topk,
    shared_gate_dot_add_fused,
)
from vmlx_engine.metal.qwen4_qsa_packed_verify import (
    sparse_packed_qsa_attention,
    sparse_packed_qsa_supported,
)
from vmlx_engine.models.minimax_m3.cache import MiniMaxM3SparseCache
from vmlx_engine.models.qwen4_exp.language import (
    LanguageModel as Qwen4LanguageModel,
    _PLE_PREFETCH_MAX_TOKENS,
    _QSAPooledFrontier,
)


class TestWaveBP0Fixes:
    def test_rotating_fp8_ring_buffer_matches_temporal_attention_and_state(self):
        mx.random.seed(7)
        max_size = 16
        cache = RotatingFp8KVCache(max_size=max_size)
        all_k, all_v = [], []
        for step in range(40):
            k = mx.random.normal((1, 2, 1, 64), dtype=mx.float16)
            v = mx.random.normal((1, 2, 1, 64), dtype=mx.float16)
            all_k.append(k)
            all_v.append(v)
            k_view, v_view = cache.update_and_fetch(k, v)
            if step in (15, 25, 39):
                q = mx.random.normal((1, 4, 1, 64), dtype=mx.float16)
                out_ring = fp8_scaled_dot_product_attention(
                    q, k_view[0], k_view[1], v_view[0], v_view[1],
                    scale=64 ** -0.5, window_size=max_size,
                )
                # Compare against fresh temporal cache fed the last max_size tokens
                ref = RotatingFp8KVCache(max_size=max_size)
                k_win = mx.concatenate(all_k[-max_size:], axis=2)
                v_win = mx.concatenate(all_v[-max_size:], axis=2)
                rk, rv = ref.update_and_fetch(k_win, v_win)
                out_ref = fp8_scaled_dot_product_attention(
                    q, rk[0], rk[1], rv[0], rv[1],
                    scale=64 ** -0.5, window_size=max_size,
                )
                diff = float(mx.max(mx.abs(out_ring.astype(mx.float32) - out_ref.astype(mx.float32))).item())
                assert diff < 1e-2

        # State export must restore exact temporal order
        state = cache.state
        assert len(state) == 4
        assert state[0].shape == (1, 2, max_size, 64)
        assert cache.offset == 40
        assert cache.stored_len == max_size

    def test_batch_rotating_fp8_merge_update_extract(self):
        mx.random.seed(11)
        c1 = RotatingFp8KVCache(max_size=8)
        c2 = RotatingFp8KVCache(max_size=8)
        c1.update_and_fetch(mx.random.normal((1, 2, 4, 64), dtype=mx.float16), mx.random.normal((1, 2, 4, 64), dtype=mx.float16))
        c2.update_and_fetch(mx.random.normal((1, 2, 6, 64), dtype=mx.float16), mx.random.normal((1, 2, 6, 64), dtype=mx.float16))
        bc = BatchRotatingFp8KVCache.merge([c1, c2])
        assert bc.max_size == 8
        for _ in range(5):
            bc.update_and_fetch(
                mx.random.normal((2, 2, 1, 64), dtype=mx.float16),
                mx.random.normal((2, 2, 1, 64), dtype=mx.float16),
            )
        assert bc.size() == 8
        ex0 = bc.extract(0)
        assert isinstance(ex0, RotatingFp8KVCache)
        assert ex0.stored_len <= 8
        assert ex0.max_size == 8

    def test_bailing_router_pso_key_respects_routed_scaling_factor(self):
        mx.random.seed(13)
        logits = mx.random.normal((2, 256), dtype=mx.float32)
        bias = mx.random.normal((256,), dtype=mx.float32) * 0.1
        idx1, w1 = bailing_group_topk_router(
            logits, bias, num_experts=256, n_group=8, topk_group=4, top_k=8,
            norm_topk_prob=True, routed_scaling_factor=1.0, out_dtype=mx.float32,
        )
        idx2, w2 = bailing_group_topk_router(
            logits, bias, num_experts=256, n_group=8, topk_group=4, top_k=8,
            norm_topk_prob=True, routed_scaling_factor=2.5, out_dtype=mx.float32,
        )
        mx.eval(idx1, w1, idx2, w2)
        assert mx.array_equal(idx1, idx2)
        ratio = float(mx.max(mx.abs(w2.astype(mx.float32) - w1.astype(mx.float32) * 2.5)).item())
        assert ratio < 1e-4

    def test_jangt_pack_rows1_large_kin_no_tg_overflow(self):
        from vmlx_engine.jangt.fast_decode import pack_rows, pack_rows1

        mx.random.seed(17)
        for kin in (4096, 8192):
            x = mx.random.normal((2, kin), dtype=mx.bfloat16)
            s = mx.where(mx.random.uniform(shape=(1, kin)) > 0.5, 1.0, -1.0).astype(mx.float32)
            xq1, xinv1, st1 = pack_rows1(x, s)
            xq0, xinv0, st0 = pack_rows(x, s)
            mx.eval(xq1, xinv1, st1, xq0, xinv0, st0)
            assert mx.array_equal(xq1, xq0)
            assert mx.array_equal(xinv1, xinv0)
            assert float(mx.max(mx.abs(st1 - st0)).item()) < 1e-3


class TestWaveBQwen4AndQwen35Megakernels:
    def test_qwen35_moe_shared_gate_and_router_prefill_rows(self):
        mx.random.seed(19)
        rows, hidden, num_experts, top_k = 512, 128, 64, 8
        x = mx.random.normal((1, rows, hidden), dtype=mx.bfloat16)
        gate_w = mx.random.normal((1, hidden), dtype=mx.bfloat16) * 0.1
        y = mx.random.normal((1, rows, hidden), dtype=mx.bfloat16)
        shared_y = mx.random.normal((1, rows, hidden), dtype=mx.bfloat16)

        fused = shared_gate_dot_add_fused(x, gate_w, y, shared_y)
        assert fused is not None
        ref = y + mx.sigmoid(x @ gate_w.T) * shared_y
        diff = float(mx.max(mx.abs(fused.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 0.05  # bf16 1-ULP tolerance around magnitude ~4.0

        logits = mx.random.normal((1, rows, num_experts), dtype=mx.bfloat16)
        routed = moe_router_topk(logits, top_k=top_k, norm_topk_prob=True)
        assert routed is not None
        inds, scores = routed[0], routed[1]
        assert inds.shape == (1, rows, top_k)
        assert scores.shape == (1, rows, top_k)
        # Sum of normalized top-k probabilities must be ~1.0 per row
        sums = mx.sum(scores.astype(mx.float32), axis=-1)
        assert float(mx.max(mx.abs(sums - 1.0)).item()) < 1e-2

    def test_qwen4_prefill_last_logits_flag_and_ple_limits(self):
        assert getattr(Qwen4LanguageModel.__call__, "_vmlx_prefill_last_logits_only", False) is True
        assert _PLE_PREFETCH_MAX_TOKENS >= 32768

    def test_qsa_pooled_frontier_geometric_append_and_truncate(self):
        mx.random.seed(23)
        f = _QSAPooledFrontier(ratio=4, batch=1)
        chunks = [mx.random.normal((1, n, 32), dtype=mx.float32) for n in (10, 25, 80, 15)]
        total = 0
        for ch in chunks:
            total += int(ch.shape[1])
            out = f.append(ch, total, max_bytes=1024 * 1024 * 64)
        ref = mx.concatenate(chunks, axis=1)
        assert out.shape == ref.shape
        assert float(mx.max(mx.abs(out - ref)).item()) == 0.0
        f.truncate_to_tokens(40)  # 10 blocks
        assert f.blocks == 10
        assert float(mx.max(mx.abs(f.pooled[:, :10, :] - chunks[0])).item()) == 0.0

    def test_minimax_m3_sparse_cache_geometric_growth(self):
        c = MiniMaxM3SparseCache()
        # Below step: grows by step (256)
        assert c._grow_rows("_reserve_until", 0, 1, 256) == 256
        # At prev=2048: geometric growth doubles instead of linear 256
        assert c._grow_rows("_reserve_until", 2048, 1, 256) == 2048
        # Above 16384: capped at 16384
        assert c._grow_rows("_reserve_until", 32768, 1, 256) == 16384

    def test_sparse_packed_qsa_tree_mask_and_batched_match_dense_reference(self):
        mx.random.seed(29)
        H_q, H_kv, D, K_BLK = 8, 1, 256, 4
        offset = 20  # 5 complete blocks [0..19], tree adds 6 nodes at [20..25]
        S = 6
        T = offset + S
        q = mx.random.normal((1, H_q, S, D), dtype=mx.float16) * 0.2
        k = mx.random.normal((1, H_kv, T, D), dtype=mx.float16) * 0.2
        v = mx.random.normal((1, H_kv, T, D), dtype=mx.float16) * 0.2
        # Build a branching tree: 0 -> 1 -> 2, 0 -> 3 -> 4, 1 -> 5
        parents = [-1, 0, 1, 0, 3, 1]
        tree_allow = [[False] * S for _ in range(S)]
        for i in range(S):
            cur = i
            while cur >= 0:
                tree_allow[i][cur] = True
                cur = parents[cur]
        # Full [1, 1, S, T] additive tree mask: all prefix [0..offset-1] allowed, tree [offset..T-1] per ancestry
        mask_rows = []
        for i in range(S):
            row = [0.0] * offset + [0.0 if tree_allow[i][j] else float("-inf") for j in range(S)]
            mask_rows.append(row)
        tree_mask = mx.array(mask_rows, dtype=mx.float16)[None, None]

        # Selected blocks: choose blocks [0, 2, 3, 4] for all rows (all valid < 5)
        selected = mx.broadcast_to(mx.array([[0, 2, 3, 4]], dtype=mx.int32), (S, K_BLK))
        valid = mx.ones((S, K_BLK), dtype=mx.bool_)

        assert sparse_packed_qsa_supported(q, k, v, ratio=4, block_topk=K_BLK, tree_mask=tree_mask)
        out_fast = sparse_packed_qsa_attention(
            q, k, v, selected, valid, offset=offset, scale=D ** -0.5, tree_mask=tree_mask
        )

        # Build exact dense reference mask matching selected blocks + tree tail
        dense_allow = []
        for i in range(S):
            allowed = [False] * T
            for blk in (0, 2, 3, 4):
                for off in range(4):
                    allowed[blk * 4 + off] = True
            for j in range(S):
                if tree_allow[i][j]:
                    allowed[offset + j] = True
            dense_allow.append([0.0 if a else float("-inf") for a in allowed])
        dense_mask = mx.array(dense_allow, dtype=mx.float16)[None, None]
        out_ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=dense_mask)
        diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert diff < 5e-3

        # Batched B=2 causal decode (no tree_mask)
        B = 2
        qb = mx.random.normal((B, H_q, 2, D), dtype=mx.float16) * 0.2
        kb = mx.random.normal((B, H_kv, 22, D), dtype=mx.float16) * 0.2
        vb = mx.random.normal((B, H_kv, 22, D), dtype=mx.float16) * 0.2
        sel_b = mx.broadcast_to(mx.array([[[0, 1, 3, 4]]], dtype=mx.int32), (B, 2, K_BLK))
        val_b = mx.ones((B, 2, K_BLK), dtype=mx.bool_)
        assert sparse_packed_qsa_supported(qb, kb, vb, ratio=4, block_topk=K_BLK)
        out_b = sparse_packed_qsa_attention(
            qb, kb, vb, sel_b, val_b, offset=20, scale=D ** -0.5
        )
        assert out_b.shape == (B, H_q, 2, D)
        for bi in range(B):
            out_single = sparse_packed_qsa_attention(
                qb[bi : bi + 1], kb[bi : bi + 1], vb[bi : bi + 1],
                sel_b[bi], val_b[bi], offset=20, scale=D ** -0.5,
            )
            bdiff = float(mx.max(mx.abs(out_b[bi : bi + 1].astype(mx.float32) - out_single.astype(mx.float32))).item())
            assert bdiff == 0.0

    def test_qwen4_exp_stripped_vision_routes_to_mllm_ple_loader(self, tmp_path):
        import json
        from vmlx_engine.api.utils import _IS_MLLM_CACHE, is_mllm_model

        _IS_MLLM_CACHE.clear()
        cfg = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "language_model_only": False,
        }
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.language_model.embed_tokens.weight": "model-00001.safetensors"}})
        )
        assert is_mllm_model(str(tmp_path)) is True

