# SPDX-License-Identifier: Apache-2.0
"""Parity and safety tests for cross-family Metal megakernels (M5 NAX + M1-M4 Metal 3)."""

from __future__ import annotations

import os
import pytest
import mlx.core as mx

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal GPU required"
)


class TestLfmShortConvFused:
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
    @pytest.mark.parametrize("hidden_size", [256, 258])
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.parametrize("shape_cfg", [(1, 1, True), (4, 1, True), (1, 8, True), (2, 70, False)])
    def test_bit_exact_parity(self, dtype, hidden_size, bias, shape_cfg):
        from mlx_lm.models.lfm2 import ModelArgs, ShortConv
        from vmlx_engine.metal.lfm_short_conv_fused import lfm_short_conv_fused

        B, T, has_state = shape_cfg
        K = 3
        args = ModelArgs(
            model_type="lfm2",
            vocab_size=64,
            hidden_size=hidden_size,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            norm_eps=1e-5,
            conv_bias=bias,
            conv_L_cache=K,
            block_dim=hidden_size,
            block_ff_dim=hidden_size,
            block_multiple_of=64,
            block_ffn_dim_multiplier=1.0,
            block_auto_adjust_ff_dim=False,
            full_attn_idxs=[],
        )
        sc = ShortConv(args, 0)
        sc.conv.weight = mx.random.normal(sc.conv.weight.shape).astype(dtype) * 0.2
        if bias:
            sc.conv.bias = mx.random.normal(sc.conv.bias.shape).astype(dtype) * 0.1
        bcx = mx.random.normal((B, T, 3 * hidden_size)).astype(dtype)
        st0 = mx.random.normal((B, K - 1, hidden_size)).astype(dtype) if has_state else None

        B_r, C_r, X_r = mx.split(bcx, 3, axis=-1)
        Bx_r = B_r * X_r
        st_r = mx.zeros((B, K - 1, hidden_size), dtype=dtype) if st0 is None else st0
        Bx_cat = mx.concatenate([st_r, Bx_r], axis=1)
        st_next_ref = Bx_cat[:, -(K - 1):, :]
        y_ref = C_r * sc.conv(Bx_cat)

        out = lfm_short_conv_fused(
            bcx, st0, sc.conv.weight, sc.conv.bias if bias else None, K
        )
        assert out is not None
        y_f, st_next_f = out
        mx.eval(y_ref, st_next_ref, y_f, st_next_f)
        assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_f.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(st_next_ref.astype(mx.float32) - st_next_f.astype(mx.float32))).item()) == 0.0
        assert not bool(mx.any(mx.isnan(y_f)).item())

    def test_short_conv_patch_matches_stock(self):
        from mlx_lm.models.cache import ArraysCache
        from mlx_lm.models.lfm2 import ModelArgs, ShortConv
        from vmlx_engine.metal.lfm_short_conv_fused import install_lfm_short_conv_patch

        install_lfm_short_conv_patch()
        D = 256
        args = ModelArgs(
            model_type="lfm2",
            vocab_size=64,
            hidden_size=D,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            norm_eps=1e-5,
            conv_bias=False,
            conv_L_cache=3,
            block_dim=D,
            block_ff_dim=D,
            block_multiple_of=64,
            block_ffn_dim_multiplier=1.0,
            block_auto_adjust_ff_dim=False,
            full_attn_idxs=[],
        )
        sc = ShortConv(args, 0)
        sc.set_dtype(mx.bfloat16)
        x_pre = mx.random.normal((1, 16, D)).astype(mx.bfloat16)
        x_dec = mx.random.normal((1, 1, D)).astype(mx.bfloat16)

        os.environ["VMLX_LFM_FUSED_SHORT_CONV"] = "0"
        c0 = ArraysCache(1)
        y0_p = sc(x_pre, cache=c0)
        y0_d = sc(x_dec, cache=c0)
        mx.eval(y0_p, y0_d, c0[0])

        os.environ["VMLX_LFM_FUSED_SHORT_CONV"] = "1"
        c1 = ArraysCache(1)
        y1_p = sc(x_pre, cache=c1)
        y1_d = sc(x_dec, cache=c1)
        mx.eval(y1_p, y1_d, c1[0])

        assert float(mx.max(mx.abs(y0_p.astype(mx.float32) - y1_p.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(y0_d.astype(mx.float32) - y1_d.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(c0[0].astype(mx.float32) - c1[0].astype(mx.float32))).item()) == 0.0


class TestRicursiveMegakernels:
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
    @pytest.mark.parametrize("S", [1, 8, 256])
    def test_sandwich_norm_parity(self, dtype, S):
        from vmlx_engine.metal.ricursive_megakernels import ricursive_sandwich_norm

        D = 1024
        eps = 1e-6
        x = mx.random.normal((1, S, D)).astype(dtype)
        a = mx.random.normal((1, S, D)).astype(dtype)
        pw = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)
        qw = (mx.ones((D,)) + mx.random.normal((D,)) * 0.1).astype(dtype)

        a32 = a.astype(mx.float32)
        na32 = (a32 * mx.rsqrt(mx.mean(a32 * a32, axis=-1, keepdims=True) + eps) * pw.astype(mx.float32)).astype(dtype)
        h32 = (x.astype(mx.float32) + na32.astype(mx.float32)).astype(dtype)
        h32f = h32.astype(mx.float32)
        m32 = (h32f * mx.rsqrt(mx.mean(h32f * h32f, axis=-1, keepdims=True) + eps) * qw.astype(mx.float32)).astype(dtype)

        res = ricursive_sandwich_norm(x, a, pw, qw, eps)
        assert res is not None
        h_f, m_f = res
        mx.eval(h32, m32, h_f, m_f)

        tol = 2e-2 if dtype == mx.bfloat16 else (5e-3 if dtype == mx.float16 else 1e-5)
        assert float(mx.max(mx.abs(h32.astype(mx.float32) - h_f.astype(mx.float32))).item()) <= tol
        assert float(mx.max(mx.abs(m32.astype(mx.float32) - m_f.astype(mx.float32))).item()) <= tol
        assert not bool(mx.any(mx.isnan(h_f)).item())
        assert not bool(mx.any(mx.isnan(m_f)).item())


class TestLing3KDABatchedDecode:
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    @pytest.mark.parametrize("B", [1, 2, 4])
    def test_batched_decode_exact_vs_solo(self, dtype, B):
        from vmlx_engine.metal.ling3_kda_fused_decode import ling3_kda_fused_decode

        H, K, W = 8, 128, 4
        C = H * K
        q = mx.random.normal((B, 1, C)).astype(dtype)
        k = mx.random.normal((B, 1, C)).astype(dtype)
        v = mx.random.normal((B, 1, C)).astype(dtype)
        cq = mx.random.normal((B, W - 1, C)).astype(dtype)
        ck = mx.random.normal((B, W - 1, C)).astype(dtype)
        cv = mx.random.normal((B, W - 1, C)).astype(dtype)
        wq = mx.random.normal((C, W)).astype(dtype) * 0.2
        wk = mx.random.normal((C, W)).astype(dtype) * 0.2
        wv = mx.random.normal((C, W)).astype(dtype) * 0.2
        f_raw = mx.random.normal((B, 1, C)).astype(dtype)
        dt_bias = mx.random.normal((C,)).astype(mx.float32) * 0.1
        A_log = mx.random.normal((H,)).astype(mx.float32) * 0.1
        b_raw = mx.random.normal((B, 1, H)).astype(dtype)
        gate_raw = mx.random.normal((B, 1, C)).astype(dtype)
        o_norm = (mx.ones((K,)) + mx.random.normal((K,)) * 0.1).astype(dtype)
        state = mx.random.normal((B, H, K, K)).astype(mx.float32) * 0.1

        out_b = ling3_kda_fused_decode(
            q, k, v, cq, ck, cv, wq, wk, wv, f_raw, dt_bias, A_log, b_raw, gate_raw, o_norm, state,
            heads=H, key_dim=K, lower_bound=-5.0, rms_eps=1e-6,
        )
        assert out_b is not None
        g_b, s_b, cq_b, ck_b, cv_b = out_b

        solos = [
            ling3_kda_fused_decode(
                q[i:i + 1], k[i:i + 1], v[i:i + 1], cq[i:i + 1], ck[i:i + 1], cv[i:i + 1],
                wq, wk, wv, f_raw[i:i + 1], dt_bias, A_log, b_raw[i:i + 1], gate_raw[i:i + 1],
                o_norm, state[i:i + 1], heads=H, key_dim=K, lower_bound=-5.0, rms_eps=1e-6,
            )
            for i in range(B)
        ]
        g_ref = mx.concatenate([s[0] for s in solos], axis=0)
        s_ref = mx.concatenate([s[1] for s in solos], axis=0)
        cq_ref = mx.concatenate([s[2] for s in solos], axis=0)
        mx.eval(g_b, s_b, cq_b, g_ref, s_ref, cq_ref)
        assert float(mx.max(mx.abs(g_b.astype(mx.float32) - g_ref.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(s_b - s_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(cq_b.astype(mx.float32) - cq_ref.astype(mx.float32))).item()) == 0.0


class TestDSV41PrefillKernels:
    def test_mhc_mix_post_and_router_parity(self):
        from vmlx_engine.metal.dsv41_mhc_prefill import (
            dsv41_mhc_mix_norm_prefill,
            dsv41_mhc_post_mix_norm_prefill,
            dsv41_mhc_post_prefill,
            dsv41_route_topk_prefill,
        )

        # 1. Fused prefill router parity vs FP32 exact reference
        S, E, K = 256, 384, 6
        logits = mx.random.normal((S, E)).astype(mx.float32) * 2.0
        bias = mx.random.normal((E,)).astype(mx.float32) * 0.2
        route_scale = 2.5

        scores_ref = mx.sqrt(mx.logaddexp(mx.array(0.0, mx.float32), logits))
        adj_ref = scores_ref + bias
        idx_ref = mx.argpartition(-adj_ref, K - 1, axis=-1)[:, :K]
        w_raw = mx.take_along_axis(scores_ref, idx_ref, axis=-1)
        w_ref = (w_raw / (mx.sum(w_raw, axis=-1, keepdims=True) + 1e-20)) * route_scale

        routed = dsv41_route_topk_prefill(logits, bias, K, route_scale, True)
        assert routed is not None
        idx_f, w_f = routed
        mx.eval(idx_ref, w_ref, idx_f, w_f)

        idx_r_np = idx_ref.tolist()
        idx_f_np = idx_f.tolist()
        w_r_np = w_ref.tolist()
        w_f_np = w_f.tolist()
        for r in range(S):
            assert set(idx_r_np[r]) == set(idx_f_np[r]), f"row {r} top-k mismatch"
            mr = dict(zip(idx_r_np[r], w_r_np[r]))
            mf = dict(zip(idx_f_np[r], w_f_np[r]))
            for e_id in mr:
                assert abs(mr[e_id] - mf[e_id]) < 1e-4

        # 2. mHC mix_norm + post_mix_norm + post sanity & zero NaN (D % 1024 == 0)
        D = 1024
        x = mx.random.normal((1, 32, 4, D)).astype(mx.bfloat16)
        pre_mix = mx.ones((1, 32, 4), dtype=mx.float32) * 0.25
        hc_fn = mx.random.normal((24, 4 * D)).astype(mx.bfloat16) * 0.02
        hc_scale = mx.ones((3,), dtype=mx.float32) * 0.1
        hc_base = mx.zeros((24,), dtype=mx.float32)
        nw = mx.ones((D,), dtype=mx.bfloat16)

        st1 = dsv41_mhc_mix_norm_prefill(x, pre_mix, hc_fn, hc_scale, hc_base, nw, 1e-6, 1e-6, 1e-6, 20)
        assert st1 is not None
        a_pre, a_post, a_comb, xin_a = st1
        st2 = dsv41_mhc_post_mix_norm_prefill(xin_a, x, a_post, a_comb, a_pre, hc_fn, hc_scale, hc_base, nw, 1e-6, 1e-6, 1e-6, 20)
        assert st2 is not None
        x_mid, f_pre, f_post, f_comb, xin_f = st2
        x_out = dsv41_mhc_post_prefill(xin_f, x_mid, f_post, f_comb)
        assert x_out is not None
        mx.eval(x_out)
        assert x_out.shape == x.shape
        assert not bool(mx.any(mx.isnan(x_out)).item())
