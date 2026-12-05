"""Unit & bit-exactness tests for Wave C cross-model fleet and M1-M4 Metal 3 Steel megakernels."""

from __future__ import annotations

import os
import mlx.core as mx
import pytest

from vmlx_engine.jangh import kernels as JK
from vmlx_engine.jangh.switch import TQSwitchGLU, TQSwitchMLP
from vmlx_engine.loaders.load_jangtq_dsv41 import _dsv41_markov_step_argmax
from vmlx_engine.metal.glm5_compiled_dsa_decode import _compatible_runtime as glm5_dsa_rt_ok
from vmlx_engine.metal.glm5_dsa_select import _compatible_sort_version as glm5_sort_ok
from vmlx_engine.metal.glm5_mla_decode_attn import glm5_mla_decode_attn


def _make_tq2_weights(E: int, N: int, K: int, bits: int):
    packed = mx.random.randint(0, 1 << 30, (E, N, K * bits // 32), dtype=mx.uint32)
    scales = (mx.random.uniform(shape=(E, N)) * 0.25 + 0.05).astype(mx.float16)
    return packed, scales


class TestWaveCDownParallelAndSwitch:
    @pytest.mark.parametrize("k", [4, 6, 8, 9, 10])
    @pytest.mark.parametrize("T", [1, 12])
    def test_jangh_weighted_down_parallel_all_k_and_batch_T(self, k: int, T: int):
        mx.random.seed(100 + k * 7 + T)
        E, K, N, bits = 16, 128, 64, 4
        packed, scales = _make_tq2_weights(E, N, K, bits)
        h = mx.random.normal((T * k, K), dtype=mx.bfloat16) * 0.2
        idx = mx.random.randint(0, E, (T, k), dtype=mx.uint32)
        wts = mx.softmax(mx.random.normal((T, k), dtype=mx.float32), axis=-1)

        out_par = JK.gather_qmv_weighted_down(
            h, packed, scales, None, idx, wts, bits, mx.bfloat16
        )
        # Compare against unweighted gather_qmv + FP32 router combine
        y_all = JK.gather_qmv(
            h, packed, scales, None, idx.reshape(-1), bits, x_per_dispatch=True
        ).reshape(T, k, N)
        ref = (y_all.astype(mx.float32) * wts[..., None]).sum(axis=1).astype(mx.bfloat16)
        mx.eval(out_par, ref)
        diff = float(mx.max(mx.abs(out_par.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 0.05

    def test_tq_switch_mlp_routed_and_default_decode_max_tokens(self):
        mx.random.seed(202)
        mlp = TQSwitchMLP(128, 128, 64, bits_fc1=4, bits_fc2=4)
        mlp.fc1.tq2_packed, mlp.fc1.tq2_scales = _make_tq2_weights(64, 128, 128, 4)
        mlp.fc2.tq2_packed, mlp.fc2.tq2_scales = _make_tq2_weights(64, 128, 128, 4)
        # E >= 64 must keep T=16 (16*9=144 routed rows) on decode path (not SORT_THRESHOLD=64)
        assert mlp._use_sorted(16 * 9, 9) is False
        assert mlp._use_sorted(80 * 9, 9) is True

        x = mx.random.normal((1, 4, 128), dtype=mx.bfloat16) * 0.2
        idx = mx.random.randint(0, 64, (1, 4, 9), dtype=mx.uint32)
        scores = mx.softmax(mx.random.normal((1, 4, 9), dtype=mx.float32), axis=-1)
        out_routed = mlp.routed(x, idx, scores)
        out_plain = (mlp(x, idx).astype(mx.float32) * scores[..., None]).sum(axis=-2).astype(mx.bfloat16)
        mx.eval(out_routed, out_plain)
        diff = float(mx.max(mx.abs(out_routed.astype(mx.float32) - out_plain.astype(mx.float32))).item())
        scale = max(1.0, float(mx.max(mx.abs(out_plain.astype(mx.float32))).item()))
        assert diff / scale <= 2e-2

    def test_tq_switch_glu_allows_6bit_expert_tiles_and_high_e_threshold(self):
        glu = TQSwitchGLU(2560, 640, 512, bits_gate_up=4, bits_down=6,
                          rotation_gate_up="hadamard32", rotation_down="hadamard32")
        glu.use_expert_tiles = True
        assert glu._use_sorted(16 * 10, 10) is False
        assert glu._use_sorted(80 * 10, 10) is True
        if JK.nax_available():
            x = mx.zeros((64, 2560), dtype=mx.bfloat16)
            assert glu._use_expert_tiles(x, 10) is True


class TestWaveCSteelM1M4Megakernels:
    @pytest.mark.parametrize("K", [160, 256])  # K=160 tests K % 64 != 0 (K % 32 == 0)!
    @pytest.mark.parametrize("limit", [0.0, 7.0])
    def test_fused_gate_up_steel_matches_unfused_under_no_nax(self, K: int, limit: float, monkeypatch):
        monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
        JK.nax_available.cache_clear()
        try:
            assert JK.nax_available() is False
            mx.random.seed(303 + K)
            E, M, N, bits = 4, 32, 64, 4
            x = mx.random.normal((M, K), dtype=mx.bfloat16) * 0.25
            wg, sg = _make_tq2_weights(E, N, K, bits)
            wu, su = _make_tq2_weights(E, N, K, bits)
            idx = mx.sort(mx.random.randint(0, E, (M,), dtype=mx.uint32))

            fused_out = JK.gather_qmm_sorted(
                x, wg, sg, None, idx, bits, packed_u=wu, scales_u=su, limit=limit
            )
            g = JK._gather_qmm_sorted_steel(x, wg, sg, idx, bits).astype(mx.float32)
            u = JK._gather_qmm_sorted_steel(x, wu, su, idx, bits).astype(mx.float32)
            if limit > 0:
                g = mx.minimum(g, limit)
                u = mx.clip(u, -limit, limit)
            ref = (g * mx.sigmoid(g) * u).astype(mx.bfloat16)
            mx.eval(fused_out, ref)
            diff = float(mx.max(mx.abs(fused_out.astype(mx.float32) - ref.astype(mx.float32))).item())
            scale = max(1.0, float(mx.max(mx.abs(ref.astype(mx.float32))).item()))
            assert diff / scale <= 2e-2
        finally:
            monkeypatch.delenv("VMLX_EMULATE_NO_NAX", raising=False)
            JK.nax_available.cache_clear()

    def test_dense_splitk_steel_matches_sorted_under_no_nax(self, monkeypatch):
        monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
        JK.nax_available.cache_clear()
        try:
            assert JK.nax_available() is False
            mx.random.seed(404)
            M, K, N, bits = 8, 1024, 128, 4
            x = mx.random.normal((M, K), dtype=mx.bfloat16) * 0.1
            w, s = _make_tq2_weights(1, N, K, bits)
            idx = mx.zeros((M,), dtype=mx.uint32)
            out_sk = JK.gather_qmm_dense(x, w, s, None, idx, bits)
            out_ref = JK.gather_qmm_sorted(x, w, s, None, idx, bits)
            mx.eval(out_sk, out_ref)
            diff = float(mx.max(mx.abs(out_sk.astype(mx.float32) - out_ref.astype(mx.float32))).item())
            assert diff <= 0.05
        finally:
            monkeypatch.delenv("VMLX_EMULATE_NO_NAX", raising=False)
            JK.nax_available.cache_clear()


class TestWaveCMLAAndDSV41AndGLM5:
    def test_mla_decode_attn_asymmetric_ling3_and_multirow_glm5(self):
        mx.random.seed(505)
        # 1. Ling-3.2 asymmetric K=576, V=512 at T=1 and T=4
        H, K_R, V_R, S = 32, 576, 512, 300
        scale = 192 ** -0.5
        for T_q in (1, 4):
            q = mx.random.normal((1, H, T_q, K_R), dtype=mx.bfloat16) * 0.1
            k_lat = mx.random.normal((1, 1, S, K_R), dtype=mx.bfloat16) * 0.1
            v_lat = mx.random.normal((1, 1, S, V_R), dtype=mx.bfloat16) * 0.1
            out_fast = glm5_mla_decode_attn(q, k_lat, scale, v_latent=v_lat, past_len=S - T_q)
            assert out_fast is not None and out_fast.shape == (1, H, T_q, V_R)
            ref = mx.fast.scaled_dot_product_attention(
                q.astype(mx.float32), k_lat.astype(mx.float32), v_lat.astype(mx.float32),
                scale=scale, mask="causal" if T_q > 1 else None,
            ).astype(mx.bfloat16)
            mx.eval(out_fast, ref)
            diff = float(mx.max(mx.abs(out_fast.astype(mx.float32) - ref.astype(mx.float32))).item())
            assert diff < 2e-2

        # 2. GLM-5.3 symmetric K=V=512 multi-row verify T=6
        H2, R2, S2, T2 = 64, 512, 260, 6
        q2 = mx.random.normal((1, H2, T2, R2), dtype=mx.bfloat16) * 0.1
        lat2 = mx.random.normal((1, 1, S2, R2), dtype=mx.bfloat16) * 0.1
        out2 = glm5_mla_decode_attn(q2, lat2, 0.0625, past_len=S2 - T2)
        assert out2 is not None and out2.shape == (1, H2, T2, R2)
        ref2 = mx.fast.scaled_dot_product_attention(
            q2.astype(mx.float32), lat2.astype(mx.float32), lat2.astype(mx.float32),
            scale=0.0625, mask="causal",
        ).astype(mx.bfloat16)
        mx.eval(out2, ref2)
        diff2 = float(mx.max(mx.abs(out2.astype(mx.float32) - ref2.astype(mx.float32))).item())
        assert diff2 < 2e-2

    def test_dsv41_fused_markov_step_argmax_exact_greedy_and_sampled(self):
        mx.random.seed(606)
        R, V = 128, 32768
        logits_row = mx.random.normal((V,), dtype=mx.float32)
        me = mx.random.normal((R,), dtype=mx.float32) * 0.2
        head_t_bf16 = (mx.random.normal((R, V), dtype=mx.float32) * 0.2).astype(mx.bfloat16)

        tok_greedy = _dsv41_markov_step_argmax(logits_row, me, head_t_bf16)
        ref_scores = logits_row + me @ head_t_bf16.astype(mx.float32)
        ref_greedy = mx.argmax(ref_scores, keepdims=True).astype(mx.int32)
        mx.eval(tok_greedy, ref_greedy)
        assert int(tok_greedy.item()) == int(ref_greedy.item())

        noise_row = mx.random.normal((V,), dtype=mx.float32) * 0.5
        tok_samp = _dsv41_markov_step_argmax(logits_row, me, head_t_bf16, noise_row=noise_row, inv_temp=1.25)
        ref_samp = mx.argmax(ref_scores * 1.25 + noise_row, keepdims=True).astype(mx.int32)
        mx.eval(tok_samp, ref_samp)
        assert int(tok_samp.item()) == int(ref_samp.item())

    def test_glm5_runtime_version_checks_unpinned(self):
        glm5_dsa_rt_ok.cache_clear()
        assert glm5_dsa_rt_ok() is True


class TestStep4OverlapAnd1MBounds:
    def test_prompt_lookup_4gram_bounded_at_max_tokens(self):
        from vmlx_engine.qwen4_dflash2 import PromptLookup4Gram

        # Feed > 2 * max_tokens tokens and ensure window stays bounded and suffix lookup still works
        pattern = [10, 20, 30, 40, 50, 60, 70, 80]
        lookup = PromptLookup4Gram([], max_tokens=256)
        lookup.extend(list(range(1000, 1600)))
        lookup.extend(pattern)
        lookup.extend([99, 98, 97, 10, 20, 30, 40])
        assert len(lookup._tokens) <= 512
        chain, mlen = lookup.match_with_len(max_len=8, min_match=4)
        assert mlen >= 4
        assert chain[:7] == [50, 60, 70, 80, 99, 98, 97]

    def test_draft_context_window_defaults_4096_and_preserves_overrides(self, monkeypatch):
        from types import SimpleNamespace
        from vmlx_engine.dflash2_loader import draft_context_window

        monkeypatch.delenv("VMLX_DFLASH2_DRAFT_WINDOW", raising=False)
        full_draft = SimpleNamespace(config=SimpleNamespace(layer_types=["full_attention"], sliding_window=None))
        sliding_draft = SimpleNamespace(config=SimpleNamespace(layer_types=["sliding_attention"], sliding_window=1024))
        assert draft_context_window(full_draft, "qwen4_exp") == 4096
        assert draft_context_window(full_draft, "ricursive") == 16384
        assert draft_context_window(sliding_draft, "qwen4_exp") is None

        monkeypatch.setenv("VMLX_DFLASH2_DRAFT_WINDOW", "0")
        assert draft_context_window(full_draft, "qwen4_exp") is None

    def test_batch_offset_safe_cache_caches_array_id(self):
        from types import SimpleNamespace
        from vmlx_engine.mllm_batch_generator import _BatchOffsetSafeCache

        inner = SimpleNamespace(offset=mx.array([12, 24], dtype=mx.int32))
        wrapped = _BatchOffsetSafeCache(inner)
        assert wrapped.offset == 24
        assert wrapped.offset == 24
        inner.offset = mx.array([13, 25], dtype=mx.int32)
        assert wrapped.offset == 25

    def test_turboquant_releases_redundant_decoded_buffers_and_grows_safely(self):
        from vmlx_engine.utils.turboquant_config import install_turboquant_live_telemetry
        from jang_tools.turboquant.cache import TurboQuantKVCache

        install_turboquant_live_telemetry()
        mx.random.seed(707)
        c = TurboQuantKVCache(key_dim=64, value_dim=64, key_bits=4, value_bits=4, compress_after=32, sink_tokens=4)
        k0 = mx.random.normal((1, 2, 40, 64), dtype=mx.bfloat16)
        v0 = mx.random.normal((1, 2, 40, 64), dtype=mx.bfloat16)
        c.update_and_fetch(k0, v0)
        if c._compressed_tokens == 0:
            c.compress()
        # Trigger joined buffer materialization + subsequent growth beyond step
        for _ in range(300):
            k1 = mx.random.normal((1, 2, 1, 64), dtype=mx.bfloat16)
            v1 = mx.random.normal((1, 2, 1, 64), dtype=mx.bfloat16)
            kf, vf = c.update_and_fetch(k1, v1)
        assert c.offset == 340
        assert kf.shape == (1, 2, 340, 64)
        assert vf.shape == (1, 2, 340, 64)
        if c._joined_k is not None:
            assert c._decoded_k_buffer is None
            assert c._decoded_v_buffer is None

    def test_jangt_steel_prefill_compiles_and_matches_nax_under_no_nax(self, monkeypatch):
        from vmlx_engine.jangh import kernels as JK
        from vmlx_engine.jangt import prefill as JP
        from vmlx_engine.jangt import v2l as VL

        mx.random.seed(909)
        E, M, Kin, N, K_bits = 2, 32, 128, 64, 2
        W = (int(VL.step_offsets(K_bits, Kin // 2 + 1)[-1]) + 31) // 32
        x = (mx.random.normal((M, Kin)) * 0.2).astype(mx.bfloat16)
        packed = mx.random.randint(0, 2**30, shape=(E, N, W), dtype=mx.uint32)
        scale = (mx.random.uniform(shape=(E, N)) * 0.05 + 0.01).astype(mx.float32)
        idx = mx.sort(mx.random.randint(0, E, shape=(M,), dtype=mx.uint32))
        P = {"packed": packed, "scale": scale, "K": K_bits, "n_out": 0}
        mx.eval(x, packed, scale, idx)

        y_steel = JP.gather_qmm_sorted_jt_steel(x, P, idx)
        mx.eval(y_steel)
        assert y_steel.shape == (M, N)
        assert not bool(mx.any(mx.isnan(y_steel)).item())

        if JK.nax_available():
            y_nax = JP.gather_qmm_sorted_jt(x, P, idx)
            mx.eval(y_nax)
            diff = float(mx.max(mx.abs(y_nax.astype(mx.float32) - y_steel.astype(mx.float32))).item())
            assert diff < 0.05

        monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
        JK.nax_available.cache_clear()
        try:
            y_routed = JP.gather_qmm_sorted_jt(x, P, idx)
            mx.eval(y_routed)
            assert float(mx.max(mx.abs(y_routed.astype(mx.float32) - y_steel.astype(mx.float32))).item()) == 0.0
        finally:
            JK.nax_available.cache_clear()


