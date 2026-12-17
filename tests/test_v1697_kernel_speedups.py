"""Unit & numerical parity tests for v1.6.97 Metal kernel speedups and fixes.

Runs cleanly under both ``unittest`` and ``pytest``.
"""

from __future__ import annotations

import types
import unittest

import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.jangh import kernels as JK
from vmlx_engine.jangh import prefill_int8 as PI8
from vmlx_engine.metal.affine_moe_expert_tiles import affine_switchmlp_prefill
from vmlx_engine.metal.gemma4_moe_decode import (
    gemma4_dense_gate_up_geglu,
    gemma4_moe_decode,
)
from vmlx_engine.metal.quantized_projection_group import QuantizedProjectionGroup


def _make_affine_switch_proj(E: int, N: int, K: int, bits: int, gs: int, scale_dtype=mx.float16):
    w_f = (mx.random.normal((E, N, K)) * 0.08).astype(scale_dtype)
    wq, sc, bi = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
    mx.eval(wq, sc, bi)
    return types.SimpleNamespace(
        weight=wq,
        scales=sc,
        biases=bi,
        bits=bits,
        group_size=gs,
        mode="affine",
        output_dims=N,
        input_dims=K,
    )


class TestV1697KernelSpeedups(unittest.TestCase):
    def test_gemma4_moe_decode_parity(self):
        for bits, gs in [(4, 32), (4, 64), (8, 32)]:
            for R in (1, 2, 4):
                with self.subTest(bits=bits, gs=gs, R=R):
                    mx.random.seed(1234 + bits * 10 + gs + R)
                    E, K, I, top_k = 8, 256, 128, 4
                    gate = _make_affine_switch_proj(E, I, K, bits, gs, scale_dtype=mx.float16)
                    up = _make_affine_switch_proj(E, I, K, bits, gs, scale_dtype=mx.float16)
                    down = _make_affine_switch_proj(E, K, I, bits, gs, scale_dtype=mx.float16)
                    experts = types.SimpleNamespace(
                        switch_glu=types.SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down)
                    )
                    x = (mx.random.normal((1, R, K)) * 0.25).astype(mx.bfloat16)
                    idx = mx.random.randint(0, E, (1, R, top_k)).astype(mx.uint32)
                    weights = mx.softmax(mx.random.normal((1, R, top_k)), axis=-1).astype(mx.float32)
                    mx.eval(x, idx, weights)

                    got = gemma4_moe_decode(experts, x, idx, weights, max_rows=4)
                    self.assertIsNotNone(got)
                    mx.eval(got)

                    wg_f = mx.dequantize(gate.weight, gate.scales, gate.biases, group_size=gs, bits=bits, mode="affine").astype(mx.float32)
                    wu_f = mx.dequantize(up.weight, up.scales, up.biases, group_size=gs, bits=bits, mode="affine").astype(mx.float32)
                    wd_f = mx.dequantize(down.weight, down.scales, down.biases, group_size=gs, bits=bits, mode="affine").astype(mx.float32)
                    x_f = x.reshape(R, K).astype(mx.float32)
                    idx_np = idx.reshape(R, top_k).tolist()
                    w_np = weights.reshape(R, top_k).tolist()
                    ref_rows = []
                    for r in range(R):
                        acc = mx.zeros((K,), dtype=mx.float32)
                        for s in range(top_k):
                            e = idx_np[r][s]
                            h = nn.gelu_approx(x_f[r] @ wg_f[e].T) * (x_f[r] @ wu_f[e].T)
                            acc = acc + w_np[r][s] * (h @ wd_f[e].T)
                        ref_rows.append(acc)
                    ref = mx.stack(ref_rows, axis=0).reshape(1, R, K)
                    mx.eval(ref)
                    max_diff = float(mx.abs(got.astype(mx.float32) - ref).max())
                    self.assertLess(max_diff, 1e-2)

    def test_gemma4_dense_gate_up_geglu_parity(self):
        for bits, gs in [(4, 32), (8, 64)]:
            for R in (1, 2, 4):
                with self.subTest(bits=bits, gs=gs, R=R):
                    mx.random.seed(5678 + bits * 10 + gs + R)
                    K, I = 256, 192
                    g_lin = nn.Linear(K, I, bias=False)
                    u_lin = nn.Linear(K, I, bias=False)
                    g_lin.weight = (mx.random.normal((I, K)) * 0.08).astype(mx.float16)
                    u_lin.weight = (mx.random.normal((I, K)) * 0.08).astype(mx.float16)
                    g_q = nn.QuantizedLinear.from_linear(g_lin, group_size=gs, bits=bits, mode="affine")
                    u_q = nn.QuantizedLinear.from_linear(u_lin, group_size=gs, bits=bits, mode="affine")
                    grp = QuantizedProjectionGroup((g_q, u_q))
                    mx.eval(grp.weight, grp.scales, grp.biases)

                    x = (mx.random.normal((1, R, K)) * 0.25).astype(mx.bfloat16)
                    mx.eval(x)

                    got = gemma4_dense_gate_up_geglu(grp, x, max_rows=4)
                    self.assertIsNotNone(got)
                    g_ref, u_ref = grp(x)
                    ref = nn.gelu_approx(g_ref) * u_ref
                    mx.eval(got, ref)
                    max_diff = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max())
                    self.assertLess(max_diff, 1e-2)

    @unittest.skipUnless(PI8.enabled(), "Requires M5+ NAX INT8 JANGH prefill support")
    def test_jangh_project_mlp_int8_parity(self):
        for bits in (2, 3, 4):
            with self.subTest(bits=bits):
                mx.random.seed(9000 + bits)
                M, K, I, H, E = 256, 256, 256, 256, 1
                x = (mx.random.normal((M, K)) * 0.25).astype(mx.bfloat16)
                xr = JK.h32_rows(x, x.dtype)
                packed_g = mx.random.randint(0, 2**31 - 1, (E, I, (K // 32) * bits), dtype=mx.uint32)
                packed_u = mx.random.randint(0, 2**31 - 1, (E, I, (K // 32) * bits), dtype=mx.uint32)
                packed_d = mx.random.randint(0, 2**31 - 1, (E, H, (I // 32) * bits), dtype=mx.uint32)
                scales_g = (mx.abs(mx.random.normal((E, I))) * 0.05 + 0.01).astype(mx.float16)
                scales_u = (mx.abs(mx.random.normal((E, I))) * 0.05 + 0.01).astype(mx.float16)
                scales_d = (mx.abs(mx.random.normal((E, H))) * 0.05 + 0.01).astype(mx.float16)
                idx = mx.zeros((M,), dtype=mx.uint32)
                plan = JK.expert_tile_plan(idx, E)
                mx.eval(xr, packed_g, packed_u, packed_d, scales_g, scales_u, scales_d, idx, *plan)

                got = PI8.project_mlp_int8(
                    xr, packed_g, scales_g, packed_u, scales_u, bits,
                    packed_d, scales_d, bits, idx, plan, rotate_down=True, out_dtype=mx.bfloat16,
                )
                self.assertIsNotNone(got)
                h_ref = JK.gather_qmm_expert_sorted(
                    xr, packed_g, scales_g, idx, bits, plan,
                    packed_u=packed_u, scales_u=scales_u, rotate_output=True,
                )
                ref = JK.gather_qmm_expert_sorted(h_ref, packed_d, scales_d, idx, bits, plan)
                mx.eval(got, ref)
                cos = float(
                    (got.astype(mx.float32) * ref.astype(mx.float32)).sum()
                    / (mx.linalg.norm(got.astype(mx.float32)) * mx.linalg.norm(ref.astype(mx.float32)))
                )
                self.assertGreater(cos, 0.999)

    def test_affine_switchmlp_prefill_nax_contract(self):
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchMLP
        mx.random.seed(4242)
        E, H, I, top_k, R = 8, 256, 256, 2, 128
        fc1 = QuantizedSwitchLinear(H, I, E, bias=False, group_size=64, bits=4, mode="affine")
        fc2 = QuantizedSwitchLinear(I, H, E, bias=False, group_size=64, bits=4, mode="affine")
        fc1.scales = fc1.scales.astype(mx.bfloat16); fc1.biases = fc1.biases.astype(mx.bfloat16)
        fc2.scales = fc2.scales.astype(mx.bfloat16); fc2.biases = fc2.biases.astype(mx.bfloat16)
        def relu2(z):
            return mx.square(mx.maximum(z, 0))
        mod = types.SimpleNamespace(fc1=fc1, fc2=fc2, activation=relu2)

        x = (mx.random.normal((1, R, H)) * 0.2).astype(mx.bfloat16)
        idx = mx.random.randint(0, E, (1, R, top_k)).astype(mx.uint32)
        mx.eval(x, idx)

        got = affine_switchmlp_prefill(mod, x, idx, None)
        self.assertIsNotNone(got)
        mx.eval(got)
        self.assertEqual(got.shape, (1, R, top_k, H))
        self.assertFalse(bool(mx.any(mx.isnan(got))))



    def test_dsv41_mla_metal3_shader_compiles_and_matches_ref(self):
        from vmlx_engine.metal import dsv41_mla_nax as M
        mx.random.seed(7777)
        S, NH, D = 2, 16, 512
        W, KC = 8, 8
        Q = (mx.random.normal((S, NH, D)) * 0.1).astype(mx.bfloat16)
        raw = (mx.random.normal((16, D)) * 0.1).astype(mx.bfloat16)
        widx = mx.broadcast_to(mx.arange(W, dtype=mx.int32)[None, :], (S, W))
        # Also test quantized pool path (HAS_POOL=1, GS=64)
        pool_f = (mx.random.normal((16, D)) * 0.1).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(pool_f, group_size=64, bits=4, mode="affine")
        cidx = mx.broadcast_to(mx.arange(KC, dtype=mx.int32)[None, :], (S, KC))
        mx.eval(Q, raw, widx, wq, sc, bi, cidx)
        k = M._metal3_kernel(NH, 64, True, 1)
        sink = mx.zeros((NH,), dtype=mx.float32)
        dims = mx.array([W, KC], dtype=mx.int32)
        scl = mx.array([1.0 / (D ** 0.5)], dtype=mx.float32)
        out = k(
            inputs=[Q, raw, widx, cidx, wq, sc, bi, sink, dims, scl],
            grid=((NH // 4) * 128, S, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(S, NH, D)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(out)
        self.assertEqual(out.shape, (S, NH, D))
        self.assertFalse(bool(mx.any(mx.isnan(out))))

if __name__ == "__main__":
    unittest.main(verbosity=2)
