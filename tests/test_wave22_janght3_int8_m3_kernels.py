# SPDX-License-Identifier: Apache-2.0
"""Wave 22 kernel & runtime tests:
- Full-K-amortized BM=128 INT8 NAX + single-pass top-5 KL outlier guard + TLS cache + QuantizedProjectionGroup
- 4-SG Register-Fed INT8 NAX for JANGT (Gate+Up+Outliers+H32 & Down+Outliers), JANGH (MoE Fused & Dense BM=128),
  and self-contained Affine MoE (SwiGLU + GeGLU, works on MLX 0.32 & 0.33+)
- First-class M1-M4 Metal 3 (VMLX_EMULATE_NO_NAX=1) 128-thread BN=64 Steel kernels for JANGH, JANGT, and Affine MoE
- Gemma 4 prefill_last_logits_only parity & prefill_fastpath final_logit_softcapping support
"""
from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.jangh import kernels as JHK
from vmlx_engine.metal import affine_moe_expert_tiles as AET
from vmlx_engine.metal import affine_prefill_int8_nax as AFF
from vmlx_engine.metal.quantized_projection_group import QuantizedProjectionGroup


def _rel_l2(a: mx.array, b: mx.array) -> float:
    an = np.asarray(a.astype(mx.float32))
    bn = np.asarray(b.astype(mx.float32))
    return float(np.linalg.norm(an - bn) / max(np.linalg.norm(bn), 1e-8))


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal GPU")
def test_prefill_fastpath_allows_gemma4_softcap():
    from vmlx_engine.models import _gemma4_text_upstream as g4t
    from vmlx_engine.models import _gemma4_upstream as g4u
    from vmlx_engine.utils.prefill_fastpath import _ALLOWED_LOGIT_ATTRS, _pure_backbone_attr

    assert "final_logit_softcapping" in _ALLOWED_LOGIT_ATTRS
    assert _pure_backbone_attr(g4t.Model) == "model"
    assert _pure_backbone_attr(g4u.Model) == "language_model"
    assert getattr(g4t.Model.__call__, "_vmlx_prefill_last_logits_only", False) is True
    assert getattr(g4u.Model.__call__, "_vmlx_prefill_last_logits_only", False) is True


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal GPU")
def test_expert_counting_plan_tiny_e():
    """expert_counting_plan must handle E < 8 without Metal constant/device address space clash."""
    flat = mx.array([0, 3, 1, 2, 0, 1, 3, 2, 0, 1, 2, 3] * 4, dtype=mx.uint32)
    order, inv, starts, tiles = AET.expert_counting_plan(flat, 4, bm=32)
    mx.eval(order, inv, starts, tiles)
    sorted_ids = np.asarray(flat[order])
    assert np.all(sorted_ids[:-1] <= sorted_ids[1:])
    assert np.array_equal(np.asarray(order[inv]), np.arange(flat.size, dtype=np.uint32))


@pytest.mark.skipif(not JHK.nax_available(), reason="requires M5+ NAX")
def test_affine_dense_bm128_single_pass_outliers_and_projection_group():
    mx.random.seed(7)
    M, K, N = 320, 1024, 512
    x_np = np.asarray((mx.random.normal((M, K)) * 0.5).astype(mx.float32))
    # Inject 3 large outlier channels per row to exercise single-pass top-5 KL-gate
    x_np[:, 17] = 115.0
    x_np[:, 333] = -90.0
    x_np[:, 999] = 75.0
    x = mx.array(x_np).astype(mx.bfloat16)

    for bits, gs in [(2, 64), (3, 64), (4, 32), (4, 64), (4, 128), (6, 64), (8, 64)]:
        w_fp = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_fp, group_size=gs, bits=bits)
        y = AFF.matmul(x, wq, sc, bi, group_size=gs, bits=bits, outlier_guard=True, min_rows_override=64)
        assert y is not None
        with mx.stream(mx.cpu):
            y_ref = x.astype(mx.float32) @ mx.dequantize(wq, sc, bi, group_size=gs, bits=bits).astype(mx.float32).T
            mx.eval(y, y_ref)
        assert _rel_l2(y, y_ref) < 0.025

    # Verify QuantizedProjectionGroup uses maybe_matmul accurately
    l1 = nn.Linear(K, 2048, bias=False)
    l2 = nn.Linear(K, 2048, bias=False)
    l1.weight = (mx.random.normal((2048, K)) * 0.05).astype(mx.bfloat16)
    l2.weight = (mx.random.normal((2048, K)) * 0.05).astype(mx.bfloat16)
    ql1 = nn.QuantizedLinear.from_linear(l1, group_size=64, bits=4)
    ql2 = nn.QuantizedLinear.from_linear(l2, group_size=64, bits=4)
    grp = QuantizedProjectionGroup((ql1, ql2))
    x3 = x.reshape(1, M, K)
    o1, o2 = grp(x3)
    with mx.stream(mx.cpu):
        r1 = x3.astype(mx.float32) @ mx.dequantize(ql1.weight, ql1.scales, ql1.biases, group_size=64, bits=4).astype(mx.float32).T
        r2 = x3.astype(mx.float32) @ mx.dequantize(ql2.weight, ql2.scales, ql2.biases, group_size=64, bits=4).astype(mx.float32).T
        mx.eval(o1, o2, r1, r2)
    assert _rel_l2(o1, r1) < 0.025
    assert _rel_l2(o2, r2) < 0.025


@pytest.mark.skipif(not JHK.nax_available(), reason="requires M5+ NAX")
def test_jangt_regfed_int8_nax():
    from vmlx_engine.jangt import moe_kernels as MK, prefill as JTP, prefill_int8 as JTI, v2l as VL

    mx.random.seed(11)
    T, E, k, D, I = 64, 8, 2, 512, 256
    M_r = T * k
    idx = mx.random.randint(0, E, (T, k)).astype(mx.uint32)
    flat = idx.reshape(-1)
    order, _, starts, tiles = AET.expert_counting_plan(flat, E, bm=64)
    idx_s = flat[order]
    tok = (order // k).astype(mx.uint32)
    plan = (starts, tiles)
    x_t = (mx.random.normal((T, D)) * 0.5).astype(mx.bfloat16)
    su = mx.where(mx.random.uniform(shape=(D,)) > 0.5, 1.0, -1.0).astype(mx.float32)
    ocol_gu = mx.array([5, 111], dtype=mx.int32)

    for Kb in (2, 2.5, 3):
        W_g = VL.words_per_row(D, 12, Kb)
        W_d = VL.words_per_row(I, 12, Kb)
        Pg = {
            "K": Kb, "kin": D, "packed": mx.random.randint(0, 2**31, (E, I, W_g)).astype(mx.uint32),
            "scale": mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float32), "n_out": 2,
            "wout": (mx.random.normal((E, I, 2)) * 0.05).astype(mx.float16),
        }
        Pu = {
            "K": Kb, "kin": D, "packed": mx.random.randint(0, 2**31, (E, I, W_g)).astype(mx.uint32),
            "scale": mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float32), "n_out": 2,
            "wout": (mx.random.normal((E, I, 2)) * 0.05).astype(mx.float16),
        }
        for ro in (False, True):
            h_i8 = JTI.project_gate_up_int8(
                x_t, su, tok, Pg, Pu, idx_s, plan,
                shared_outlier_cols=ocol_gu, limit=7.0, rotate_h32=ro,
            )
            xr = MK.rotate_rows(x_t, su, out_dtype=mx.bfloat16)
            xo = x_t[:, ocol_gu].astype(mx.float32)
            h_ref = JTP.gather_gate_up_sorted_jt(
                xr, xo, Pg, Pu, idx_s, limit=7.0, plan=plan, rotate_output=ro, row_idx=tok,
            )
            mx.eval(h_i8, h_ref)
            assert _rel_l2(h_i8, h_ref) < 0.03

        Pd = {
            "K": Kb, "kin": I, "packed": mx.random.randint(0, 2**31, (E, D, W_d)).astype(mx.uint32),
            "scale": mx.random.uniform(0.02, 0.08, (E, D)).astype(mx.float32), "n_out": 2,
            "ocol": mx.broadcast_to(mx.array([[3, 77]], dtype=mx.int32), (E, 2)),
            "wout": (mx.random.normal((E, D, 2)) * 0.05).astype(mx.float16),
        }
        sv_dn = mx.where(mx.random.uniform(shape=(E, I)) > 0.5, 1.0, -1.0).astype(mx.float32)
        h_in = (mx.random.normal((M_r, I)) * 0.5).astype(mx.bfloat16)
        y_i8 = JTI.project_down_int8(h_in, sv_dn, Pd, idx_s, plan)
        y_ref = JTP.gather_down_sorted_jt(
            MK.rotate_rows(h_in, sv_dn, idx_s, out_dtype=mx.bfloat16), h_in, Pd, idx_s, plan=plan,
        )
        mx.eval(y_i8, y_ref)
        assert _rel_l2(y_i8, y_ref) < 0.03


@pytest.mark.skipif(not JHK.nax_available(), reason="requires M5+ NAX")
def test_jangh_regfed_moe_and_dense_bm128_and_affine_moe_fullk():
    from vmlx_engine.jangh import prefill_int8 as JHI
    from vmlx_engine.metal import affine_moe_int8_nax as AM8

    mx.random.seed(19)
    T, E, k, D, I = 64, 8, 2, 512, 256
    M_r = T * k
    idx = mx.random.randint(0, E, (T, k)).astype(mx.uint32)
    flat = idx.reshape(-1)
    order, _, starts, tiles = AET.expert_counting_plan(flat, E, bm=64)
    idx_s = flat[order]
    tok = (order // k).astype(mx.uint32)
    plan = (starts, tiles)
    x_t = (mx.random.normal((T, D)) * 0.5).astype(mx.bfloat16)

    for bits in (2, 3, 4):
        wg = mx.random.randint(0, 2**31, (E, I, (D // 32) * bits)).astype(mx.uint32)
        sg = mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float16)
        wu = mx.random.randint(0, 2**31, (E, I, (D // 32) * bits)).astype(mx.uint32)
        su = mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float16)
        wd = mx.random.randint(0, 2**31, (E, D, (I // 32) * bits)).astype(mx.uint32)
        sd = mx.random.uniform(0.02, 0.08, (E, D)).astype(mx.float16)
        y_i8 = JHI.project_mlp_int8(
            x_t, wg, sg, wu, su, bits, wd, sd, bits, idx_s, plan,
            source_rows=tok, rotate_input=True, rotate_down=True,
        )
        xh = JHK.h32_rows(x_t, mx.bfloat16)
        h_ref = JHK.gather_qmm_expert_sorted(xh, wg, sg, idx_s, bits, plan, packed_u=wu, scales_u=su, rotate_output=True, row_idx=tok)
        y_ref = JHK.gather_qmm_expert_sorted(h_ref, wd, sd, idx_s, bits, plan)
        mx.eval(y_i8, y_ref)
        assert _rel_l2(y_i8, y_ref) < 0.035

        x_d = (mx.random.normal((320, D)) * 0.5).astype(mx.bfloat16)
        idx_d = mx.zeros((320,), dtype=mx.uint32)
        plan_d = JHK.expert_tile_plan(idx_d, 1)
        y_di8 = JHI.project_mlp_int8(
            x_d, wg[:1], sg[:1], wu[:1], su[:1], bits, wd[:1], sd[:1], bits,
            idx_d, plan_d, rotate_input=True, rotate_down=True,
        )
        xh_d = JHK.h32_rows(x_d, mx.bfloat16)
        h_dref = JHK.gather_qmm_expert_sorted(xh_d, wg[:1], sg[:1], idx_d, bits, plan_d, packed_u=wu[:1], scales_u=su[:1], rotate_output=True)
        y_dref = JHK.gather_qmm_expert_sorted(h_dref, wd[:1], sd[:1], idx_d, bits, plan_d)
        mx.eval(y_di8, y_dref)
        assert _rel_l2(y_di8, y_dref) < 0.035

    for act_mode in (0, 1):
        gw, gsc, gbi = mx.quantize((mx.random.normal((E, I, D)) * 0.04).astype(mx.bfloat16), group_size=64, bits=4)
        uw, usc, ubi = mx.quantize((mx.random.normal((E, I, D)) * 0.04).astype(mx.bfloat16), group_size=64, bits=4)
        dw, dsc, dbi = mx.quantize((mx.random.normal((E, D, I)) * 0.04).astype(mx.bfloat16), group_size=64, bits=4)
        y_m8 = AM8.affine_moe_fullk_int8_forward(
            x_t, order, starts, tiles,
            g_w=gw, g_s=gsc, g_b=gbi, g_bits=4, g_gs=64,
            u_w=uw, u_s=usc, u_b=ubi, u_bits=4, u_gs=64,
            d_w=dw, d_s=dsc, d_b=dbi, d_bits=4, d_gs=64,
            M=M_r, hidden=D, inter=I, num_experts=E, top_k=k,
            act_mode=act_mode, lim_arr=mx.array([0.0], dtype=mx.float32),
        )
        with mx.stream(mx.cpu):
            x_s = x_t[tok].astype(mx.float32)
            g_r = mx.gather_mm(x_s[:, None, :], mx.dequantize(gw, gsc, gbi, group_size=64, bits=4).astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
            u_r = mx.gather_mm(x_s[:, None, :], mx.dequantize(uw, usc, ubi, group_size=64, bits=4).astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
            h_r = (nn.gelu_approx(g_r) * u_r) if act_mode == 1 else ((g_r * mx.sigmoid(g_r)) * u_r)
            y_ref = mx.gather_mm(h_r[:, None, :], mx.dequantize(dw, dsc, dbi, group_size=64, bits=4).astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
            mx.eval(y_m8, y_ref)
        assert _rel_l2(y_m8, y_ref) < 0.035


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal GPU")
def test_metal3_non_nax_128t_steel_jangh_jangt_affine(monkeypatch):
    """Runs on ALL Apple Silicon (M1-M5) under VMLX_EMULATE_NO_NAX=1 with zero NAX opcodes."""
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    from vmlx_engine.jangt import moe_kernels as MK, prefill as JTP, v2l as VL

    monkeypatch.setenv("VMLX_EMULATE_NO_NAX", "1")
    JHK.nax_available.cache_clear()
    try:
        assert not JHK.nax_available()
        mx.random.seed(23)
        T, E, k, D, I = 80, 8, 2, 512, 256
        M_r = T * k
        idx = mx.random.randint(0, E, (T, k)).astype(mx.uint32)
        flat = idx.reshape(-1)
        order, inv, starts32, tiles32 = AET.expert_counting_plan(flat, E, bm=32)
        idx_s = flat[order]
        tok = (order // k).astype(mx.uint32)
        plan32 = (starts32, tiles32)
        x_t = (mx.random.normal((T, D)) * 0.5).astype(mx.bfloat16)

        # JANGH Metal 3 128t Steel (MoE 32x64 + H32 and Dense 64x64)
        for bits in (2, 3, 4, 6):
            wg = mx.random.randint(0, 2**31, (E, I, (D // 32) * bits)).astype(mx.uint32)
            sg = mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float16)
            wu = mx.random.randint(0, 2**31, (E, I, (D // 32) * bits)).astype(mx.uint32)
            su = mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float16)
            wd = mx.random.randint(0, 2**31, (E, D, (I // 32) * bits)).astype(mx.uint32)
            sd = mx.random.uniform(0.02, 0.08, (E, D)).astype(mx.float16)
            xs = JHK.h32_rows(x_t, mx.bfloat16)[tok]
            h_new = JHK.gather_qmm_expert_sorted_steel(xs, wg, sg, idx_s, bits, plan32, packed_u=wu, scales_u=su, limit=7.0, rotate_output=True)
            g_old = JHK._gather_qmm_sorted_steel(xs, wg, sg, idx_s, bits).astype(mx.float32)
            u_old = JHK._gather_qmm_sorted_steel(xs, wu, su, idx_s, bits).astype(mx.float32)
            h_old = JHK.h32_rows(MK.act_mlx(g_old, u_old, "silu", 7.0, 0.0).astype(mx.bfloat16), mx.bfloat16)
            y_new = JHK.gather_qmm_expert_sorted_steel(h_new, wd, sd, idx_s, bits, plan32)
            y_old = JHK._gather_qmm_sorted_steel(h_old, wd, sd, idx_s, bits)
            mx.eval(h_new, h_old, y_new, y_old)
            assert _rel_l2(h_new, h_old) < 0.005
            assert _rel_l2(y_new, y_old) < 0.005

        # JANGT Metal 3 128t Steel (Fused GU + Outliers + H32 / Down + Outliers)
        su_jt = mx.where(mx.random.uniform(shape=(D,)) > 0.5, 1.0, -1.0).astype(mx.float32)
        xr = MK.rotate_rows(x_t, su_jt, out_dtype=mx.bfloat16)
        ocol_gu = mx.array([5, 111], dtype=mx.int32)
        xo = x_t[:, ocol_gu].astype(mx.float32)
        for Kb in (2, 2.5, 3):
            W_g = VL.words_per_row(D, 12, Kb)
            W_d = VL.words_per_row(I, 12, Kb)
            Pg = {"K": Kb, "kin": D, "packed": mx.random.randint(0, 2**31, (E, I, W_g)).astype(mx.uint32),
                  "scale": mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float32), "n_out": 2,
                  "wout": (mx.random.normal((E, I, 2)) * 0.05).astype(mx.float16)}
            Pu = {"K": Kb, "kin": D, "packed": mx.random.randint(0, 2**31, (E, I, W_g)).astype(mx.uint32),
                  "scale": mx.random.uniform(0.02, 0.08, (E, I)).astype(mx.float32), "n_out": 2,
                  "wout": (mx.random.normal((E, I, 2)) * 0.05).astype(mx.float16)}
            h_new = JTP.gather_gate_up_sorted_jt(xr, xo, Pg, Pu, idx_s, limit=7.0, plan=plan32, rotate_output=True, row_idx=tok)
            xs_r = xr[tok]
            xo_s = xo[tok]
            g_old = JTP.gather_qmm_sorted_jt_steel(xs_r, Pg, idx_s).astype(mx.float32) + mx.gather_mm(xo_s[:, None, :], Pg["wout"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
            u_old = JTP.gather_qmm_sorted_jt_steel(xs_r, Pu, idx_s).astype(mx.float32) + mx.gather_mm(xo_s[:, None, :], Pu["wout"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
            h_old = JHK.h32_rows(MK.act_mlx(g_old, u_old, "silu", 7.0, 0.0).astype(mx.bfloat16), mx.bfloat16)
            mx.eval(h_new, h_old)
            assert _rel_l2(h_new, h_old) < 0.005

            Pd = {"K": Kb, "kin": I, "packed": mx.random.randint(0, 2**31, (E, D, W_d)).astype(mx.uint32),
                  "scale": mx.random.uniform(0.02, 0.08, (E, D)).astype(mx.float32), "n_out": 2,
                  "ocol": mx.broadcast_to(mx.array([[3, 77]], dtype=mx.int32), (E, 2)),
                  "wout": (mx.random.normal((E, D, 2)) * 0.05).astype(mx.float16)}
            sv_dn = mx.where(mx.random.uniform(shape=(E, I)) > 0.5, 1.0, -1.0).astype(mx.float32)
            h_in = (mx.random.normal((M_r, I)) * 0.5).astype(mx.bfloat16)
            hr_dn = MK.rotate_rows(h_in, sv_dn, idx_s, out_dtype=mx.bfloat16)
            y_new = JTP.gather_down_sorted_jt(hr_dn, h_in, Pd, idx_s, plan=plan32)
            y_old = JTP.gather_qmm_sorted_jt_steel(hr_dn, Pd, idx_s).astype(mx.float32)
            cols = mx.maximum(Pd["ocol"], 0)[idx_s.astype(mx.int32)]
            xo_d = mx.take_along_axis(h_in, cols, axis=1).astype(mx.float32)
            y_old = y_old + mx.gather_mm(xo_d[:, None, :], Pd["wout"].astype(mx.float32).swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
            mx.eval(y_new, y_old)
            assert _rel_l2(y_new, y_old) < 0.005

        # Affine MoE Metal 3 128t 32x64 Steel (SwiGLU + GeGLU)
        for act_mode in (0, 1):
            gp = QuantizedSwitchLinear(D, I, E, bias=False, group_size=64, bits=4)
            up = QuantizedSwitchLinear(D, I, E, bias=False, group_size=64, bits=4)
            dp = QuantizedSwitchLinear(I, D, E, bias=False, group_size=64, bits=4)
            for p, shp in [(gp, (E, I, D)), (up, (E, I, D)), (dp, (E, D, I))]:
                w, s, b = mx.quantize((mx.random.normal(shp) * 0.04).astype(mx.bfloat16), group_size=64, bits=4)
                p.weight, p.scales, p.biases = w, s, b
            scores = mx.softmax(mx.random.normal((T, k)), axis=-1).astype(mx.bfloat16)
            y_s32 = AET.affine_projs_prefill(gp, up, dp, x_t, idx, scores, act_mode=act_mode)
            with mx.stream(mx.cpu):
                gd = mx.dequantize(gp.weight, gp.scales, gp.biases, group_size=64, bits=4).astype(mx.float32)
                ud = mx.dequantize(up.weight, up.scales, up.biases, group_size=64, bits=4).astype(mx.float32)
                dd = mx.dequantize(dp.weight, dp.scales, dp.biases, group_size=64, bits=4).astype(mx.float32)
                xs_c = x_t[tok].astype(mx.float32)
                g_r = mx.gather_mm(xs_c[:, None, :], gd.swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
                u_r = mx.gather_mm(xs_c[:, None, :], ud.swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
                h_r = (nn.gelu_approx(g_r) * u_r) if act_mode == 1 else ((g_r * mx.sigmoid(g_r)) * u_r)
                y_r = mx.gather_mm(h_r[:, None, :], dd.swapaxes(-1, -2), rhs_indices=idx_s, sorted_indices=True)[:, 0, :]
                y_ref = (y_r[inv].reshape(T, k, D) * scores.astype(mx.float32)[..., None]).sum(axis=1)
                mx.eval(y_s32, y_ref)
            assert _rel_l2(y_s32, y_ref) < 0.01
    finally:
        JHK.nax_available.cache_clear()
