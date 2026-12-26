"""Cross-quant-format & cross-specdec regression tests (M5+ NAX and M1-M4 Metal 3).

Guards against regressions across affine (2/3/4/6/8-bit, gs=32/64/128), MXFP4,
NVFP4, MXFP8, Metal3QuantizedLinear.call_row_slice (DFlash2 active-vocab slicing),
QuantizedLinear INT8 NAX hook (_lane_tiled guard), dedup_affine_moe_v3 gs=32,
and DSpark/DFly2 cache offset handling.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


def _make_ql(in_d: int, out_d: int, bits: int, gs: int, mode: str, wdt, *, bias: bool = True):
    lin = nn.Linear(in_d, out_d, bias=bias)
    lin.weight = (mx.random.normal((out_d, in_d)) * 0.1).astype(wdt)
    if bias:
        lin.bias = (mx.random.normal((out_d,)) * 0.1).astype(wdt)
    return nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits, mode=mode)


@pytest.mark.parametrize("fake_m3", [False, True])
@pytest.mark.parametrize("wdt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("with_bias", [True, False])
def test_metal3_quantized_linear_call_row_slice_q8_uses_sliced_weights_and_bias(
    monkeypatch, fake_m3, wdt, with_bias
):
    """Metal3QuantizedLinear.call_row_slice must slice Q8 weights AND preserve bias[lo:hi]."""
    import vmlx_engine.chip_caps as chip_caps
    from vmlx_engine.metal.metal3_lane_qmm import Metal3QuantizedLinear
    from vmlx_engine.metal.q8_multirow_gemv import lazy_matched_quantized_matmul

    if fake_m3:
        m3_caps = dataclasses.replace(chip_caps.get_chip_caps(), has_nax=False, gpu_gen=15)
        monkeypatch.setattr(chip_caps, "get_chip_caps", lambda: m3_caps)

    mx.random.seed(11)
    ql = _make_ql(512, 512, bits=8, gs=64, mode="affine", wdt=wdt, bias=with_bias)
    ql.__class__ = Metal3QuantizedLinear

    lo, hi = 64, 192
    w_s, s_s, b_s = ql["weight"][lo:hi], ql["scales"][lo:hi], ql["biases"][lo:hi]
    for m in (1, 2, 5, 6, 8, 12, 16):
        x = (mx.random.normal((1, m, 512)) * 0.2).astype(wdt)
        got = ql.call_row_slice(x, lo, hi)
        assert got is not None
        ref = lazy_matched_quantized_matmul(x, w_s, s_s, b_s, group_size=64, bits=8, mode="affine")
        if with_bias:
            ref = ref + ql["bias"][lo:hi]
        mx.eval(got, ref)
        assert tuple(got.shape) == (1, m, hi - lo)
        assert got.dtype == ref.dtype
        g = np.array(got.astype(mx.float32))
        r = np.array(ref.astype(mx.float32))
        rel = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-8))
        assert rel < 2e-2, f"fake_m3={fake_m3} wdt={wdt} bias={with_bias} M={m} rel={rel}"


@pytest.mark.parametrize("fake_m3", [False, True])
def test_quantized_linear_hook_respects_all_formats_and_lane_tiled_guard(monkeypatch, fake_m3):
    """Global QuantizedLinear hook must preserve affine/MXFP4/NVFP4/MXFP8 and skip _lane_tiled."""
    import vmlx_engine.chip_caps as chip_caps
    from vmlx_engine.metal.affine_prefill_int8_nax import install_affine_prefill_int8_nax_hook
    from vmlx_engine.metal.q8_multirow_gemv import lazy_matched_quantized_matmul

    install_affine_prefill_int8_nax_hook()
    if fake_m3:
        m3_caps = dataclasses.replace(chip_caps.get_chip_caps(), has_nax=False, gpu_gen=15)
        monkeypatch.setattr(chip_caps, "get_chip_caps", lambda: m3_caps)

    for mode, bits, gs in [
        ("affine", 2, 64),
        ("affine", 3, 64),
        ("affine", 4, 32),
        ("affine", 4, 64),
        ("affine", 6, 64),
        ("affine", 8, 32),
        ("affine", 8, 64),
        ("affine", 8, 128),
        ("mxfp4", 4, 32),
        ("nvfp4", 4, 16),
        ("mxfp8", 8, 32),
    ]:
        try:
            mx.random.seed(37)
            ql = _make_ql(512, 512, bits=bits, gs=gs, mode=mode, wdt=mx.bfloat16, bias=True)
        except Exception:
            continue
        for m in (1, 2, 5, 8, 16):
            x = (mx.random.normal((1, m, 512)) * 0.2).astype(mx.bfloat16)
            got = ql(x)
            ref = lazy_matched_quantized_matmul(
                x, ql.weight, ql.scales, getattr(ql, "biases", None),
                group_size=gs, bits=bits, mode=mode,
            ) + ql.bias
            mx.eval(got, ref)
            assert tuple(got.shape) == tuple(ref.shape)
            g = np.array(got.astype(mx.float32))
            r = np.array(ref.astype(mx.float32))
            rel = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-8))
            assert rel < 2e-2, f"mode={mode} bits={bits} gs={gs} M={m} rel={rel}"

    # Verify _lane_tiled=True bypasses q8_verify_fast_matmul in nn.QuantizedLinear.__call__
    import vmlx_engine.metal.q8_multirow_gemv as q8m

    ql8 = _make_ql(512, 512, bits=8, gs=64, mode="affine", wdt=mx.bfloat16, bias=False)
    object.__setattr__(ql8, "_lane_tiled", True)
    called = []
    monkeypatch.setattr(q8m, "q8_verify_fast_matmul", lambda *a, **kw: called.append(True) or None)
    x = mx.zeros((1, 8, 512), dtype=mx.bfloat16)
    out = ql8(x)
    mx.eval(out)
    assert called == [], "_lane_tiled QuantizedLinear must bypass q8_verify_fast_matmul"


@pytest.mark.parametrize("g_bits,u_bits,d_bits", [(2, 2, 2), (3, 3, 4), (4, 4, 4), (6, 6, 8), (8, 8, 8)])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_dedup_affine_moe_v3_gs32_and_mixed_bits_parity(g_bits, u_bits, d_bits, gs):
    """direct_affine_projs_reduced must match gather_qmm across gs=32/64/128 and 2/3/4/6/8-bit."""
    from vmlx_engine.metal.dedup_affine_moe_v3 import direct_affine_projs_reduced

    class SwitchProj:
        def __init__(self, w, s, b, bits, group_size):
            self.weight, self.scales, self.biases = w, s, b
            self.bits, self.group_size, self.mode = bits, group_size, "affine"
            self.output_dims = int(w.shape[1])
            self.input_dims = int(s.shape[2]) * group_size

        def __contains__(self, _k):
            return False

    E, K, I, routes = 16, 512, 256, 4
    mx.random.seed(101 + g_bits + gs)
    gw, gs_t, gb = mx.quantize((mx.random.normal((E, I, K)) * 0.08).astype(mx.bfloat16), group_size=gs, bits=g_bits, mode="affine")
    uw, us_t, ub = mx.quantize((mx.random.normal((E, I, K)) * 0.08).astype(mx.bfloat16), group_size=gs, bits=u_bits, mode="affine")
    dw, ds_t, db = mx.quantize((mx.random.normal((E, K, I)) * 0.08).astype(mx.bfloat16), group_size=gs, bits=d_bits, mode="affine")
    gp = SwitchProj(gw, gs_t, gb, g_bits, gs)
    up = SwitchProj(uw, us_t, ub, u_bits, gs)
    dp = SwitchProj(dw, ds_t, db, d_bits, gs)

    for rows in (1, 2, 6, 8):
        x = (mx.random.normal((rows, K)) * 0.25).astype(mx.bfloat16)
        inds = mx.array(np.random.default_rng(rows + gs).integers(0, E, size=(rows, routes), dtype=np.uint32))
        scores = mx.softmax(mx.random.normal((rows, routes)).astype(mx.float32), axis=-1)
        sh = (mx.random.normal((rows, K)) * 0.1).astype(mx.bfloat16)
        got = direct_affine_projs_reduced(gp, up, dp, x, inds, scores, shared_out=sh)
        assert got is not None
        x_e = x[:, None, None, :]
        g_out = mx.gather_qmm(x_e, gw, gs_t, gb, rhs_indices=inds, transpose=True, group_size=gs, bits=g_bits, mode="affine").squeeze(2)
        u_out = mx.gather_qmm(x_e, uw, us_t, ub, rhs_indices=inds, transpose=True, group_size=gs, bits=u_bits, mode="affine").squeeze(2)
        act = (nn.silu(g_out.astype(mx.float32)) * u_out.astype(mx.float32)).astype(mx.bfloat16)
        d_out = mx.gather_qmm(act[:, :, None, :], dw, ds_t, db, rhs_indices=inds, transpose=True, group_size=gs, bits=d_bits, mode="affine").squeeze(2)
        ref = (mx.sum(d_out.astype(mx.float32) * scores[:, :, None], axis=1)).astype(mx.bfloat16) + sh
        mx.eval(got, ref)
        g = np.array(got.astype(mx.float32))
        r = np.array(ref.astype(mx.float32))
        rel = float(np.linalg.norm(g - r) / (np.linalg.norm(r) + 1e-8))
        assert rel < 3e-2, f"bits=({g_bits},{u_bits},{d_bits}) gs={gs} R={rows} rel={rel}"


def test_dspark_text_generator_does_not_mutate_readonly_offset_properties():
    """DSparkTextGenerator must never write .offset on non-Ling32KDACache read-only property caches."""
    from vmlx_engine.utils.dspark_text_generator import DSparkTextGenerator

    class ReadOnlyCache:
        def __init__(self, off):
            self._off = off

        @property
        def offset(self):
            return self._off

    gen = DSparkTextGenerator.__new__(DSparkTextGenerator)
    gen._dspark = {"kind": "dspark", "model_type": "fake"}
    gen._decode_pick = lambda _req: (lambda x: mx.argmax(x, axis=-1), None)
    gen._make_new_cache = lambda: []
    req = SimpleNamespace(
        uid="ro-test",
        cache=[ReadOnlyCache(10), ReadOnlyCache(0)],
        context_tokens=[1, 2, 3],  # mismatch -> falls back to super() before launching iter_dspark
        prompt_tokens=[4],
    )
    fallback_called = []
    orig_super = DSparkTextGenerator.__mro__[1]._start_request
    try:
        DSparkTextGenerator.__mro__[1]._start_request = lambda self, r: fallback_called.append(r.uid) or "fallback"
        res = gen._start_request(req)
        assert res == "fallback"
        assert fallback_called == ["ro-test"]
    finally:
        DSparkTextGenerator.__mro__[1]._start_request = orig_super
