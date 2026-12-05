"""Unit & integration backtests for Amazon Ergo (`model_type: ergo`) runtime, Metal kernels, DSpark, and parsers."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.dspark import runtime as dspark_runtime
from vmlx_engine.dspark.ergo_target import (
    ErgoDSparkTarget,
    rollback_ergo_caches,
    snapshot_ergo_caches,
)
from vmlx_engine.jangt import fast_decode as FD
from vmlx_engine.jangt import moe_kernels as MK
from vmlx_engine.model_config_registry import get_model_config_registry
from vmlx_engine.models.ergo import Model, ModelArgs
from vmlx_engine.models.ergo import fast_decode as EFD
from vmlx_engine.reasoning import get_parser as get_reasoning_parser
from vmlx_engine.tool_parsers import ToolParserManager


def _small_ergo_args() -> ModelArgs:
    return ModelArgs(
        model_type="ergo",
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=256,
        first_dense_intermediate_size=512,
        moe_intermediate_size=256,
        shared_intermediate_size=512,
        num_dense_blocks=1,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=256,
        global_attention_every_n_layers=4,
        local_attention_window=8,
        max_position_embeddings=1024,
        rope_theta=1000000.0,
        rms_norm_eps=1e-12,
        moe_routed_scaling_factor=2.0,
        tie_word_embeddings=False,
    )


def test_ergo_model_forward_taps_and_hybrid_cache():
    args = _small_ergo_args()
    model = Model(args)
    mx.eval(model.parameters())

    cache = model.make_cache()
    assert len(cache) == 4
    # Layers 0, 1, 2 are local SWA RotatingKVCache; Layer 3 is global KVCache
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    assert isinstance(cache[0], RotatingKVCache)
    assert isinstance(cache[1], RotatingKVCache)
    assert isinstance(cache[2], RotatingKVCache)
    assert isinstance(cache[3], KVCache)

    ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    logits, feats = model.forward_with_taps(
        ids, cache=cache, capture_taps=[1, 3], tail_only=True, tap_one_based=False
    )
    mx.eval(logits, feats)
    assert logits.shape == (1, 1, args.vocab_size)
    assert feats.shape == (1, 6, 2 * args.hidden_size)

    # Next AR step
    nxt = mx.array([[7]], dtype=mx.int32)
    logits2 = model(nxt, cache=cache)
    mx.eval(logits2)
    assert logits2.shape == (1, 1, args.vocab_size)


def test_ergo_hybrid_cache_snapshot_and_rollback():
    args = _small_ergo_args()
    model = Model(args)
    mx.eval(model.parameters())
    target = ErgoDSparkTarget(model, tap_one_based=False)
    cache = target.make_cache()

    # Prefill 6 tokens (within local window=8)
    ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    _ = model(ids, cache=cache)
    mx.eval([c.state for c in cache])

    # Verify 4 tokens (crosses local window=8 -> triggers eviction on RotatingKVCache!)
    verify_ids = mx.array([[7, 8, 9, 10]], dtype=mx.int32)
    snap = snapshot_ergo_caches(cache, block_len=4)
    _ = model(verify_ids, cache=cache)
    mx.eval([c.state for c in cache])

    # Rollback to keep 2 of 4 tokens (total offset should be 6 + 2 = 8)
    rollback_ergo_caches(cache, snap, kept=2, total=4)
    for c in cache:
        assert c.offset == 8


def test_pack_rows_fast_exact():
    for kin in (4096, 8192):
        x = mx.random.normal((4, kin)).astype(mx.bfloat16)
        s = mx.random.randint(0, 2, (kin,)).astype(mx.float32) * 2.0 - 1.0
        mx.eval(x, s)
        xq0, xi0, st0 = FD.pack_rows(x, s, None, True)
        xq1, xi1, st1 = EFD.pack_rows_fast(x, s, None, True)
        mx.eval(xq0, xi0, st0, xq1, xi1, st1)
        assert int(mx.max(mx.abs(xq0.astype(mx.int64) - xq1.astype(mx.int64))).item()) == 0
        assert float(mx.max(mx.abs(xi0 - xi1)).item()) == 0.0
        assert float(mx.max(mx.abs(st0 - st1)).item()) < 5e-4


def test_gather_single_jt_grouped_bit_exact():
    E, N, kin, K, L, n_out = 16, 128, 4096, 3, 12, 8
    _, adv, _ = MK._lane_geom(K, L)
    W = (kin // 512) * adv + 4
    unit = {
        "N": N,
        "K": K,
        "L": L,
        "n_out": n_out,
        "packed": mx.random.randint(0, 1 << 30, (E, N, W), dtype=mx.uint32),
        "scale": (mx.random.normal((E, N)) * 0.01).astype(mx.float32),
        "su_masked": mx.ones((kin,), dtype=mx.float32),
        "ocol": mx.random.randint(0, kin, (E, n_out), dtype=mx.int32),
        "wout": (mx.random.normal((E, N, n_out)) * 0.01).astype(mx.bfloat16),
    }
    mx.eval(*[v for v in unit.values() if isinstance(v, mx.array)])

    for T in (2, 3, 4, 6):
        x = mx.random.normal((T, kin)).astype(mx.bfloat16)
        base = mx.arange(4, dtype=mx.uint32)[None, :]
        rest = mx.random.randint(4, E, (T, 4), dtype=mx.uint32)
        idx = mx.concatenate([mx.repeat(base, T, axis=0), rest], axis=1)
        mx.eval(x, idx)

        ref = EFD.gather_single_jt_packed(
            x, unit["su_masked"], None, idx, unit, kslots=8, x_per_dispatch=False, relu2_out=True
        )
        grp = EFD.gather_single_jt_grouped(
            x, unit["su_masked"], None, idx, unit, kslots=8, x_per_dispatch=False, relu2_out=True
        )
        mx.eval(ref, grp)
        diff = float(mx.max(mx.abs(ref.astype(mx.float32) - grp.astype(mx.float32))).item())
        assert diff == 0.0, f"T={T} grouped JT mismatch: {diff}"


def test_q6_linear_fast_exact():
    K, N = 1024, 512
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
    qlin = lin.to_quantized(group_size=64, bits=6, mode="affine")
    x = mx.random.normal((1, 1, K)).astype(mx.bfloat16)
    mx.eval(qlin.parameters(), x)

    ref = qlin(x)
    fast = EFD.q6_linear_fast(qlin, x, relu2_out=False)
    assert fast is not None
    mx.eval(ref, fast)
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - fast.astype(mx.float32))).item()) <= 2e-2

    ref_r2 = mx.maximum(ref, 0) * mx.maximum(ref, 0)
    fast_r2 = EFD.q6_linear_fast(qlin, x, relu2_out=True)
    mx.eval(ref_r2, fast_r2)
    assert float(mx.max(mx.abs(ref_r2.astype(mx.float32) - fast_r2.astype(mx.float32))).item()) <= 5e-2


def test_fused_qkv_norm_rope_and_postnorm_resgate_exact():
    # 1. fused_qkv_norm_rope
    for do_rope in (False, True):
        qkv = mx.random.normal((1, 4, 12 * 128)).astype(mx.bfloat16)
        qw = mx.ones((128,), dtype=mx.float32)
        kw = mx.ones((128,), dtype=mx.float32)
        mx.eval(qkv, qw, kw)
        qkv4 = qkv.reshape(1, 4, 12, 128)
        qr, kr, vr = mx.split(qkv4, [8, 10], axis=2)
        qr = mx.fast.rms_norm(qr.astype(mx.float32), qw, 1e-12).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        kr = mx.fast.rms_norm(kr.astype(mx.float32), kw, 1e-12).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        vr = vr.transpose(0, 2, 1, 3)
        if do_rope:
            qr = mx.fast.rope(qr.astype(mx.float32), 128, traditional=True, base=1e6, scale=1.0, offset=16).astype(mx.bfloat16)
            kr = mx.fast.rope(kr.astype(mx.float32), 128, traditional=True, base=1e6, scale=1.0, offset=16).astype(mx.bfloat16)

        qf, kf, vf = EFD.fused_qkv_norm_rope(
            qkv, qw, kw, n_heads=8, n_kv_heads=2, head_dim=128, eps=1e-12,
            do_rope=do_rope, rope_theta=1e6, offset=16, out_dtype=mx.bfloat16
        )
        mx.eval(qr, kr, vr, qf, kf, vf)
        assert float(mx.max(mx.abs(vr.astype(mx.float32) - vf.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(qr.astype(mx.float32) - qf.astype(mx.float32))).item()) <= 3.2e-2
        assert float(mx.max(mx.abs(kr.astype(mx.float32) - kf.astype(mx.float32))).item()) <= 3.2e-2

    # 2. fused_postnorm_resgate + fused_postnorm_resgate_prenorm
    D = 512
    h = mx.random.normal((1, 4, D)).astype(mx.bfloat16)
    res = mx.random.normal((1, 4, D)).astype(mx.float32)
    nw1 = mx.ones((D,), dtype=mx.float32)
    nw2 = mx.ones((D,), dtype=mx.float32)
    bg = mx.full((D,), 0.6, dtype=mx.float32)
    rg = mx.full((D,), 0.8, dtype=mx.float32)
    mx.eval(h, res, nw1, nw2, bg, rg)

    ref_res = bg * mx.fast.rms_norm(h.astype(mx.float32), nw1, 1e-12) + rg * res
    ref_next = mx.fast.rms_norm(ref_res, nw2, 1e-12).astype(mx.bfloat16)
    f_res1 = EFD.fused_postnorm_resgate(h, res, nw1, bg, rg, 1e-12)
    f_res2, f_next = EFD.fused_postnorm_resgate_prenorm(h, res, nw1, bg, rg, nw2, 1e-12, out_dtype=mx.bfloat16)
    mx.eval(ref_res, ref_next, f_res1, f_res2, f_next)
    assert float(mx.max(mx.abs(ref_res - f_res1)).item()) < 1e-5
    assert float(mx.max(mx.abs(ref_res - f_res2)).item()) < 1e-5
    assert float(mx.max(mx.abs(ref_next.astype(mx.float32) - f_next.astype(mx.float32))).item()) <= 2e-2


def test_ergo_parsers_and_registries():
    # Reasoning parser
    rp_cls = get_reasoning_parser("ergo")
    rp = rp_cls()
    reasoning, content = rp.extract_reasoning("<ctrl1>step 1<ctrl2>Final answer")
    assert reasoning == "step 1"
    assert content == "Final answer"

    # Tool parser
    tp_cls = ToolParserManager.get_tool_parser("ergo")
    tp = tp_cls(tokenizer=None)
    res = tp.extract_tool_calls('Let me check.<ctrl3>{"name": "get_weather", "arguments": {"city": "Austin"}}<ctrl4><ctrl100>')
    assert res.tools_called is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0]["name"] == "get_weather"
    assert res.content == "Let me check."

    # ModelConfigRegistry & DSpark registry (Tier 3 config.json resolution)
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "ergo"}), encoding="utf-8")
        mc = get_model_config_registry().lookup(tmp)
        assert mc is not None
        assert mc.family_name == "ergo"
        assert mc.reasoning_parser == "ergo"
        assert mc.tool_parser == "ergo"
        assert mc.cache_subtype == "mixed_swa_kv"
    assert "ergo" in dspark_runtime.TARGETS
    assert "ergo" in dspark_runtime.TEXT_LANE_MODEL_TYPES
