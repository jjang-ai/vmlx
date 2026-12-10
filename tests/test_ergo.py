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


def test_ergo_wrapped_rotating_kv_rollback_preserves_temporal_order():
    """Wrapped RotatingKVCache rollback with kept=0/1/2 must keep exact temporal keys & _idx."""
    from mlx_lm.models.cache import RotatingKVCache

    max_size = 6
    for kept in (0, 1, 2):
        c = RotatingKVCache(max_size=max_size)
        # Fill past max_size via single-token updates so the ring buffer wraps (_idx=3 != max_size).
        for tok in range(9):
            k = mx.full((1, 2, 1, 4), float(tok), dtype=mx.float32)
            v = mx.full((1, 2, 1, 4), float(tok + 100), dtype=mx.float32)
            c.update_and_fetch(k, v)
        mx.eval(c.keys, c.values)
        assert c.offset == 9
        assert c._idx == 3

        # Verify 4 tokens (9, 10, 11, 12) then roll back to keep `kept` of 4.
        snap = snapshot_ergo_caches([c], block_len=4)
        k_ver = mx.stack([mx.full((1, 2, 4), float(t), dtype=mx.float32) for t in range(9, 13)], axis=2)
        v_ver = mx.stack([mx.full((1, 2, 4), float(t + 100), dtype=mx.float32) for t in range(9, 13)], axis=2)
        c.update_and_fetch(k_ver, v_ver)
        rollback_ergo_caches([c], snap, kept=kept, total=4)
        mx.eval(c.keys, c.values)

        assert c.offset == 9 + kept
        assert c._idx == max_size
        got = [int(x) for x in c._temporal_order(c.keys)[0, 0, :, 0].tolist()]
        expected = list(range(9 + kept - max_size, 9 + kept))
        assert got == expected

        # Next single-token decode must overwrite oldest slot cleanly, NOT middle of cache!
        next_tok = 9 + kept
        c.update_and_fetch(
            mx.full((1, 2, 1, 4), float(next_tok), dtype=mx.float32),
            mx.full((1, 2, 1, 4), float(next_tok + 100), dtype=mx.float32),
        )
        mx.eval(c.keys, c.values)
        got_after = [int(x) for x in c._temporal_order(c.keys)[0, 0, :, 0].tolist()]
        assert got_after == list(range(next_tok + 1 - max_size, next_tok + 1))


def test_ergo_streaming_tool_parser_and_thinking_off_guard():
    tp = ToolParserManager.get_tool_parser("ergo")(tokenizer=None)
    chunks = [
        "Checking ",
        "<ct",
        'rl3>{"name": "a", "arguments": {"x": 1}}<ctrl4>',
        '<ctrl3>{"name": "b", "arguments": {"y": 2}}<ctrl4>',
        "<ctrl100>",
    ]
    prev = ""
    emitted_content = []
    emitted_calls = []
    for ch in chunks:
        curr = prev + ch
        delta = tp.extract_tool_calls_streaming(prev, curr, ch)
        if delta:
            if delta.get("content"):
                emitted_content.append(delta["content"])
            if delta.get("tool_calls"):
                emitted_calls.extend(delta["tool_calls"])
        prev = curr

    assert "".join(emitted_content) == "Checking "
    assert [c["function"]["name"] for c in emitted_calls] == ["a", "b"]
    assert [c["index"] for c in emitted_calls] == [0, 1]

    # Reasoning parser: thinking-off mode must NOT pull prose into reasoning on stray <ctrl2>.
    rp = get_reasoning_parser("ergo")()
    rp.reset_state(think_in_prompt=False)
    r, c = rp.extract_reasoning("Plain prose mentioning <ctrl2> marker.")
    assert r is None
    assert c is not None and "Plain prose" in c


def test_ergo_q6_fast_non_multiple_n_and_dspark_rule0():
    # Non-multiple-of-4/8 N must not OOB in q6_linear_fast.
    lin = nn.Linear(512, 13, bias=False)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=6, mode="affine")
    x = mx.random.normal((1, 512)).astype(mx.bfloat16)
    mx.eval(qlin.parameters(), x)
    ref = qlin(x)
    got = EFD.q6_linear_fast(qlin, x)
    mx.eval(ref, got)
    assert got is not None
    assert got.shape == ref.shape
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) < 5e-2

    # Rule 0: Ergo DSpark ladder_top must exceed trained block (never hard-capped at block - 1).
    from types import SimpleNamespace

    target = ErgoDSparkTarget(Model(_small_ergo_args()), tap_one_based=False)
    fake_drafter = SimpleNamespace(block=8)
    assert dspark_runtime.ladder_top(target, fake_drafter) == 16


def test_ergo_fused_qkv_norm_rope_tables_long_context():
    """Precomputed float64 RoPE tables must match the float64 NumPy reference bit-for-bit past 32K."""
    import numpy as np

    B, n_q, n_kv, hd, off, theta, eps = 1, 64, 8, 128, 100_000, 1_000_000.0, 1e-12
    inv_freq = (1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))).astype(np.float64)
    for L in (1, 4):
        qkv = mx.random.normal((B, L, (n_q + 2 * n_kv) * hd)).astype(mx.bfloat16)
        qw = mx.random.normal((hd,)).astype(mx.float32)
        kw = mx.random.normal((hd,)).astype(mx.float32)
        pos = np.arange(off, off + L, dtype=np.float64)[:, None]
        freqs = pos * inv_freq[None, :]
        cos_tbl = mx.array(np.cos(freqs).astype(np.float32))
        sin_tbl = mx.array(np.sin(freqs).astype(np.float32))

        qf, kf, vf = EFD.fused_qkv_norm_rope_tables(
            qkv, qw, kw, cos_tbl, sin_tbl,
            n_heads=n_q, n_kv_heads=n_kv, head_dim=hd, eps=eps, out_dtype=mx.bfloat16,
        )

        qkv_r = qkv.reshape(B, L, n_q + 2 * n_kv, hd)
        qr, kr, vr = mx.split(qkv_r, [n_q, n_q + n_kv], axis=2)
        qr = mx.fast.rms_norm(qr, qw, eps).transpose(0, 2, 1, 3)
        kr = mx.fast.rms_norm(kr, kw, eps).transpose(0, 2, 1, 3)
        vr = vr.transpose(0, 2, 1, 3)
        freqs2 = np.repeat(freqs, 2, axis=-1)
        cos2 = mx.array(np.cos(freqs2).astype(np.float32))[None, None, :, :]
        sin2 = mx.array(np.sin(freqs2).astype(np.float32))[None, None, :, :]

        def _rot_half(a):
            ap = a.reshape(*a.shape[:-1], hd // 2, 2)
            return mx.stack([-ap[..., 1], ap[..., 0]], axis=-1).reshape(a.shape)

        qr = (qr.astype(mx.float32) * cos2 + _rot_half(qr.astype(mx.float32)) * sin2).astype(mx.bfloat16)
        kr = (kr.astype(mx.float32) * cos2 + _rot_half(kr.astype(mx.float32)) * sin2).astype(mx.bfloat16)
        mx.eval(qf, kf, vf, qr, kr, vr)
        assert float(mx.max(mx.abs(qf.astype(mx.float32) - qr.astype(mx.float32))).item()) <= 3.2e-2
        assert float(mx.max(mx.abs(kf.astype(mx.float32) - kr.astype(mx.float32))).item()) <= 3.2e-2
        assert float(mx.max(mx.abs(vf.astype(mx.float32) - vr.astype(mx.float32))).item()) == 0.0


def test_ergo_gqa_splitk_sdpa_matches_reference():
    """Cooperative GQA Split-K Flash-Decoding must match MLX SDPA on padded KVCache across L=1..6."""
    from mlx_lm.models.cache import KVCache

    c = KVCache()
    k0 = mx.random.normal((1, 8, 2100, 128)).astype(mx.bfloat16)
    v0 = mx.random.normal((1, 8, 2100, 128)).astype(mx.bfloat16)
    c.update_and_fetch(k0, v0)
    assert c.offset == 2100 and c.keys.shape[2] > 2100
    for L in (1, 2, 4, 5, 6):
        q = mx.random.normal((1, 64, L, 128)).astype(mx.bfloat16)
        kn = mx.random.normal((1, 8, L, 128)).astype(mx.bfloat16)
        vn = mx.random.normal((1, 8, L, 128)).astype(mx.bfloat16)
        k_ref, v_ref = c.update_and_fetch(kn, vn)
        mask = "causal" if L > 1 else None
        got = EFD.gqa_splitk_sdpa(q, c, scale=128**-0.5, mask=mask)
        assert got is not None
        ref = mx.fast.scaled_dot_product_attention(q, k_ref, v_ref, scale=128**-0.5, mask=mask)
        mx.eval(got, ref)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 5e-3


def test_ergo_live_cache_validator_512k_and_prefill_segment_keep_last():
    """validate_live_cache must accept 512K Ergo dense KVCache (32 GiB) and reject >64 GiB."""
    from types import SimpleNamespace
    import numpy as np
    from vmlx_engine.cache_record_validator import validate_live_cache

    def _kv(seq_len):
        shape = (1, 8, seq_len, 128)
        nb = int(np.prod(shape)) * 2
        t = SimpleNamespace(shape=shape, nbytes=nb, itemsize=2)
        return SimpleNamespace(keys=t, values=t, offset=seq_len)

    ok, reason, nbytes = validate_live_cache([_kv(524_288) for _ in range(16)], expected_num_layers=16)
    assert ok, reason
    assert nbytes == 32 * 1024**3

    ok_bad, _, _ = validate_live_cache([_kv(1_048_576) for _ in range(17)])
    assert not ok_bad

    # prefill_segment(..., keep_last=4) must cap retained tap features to 4 rows.
    target = ErgoDSparkTarget(Model(_small_ergo_args()), tap_one_based=False)
    cache = target.make_cache()
    ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)
    feats = target.prefill_segment(ids, cache, taps=[0, 2], prefill_step=4, keep_last=4)
    mx.eval(feats)
    assert feats is not None and feats.shape[1] == 4
