# SPDX-License-Identifier: Apache-2.0
"""Tests & M5 Max GPU benchmark for native E4M3FN FP8 KV cache and fused Metal FP8 SDPA."""
from __future__ import annotations

import time
import mlx.core as mx
import numpy as np
import pytest

from vmlx_engine.cache.fp8_kv_cache import (
    BatchFp8KVCache,
    Fp8KVCache,
    RotatingFp8KVCache,
    convert_cache_list_to_fp8,
    install_fp8_sdpa_hook,
)
from vmlx_engine.metal.fp8_kv_attention import (
    fp8_kv_dequantize,
    fp8_kv_quantize,
    fp8_scaled_dot_product_attention,
)


def _cpu_f64_sdpa(q_np, k_np, v_np, *, scale: float, causal: bool = True, sinks_np=None, window: int = 0):
    B, H_q, L_q, D = q_np.shape
    _, H_kv, S, V = v_np.shape
    gqa = H_q // H_kv
    out = np.zeros((B, H_q, L_q, V), dtype=np.float64)
    for b in range(B):
        for h in range(H_q):
            kh = h // gqa
            for r in range(L_q):
                last_vis = (S - L_q + r) if causal else (S - 1)
                first_vis = max(0, last_vis + 1 - window) if window > 0 else 0
                scores = (q_np[b, h, r] * scale) @ k_np[b, kh].T
                mask = np.zeros(S, dtype=bool)
                mask[first_vis : last_vis + 1] = True
                scores = np.where(mask, scores, -np.inf)
                if sinks_np is not None:
                    m = max(float(np.max(scores)), float(sinks_np[h]))
                    w = np.exp(scores - m)
                    s_w = np.exp(float(sinks_np[h]) - m)
                    denom = float(np.sum(w)) + s_w
                else:
                    m = float(np.max(scores))
                    w = np.exp(scores - m)
                    denom = float(np.sum(w))
                out[b, h, r] = (w @ v_np[b, kh]) / denom
    return out


def test_fp8_kv_quantize_roundtrip_dynamic_and_fixed():
    mx.random.seed(123)
    x = (mx.random.normal((1, 8, 64, 128)) * 1.5).astype(mx.bfloat16)
    u8, sc = fp8_kv_quantize(x)
    dq = fp8_kv_dequantize(u8, sc, dtype=mx.float32)
    mx.eval(u8, sc, dq)
    assert u8.dtype == mx.uint8 and u8.shape == (1, 8, 64, 128)
    assert sc.dtype == mx.float32 and sc.shape == (1, 8, 64)
    # E4M3FN has 3 mantissa bits -> max relative rounding error ~6.25% per element
    xf = np.asarray(x.astype(mx.float32))
    dqf = np.asarray(dq)
    rel = np.max(np.abs(xf - dqf)) / max(1.0, float(np.max(np.abs(xf))))
    assert rel < 0.08, f"Dynamic FP8 roundtrip error too high: {rel}"

    # Fixed per-head checkpoint scale
    fixed = mx.full((8,), 0.05, dtype=mx.float32)
    u8_f, sc_f = fp8_kv_quantize(x, fixed_scale=fixed)
    mx.eval(u8_f, sc_f)
    assert np.allclose(np.asarray(sc_f), 0.05, atol=1e-6)


@pytest.mark.parametrize(
    "H_q,H_kv,L_q,S,D,V,use_sinks,window",
    [
        (8, 8, 1, 517, 128, 128, False, 0),       # MHA vector path
        (32, 8, 1, 517, 128, 128, False, 0),      # GQA=4 vector path
        (32, 4, 1, 517, 128, 128, True, 0),       # GQA=8 flash simdgroup_matrix path + sinks!
        (32, 4, 4, 517, 128, 128, True, 0),       # GQA=8 multi-row verify (M=4) flash path + sinks!
        (16, 4, 4, 300, 192, 128, False, 0),      # Asymmetric D != V verify
        (16, 2, 1, 600, 128, 128, False, 256),    # Sliding window flash path
        (8, 2, 16, 300, 128, 128, True, 0),       # Suffix prefill (L_q=16) + sinks
        (16, 4, 23, 350, 128, 128, True, 128),    # Odd-tail 1-pass Flash Prefill + window + sinks!
        (24, 8, 1, 410, 128, 128, False, 0),      # GQA=3 HPT=3 register-reuse path!
    ],
)
def test_fp8_sdpa_matches_f64_oracle_on_quantized_kv(H_q, H_kv, L_q, S, D, V, use_sinks, window):
    mx.random.seed(99)
    q = (mx.random.normal((1, H_q, L_q, D)) * 0.5).astype(mx.float16)
    k = (mx.random.normal((1, H_kv, S, D)) * 0.5).astype(mx.float16)
    v = (mx.random.normal((1, H_kv, S, V)) * 0.5).astype(mx.float16)
    k_u8, k_sc = fp8_kv_quantize(k)
    v_u8, v_sc = fp8_kv_quantize(v)
    sinks = (mx.random.normal((H_q,)) * 0.5).astype(mx.float32) if use_sinks else None
    scale = D**-0.5

    got = fp8_scaled_dot_product_attention(
        q, k_u8, k_sc, v_u8, v_sc, scale=scale, mask="causal", sinks=sinks, window_size=window
    )
    k_dq = fp8_kv_dequantize(k_u8, k_sc, dtype=mx.float32)
    v_dq = fp8_kv_dequantize(v_u8, v_sc, dtype=mx.float32)
    mx.eval(got, k_dq, v_dq)

    ref = _cpu_f64_sdpa(
        np.asarray(q.astype(mx.float32), dtype=np.float64),
        np.asarray(k_dq, dtype=np.float64),
        np.asarray(v_dq, dtype=np.float64),
        scale=scale,
        causal=True,
        sinks_np=np.asarray(sinks, dtype=np.float64) if sinks is not None else None,
        window=window,
    )
    got_np = np.asarray(got.astype(mx.float32), dtype=np.float64)
    assert np.all(np.isfinite(got_np))
    max_err = float(np.max(np.abs(got_np - ref)))
    assert max_err < 3e-3, f"FP8 SDPA oracle error {max_err} too large for ({H_q},{H_kv},{L_q},{S},{D},{V})"


def test_fp8_kv_cache_lifecycle_trim_serialization_and_hybrid_preservation():
    from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

    # 1. Hybrid safety: KVCache -> Fp8KVCache, RotatingKVCache -> RotatingFp8KVCache, ArraysCache untouched
    hybrid = [KVCache(), ArraysCache(size=2), RotatingKVCache(max_size=128)]
    converted = convert_cache_list_to_fp8(hybrid)
    assert isinstance(converted[0], Fp8KVCache)
    assert isinstance(converted[1], ArraysCache)
    assert isinstance(converted[2], RotatingFp8KVCache)

    # 2. Append, byte savings (~48.4% smaller than BF16), trim, state roundtrip
    cache = Fp8KVCache()
    k1 = mx.random.normal((1, 8, 300, 128)).astype(mx.bfloat16)
    v1 = mx.random.normal((1, 8, 300, 128)).astype(mx.bfloat16)
    cache.update_and_fetch(k1, v1)
    bf16_bytes = k1.nbytes + v1.nbytes
    assert cache.nbytes < bf16_bytes * 0.55
    assert cache.size() == 300

    # Trim rollback (speculative rejection)
    trimmed = cache.trim(12)
    assert trimmed == 12 and cache.size() == 288

    # Serialization / restore roundtrip
    saved_state = [mx.array(a) for a in cache.state]
    saved_meta = cache.meta_state
    restored = Fp8KVCache()
    restored.state = saved_state
    restored.meta_state = saved_meta
    assert restored.size() == 288
    assert mx.array_equal(restored.k_u8, cache.k_u8[..., :288, :]).item()

    # Hooked mlx_lm scaled_dot_product_attention executes natively with sinks
    assert install_fp8_sdpa_hook()
    from mlx_lm.models.base import scaled_dot_product_attention

    q = mx.random.normal((1, 32, 1, 128)).astype(mx.bfloat16)
    k_step = mx.random.normal((1, 8, 1, 128)).astype(mx.bfloat16)
    v_step = mx.random.normal((1, 8, 1, 128)).astype(mx.bfloat16)
    ks, vs = restored.update_and_fetch(k_step, v_step)
    out = scaled_dot_product_attention(q, ks, vs, restored, scale=128**-0.5, mask=None, sinks=mx.zeros((32,)))
    mx.eval(out)
    assert out.shape == (1, 32, 1, 128) and bool(mx.all(mx.isfinite(out)).item())

    # 3. RotatingFp8KVCache respects max_size window
    rcache = RotatingFp8KVCache(max_size=64, keep=4)
    rcache.update_and_fetch(mx.ones((1, 4, 80, 64), dtype=mx.bfloat16), mx.ones((1, 4, 80, 64), dtype=mx.bfloat16))
    assert rcache.stored_len == 64 and rcache.offset == 80


def test_batch_fp8_kv_cache_and_vlm_direct_sdpa_hook():
    """Verify BatchFp8KVCache (merge, left_padding, batched decode, batched suffix prefill, filter,
    extend, extract) AND direct mx.fast.scaled_dot_product_attention VLM hook."""
    install_fp8_sdpa_hook()
    mx.random.seed(2026)
    H_q, H_kv, D = 16, 4, 128
    scale = D**-0.5

    # Build 3 individual Fp8KVCaches of unequal lengths [17, 45, 9]
    lengths = [17, 45, 9]
    singles = []
    for L in lengths:
        c = Fp8KVCache()
        k = (mx.random.normal((1, H_kv, L, D)) * 0.5).astype(mx.float16)
        v = (mx.random.normal((1, H_kv, L, D)) * 0.5).astype(mx.float16)
        ks, vs = c.update_and_fetch(k, v)
        # Verify VLM-style .shape / .dtype + direct mx.fast.scaled_dot_product_attention
        assert ks.shape == (1, H_kv, L, D) and ks.dtype == mx.float16
        q0 = (mx.random.normal((1, H_q, L, D)) * 0.5).astype(mx.float16)
        out0 = mx.fast.scaled_dot_product_attention(q0, ks, vs, scale=scale, mask="causal")
        mx.eval(out0)
        assert out0.shape == (1, H_q, L, D)
        singles.append(c)

    bcache = BatchFp8KVCache.merge(singles)
    assert list(np.asarray(bcache.left_padding)) == [45 - 17, 0, 45 - 9]

    # Batched single-token decode (B=3, L_q=1) MUST match 3 individual single-cache decodes!
    q_step = (mx.random.normal((3, H_q, 1, D)) * 0.5).astype(mx.float16)
    k_step = (mx.random.normal((3, H_kv, 1, D)) * 0.5).astype(mx.float16)
    v_step = (mx.random.normal((3, H_kv, 1, D)) * 0.5).astype(mx.float16)

    bks, bvs = bcache.update_and_fetch(k_step, v_step)
    out_batch = mx.fast.scaled_dot_product_attention(
        q_step, bks, bvs, scale=scale, mask=bcache.make_mask(1)
    )
    mx.eval(out_batch)

    for i, sc in enumerate(singles):
        sks, svs = sc.update_and_fetch(k_step[i : i + 1], v_step[i : i + 1])
        out_single = mx.fast.scaled_dot_product_attention(
            q_step[i : i + 1], sks, svs, scale=scale, mask=sc.make_mask(1)
        )
        mx.eval(out_single)
        err = float(np.max(np.abs(np.asarray(out_batch[i : i + 1].astype(mx.float32)) - np.asarray(out_single.astype(mx.float32)))))
        assert err < 2e-3, f"BatchFp8KVCache row {i} decode mismatch: {err}"

    # Batched 12-token suffix prefill (B=3, L_q=12 -> hits _FP8_FLASH_PREFILL_SRC with left_padding!)
    q_pf = (mx.random.normal((3, H_q, 12, D)) * 0.5).astype(mx.float16)
    k_pf = (mx.random.normal((3, H_kv, 12, D)) * 0.5).astype(mx.float16)
    v_pf = (mx.random.normal((3, H_kv, 12, D)) * 0.5).astype(mx.float16)
    bks2, bvs2 = bcache.update_and_fetch(k_pf, v_pf)
    out_bpf = mx.fast.scaled_dot_product_attention(
        q_pf, bks2, bvs2, scale=scale, mask=bcache.make_mask(12)
    )
    mx.eval(out_bpf)
    for i, sc in enumerate(singles):
        sks2, svs2 = sc.update_and_fetch(k_pf[i : i + 1], v_pf[i : i + 1])
        out_spf = mx.fast.scaled_dot_product_attention(
            q_pf[i : i + 1], sks2, svs2, scale=scale, mask=sc.make_mask(12)
        )
        mx.eval(out_spf)
        err = float(np.max(np.abs(np.asarray(out_bpf[i : i + 1].astype(mx.float32)) - np.asarray(out_spf.astype(mx.float32)))))
        assert err < 3e-3, f"BatchFp8KVCache row {i} suffix prefill mismatch: {err}"

    # Extract & filter & extend
    ext0 = bcache.extract(0)
    assert ext0.size() == 17 + 1 + 12
    bcache.filter(mx.array([0, 2], dtype=mx.int32))
    assert int(bcache.k_u8.shape[0]) == 2
    other = BatchFp8KVCache.merge([singles[1]])
    bcache.extend(other)
    assert int(bcache.k_u8.shape[0]) == 3


def test_fp8_kv_attention_32k_benchmark_prints_speedup():
    """Clock-matched alternating (BF16, FP8, FP8, BF16) M5 GPU benchmark across decode, verify & suffix prefill."""
    mx.random.seed(7)
    cases = (
        (32, 4, 1, 32768),
        (32, 8, 1, 32768),
        (32, 4, 4, 16384),
        (32, 4, 128, 16384),
    )
    for H_q, H_kv, L_q, S in cases:
        q = mx.random.normal((1, H_q, L_q, 128)).astype(mx.bfloat16)
        k = mx.random.normal((1, H_kv, S, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, H_kv, S, 128)).astype(mx.bfloat16)
        k_u8, k_sc = fp8_kv_quantize(k)
        v_u8, v_sc = fp8_kv_quantize(v)
        mx.eval(q, k, v, k_u8, k_sc, v_u8, v_sc)
        scale = 128**-0.5
        mask = "causal" if L_q > 1 else None

        # Warm GPU clocks
        for _ in range(8):
            mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask))
            mx.eval(fp8_scaled_dot_product_attention(q, k_u8, k_sc, v_u8, v_sc, scale=scale, mask=mask))
        mx.synchronize()

        reps = 10
        bf16_times, fp8_times = [], []
        for fn_order in (("bf16", "fp8"), ("fp8", "bf16")):
            for tag in fn_order:
                t0 = time.perf_counter()
                for _ in range(reps):
                    if tag == "bf16":
                        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
                    else:
                        o = fp8_scaled_dot_product_attention(q, k_u8, k_sc, v_u8, v_sc, scale=scale, mask=mask)
                    mx.eval(o)
                mx.synchronize()
                (bf16_times if tag == "bf16" else fp8_times).append((time.perf_counter() - t0) / reps)

        dt_bf16 = sum(bf16_times) / len(bf16_times)
        dt_fp8 = sum(fp8_times) / len(fp8_times)
        bf16_mb = (k.nbytes + v.nbytes) / 1e6
        fp8_mb = (k_u8.nbytes + k_sc.nbytes + v_u8.nbytes + v_sc.nbytes) / 1e6
        print(
            f"[FP8-KV BENCH] H={H_q}/{H_kv} L={L_q} S={S}: "
            f"BF16={dt_bf16*1e6:.1f}us ({bf16_mb:.1f}MB) vs FP8={dt_fp8*1e6:.1f}us ({fp8_mb:.1f}MB) "
            f"=> {dt_bf16/dt_fp8:.2f}x speed, {bf16_mb/fp8_mb:.2f}x smaller"
        )


def test_fp8_kv_cache_hooks_already_imported_mlx_lm_models_and_tree_map():
    """Ensure Fp8KVCache() hooks already-imported mlx_lm model modules and survives mlx.utils.tree_map."""
    import mlx_lm.models.qwen3 as qwen3_mod
    from mlx.utils import tree_map
    from vmlx_engine.cache.fp8_kv_cache import Fp8KVCache, _Fp8KVView

    args = qwen3_mod.ModelArgs(
        model_type="qwen3",
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    m = qwen3_mod.Model(args)
    mx.eval(m.parameters())

    caches = [Fp8KVCache() for _ in range(2)]
    # Verify tree_map compatibility on _Fp8KVView
    view = _Fp8KVView(mx.zeros((1, 2, 4, 32), dtype=mx.uint8), mx.ones((1, 2, 4), dtype=mx.float32))
    mapped = tree_map(lambda a: a, view)
    assert isinstance(mapped, _Fp8KVView) and len(mapped) == 2

    out = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=caches)
    mx.eval(out)
    assert out.shape == (1, 4, 256)
    out_dec = m(mx.array([[5]], dtype=mx.int32), cache=caches)
    mx.eval(out_dec)
    assert out_dec.shape == (1, 1, 256)


def test_fp8_kv_cache_graph_bounded_through_verify_and_trim():
    """Ensure Fp8KVCache and RotatingFp8KVCache retain zero growing lazy graphs across decode/verify/trim."""
    import io
    import mlx_lm.models.qwen3 as qwen3_mod
    from vmlx_engine.cache.fp8_kv_cache import Fp8KVCache, RotatingFp8KVCache

    args = qwen3_mod.ModelArgs(
        model_type="qwen3",
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    m = qwen3_mod.Model(args)
    mx.eval(m.parameters())

    caches = [Fp8KVCache(), RotatingFp8KVCache(max_size=32, keep=4)]
    toks = mx.array([[7, 8, 9]], dtype=mx.int32)
    edges = []
    raw_edges = []
    for step in range(48):
        mx.eval(m(toks, cache=caches))
        caches[0].trim(2)
        if step in (4, 47):
            graph = io.StringIO()
            mx.export_to_dot(graph, *caches[0].state, *caches[1].state)
            edges.append(graph.getvalue().count("->"))
            raw_graph = io.StringIO()
            mx.export_to_dot(
                raw_graph,
                caches[0].k_u8, caches[0].v_u8, caches[0].k_scales, caches[0].v_scales,
                caches[1].k_u8, caches[1].v_u8, caches[1].k_scales, caches[1].v_scales,
            )
            raw_edges.append(raw_graph.getvalue().count("->"))
    assert edges[0] == edges[1] == 8
    assert raw_edges[0] == raw_edges[1] == 0

