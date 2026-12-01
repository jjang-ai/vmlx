# SPDX-License-Identifier: Apache-2.0
"""Unit tests for universal cold-prefill fastpath (backbone-only chunked prefill +
per-chunk in-place cache eval), tight-headroom MLX allocator ceiling, and VL Native Adaptive MTP.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.cache.fp8_kv_cache import BatchFp8KVCache, Fp8KVCache, RotatingFp8KVCache
from vmlx_engine.mlx_memory import apply_serving_cache_limit
from vmlx_engine.mllm_batch_generator import _native_mtp_cycle_fence_enabled
from vmlx_engine.native_mtp import inspect_native_mtp_bundle
from vmlx_engine.utils.prefill_fastpath import (
    _pure_backbone_attr,
    eval_prefill_cache_in_place,
    forward_prefill_discard_logits,
)


def test_pure_backbone_attr_detects_qwen_llama_and_nemotron_backbone():
    import mlx_lm.models.llama as llama_mod
    import mlx_lm.models.nemotron_h as nemotron_mod
    import mlx_lm.models.qwen3 as qwen3_mod

    assert _pure_backbone_attr(qwen3_mod.Model) == "model"
    assert _pure_backbone_attr(llama_mod.Model) == "model"
    assert _pure_backbone_attr(nemotron_mod.Model) == "backbone"


def test_forward_prefill_discard_logits_skips_lm_head_and_matches_kv_bit_exact():
    import mlx_lm.models.qwen3 as qwen3_mod
    from mlx_lm.models.cache import make_prompt_cache

    args = qwen3_mod.ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=4096,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
    )
    model = qwen3_mod.Model(args)
    mx.eval(model.parameters())

    tokens = mx.arange(1, 33, dtype=mx.int32).reshape(1, 32)
    c_ref = make_prompt_cache(model)
    _ = model(tokens, cache=c_ref)
    mx.eval(*[arr for layer in c_ref for arr in layer.state])

    # Trap lm_head to prove it is NOT invoked during discarded-logit prefill!
    called_lm_head = {"n": 0}
    orig_lm_head = model.lm_head

    class _TrapHead(nn.Module):
        def __call__(self, x):
            called_lm_head["n"] += 1
            return orig_lm_head(x)

    model.lm_head = _TrapHead()
    c_fast = make_prompt_cache(model)
    forward_prefill_discard_logits(model, tokens, c_fast)
    n_eval = eval_prefill_cache_in_place(c_fast)
    assert called_lm_head["n"] == 0
    assert n_eval == 4

    for l_ref, l_fast in zip(c_ref, c_fast):
        assert mx.array_equal(l_ref.keys[..., :32, :], l_fast.keys[..., :32, :]).item()
        assert mx.array_equal(l_ref.values[..., :32, :], l_fast.values[..., :32, :]).item()


def test_eval_prefill_cache_in_place_handles_fp8_and_batch_fp8():
    c1 = Fp8KVCache()
    c2 = RotatingFp8KVCache(max_size=16, keep=2)
    k = mx.ones((1, 2, 8, 64), dtype=mx.bfloat16)
    v = mx.ones((1, 2, 8, 64), dtype=mx.bfloat16)
    c1.update_and_fetch(k, v)
    c2.update_and_fetch(k, v)
    b = BatchFp8KVCache.merge([c1, c1])
    assert eval_prefill_cache_in_place([c1, c2, b]) == 12


def test_tight_headroom_clamps_mlx_allocator_cache_limit(monkeypatch):
    monkeypatch.delenv("VMLX_MLX_CACHE_LIMIT_MB", raising=False)
    captured = {}
    fake_mx = SimpleNamespace(
        metal=SimpleNamespace(
            device_info=lambda: {"max_recommended_working_set_size": int(222.72 * 1024**3)},
        ),
        set_cache_limit=lambda lim: captured.setdefault("limit", lim) or (4 * 1024**3),
    )
    applied = apply_serving_cache_limit(215 * 1024**3, mx=fake_mx)
    assert applied is not None
    assert 128 * 1024**2 <= applied <= int(1.1 * 1024**3)


def test_vl_native_adaptive_mtp_aliases_and_unfenced_d1(tmp_path: Path):
    # Zero folder-name regex: folder named with -MTP but without mtp tensors is NOT declared via name
    d = tmp_path / "Custom-Qwen3.8-VL-MTP"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "model_type": "qwen3_8_vl",
        "vision_config": {"hidden_size": 64},
        "text_config": {"model_type": "qwen3_8_text", "mtp_num_hidden_layers": 1},
    }))
    (d / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "language_model.model.embed_tokens.weight": "m.safetensors",
            "vision_tower.patch_embed.proj.weight": "m.safetensors",
            "mtp.layers.0.self_attn.q_proj.weight": "m.safetensors",
        }
    }))
    status = inspect_native_mtp_bundle(d)
    assert status["bundle_name_declares_mtp"] is False
    assert status["runtime_supported"] is True
    assert status["runtime_scope"] == "text+vl"
    assert status["vl_runtime_available"] is True

    # D1 cycle fence is off for qwen3_8_vl and qwen4_exp (+43% measured D1 speedup)
    assert _native_mtp_cycle_fence_enabled(1, model_type="qwen3_8_vl") is False
    assert _native_mtp_cycle_fence_enabled(1, model_type="qwen4_exp") is False
    assert _native_mtp_cycle_fence_enabled(2, model_type="qwen4_exp") is True
