# SPDX-License-Identifier: Apache-2.0
"""Regression tests for v1.6.105 GitHub issue fixes (#442, #197, #211)."""

from __future__ import annotations

import platform
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires Apple Silicon MLX runtime",
)


# --------------------------------------------------------------------------- #
# Issue #442: mlx-community/Qwen4-35B-A3B-oQ4e-mtp (quantized shared_expert_gate
# + PLE ngram_embedding.weight_scale)
# --------------------------------------------------------------------------- #


def test_qwen4_quantize_model_accepts_prequantized_shared_expert_gate_without_bitmap():
    """Community MLX quants with bit_map=None can quantize shared_expert_gate (lang + MTP)."""
    import mlx.core as mx
    import mlx.nn as nn

    from vmlx_engine.models.qwen4_exp.loader import _quantize_model

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(128, 4, bias=False)
            self.shared_expert_gate = nn.Linear(128, 1, bias=False)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            self.language_model.model.layers = [TinyBlock()]
            self.language_model.mtp = nn.Module()
            self.language_model.mtp.layers = [TinyBlock()]
            self.A_log = mx.zeros((4,))

        @property
        def quant_predicate(self):
            def predicate(path, _module):
                if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                    return False
                if path.endswith("A_log") or path.endswith("dt_bias"):
                    return False
                return True

            return predicate

    model = TinyModel()
    q_sg = nn.QuantizedLinear(128, 1, bias=False, group_size=64, bits=8, mode="affine")
    mx.eval(q_sg.weight, q_sg.scales, q_sg.biases)

    weights = {
        "language_model.model.layers.0.shared_expert_gate.weight": q_sg.weight,
        "language_model.model.layers.0.shared_expert_gate.scales": q_sg.scales,
        "language_model.model.layers.0.shared_expert_gate.biases": q_sg.biases,
        "language_model.mtp.layers.0.shared_expert_gate.weight": q_sg.weight,
        "language_model.mtp.layers.0.shared_expert_gate.scales": q_sg.scales,
        "language_model.mtp.layers.0.shared_expert_gate.biases": q_sg.biases,
    }
    config = {
        "quantization": {
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "language_model.model.layers.0.shared_expert_gate": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            },
            "mtp.layers.0.shared_expert_gate": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            },
        }
    }

    _quantize_model(model, config, weights, bit_map=None)

    lang_sg = model.language_model.model.layers[0].shared_expert_gate
    mtp_sg = model.language_model.mtp.layers[0].shared_expert_gate
    assert isinstance(lang_sg, nn.QuantizedLinear)
    assert isinstance(mtp_sg, nn.QuantizedLinear)
    assert lang_sg.bits == 8 and lang_sg.group_size == 64
    assert mtp_sg.bits == 8 and mtp_sg.group_size == 64
    # Unquantized router stays float nn.Linear.
    assert type(model.language_model.model.layers[0].gate) is nn.Linear


def test_qwen4_ple_weight_scale_classified_validated_and_applied():
    import mlx.core as mx

    from vmlx_engine.models.qwen4_exp.language import ShardedNGramEmbedding
    from vmlx_engine.models.qwen4_exp.loader import (
        _classify_ple_tensor,
        _validate_ple_hash_buffers,
    )

    key = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    assert _classify_ple_tensor(key) == ("buffer", "ngram_embedding.weight_scale")

    hasher = SimpleNamespace(
        layer_multipliers=np.array([1, 2], dtype=np.int64),
        _head_sizes_np=np.array([10, 20], dtype=np.int64),
        _head_offsets_np=np.array([0, 10], dtype=np.int64),
    )
    fake_model = SimpleNamespace(
        language_model=SimpleNamespace(
            model=SimpleNamespace(layers=[None, SimpleNamespace(ple=SimpleNamespace(hasher=hasher))])
        )
    )
    base_buffers = {
        "layer_multipliers": mx.array([1, 2], dtype=mx.int64),
        "ngram_heads_vocab_sizes": mx.array([10, 20], dtype=mx.int64),
        "ngram_heads_offsets": mx.array([0, 10], dtype=mx.int64),
    }

    # Absent weight_scale -> None
    assert _validate_ple_hash_buffers(fake_model, dict(base_buffers)) is None

    # Valid BF16 [1] weight_scale == 1.0
    buf_unit = dict(base_buffers)
    buf_unit["ngram_embedding.weight_scale"] = mx.array([1.0], dtype=mx.bfloat16)
    assert _validate_ple_hash_buffers(fake_model, buf_unit) == 1.0

    # Valid non-unit scalar == 2.5
    buf_scaled = dict(base_buffers)
    buf_scaled["ngram_embedding.weight_scale"] = mx.array([2.5], dtype=mx.bfloat16)
    assert _validate_ple_hash_buffers(fake_model, buf_scaled) == pytest.approx(2.5)

    # Reject non-scalar shape
    buf_bad_shape = dict(base_buffers)
    buf_bad_shape["ngram_embedding.weight_scale"] = mx.array([1.0, 2.0], dtype=mx.float32)
    with pytest.raises(ValueError, match="1-element scalar"):
        _validate_ple_hash_buffers(fake_model, buf_bad_shape)

    # Reject non-finite scale
    buf_nan = dict(base_buffers)
    buf_nan["ngram_embedding.weight_scale"] = mx.array([float("nan")], dtype=mx.float32)
    with pytest.raises(ValueError, match="must be finite"):
        _validate_ple_hash_buffers(fake_model, buf_nan)

    # Verify ShardedNGramEmbedding applies non-unit weight_scale accurately
    class StubTable:
        output_dtype = mx.float32

        def gather_mlx(self, flat_rows, **_kwargs):
            return mx.ones((len(flat_rows), 4), dtype=mx.float32) * 2.0

    emb = ShardedNGramEmbedding(padded_vocab_size=3_000_000, head_dim=4, n_shards=4)
    emb.set_file_backed(StubTable(), output_dtype=mx.float32, weight_scale=2.5)
    out = emb(np.zeros((1, 2, 1), dtype=np.int64))
    mx.eval(out)
    assert np.allclose(np.asarray(out), 5.0)


def test_qwen4_unshifted_mlx_norm_offsets_and_local_auto_map_tokenizer(tmp_path):
    """Unshifted mlx-vlm bundles get +1.0 folded once; already-shifted bundles stay untouched."""
    import json
    import mlx.core as mx

    from vmlx_engine.models.qwen4_exp.loader import (
        _load_local_auto_map_tokenizer,
        _maybe_apply_unshifted_mlx_norm_offsets,
    )

    # Unshifted community MLX bundle (probe_mean ~ -0.15)
    unshifted = {
        "language_model.model.layers.1.ple.norm_conv.weight": mx.array([-0.2, -0.1], dtype=mx.bfloat16),
        "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": mx.array([-0.1, 0.0], dtype=mx.bfloat16),
        "language_model.model.layers.3.self_attn.q_norm.weight": mx.array([0.2, 0.3], dtype=mx.bfloat16),
        "language_model.model.layers.0.linear_attn.norm.weight": mx.array([0.95, 1.0], dtype=mx.bfloat16),
        "language_model.mtp.pre_fc_norm_embedding.weight": mx.array([-0.8, -0.7], dtype=mx.bfloat16),
    }
    count, probe = _maybe_apply_unshifted_mlx_norm_offsets(unshifted)
    assert count == 3 and probe is not None and probe < 0.0
    mx.eval(*unshifted.values())
    assert np.allclose(np.asarray(unshifted["language_model.model.layers.1.ple.norm_conv.weight"].astype(mx.float32)), [0.8, 0.9], atol=0.02)
    assert np.allclose(np.asarray(unshifted["language_model.model.layers.3.self_attn.q_norm.weight"].astype(mx.float32)), [1.2, 1.3], atol=0.02)
    # linear_attn.norm and mtp.pre_fc_norm_embedding must NOT be shifted
    assert np.allclose(np.asarray(unshifted["language_model.model.layers.0.linear_attn.norm.weight"].astype(mx.float32)), [0.95, 1.0], atol=0.02)
    assert np.allclose(np.asarray(unshifted["language_model.mtp.pre_fc_norm_embedding.weight"].astype(mx.float32)), [-0.8, -0.7], atol=0.02)

    # Calling a second time on the now-shifted weights must be a no-op
    count2, probe2 = _maybe_apply_unshifted_mlx_norm_offsets(unshifted)
    assert count2 == 0 and probe2 is not None and probe2 > 0.7

    # Local auto_map tokenizer loader handles relative imports + unused lazy xgrammar import
    (tmp_path / "helper_enc.py").write_text("GREETING = 'ok'\n", encoding="utf-8")
    (tmp_path / "tok_mod.py").write_text(
        "from .helper_enc import GREETING\n"
        "class FakeTok:\n"
        "    def init_xgrammar(self):\n"
        "        from nonexistent_xgrammar_pkg import TokenizerInfo\n"
        "        return TokenizerInfo\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path):\n"
        "        return (cls.__name__, GREETING, path)\n",
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tok_mod.FakeTok", None]}}),
        encoding="utf-8",
    )
    loaded = _load_local_auto_map_tokenizer(tmp_path)
    assert loaded == ("FakeTok", "ok", str(tmp_path))


# --------------------------------------------------------------------------- #
# Issue #197: qwen3_vl None cache._idx / cache.offset guard
# --------------------------------------------------------------------------- #


def test_qwen3_vl_cache_offset_guard_handles_none_and_preserves_array_offsets():
    import mlx.core as mx

    from vmlx_engine.runtime_patches.qwen3_vl_cache_offset import (
        _NonNullOffsetCacheProxy,
        _guard_cache_sequence,
        _guard_single_cache,
        _patch_module,
    )

    class FakeNoneCache:
        def __init__(self, idx=None, offset=None):
            self._idx = idx
            self.offset = offset

    # None _idx / offset gets guarded cleanly
    c_none = FakeNoneCache(idx=None, offset=None)
    guarded = _guard_single_cache(c_none)
    assert isinstance(guarded, _NonNullOffsetCacheProxy)
    assert guarded._idx == 0
    assert guarded.offset == 0
    # Mutating through the proxy writes back to the underlying cache object
    guarded.offset = 7
    assert c_none.offset == 7

    # Non-None int or batched per-row mx.array offset is untouched (zero overhead)
    c_int = FakeNoneCache(idx=5, offset=5)
    assert _guard_single_cache(c_int) is c_int
    c_arr = FakeNoneCache(idx=5, offset=mx.array([3, 5]))
    assert _guard_single_cache(c_arr) is c_arr

    # Sequence guard wraps only the None-bearing elements
    seq = [c_none, c_int]
    wrapped_seq = _guard_cache_sequence(seq)
    assert isinstance(wrapped_seq[0], _NonNullOffsetCacheProxy)
    assert wrapped_seq[1] is c_int

    # End-to-end check on a fake qwen3_vl module matching upstream's exact crash pattern
    class FakeAttention:
        def __call__(self, x, mask=None, cache=None, position_ids=None):
            cache_size = cache._idx if hasattr(cache, "_idx") else cache.offset
            kv_seq_len = 4
            if position_ids is None:
                kv_seq_len += cache.offset + 1 if cache is not None else 0
            else:
                kv_seq_len += cache_size
            return kv_seq_len

    class FakeLM:
        def __call__(self, inputs, cache=None):
            c0 = cache[0]
            cache_offset = c0._idx if hasattr(c0, "_idx") else c0.offset
            return cache_offset + 1

    mod = SimpleNamespace(Attention=FakeAttention, LanguageModel=FakeLM)
    _patch_module(mod)

    assert mod.Attention()(None, cache=FakeNoneCache(idx=None, offset=None), position_ids=None) == 5
    assert mod.Attention()(None, cache=FakeNoneCache(idx=None, offset=None), position_ids="pos") == 4
    assert mod.LanguageModel()(None, cache=[FakeNoneCache(idx=None, offset=None)]) == 1


# --------------------------------------------------------------------------- #
# Issue #211: flash-moe cross-thread stream error on .tolist()
# --------------------------------------------------------------------------- #


def test_flash_moe_safe_tolist_recovers_from_missing_thread_stream():
    import mlx.core as mx

    from vmlx_engine.models.flash_moe_integration import _safe_tolist

    # Normal MLX array works on happy path
    assert _safe_tolist(mx.array([1, 3, 5])) == [1, 3, 5]

    # Simulated cross-thread stream error triggers default-stream fallback
    calls = {"n": 0}

    class StaleStreamArray:
        def tolist(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("There is no Stream(gpu, 5) in current thread.")
            return [2, 4]

    orig_eval = mx.eval
    try:
        mx.eval = lambda *_a, **_kw: None
        assert _safe_tolist(StaleStreamArray()) == [2, 4]
        assert calls["n"] == 2
    finally:
        mx.eval = orig_eval

    # Unrelated RuntimeError must propagate
    class BrokenArray:
        def tolist(self):
            raise RuntimeError("some other error")

    with pytest.raises(RuntimeError, match="some other error"):
        _safe_tolist(BrokenArray())
