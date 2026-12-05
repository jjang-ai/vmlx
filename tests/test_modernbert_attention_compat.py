# SPDX-License-Identifier: Apache-2.0
"""Regression for fully padded ModernBERT SDPA rows."""

from types import SimpleNamespace

import pytest

from vmlx_engine.encoder_compat import apply_modernbert_attention_compat


@pytest.mark.parametrize("sequence_length", [128, 255, 256, 257, 512])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("dependency_version", ["0.0.5", "0.1.0"])
def test_mixed_length_attention_mask_stays_finite(
    monkeypatch, sequence_length, quantized, dependency_version
):
    import importlib.metadata

    mx = pytest.importorskip("mlx.core")
    monkeypatch.setattr(importlib.metadata, "version", lambda _: dependency_version)
    encoder = SimpleNamespace(
        _update_attention_mask=lambda _: (),
        embeddings=SimpleNamespace(
            tok_embeddings=SimpleNamespace(
                weight=mx.zeros((1, 1), dtype=mx.uint32 if quantized else mx.float16)
            ),
            norm=SimpleNamespace(weight=mx.ones((1,), dtype=mx.float16)),
        ),
        config=SimpleNamespace(local_attention=128),
    )
    wrapper = SimpleNamespace(model=encoder, config=SimpleNamespace(model_type="modernbert"))
    apply_modernbert_attention_compat(wrapper)
    mask = mx.arange(sequence_length)[None, :] < mx.array([[5], [sequence_length]])
    global_mask, local_mask = encoder._update_attention_mask(mask.astype(mx.int32))

    assert global_mask.dtype == local_mask.dtype == mx.float16
    assert mx.all(mx.isfinite(local_mask)).item()
    assert global_mask[0, 0, 0, 4].item() == 0
    assert global_mask[0, 0, 0, 5].item() < -10000
    assert local_mask[0, 0, -1, :].max().item() < -10000
    assert local_mask[1, 0, -1, -1].item() == 0
    assert local_mask[1, 0, -1, 0].item() < -10000
