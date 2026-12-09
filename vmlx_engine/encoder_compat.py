# SPDX-License-Identifier: Apache-2.0
"""Shared limits and MLX compatibility for encoder inference."""

from types import MethodType


def encoder_sequence_limit(tokenizer, config, fallback: int = 512) -> int:
    """Use the smallest declared ceiling, ignoring tokenizer sentinels."""
    tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
    candidates = [getattr(tokenizer, "model_max_length", None)]
    for key in ("max_position_embeddings", "max_seq_length", "n_positions", "seq_length"):
        candidates.append(config.get(key) if isinstance(config, dict) else getattr(config, key, None))
    limits = []
    for raw in candidates:
        if raw is None:
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if 0 < value < 1_000_000:
            limits.append(value)
    return min(limits, default=fallback)


def apply_modernbert_attention_compat(model) -> None:
    """Keep ModernBERT padded rows finite on affected mlx-embeddings versions."""
    from importlib.metadata import version

    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "modernbert":
        return
    # Keep the workaround limited to versions with a reproduced failure.
    if version("mlx-embeddings") not in {"0.0.5", "0.1.0"}:
        return
    encoder = getattr(model, "model", None)
    if encoder is not None and hasattr(encoder, "_update_attention_mask"):
        encoder._update_attention_mask = MethodType(_finite_modernbert_attention_masks, encoder)


def _finite_modernbert_attention_masks(encoder, attention_mask):
    import mlx.core as mx

    # Norm weights stay floating point even when token weights are packed.
    dtype = encoder.embeddings.norm.weight.dtype
    # The stock -1e9 becomes -inf in fp16. Fully masked local-attention
    # rows can then return NaN and contaminate other tokens in later layers.
    floor = mx.array(-60000.0, dtype=dtype)
    batch_size, seq_len = attention_mask.shape
    additive = mx.where(attention_mask == 1, 0.0, floor).astype(dtype)
    global_mask = mx.broadcast_to(additive[:, None, None, :], (batch_size, 1, seq_len, seq_len))
    positions = mx.arange(seq_len)
    distance = mx.abs(positions[:, None] - positions[None, :])
    in_window = distance <= encoder.config.local_attention // 2
    local_mask = mx.where(in_window[None, None, :, :], global_mask, floor)
    return global_mask, local_mask
