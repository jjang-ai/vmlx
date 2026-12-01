# SPDX-License-Identifier: Apache-2.0
"""Optimized Apple Silicon runtime for full 770B Lyber HY4 MXFP4 (`model_type='lyber_hy4_text'`).

Includes:
- Custom Metal kernels (`hy4_hc_pre_exact`, `hy4_hc_expand`, `hy4_router_256_g1` /
  `hy4_group_router`, `hy4_moe_combine`, `hy4_indexer_scores_32` / `hy4_indexer_scores`)
- Zero-copy unified latent KV cache (`[kv_latent | k_pe]`) and native causal/sparse SDPA
- Native DFly2 V2 speculative drafter with multi-block self-chaining (`k` up to 12),
  zero-cost rolling suffix lookup (SAM), online EWMA `cycle_ms` self-calibration,
  exact greedy & Leviathan/Chen rejection sampling, and 2-slot lossless in-RAM prefix cache
- Automatic Metal wired working-set limit pinning for ~400 GiB bundles
"""
from __future__ import annotations

from .dfly2 import (
    DFly2Stats,
    HY4PrefixCache,
    Hy4DFly2Drafter,
    RollingSuffixLookup,
    dfly2_generate_tokens,
    load_dfly2_drafter,
)
from .language import Model, ModelArgs
from .runtime import (
    attach_lyber_hy4_runtime,
    ensure_wired_limit,
    generate_lyber_hy4,
    is_lyber_hy4_model,
    stream_lyber_hy4_generate,
)

__all__ = [
    "DFly2Stats",
    "HY4PrefixCache",
    "Hy4DFly2Drafter",
    "Model",
    "ModelArgs",
    "RollingSuffixLookup",
    "attach_lyber_hy4_runtime",
    "dfly2_generate_tokens",
    "ensure_wired_limit",
    "generate_lyber_hy4",
    "is_lyber_hy4_model",
    "load_dfly2_drafter",
    "stream_lyber_hy4_generate",
]
