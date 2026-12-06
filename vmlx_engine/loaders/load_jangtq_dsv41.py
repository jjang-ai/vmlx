# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash (``model_type: deepseek_v41``) loader for the vMLX engine.

V4.1 bundles are JANG affine (per-tensor q2/q3) with a V4-family latent-attention backbone plus
Engram n-gram taps, a vision tower and dSpark MTP heads. The validated batch-1 runtime lives in
``jang_tools.dsv41``; ``jang_tools.dsv4_1.mlx_model.load_deepseek_v41`` builds it and wraps it in the
engine's Model contract (``make_cache`` / ``__call__(input_ids, cache, mask)``). This thin wrapper just
pairs that model with a standard engine tokenizer and keeps the DSV4.1 entry symmetric with
``load_jangtq_dsv4``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Tuple

logger = logging.getLogger(__name__)


def load_jangtq_dsv41_model(model_path: str, *, skip_params_eval: bool = False) -> Tuple[Any, Any]:
    """Return ``(model, tokenizer)`` for a DeepSeek-V4.1-Flash JANG bundle."""
    from jang_tools.dsv4_1.mlx_model import load_deepseek_v41

    model, raw_tokenizer = load_deepseek_v41(model_path, skip_params_eval=skip_params_eval)
    _maybe_load_dsv41_dspark(model, Path(model_path))
    _install_dsv41_fast_hooks(model)

    # A standard engine tokenizer (chat template / eos / detokenizer) over the bundle files.
    tokenizer = None
    for _loader in ("mlx_lm.utils", "mlx_lm.tokenizer_utils"):
        try:
            import importlib

            _mod = importlib.import_module(_loader)
            _fn = getattr(_mod, "load_tokenizer", None)
            if _fn is not None:
                tokenizer = _fn(Path(model_path))
                break
        except Exception as exc:  # pragma: no cover
            logger.debug("DSV4.1 tokenizer via %s failed: %s", _loader, exc)
    if tokenizer is None:
        logger.warning("DSV4.1: standard tokenizer load failed; using the bundle's raw tokenizer")
        tokenizer = raw_tokenizer

    _attach_chat_encoder(tokenizer, Path(model_path))
    return model, tokenizer


_OFF_VALUES = frozenset({"0", "false", "off", "no"})
_ON_VALUES = frozenset({"1", "true", "on", "yes"})


def dsv41_dspark_decision() -> Tuple[bool, str]:
    """Whether a V4.1 bundle's dSpark draft is attached at load, and the reason (logged as the receipt).

    Precedence (highest first):
      1. ``VMLX_DSPARK`` = the serve flag ``--dspark on|off``, which cli.serve exports as ``1`` / ``0`` before the model
         loads. It is the switch every DSpark family reads (dspark/runtime.load_dspark_runtime), so the app's DSpark
         checkbox and ``vmlx serve --dspark`` govern V4.1 like MiniCPM-V-4.7 and MiniMax-M3.1. An explicit choice is
         the user's: ``on`` attaches the draft even when the diagnostic lever below says 0.
      2. ``VMLX_DSV41_DSPARK=0`` (diagnostic lever, V4.1 only): plain AR when no explicit ``--dspark`` was given.
      3. ``--dspark auto`` (the default): attach whenever the bundle ships the draft (``runtime.bundle_has_mtp``).
    Draft depth is never chosen here: the generator's Adaptive governor picks every round's width."""
    import os

    choice = os.environ.get("VMLX_DSPARK", "").strip().lower()
    if choice in _OFF_VALUES:
        return False, "--dspark off (VMLX_DSPARK=0)"
    if choice in _ON_VALUES:
        return True, "--dspark on (VMLX_DSPARK=1)"
    lever = os.environ.get("VMLX_DSV41_DSPARK", "").strip().lower()
    if lever in _OFF_VALUES:
        return False, "VMLX_DSV41_DSPARK=0 (diagnostic lever; --dspark auto)"
    return True, "--dspark auto (bundle draft is used when shipped)"


def _maybe_load_dsv41_dspark(model, bundle: Path) -> None:
    """Load the bundle's self-contained dSpark MTP draft and attach it as ``model._dspark``; the scheduler then serves
    with DSV41DSparkGenerator (speculative decode, Adaptive width). Without ``model._dspark`` it serves the plain
    SingleBatchGenerator (AR). On by default for bundles that ship the draft; ``--dspark off`` (or the diagnostic
    ``VMLX_DSV41_DSPARK=0`` under ``--dspark auto``) serves AR. See ``dsv41_dspark_decision`` for the precedence.
    Loading is additive (the draft is a separate attached module) and the generator still falls back to AR
    per-request for VL turns."""
    import json

    wanted, reason = dsv41_dspark_decision()
    if not wanted:
        logger.info("DSV4.1: dSpark draft not attached: %s; serving AR (SingleBatchGenerator)", reason)
        return
    try:
        cfg = json.loads((bundle / "config.json").read_text())
    except Exception as exc:  # pragma: no cover
        logger.warning("DSV4.1: cannot read config.json for dSpark gate (%s)", exc)
        return
    rt = cfg.get("runtime") if isinstance(cfg.get("runtime"), dict) else {}
    if not rt.get("bundle_has_mtp"):
        logger.info("DSV4.1: bundle advertises no dSpark draft (runtime.bundle_has_mtp); serving AR (%s)", reason)
        return
    try:
        from jang_tools.dsv41.dspark import load_dspark

        runtime = getattr(model, "runtime", None)
        if runtime is None:
            logger.warning("DSV4.1: model wrapper exposes no .runtime; cannot attach dSpark draft")
            return
        ds = load_dspark(str(bundle), runtime.args, runtime.model.embed, runtime.model.head)
        model._dspark = ds
        logger.info("DSV4.1: dSpark MTP draft attached (model._dspark), bs=%s; %s", getattr(ds, "bs", "?"), reason)
    except Exception as exc:  # pragma: no cover
        logger.warning("DSV4.1: dSpark draft load failed (%s); serving AR-only", exc)


def _attach_chat_encoder(tokenizer, bundle: Path) -> None:
    """V4.1 ships a custom prompt encoder (encoding/encoding.py), not an HF chat_template. Attach an
    ``apply_chat_template`` shim that delegates to its ``encode_messages`` so the server's chat path
    (which calls ``renderer.apply_chat_template(messages, enable_thinking=..., tokenize=False)``)
    renders the native thinking/tool format. The module is the one ``dsv41_vl_preprocess`` uses for
    image turns (``chat_encoding.load_bundle_encoding``), so both paths render with the same code."""
    from ..models.deepseek_v4_1.chat_encoding import (
        encoder_effort,
        is_thinking_off_effort,
        load_bundle_encoding,
    )

    if not (bundle / "encoding" / "encoding.py").exists():
        logger.warning("DSV4.1: no encoding/encoding.py in bundle; chat endpoint will need a template")
        return
    try:
        enc = load_bundle_encoding(bundle)
    except Exception as exc:  # pragma: no cover
        logger.warning("DSV4.1: failed to load bundle encoding (%s); chat endpoint unavailable", exc)
        return

    # add_generation_prompt is accepted but not applied: encode_messages always ends a user/tool turn with
    # the assistant rail (`<｜Assistant｜><think>` or `</think>`). That keeps the engine's measured
    # generation-prompt length at 0 for V4.1, which is what its prefix cache needs: the stored state is the
    # exact N-1 prompt boundary (DeepseekV41Cache cannot be trimmed), and N-1 already drops the trailing
    # `<think>` / `</think>` token, so the next turn's history (`<｜Assistant｜></think>answer...`) extends it.
    # thinking_budget (from max_thinking_tokens / budget_tokens) is ignored: V4.1 steers reasoning depth
    # with the numeric reasoning effort only (the server logs that once per request).
    # tool_choice reaches the template kwargs as for every model; the bundle encoder has no tool_choice input, so
    # nothing is rendered for it and the server enforces "required" after generation, as it does for other models.
    def apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=True, reasoning_effort=None, tools=None, **_):
        thinking_on = bool(enable_thinking) and not is_thinking_off_effort(reasoning_effort)
        mode = "thinking" if thinking_on else "chat"
        msgs = [dict(m) for m in messages]
        # V4.1 renders tools natively (render_tools) ONLY inside a system message
        # (encode_messages reads msg["tools"]). The server passes tools here as a
        # kwarg; attach them to a leading system turn so the native DSML tool
        # schema is rendered (otherwise the server injects a generic fallback
        # schema and the model emits a non-DSML call -> 422).
        if tools:
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["tools"] = tools
            else:
                msgs = [{"role": "system", "content": "", "tools": tools}] + msgs
        prompt = enc.encode_messages(msgs, thinking_mode=mode, reasoning_effort=encoder_effort(reasoning_effort))
        if tokenize:
            ids = tokenizer.encode(prompt)  # mlx_lm wrapper -> list[int]; raw tokenizers.Tokenizer -> Encoding
            return list(getattr(ids, "ids", ids))
        return prompt

    # Attach to the wrapper and its inner HF tokenizer so the server's renderer discovery finds it.
    for target in (tokenizer, getattr(tokenizer, "_tokenizer", None), getattr(tokenizer, "tokenizer", None)):
        if target is not None:
            try:
                target.apply_chat_template = apply_chat_template
                # A non-empty marker so any HF-side "chat_template is set" guard passes.
                if getattr(target, "chat_template", None) in (None, ""):
                    target.chat_template = "{# dsv4.1 native encoder #}"
            except Exception:
                pass
    tokenizer._dsv41_encoding = enc  # keep a reference alive


def _dsv41_fast_hooks_enabled() -> bool:
    import os

    return os.environ.get("VMLX_DSV41_FAST_HOOKS", "1").strip().lower() not in _OFF_VALUES


_MARKOV_STEP_PARTIAL_SRC = r"""
    // Grid: (256 * G_BLOCKS, 1, 1), threadgroup: (256, 1, 1).
    // Vectorized 4-col (ushort4 BF16) per thread: 4x fewer head_t loads (~520 GB/s), 100% full-vocab exact!
    //   score = logits_row[v] + dot(me[0..R-1], head_t_bf16[0..R-1, v])
    //   if (HAS_NOISE) score = score * inv_temp[0] + noise_row[v];
    // Reduces (max_val, max_idx) in threadgroup memory -> writes 1 partial per TG!
    const uint tid = thread_index_in_threadgroup;
    const uint bid = threadgroup_position_in_grid.x;
    const uint V = meta[0];
    const uint R = meta[1];
    const uint tiles = meta[2];
    const uint V4 = V >> 2;
    const uint cols4_per_tg = (V4 + tiles - 1u) / tiles;
    const uint v4_0 = bid * cols4_per_tg;
    const uint v4_1 = metal::min(v4_0 + cols4_per_tg, V4);

    threadgroup float s_me[512];
    for (uint r = tid; r < R; r += 256u) {
        s_me[r] = me[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_val = -3.402823466e+38f;
    uint best_idx = 0u;
    const float inv_t = inv_temp[0];
    const device float4* log4 = (const device float4*)logits_row;

    for (uint v4 = v4_0 + tid; v4 < v4_1; v4 += 256u) {
        float4 acc = float4(0.0f);
        const device bfloat* hp = head_t + (size_t)v4 * 4u;
        for (uint r = 0u; r < R; ++r) {
            const float mr = s_me[r];
            const ushort4 h4 = *(const device ushort4*)(hp + (size_t)r * V);
            float4 hv = float4(
                float(as_type<bfloat>(h4.x)),
                float(as_type<bfloat>(h4.y)),
                float(as_type<bfloat>(h4.z)),
                float(as_type<bfloat>(h4.w))
            );
            acc = fma(float4(mr), hv, acc);
        }
        float4 sc = log4[v4] + acc;
        const uint base_v = v4 * 4u;
        if (HAS_NOISE) {
            sc = sc * inv_t + float4(
                noise_row[base_v + 0u], noise_row[base_v + 1u],
                noise_row[base_v + 2u], noise_row[base_v + 3u]
            );
        }
        const float vals[4] = { sc.x, sc.y, sc.z, sc.w };
        for (uint k = 0u; k < 4u; ++k) {
            const float sv = vals[k];
            const uint vi = base_v + k;
            if (sv > best_val || (sv == best_val && vi < best_idx)) {
                best_val = sv;
                best_idx = vi;
            }
        }
    }
    // Handle tail V % 4 != 0 on last TG
    if (bid + 1u == tiles) {
        const uint tail_v = V4 * 4u + tid;
        if (tail_v < V) {
            float acc = 0.0f;
            for (uint r = 0u; r < R; ++r) {
                acc = fma(s_me[r], float(head_t[(size_t)r * V + tail_v]), acc);
            }
            float sc = logits_row[tail_v] + acc;
            if (HAS_NOISE) sc = sc * inv_t + noise_row[tail_v];
            if (sc > best_val || (sc == best_val && tail_v < best_idx)) {
                best_val = sc;
                best_idx = tail_v;
            }
        }
    }

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];
    tg_val[tid] = best_val;
    tg_idx[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = tg_val[tid + stride];
            uint oi = tg_idx[tid + stride];
            if (ov > tg_val[tid] || (ov == tg_val[tid] && oi < tg_idx[tid])) {
                tg_val[tid] = ov;
                tg_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        p_val[bid] = tg_val[0];
        p_idx[bid] = tg_idx[0];
    }
"""

_MARKOV_STEP_FINISH_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint tiles = meta[2];
    float best_val = -3.402823466e+38f;
    uint best_idx = 0u;
    for (uint i = tid; i < tiles; i += 256u) {
        float v = p_val[i];
        uint id = p_idx[i];
        if (v > best_val || (v == best_val && id < best_idx)) {
            best_val = v;
            best_idx = id;
        }
    }
    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];
    tg_val[tid] = best_val;
    tg_idx[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = tg_val[tid + stride];
            uint oi = tg_idx[tid + stride];
            if (ov > tg_val[tid] || (ov == tg_val[tid] && oi < tg_idx[tid])) {
                tg_val[tid] = ov;
                tg_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_tok[0] = int(tg_idx[0]);
    }
"""

_MARKOV_KERNELS: dict[bool, Any] = {}
_MARKOV_FINISH_KERNEL: Any = None
_MARKOV_HEAD_BF16_CACHE: dict[int, tuple[tuple[int, ...], Any]] = {}
_MARKOV_META_CACHE: dict[tuple[int, int, int], Any] = {}
_MARKOV_ZERO_NOISE: Any = None


def _dsv41_markov_step_argmax(logits_row, me, head_t_bf16, noise_row=None, inv_temp: float = 1.0):
    """Single-step fused Metal Markov argmax (zero [vocab] DRAM write/read, BF16 head_t)."""
    import mlx.core as mx

    global _MARKOV_FINISH_KERNEL, _MARKOV_ZERO_NOISE
    has_noise = noise_row is not None
    if has_noise not in _MARKOV_KERNELS:
        _MARKOV_KERNELS[has_noise] = mx.fast.metal_kernel(
            name=f"vmlx_dsv41_markov_part_n{int(has_noise)}",
            input_names=["logits_row", "me", "head_t", "noise_row", "inv_temp", "meta"],
            output_names=["p_val", "p_idx"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=_MARKOV_STEP_PARTIAL_SRC,
            ensure_row_contiguous=True,
        )
    if _MARKOV_FINISH_KERNEL is None:
        _MARKOV_FINISH_KERNEL = mx.fast.metal_kernel(
            name="vmlx_dsv41_markov_finish",
            input_names=["p_val", "p_idx", "meta"],
            output_names=["out_tok"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=_MARKOV_STEP_FINISH_SRC,
            ensure_row_contiguous=True,
        )
    R, V = int(head_t_bf16.shape[0]), int(head_t_bf16.shape[1])
    tiles = min(256, max(1, (V + 511) // 512))
    mkey = (V, R, tiles)
    meta = _MARKOV_META_CACHE.get(mkey)
    if meta is None:
        meta = mx.array([V, R, tiles], dtype=mx.uint32)
        _MARKOV_META_CACHE[mkey] = meta
    inv_arr = mx.array([float(inv_temp)], dtype=mx.float32)
    if has_noise:
        noise_in = noise_row.astype(mx.float32)
    else:
        if _MARKOV_ZERO_NOISE is None:
            _MARKOV_ZERO_NOISE = mx.zeros((1,), dtype=mx.float32)
        noise_in = _MARKOV_ZERO_NOISE
    p_val, p_idx = _MARKOV_KERNELS[has_noise](
        inputs=[logits_row.astype(mx.float32), me.astype(mx.float32), head_t_bf16, noise_in, inv_arr, meta],
        template=[("HAS_NOISE", int(has_noise))],
        grid=(tiles * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(tiles,), (tiles,)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    return _MARKOV_FINISH_KERNEL(
        inputs=[p_val, p_idx, meta],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def _install_dsv41_fast_hooks(model) -> None:
    """Attach zero-pin-breaking runtime megakernel hooks to DeepSeek-V4.1:
      1. Enable JANGT fast_decode v4 on BOTH backbone and DSpark 3 MTP stages.
      2. Unified M5 MPP gather-free Sparse MLA (dsv41_sparse_mla_nax) on BOTH prefill (S > 8) AND
         decode/verify (S = 1..16) + DSparkAttention.attend.
      3. Fused mHC prefill (dsv41_mhc_prefill: mix_norm + fused post_mix_norm + post) on Block.__call__ (S > 8).
      4. Decode/verify DSA indexer (S=1..16) -> fused multi-row M5 MPP dsa_decode_index_scores.
      5. Fused DSparkStage (hc_mix_decode/hc_boundary_decode) + DSparkMoE (router_logits/route_decode) +
         vectorized ushort4 BF16 Markov argmax.
      6. Auto-tuned B=1 MxLinear (prefer MLX 0.33+ M5 NAX mxfp8 when faster than fp8_rows_qmv; keep
         fp8_rows_qmv for batched grouped_qmm wo_a).
      7. DSparkRunner.prefill (conditional mx.clear_cache) + DSparkRunner.decode_stream (k==0 commit_prefix
         no-refeed, carry truth[k] to kill duplicate 129K argmax/sync, confidence-guided optimal W*,
         and non-locking adaptive governor).
      8. Parallel Engram NVMe prefetch (removed serial after=prev chain).
    """
    if not _dsv41_fast_hooks_enabled():
        return
    import math
    import os
    import time
    import mlx.core as mx
    import mlx.nn as nn

    # 1. Enable JANGT fast_decode v4 on backbone + DSpark 3 MTP stages
    try:
        from vmlx_engine.jangt.switch import enable_fast_decode_default

        rt = getattr(model, "runtime", None)
        n_bb = enable_fast_decode_default(rt.model) if rt is not None and hasattr(rt, "model") else 0
        ds_mod = getattr(model, "_dspark", None)
        n_ds = enable_fast_decode_default(ds_mod) if ds_mod is not None else 0
        if n_bb or n_ds:
            logger.info("DSV4.1: enabled JANGT fast_decode v4 default (backbone=%d, dspark=%d units)", n_bb, n_ds)
        # 1b. When fast_decode v4 is active on the backbone and the user did not explicitly pin
        # VMLX_JANGT_FUSED_MOE=1, bypass the legacy v3 jangt_fused_moe at S=1 so S=1 AR runs
        # fast_decode v4 + MLX 0.33+ mxfp8 shared experts (-1.1 ms/token on M5 Ultra).
        import jang_tools.dsv41.model as _dm_fm

        if n_bb > 0 and not getattr(_dm_fm.jangt_fused_moe, "_vmlx_fast_bypass", False):
            orig_fused_moe = _dm_fm.jangt_fused_moe

            def _fast_jangt_fused_moe(xf, idx, w, experts, shared, limit):
                explicit = os.environ.get("VMLX_JANGT_FUSED_MOE", "").strip().lower()
                if explicit not in _ON_VALUES and getattr(experts, "_jangt_fast_default", False):
                    return None
                return orig_fused_moe(xf, idx, w, experts, shared, limit)

            _fast_jangt_fused_moe._vmlx_fast_bypass = True
            _dm_fm.jangt_fused_moe = _fast_jangt_fused_moe
    except Exception as exc:
        logger.debug("DSV4.1: fast_decode default hook skipped: %s", exc)

    # 2. Patch jang_tools.dsv41.model.Indexer.select for decode/verify S=1..16 (multi-row M5 MPP!)
    try:
        import jang_tools.dsv41.model as dm
        from vmlx_engine.metal.dsa_index_scores import dsa_decode_index_scores

        if not getattr(dm.Indexer.select, "_vmlx_dsa_decode_patched", False):
            orig_select = dm.Indexer.select

            def _fast_select(self, x, qr, start_pos, rope, shared):
                B, S, _ = x.shape
                r = self.ratio
                T = (start_pos + S) // r
                if (
                    B == 1
                    and 1 <= S <= 16
                    and T >= 32
                    and mx.default_device() == mx.gpu
                    and mx.metal.is_available()
                ):
                    q = self.wq_b(qr).reshape(B, S, self.n_heads, self.head_dim)
                    q = rope(q, (start_pos, 1))[0].astype(mx.bfloat16)  # [S, h, d]
                    index_k = shared.view(shared.index_k, T)[0].astype(mx.bfloat16)  # [T, d]
                    w = (self.weights_proj(x) * (self.head_dim ** -0.5 * self.n_heads ** -0.5))[0]  # [S, h]
                    sc_fused = dsa_decode_index_scores(q[None], index_k[None], w[None], 1.0)
                    if sc_fused is not None:
                        sc = sc_fused[0]  # [S, T] fp32
                        k = min(self.topk, T)
                        lens = ((start_pos + mx.arange(0, S) + 1) // r)[:, None]
                        sc = mx.where(mx.arange(T)[None] >= lens, -mx.inf, sc)
                        if self.is_candidate_source:
                            shared.candidates = dm.select_candidate_blocks(
                                sc, lens, self.cand_blocks, self.cand_size
                            )
                        elif self.uses_candidates:
                            sc = mx.where(shared.candidates, sc, -mx.inf)
                        idx = None
                        try:
                            from vmlx_engine.metal.radix_topk import metal_radix_topk

                            idx = metal_radix_topk(sc, k)
                        except Exception:
                            idx = None
                        if idx is None:
                            idx = dm.topk_indices(sc, k)
                        return mx.where(idx < lens, idx, -1).astype(mx.int32)[None]
                return orig_select(self, x, qr, start_pos, rope, shared)

            _fast_select._vmlx_dsa_decode_patched = True
            dm.Indexer.select = _fast_select
            logger.info("DSV4.1: enabled fused decode/verify DSA indexer hook (S=1..16, M5 MPP + M1-M4)")
    except Exception as exc:
        logger.debug("DSV4.1: DSA decode indexer hook skipped: %s", exc)

    # 3. Unified M5 MPP Gather-Free Sparse MLA on Attention._core (prefill + decode/verify!) & DSparkAttention.attend
    try:
        import jang_tools.dsv41.model as dm
        from vmlx_engine.metal.dsv41_mla_nax import dsv41_sparse_mla_nax, mla_sparse_available

        if mla_sparse_available() and not getattr(dm.Attention._core, "_vmlx_mla_nax_patched", False):
            orig_core = dm.Attention._core

            def _fast_core(self, x, qr, q, kv, start, cache, shared):
                S = x.shape[1]
                win = self.window
                prev = cache.window
                raw = kv if prev is None else mx.concatenate([prev, kv], axis=1)
                base = start - (0 if prev is None else prev.shape[1])
                K = min(win, start + S)
                wpos = (start + mx.arange(S))[:, None] - (K - 1) + mx.arange(K)[None]
                widx = mx.where(wpos < 0, -1, wpos - base)[None].astype(mx.int32)
                cache.window = raw[:, -win:]
                if shared.capture:
                    cache.verify_kv = (start, kv)

                T = 0
                cidx = None
                if self.ratio:
                    T, cidx = self._compressed(x, qr, start, cache, shared)

                if (not T or isinstance(shared.compress_kv, dm.QuantGrowBuffer)) and q.dtype == mx.bfloat16:
                    pool = shared.compress_kv
                    pool_t = (pool.wq[0], pool.scales[0], pool.biases[0]) if T else None
                    o = dsv41_sparse_mla_nax(
                        q[0], raw[0].astype(mx.bfloat16), widx[0],
                        cidx[0] if T else None, pool_t,
                        self.attn_sink, self.scale, dm.GROUP_SIZE,
                    )
                    if o is not None:
                        return o[None]

                # Fallback when MLA NAX declines (e.g. non-BF16 or unexpected dim)
                if dm.ATTN_SPLIT and S <= dm.GATHER_MAX_QUERIES and (not T or isinstance(shared.compress_kv, dm.QuantGrowBuffer)) and dm._attn_split_ok():
                    from jang_tools.dsv41.metal_decode import attend_decode
                    pool = shared.compress_kv
                    o = attend_decode(q[0], raw[0], widx[0], cidx[0] if T else None,
                                      (pool.wq[0], pool.scales[0], pool.biases[0]) if T else None,
                                      self.attn_sink, self.scale, dm.GROUP_SIZE)
                    if o is not None:
                        return o[None]
                if T:
                    raw, widx = dm.append_compressed_rows(raw, widx, cidx, shared.compress_kv, T, shared,
                                                          gather=S <= dm.GATHER_MAX_QUERIES)
                return dm.sparse_attention(q, raw, self.attn_sink, widx, self.scale)

            _fast_core._vmlx_mla_nax_patched = True
            dm.Attention._core = _fast_core
            logger.info("DSV4.1: enabled M5 MPP gather-free Sparse MLA hook (prefill + verify + AR)")
    except Exception as exc:
        logger.debug("DSV4.1: MLA NAX hook skipped: %s", exc)

    # 4. Fused mHC Prefill (mix_norm + fused post_mix_norm + post) on dm.Block.__call__ (S > 8)
    try:
        import jang_tools.dsv41.model as dm
        from vmlx_engine.metal.dsv41_mhc_prefill import (
            dsv41_mhc_mix_norm_prefill,
            dsv41_mhc_post_mix_norm_prefill,
            dsv41_mhc_post_prefill,
            dsv41_mhc_prefill_enabled,
        )

        if dsv41_mhc_prefill_enabled() and not getattr(dm.Block.__call__, "_vmlx_mhc_prefill_patched", False):
            orig_block_call = dm.Block.__call__

            def _fast_block_call(self, x, segs, pre_mix, image_mask=None):
                if (
                    x.shape[0] == 1
                    and x.shape[1] > dm.GATHER_MAX_QUERIES
                    and self.hc == 4
                    and x.dtype in (mx.bfloat16, mx.float16)
                ):
                    st1 = dsv41_mhc_mix_norm_prefill(
                        x, pre_mix, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                        self.attn_norm.weight, self.attn_norm.eps, self.eps, self.hc_eps, self.iters,
                    )
                    if st1 is not None:
                        a_pre, a_post, a_comb, xin_a = st1
                        h_a = self.attn(xin_a, segs)
                        st2 = dsv41_mhc_post_mix_norm_prefill(
                            h_a, x, a_post, a_comb, a_pre,
                            self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
                            self.ffn_norm.weight, self.ffn_norm.eps, self.eps, self.hc_eps, self.iters,
                        )
                        if st2 is not None:
                            x_mid, f_pre, f_post, f_comb, xin_f = st2
                            h_f = self.moe(xin_f, image_mask)
                            x_out = dsv41_mhc_post_prefill(h_f, x_mid, f_post, f_comb)
                            if x_out is not None:
                                return x_out, f_pre
                return orig_block_call(self, x, segs, pre_mix, image_mask)

            _fast_block_call._vmlx_mhc_prefill_patched = True
            dm.Block.__call__ = _fast_block_call
            logger.info("DSV4.1: enabled fused mHC prefill hook (mix_norm + post_mix_norm + post)")

        # 4b. Fused prefill router (FP32 logits + 1-dispatch Metal sqrt-softplus-bias-topk-norm) for S > 8
        from vmlx_engine.metal.dsv41_mhc_prefill import dsv41_route_topk_prefill

        if not getattr(dm.Block.moe, "_vmlx_prefill_router_patched", False):
            orig_block_moe = dm.Block.moe

            def _fast_block_moe(self, x, image_mask=None):
                B, S, D = x.shape
                xf = x.reshape(-1, D)
                if (
                    xf.shape[0] > dm.GATHER_MAX_QUERIES
                    and self.capture is None
                    and xf.dtype in (mx.bfloat16, mx.float16, mx.float32)
                    and hasattr(self.ffn.gate, "weight")
                    and self.ffn.gate.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
                ):
                    g = self.ffn.gate
                    gw = g.weight if g.weight.dtype == mx.float32 else g.weight.astype(mx.float32)
                    logits = (xf if xf.dtype == mx.float32 else xf.astype(mx.float32)) @ gw.T
                    bias = g.bias if image_mask is None else mx.where(image_mask.reshape(-1, 1), g.bias_vl, g.bias)
                    routed = dsv41_route_topk_prefill(
                        logits, bias, self.topk, float(self.route_scale), bool(self.norm_topk)
                    )
                    if routed is not None:
                        idx, w = routed
                        sw = self.ffn.experts
                        if getattr(sw, "is_jangt", False):
                            return self._shared(xf, sw.routed(xf, idx, w).astype(mx.float32)).astype(x.dtype).reshape(B, S, D)
                return orig_block_moe(self, x, image_mask)

            _fast_block_moe._vmlx_prefill_router_patched = True
            dm.Block.moe = _fast_block_moe
            logger.info("DSV4.1: enabled fused prefill router hook (FP32 logits + Metal top-k)")
    except Exception as exc:
        logger.debug("DSV4.1: mHC prefill hook skipped: %s", exc)

    # 5. Auto-tuned B=1 MxLinear (use MLX 0.33+ M5 NAX mxfp8 when faster than fp8_rows_qmv; keep FP8_ROWS for grouped wo_a)
    try:
        import jang_tools.dsv41.model as dm
        from vmlx_engine.metal.fp8_rows_qmv import fp8_rows_qmv

        if (
            os.environ.get("VMLX_DSV41_AUTOTUNE_MXFP8", "1").strip().lower() not in _OFF_VALUES
            and hasattr(dm, "MxLinear")
            and not getattr(dm.MxLinear.__call__, "_vmlx_mxfp8_autotuned", False)
            and mx.default_device() == mx.gpu
        ):
            k1, k2 = mx.random.split(mx.random.key(99), 2)
            xp = mx.random.normal((1, 6, 8192), key=k1).astype(mx.bfloat16)
            wp = mx.random.normal((5120, 8192), key=k2).astype(mx.bfloat16)
            wqp, scp = mx.quantize(wp, group_size=32, bits=8, mode="mxfp8")
            mx.eval(xp, wqp, scp)
            for _ in range(2):
                mx.eval(fp8_rows_qmv(xp, wqp, scp))
                mx.eval(mx.quantized_matmul(xp, wqp, scp, None, transpose=True, group_size=32, bits=8, mode="mxfp8"))
            mx.synchronize()
            t_qmv = []
            for _ in range(3):
                t0 = time.perf_counter()
                mx.eval(fp8_rows_qmv(xp, wqp, scp)); mx.synchronize()
                t_qmv.append(time.perf_counter() - t0)
            t_nax = []
            for _ in range(3):
                t0 = time.perf_counter()
                mx.eval(mx.quantized_matmul(xp, wqp, scp, None, transpose=True, group_size=32, bits=8, mode="mxfp8")); mx.synchronize()
                t_nax.append(time.perf_counter() - t0)
            med_qmv, med_nax = sorted(t_qmv)[1], sorted(t_nax)[1]
            if med_nax < med_qmv * 0.95:
                def _fast_mxlinear_call(self, x):
                    return nn.QuantizedLinear.__call__(self, x)

                _fast_mxlinear_call._vmlx_mxfp8_autotuned = True
                dm.MxLinear.__call__ = _fast_mxlinear_call
                logger.info(
                    "DSV4.1: auto-tuned B=1 MxLinear -> MLX native mxfp8 NAX (%.3f vs %.3f ms @ M=6; grouped wo_a keeps fp8_rows_qmv)",
                    med_nax * 1000.0, med_qmv * 1000.0,
                )
    except Exception as exc:
        logger.debug("DSV4.1: MxLinear autotune skipped: %s", exc)

    # 6. DSpark Stage / Attention / MoE / Markov Megakernel Hooks
    try:
        import jang_tools.dsv41.dspark as ds
        import jang_tools.dsv41.model as dm
        import jang_tools.dsv41.metal_decode as md
        from vmlx_engine.metal.dsv41_mla_nax import dsv41_sparse_mla_nax, mla_nax_available

        # 6a. Vectorized ushort4 BF16 Markov argmax
        if not getattr(ds.markov_chain, "_vmlx_markov_patched", False):
            orig_markov = ds.markov_chain

            def _fast_markov_chain(logits, markov_embed, head_t, seed_tok, noise=None, inv_temp=1.0):
                if (
                    mx.default_device() == mx.gpu
                    and mx.metal.is_available()
                    and head_t.ndim == 2
                    and int(head_t.shape[0]) <= 512
                ):
                    hid = id(head_t)
                    hshape = tuple(head_t.shape)
                    cached = _MARKOV_HEAD_BF16_CACHE.get(hid)
                    if cached is not None and cached[0] == hshape:
                        h_bf16 = cached[1]
                    else:
                        h_bf16 = head_t if head_t.dtype == mx.bfloat16 else head_t.astype(mx.bfloat16)
                        mx.eval(h_bf16)
                        if len(_MARKOV_HEAD_BF16_CACHE) > 8:
                            _MARKOV_HEAD_BF16_CACHE.clear()
                        _MARKOV_HEAD_BF16_CACHE[hid] = (hshape, h_bf16)
                    tok = mx.array([int(seed_tok)], dtype=mx.int32)
                    toks, membeds = [], []
                    for i in range(int(logits.shape[0])):
                        me = mx.take(markov_embed, tok, axis=0)[0].astype(mx.float32)
                        n_row = noise[i] if noise is not None else None
                        tok = _dsv41_markov_step_argmax(logits[i], me, h_bf16, n_row, float(inv_temp))
                        toks.append(tok)
                        membeds.append(me)
                    return mx.concatenate(toks), mx.stack(membeds, axis=0)
                return orig_markov(logits, markov_embed, head_t, seed_tok, noise=noise, inv_temp=inv_temp)

            _fast_markov_chain._vmlx_markov_patched = True
            ds.markov_chain = _fast_markov_chain
            if hasattr(ds, "DSpark") and not getattr(ds.DSpark._markov_head_t, "_vmlx_bf16_patched", False):
                def _fast_markov_head_t(self):
                    last = self.stages[-1]
                    cached = getattr(self, "_markov_head_t_cache", None)
                    if cached is None or cached[0] is not last.markov_head:
                        t = mx.contiguous(last.markov_head.astype(mx.bfloat16).T)
                        mx.eval(t)
                        cached = (last.markov_head, t)
                        object.__setattr__(self, "_markov_head_t_cache", cached)
                    return cached[1]

                _fast_markov_head_t._vmlx_bf16_patched = True
                ds.DSpark._markov_head_t = _fast_markov_head_t

        # 6b. Fused DSparkAttention.attend via gather-free sparse MLA (M5 MPP + M1-M4 Metal 3)
        if mla_sparse_available() and hasattr(ds, "DSparkAttention") and not getattr(ds.DSparkAttention.attend, "_vmlx_mla_patched", False):
            orig_ds_attend = ds.DSparkAttention.attend

            def _fast_ds_attend(self, x, positions):
                B, bs, _ = x.shape
                if B == 1 and x.dtype == mx.bfloat16 and self.head_dim == 512 and self.n_heads % 16 == 0:
                    qr = self.q_norm(self.wq_a(x))
                    q = self._rope(self.wq_b(qr).reshape(B, bs, self.n_heads, self.head_dim), positions)
                    kv = self._rope(self.kv_norm(self.wkv(x)), positions)
                    win = self.window.view()
                    full = mx.concatenate([win, kv], axis=1) if win is not None else kv
                    L = int(full.shape[1])
                    idxs = mx.broadcast_to(mx.arange(L, dtype=mx.int32)[None, :], (bs, L))
                    o = dsv41_sparse_mla_nax(
                        q[0].astype(mx.bfloat16), full[0].astype(mx.bfloat16), idxs,
                        None, None, self.attn_sink, self.scale, dm.GROUP_SIZE,
                    )
                    if o is not None:
                        o = self._rope(o[None], positions, inverse=True).astype(mx.bfloat16)
                        o = o.reshape(bs, self.n_groups, -1)
                        if isinstance(self.wo_a, nn.Module):
                            o = dm.grouped_qmm(o.transpose(1, 0, 2), self.wo_a, self.n_groups, self.o_lora_rank).transpose(1, 0, 2)
                        else:
                            o = mx.einsum("sgd,grd->sgr", o, self.wo_a)
                        return self.wo_b(o.reshape(1, bs, -1))
                return orig_ds_attend(self, x, positions)

            _fast_ds_attend._vmlx_mla_patched = True
            ds.DSparkAttention.attend = _fast_ds_attend

        # 6c. Fused DSparkStage.forward via metal_decode hc_mix_decode + hc_boundary_decode + hc_post_decode
        if hasattr(ds, "DSparkStage") and not getattr(ds.DSparkStage.forward, "_vmlx_hc_patched", False):
            orig_stage_fwd = ds.DSparkStage.forward

            def _fast_stage_fwd(self, x, pre_mix, positions):
                if x.shape[0] == 1 and x.shape[1] <= md.MAX_ROWS and self.hc == 4 and x.dtype == mx.bfloat16:
                    S = x.shape[1]
                    xs = x[0]
                    m1 = md.hc_mix_decode(xs, self.hc_attn_fn)
                    if m1 is not None:
                        b1 = md.hc_boundary_decode(
                            m1[0], m1[1], pre_mix.reshape(S, 4),
                            self.hc_attn_scale, self.hc_attn_base,
                            self.attn_norm.weight, self.attn_norm.eps, self.eps, self.hc_eps, self.iters,
                        )
                        if b1 is not None:
                            xin_a, a_pre, a_post, a_comb = b1
                            h_a = self.attn.attend(xin_a[None], positions)[0]
                            m2 = md.hc_mix_decode(m1[0], self.hc_ffn_fn, h_a, a_post, a_comb)
                            if m2 is not None:
                                b2 = md.hc_boundary_decode(
                                    m2[0], m2[1], a_pre,
                                    self.hc_ffn_scale, self.hc_ffn_base,
                                    self.ffn_norm.weight, self.ffn_norm.eps, self.eps, self.hc_eps, self.iters,
                                )
                                if b2 is not None:
                                    xin_f, f_pre, f_post, f_comb = b2
                                    h_f = self.moe(xin_f[None])[0]
                                    xs_out = md.hc_post_decode(h_f, m2[0], f_post, f_comb)
                                    if xs_out is not None:
                                        return xs_out[None], f_pre[None]
                return orig_stage_fwd(self, x, pre_mix, positions)

            _fast_stage_fwd._vmlx_hc_patched = True
            ds.DSparkStage.forward = _fast_stage_fwd

        # 6d. Fused DSparkMoE.__call__ via metal_decode router_logits + route_decode
        if hasattr(ds, "DSparkMoE") and not getattr(ds.DSparkMoE.__call__, "_vmlx_router_patched", False):
            orig_ds_moe = ds.DSparkMoE.__call__

            def _fast_ds_moe(self, x):
                B, S, D = x.shape
                xf = x.reshape(-1, D)
                if xf.shape[0] <= md.MAX_ROWS and xf.dtype == mx.bfloat16:
                    logits = md.router_logits(xf, self.gate_w)
                    if logits is not None:
                        routed = md.route_decode(logits, self.gate_bias, self.topk, float(self.route_scale), bool(self.norm_topk))
                        if routed is not None:
                            idx, w = routed
                            lim = self.lim
                            if hasattr(self, "experts"):
                                y = self.experts.routed(xf, idx, w).astype(mx.float32)
                            else:
                                y = self._routed_affine(xf, idx, w)
                            sg = self.sw1(xf).astype(mx.float32)
                            su = self.sw3(xf).astype(mx.float32)
                            if lim > 0:
                                su = mx.clip(su, -lim, lim)
                                sg = mx.minimum(sg, lim)
                            y = y + self.sw2((nn.silu(sg) * su).astype(mx.bfloat16)).astype(mx.float32)
                            return y.astype(x.dtype).reshape(B, S, D)
                return orig_ds_moe(self, x)

            _fast_ds_moe._vmlx_router_patched = True
            ds.DSparkMoE.__call__ = _fast_ds_moe
            logger.info("DSV4.1: enabled fused DSpark stage (HC boundary + MLA NAX + router + ushort4 Markov)")
    except Exception as exc:
        logger.debug("DSV4.1: DSpark stage hooks skipped: %s", exc)

    # 7. DSparkRunner.prefill (conditional clear_cache) + DSparkRunner.decode_stream (k==0 no-refeed,
    #    carry truth[k] to kill duplicate argmax/sync, confidence-guided W*, non-locking governor)
    try:
        import jang_tools.dsv41.dspark as ds

        if hasattr(ds, "DSparkRunner") and not getattr(ds.DSparkRunner.decode_stream, "_vmlx_turbo_patched", False):
            orig_prefill = ds.DSparkRunner.prefill

            def _turbo_prefill(self, *args, clear_cache=True, **kwargs):
                # Avoid unconditional mx.clear_cache() slab-thrash when plenty of allocator headroom exists.
                eff_clear = bool(clear_cache)
                if eff_clear and os.environ.get("VMLX_DSV41_CONDITIONAL_CLEAR_CACHE", "1").strip().lower() not in _OFF_VALUES:
                    try:
                        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
                        gc_line = int(0.95 * int(info["max_recommended_working_set_size"]))
                        active = int((getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory)())
                        cache = int((getattr(mx, "get_cache_memory", None) or mx.metal.get_cache_memory)())
                        if gc_line > 0 and (active + cache) < int(0.86 * gc_line):
                            eff_clear = False
                    except Exception:
                        pass
                return orig_prefill(self, *args, clear_cache=eff_clear, **kwargs)

            _turbo_prefill._vmlx_turbo_patched = True
            ds.DSparkRunner.prefill = _turbo_prefill

            def _turbo_decode_stream(self, sess, pending, c, max_new, eos_ids=(), stats=None, sampler=None):
                m, ds_head = self.m, self.ds
                n_emitted = n_steps = n_drafted = n_accepted = n_spec = n_ar = 0
                eos_ids = set(int(e) for e in eos_ids)
                accept_ema = 1.0
                # Respect monkeypatched ds._Governor.choose (unit tests), while reducing blind AR lockout 16 -> 4!
                eff_probe = min(int(self.probe_every), 4) if int(self.probe_every) == 16 else int(self.probe_every)
                gov = ds._Governor(eff_probe, self.ar_probe_every, self.ema_alpha) if self.adaptive else None
                last = None
                # Confidence-head calibration & online marginal verify cost model (Rule 0: adaptive width 1..bs)
                conf_bias = 0.0
                bw_scale = 1.0
                try:
                    from vmlx_engine.chip_caps import get_chip_caps

                    bw_gbs = float(get_chip_caps().bandwidth_gbs or 614.0)
                    bw_scale = max(0.35, min(2.0, 614.0 / max(bw_gbs, 200.0)))
                except Exception:
                    bw_scale = 1.0
                t_base_ms = 33.5 * bw_scale
                t_row_ms = 3.8 * bw_scale
                cached_p0 = None  # truth[k] carried from previous verify -> skips duplicate 129K argmax + sync!
                vocab = None
                seen_widths = set()

                def _rec():
                    if stats is not None:
                        stats.update(
                            steps=n_steps, drafted=n_drafted, accepted=n_accepted, emitted=n_emitted,
                            spec_steps=n_spec, ar_steps=n_ar,
                        )
                        if gov is not None:
                            stats.update(spec_s_per_tok=gov.spec, ar_s_per_tok=gov.ar)

                while n_emitted < max_new:
                    n_steps += 1
                    G = None
                    if cached_p0 is not None:
                        p0 = cached_p0
                        cached_p0 = None
                        if sampler is not None:
                            vocab = vocab or int(pending.shape[-1])
                    elif sampler is not None:
                        vocab = vocab or int(pending.shape[-1])
                        G = sampler.noise(c + 1, 1, vocab)
                        p0 = int(sampler.pick(pending.reshape(1, -1), G[0:1])[0])
                    else:
                        p0 = self._greedy(pending)

                    now = self.clock()
                    if gov is not None and last is not None:
                        dt_prev = now - last[2]
                        # Guard against cold-JIT Metal kernel compile spikes (on first encounter of each width W)
                        # poisoning the governor into blind AR!
                        was_jit = (
                            last[0] == "spec"
                            and (
                                dt_prev > 0.25
                                or (len(last) > 3 and last[3])
                            )
                        )
                        if not was_jit:
                            gov.record(last[0], dt_prev, last[1])
                    mode = gov.choose() if gov is not None else "spec"
                    if mode == "ar":
                        n_ar += 1
                        plog, pmh = m.forward([p0], sess, all_logits=False, return_hidden=True)
                        ds_head.seed_windows(pmh[None], range(c + 1, c + 2))
                        c += 1
                        pending = plog
                        cached_p0 = None
                        last = ("ar", 1, now)
                        yield p0
                        n_emitted += 1
                        if (eos_ids and p0 in eos_ids) or n_emitted >= max_new:
                            _rec()
                            return
                        continue

                    n_spec += 1
                    bs_max = int(ds_head.bs)
                    if sampler is not None:
                        # G_spec covers positions c+2 .. c+2+bs_max (length bs_max + 1)
                        G_spec = sampler.noise(c + 2, 1 + bs_max, vocab)
                        draft_ids, conf = ds_head.draft(p0, c, noise=G_spec[:bs_max], temperature=sampler.temperature)
                    else:
                        G_spec = None
                        draft_ids, conf = ds_head.draft(p0, c)

                    W = int(self.width)
                    conf_vals = None
                    if self.adaptive and conf is not None:
                        try:
                            cv = [float(v) for v in conf.tolist()]
                            # Only use confidence selector when conf has real signal (not constant dummy ones in tests)
                            if len(cv) >= W and (max(cv[:W]) - min(cv[:W]) > 1e-4):
                                conf_vals = cv
                                best_w, best_cpt = 1, 1e9
                                surv = 1.0
                                exp_emit = 1.0
                                for w_cand in range(1, W + 1):
                                    z = max(-12.0, min(12.0, cv[w_cand - 1] + conf_bias))
                                    p_j = 1.0 / (1.0 + math.exp(-z))
                                    surv *= p_j
                                    exp_emit += surv
                                    cpt = (t_base_ms + w_cand * t_row_ms) / exp_emit
                                    if cpt < best_cpt:
                                        best_cpt = cpt
                                        best_w = w_cand
                                W = best_w
                            else:
                                W = max(1, min(W, round(W * accept_ema)))
                        except Exception:
                            W = max(1, min(W, round(W * accept_ema)))
                    elif self.adaptive:
                        W = max(1, min(W, round(W * accept_ema)))

                    feed = [p0] + draft_ids[1 : 1 + W]
                    n_drafted += W
                    ck = sess.checkpoint()
                    t_v0 = self.clock()
                    vlog, vmh = m.forward(feed, sess, all_logits=True, return_hidden=True, **self._capture_kw)
                    if sampler is not None:
                        truth = [int(x) for x in sampler.pick(vlog, G_spec[: 1 + W]).tolist()]
                    else:
                        truth = [int(x) for x in mx.argmax(vlog, axis=-1).tolist()]
                    t_v_ms = (self.clock() - t_v0) * 1000.0
                    # Gently track per-verify marginal cost (ignore >250ms cold compiles)
                    if 5.0 < t_v_ms < 250.0:
                        pred_ms = t_base_ms + W * t_row_ms
                        err_ms = t_v_ms - pred_ms
                        t_base_ms = max(8.0, min(120.0, t_base_ms + 0.08 * err_ms))
                        if W > 1:
                            t_row_ms = max(0.5, min(15.0, t_row_ms + 0.02 * err_ms))

                    k = 0
                    for j in range(W):
                        if draft_ids[1 + j] == truth[j]:
                            k += 1
                        else:
                            break
                    n_accepted += k
                    accept_ema = 0.7 * accept_ema + 0.3 * (k / max(1, W))
                    # Online logistic calibration of confidence head bias
                    if conf_vals is not None:
                        for j in range(min(W, k + 1)):
                            y_j = 1.0 if j < k else 0.0
                            z = max(-12.0, min(12.0, conf_vals[j] + conf_bias))
                            p_j = 1.0 / (1.0 + math.exp(-z))
                            conf_bias = max(-2.5, min(2.5, conf_bias + 0.05 * (y_j - p_j)))

                    # Termination check (EOS or max_new reached within this block)
                    # Note: with _capture_kw, even k == 0 emits [p0] without a second backbone forward!
                    emit_all = [p0] + draft_ids[1 : 1 + k] + ([truth[k]] if (k < W and not self._capture_kw) else [])
                    end = next((i + 1 for i, t in enumerate(emit_all) if eos_ids and t in eos_ids), len(emit_all))
                    end = min(end, max(1, max_new - n_emitted))
                    if end < len(emit_all) or (k == W and end < W + 1):
                        emit = emit_all[:end]
                        if self._capture_kw:
                            m.commit_prefix(sess, ck, len(emit))
                        else:
                            sess.restore(ck)
                            m.forward(emit, sess, all_logits=False)
                        c += len(emit)
                        for t in emit:
                            yield t
                            n_emitted += 1
                        _rec()
                        return

                    if k == W:
                        emit = [p0] + draft_ids[1 : 1 + W]
                        ds_head.seed_windows(vmh[None], range(c + 1, c + 1 + len(emit)))
                        c += len(emit)
                        pending = vlog[W]
                        cached_p0 = truth[W]
                    elif self._capture_kw:
                        # BOTH k > 0 AND k == 0 keep the verify's prefix in place via commit_prefix(keep=k+1)!
                        # Eliminates the ~40ms double-backbone re-feed on k == 0 misses!
                        emit = [p0] + draft_ids[1 : 1 + k]
                        m.commit_prefix(sess, ck, len(emit))
                        ds_head.seed_windows(vmh[None, : len(emit)], range(c + 1, c + 1 + len(emit)))
                        c += len(emit)
                        pending = vlog[k]
                        cached_p0 = truth[k]
                    else:
                        emit = [p0] + draft_ids[1 : 1 + k] + [truth[k]]
                        sess.restore(ck)
                        flog, fmh = m.forward(emit, sess, all_logits=True, return_hidden=True)
                        ds_head.seed_windows(fmh[None], range(c + 1, c + 1 + len(emit)))
                        c += len(emit)
                        pending = flog[-1]
                        cached_p0 = None

                    is_first_w = W not in seen_widths
                    seen_widths.add(W)
                    last = ("spec", len(emit), now, is_first_w and t_v_ms > 90.0)
                    for t in emit:
                        yield t
                        n_emitted += 1
                        if (eos_ids and t in eos_ids) or n_emitted >= max_new:
                            _rec()
                            return
                _rec()

            _turbo_decode_stream._vmlx_turbo_patched = True
            ds.DSparkRunner.decode_stream = _turbo_decode_stream
            logger.info("DSV4.1: enabled turbo DSparkRunner (k==0 commit_prefix, cached truth[k], confidence W*, conditional clear_cache)")
    except Exception as exc:
        logger.debug("DSV4.1: DSparkRunner turbo hook skipped: %s", exc)

    # 8. Parallel Engram NVMe prefetch across all Engram tables (no serial `after=prev` chain!).
    try:
        import jang_tools.dsv41.model as dm

        if hasattr(dm, "DSV41") and not getattr(dm.DSV41._read_ahead, "_vmlx_parallel_engram", False):
            def _parallel_read_ahead(self, hashes):
                out = []
                for j, lid in enumerate(self.layout.layer_ids):
                    t = self.tables[lid]
                    f = t.prefetch(hashes[:, j], after=None)
                    out.append((t, f, hashes[:, j].shape))
                return out

            _parallel_read_ahead._vmlx_parallel_engram = True
            dm.DSV41._read_ahead = _parallel_read_ahead
            logger.info("DSV4.1: enabled parallel Engram NVMe prefetch hook (removed serial after=prev chain)")
    except Exception as exc:
        logger.debug("DSV4.1: parallel Engram prefetch hook skipped: %s", exc)
