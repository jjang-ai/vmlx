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
    // Each thread evaluates vocab indices strided across its tile:
    //   score = logits_row[v] + dot(me[0..R-1], head_t_bf16[0..R-1, v])
    //   if (HAS_NOISE) score = score * inv_temp[0] + noise_row[v];
    // Reduces (max_val, max_idx) in threadgroup memory -> writes 1 partial per TG!
    const uint tid = thread_index_in_threadgroup;
    const uint bid = threadgroup_position_in_grid.x;
    const uint V = meta[0];
    const uint R = meta[1];
    const uint tiles = meta[2];
    const uint cols_per_tg = (V + tiles - 1u) / tiles;
    const uint v0 = bid * cols_per_tg;
    const uint v1 = metal::min(v0 + cols_per_tg, V);

    threadgroup float s_me[512];
    for (uint r = tid; r < R; r += 256u) {
        s_me[r] = me[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_val = -3.402823466e+38f;
    uint best_idx = 0u;
    const float inv_t = inv_temp[0];
    for (uint v = v0 + tid; v < v1; v += 256u) {
        float acc = 0.0f;
        for (uint r = 0u; r < R; ++r) {
            acc = fma(s_me[r], float(head_t[(size_t)r * V + v]), acc);
        }
        float sc = logits_row[v] + acc;
        if (HAS_NOISE) {
            sc = sc * inv_t + noise_row[v];
        }
        if (sc > best_val || (sc == best_val && v < best_idx)) {
            best_val = sc;
            best_idx = v;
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
      1. Decode/verify DSA indexer (S=1..8) -> fused vmlx_engine.metal.dsa_decode_index_scores
         (M5 MPP matrix units + M1-M4 TG-cached Q, zero [S, H, T] allocation).
      2. DSpark Markov head -> BF16 head_t + fused Metal argmax (halves DRAM traffic, zero [V] write).
    """
    if not _dsv41_fast_hooks_enabled():
        return
    import mlx.core as mx

    # 1. Patch jang_tools.dsv41.model.Indexer.select for decode/verify S=1..8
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
                    and 1 <= S <= 8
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
                        idx = dm.topk_indices(sc, k)
                        return mx.where(idx < lens, idx, -1).astype(mx.int32)[None]
                return orig_select(self, x, qr, start_pos, rope, shared)

            _fast_select._vmlx_dsa_decode_patched = True
            dm.Indexer.select = _fast_select
            logger.info("DSV4.1: enabled fused decode DSA indexer hook (S=1..8, M5 MPP + M1-M4 TGQ)")
    except Exception as exc:
        logger.debug("DSV4.1: DSA decode indexer hook skipped: %s", exc)

    # 2. Patch jang_tools.dsv41.dspark.markov_chain -> fused BF16 Metal argmax
    try:
        import jang_tools.dsv41.dspark as ds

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
            # Also avoid allocating a 130 MB FP32 copy of markov_head.T when our fused BF16 kernel runs.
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
            logger.info("DSV4.1: enabled fused BF16 Metal DSpark Markov head hook")
    except Exception as exc:
        logger.debug("DSV4.1: DSpark Markov hook skipped: %s", exc)

    # 3. Parallel Engram NVMe prefetch across all Engram tables (no serial `after=prev` chain!).
    try:
        import jang_tools.dsv41.model as dm

        if hasattr(dm, "DSV41") and not getattr(dm.DSV41._read_ahead, "_vmlx_parallel_engram", False):
            def _parallel_read_ahead(self, hashes):
                out = []
                for j, lid in enumerate(self.layout.layer_ids):
                    t = self.tables[lid]
                    # Issue all Engram table NVMe prefetches concurrently (queue depth 64+ on Apple NVMe).
                    f = t.prefetch(hashes[:, j], after=None)
                    out.append((t, f, hashes[:, j].shape))
                return out

            _parallel_read_ahead._vmlx_parallel_engram = True
            dm.DSV41._read_ahead = _parallel_read_ahead
            logger.info("DSV4.1: enabled parallel Engram NVMe prefetch hook (removed serial after=prev chain)")
    except Exception as exc:
        logger.debug("DSV4.1: parallel Engram prefetch hook skipped: %s", exc)
