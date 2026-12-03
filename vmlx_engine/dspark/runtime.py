"""Bundled DSpark drafter -> serving runtime (target adapter + drafter + width ladder), shared by every lane.

Contract: a bundle's ``dspark/`` directory (or ``jang_config.json["speculative"]["drafter_path"]``) holding a drafter
``config.json`` that declares DSpark plus its safetensors. On/off follows the FILES (Eric 2026-10-13): a shipped
drafter is used by default, a bundle without one serves plain decoding (never an error), ``VMLX_DSPARK=0`` keeps any
bundle on plain decoding. The stamp's ``speculative.default`` is informational only.

Targets: MiniCPM-V-4.7 (``minicpmv4_7``, the multimodal lane) and MiniMax-M3 / M3.1 (``minimax_m3`` /
``minimax_m3_vl``, the text lane). Drafters: openbmb ``Qwen3DSparkModel`` / SpecForge ``DSparkDraftModel`` and
MiniMax ``DSparkMiniMaxDraftModel`` (as released with MXFP8 linears, or pre-quantized).

Draft width (Eric's rule: no hard draft depth): Adaptive picks the width of every round (``generate.ARFallback``:
acceptance history / confidence head, measured AR fallback). A finite target verify coverage
(``target.max_verify_rows``) is a correctness limit. Otherwise twice the trained block only seeds the ladder:
a fully accepted, measured winning boundary round opens a deeper probe. Bundle stamps (``speculative.max_draft``, a drafter's
``block_size`` / ``dspark_block_size``, any recommended depth) never lower it. Diagnostic env levers only:
``VMLX_DSPARK_MAX_DRAFT=<n>`` (ladder top) and ``VMLX_DSPARK_WIDTH=<n>`` (pin every round's width).
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# model_type -> (module under vmlx_engine.dspark, target class). Looked up at call time.
TARGETS = {
    "minicpmv4_7": ("minicpm_target", "MiniCPMDSparkTarget"),
    "minimax_m3": ("minimax_target", "MiniMaxM3DSparkTarget"),
    "minimax_m3_vl": ("minimax_target", "MiniMaxM3DSparkTarget"),
    "ernie5_5_moe": ("ernie_target", "ErnieDSparkTarget"),
    "hy_v4_flash": ("hy_v4_flash", "HyV4DFly2Target"),
    "ergo": ("ergo_target", "ErgoDSparkTarget"),
}
TEXT_LANE_MODEL_TYPES = frozenset({"minimax_m3", "minimax_m3_vl", "ernie5_5_moe", "hy_v4_flash", "ergo"})


def config_declares_dspark(cfg: Any) -> bool:
    """openbmb MiniCPM-V-4.7 drafters (``Qwen3DSparkModel``, ``dflash_config.projector_type: dspark``), SpecForge
    ``DSparkDraftModel`` and MiniMax ``DSparkMiniMaxDraftModel``. Mirrors
    panel/src/main/dsparkBundle.ts::configDeclaresDspark."""
    if not isinstance(cfg, dict):
        return False
    if any("dspark" in str(a).lower() for a in cfg.get("architectures") or []):
        return True
    projector = (cfg.get("dflash_config") or {}).get("projector_type") or cfg.get("projector_type")
    return str(projector or "").lower() == "dspark"


def _env_int(name: str) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; ignored", name, raw)
        return None
    return value if value >= 1 else None


def ladder_top(target, drafter) -> int:
    """Initial search horizon, or the target's finite verify coverage; never a trained-block correctness limit."""
    top = 2 * int(drafter.block)
    cover = getattr(target, "max_verify_rows", None)
    if cover is not None:
        top = int(cover) - 1
    pinned = _env_int("VMLX_DSPARK_MAX_DRAFT")
    if pinned is not None:
        logger.warning("DSpark: VMLX_DSPARK_MAX_DRAFT=%d limits the draft ladder (diagnostic lever)", pinned)
        top = pinned if cover is None else min(pinned, int(cover) - 1)
    return max(1, top)


def _advisory_stamps(spec: dict, drafter_cfg: dict, drafter, top: int) -> None:
    text = drafter_cfg.get("text_config") or drafter_cfg
    stamps = {
        "speculative.max_draft": spec.get("max_draft"),
        "speculative.recommended_num_drafts": spec.get("recommended_num_drafts"),
        "drafter block": drafter.block,
        "drafter recommended_num_drafts": text.get("recommended_num_drafts"),
    }
    present = {k: v for k, v in stamps.items() if v is not None}
    logger.info("DSpark: stamps %s are advisory (start points only); initial Adaptive search horizon %d",
                present, top)


def load_dspark_runtime(model: Any, model_path: str | Path, *, model_types=None) -> dict | None:
    """The DSpark runtime for a bundle that ships a drafter, or None (plain decoding).

    ``model_types``: the target families this caller serves (default: every family in ``TARGETS``). Raises when the
    drafter is present but unusable (corrupt weights, geometry that does not fit the target); callers log and serve
    plain decoding."""
    override = os.environ.get("VMLX_DSPARK", "").strip().lower()
    if override in {"0", "false", "off", "no"}:
        return None
    root = Path(model_path)
    try:
        cfg = json.loads((root / "config.json").read_text())
    except Exception:
        return None
    model_type = str(cfg.get("model_type", "")).lower()
    allowed = TARGETS.keys() if model_types is None else set(model_types) & TARGETS.keys()
    if model_type not in allowed:
        return None
    spec = {}
    stamp_path = root / "jang_config.json"
    if stamp_path.is_file():
        try:
            spec = json.loads(stamp_path.read_text()).get("speculative") or {}
        except Exception:
            spec = {}
    if spec and str(spec.get("method", "")).lower() not in ("", "dspark"):
        return None
    drafter_dir = root / str(spec.get("drafter_path") or "dspark")
    # Hy4-flash (`hy_v4_flash`) ships inline 5-layer DFly2 (`model.dfly_layers.*`) attached directly
    # to the loaded model by `load_hy_v4_flash` (zero extra KV cache, Adaptive Rule-0 width ladder).
    if model_type == "hy_v4_flash":
        if os.environ.get("VMLX_DFLY2", "1").strip().lower() in {"0", "false", "off", "no"}:
            return None
        drafter = getattr(model, "_dfly_drafter", None)
        if drafter is None:
            return None
        from ..models.hy_v4_flash.dfly2 import HyV4DFly2Target

        target = HyV4DFly2Target(model)
        start_k = max(1, int(getattr(drafter, "block_size", 6)) - 1)
        pinned_max = _env_int("VMLX_DFLY2_MAX_DRAFT")
        max_draft = pinned_max if pinned_max is not None else max(start_k * 2, 10)
        fixed_width = _env_int("VMLX_DFLY2_WIDTH")
        if fixed_width is not None and pinned_max is None:
            max_draft = max(max_draft, fixed_width)
        grow_draft_ladder = pinned_max is None and fixed_width is None
        logger.info(
            "Hy4-flash inline DFly2 drafter active: %d layers, reuse KV=%s, initial ladder 1..%d (%s)",
            drafter.num_layers, drafter.target_kv_layers, max_draft,
            "Adaptive, growable" if grow_draft_ladder else "Adaptive, explicit limit",
        )
        return {
            "kind": "dfly2",
            "target": target,
            "model": model,
            "drafter": drafter,
            "path": str(root),
            "max_draft": max_draft,
            "fixed_width": fixed_width,
            "grow_draft_ladder": grow_draft_ladder,
            "cost_per_row": float(spec.get("cost_per_row", 0.12)),
            "model_type": model_type,
        }
    # ERNIE 5.5 ships either an external JANGH3-q4fit DSpark drafter (`dspark/draft-manifest.json`)
    # OR an inline MXFP4 DSpark drafter inside `model.safetensors.index.json` (`model.mtp.0.*` +
    # `dspark_target_layer_ids` in config.json).
    if model_type == "ernie5_5_moe":
        manifest_path = drafter_dir / "draft-manifest.json"
        has_inline_mtp = False
        if not manifest_path.is_file() and cfg.get("dspark_target_layer_ids"):
            idx_path = root / "model.safetensors.index.json"
            if idx_path.is_file():
                try:
                    wmap = json.loads(idx_path.read_text()).get("weight_map") or {}
                    has_inline_mtp = any(k.startswith("model.mtp.0.") for k in wmap)
                except Exception:
                    has_inline_mtp = False
        if not manifest_path.is_file() and not has_inline_mtp:
            return None
        from ..models.ernie5_5_moe.dspark import ErnieDSparkDrafter

        module_name, class_name = TARGETS[model_type]
        target_cls = getattr(importlib.import_module(f"{__package__}.{module_name}"), class_name)
        target = target_cls(model)
        drafter = ErnieDSparkDrafter(root, model.config)
        drafter.bind_target(model)
        max_draft = ladder_top(target, drafter)
        fixed_width = _env_int("VMLX_DSPARK_WIDTH")
        if fixed_width is not None and _env_int("VMLX_DSPARK_MAX_DRAFT") is None:
            max_draft = max(max_draft, fixed_width)
        grow_draft_ladder = _env_int("VMLX_DSPARK_MAX_DRAFT") is None and fixed_width is None
        src_desc = drafter_dir if manifest_path.is_file() else root
        logger.info(
            "ERNIE 5.5 DSpark drafter loaded from %s: block %d, taps %s, initial ladder 1..%d (%s)",
            src_desc, drafter.block, drafter.target_layer_ids, max_draft,
            "Adaptive, growable" if grow_draft_ladder else "Adaptive, explicit limit",
        )
        return {
            "target": target,
            "drafter": drafter,
            "path": str(src_desc),
            "max_draft": max_draft,
            "fixed_width": fixed_width,
            "grow_draft_ladder": grow_draft_ladder,
            "cost_per_row": float(spec.get("cost_per_row", 0.12)),
            "model_type": model_type,
        }
    if model_type == "ergo":
        if not (drafter_dir / "config.json").is_file():
            return None
        from .ergo_target import ErgoDSparkTarget, load_ergo_drafter

        os.environ.setdefault("VMLX_DSPARK_DRAFTER_BITS", "8")
        os.environ.setdefault("VMLX_DSPARK_MEASURED_WIDTH", "0")
        os.environ.setdefault("VMLX_DSPARK_PIPELINE", "0")
        os.environ.setdefault("VMLX_DSPARK_MARKOV_CANDIDATES", "32")

        inner = model.model if hasattr(model, "model") and hasattr(model.model, "model") else model
        drafter = load_ergo_drafter(drafter_dir)
        target = ErgoDSparkTarget(inner, tap_one_based=False)
        pinned_max = _env_int("VMLX_DSPARK_MAX_DRAFT")
        max_draft = pinned_max if pinned_max is not None else max(1, int(drafter.block) - 1)
        fixed_width = _env_int("VMLX_DSPARK_WIDTH")
        if fixed_width is not None and pinned_max is None:
            max_draft = max(max_draft, fixed_width)
        logger.info(
            "Ergo DSpark drafter loaded from %s: block=%d, max_draft=%d, taps=%s",
            drafter_dir,
            int(drafter.block),
            max_draft,
            list(drafter.target_layer_ids),
        )
        return {
            "kind": "dspark",
            "target": target,
            "drafter": drafter,
            "path": str(drafter_dir),
            "max_draft": max_draft,
            "fixed_width": fixed_width,
            "grow_draft_ladder": False,
            "cost_per_row": float(os.environ.get("VMLX_DSPARK_COST_PER_ROW", str(spec.get("cost_per_row", 0.18)))),
            "model_type": model_type,
        }
    if not (drafter_dir / "config.json").is_file():
        if spec:
            logger.info("DSpark declared in jang_config but the bundle ships no drafter (%s); serving AR", drafter_dir)
        return None
    # Same rule as the panel (dsparkBundle.configDeclaresDspark): a sidecar config that does not declare DSpark is
    # not a DSpark drafter.
    try:
        dcfg_raw = json.loads((drafter_dir / "config.json").read_text())
    except Exception:
        dcfg_raw = {}
    if not config_declares_dspark(dcfg_raw):
        logger.info("%s/config.json does not declare a DSpark drafter; serving AR", drafter_dir)
        return None
    from ..bundled_draft import validate_bundled_draft

    # Admit real, target-compatible weights before allocating a drafter or attaching hooks to the target.
    validate_bundled_draft(drafter_dir, root)
    from . import load_drafter

    module_name, class_name = TARGETS[model_type]
    target_cls = getattr(importlib.import_module(f"{__package__}.{module_name}"), class_name)
    target = target_cls(model)
    drafter = load_drafter(drafter_dir)
    text_cfg = cfg.get("text_config") or cfg
    dcfg = drafter.cfg
    if int(dcfg["hidden_size"]) != int(text_cfg.get("hidden_size", -1)):
        raise ValueError("DSpark drafter hidden_size does not match the target")
    if int(dcfg["vocab_size"]) > int(text_cfg.get("vocab_size", 0)):
        raise ValueError("DSpark drafter vocabulary is larger than the target's")
    if max(drafter.target_layer_ids) >= int(text_cfg.get("num_hidden_layers", 0)):
        raise ValueError("DSpark drafter taps layers the target does not have")
    max_draft = ladder_top(target, drafter)
    _advisory_stamps(spec, dcfg_raw, drafter, max_draft)
    fixed_width = _env_int("VMLX_DSPARK_WIDTH")
    if fixed_width is not None and _env_int("VMLX_DSPARK_MAX_DRAFT") is None:
        cover = getattr(target, "max_verify_rows", None)
        max_draft = max(max_draft, fixed_width) if cover is None else min(max(max_draft, fixed_width), int(cover) - 1)
    grow_draft_ladder = (getattr(target, "max_verify_rows", None) is None
                         and _env_int("VMLX_DSPARK_MAX_DRAFT") is None and fixed_width is None)
    if fixed_width is not None:
        logger.warning("DSpark: VMLX_DSPARK_WIDTH=%d pins every round's width (diagnostic lever)", fixed_width)
    logger.info("DSpark drafter loaded from %s: %s target, block %d, taps %s, initial draft ladder 1..%d (%s)",
                drafter_dir, model_type, drafter.block, drafter.target_layer_ids, max_draft,
                "Adaptive, growable" if grow_draft_ladder else "Adaptive, explicit/verify limit")
    return {"target": target, "drafter": drafter, "path": str(drafter_dir), "max_draft": max_draft,
            "fixed_width": fixed_width, "grow_draft_ladder": grow_draft_ladder,
            "cost_per_row": float(spec.get("cost_per_row", 0.12)),
            "model_type": model_type}


def attach_text_lane(model: Any, model_name: str | Path) -> dict | None:
    """Attach the DSpark runtime of a text-lane bundle (MiniMax-M3 / M3.1 / ERNIE 5.5 shipping ``dspark/``) to the
    loaded model as ``model._vmlx_dspark_runtime`` (outside the module's parameter tree), where the scheduler picks the
    DSpark text generator from. Idempotent if a drafter is already attached so multi-stage loaders never double-load
    multi-GB drafter weights. A missing or unusable drafter leaves the model on plain decoding (logged, never an error)."""
    existing = getattr(model, "_vmlx_dspark_runtime", None)
    if isinstance(existing, dict) and existing.get("drafter") is not None:
        return existing
    try:
        from ..utils.model_inspector import resolve_model_path

        root = Path(resolve_model_path(str(model_name)))
    except Exception:
        return None
    try:
        cfg = json.loads((root / "config.json").read_text())
    except Exception:
        return None
    if str(cfg.get("model_type", "")).lower() not in TEXT_LANE_MODEL_TYPES:
        return None
    try:
        runtime = load_dspark_runtime(model, root, model_types=TEXT_LANE_MODEL_TYPES)
    except Exception as exc:  # noqa: BLE001
        logger.warning("DSpark drafter not loaded for %s: %s; serving plain decoding", root, exc)
        return None
    if runtime is not None:
        object.__setattr__(model, "_vmlx_dspark_runtime", runtime)
    return runtime
