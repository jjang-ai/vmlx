# SPDX-License-Identifier: Apache-2.0
# Created by Jinho Jang (eric@jangq.ai) for vMLX / mlxstudio
"""
Pure-MLX MiniMax H3 Image Generation & Multi-Reference Editing Adapter.

Supports MiniMax-H3-Image and MiniMax-H3-Image-Turbo text-to-image (up to 4K /
16 MP) and multi-reference editing (up to 16 reference images) via
``h3-image-mlx`` (Apache-2.0/MIT) with INT8 W8A8 (~7 GB peak RAM via
streaming DiT) or BF16 weights.

Model detection is strictly config/layout-based (``config.json``
``model_type == "minimax_h3_image"`` or ``h3-image-mlx`` directory layout) —
never regex on user-renamed directories.
"""

from __future__ import annotations

import inspect
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

MINIMAX_H3_IMAGE_MAX_REFS = 16


@dataclass
class _GeneratedImageBox:
    """Thin wrapper matching mflux GeneratedImage.image contract."""

    image: Any


def is_minimax_h3_image_bundle(model_path: str | Path | None) -> bool:
    """Return True if *model_path* is a MiniMax H3 Image local model bundle.

    Strictly checks ``config.json`` metadata or the ``h3-image-mlx`` component
    layout (never regex on directory names).
    """
    if not model_path:
        return False
    root = Path(model_path)
    if not root.is_dir():
        return False

    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                mt = str(cfg.get("model_type") or "").strip().lower()
                if mt in {"minimax_h3_image", "minimax-h3-image", "h3_image"}:
                    return True
                if cfg.get("partition") == "image" and isinstance(cfg.get("pdd_sigmas"), list):
                    return True
        except Exception:
            pass

    # Standard h3-image-mlx fetched layout: diffusion_models/ + text_encoders/ + vae/
    if (root / "diffusion_models").is_dir() and (root / "vae").is_dir():
        if any((root / "diffusion_models").glob("*h3*")) or (root / "vae" / "config.json").is_file():
            # Confirm VAE/config metadata rather than relying only on folder names
            vae_cfg = root / "vae" / "config.json"
            if vae_cfg.is_file():
                try:
                    vc = json.loads(vae_cfg.read_text(encoding="utf-8"))
                    if isinstance(vc, dict) and (
                        vc.get("latent_channels") == 24
                        or "minimax" in str(vc.get("_class_name", "")).lower()
                    ):
                        return True
                except Exception:
                    pass
    return False


def _detect_h3_precision(model_path: str | Path | None, quantize: int | None, precision: str | None) -> str:
    if precision in {"int8", "bf16"}:
        return precision
    if quantize in (0, 16):
        return "bf16"
    if quantize in (4, 6, 8):
        return "int8"
    if model_path:
        cfg_path = Path(model_path) / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                q = cfg.get("quantization") or cfg.get("quantization_config") or {}
                bits = q.get("bits") if isinstance(q, dict) else None
                if bits in (4, 6, 8):
                    return "int8"
                if bits in (0, 16):
                    return "bf16"
            except Exception:
                pass
    return "int8"


class MiniMaxH3ImageAdapter:
    """Adapter exposing an mflux-compatible ``generate_image`` contract for
    MiniMax H3 Image generation and up to 16-reference editing.
    """

    def __init__(
        self,
        *,
        model_path: str | None = None,
        quantize: int | None = None,
        model_config: Any = None,
        precision: str | None = None,
        dit_mode: str = "auto",
        backend: str = "auto",
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
    ) -> None:
        if not model_path or not Path(model_path).is_dir():
            raise RuntimeError(
                "MiniMax H3 Image requires a local model directory fetched via "
                "`h3-image-mlx fetch --models <dir>` or downloaded from Hugging Face."
            )
        try:
            import h3_image_mlx  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "MiniMax H3 Image requires `h3-image-mlx`. "
                "Install with: pip install h3-image-mlx"
            ) from exc

        self.model_path = str(Path(model_path).resolve())
        self.model_config = model_config
        self.quantize = quantize
        self.precision = _detect_h3_precision(self.model_path, quantize, precision)
        self.dit_mode = dit_mode if dit_mode in {"auto", "stream", "resident"} else "auto"
        self.backend = backend if backend in {"auto", "w8a8", "fp16", "bf16"} else "auto"
        self.lora_paths = list(lora_paths or [])
        self.lora_scales = list(lora_scales or [])
        self._cancel_event: threading.Event | None = None
        logger.info(
            "MiniMaxH3ImageAdapter initialized: path=%s precision=%s dit_mode=%s backend=%s",
            self.model_path,
            self.precision,
            self.dit_mode,
            self.backend,
        )

    def set_cancel_event(self, event: threading.Event | None) -> None:
        self._cancel_event = event

    def generate_image(
        self,
        *,
        seed: int = 42,
        prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance: float | None = None,
        image_paths: list[str] | None = None,
        image_path: str | None = None,
        precision: str | None = None,
        dit_mode: str | None = None,
        backend: str | None = None,
        on_progress: Callable[..., Any] | None = None,
        cancel: threading.Event | None = None,
        **_: Any,
    ) -> _GeneratedImageBox:
        """Generate or edit an image with MiniMax H3 Image (up to 16 reference images)."""
        import h3_image_mlx.api as h3_api

        refs: list[str] = []
        if image_paths:
            refs.extend(str(p) for p in image_paths if p)
        elif image_path:
            refs.append(str(image_path))
        if len(refs) > MINIMAX_H3_IMAGE_MAX_REFS:
            raise ValueError(
                f"MiniMax H3 Image accepts at most {MINIMAX_H3_IMAGE_MAX_REFS} "
                f"reference images, got {len(refs)}"
            )

        call_kwargs: dict[str, Any] = {
            "models": self.model_path,
            "model": "h3",
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "references": tuple(refs),
            "backend": backend or self.backend,
            "dit_mode": dit_mode or self.dit_mode,
            "precision": precision or self.precision,
        }
        sig = inspect.signature(h3_api.generate_result)
        if "on_progress" in sig.parameters and on_progress is not None:
            call_kwargs["on_progress"] = on_progress
        effective_cancel = cancel or self._cancel_event
        if "cancel" in sig.parameters and effective_cancel is not None:
            call_kwargs["cancel"] = effective_cancel

        # Filter to accepted kwargs in case h3-image-mlx version adjusts optional args
        filtered = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        result = h3_api.generate_result(prompt, **filtered)
        pil_image = getattr(result, "image", result)
        return _GeneratedImageBox(image=pil_image)
