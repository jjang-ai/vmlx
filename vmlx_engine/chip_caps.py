"""Centralized Apple Silicon chip-generation capabilities for vmlx-engine.

Single source of truth for GPU generation (M1..M5+ / future g18+), core count,
unified memory bandwidth, Metal 4 NAX / MPP tensor_ops availability (respecting
``VMLX_EMULATE_NO_NAX=1`` and macOS >= 26.2), hardware BF16 simdgroup_matrix
support (M3 / Apple9+), and chip-scaled grid / split-K / MoE crossover sizing.

Zero model-name regex; purely hardware/OS/runtime capability detection.
"""

from __future__ import annotations

import os
import platform
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import mlx.core as mx


@dataclass(frozen=True)
class ChipCapabilities:
    device_name: str
    architecture: str
    gpu_gen: int  # 13=M1, 14=M2, 15=M3, 16=M4, 17=M5, 18+=future
    tier: str  # base | pro | max | ultra | unknown
    gpu_cores: int
    bandwidth_gbs: float
    slc_mb: int
    memory_gb: float
    macos_version: Tuple[int, int]
    has_nax: bool
    has_hw_bf16_sgm: bool
    target_simdgroups: int

    @property
    def is_ultra(self) -> bool:
        return self.tier == "ultra" or self.gpu_cores >= 64

    @property
    def is_max_or_ultra(self) -> bool:
        return self.tier in ("max", "ultra") or self.gpu_cores >= 32

    def scale_splits(
        self,
        parallel_units: int,
        *,
        min_splits: int = 1,
        max_splits: int | None = None,
        sg_per_tg: int = 1,
    ) -> int:
        """Choose split-K partitions targeting full GPU occupancy without over-splitting."""
        eff_max = max_splits if max_splits is not None else (128 if self.is_ultra else (64 if self.is_max_or_ultra else 32))
        units = max(1, int(parallel_units))
        target_tgs = max(1, self.target_simdgroups // max(1, int(sg_per_tg)))
        want = (target_tgs + units - 1) // units
        return max(int(min_splits), min(int(eff_max), int(want)))

    def moe_decode_max_tokens(self, num_experts: int, *, default_max: int = 64) -> int:
        """Chip-aware MoE routed-decode vs sorted-prefill token crossover."""
        e = int(num_experts)
        if e < 64:
            return min(32, default_max)
        if self.has_nax:
            # M5 Ultra (1228 GB/s) makes BW-bound gather-QMV ~1.8-2x faster relative
            # to fixed sort/plan overhead, shifting crossover higher than M5 Max.
            return int(max(default_max, 96 if self.is_ultra else 64))
        # Non-NAX M1-M4: on lower-BW base/Pro chips, sorted Steel amortizes expert
        # reads earlier; on 400-546 GB/s M3/M4 Max, QMV remains competitive longer.
        if self.bandwidth_gbs < 250.0:
            return min(default_max, 40)
        return int(max(default_max, 64))


# Longest-key-first Apple Silicon hardware table (M1..M5 Ultra).
_CHIP_SPECS = {
    # M5 Series (applegpu_g17*)
    "M5 Ultra": {"gen": 17, "tier": "ultra", "gpu_cores": 80, "bandwidth": 1228.0, "slc_mb": 192},
    "M5 Max": {"gen": 17, "tier": "max", "gpu_cores": 40, "bandwidth": 614.0, "slc_mb": 96},
    "M5 Pro": {"gen": 17, "tier": "pro", "gpu_cores": 20, "bandwidth": 307.0, "slc_mb": 48},
    "M5": {"gen": 17, "tier": "base", "gpu_cores": 10, "bandwidth": 153.6, "slc_mb": 24},
    # M4 Series (applegpu_g16*)
    "M4 Ultra": {"gen": 16, "tier": "ultra", "gpu_cores": 80, "bandwidth": 1092.0, "slc_mb": 192},
    "M4 Max": {"gen": 16, "tier": "max", "gpu_cores": 40, "bandwidth": 546.0, "slc_mb": 96},
    "M4 Pro": {"gen": 16, "tier": "pro", "gpu_cores": 20, "bandwidth": 273.0, "slc_mb": 48},
    "M4": {"gen": 16, "tier": "base", "gpu_cores": 10, "bandwidth": 120.0, "slc_mb": 16},
    # M3 Series (applegpu_g15*)
    "M3 Ultra": {"gen": 15, "tier": "ultra", "gpu_cores": 80, "bandwidth": 800.0, "slc_mb": 192},
    "M3 Max": {"gen": 15, "tier": "max", "gpu_cores": 40, "bandwidth": 400.0, "slc_mb": 96},
    "M3 Pro": {"gen": 15, "tier": "pro", "gpu_cores": 18, "bandwidth": 150.0, "slc_mb": 24},
    "M3": {"gen": 15, "tier": "base", "gpu_cores": 10, "bandwidth": 100.0, "slc_mb": 16},
    # M2 Series (applegpu_g14*)
    "M2 Ultra": {"gen": 14, "tier": "ultra", "gpu_cores": 76, "bandwidth": 800.0, "slc_mb": 96},
    "M2 Max": {"gen": 14, "tier": "max", "gpu_cores": 38, "bandwidth": 400.0, "slc_mb": 48},
    "M2 Pro": {"gen": 14, "tier": "pro", "gpu_cores": 19, "bandwidth": 200.0, "slc_mb": 24},
    "M2": {"gen": 14, "tier": "base", "gpu_cores": 10, "bandwidth": 100.0, "slc_mb": 16},
    # M1 Series (applegpu_g13*)
    "M1 Ultra": {"gen": 13, "tier": "ultra", "gpu_cores": 64, "bandwidth": 800.0, "slc_mb": 96},
    "M1 Max": {"gen": 13, "tier": "max", "gpu_cores": 32, "bandwidth": 400.0, "slc_mb": 48},
    "M1 Pro": {"gen": 13, "tier": "pro", "gpu_cores": 16, "bandwidth": 200.0, "slc_mb": 24},
    "M1": {"gen": 13, "tier": "base", "gpu_cores": 8, "bandwidth": 68.25, "slc_mb": 16},
}


def _parse_macos_version() -> Tuple[int, int]:
    try:
        raw = platform.mac_ver()[0] or ""
        parts = [int(p) for p in raw.split(".") if p.isdigit()]
        if len(parts) >= 2:
            return (parts[0], parts[1])
        if len(parts) == 1:
            return (parts[0], 0)
    except Exception:
        pass
    return (0, 0)


def _parse_gpu_gen(architecture: str) -> int:
    m = re.search(r"g(\d+)", str(architecture or "").lower())
    return int(m.group(1)) if m else 0


def emulate_no_nax_enabled() -> bool:
    return os.environ.get("VMLX_EMULATE_NO_NAX", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _detect_uncached() -> ChipCapabilities:
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    except Exception:
        info = {}
    device_name = str(info.get("device_name", "") or "")
    architecture = str(info.get("architecture", "") or "")
    mem_bytes = int(info.get("memory_size", 0) or 0)
    memory_gb = mem_bytes / (1024.0 ** 3) if mem_bytes > 0 else 16.0
    macos = _parse_macos_version()
    arch_gen = _parse_gpu_gen(architecture)

    matched = None
    for chip_key in sorted(_CHIP_SPECS.keys(), key=len, reverse=True):
        if chip_key in device_name:
            matched = _CHIP_SPECS[chip_key]
            break

    if matched is not None:
        gpu_gen = max(arch_gen, int(matched["gen"]))
        tier = str(matched["tier"])
        gpu_cores = int(matched["gpu_cores"])
        bandwidth_gbs = float(matched["bandwidth"])
        slc_mb = int(matched["slc_mb"])
    else:
        gpu_gen = arch_gen
        arch_low = architecture.lower()
        if arch_low.endswith("d") or "ultra" in device_name.lower():
            tier, gpu_cores, bandwidth_gbs, slc_mb = "ultra", 80, 1228.0, 192
        elif arch_low.endswith("c") or "max" in device_name.lower():
            tier, gpu_cores, bandwidth_gbs, slc_mb = "max", 40, 614.0, 96
        elif arch_low.endswith("s") or "pro" in device_name.lower():
            tier, gpu_cores, bandwidth_gbs, slc_mb = "pro", 20, 307.0, 48
        else:
            tier, gpu_cores, bandwidth_gbs, slc_mb = "unknown", 16, 200.0, 24

    has_nax = (
        gpu_gen >= 17
        and macos >= (26, 2)
        and not emulate_no_nax_enabled()
        and mx.metal.is_available()
    )
    # Native BF16 simdgroup_matrix arrived on Apple9 (M3, g15+).
    has_hw_bf16_sgm = gpu_gen >= 15
    target_simdgroups = max(256, gpu_cores * 32)
    return ChipCapabilities(
        device_name=device_name,
        architecture=architecture,
        gpu_gen=gpu_gen,
        tier=tier,
        gpu_cores=gpu_cores,
        bandwidth_gbs=bandwidth_gbs,
        slc_mb=slc_mb,
        memory_gb=memory_gb,
        macos_version=macos,
        has_nax=has_nax,
        has_hw_bf16_sgm=has_hw_bf16_sgm,
        target_simdgroups=target_simdgroups,
    )


@lru_cache(maxsize=2)
def _cached_caps(emulate_no_nax: bool) -> ChipCapabilities:
    return _detect_uncached()


def get_chip_caps() -> ChipCapabilities:
    """Return cached Apple Silicon chip capabilities (tracks VMLX_EMULATE_NO_NAX)."""
    return _cached_caps(emulate_no_nax_enabled())


def has_nax() -> bool:
    return get_chip_caps().has_nax


def has_hw_bf16_sgm() -> bool:
    return get_chip_caps().has_hw_bf16_sgm


def clear_cache() -> None:
    _cached_caps.cache_clear()


__all__ = [
    "ChipCapabilities",
    "clear_cache",
    "emulate_no_nax_enabled",
    "get_chip_caps",
    "has_hw_bf16_sgm",
    "has_nax",
]
