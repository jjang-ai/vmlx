# SPDX-License-Identifier: Apache-2.0
"""Lightweight in-RAM LRU exact-boundary prompt cache store for pure RAM-only mode.

Used ONLY when SSD disk caching is explicitly disabled (``enable_disk_cache=False``
and ``enable_block_disk_cache=False``) AND the user explicitly opted into RAM cache
with a positive memory budget. Default model loads keep RAM cache OFF.

Gives hybrid, rotating, and paged-incompatible architectures (Qwen4, Qwen3.5,
Gemma4, DSV4/4.1, ERNIE, ZAYA, GLM, Hy4, OpenPangu, MiniMax-M3) sub-millisecond
in-RAM per-tool-call reuse with zero SSD wear:
  - Exact-boundary prefix matching only (never truncates path-dependent SSM/conv/
    rotating/CCA state; only matches stored boundaries that are exact prefixes of
    the incoming prompt).
  - Isolated per-layer cloning on ``fetch()`` so generation never mutates stored
    entries.
  - Zero-copy ownership handoff on ``store(..., owns_cache=True)`` when a finished
    generator hands off its live cache on exit.
  - Real macOS ``TASK_VM_INFO.phys_footprint`` vs ``0.90 * physicalMemory`` LRU
    pressure trimming, evicting oldest entries first while protecting the brand-new
    post-tool-call tip.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_BYTES_PER_MB = 1024 * 1024


def _clone_exact_layer(layer: Any) -> Any:
    """Create an isolated full-length clone of a cache layer for exact-boundary fetch.

    Returns ``None`` if the layer cannot be safely isolated (caller fails closed).
    """
    import mlx.core as mx

    cls_name = type(layer).__name__

    # Re-use MemoryAwarePrefixCache's battle-tested full-length layer cloners when possible.
    try:
        from .memory_cache import (
            _clone_cumulative_layer,
            _clone_ernie_layer,
            _clone_glm5_layer,
            _clone_hy4_layer,
            _clone_openpangu_layer,
        )
    except Exception:
        _clone_cumulative_layer = None
        _clone_ernie_layer = None
        _clone_glm5_layer = None
        _clone_hy4_layer = None
        _clone_openpangu_layer = None

    if cls_name in {"Glm5KDACache", "Glm5MLACache", "Ling32KDACache"} and _clone_glm5_layer is not None:
        return _clone_glm5_layer(layer)
    if cls_name == "ErnieLayerCache" and _clone_ernie_layer is not None:
        return _clone_ernie_layer(layer)
    if cls_name == "HyV4LayerCache" and _clone_hy4_layer is not None:
        return _clone_hy4_layer(layer)
    if cls_name == "OpenPanguV2LayerCache" and _clone_openpangu_layer is not None:
        return _clone_openpangu_layer(layer)

    # CacheList (e.g. ZAYA CCA CacheList or nested KV/Arrays containers)
    if cls_name == "CacheList" and hasattr(layer, "caches"):
        sub_clones = []
        for sc in layer.caches:
            cloned = _clone_exact_layer(sc)
            if cloned is None:
                return None
            sub_clones.append(cloned)
        try:
            new_list = type(layer)(*sub_clones)
        except Exception:
            new_list = object.__new__(type(layer))
            new_list.caches = sub_clones
        if hasattr(layer, "offset"):
            try:
                new_list.offset = layer.offset
            except Exception:
                pass
        return new_list

    # Generic state / meta_state round-trip (covers KVCache, Fp8KVCache,
    # RotatingKVCache, ArraysCache/MambaCache, QSACache, MiniMaxM3SparseCache,
    # TurboQuantKVCache, etc.).
    if cls_name in {"ArraysCache", "MambaCache"} and _clone_cumulative_layer is not None:
        cloned = _clone_cumulative_layer(layer)
        if cloned is not None:
            return cloned

    # Fresh instance via state/meta_state protocol with detached view copies
    try:
        from copy import deepcopy

        # For KVCache / Fp8KVCache, avoid deepcopy of full capacity buffers: slice to offset.
        if cls_name in {"KVCache", "Fp8KVCache"} and hasattr(layer, "keys") and hasattr(layer, "values"):
            pos = int(getattr(layer, "offset", 0) or 0)
            fresh = object.__new__(type(layer))
            for k, v in vars(layer).items():
                if k in ("keys", "values"):
                    continue
                setattr(fresh, k, v)
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is not None and values is not None and pos > 0:
                fresh.keys = mx.array(keys[..., :pos, :])
                fresh.values = mx.array(values[..., :pos, :])
            else:
                fresh.keys = None
                fresh.values = None
            fresh.offset = pos
            return fresh

        if cls_name == "RotatingKVCache":
            fresh = object.__new__(type(layer))
            for k, v in vars(layer).items():
                if k in ("keys", "values"):
                    continue
                setattr(fresh, k, v)
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            fresh.keys = keys[...] if keys is not None else None
            fresh.values = values[...] if values is not None else None
            return fresh

        if hasattr(layer, "state"):
            state = layer.state
            if isinstance(state, list):
                copied_state = [a[...] if isinstance(a, mx.array) else deepcopy(a) for a in state]
            elif isinstance(state, tuple):
                copied_state = tuple(a[...] if isinstance(a, mx.array) else deepcopy(a) for a in state)
            elif isinstance(state, mx.array):
                copied_state = state[...]
            else:
                copied_state = deepcopy(state)
            try:
                fresh = type(layer)()
            except Exception:
                fresh = object.__new__(type(layer))
                for k, v in vars(layer).items():
                    if k not in ("state", "cache", "keys", "values"):
                        try:
                            setattr(fresh, k, deepcopy(v))
                        except Exception:
                            setattr(fresh, k, v)
            fresh.state = copied_state
            meta_prop = getattr(type(layer), "meta_state", None)
            if isinstance(meta_prop, property) and meta_prop.fset is not None:
                fresh.meta_state = layer.meta_state
            return fresh
    except Exception:
        logger.debug("ExactBoundaryMemoryStore: failed to clone %s", cls_name, exc_info=True)
        return None
    return None


def _clone_exact_cache_list(cache: list[Any]) -> Optional[list[Any]]:
    """Isolate-clone an entire prompt cache list at its exact stored boundary."""
    if not isinstance(cache, list) or not cache:
        return None
    # Special whole-list unit for DeepseekV41Cache (shared sequence state across layers).
    if type(cache[0]).__name__ == "DeepseekV41Cache":
        try:
            from .memory_cache import _clone_dsv41_cache_list

            return _clone_dsv41_cache_list(cache)
        except Exception:
            return None
    cloned = []
    for layer in cache:
        c = _clone_exact_layer(layer)
        if c is None:
            return None
        cloned.append(c)
    return cloned


@dataclass
class _ExactBoundaryEntry:
    tokens: tuple[int, ...]
    cache: list[Any]
    memory_bytes: int
    cache_type: str = "assistant"
    created_at: float = 0.0
    last_access: float = 0.0


class ExactBoundaryMemoryStore:
    """Thread-safe in-RAM LRU exact-boundary store for pure RAM-only mode.

    Exposes the same ``fetch`` / ``store`` / ``clear`` / ``get_stats`` /
    ``set_clone_executor`` / ``memory_limit_mb`` interface as
    ``MemoryAwarePrefixCache`` so ``Scheduler`` routes hybrid, rotating, and
    ZAYA models through it seamlessly when SSD caching is OFF and RAM cache is
    explicitly ON.
    """

    exact_boundary_only: bool = True

    def __init__(
        self,
        max_memory_bytes: int,
        *,
        max_entries: int = 32,
        phys_footprint_provider: Optional[Callable[[], Optional[int]]] = None,
        physical_memory_provider: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self._max_memory = max(0, int(max_memory_bytes))
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[Any, ...], _ExactBoundaryEntry] = OrderedDict()
        self._current_memory = 0
        self._protected_key: Optional[tuple[Any, ...]] = None
        self._lock = threading.RLock()
        self._clone_executor: Any = None
        self._phys_footprint_provider = phys_footprint_provider
        self._physical_memory_provider = physical_memory_provider
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._pressure_evictions = 0

    @property
    def memory_limit_mb(self) -> float:
        return self._max_memory / _BYTES_PER_MB

    def set_clone_executor(self, executor: Any) -> None:
        self._clone_executor = executor

    @staticmethod
    def _entry_key(
        tokens: list[int] | tuple[int, ...],
        cache_extra_keys: Any = None,
    ) -> tuple[Any, ...]:
        from .cache_key import canonical_cache_extra_marker

        tokens_key = tuple(int(t) for t in tokens)
        marker = canonical_cache_extra_marker(cache_extra_keys)
        if marker is None:
            return tokens_key
        return ("__extra__", marker, tokens_key)

    @staticmethod
    def _entry_key_parts(key: tuple[Any, ...]) -> tuple[Optional[str], tuple[int, ...]]:
        if len(key) == 3 and key[0] == "__extra__" and isinstance(key[1], str):
            return key[1], tuple(key[2])
        return None, tuple(key)

    def _estimate_bytes(self, cache: list[Any]) -> int:
        try:
            from .memory_cache import estimate_kv_cache_memory

            return max(1, int(estimate_kv_cache_memory(cache) or 0))
        except Exception:
            return 1

    def _phys_footprint_overage(self) -> int:
        from .utils.memory_limits import (
            compute_phys_footprint_pressure_overage_bytes,
            get_phys_footprint_limit_fraction,
            get_physical_memory_bytes,
            get_process_phys_footprint_bytes,
        )

        fp = (
            self._phys_footprint_provider()
            if self._phys_footprint_provider is not None
            else get_process_phys_footprint_bytes()
        )
        phys_mem = (
            self._physical_memory_provider()
            if self._physical_memory_provider is not None
            else get_physical_memory_bytes()
        )
        return compute_phys_footprint_pressure_overage_bytes(
            fp, phys_mem, limit_fraction=get_phys_footprint_limit_fraction(0.90)
        )

    def _evict_oldest_locked(self, *, protect_key: Optional[tuple[Any, ...]] = None) -> bool:
        """Evict oldest LRU entry, protecting ``protect_key`` (brand-new tip) when possible."""
        if not self._entries:
            return False
        victim_key = None
        for k in self._entries:
            if protect_key is not None and k == protect_key:
                continue
            victim_key = k
            break
        if victim_key is None:
            return False
        entry = self._entries.pop(victim_key)
        self._current_memory = max(0, self._current_memory - entry.memory_bytes)
        entry.cache = []
        self._evictions += 1
        return True

    def trim_for_memory_pressure(self, *, protect_key: Optional[tuple[Any, ...]] = None) -> int:
        """Trim oldest LRU entries when real ``phys_footprint > 0.90 * physicalMemory``."""
        overage = self._phys_footprint_overage()
        if overage <= 0:
            return 0
        trimmed = 0
        freed = 0
        with self._lock:
            p_key = protect_key if protect_key is not None else self._protected_key
            while freed < overage and len(self._entries) > 1:
                victim_key = next((k for k in self._entries if k != p_key), None)
                if victim_key is None:
                    break
                entry = self._entries.pop(victim_key)
                freed += entry.memory_bytes
                self._current_memory = max(0, self._current_memory - entry.memory_bytes)
                entry.cache = []
                self._evictions += 1
                self._pressure_evictions += 1
                trimmed += 1
        if trimmed:
            gc.collect()
            logger.info(
                "ExactBoundaryMemoryStore pressure trim: evicted %d oldest entry(ies) "
                "(%.1f MB freed, protected newest tip)",
                trimmed,
                freed / _BYTES_PER_MB,
            )
        return trimmed

    def store(
        self,
        tokens: list[int],
        cache: list[Any],
        cache_type: str = "assistant",
        cache_extra_keys: Any = None,
        *,
        owns_cache: bool = True,
    ) -> bool:
        """Store an exact-boundary cache entry (zero-copy when ``owns_cache=True``)."""
        if self._max_memory <= 0 or not tokens or not cache:
            return False
        key = self._entry_key(tokens, cache_extra_keys)
        now = time.monotonic()

        stored_cache = cache if owns_cache else _clone_exact_cache_list(cache)
        if stored_cache is None:
            return False
        mem_bytes = self._estimate_bytes(stored_cache)

        with self._lock:
            if key in self._entries:
                old = self._entries.pop(key)
                self._current_memory = max(0, self._current_memory - old.memory_bytes)
                old.cache = []

            if mem_bytes > self._max_memory:
                # If even a single entry exceeds the explicit budget, still trim older entries
                # only if it fits within budget; otherwise skip cleanly.
                return False

            # Insert & protect brand-new post-tool-call tip BEFORE trimming older LRU entries!
            entry = _ExactBoundaryEntry(
                tokens=tuple(int(t) for t in tokens),
                cache=stored_cache,
                memory_bytes=mem_bytes,
                cache_type=cache_type,
                created_at=now,
                last_access=now,
            )
            self._entries[key] = entry
            self._entries.move_to_end(key)
            self._current_memory += mem_bytes
            self._protected_key = key

            evicted = False
            while (
                self._current_memory > self._max_memory
                or len(self._entries) > self._max_entries
            ):
                if not self._evict_oldest_locked(protect_key=key):
                    break
                evicted = True
            if evicted:
                gc.collect()

        self.trim_for_memory_pressure(protect_key=key)
        return True

    def fetch(
        self,
        tokens: list[int],
        cache_extra_keys: Any = None,
    ) -> tuple[Optional[list[Any]], list[int]]:
        """Return isolated clone of longest exact stored boundary that is a prefix of ``tokens``.

        Never truncates a stored entry (exact boundary match only): safe for hybrid
        SSM/GDN, rotating SWA, and ZAYA/CCA caches.
        """
        if not tokens:
            return None, list(tokens)
        from .cache_key import canonical_cache_extra_marker

        wanted_marker = canonical_cache_extra_marker(cache_extra_keys)
        toks_tuple = tuple(int(t) for t in tokens)
        n_toks = len(toks_tuple)

        with self._lock:
            best_key = None
            best_len = 0
            for key, entry in self._entries.items():
                marker, stored_toks = self._entry_key_parts(key)
                if marker != wanted_marker:
                    continue
                slen = len(stored_toks)
                # Exact boundary hit: stored boundary must be strictly shorter than incoming
                # prompt (so at least 1 token remains to prefill) OR equal length (exact match).
                if slen <= n_toks and slen > best_len and toks_tuple[:slen] == stored_toks:
                    best_key = key
                    best_len = slen

            if best_key is None:
                self._misses += 1
                return None, list(tokens)

            entry = self._entries[best_key]
            entry.last_access = time.monotonic()
            self._entries.move_to_end(best_key)
            source_cache = entry.cache

        def _do_clone():
            return _clone_exact_cache_list(source_cache)

        if self._clone_executor is not None:
            try:
                cloned = self._clone_executor.submit(_do_clone).result()
            except Exception:
                cloned = None
        else:
            cloned = _do_clone()

        if cloned is None:
            with self._lock:
                self._misses += 1
            return None, list(tokens)

        with self._lock:
            self._hits += 1
        return cloned, list(tokens[best_len:])

    def clear(self) -> None:
        with self._lock:
            for e in self._entries.values():
                e.cache = []
            self._entries.clear()
            self._current_memory = 0
            self._protected_key = None
        gc.collect()

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "backend": "exact_boundary_memory_store",
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                "current_memory_bytes": self._current_memory,
                "max_memory_bytes": self._max_memory,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": (self._hits / total) if total > 0 else 0.0,
                "evictions": self._evictions,
                "pressure_evictions": self._pressure_evictions,
            }
