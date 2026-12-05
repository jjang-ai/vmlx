# SPDX-License-Identifier: Apache-2.0
"""Geometric growth + ``reserve_rows`` for stock MLX ``KVCache`` and ``QuantizedKVCache``.

Stock ``mlx_lm.models.cache.KVCache`` and ``QuantizedKVCache`` grow linearly by
``step = 256`` tokens via ``mx.concatenate([self.keys, new_k], axis=2)``, causing
``O(T^2)`` full-cache reallocations and copies across 32K–1M contexts (512 full
copies per layer at 128K; ~4,096 copies per layer at 1M!).

This idempotent runtime patch upgrades both classes with:
  1. Bounded geometric growth: doubles capacity up to ``_MAX_GROW_CHUNK = 16384``
     tokens per reallocation (rounded up to ``self.step``), collapsing ``O(T^2)``
     copy traffic to ``O(T)`` while bounding worst-case slack memory.
  2. ``reserve_rows(total_rows: int)``: lets prefill paths pre-allocate exact
     capacity up front when the target context length is known.

Preserves 100% API/ABI parity with ``offset``, ``state``, ``meta_state``,
``trim``, ``nbytes``, ``to_quantized``, and ``BatchKVCache.merge``.
Opt-out for diagnostics: ``VMLX_KV_GEOMETRIC_GROWTH=0``.
"""

from __future__ import annotations

import logging
import os

import mlx.core as mx

logger = logging.getLogger(__name__)

_MAX_GROW_CHUNK = 16384
_INSTALLED = False


def kv_geometric_growth_enabled() -> bool:
    return os.environ.get("VMLX_KV_GEOMETRIC_GROWTH", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _next_capacity(prev: int, need: int, step: int, reserved: int = 0) -> int:
    """Compute next allocated sequence capacity >= max(need, reserved)."""
    target = max(int(need), int(reserved))
    if prev <= 0 or not kv_geometric_growth_enabled():
        n_steps = (target - prev + step - 1) // step
        return prev + max(1, n_steps) * step
    # Double up to _MAX_GROW_CHUNK extra tokens, always aligned to `step`.
    extra = min(max(prev, step), _MAX_GROW_CHUNK)
    desired = max(target, prev + extra)
    delta = desired - prev
    n_steps = (delta + step - 1) // step
    return prev + max(1, n_steps) * step


def install_kv_growth_patch() -> bool:
    """Patch ``mlx_lm.models.cache.KVCache`` and ``QuantizedKVCache`` (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from mlx.utils import tree_map
        from mlx_lm.models.cache import KVCache, QuantizedKVCache
    except Exception:
        return False

    if not getattr(KVCache.update_and_fetch, "_vmlx_geometric_patched", False):
        def _kv_reserve_rows(self, total_rows: int) -> None:
            want = int(total_rows or 0)
            cur = int(getattr(self, "_vmlx_reserved_rows", 0) or 0)
            if want > cur:
                self._vmlx_reserved_rows = want

        def _kv_update_and_fetch(self, keys, values):
            prev = self.offset
            need = prev + keys.shape[2]
            if self.keys is None or need > self.keys.shape[2]:
                B, n_kv_heads, _, k_head_dim = keys.shape
                v_head_dim = values.shape[3]
                reserved = int(getattr(self, "_vmlx_reserved_rows", 0) or 0)
                if self.keys is not None:
                    if prev != self.keys.shape[2]:
                        self.keys = self.keys[..., :prev, :]
                        self.values = self.values[..., :prev, :]
                    new_cap = _next_capacity(prev, need, self.step, reserved)
                    add_steps = new_cap - prev
                    new_k = mx.zeros((B, n_kv_heads, add_steps, k_head_dim), keys.dtype)
                    new_v = mx.zeros((B, n_kv_heads, add_steps, v_head_dim), values.dtype)
                    self.keys = mx.concatenate([self.keys, new_k], axis=2)
                    self.values = mx.concatenate([self.values, new_v], axis=2)
                else:
                    init_cap = _next_capacity(0, need, self.step, reserved)
                    self.keys = mx.zeros((B, n_kv_heads, init_cap, k_head_dim), keys.dtype)
                    self.values = mx.zeros((B, n_kv_heads, init_cap, v_head_dim), values.dtype)

            self.offset = need
            self.keys[..., prev : self.offset, :] = keys
            self.values[..., prev : self.offset, :] = values
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

        _kv_update_and_fetch._vmlx_geometric_patched = True  # type: ignore[attr-defined]
        KVCache.reserve_rows = _kv_reserve_rows  # type: ignore[attr-defined]
        KVCache.reserve = _kv_reserve_rows  # type: ignore[attr-defined]
        KVCache.update_and_fetch = _kv_update_and_fetch  # type: ignore[method-assign]

    if not getattr(QuantizedKVCache.update_and_fetch, "_vmlx_geometric_patched", False):
        def _qkv_reserve_rows(self, total_rows: int) -> None:
            want = int(total_rows or 0)
            cur = int(getattr(self, "_vmlx_reserved_rows", 0) or 0)
            if want > cur:
                self._vmlx_reserved_rows = want

        def _qkv_update_and_fetch(self, keys, values):
            B, n_kv_heads, num_steps, k_head_dim = keys.shape
            v_head_dim = values.shape[-1]
            prev = self.offset
            need = prev + num_steps

            if self.keys is None or need > self.keys[0].shape[-2]:
                el_per_int = 8 * mx.uint32.size // self.bits
                reserved = int(getattr(self, "_vmlx_reserved_rows", 0) or 0)

                def init_quant(dim, cap):
                    shape = (B, n_kv_heads, cap)
                    return (
                        mx.zeros((*shape, dim // el_per_int), dtype=mx.uint32),
                        mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                        mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    )

                if self.keys is not None:
                    if prev != self.keys[0].shape[-2]:
                        self.keys, self.values = tree_map(
                            lambda x: x[..., :prev, :], (self.keys, self.values)
                        )
                    new_cap = _next_capacity(prev, need, self.step, reserved)
                    add_steps = new_cap - prev
                    shape = (B, n_kv_heads, add_steps)

                    def expand_quant(x):
                        new_x = mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)
                        return mx.concatenate([x, new_x], axis=-2)

                    self.keys, self.values = tree_map(
                        expand_quant, (self.keys, self.values)
                    )
                else:
                    init_cap = _next_capacity(0, need, self.step, reserved)
                    self.keys = init_quant(k_head_dim, init_cap)
                    self.values = init_quant(v_head_dim, init_cap)

            self.offset = need
            keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
            values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
            for i in range(len(self.keys)):
                self.keys[i][..., prev : self.offset, :] = keys[i]
                self.values[i][..., prev : self.offset, :] = values[i]

            return tree_map(lambda x: x[..., : self.offset, :], (self.keys, self.values))

        _qkv_update_and_fetch._vmlx_geometric_patched = True  # type: ignore[attr-defined]
        QuantizedKVCache.reserve_rows = _qkv_reserve_rows  # type: ignore[attr-defined]
        QuantizedKVCache.reserve = _qkv_reserve_rows  # type: ignore[attr-defined]
        QuantizedKVCache.update_and_fetch = _qkv_update_and_fetch  # type: ignore[method-assign]

    try:
        from mlx_lm.models.cache import BatchKVCache

        if not getattr(BatchKVCache.update_and_fetch, "_vmlx_geometric_patched", False):
            def _bkv_reserve_rows(self, total_rows: int) -> None:
                want = int(total_rows or 0)
                cur = int(getattr(self, "_vmlx_reserved_rows", 0) or 0)
                if want > cur:
                    self._vmlx_reserved_rows = want

            def _bkv_update_and_fetch(self, keys, values):
                prev = self._idx
                need = prev + keys.shape[2]
                if self.keys is None or need > self.keys.shape[2]:
                    B, n_kv_heads, _, k_head_dim = keys.shape
                    v_head_dim = values.shape[3]
                    reserved = int(getattr(self, "_vmlx_reserved_rows", 0) or 0)
                    if self.keys is not None:
                        if prev != self.keys.shape[2]:
                            self.keys = self.keys[..., :prev, :]
                            self.values = self.values[..., :prev, :]
                        new_cap = _next_capacity(prev, need, self.step, reserved)
                        add_steps = new_cap - prev
                        new_k = mx.zeros((B, n_kv_heads, add_steps, k_head_dim), keys.dtype)
                        new_v = mx.zeros((B, n_kv_heads, add_steps, v_head_dim), values.dtype)
                        self.keys = mx.concatenate([self.keys, new_k], axis=2)
                        self.values = mx.concatenate([self.values, new_v], axis=2)
                    else:
                        init_cap = _next_capacity(0, need, self.step, reserved)
                        self.keys = mx.zeros((B, n_kv_heads, init_cap, k_head_dim), keys.dtype)
                        self.values = mx.zeros((B, n_kv_heads, init_cap, v_head_dim), values.dtype)

                self.offset += keys.shape[2]
                self._idx = need
                self.keys[..., prev : self._idx, :] = keys
                self.values[..., prev : self._idx, :] = values
                return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

            _bkv_update_and_fetch._vmlx_geometric_patched = True  # type: ignore[attr-defined]
            BatchKVCache.reserve_rows = _bkv_reserve_rows  # type: ignore[attr-defined]
            BatchKVCache.reserve = _bkv_reserve_rows  # type: ignore[attr-defined]
            BatchKVCache.update_and_fetch = _bkv_update_and_fetch  # type: ignore[method-assign]
    except Exception:
        pass

    _INSTALLED = True
    return True


def install_kv_runtime_speedups() -> bool:
    """Install geometric KV growth + Q4/Q8 Split-KV Flash-Decoding hooks."""
    ok_growth = install_kv_growth_patch()
    ok_qflash = False
    try:
        from ..metal.quantized_flash_decode import install_quantized_flash_decode_hook

        ok_qflash = install_quantized_flash_decode_hook()
    except Exception as exc:
        logger.debug("quantized_flash_decode hook skipped: %s", exc)
    return ok_growth or ok_qflash


__all__ = [
    "install_kv_growth_patch",
    "install_kv_runtime_speedups",
    "kv_geometric_growth_enabled",
]
