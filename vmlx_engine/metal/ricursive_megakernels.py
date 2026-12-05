# SPDX-License-Identifier: Apache-2.0
"""Fused Metal megakernels for Ripple-65B (Ricursive) decode and prefill.

1. ``ricursive_clamped_swiglu(gate, up, clamp)``:
   Fuses ``min(gate, clamp) -> silu -> clip(up, -clamp, clamp) -> mul`` into
   one elementwise Metal pass. On Ripple-65B's 40,960-wide MLP across 80 layers,
   this eliminates 4 full-width DRAM round-trips per layer (>100 GB/2K chunk).

2. ``ring_temporal_sdpa_decode(q, k_ring, v_ring, ring_idx, scale)``:
   Single-token Flash Decode directly over a wrapped ``RotatingKVCache`` ring
   buffer in EXACT temporal order (``[ring_idx..W)`` followed by ``[0..ring_idx)``)
   without calling ``_temporal_order`` to copy 64 sliding layers (537 MB/token).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


_CLAMPED_SWIGLU_SRC = r"""
  const uint idx = thread_position_in_grid.x;
  const uint n = params[0];
  if (idx >= n) return;
  const float lim = clamp_val[0];
  float g = float(gate[idx]);
  float u = float(up[idx]);
  if (lim > 0.0f) {
    g = metal::min(g, lim);
    u = metal::clamp(u, -lim, lim);
  }
  T gt = T(g);
  T ut = T(u);
  T sig = T(1.0f / (1.0f + metal::exp(-float(gt))));
  out[idx] = T(float(T(float(gt) * float(sig))) * float(ut));
"""


@lru_cache(maxsize=1)
def _clamped_swiglu_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="vmlx_ricursive_clamped_swiglu_v1",
        input_names=["gate", "up", "params", "clamp_val"],
        output_names=["out"],
        source=_CLAMPED_SWIGLU_SRC,
        ensure_row_contiguous=True,
    )


def ricursive_clamped_swiglu(
    gate: mx.array,
    up: mx.array,
    clamp: float | None,
) -> mx.array | None:
    """Fused ``silu(min(gate, clamp)) * clip(up, -clamp, clamp)``."""
    if (
        gate.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or gate.shape != up.shape
        or gate.dtype != up.dtype
        or gate.size == 0
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    kern = _clamped_swiglu_kernel()
    if kern is None:
        return None
    n = int(gate.size)
    lim = float(clamp) if clamp is not None else 0.0
    tpg = 256
    grid_x = ((n + tpg - 1) // tpg) * tpg
    (out,) = kern(
        inputs=[
            gate,
            up,
            mx.array([n], dtype=mx.uint32),
            mx.array([lim], dtype=mx.float32),
        ],
        template=[("T", gate.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )
    return out


# Single-row temporal-order Flash Decode over a circular RotatingKVCache ring:
# Reads physical positions (ring_idx + j) % W in strictly ascending temporal order
# j = 0 .. W - 1, avoiding the 537 MB/token _temporal_order copy across 64 layers!
# One 32-lane simdgroup per (batch, query_head); D = 128 (4 elements per lane).
_RING_TEMPORAL_SDPA_D128_SRC = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint qh = threadgroup_position_in_grid.x;
  const uint b = threadgroup_position_in_grid.y;
  const uint n_heads = params[0];
  const uint n_kv = params[1];
  const uint W = params[2];
  const uint ring_idx = params[3];
  const float scale = fparams[0];

  const uint kv_h = qh / (n_heads / n_kv);
  const size_t q_base = ((size_t)b * n_heads + qh) * 128u + lane * 4u;
  float q0 = float(Q[q_base + 0u]) * scale;
  float q1 = float(Q[q_base + 1u]) * scale;
  float q2 = float(Q[q_base + 2u]) * scale;
  float q3 = float(Q[q_base + 3u]) * scale;

  const size_t kv_head_base = ((size_t)b * n_kv + kv_h) * (size_t)W * 128u + lane * 4u;
  const device T* k_head = K + kv_head_base;
  const device T* v_head = V + kv_head_base;

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Walk in exact temporal order: [ring_idx .. W) then [0 .. ring_idx)
  for (uint j = 0u; j < W; ++j) {
    uint phys = ring_idx + j;
    if (phys >= W) phys -= W;
    const size_t off = (size_t)phys * 128u;
    float dot = q0 * float(k_head[off + 0u])
              + q1 * float(k_head[off + 1u])
              + q2 * float(k_head[off + 2u])
              + q3 * float(k_head[off + 3u]);
    float s = simd_sum(dot);
    float m_new = metal::max(m_run, s);
    float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
    float p = metal::exp(s - m_new);
    l_run = l_run * alpha + p;
    o0 = o0 * alpha + p * float(v_head[off + 0u]);
    o1 = o1 * alpha + p * float(v_head[off + 1u]);
    o2 = o2 * alpha + p * float(v_head[off + 2u]);
    o3 = o3 * alpha + p * float(v_head[off + 3u]);
    m_run = m_new;
  }

  const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
  const size_t out_base = ((size_t)b * n_heads + qh) * 128u + lane * 4u;
  O[out_base + 0u] = T(o0 * inv_l);
  O[out_base + 1u] = T(o1 * inv_l);
  O[out_base + 2u] = T(o2 * inv_l);
  O[out_base + 3u] = T(o3 * inv_l);
"""


@lru_cache(maxsize=1)
def _ring_temporal_sdpa_d128_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="vmlx_ring_temporal_sdpa_d128_v1",
        input_names=["Q", "K", "V", "params", "fparams"],
        output_names=["O"],
        source=_RING_TEMPORAL_SDPA_D128_SRC,
        ensure_row_contiguous=True,
    )


def ring_temporal_sdpa_decode(
    q: mx.array,
    k_ring: mx.array,
    v_ring: mx.array,
    ring_idx: int,
    scale: float,
) -> mx.array | None:
    """Zero-copy temporal-order single-token decode SDPA over a wrapped ring buffer."""
    if (
        q.ndim != 4
        or k_ring.ndim != 4
        or v_ring.ndim != 4
        or q.shape[2] != 1
        or q.shape[3] != 128
        or k_ring.shape[3] != 128
        or q.dtype != k_ring.dtype
        or q.dtype != v_ring.dtype
        or q.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    B, n_heads, _, _ = q.shape
    n_kv = int(k_ring.shape[1])
    W = int(k_ring.shape[2])
    if W <= 0 or n_kv <= 0 or (n_heads % n_kv) != 0:
        return None
    kern = _ring_temporal_sdpa_d128_kernel()
    if kern is None:
        return None
    (out,) = kern(
        inputs=[
            q,
            k_ring,
            v_ring,
            mx.array([n_heads, n_kv, W, int(ring_idx) % W], dtype=mx.uint32),
            mx.array([float(scale)], dtype=mx.float32),
        ],
        template=[("T", q.dtype)],
        grid=(n_heads * 32, B, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )
    return out
