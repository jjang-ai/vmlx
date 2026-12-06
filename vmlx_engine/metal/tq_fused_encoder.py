# SPDX-License-Identifier: Apache-2.0
"""Pure Metal 3 Fused TurboQuant Key & Value Encoder (M1-M5+).

Replaces the ~150 unfused MLX ops (Python bit-packing loops, multi-stage Hadamard
reshapes, broadcast codebook distances, and 32-iteration sign-packing loop) in
``jang_tools.turboquant.pipeline.encode_keys`` / ``encode_values`` with:
  1. Single-pass fused Norm + Sign-Flip + In-Register Walsh-Hadamard + Lloyd-Max
     Codebook Quantize + Direct Bitpack (``bits in {1, 2, 4}``) + Residual Norm;
  2. Hardware GEMM ``residual @ qjl_S.T`` chunked to bounded scratch (<= 65536 rows);
  3. Single-instruction ``simd_ballot`` QJL sign packer (1 launch instead of ~96).

Produces bit-compatible ``EncodedKeys`` / ``EncodedValues`` objects usable by both
stock decoders and ``metal/turboquant_flash_attn.py`` across all Apple Silicon GPUs.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import mlx.core as mx

_OFF_VALUES = frozenset({"", "0", "false", "off", "no"})
_CHUNK_ROWS = 65536


def tq_fused_encoder_enabled() -> bool:
    return os.environ.get("VMLX_TQ_FUSED_ENCODER", "1").strip().lower() not in _OFF_VALUES


_HADAMARD_HELPER = r"""
template <int E>
METAL_FUNC void tq_enc_hadamard(thread float* arr, uint lane, float inv_sqrt_d) {
    for (int stage = 1; stage < E; stage <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < E; ++j) {
            if ((j & stage) == 0) {
                float a = arr[j];
                float b = arr[j + stage];
                arr[j] = a + b;
                arr[j + stage] = a - b;
            }
        }
    }
    for (int s = 1; s < 32; s <<= 1) {
        bool upper = (lane & uint(s)) != 0u;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < E; ++j) {
            float partner = simd_shuffle_xor(arr[j], ushort(s));
            arr[j] = upper ? (partner - arr[j]) : (arr[j] + partner);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < E; ++j) {
        arr[j] *= inv_sqrt_d;
    }
}
"""


@lru_cache(maxsize=32)
def _fused_encode_kernel(dim: int, bits: int, emit_residual: bool, pack_direct: bool):
    e = dim // 32
    n_levels = 1 << bits
    inv_sqrt_d = f"{dim ** -0.5:.9e}f"
    vals_per_u32 = 32 // bits
    words_per_row = dim // vals_per_u32
    lanes_per_word = vals_per_u32 // e if pack_direct and vals_per_u32 >= e else 1

    if pack_direct:
        if vals_per_u32 >= e:
            # Multiple consecutive lanes combine into 1 uint32 word via simd_shuffle_xor OR reduction.
            shift_steps = []
            s = 1
            while s < lanes_per_word:
                shift_steps.append(f"w_part |= simd_shuffle_xor(w_part, ushort({s}));")
                s <<= 1
            reduce_code = "\n            ".join(shift_steps)
            pack_code = f"""
            uint w_part = 0u;
            const uint lane_in_w = lane & {lanes_per_word - 1}u;
            const uint base_bit = lane_in_w * {e * bits}u;
            #pragma unroll
            for (uint j = 0u; j < {e}u; ++j) {{
                w_part |= (uint(idx[j]) << (base_bit + j * {bits}u));
            }}
            {reduce_code}
            if (lane_in_w == 0u) {{
                const uint w_idx = lane / {lanes_per_word}u;
                packed_out[(size_t)row * {words_per_row}u + w_idx] = w_part;
            }}
            """
        else:
            # Each lane produces multiple uint32 words (e.g. D=256, E=8, bits=4 -> 1 word/lane)
            words_per_lane = e // vals_per_u32
            pack_code = f"""
            #pragma unroll
            for (uint wl = 0u; wl < {words_per_lane}u; ++wl) {{
                uint w_part = 0u;
                #pragma unroll
                for (uint j = 0u; j < {vals_per_u32}u; ++j) {{
                    w_part |= (uint(idx[wl * {vals_per_u32}u + j]) << (j * {bits}u));
                }}
                packed_out[(size_t)row * {words_per_row}u + lane * {words_per_lane}u + wl] = w_part;
            }}
            """
    else:
        pack_code = f"""
            device uint8_t* dst_u8 = packed_out + (size_t)row * {dim}u + lane * {e}u;
            #pragma unroll
            for (uint j = 0u; j < {e}u; ++j) {{
                dst_u8[j] = uint8_t(idx[j]);
            }}
        """

    if emit_residual:
        res_code = f"""
            float rnorm2 = 0.0f;
            device float* r_dst = residual_out + (size_t)row * {dim}u + lane * {e}u;
            #pragma unroll
            for (uint j = 0u; j < {e}u; ++j) {{
                float r = v[j] - cb[idx[j]];
                r_dst[j] = r;
                rnorm2 = fma(r, r, rnorm2);
            }}
            float rnorm = metal::sqrt(simd_sum(rnorm2));
            if (lane == 0u) {{
                vnorms_out[row] = half(vnorm);
                rnorms_out[row] = half(rnorm);
            }}
        """
        out_names = ["packed_out", "vnorms_out", "rnorms_out", "residual_out"]
    else:
        res_code = """
            if (lane == 0u) {
                vnorms_out[row] = half(vnorm);
            }
        """
        out_names = ["packed_out", "vnorms_out"]

    source = f"""
        const uint row = thread_position_in_grid.x / 32u;
        const uint lane = thread_index_in_simdgroup;
        const uint N = (uint)X_shape[0];
        if (row >= N) return;

        constexpr uint D = {dim}u;
        constexpr uint E = {e}u;
        constexpr uint K = {n_levels}u;

        float v[E];
        float norm2 = 0.0f;
        const device T* x_ptr = X + (size_t)row * D + lane * E;
        #pragma unroll
        for (uint j = 0u; j < E; ++j) {{
            float xval = float(x_ptr[j]);
            v[j] = xval;
            norm2 = fma(xval, xval, norm2);
        }}
        float vnorm = metal::sqrt(simd_sum(norm2));
        float inv_norm = 1.0f / (vnorm + 1e-8f);
        const device float* s_ptr = signs + lane * E;
        #pragma unroll
        for (uint j = 0u; j < E; ++j) {{
            v[j] = v[j] * inv_norm * s_ptr[j];
        }}
        tq_enc_hadamard<int(E)>(v, lane, {inv_sqrt_d});

        float cb[K];
        #pragma unroll
        for (uint c = 0u; c < K; ++c) {{
            cb[c] = codebook[c];
        }}

        uint idx[E];
        #pragma unroll
        for (uint j = 0u; j < E; ++j) {{
            float best_d = metal::abs(v[j] - cb[0]);
            uint best_c = 0u;
            #pragma unroll
            for (uint c = 1u; c < K; ++c) {{
                float dist = metal::abs(v[j] - cb[c]);
                if (dist < best_d) {{
                    best_d = dist;
                    best_c = c;
                }}
            }}
            idx[j] = best_c;
        }}

        {pack_code}
        {res_code}
    """
    tag = f"d{dim}_b{bits}_{'k' if emit_residual else 'v'}_{'p' if pack_direct else 'u8'}"
    return mx.fast.metal_kernel(
        name=f"vmlx_tq_fused_encode_{tag}",
        input_names=["X", "signs", "codebook"],
        output_names=out_names,
        header="#include <metal_stdlib>\nusing namespace metal;\n" + _HADAMARD_HELPER,
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=2)
def _pack_signs_ballot_kernel():
    source = r"""
        const uint word_idx = thread_position_in_grid.x / 32u;
        const uint lane = thread_index_in_simdgroup;
        const uint total_words = (uint)params[0];
        const uint total_elems = (uint)params[1];
        if (word_idx >= total_words) return;
        const size_t elem_idx = (size_t)word_idx * 32u + lane;
        const bool pos = (elem_idx < (size_t)total_elems) && (float(proj[elem_idx]) >= 0.0f);
        const uint ballot = (uint)(simd_vote::vote_t)simd_ballot(pos);
        if (lane == 0u) {
            out[word_idx] = ballot;
        }
    """
    return mx.fast.metal_kernel(
        name="vmlx_tq_pack_signs_ballot",
        input_names=["proj", "params"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=source,
        ensure_row_contiguous=True,
    )


def _pack_signs_fast(projected: mx.array) -> mx.array:
    """Pack ``projected >= 0`` into uint32 bitfield in a single simd_ballot Metal launch."""
    flat = projected.reshape(-1)
    n_elems = int(flat.size)
    n_words = (n_elems + 31) // 32
    tg = 128 if n_words >= 4 else max(32, n_words * 32)
    return _pack_signs_ballot_kernel()(
        inputs=[flat, mx.array([n_words, n_elems], dtype=mx.uint32)],
        grid=(n_words * 32, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_words,)],
        output_dtypes=[mx.uint32],
    )[0]


def _pack_u8_bits_vectorized(indices_u8: mx.array, bits: int) -> mx.array:
    """Vectorized fallback bitpacker for non-power-of-2 bit widths (e.g. bits == 3)."""
    vals_per_u32 = 32 // bits
    flat = indices_u8.reshape(-1).astype(mx.uint32)
    n = int(flat.shape[0])
    pad = (vals_per_u32 - n % vals_per_u32) % vals_per_u32
    if pad > 0:
        flat = mx.concatenate([flat, mx.zeros(pad, dtype=mx.uint32)])
    flat = flat.reshape(-1, vals_per_u32)
    shifts = mx.arange(vals_per_u32, dtype=mx.uint32) * bits
    return mx.sum(flat << shifts[None, :], axis=-1).astype(mx.uint32)


def _can_use_fused(arr: mx.array, bits: int) -> bool:
    if not tq_fused_encoder_enabled():
        return False
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    if arr.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return False
    dim = int(arr.shape[-1])
    return dim in (64, 128, 256) and bits in (1, 2, 3, 4)


def encode_values_fused(values: mx.array, enc: Any):
    """Fused Metal 3 ``encode_values`` matching ``jang_tools.turboquant.pipeline.encode_values``."""
    from jang_tools.turboquant.pipeline import EncodedValues, encode_values as _stock_encode_values

    bits = int(enc.value_index_bits)
    if not _can_use_fused(values, bits):
        return _stock_encode_values(values, enc)

    orig_shape = tuple(int(s) for s in values.shape)
    dim = orig_shape[-1]
    flat = mx.contiguous(values.reshape(-1, dim))
    n_rows = int(flat.shape[0])
    if n_rows == 0:
        return _stock_encode_values(values, enc)

    signs = enc.rotation_signs.astype(mx.float32)
    codebook = enc.value_codebook.astype(mx.float32)
    pack_direct = bits in (1, 2, 4)
    kern = _fused_encode_kernel(dim, bits, False, pack_direct)
    tg = 128 if n_rows >= 4 else max(32, n_rows * 32)
    if pack_direct:
        words_per_row = dim // (32 // bits)
        packed, vnorms = kern(
            inputs=[flat, signs, codebook],
            template=[("T", flat.dtype)],
            grid=(n_rows * 32, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(n_rows * words_per_row,), (n_rows,)],
            output_dtypes=[mx.uint32, mx.float16],
        )
    else:
        raw_u8, vnorms = kern(
            inputs=[flat, signs, codebook],
            template=[("T", flat.dtype)],
            grid=(n_rows * 32, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(n_rows, dim), (n_rows,)],
            output_dtypes=[mx.uint8, mx.float16],
        )
        packed = _pack_u8_bits_vectorized(raw_u8, bits)

    return EncodedValues(
        indices_packed=packed,
        vector_norms=vnorms.reshape(orig_shape[:-1] + (1,)),
        shape=orig_shape,
        index_bits=bits,
    )


def encode_keys_fused(keys: mx.array, enc: Any):
    """Fused Metal 3 ``encode_keys`` matching ``jang_tools.turboquant.pipeline.encode_keys``."""
    from jang_tools.turboquant.pipeline import EncodedKeys, encode_keys as _stock_encode_keys

    bits = int(enc.key_index_bits)
    if not _can_use_fused(keys, bits):
        return _stock_encode_keys(keys, enc)

    orig_shape = tuple(int(s) for s in keys.shape)
    dim = orig_shape[-1]
    flat = mx.contiguous(keys.reshape(-1, dim))
    n_rows = int(flat.shape[0])
    if n_rows == 0:
        return _stock_encode_keys(keys, enc)

    signs = enc.rotation_signs.astype(mx.float32)
    codebook = enc.key_codebook.astype(mx.float32)
    qjl_s_t = mx.contiguous(enc.qjl_S.T.astype(mx.float32))
    pack_direct = bits in (1, 2, 4)
    kern = _fused_encode_kernel(dim, bits, True, pack_direct)
    words_per_row = dim // (32 // bits) if pack_direct else 0

    def _run_chunk(chunk_x: mx.array):
        m = int(chunk_x.shape[0])
        tg = 128 if m >= 4 else max(32, m * 32)
        if pack_direct:
            p_out, vn, rn, res = kern(
                inputs=[chunk_x, signs, codebook],
                template=[("T", chunk_x.dtype)],
                grid=(m * 32, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(m * words_per_row,), (m,), (m,), (m, dim)],
                output_dtypes=[mx.uint32, mx.float16, mx.float16, mx.float32],
            )
        else:
            p_out, vn, rn, res = kern(
                inputs=[chunk_x, signs, codebook],
                template=[("T", chunk_x.dtype)],
                grid=(m * 32, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(m, dim), (m,), (m,), (m, dim)],
                output_dtypes=[mx.uint8, mx.float16, mx.float16, mx.float32],
            )
        proj = res @ qjl_s_t
        qjl_p = _pack_signs_fast(proj)
        return p_out, qjl_p, vn, rn

    if n_rows <= _CHUNK_ROWS:
        p_out, qjl_p, vn, rn = _run_chunk(flat)
        packed = p_out if pack_direct else _pack_u8_bits_vectorized(p_out, bits)
    else:
        p_parts, q_parts, vn_parts, rn_parts = [], [], [], []
        for r0 in range(0, n_rows, _CHUNK_ROWS):
            p_c, q_c, vn_c, rn_c = _run_chunk(flat[r0 : min(n_rows, r0 + _CHUNK_ROWS)])
            mx.eval(p_c, q_c, vn_c, rn_c)
            p_parts.append(p_c)
            q_parts.append(q_c)
            vn_parts.append(vn_c)
            rn_parts.append(rn_c)
        raw_p = mx.concatenate(p_parts, axis=0)
        packed = raw_p if pack_direct else _pack_u8_bits_vectorized(raw_p, bits)
        qjl_p = mx.concatenate(q_parts, axis=0)
        vn = mx.concatenate(vn_parts, axis=0)
        rn = mx.concatenate(rn_parts, axis=0)

    return EncodedKeys(
        indices_packed=packed,
        qjl_packed=qjl_p,
        residual_norms=rn.reshape(orig_shape[:-1] + (1,)),
        vector_norms=vn.reshape(orig_shape[:-1] + (1,)),
        shape=orig_shape,
        index_bits=bits,
    )


__all__ = [
    "encode_keys_fused",
    "encode_values_fused",
    "tq_fused_encoder_enabled",
]
