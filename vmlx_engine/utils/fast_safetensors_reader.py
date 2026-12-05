"""Wave 5 single-pass contiguous safetensors reader and block-32 INT8 SSM compaction.

Single-pass contiguous reader (``VMLX_DISK_CACHE_FAST_READ=1`` default ON):
  - Opens each safetensors file once (``os.open`` + macOS ``F_RDAHEAD``).
  - Parses and strictly validates the header (size, offsets, shapes, dtypes) fail-closed.
  - Sorts tensors by byte offset, coalesces contiguous spans (<= 64 MiB), and reads
    large payloads with up to 4 parallel ``os.pread`` workers over the single FD.
  - Converts buffers straight to ``mx.array`` (including bit-preserving ``BF16``
    via ``uint16.view(mx.bfloat16)``) without repeated file opens or page-fault storms.

Block-32 INT8 GDN/SSM recurrent state compaction (``VMLX_DISK_CACHE_INT8_SSM=1`` opt-in):
  - Compresses FP32 4D recurrent states (``[B, HV, D, D]``, ``D % 32 == 0``) into
    symmetric ``int8`` codes + ``float16`` per-32-element scales (``3.56x`` smaller:
    ``4.0 -> 1.125 B/elem``, e.g. ``60 MiB -> 16.9 MiB`` on Qwen4-35B-A3B).
  - Deserialization is always enabled and backward-compatible with uncompressed FP32.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)
_MAX_HEADER_BYTES = 64 << 20
_MAX_SPAN_BYTES = 64 << 20
_PARALLEL_THRESHOLD_BYTES = 8 << 20
_PARALLEL_WORKERS = 4

# Safetensors dtype tag -> (numpy_dtype, mlx_dtype, itemsize, view_as_mlx_dtype)
# Resolves live `mlx.core` on every call so unit tests that temporarily stub
# `sys.modules["mlx.core"]` never poison cached references for later tests.
def _get_st_dtypes(mx_mod: Any = None) -> dict[str, tuple[Any, Any, int, bool]]:
    if mx_mod is None:
        import mlx.core as mx_mod
    return {
        "F32": (np.float32, mx_mod.float32, 4, False),
        "F16": (np.float16, mx_mod.float16, 2, False),
        "BF16": (np.uint16, mx_mod.bfloat16, 2, True),
        "I8": (np.int8, mx_mod.int8, 1, False),
        "U8": (np.uint8, mx_mod.uint8, 1, False),
        "I16": (np.int16, mx_mod.int16, 2, False),
        "U16": (np.uint16, mx_mod.uint16, 2, False),
        "I32": (np.int32, mx_mod.int32, 4, False),
        "U32": (np.uint32, mx_mod.uint32, 4, False),
        "I64": (np.int64, mx_mod.int64, 8, False),
        "U64": (np.uint64, mx_mod.uint64, 8, False),
        "BOOL": (np.bool_, mx_mod.bool_, 1, False),
    }


def fast_disk_read_enabled() -> bool:
    return os.environ.get("VMLX_DISK_CACHE_FAST_READ", "1").strip().lower() not in {
        "", "0", "false", "no", "off",
    }


def int8_ssm_compaction_enabled() -> bool:
    return os.environ.get("VMLX_DISK_CACHE_INT8_SSM", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    if size <= 0:
        return b""
    chunk = os.pread(fd, size, offset)
    if len(chunk) == size:
        return chunk
    buf = bytearray(size)
    pos = len(chunk)
    buf[:pos] = chunk
    while pos < size:
        part = os.pread(fd, size - pos, offset + pos)
        if not part:
            raise OSError(f"Unexpected EOF in safetensors read at offset={offset + pos}")
        buf[pos : pos + len(part)] = part
        pos += len(part)
    return bytes(buf)


def _pread_span_parallel(fd: int, start: int, size: int) -> memoryview:
    """Read a contiguous span into a bytearray, parallelizing chunks >= 8 MiB across 4 pread workers."""
    if size < _PARALLEL_THRESHOLD_BYTES:
        return memoryview(_pread_exact(fd, size, start))
    buf = bytearray(size)
    mv = memoryview(buf)
    n_workers = min(_PARALLEL_WORKERS, max(2, size // (4 << 20)))
    step = (size + n_workers - 1) // n_workers
    # Align step to 64 KiB for clean NVMe transfer alignment
    step = ((step + 65535) // 65536) * 65536

    def _fill(rel_off: int, length: int) -> None:
        pos = 0
        while pos < length:
            part = os.pread(fd, length - pos, start + rel_off + pos)
            if not part:
                raise OSError(f"Unexpected EOF at offset={start + rel_off + pos}")
            mv[rel_off + pos : rel_off + pos + len(part)] = part
            pos += len(part)

    tasks = []
    rel = 0
    while rel < size:
        length = min(step, size - rel)
        tasks.append((rel, length))
        rel += length

    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = [pool.submit(_fill, r, l) for r, l in tasks]
        for fut in futs:
            fut.result()
    return mv


def fast_load_safetensors(
    path: str | Path,
    *,
    check_finite: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Load safetensors arrays + metadata via single-pass coalesced pread, fail-closed."""
    import mlx.core as mx

    p = Path(path)
    if not fast_disk_read_enabled():
        arrays, metadata = mx.load(str(p), return_metadata=True)
        mx.eval(*[v for v in arrays.values() if isinstance(v, mx.array)])
        return arrays, metadata

    st_dtypes = _get_st_dtypes(mx)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        try:
            fcntl.fcntl(fd, _F_RDAHEAD, 1)
        except OSError:
            pass
        st = os.fstat(fd)
        file_size = int(st.st_size)
        if file_size < 8:
            raise ValueError(f"Safetensors file too small: {file_size} bytes")
        hdr_len = struct.unpack("<Q", _pread_exact(fd, 8, 0))[0]
        if not 0 < hdr_len <= _MAX_HEADER_BYTES or 8 + hdr_len > file_size:
            raise ValueError(f"Invalid safetensors header length {hdr_len} for file_size={file_size}")
        header = json.loads(_pread_exact(fd, hdr_len, 8).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("Safetensors header is not a JSON object")
        metadata = header.get("__metadata__") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        data_base = 8 + hdr_len
        data_limit = file_size - data_base

        # Validate every tensor descriptor fail-closed before reading any payload bytes!
        entries: list[tuple[int, int, str, str, tuple[int, ...]]] = []
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid tensor entry for {name!r}")
            dtype_tag = spec.get("dtype")
            shape_raw = spec.get("shape")
            offsets = spec.get("data_offsets")
            if dtype_tag not in st_dtypes:
                # Exotic dtype: fall back cleanly to mx.load
                os.close(fd)
                fd = -1
                arrays, meta = mx.load(str(p), return_metadata=True)
                mx.eval(*[v for v in arrays.values() if isinstance(v, mx.array)])
                return arrays, meta
            if not isinstance(shape_raw, list) or not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"Malformed shape/offsets for {name!r}")
            shape = tuple(int(d) for d in shape_raw)
            if any(d < 0 for d in shape):
                raise ValueError(f"Negative dimension in {name!r}: {shape}")
            off0, off1 = int(offsets[0]), int(offsets[1])
            _, _, itemsize, _ = st_dtypes[dtype_tag]
            expected_bytes = int(math.prod(shape)) * itemsize
            if off0 < 0 or off1 < off0 or off1 > data_limit or (off1 - off0) != expected_bytes:
                raise ValueError(
                    f"Out-of-bounds or mismatched byte span for {name!r}: "
                    f"[{off0}, {off1}) expected={expected_bytes} data_limit={data_limit}"
                )
            entries.append((off0, off1, name, dtype_tag, shape))

        # Sort by file byte offset and coalesce into <= 64 MiB contiguous spans
        entries.sort(key=lambda e: e[0])
        spans: list[tuple[int, int, list[tuple[int, int, str, str, tuple[int, ...]]]]] = []
        for entry in entries:
            off0, off1 = entry[0], entry[1]
            if not spans:
                spans.append((off0, off1, [entry]))
                continue
            s0, s1, items = spans[-1]
            new_end = max(s1, off1)
            if new_end - s0 <= _MAX_SPAN_BYTES:
                spans[-1] = (s0, new_end, items)
                items.append(entry)
            else:
                spans.append((off0, off1, [entry]))

        arrays: dict[str, mx.array] = {}
        # Read spans (parallel across spans if multiple spans and >= 8 MiB total, or parallel within a large span)
        total_span_bytes = sum(s1 - s0 for s0, s1, _ in spans)
        if len(spans) > 1 and total_span_bytes >= _PARALLEL_THRESHOLD_BYTES:
            with ThreadPoolExecutor(max_workers=min(_PARALLEL_WORKERS, len(spans))) as pool:
                span_bufs = list(
                    pool.map(
                        lambda sp: memoryview(_pread_exact(fd, sp[1] - sp[0], data_base + sp[0])),
                        spans,
                    )
                )
        else:
            span_bufs = [
                _pread_span_parallel(fd, data_base + s0, s1 - s0)
                for s0, s1, _ in spans
            ]

        for (s0, _s1, items), buf_mv in zip(spans, span_bufs):
            for off0, off1, name, dtype_tag, shape in items:
                np_dt, mx_dt, _isz, view_as_mx = st_dtypes[dtype_tag]
                if off1 == off0:
                    arr = mx.zeros(shape, dtype=mx_dt)
                else:
                    raw_np = np.frombuffer(buf_mv[off0 - s0 : off1 - s0], dtype=np_dt).reshape(shape)
                    # Copy into MLX buffer (mx.array copies host buffer safely before buf_mv is released)
                    arr = mx.array(raw_np)
                    if view_as_mx:
                        arr = arr.view(mx_dt)
                arrays[name] = arr
        if arrays:
            mx.eval(*arrays.values())
        if check_finite:
            float_arrs = [
                v for v in arrays.values()
                if v.dtype in (mx.float16, mx.bfloat16, mx.float32) and v.size > 0
            ]
            if float_arrs:
                checks = [mx.all(mx.isfinite(v)) for v in float_arrs]
                mx.eval(*checks)
                if not all(bool(c.item()) for c in checks):
                    raise ValueError(f"Non-finite floating value detected in {p.name}")
        return arrays, {str(k): str(v) for k, v in metadata.items()}
    finally:
        if fd >= 0:
            os.close(fd)


def can_compact_ssm_int8(arr: Any) -> bool:
    """True for FP32 4D GDN/SSM recurrent state tensors eligible for block-32 INT8 compaction."""
    import mlx.core as mx

    return (
        isinstance(arr, mx.array)
        and arr.dtype == mx.float32
        and arr.ndim == 4
        and int(arr.shape[-1]) >= 32
        and (int(arr.shape[-1]) % 32) == 0
        and arr.size >= 4096
    )


def quantize_ssm_state_block32(state: Any) -> tuple[Any, Any]:
    """Symmetric block-32 INT8 quantization of FP32 recurrent state -> (int8 codes, fp16 scales)."""
    import mlx.core as mx

    orig_shape = state.shape
    blocks = state.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    amax = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
    scale_f32 = mx.maximum(amax, 1e-12) / 127.0
    scale_f16 = scale_f32.astype(mx.float16)
    # Quantize using the rounded fp16 scale so dequantization is exact to the stored scale!
    inv_scale = 1.0 / mx.maximum(scale_f16.astype(mx.float32), 1e-12)
    q = mx.round(mx.clip(blocks * inv_scale, -127.0, 127.0)).astype(mx.int8)
    return q.reshape(orig_shape), scale_f16.squeeze(-1)


def dequantize_ssm_state_block32(q: Any, scale_f16: Any) -> Any:
    """Dequantize block-32 INT8 recurrent state back to FP32."""
    import mlx.core as mx

    orig_shape = q.shape
    blocks = q.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32).astype(mx.float32)
    s = scale_f16.astype(mx.float32)[..., None]
    return (blocks * s).reshape(orig_shape)


__all__ = [
    "can_compact_ssm_int8",
    "dequantize_ssm_state_block32",
    "fast_disk_read_enabled",
    "fast_load_safetensors",
    "int8_ssm_compaction_enabled",
    "quantize_ssm_state_block32",
]
