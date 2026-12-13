"""Minimal GGUF writer (pure Python: struct + array, no numpy/torch).

GGUF is llama.cpp's model format. The file layout is:

    magic "GGUF" | version u32 (=3) | tensor_count u64 | metadata_kv_count u64
    metadata KVs:  key (u64 len + bytes) | value_type u32 | value
    tensor infos:  name | n_dims u32 | dims u64[] | ggml_type u32 | offset u64
    padding to `general.alignment` (default 32)
    tensor data blob (each tensor at its aligned offset)

Dimensions are stored innermost-first (GGUF `ne`), i.e. reversed
relative to a PyTorch shape: a Linear weight (out, in) becomes
ne = [in, out]. This writer handles that reversal for you.

Supported tensor types: F32 and F16 (quantize afterwards with
llama.cpp's llama-quantize to Q8_0 / Q4_K_M etc. — see
docs/10-serving.md). Writing quantized blocks directly is out of
scope; F16 -> llama-quantize is the standard path.

Honest compatibility limits: this writes a structurally valid GGUF
with llama-architecture metadata and llama.cpp tensor names
(token_embd, blk.N.attn_q, ...). Whether llama.cpp *runs* it depends
on the architecture matching its llama implementation (RMSNorm,
RoPE, GQA, SwiGLU — this repo's model does) AND on tokenizer
metadata: llama.cpp expects a SentencePiece/BPE vocab in
tokenizer.ggml.* keys. This repo's teaching BPE tokenizer is not
byte-compatible with llama.cpp's tokenizer, so exported files are
best treated as weight containers for inspection/conversion unless
you supply a compatible vocab. scripts/export_gguf.py documents this
and embeds the vocab it can.

Author: Daniel Vázquez · jdanvz.com
"""
from __future__ import annotations

import struct
from array import array

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

# ggml tensor types we can write
GGML_F32, GGML_F16 = 0, 1


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(value) -> tuple[int, bytes]:
    """Return (gguf_type, packed_bytes) for a Python scalar/list."""
    if isinstance(value, bool):
        return T_BOOL, struct.pack("<B", int(value))
    if isinstance(value, str):
        return T_STRING, _pack_string(value)
    if isinstance(value, float):
        return T_FLOAT32, struct.pack("<f", value)
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return T_UINT32, struct.pack("<I", value)
        return T_INT64, struct.pack("<q", value)
    if isinstance(value, (list, tuple)):
        if not value:
            return T_ARRAY, struct.pack("<IQ", T_STRING, 0)
        elem_type, _ = _pack_value(value[0])
        body = b"".join(_pack_value(v)[1] for v in value)
        return T_ARRAY, struct.pack("<IQ", elem_type, len(value)) + body
    raise TypeError(f"unsupported GGUF metadata value: {type(value).__name__}")


def _tensor_bytes(values, dtype: str) -> bytes:
    """Flat iterable of floats -> little-endian f32/f16 bytes."""
    if isinstance(values, (bytes, bytearray)):
        return bytes(values)
    flat = list(values)
    if dtype == "f32":
        return array("f", flat).tobytes()
    if dtype == "f16":
        return b"".join(struct.pack("<e", float(v)) for v in flat)
    raise ValueError(f"dtype must be 'f32' or 'f16', got {dtype!r}")


def write_gguf(path: str, tensors: dict, metadata: dict | None = None,
               dtype: str = "f16", alignment: int = DEFAULT_ALIGNMENT) -> dict:
    """Write a GGUF file.

    tensors: {name: (shape_tuple_pytorch_order, flat_values)} where
    flat_values is an iterable of floats (or pre-packed bytes).
    metadata: {key: scalar-or-list}; `general.alignment` is set for you.
    Returns {"path", "tensors", "bytes"}.
    """
    metadata = dict(metadata or {})
    metadata.setdefault("general.alignment", alignment)
    ggml_type = GGML_F32 if dtype == "f32" else GGML_F16

    # Prepare tensor payloads and aligned offsets (relative to data blob).
    infos, payloads, offset = [], [], 0
    for name, (shape, values) in tensors.items():
        data = _tensor_bytes(values, dtype)
        expected = 1
        for dim in shape:
            expected *= dim
        elem = 4 if dtype == "f32" else 2
        if len(data) != expected * elem:
            raise ValueError(
                f"{name}: shape {shape} needs {expected} elements, "
                f"got {len(data) // elem}")
        pad = (-offset) % alignment
        if pad:
            payloads.append(b"\x00" * pad)
            offset += pad
        infos.append((name, tuple(reversed(shape)), offset))
        payloads.append(data)
        offset += len(data)

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(infos), len(metadata))
    for key, value in metadata.items():
        vtype, packed = _pack_value(value)
        header += _pack_string(key) + struct.pack("<I", vtype) + packed
    for name, dims_ne, off in infos:
        header += _pack_string(name)
        header += struct.pack("<I", len(dims_ne))
        for dim in dims_ne:
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", ggml_type, off)
    header += b"\x00" * ((-len(header)) % alignment)

    with open(path, "wb") as fh:
        fh.write(header)
        for chunk in payloads:
            fh.write(chunk)
    total = len(header) + sum(len(c) for c in payloads)
    return {"path": path, "tensors": len(infos), "bytes": total}


def read_gguf_header(path: str) -> dict:
    """Parse back magic/version/counts/metadata/tensor infos (for tests
    and inspection; does not load tensor data)."""
    with open(path, "rb") as fh:
        blob = fh.read()

    pos = 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, blob, pos)
        pos += size
        return values[0] if len(values) == 1 else values

    def take_string():
        nonlocal pos
        (length,) = struct.unpack_from("<Q", blob, pos)
        pos += 8
        text = blob[pos:pos + length].decode("utf-8")
        pos += length
        return text

    magic = blob[:4]
    pos = 4
    if magic != GGUF_MAGIC:
        raise ValueError(f"bad magic {magic!r}, not a GGUF file")
    version, tensor_count, kv_count = take("<IQQ")

    def take_value(vtype):
        nonlocal pos
        fmt = {T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h",
               T_UINT32: "<I", T_INT32: "<i", T_FLOAT32: "<f", T_BOOL: "<B",
               T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d"}.get(vtype)
        if vtype == T_STRING:
            return take_string()
        if vtype == T_ARRAY:
            elem_type, count = take("<IQ")
            return [take_value(elem_type) for _ in range(count)]
        if fmt is None:
            raise ValueError(f"unknown GGUF value type {vtype}")
        return take(fmt)

    metadata = {}
    for _ in range(kv_count):
        key = take_string()
        vtype = take("<I")
        metadata[key] = take_value(vtype)

    tensors = []
    for _ in range(tensor_count):
        name = take_string()
        n_dims = take("<I")
        dims = [take("<Q") for _ in range(n_dims)]
        ggml_type, off = take("<IQ")
        tensors.append({"name": name, "dims_ne": dims,
                        "ggml_type": ggml_type, "offset": off})
    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    data_start = pos + ((-pos) % alignment)
    return {"magic": magic.decode(), "version": version,
            "tensor_count": tensor_count, "metadata": metadata,
            "tensors": tensors, "data_start": data_start,
            "file_bytes": len(blob)}
