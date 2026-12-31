#!/usr/bin/env python3
r"""export_opennr_denoiser.py - pack / unpack / check OpenNR Denoiser weights (.onrd, format version 1).

The OpenNR Denoiser is three per-pixel MLPs (K1A 32-32-32-32-16, K2 32-32-32-16, K3 32-16-16-16),
7,408 parameters stored as IEEE FP16 in the exact GPU buffer layout: per layer, row-major [out][in]
weights followed by the bias.

  K1A : offsets    0, 1056, 2112, 3168
  K2  : offsets 3696, 4752, 5808
  K3  : offsets 6336, 6864, 7136   (end 7408)

.onrd file layout (little-endian, 14,848 bytes):
  offset  size   field
  0       4      magic "ONRD"
  4       4      uint32 version       = 1
  8       4      uint32 header_bytes  = 32
  12      4      uint32 param_count   = 7408
  16      4      uint32 dtype         = 1 (FP16)
  20      4      uint32 payload_bytes = 14816
  24      4      uint32 layout        = 1 (row-major [out][in] + bias, per layer)
  28      4      uint32 reserved      = 0
  32      14816  7408 x float16

Usage:
  python tools/export_opennr_denoiser.py pack weights.bin  models/denoiser/my_denoiser.onrd   # raw 14,816-byte FP16 dump
  python tools/export_opennr_denoiser.py pack weights.npz  models/denoiser/my_denoiser.onrd   # numpy arrays (see below)
  python tools/export_opennr_denoiser.py pack --builtin    models/denoiser/opennr_denoiser_v1.onrd # built-in v1 weights
  python tools/export_opennr_denoiser.py unpack file.onrd  weights.bin
  python tools/export_opennr_denoiser.py check  file.onrd

NPZ input: either one array "weights" with 7,408 values, or 20 arrays named
  k1a_w0..k1a_w3, k1a_b0..k1a_b3, k2_w0..k2_w2, k2_b0..k2_b2, k3_w0..k3_w2, k3_b0..k3_b2
with w shapes [out][in] (PyTorch nn.Linear layout) and b shapes [out].
Values are converted to FP16; NaN/Inf are rejected.

Put the resulting .onrd file into <plugin>\models\denoiser\ (OptiScaler) or
<game>\OpenNR\models\denoiser\ (Standalone). See docs/training_denoiser.md.
"""
import argparse
import math
import os
import re
import struct
import sys

PARAM_COUNT = 7408
PAYLOAD_BYTES = PARAM_COUNT * 2
HEADER_BYTES = 32
FILE_BYTES = HEADER_BYTES + PAYLOAD_BYTES
HEADER = struct.Struct("<4sIIIIIII")

# (name, out, in) per layer, in buffer order
LAYERS = [
    ("k1a", 32, 32), ("k1a", 32, 32), ("k1a", 32, 32), ("k1a", 16, 32),
    ("k2", 32, 32), ("k2", 32, 32), ("k2", 16, 32),
    ("k3", 16, 32), ("k3", 16, 16), ("k3", 16, 16),
]


def layer_offsets():
    offs, o, idx = [], 0, {}
    for name, nout, nin in LAYERS:
        k = idx.get(name, 0)
        idx[name] = k + 1
        offs.append((f"{name}_w{k}", f"{name}_b{k}", nout, nin, o))
        o += nout * nin + nout
    assert o == PARAM_COUNT, o
    return offs


def check_finite_fp16(payload: bytes) -> None:
    vals = struct.unpack("<%dH" % PARAM_COUNT, payload)
    for i, h in enumerate(vals):
        if (h >> 10) & 31 == 31:
            raise ValueError(f"non-finite FP16 value at parameter {i}")


def build_denoiser(payload: bytes) -> bytes:
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"payload is {len(payload)} bytes, expected {PAYLOAD_BYTES}")
    check_finite_fp16(payload)
    return HEADER.pack(b"ONRD", 1, HEADER_BYTES, PARAM_COUNT, 1, PAYLOAD_BYTES, 1, 0) + payload


def parse_denoiser(data: bytes) -> bytes:
    if len(data) < HEADER_BYTES:
        raise ValueError("file smaller than the 32-byte header")
    magic, ver, hbytes, count, dtype, pbytes, layout, _ = HEADER.unpack_from(data, 0)
    if magic not in (b"ONRD", bytes((75, 80, 67, 78))):
        raise ValueError("bad magic (expected ONRD)")
    if ver != 1:
        raise ValueError(f"unsupported version {ver}")
    if hbytes != HEADER_BYTES:
        raise ValueError(f"unexpected header size {hbytes}")
    if count != PARAM_COUNT:
        raise ValueError(f"parameter count {count} != {PARAM_COUNT}")
    if dtype != 1:
        raise ValueError(f"unsupported dtype {dtype} (expected 1 = FP16)")
    if pbytes != PAYLOAD_BYTES:
        raise ValueError(f"payload size {pbytes} != {PAYLOAD_BYTES}")
    if layout != 1:
        raise ValueError(f"unsupported weight layout {layout}")
    if len(data) != FILE_BYTES:
        raise ValueError(f"file size {len(data)} != {FILE_BYTES}")
    payload = data[HEADER_BYTES:]
    check_finite_fp16(payload)
    return payload


def floats_to_fp16_bytes(values) -> bytes:
    out = bytearray()
    for i, v in enumerate(values):
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"non-finite value at parameter {i}")
        try:
            out += struct.pack("<e", v)
        except OverflowError:
            raise ValueError(f"value {v} at parameter {i} overflows FP16")
    return bytes(out)


def load_builtin() -> bytes:
    here = os.path.dirname(os.path.abspath(__file__))
    hdr = os.path.join(os.path.dirname(here), "src", "opennr_denoiser_default_weights.h")
    text = open(hdr, encoding="utf-8").read()
    body = text[text.index("{"):]
    vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]{4}", body)]
    if len(vals) != PARAM_COUNT:
        raise ValueError(f"{hdr}: found {len(vals)} values, expected {PARAM_COUNT}")
    return struct.pack("<%dH" % PARAM_COUNT, *vals)


def load_input(path: str) -> bytes:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".onrd", bytes((46, 107, 112, 99, 110)).decode("ascii")):
        return parse_denoiser(open(path, "rb").read())
    if ext == ".npz":
        import numpy as np
        z = np.load(path)
        if "weights" in z.files:
            flat = np.asarray(z["weights"], dtype=np.float64).reshape(-1)
        else:
            parts = []
            for wn, bn, nout, nin, _ in layer_offsets():
                if wn not in z.files or bn not in z.files:
                    raise ValueError(f"{path}: missing array {wn} or {bn}")
                w = np.asarray(z[wn], dtype=np.float64)
                b = np.asarray(z[bn], dtype=np.float64).reshape(-1)
                if w.shape != (nout, nin) or b.shape != (nout,):
                    raise ValueError(f"{path}: {wn} must be [{nout}][{nin}] and {bn} [{nout}], got {w.shape} and {b.shape}")
                parts.append(w.reshape(-1))
                parts.append(b)
            flat = np.concatenate(parts)
        if flat.size != PARAM_COUNT:
            raise ValueError(f"{path}: {flat.size} parameters, expected {PARAM_COUNT}")
        return floats_to_fp16_bytes(flat.tolist())
    if ext == ".npy":
        import numpy as np
        flat = np.asarray(np.load(path)).reshape(-1)
        if flat.size != PARAM_COUNT:
            raise ValueError(f"{path}: {flat.size} parameters, expected {PARAM_COUNT}")
        if flat.dtype == np.float16:
            return flat.astype("<f2").tobytes()
        return floats_to_fp16_bytes(flat.astype(np.float64).tolist())
    data = open(path, "rb").read()
    if len(data) != PAYLOAD_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes, expected a raw {PAYLOAD_BYTES}-byte FP16 dump")
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack / unpack / check OpenNR Denoiser .onrd weight files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="write a .onrd file")
    p.add_argument("input", nargs="?", help="raw FP16 .bin (14,816 bytes), .npy, .npz or .onrd")
    p.add_argument("output", help="output .onrd path")
    p.add_argument("--builtin", action="store_true", help="use the built-in OpenNR Denoiser weights")
    u = sub.add_parser("unpack", help="extract the raw 14,816-byte FP16 payload")
    u.add_argument("input")
    u.add_argument("output")
    c = sub.add_parser("check", help="validate a .onrd file")
    c.add_argument("input")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pack":
            if a.builtin:
                payload = load_builtin()
            elif a.input:
                payload = load_input(a.input)
            else:
                ap.error("pack needs an input file or --builtin")
            out = build_denoiser(payload)
            d = os.path.dirname(os.path.abspath(a.output))
            os.makedirs(d, exist_ok=True)
            with open(a.output, "wb") as f:
                f.write(out)
            print(f"wrote {a.output} ({len(out)} bytes, {PARAM_COUNT} FP16 parameters)")
        elif a.cmd == "unpack":
            payload = parse_denoiser(open(a.input, "rb").read())
            with open(a.output, "wb") as f:
                f.write(payload)
            print(f"wrote {a.output} ({len(payload)} bytes)")
        else:
            parse_denoiser(open(a.input, "rb").read())
            print(f"OK {a.input}: valid .onrd v1, {PARAM_COUNT} FP16 parameters")
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
