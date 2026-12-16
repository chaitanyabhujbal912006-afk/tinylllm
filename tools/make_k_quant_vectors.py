"""Hand-craft ggml-layout K-quant blocks and validate dequantize against gguf.

Builds, for each K type, blocks whose bytes follow ggml's exact in-memory field
order (verified against ggml-common.h struct declarations and a targeted Q2_K
probe), then computes the expected f32 output with gguf.quants.dequantize (ground
truth) and writes everything to tests/fixtures/k_quant_vectors.rs.

The Rust unit test calls tinyllm::quant::dequantize_row on the same bytes and
compares to expected, validating the K dequantizer ports block-by-block.

Run:  python tools/make_k_quant_vectors.py
"""
import struct
from pathlib import Path
import numpy as np
from gguf.quants import dequantize
import gguf

QK_K = 256
TYPES = {
    10: (gguf.GGMLQuantizationType.Q2_K, "Q2_K", 84),
    11: (gguf.GGMLQuantizationType.Q3_K, "Q3_K", 110),
    12: (gguf.GGMLQuantizationType.Q4_K, "Q4_K", 144),
    13: (gguf.GGMLQuantizationType.Q5_K, "Q5_K", 176),
    14: (gguf.GGMLQuantizationType.Q6_K, "Q6_K", 210),
}

MASK32 = 0xFFFFFFFF


def f16(v):
    return struct.pack("<e", float(v))  # little-endian IEEE half


def lcg(seed, n):
    s = seed & 0xFFFFFFFF
    out = []
    for _ in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(s)
    return out


def scale_min_k4(scales, j):
    """Mirror of ggml get_scale_min_k4."""
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


def unpack_q3_scales(scales_raw):
    """Mirror of ggml's aux bit-twiddling: 12 bytes -> 16 int8 scale values."""
    a = [0] * 4
    a[0] = int.from_bytes(scales_raw[0:4], "little")
    a[1] = int.from_bytes(scales_raw[4:8], "little")
    a[2] = int.from_bytes(scales_raw[8:12], "little")
    a[3] = 0
    kmask1, kmask2 = 0x03030303, 0x0F0F0F0F
    t = a[2]
    a[2] = ((a[0] >> 4) & kmask2) | (((t >> 4) & kmask1) << 4)
    a[3] = ((a[1] >> 4) & kmask2) | (((t >> 6) & kmask1) << 4)
    a[0] = (a[0] & kmask2) | (((t >> 0) & kmask1) << 4)
    a[1] = (a[1] & kmask2) | (((t >> 2) & kmask1) << 4)
    scales = []
    for i in range(16):
        byte = (a[i >> 2] >> (8 * (i & 3))) & 0xFF
        scales.append(byte - 256 if byte >= 128 else byte)  # to signed i8
    return scales


def make_block(tid, values):
    """Pack a 256-element list of int quant values + scale fields into a ggml K block.

    `values` is a dict with per-type fields; returns the raw block bytes.
    """
    qtype, name, size = TYPES[tid]
    blk = bytearray(size)
    if tid == 10:  # Q2_K: scales[16] | qs[64] | d | dmin
        scales = values["scales"]  # 16 bytes
        qs = values["qs"]          # 64 bytes
        d = values["d"]; dmin = values["dmin"]
        blk[0:16] = scales
        blk[16:80] = qs
        blk[80:82] = f16(d)
        blk[82:84] = f16(dmin)
    elif tid == 11:  # Q3_K: hmask[32] | qs[64] | scales[12] | d
        hmask = values["hmask"]; qs = values["qs"]; scales = values["scales"]; d = values["d"]
        blk[0:32] = hmask
        blk[32:96] = qs
        blk[96:108] = scales
        blk[108:110] = f16(d)
    elif tid == 12:  # Q4_K: d | dmin | scales[12] | qs[128]
        d = values["d"]; dmin = values["dmin"]; scales = values["scales"]; qs = values["qs"]
        blk[0:2] = f16(d)
        blk[2:4] = f16(dmin)
        blk[4:16] = scales
        blk[16:144] = qs
    elif tid == 13:  # Q5_K: d | dmin | scales[12] | qh[32] | qs[128]
        d = values["d"]; dmin = values["dmin"]; scales = values["scales"]
        qh = values["qh"]; qs = values["qs"]
        blk[0:2] = f16(d)
        blk[2:4] = f16(dmin)
        blk[4:16] = scales
        blk[16:48] = qh
        blk[48:176] = qs
    elif tid == 14:  # Q6_K: ql[128] | qh[64] | scales[16] | d
        ql = values["ql"]; qh = values["qh"]; scales = values["scales"]; d = values["d"]
        blk[0:128] = ql
        blk[128:192] = qh
        blk[192:208] = scales
        blk[208:210] = f16(d)
    elif tid == 15:  # Q8_K: d(f32) | qs[256] | bsums[32]
        d = values["d"]; qs = values["qs"]
        blk[0:4] = struct.pack("<f", float(d))
        blk[4:260] = qs
        blk[260:292] = bytes(32)
    return bytes(blk)


def structured(tid):
    """One block with simple, predictable field values (layout sanity check)."""
    qtype, name, size = TYPES[tid]
    if tid == 10:
        # scales all low-nibble=1, qs all 0x55 (each 2-bit field = 1), d=1, dmin=0 -> all 1.0
        return {"scales": bytes([0x01] * 16), "qs": bytes([0x55] * 64), "d": 1.0, "dmin": 0.0}
    if tid == 11:
        # scales unpack -> all 32 (dl=0), hmask all 0, qs all 0 -> all 0.0
        return {"hmask": bytes([0] * 32), "qs": bytes([0] * 64),
                "scales": bytes([0x20] * 12), "d": 1.0}  # 0x20=32 -> dl = d*(32-32)=0
    if tid == 12:
        # scales all 0 (sc=0,m=0), qs all 0 -> all 0.0
        return {"d": 1.0, "dmin": 1.0, "scales": bytes([0] * 12), "qs": bytes([0] * 128)}
    if tid == 13:
        # scales all 0, qs/qh all 0 -> all 0.0
        return {"d": 1.0, "dmin": 1.0, "scales": bytes([0] * 12), "qh": bytes([0] * 32), "qs": bytes([0] * 128)}
    if tid == 14:
        # scales all 1, d=1, ql/qh all 0 -> q=-32, value = 1*1*(-32) = -32
        return {"ql": bytes([0] * 128), "qh": bytes([0] * 64), "scales": bytes([1] * 16), "d": 1.0}
    if tid == 15:
        # d=1, qs all 1 -> all 1.0
        return {"d": 1.0, "qs": bytes([1] * 256)}


def random_block(tid, seed, scale=20.0):
    """One block with LCG-driven pseudo-random fields."""
    qtype, name, size = TYPES[tid]
    nums = lcg(seed, 400)
    if tid == 10:
        scales = bytes((nums[i] % 256) for i in range(16))
        qs = bytes((nums[16 + i] % 256) for i in range(64))
        d = (nums[80] % 2000 - 1000) / 100.0
        dmin = (nums[81] % 2000 - 1000) / 100.0
        return {"scales": scales, "qs": qs, "d": d, "dmin": dmin}
    if tid == 11:
        hmask = bytes((nums[i] % 256) for i in range(32))
        qs = bytes((nums[32 + i] % 256) for i in range(64))
        # scales bytes chosen so unpacked int8 values are in a modest range
        scales = bytes(((nums[96 + i] % 64)) for i in range(12))
        d = (nums[108] % 2000 - 1000) / 100.0
        return {"hmask": hmask, "qs": qs, "scales": scales, "d": d}
    if tid == 12:
        d = (nums[0] % 2000 - 1000) / 100.0
        dmin = (nums[1] % 2000 - 1000) / 100.0
        scales = bytes((nums[2 + i] % 64) for i in range(12))
        qs = bytes((nums[14 + i] % 256) for i in range(128))
        return {"d": d, "dmin": dmin, "scales": scales, "qs": qs}
    if tid == 13:
        d = (nums[0] % 2000 - 1000) / 100.0
        dmin = (nums[1] % 2000 - 1000) / 100.0
        scales = bytes((nums[2 + i] % 64) for i in range(12))
        qh = bytes((nums[14 + i] % 256) for i in range(32))
        qs = bytes((nums[46 + i] % 256) for i in range(128))
        return {"d": d, "dmin": dmin, "scales": scales, "qh": qh, "qs": qs}
    if tid == 14:
        ql = bytes((nums[i] % 256) for i in range(128))
        qh = bytes((nums[128 + i] % 256) for i in range(64))
        scales = bytes((nums[192 + i] % 256) for i in range(16))  # signed via dequantize
        d = (nums[208] % 2000 - 1000) / 100.0
        return {"ql": ql, "qh": qh, "scales": scales, "d": d}
    if tid == 15:
        d = (nums[0] % 2000 - 1000) / 100.0
        qs = bytes((nums[1 + i] % 256) for i in range(256))
        # make qs signed-ish centered
        return {"d": d, "qs": qs}


vectors = []
for tid in sorted(TYPES):
    qtype, name, size = TYPES[tid]
    blocks = [("structured", structured(tid))]
    for k in range(3):
        blocks.append((f"rand{k}", random_block(tid, 1000 + tid * 10 + k)))
    for bname, fields in blocks:
        blk = make_block(tid, fields)
        expected = dequantize(np.frombuffer(blk, dtype=np.uint8), qtype).astype(np.float32)
        assert expected.size == QK_K, (name, bname, expected.size)
        vectors.append((tid, name, bname, blk, expected.tolist()))
        print(f"{name}/{bname}: {len(blk)} bytes")

out_rs = Path("tests/fixtures/k_quant_vectors.rs")
out_rs.parent.mkdir(parents=True, exist_ok=True)
lines = [
    "// Auto-generated by tools/make_k_quant_vectors.py. DO NOT EDIT.",
    "// K-quant dequantization test vectors (hand-crafted ggml blocks, expected via gguf.quants.dequantize).",
    "",
    "pub struct KQuantVector {",
    "    pub ty: u32,",
    "    pub name: &'static str,",
    "    pub kind: &'static str,",
    "    pub quant: &'static [u8],",
    "    pub expected: &'static [f32],",
    "}",
    "",
    "pub const K_QUANT_VECTORS: &[KQuantVector] = &[",
]
for tid, name, bname, blk, expected in vectors:
    qhex = ", ".join(f"0x{b:02x}" for b in blk)
    exp = ", ".join(f"{v:.9g}f32" for v in expected)
    lines.append(f'    KQuantVector {{ ty: {tid}, name: "{name}", kind: "{bname}",')
    lines.append(f"        quant: &[{qhex}],")
    lines.append(f"        expected: &[{exp}],")
    lines.append("    },")
lines.append("];")
lines.append("")
out_rs.write_text("\n".join(lines))
print(f"wrote {out_rs} ({len(vectors)} vectors)")
