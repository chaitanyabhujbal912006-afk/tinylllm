#!/usr/bin/env python3
"""Generate tiny, deterministic, random-weight GGUF models for testing tinyllm.

The files are written with the *official* `gguf` Python package, so loading them in tinyllm
also validates the parser against the canonical writer. Run:

    pip install numpy gguf
    python tools/make_tiny_models.py tests/fixtures
"""
import argparse
import os

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q
from gguf.quants import quantize

K_TYPES = {Q.Q2_K, Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K}


def _pack_k4_scales(sc, mn):
    """Inverse of ggml get_scale_min_k4: pack 8 6-bit scales + 8 6-bit mins into 12 bytes."""
    s = bytearray(12)
    for j in range(4):
        s[j] = (int(sc[j]) & 63) | ((int(sc[j + 4]) >> 4) << 6)
        s[j + 4] = (int(mn[j]) & 63) | ((int(mn[j + 4]) >> 4) << 6)
        s[j + 8] = (int(sc[j + 4]) & 0x0F) | ((int(mn[j + 4]) & 0x0F) << 4)
    return bytes(s)


def _quantize_k4_or_k5(arr, is_q5):
    """Pack a 2D float32 array (cols % 256 == 0) into Q4_K or Q5_K blocks."""
    rows, cols = arr.shape
    assert cols % 256 == 0
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(rows * (cols // 256), 8, 32)
    qmax = 31.0 if is_q5 else 15.0
    bsize = 176 if is_q5 else 144
    out = np.empty((blocks.shape[0], bsize), dtype=np.uint8)
    for bi, blk in enumerate(blocks):
        xmin = blk.min(axis=1)
        xmax = blk.max(axis=1)
        mins = np.maximum(0.0, -xmin)
        scales = (xmax + mins) / qmax
        d = float(scales.max() / 63.0) if scales.max() > 0 else 0.0
        dmin = float(mins.max() / 63.0) if mins.max() > 0 else 0.0
        d16 = float(np.float16(d))
        dm16 = float(np.float16(dmin))
        sc = np.clip(np.rint(scales / d16) if d16 > 0 else np.zeros(8), 0, 63).astype(np.int32)
        mn = np.clip(np.rint(mins / dm16) if dm16 > 0 else np.zeros(8), 0, 63).astype(np.int32)
        qs = np.zeros(128, dtype=np.uint8)
        qh = np.zeros(32, dtype=np.uint8)
        for ci in range(4):
            for half, shift in ((0, 0), (1, 4)):
                g = 2 * ci + half
                eff_d = d16 * sc[g]
                eff_m = dm16 * mn[g]
                if eff_d > 0:
                    q = np.clip(np.rint((blk[g] + eff_m) / eff_d), 0, int(qmax)).astype(np.uint8)
                else:
                    q = np.zeros(32, dtype=np.uint8)
                qs[ci * 32:(ci + 1) * 32] |= (q & 0x0F) << shift
                if is_q5:
                    qh |= ((q >> 4) & 1) << g
        row_b = bytearray(bsize)
        row_b[0:2] = np.float16(d16).tobytes()
        row_b[2:4] = np.float16(dm16).tobytes()
        row_b[4:16] = _pack_k4_scales(sc, mn)
        if is_q5:
            row_b[16:48] = qh.tobytes()
            row_b[48:176] = qs.tobytes()
        else:
            row_b[16:144] = qs.tobytes()
        out[bi] = np.frombuffer(row_b, dtype=np.uint8)
    return out.reshape(rows, (cols // 256) * bsize)


def _quantize_q2_k(arr):
    rows, cols = arr.shape
    assert cols % 256 == 0
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(rows * (cols // 256), 16, 16)
    out = np.empty((blocks.shape[0], 84), dtype=np.uint8)
    for bi, blk in enumerate(blocks):
        xmin = blk.min(axis=1)
        xmax = blk.max(axis=1)
        mins = np.maximum(0.0, -xmin)
        scales = (xmax + mins) / 3.0
        d = float(scales.max() / 15.0) if scales.max() > 0 else 0.0
        dmin = float(mins.max() / 15.0) if mins.max() > 0 else 0.0
        d16 = float(np.float16(d))
        dm16 = float(np.float16(dmin))
        sc = np.clip(np.rint(scales / d16) if d16 > 0 else np.zeros(16), 0, 15).astype(np.uint8)
        mn = np.clip(np.rint(mins / dm16) if dm16 > 0 else np.zeros(16), 0, 15).astype(np.uint8)
        qs = np.zeros(64, dtype=np.uint8)
        for ci in range(2):
            for s_idx in range(4):
                shift = s_idx * 2
                for sub in range(2):
                    g = ci * 8 + s_idx * 2 + sub
                    eff_d = d16 * int(sc[g])
                    eff_m = dm16 * int(mn[g])
                    if eff_d > 0:
                        q = np.clip(np.rint((blk[g] + eff_m) / eff_d), 0, 3).astype(np.uint8)
                    else:
                        q = np.zeros(16, dtype=np.uint8)
                    qs[ci * 32 + sub * 16:ci * 32 + (sub + 1) * 16] |= q << shift
        row_b = bytearray(84)
        row_b[0:16] = (sc | (mn << 4)).tobytes()
        row_b[16:80] = qs.tobytes()
        row_b[80:82] = np.float16(d16).tobytes()
        row_b[82:84] = np.float16(dm16).tobytes()
        out[bi] = np.frombuffer(row_b, dtype=np.uint8)
    return out.reshape(rows, (cols // 256) * 84)


def _quantize_q3_k(arr):
    rows, cols = arr.shape
    assert cols % 256 == 0
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(rows * (cols // 256), 16, 16)
    out = np.empty((blocks.shape[0], 110), dtype=np.uint8)
    for bi, blk in enumerate(blocks):
        amax = np.abs(blk).max(axis=1)
        scales = amax / 4.0
        d = float(scales.max() / 31.0) if scales.max() > 0 else 0.0
        d16 = float(np.float16(d))
        sc_signed = np.clip(np.rint(scales / d16) if d16 > 0 else np.zeros(16), -32, 31).astype(np.int32)
        sc_u6 = (sc_signed + 32).astype(np.uint8)
        sc_raw = bytearray(12)
        for k in range(4):
            sc_raw[k] = (int(sc_u6[k]) & 0x0F) | ((int(sc_u6[k + 8]) & 0x0F) << 4)
            sc_raw[k + 4] = (int(sc_u6[k + 4]) & 0x0F) | ((int(sc_u6[k + 12]) & 0x0F) << 4)
            sc_raw[k + 8] = (
                ((int(sc_u6[k]) >> 4) & 3)
                | (((int(sc_u6[k + 4]) >> 4) & 3) << 2)
                | (((int(sc_u6[k + 8]) >> 4) & 3) << 4)
                | (((int(sc_u6[k + 12]) >> 4) & 3) << 6)
            )
        hmask = np.zeros(32, dtype=np.uint8)
        qs = np.zeros(64, dtype=np.uint8)
        for ci in range(2):
            for s_idx in range(4):
                shift = s_idx * 2
                m_bit = 1 << (ci * 4 + s_idx)
                for sub in range(2):
                    g = ci * 8 + s_idx * 2 + sub
                    dl = d16 * int(sc_signed[g])
                    if dl != 0:
                        q = np.clip(np.rint(blk[g] / dl), -4, 3).astype(np.int32)
                    else:
                        q = np.zeros(16, dtype=np.int32)
                    qs[ci * 32 + sub * 16:ci * 32 + (sub + 1) * 16] |= ((q & 3).astype(np.uint8) << shift)
                    hmask[sub * 16:(sub + 1) * 16] |= np.where(q >= 0, np.uint8(m_bit), np.uint8(0))
        row_b = bytearray(110)
        row_b[0:32] = hmask.tobytes()
        row_b[32:96] = qs.tobytes()
        row_b[96:108] = sc_raw
        row_b[108:110] = np.float16(d16).tobytes()
        out[bi] = np.frombuffer(row_b, dtype=np.uint8)
    return out.reshape(rows, (cols // 256) * 110)


def _quantize_q6_k(arr):
    rows, cols = arr.shape
    assert cols % 256 == 0
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(rows * (cols // 256), 16, 16)
    out = np.empty((blocks.shape[0], 210), dtype=np.uint8)
    for bi, blk in enumerate(blocks):
        amax = np.abs(blk).max(axis=1)
        scales = amax / 32.0
        d = float(scales.max() / 127.0) if scales.max() > 0 else 0.0
        d16 = float(np.float16(d))
        sc = np.clip(np.rint(scales / d16) if d16 > 0 else np.zeros(16), -128, 127).astype(np.int8)
        u = np.zeros((16, 16), dtype=np.uint8)
        for g in range(16):
            dl = d16 * int(sc[g])
            if dl != 0:
                q = np.clip(np.rint(blk[g] / dl), -32, 31).astype(np.int32)
            else:
                q = np.zeros(16, dtype=np.int32)
            u[g] = (q + 32).astype(np.uint8)
        u_flat = u.reshape(2, 4, 32)
        ql = np.zeros(128, dtype=np.uint8)
        qh = np.zeros(64, dtype=np.uint8)
        for ci in range(2):
            q1, q2, q3, q4 = u_flat[ci]
            ql[ci * 64:ci * 64 + 32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
            ql[ci * 64 + 32:ci * 64 + 64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
            qh[ci * 32:ci * 32 + 32] = (
                ((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6)
            )
        row_b = bytearray(210)
        row_b[0:128] = ql.tobytes()
        row_b[128:192] = qh.tobytes()
        row_b[192:208] = sc.tobytes()
        row_b[208:210] = np.float16(d16).tobytes()
        out[bi] = np.frombuffer(row_b, dtype=np.uint8)
    return out.reshape(rows, (cols // 256) * 210)


def quantize_tensor(arr, t):
    if t == Q.Q2_K:
        return _quantize_q2_k(arr)
    if t == Q.Q3_K:
        return _quantize_q3_k(arr)
    if t == Q.Q4_K:
        return _quantize_k4_or_k5(arr, False)
    if t == Q.Q5_K:
        return _quantize_k4_or_k5(arr, True)
    if t == Q.Q6_K:
        return _quantize_q6_k(arr)
    return quantize(arr, t)

SPACE = "\u2581"

PIECES = (
    [SPACE] + list("abcdefghijklmnopqrstuvwxyz") + list("0123456789") + list(".,'-!?")
    + [SPACE + c for c in "tasiwcobfhmpdl"]
    + ["th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te", "of",
       "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le"]
    + [SPACE + p for p in ["the", "of", "and", "to", "in", "is", "that", "it", "was", "for", "on", "are",
                           "with", "as", "his", "they", "be", "at", "one", "have", "this", "from"]]
    + ["the", "ing", "and", "ion", "tion", "ent", "ere", "her", "ate", "ver", "ter", "that", "ould"]
)


def build_vocab():
    tokens = ["<unk>", "<s>", "</s>"]
    scores = [0.0, 0.0, 0.0]
    types = [2, 3, 3]
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(0.0)
        types.append(6)
    seen = set(tokens)
    for i, p in enumerate(PIECES):
        if p in seen:
            continue
        seen.add(p)
        tokens.append(p)
        # longer pieces score higher so merges are preferred; tiny jitter breaks ties deterministically
        scores.append(float(-12.0 + 2.0 * len(p.replace(SPACE, " ")) - i * 1e-3))
        types.append(1)
    return tokens, scores, types


def gpt2_bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_bpe_vocab():
    b2u = gpt2_bytes_to_unicode()
    sp = b2u[ord(" ")]
    nl = b2u[ord("\n")]
    tokens = ["<|unk|>", "<|begin_of_text|>", "<|eot_id|>", "<|im_start|>", "<|im_end|>"]
    types = [2, 3, 3, 3, 3]
    seen = set(tokens)
    for b in range(256):
        ch = b2u[b]
        seen.add(ch)
        tokens.append(ch)
        types.append(1)

    pair_specs = [
        ("t", "h"), ("th", "e"), (sp, "t"), (sp + "t", "he"),
        ("i", "n"), ("in", "g"), ("e", "r"), ("a", "n"), ("an", "d"),
        (sp, "a"), (sp + "a", "nd"), (sp, "i"), (sp + "i", "n"),
        ("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"),
        (sp, "h"), (sp + "h", "e"), (sp + "he", "ll"), (sp + "hell", "o"),
        ("w", "o"), ("r", "l"), ("wo", "rl"), ("worl", "d"),
        (sp, "w"), (sp + "w", "o"), (sp + "wo", "rl"), (sp + "worl", "d"),
        ("f", "o"), ("fo", "o"), (sp, "f"), (sp + "f", "o"), (sp + "fo", "o"),
        ("b", "a"), ("ba", "r"), ("'", "s"), ("'", "t"), ("'", "m"),
        ("'", "R"), ("'R", "E"), ("'", "r"), ("'r", "e"),
        ("1", "2"), ("12", "3"), (sp, sp), (nl, nl),
        ("=", "="), ("!", "="), ("-", ">"), ("/", "/"),
        (b2u[0xC3], b2u[0xA9]),  # UTF-8 'é'
    ]
    merges = []
    for left, right in pair_specs:
        merges.append(f"{left} {right}")
        merged = left + right
        if merged not in seen:
            seen.add(merged)
            tokens.append(merged)
            types.append(1)
    return tokens, types, merges


def make_weights(rng, cfg, vocab, biases):
    d, h, kv, hd, ff, L = cfg["dim"], cfg["heads"], cfg["kv"], cfg["head_dim"], cfg["ffn"], cfg["layers"]
    r = lambda *s, sc=0.12: (rng.standard_normal(s) * sc).astype(np.float32)
    n = lambda k: (1.0 + 0.1 * rng.standard_normal(k)).astype(np.float32)
    w = {
        "token_embd.weight": r(vocab, d, sc=0.3),
        "output_norm.weight": n(d),
        "output.weight": r(vocab, d, sc=0.2),
    }
    for i in range(L):
        p = f"blk.{i}."
        w[p + "attn_norm.weight"] = n(d)
        w[p + "attn_q.weight"] = r(h * hd, d)
        w[p + "attn_k.weight"] = r(kv * hd, d)
        w[p + "attn_v.weight"] = r(kv * hd, d)
        w[p + "attn_output.weight"] = r(d, h * hd)
        if biases:
            w[p + "attn_q.bias"] = r(h * hd, sc=0.1)
            w[p + "attn_k.bias"] = r(kv * hd, sc=0.1)
            w[p + "attn_v.bias"] = r(kv * hd, sc=0.1)
        w[p + "ffn_norm.weight"] = n(d)
        w[p + "ffn_gate.weight"] = r(ff, d)
        w[p + "ffn_up.weight"] = r(ff, d)
        w[p + "ffn_down.weight"] = r(d, ff)
    return w


def write_model(
    path, arch, cfg, weights, mat_type, out_type, tied, tokens, scores, types,
    tok_model="llama", bpe_pre=None, merges=None,
):
    w = gguf.GGUFWriter(path, arch)
    w.add_name(f"tiny-{arch}-{mat_type.name.lower()}")
    w.add_context_length(cfg["ctx"])
    w.add_embedding_length(cfg["dim"])
    w.add_block_count(cfg["layers"])
    w.add_feed_forward_length(cfg["ffn"])
    w.add_head_count(cfg["heads"])
    w.add_head_count_kv(cfg["kv"])
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(cfg["head_dim"])
    w.add_file_type(0)
    w.add_tokenizer_model(tok_model)
    w.add_token_list(tokens)
    if tok_model == "gpt2":
        pre = bpe_pre or "llama-bpe"
        w.add_tokenizer_pre(pre)
        w.add_token_types(types)
        w.add_token_merges(merges or [])
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_unk_token_id(0)
        w.add_add_bos_token(pre in ("llama3", "llama-v3", "llama-bpe"))
        w.add_add_eos_token(False)
    else:
        w.add_token_scores(scores)
        w.add_token_types(types)
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_unk_token_id(0)
        w.add_add_bos_token(True)
        w.add_add_space_prefix(True)
    for name, arr in weights.items():
        if name == "output.weight" and tied:
            continue
        is_matrix = arr.ndim == 2
        t = (out_type if name == "output.weight" else mat_type) if is_matrix else Q.F32
        if t == Q.F32:
            w.add_tensor(name, arr)
        elif t == Q.F16:
            w.add_tensor(name, arr.astype(np.float16))
        else:
            w.add_tensor(name, quantize_tensor(arr, t), raw_dtype=t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    tokens, scores, types = build_vocab()
    cfg = dict(dim=64, heads=4, kv=2, head_dim=16, ffn=128, layers=2, ctx=128)
    cfg_k = dict(dim=256, heads=4, kv=2, head_dim=64, ffn=512, layers=2, ctx=128)
    variants = [
        # name,               arch,    matrices, output, tied,  biases, cfg,   seed_offset
        ("tiny_f32.gguf",     "llama", Q.F32,  Q.F32,  False, False, cfg,   0),
        ("tiny_f16.gguf",     "llama", Q.F16,  Q.F16,  False, False, cfg,   0),
        ("tiny_q8_0.gguf",    "llama", Q.Q8_0, Q.Q8_0, True,  False, cfg,   0),  # tied embeddings
        ("tiny_q4_0.gguf",    "llama", Q.Q4_0, Q.Q8_0, False, False, cfg,   0),  # mixed types
        ("tiny_qwen2_f32.gguf", "qwen2", Q.F32, Q.F32, False, True,  cfg,   0),  # neox RoPE + qkv biases
        # 256-dim K-quant variants (row lengths must be multiples of 256); seed_offset avoids Q8_K half-integer ties
        ("tiny_q2_k.gguf",    "llama", Q.Q2_K, Q.Q6_K, False, False, cfg_k, 10),
        ("tiny_q3_k.gguf",    "llama", Q.Q3_K, Q.Q6_K, False, False, cfg_k, 10),
        ("tiny_q4_k.gguf",    "llama", Q.Q4_K, Q.Q6_K, False, False, cfg_k, 10),  # Q4_K_M-style mix
        ("tiny_q5_k.gguf",    "llama", Q.Q5_K, Q.Q6_K, False, False, cfg_k, 10),
        ("tiny_q6_k.gguf",    "llama", Q.Q6_K, Q.Q6_K, False, False, cfg_k, 10),
    ]
    for fname, arch, mt, ot, tied, biases, c, seed_off in variants:
        rng = np.random.default_rng(a.seed + seed_off)
        weights = make_weights(rng, c, len(tokens), biases)
        write_model(os.path.join(a.outdir, fname), arch, c, weights, mt, ot, tied, tokens, scores, types)
        print("wrote", fname, os.path.getsize(os.path.join(a.outdir, fname)), "bytes; vocab", len(tokens))

    bpe_tokens, bpe_types, bpe_merges = build_bpe_vocab()
    for fname, pre in [("tiny_bpe.gguf", "llama-bpe")]:
        rng = np.random.default_rng(a.seed + 20)
        weights = make_weights(rng, cfg, len(bpe_tokens), False)
        write_model(
            os.path.join(a.outdir, fname), "llama", cfg, weights, Q.F32, Q.F32, False,
            bpe_tokens, None, bpe_types, tok_model="gpt2", bpe_pre=pre, merges=bpe_merges,
        )
        print("wrote", fname, os.path.getsize(os.path.join(a.outdir, fname)), "bytes; vocab", len(bpe_tokens))


if __name__ == "__main__":
    main()
