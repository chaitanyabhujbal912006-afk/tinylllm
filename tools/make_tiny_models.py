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


def write_model(path, arch, cfg, weights, mat_type, out_type, tied, tokens, scores, types):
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
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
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
            w.add_tensor(name, quantize(arr, t), raw_dtype=t)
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
    variants = [
        # name,              arch,    matrices, output, tied,  biases
        ("tiny_f32.gguf",     "llama", Q.F32,  Q.F32,  False, False),
        ("tiny_f16.gguf",     "llama", Q.F16,  Q.F16,  False, False),
        ("tiny_q8_0.gguf",    "llama", Q.Q8_0, Q.Q8_0, True,  False),  # tied embeddings
        ("tiny_q4_0.gguf",    "llama", Q.Q4_0, Q.Q8_0, False, False),  # mixed types
        ("tiny_qwen2_f32.gguf", "qwen2", Q.F32, Q.F32, False, True),   # neox RoPE + qkv biases
    ]
    for fname, arch, mt, ot, tied, biases in variants:
        rng = np.random.default_rng(a.seed)
        weights = make_weights(rng, cfg, len(tokens), biases)
        write_model(os.path.join(a.outdir, fname), arch, cfg, weights, mt, ot, tied, tokens, scores, types)
        print("wrote", fname, os.path.getsize(os.path.join(a.outdir, fname)), "bytes; vocab", len(tokens))


if __name__ == "__main__":
    main()
