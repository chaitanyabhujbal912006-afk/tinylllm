#!/usr/bin/env python3
"""Independent NumPy reference implementation of the LLaMA/Qwen2 forward pass.

Reads a GGUF with the official `gguf` package, dequantizes weights to float32 and runs a
plain, readable transformer. For Q8_0/Q4_0 weights it also simulates ggml's Q8_0 activation
quantization (llama.cpp quantizes activations before integer dot products), so results can be
compared tightly with both tinyllm and llama.cpp.

    python tools/reference_forward.py model.gguf --ids 1,5,9 --out ref.json
"""
import argparse
import json

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q

QUANT = {Q.Q8_0, Q.Q4_0}
QUANT_K = {Q.Q2_K, Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K}


def q8_roundtrip(x):
    """Quantize to Q8_0 blocks (f16 scale) and back, replicating ggml's runtime
    AVX2 quantizer (id = 127/amax, round-ties-even), which is what llama.cpp
    uses at inference time; the scalar reference quantizer (id = 1/(amax/127),
    half-away) differs in the last ulp and flips bytes on outlier blocks."""
    shp = x.shape
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float32)
    d16 = d.astype(np.float16).astype(np.float32)
    inv = np.where(amax != 0, np.float32(127.0) / np.where(amax != 0, amax, 1), np.float32(0)).astype(np.float32)
    q = np.rint(b * inv)
    return (q * d16).astype(np.float32).reshape(shp)


def q8k_roundtrip(x):
    """Quantize to Q8_K super-blocks (f32 scale, signed max, -127/max) and back,
    replicating ggml's quantize_row_q8_K_ref."""
    shp = x.shape
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 256)
    idx = np.argmax(np.abs(b), axis=1, keepdims=True)
    max_val = np.take_along_axis(b, idx, axis=1)
    nz = max_val != 0
    safe_max = np.where(nz, max_val, np.float32(1.0))
    iscale = np.where(nz, np.float32(-127.0) / safe_max, np.float32(0.0)).astype(np.float32)
    safe_iscale = np.where(nz, iscale, np.float32(1.0))
    d = np.where(nz, np.float32(1.0) / safe_iscale, np.float32(0.0)).astype(np.float32)
    q = np.minimum(np.rint(b * iscale), np.float32(127.0))
    return (q * d).astype(np.float32).reshape(shp)


def load(path):
    r = gguf.GGUFReader(path)
    meta = {k: f.contents() for k, f in r.fields.items()}
    arch = meta["general.architecture"]
    g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
    cfg = dict(
        arch=arch,
        dim=int(g("embedding_length")), layers=int(g("block_count")),
        heads=int(g("attention.head_count")), ffn=int(g("feed_forward_length")),
        eps=float(g("attention.layer_norm_rms_epsilon", 1e-5)),
        base=float(g("rope.freq_base", 10000.0)),
    )
    cfg["kv"] = int(g("attention.head_count_kv", cfg["heads"]))
    cfg["head_dim"] = int(g("attention.key_length", cfg["dim"] // cfg["heads"]))
    cfg["n_rot"] = int(g("rope.dimension_count", cfg["head_dim"]))
    cfg["neox"] = arch == "qwen2"
    w = {}
    for t in r.tensors:
        if t.tensor_type in (Q.F32, Q.F16):
            arr = np.array(t.data, dtype=np.float32)
        else:
            arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        w[t.name] = (arr, t.tensor_type)
    return cfg, w


def rms(x, w, eps):
    return (x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)))) * w


def rope(x, pos, n_rot, base, neox):
    """x: (heads, head_dim) for one position."""
    out = x.copy()
    half = n_rot // 2
    for i in range(half):
        theta = np.float32(pos) * np.float32(base ** (-2.0 * i / n_rot))
        c, s = np.cos(theta), np.sin(theta)
        a, b = (i, i + half) if neox else (2 * i, 2 * i + 1)
        x0, x1 = x[:, a], x[:, b]
        out[:, a] = x0 * c - x1 * s
        out[:, b] = x0 * s + x1 * c
    return out


def forward(cfg, w, tokens):
    d, H, KV, hd = cfg["dim"], cfg["heads"], cfg["kv"], cfg["head_dim"]
    group = H // KV

    def mm(x, name):
        arr, ty = w[name]
        if ty in QUANT:
            x = q8_roundtrip(x)
        elif ty in QUANT_K:
            x = q8k_roundtrip(x)
        return x @ arr.T

    emb, _ = w["token_embd.weight"]
    out_name = "output.weight" if "output.weight" in w else "token_embd.weight"
    T = len(tokens)
    x = emb[np.array(tokens)].astype(np.float32)
    for li in range(cfg["layers"]):
        p = f"blk.{li}."
        xn = rms(x, w[p + "attn_norm.weight"][0], cfg["eps"])
        q = mm(xn, p + "attn_q.weight")
        k = mm(xn, p + "attn_k.weight")
        v = mm(xn, p + "attn_v.weight")
        if p + "attn_q.bias" in w:
            q = q + w[p + "attn_q.bias"][0]
            k = k + w[p + "attn_k.bias"][0]
            v = v + w[p + "attn_v.bias"][0]
        q = q.reshape(T, H, hd)
        k = k.reshape(T, KV, hd)
        v = v.reshape(T, KV, hd)
        for t in range(T):
            q[t] = rope(q[t], t, cfg["n_rot"], cfg["base"], cfg["neox"])
            k[t] = rope(k[t], t, cfg["n_rot"], cfg["base"], cfg["neox"])
        att_out = np.zeros((T, H, hd), dtype=np.float32)
        for h in range(H):
            kh = h // group
            scores = (q[:, h, :] @ k[:, kh, :].T) / np.float32(np.sqrt(hd))
            scores = np.where(np.tril(np.ones((T, T), bool)), scores, -np.inf)
            scores = scores - scores.max(axis=1, keepdims=True)
            pr = np.exp(scores)
            pr = pr / pr.sum(axis=1, keepdims=True)
            att_out[:, h, :] = pr @ v[:, kh, :]
        x = x + mm(att_out.reshape(T, H * hd), p + "attn_output.weight")
        xn = rms(x, w[p + "ffn_norm.weight"][0], cfg["eps"])
        gate = mm(xn, p + "ffn_gate.weight")
        up = mm(xn, p + "ffn_up.weight")
        h_ = (gate / (1.0 + np.exp(-gate))) * up
        x = x + mm(h_, p + "ffn_down.weight")
    x = rms(x, w["output_norm.weight"][0], cfg["eps"])
    return mm(x, out_name).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = [int(s) for s in a.ids.split(",")]
    cfg, w = load(a.model)
    logits = forward(cfg, w, ids)
    json.dump({"tokens": ids, "n_vocab": int(logits.shape[1]), "logits": logits.tolist()}, open(a.out, "w"))


if __name__ == "__main__":
    main()
