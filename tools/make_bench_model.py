#!/usr/bin/env python3
"""Generate a larger random-weight LLaMA-style GGUF (~125M parameters) for benchmarking.

Weights are random, so the output text is meaningless; the file exists to measure *speed*
on identical input for tinyllm and llama.cpp.

    python tools/make_bench_model.py out.gguf --type q8_0   # or q4_0
"""
import argparse

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q
from gguf.quants import quantize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--type", choices=["q8_0", "q4_0", "f16"], default="q8_0")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=2048)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--ctx", type=int, default=2048)
    a = ap.parse_args()
    qt = {"q8_0": Q.Q8_0, "q4_0": Q.Q4_0, "f16": Q.F16}[a.type]
    hd = a.dim // a.heads
    rng = np.random.default_rng(7)

    def mat(rows, cols):
        arr = (rng.standard_normal((rows, cols), dtype=np.float32) * 0.05).astype(np.float32)
        if qt == Q.F16:
            return arr.astype(np.float16), None
        return quantize(arr, qt), qt

    w = gguf.GGUFWriter(a.out, "llama")
    w.add_name("bench-synthetic")
    w.add_context_length(a.ctx)
    w.add_embedding_length(a.dim)
    w.add_block_count(a.layers)
    w.add_feed_forward_length(a.ffn)
    w.add_head_count(a.heads)
    w.add_head_count_kv(a.kv)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(hd)
    w.add_file_type(0)
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
    tokens += [f"t{i}" for i in range(a.vocab - len(tokens))]
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * len(tokens))
    w.add_token_types([2, 3, 3] + [6] * 256 + [1] * (len(tokens) - 259))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def put(name, pair):
        arr, raw = pair
        if raw is None:
            w.add_tensor(name, arr)
        else:
            w.add_tensor(name, arr, raw_dtype=raw)

    ones = lambda n: np.ones(n, dtype=np.float32)
    put("token_embd.weight", mat(a.vocab, a.dim))
    w.add_tensor("output_norm.weight", ones(a.dim))
    put("output.weight", mat(a.vocab, a.dim))
    for i in range(a.layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", ones(a.dim))
        put(p + "attn_q.weight", mat(a.heads * hd, a.dim))
        put(p + "attn_k.weight", mat(a.kv * hd, a.dim))
        put(p + "attn_v.weight", mat(a.kv * hd, a.dim))
        put(p + "attn_output.weight", mat(a.dim, a.heads * hd))
        w.add_tensor(p + "ffn_norm.weight", ones(a.dim))
        put(p + "ffn_gate.weight", mat(a.ffn, a.dim))
        put(p + "ffn_up.weight", mat(a.ffn, a.dim))
        put(p + "ffn_down.weight", mat(a.dim, a.ffn))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
