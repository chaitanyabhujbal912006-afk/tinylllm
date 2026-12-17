"""Compare tinyllm tokenize output against llama-tokenize across SPM and BPE models."""

import argparse
import json
import os
import subprocess
import sys
import tempfile


def tokenize_llama(exe, model, text, extra):
    fd, path = tempfile.mkstemp(prefix="tinyllm_tok_", suffix=".bin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
        cmd = [exe, "-m", model, "--ids", "--no-escape", "-bf", path, "--log-disable", *extra]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        raw = r.stdout.decode("utf-8").strip()
        return json.loads(raw) if raw else []
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def tokenize_tiny(exe, model, text, extra):
    r = subprocess.run(
        [exe, "tokenize", model, "-p", text, *extra],
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(r.stdout.decode("utf-8"))


def compare_model(model, tiny, llama, cases):
    modes = [
        ("default", [], []),
        ("no-special", ["--no-special"], ["--no-parse-special"]),
        ("no-bos", ["--no-bos"], ["--no-bos"]),
    ]
    bad = 0
    total = 0
    for mode_name, t_flags, l_flags in modes:
        for text in cases:
            total += 1
            got = tokenize_tiny(tiny, model, text, t_flags)
            want = tokenize_llama(llama, model, text, l_flags)
            if got != want:
                bad += 1
                print(
                    f"MISMATCH [{os.path.basename(model)} | {mode_name}] {text!r}:\n"
                    f"  tinyllm:   {got}\n  llama.cpp: {want}"
                )
    return total, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tinyllm")
    ap.add_argument("llama_tokenize")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--bpe-suite", action="store_true", help="Also verify temporary BPE models across llama-bpe, qwen2, gpt-2, default")
    a = ap.parse_args()
    a.model = os.path.abspath(a.model)
    a.tinyllm = os.path.abspath(a.tinyllm)
    a.llama_tokenize = os.path.abspath(a.llama_tokenize)

    corpus_path = a.corpus
    if corpus_path is None:
        default_corpus = os.path.join(
            os.path.dirname(__file__), "..", "tests", "fixtures", "tokenizer_corpus.json"
        )
        if os.path.exists(default_corpus):
            corpus_path = default_corpus

    with open(corpus_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    total, bad = compare_model(a.model, a.tinyllm, a.llama_tokenize, cases)

    if a.bpe_suite:
        sys.path.insert(0, os.path.dirname(__file__))
        import make_tiny_models as mtm
        import numpy as np

        bpe_tokens, bpe_types, bpe_merges = mtm.build_bpe_vocab()
        cfg = dict(dim=64, heads=4, kv=2, head_dim=16, ffn=128, layers=2, ctx=128)
        rng = np.random.default_rng(1234)
        weights = mtm.make_weights(rng, cfg, len(bpe_tokens), False)
        with tempfile.TemporaryDirectory() as tmp:
            for pre in ["llama-bpe", "qwen2", "gpt-2", "default"]:
                path = os.path.join(tmp, f"bpe_{pre}.gguf")
                mtm.write_model(
                    path, "llama", cfg, weights, mtm.Q.F32, mtm.Q.F32, False,
                    bpe_tokens, None, bpe_types, tok_model="gpt2", bpe_pre=pre, merges=bpe_merges,
                )
                t_sub, b_sub = compare_model(path, a.tinyllm, a.llama_tokenize, cases)
                total += t_sub
                bad += b_sub

    print(f"checked {total} cases across {len(cases)} corpus entries; mismatches: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
