#!/usr/bin/env python3
"""Verify tinyllm against llama.cpp on a REAL pretrained model.

For each prompt: tokenize with llama-tokenize (and check tinyllm tokenizes
identically), compare logits at every position, and compare greedy token ids.

    python tools/verify_real_model.py --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf \
        --tinyllm target/release/tinyllm \
        --llama-bin $LLAMACPP_DIR/build/bin \
        --logits-bin /tmp/llamacpp_logits --greedy-bin /tmp/llamacpp_greedy \
        [--out DIR] [--threads 4] [--greedy 64] [--atol 1e-3]

Exits non-zero if any tokenizer differs, any max abs logit error exceeds
--atol, or greedy ids diverge. On greedy divergence it prints the top-2
logits from both engines at the diverging position (a tie within float
noise is the only acceptable explanation, and it must be shown, not assumed).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

LONG_TEXT = (
    "The history of the Roman Empire spans many centuries, from the founding "
    "of Rome through the republic and into the imperial period. Trade routes "
    "connected distant provinces, and Roman law influenced legal systems "
    "across Europe for generations after the empire's fall. "
) * 40

PROMPTS = [
    ("english", "The capital of France is"),
    ("code", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
             "    pivot = arr[len(arr) // 2]\n    # partition the array around the pivot\n    "),
    ("nonascii", "Bonjour le monde ! \u3053\u3093\u306b\u3061\u306f\u4e16\u754c\u3002"
                 "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3067\u3059\u3002 "
                 "Caf\u00e9, r\u00e9sum\u00e9, na\u00efve, \u00fcber cool \U0001f389\n"),
    ("long300", LONG_TEXT),          # truncated to exactly 310 ids below
    ("special", "<|user|>Hello, who are you?<|end|><|assistant|>I am an AI"),
    ("numbers", "The result of 12345 + 6789 is 20134, and 7 * 8 = 56, roughly pi = 3.14159."),
]

LONG_TOKENS = 310


def run(cmd, inp=None, env=None):
    r = subprocess.run(cmd, input=inp, capture_output=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{r.stderr.decode(errors='replace')[:2000]}")
    return r.stdout


def llama_ids(llama_bin_dir, model, text):
    out = run([os.path.join(llama_bin_dir, "llama-tokenize"), "-m", model,
               "--ids", "--stdin", "--log-disable"], inp=text.encode())
    for line in reversed(out.decode().strip().splitlines()):
        if line.strip().startswith("["):
            return json.loads(line)
    raise RuntimeError("no id list in llama-tokenize output")


def tiny_ids(tinyllm, model, text):
    out = run([tinyllm, "tokenize", model, "-p", text])
    return json.loads(out.decode().strip().splitlines()[-1])


def top2(row):
    idx = np.argpartition(row, -2)[-2:]
    idx = idx[np.argsort(row[idx])[::-1]]
    return [(int(i), float(row[i])) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tinyllm", default="target/release/tinyllm")
    ap.add_argument("--llama-bin", default=os.path.join(os.environ.get("LLAMACPP_DIR", ""), "build", "bin"))
    ap.add_argument("--logits-bin", required=True)
    ap.add_argument("--greedy-bin", required=True)
    ap.add_argument("--out", default="real-model-check")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--greedy", type=int, default=64)
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--only", default=None, help="comma-separated prompt names to run (default: all)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = args.llama_bin + os.pathsep + env.get("PATH", "")
    fail = False
    worst = 0.0

    names = args.only.split(",") if args.only else [n for n, _ in PROMPTS]
    for name, text in PROMPTS:
        if name not in names:
            continue
        ids = llama_ids(args.llama_bin, args.model, text)
        if name == "long300":
            ids = ids[:LONG_TOKENS]
        tids = tiny_ids(args.tinyllm, args.model, text)
        if name == "long300":
            tids = tids[:LONG_TOKENS]
        tok_ok = ids == tids
        if not tok_ok:
            fail = True
            print(f"[{name}] TOKENIZER MISMATCH llama={ids[:20]} tinyllm={tids[:20]} "
                  f"(lens {len(ids)} vs {len(tids)})")
        ids_csv = ",".join(map(str, ids))
        n_ctx = max(512, len(ids) + args.greedy + 16)

        rs_out = run([args.tinyllm, "logits", args.model, "--ids", ids_csv, "--all",
                      "--ctx", str(n_ctx), "--threads", str(args.threads)])
        rs_file = os.path.join(args.out, f"{name}_tinyllm_logits.json")
        open(rs_file, "wb").write(rs_out)
        ll_file = os.path.join(args.out, f"{name}_llamacpp_logits.json")
        run([args.logits_bin, args.model, ids_csv, ll_file, str(args.threads), str(n_ctx)], env=env)
        A = np.array(json.load(open(rs_file))["logits"], dtype=np.float64)
        B = np.array(json.load(open(ll_file))["logits"], dtype=np.float64)
        if A.shape != B.shape:
            fail = True
            print(f"[{name}] SHAPE MISMATCH tinyllm={A.shape} llama.cpp={B.shape}")
            continue
        max_abs = float(np.abs(A - B).max())
        worst = max(worst, max_abs)
        top1 = float((A.argmax(1) == B.argmax(1)).mean())
        ok = max_abs <= args.atol
        fail = fail or not ok
        print(f"[{name}] tokens={len(ids)} tok_match={tok_ok} max_abs={max_abs:.3e} "
              f"top1={top1:.2%} logits={'OK' if ok else 'FAIL'}")

        g_rs = json.loads(run([args.tinyllm, "greedy", args.model, "--ids", ids_csv,
                               "-n", str(args.greedy), "--ctx", str(n_ctx),
                               "--threads", str(args.threads)]))["generated"]
        g_ll_file = os.path.join(args.out, f"{name}_llamacpp_greedy.json")
        run([args.greedy_bin, args.model, ids_csv, str(args.greedy), g_ll_file,
             str(args.threads), str(n_ctx)], env=env)
        g_ll = json.load(open(g_ll_file))["generated"]
        div = next((i for i, (a, b) in enumerate(zip(g_rs, g_ll)) if a != b), None)
        if div is None and len(g_rs) == len(g_ll) == args.greedy:
            print(f"[{name}] greedy: {args.greedy}/{args.greedy} ids identical")
        else:
            fail = True
            print(f"[{name}] GREEDY DIVERGES at generated index {div}: "
                  f"tinyllm={g_rs[div:div+3] if div is not None else g_rs} "
                  f"llama.cpp={g_ll[div:div+3] if div is not None else g_ll} "
                  f"(lens {len(g_rs)} vs {len(g_ll)})")
            if div is not None:
                prefix = ids + g_rs[:div]
                pcsv = ",".join(map(str, prefix))
                t_last = np.array(json.loads(run([args.tinyllm, "logits", args.model,
                                                   "--ids", pcsv, "--ctx", str(n_ctx)]))["logits"][0])
                d_file = os.path.join(args.out, f"{name}_diverge_llamacpp_logits.json")
                run([args.logits_bin, args.model, pcsv, d_file, str(args.threads),
                     str(n_ctx), "last"], env=env)
                l_last = np.array(json.load(open(d_file))["logits"][0])
                print(f"[{name}]   top2 tinyllm={top2(t_last)} llama.cpp={top2(l_last)} "
                      f"gap_in_tinyllm={top2(t_last)[0][1]-top2(t_last)[1][1]:.3e}")

    print(f"\nworst max_abs over prompts: {worst:.3e} (atol {args.atol:g}) -> {'FAIL' if fail else 'OK'}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
