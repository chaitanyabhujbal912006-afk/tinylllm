#!/usr/bin/env python3
"""Compare logits dumps from tinyllm / the NumPy reference / llama.cpp.

    python tools/compare_logits.py a.json b.json [--atol 1e-3 --rtol 1e-3]

Prints max abs/rel error, cosine similarity per position, and top-1 agreement. Exits 1 when
the tolerance is violated.
"""
import argparse
import json
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    A = np.array(json.load(open(args.a))["logits"], dtype=np.float64)
    B = np.array(json.load(open(args.b))["logits"], dtype=np.float64)
    if A.shape != B.shape:
        print(f"shape mismatch {A.shape} vs {B.shape}")
        return 1
    diff = np.abs(A - B)
    scale = np.maximum(np.abs(B), 1.0)
    cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    top1 = (A.argmax(1) == B.argmax(1)).mean()
    ok = bool((diff <= args.atol + args.rtol * np.abs(B)).all())
    print(f"max_abs={diff.max():.3e} max_rel={(diff / scale).max():.3e} min_cos={cos.min():.8f} "
          f"top1_agree={top1:.2%} positions={A.shape[0]} -> {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
