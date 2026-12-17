#!/usr/bin/env python3
"""Write tests/fixtures/expected_<model>.json using the independent NumPy reference.

    python tools/make_expected.py tests/fixtures
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import reference_forward as ref

IDS = [1, 346, 302, 267, 369, 351, 350, 346, 304, 279, 277, 369]
MODELS = ["f32", "f16", "q8_0", "q4_0", "qwen2_f32", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k"]


def main():
    out = sys.argv[1]
    for m in MODELS:
        cfg, w = ref.load(os.path.join(out, f"tiny_{m}.gguf"))
        logits = ref.forward(cfg, w, IDS)
        with open(os.path.join(out, f"expected_{m}.json"), "w") as f:
            json.dump({"tokens": IDS, "logits": np.round(logits, 6).tolist()}, f, separators=(",", ":"))
        print("wrote expected", m, logits.shape)


if __name__ == "__main__":
    main()
