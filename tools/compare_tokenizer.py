#!/usr/bin/env python3
"""Compare tinyllm's tokenizer with llama.cpp's `llama-tokenize` on a corpus of strings.

    python tools/compare_tokenizer.py model.gguf path/to/tinyllm path/to/llama-tokenize
"""
import json
import subprocess
import sys

CASES = [
    "the thing is in the string",
    "hello world",
    "  leading and trailing  ",
    "the the the the",
    "and that was the end of it.",
    "tion ing ere her ate",
    "numbers 12345 and 6789",
    "Mixed CASE Words Here",
    "unicode: é ü 日本語 🎉",
    "tabs\tand\nnewlines\n\nok",
    "a",
    "",
    "<s>special</s> in text",
    "punctuation, like this! Really? Yes - ok.",
    "x" * 300,
    "the " * 200,
    "\u2581already\u2581marked",
    "<0x41> literal byte token text",
]


def llama(tool, model, text, extra):
    r = subprocess.run([tool, "-m", model, "--ids", "--stdin", "--log-disable", *extra],
                       input=text.encode(), capture_output=True)
    out = r.stdout.decode().strip()
    return json.loads(out.splitlines()[-1]) if out else None


def mine(tool, model, text, extra):
    r = subprocess.run([tool, "tokenize", model, "-p", text, *extra], capture_output=True)
    return json.loads(r.stdout.decode().strip().splitlines()[-1])


def main():
    model, mine_bin, llama_bin = sys.argv[1:4]
    bad = 0
    for flags_mine, flags_llama, label in [([], [], "bos+special"), (["--no-special"], ["--no-parse-special"], "no-special"), (["--no-bos"], ["--no-bos"], "no-bos")]:
        for text in CASES:
            a = mine(mine_bin, model, text, flags_mine)
            b = llama(llama_bin, model, text, flags_llama)
            if a != b:
                bad += 1
                print(f"MISMATCH [{label}] {text[:40]!r}\n   tinyllm : {a[:20]}\n   llama.cpp: {b[:20] if b else b}")
    total = 3 * len(CASES)
    print(f"{total - bad}/{total} cases identical")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
