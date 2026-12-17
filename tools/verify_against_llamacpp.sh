#!/usr/bin/env bash
# Three-way verification: tinyllm vs the NumPy reference vs real llama.cpp.
#
#   LLAMACPP_DIR=/path/to/llama.cpp tools/verify_against_llamacpp.sh
#
# Prerequisites: a llama.cpp checkout built into $LLAMACPP_DIR/build (targets: llama,
# llama-tokenize), a C++ compiler, `pip install numpy gguf`, and `cargo build --release`.
set -euo pipefail
: "${LLAMACPP_DIR:?set LLAMACPP_DIR to a built llama.cpp checkout}"
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)
IDS=1,346,302,267,369,351,350,346,304,279,277,369,5,17,100,3,3,200

echo "== building llamacpp_logits"
g++ -O1 -std=c++17 -Wno-deprecated-declarations -I "$LLAMACPP_DIR/include" -I "$LLAMACPP_DIR/ggml/include" \
    tools/llamacpp_logits.cpp -L "$LLAMACPP_DIR/build/bin" -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$LLAMACPP_DIR/build/bin" -o "$OUT/llamacpp_logits"

echo "== regenerating fixtures with the official gguf writer"
python3 tools/make_tiny_models.py "$OUT/fixtures" >/dev/null

fail=0
for m in f32 f16 q8_0 q4_0 qwen2_f32 q2_k q3_k q4_k q5_k q6_k; do
  model="$OUT/fixtures/tiny_$m.gguf"
  ./target/release/tinyllm logits "$model" --ids "$IDS" --all > "$OUT/rs_$m.json"
  python3 tools/reference_forward.py "$model" --ids "$IDS" --out "$OUT/np_$m.json"
  "$OUT/llamacpp_logits" "$model" "$IDS" "$OUT/ll_$m.json" 1 2>/dev/null
  printf '%-10s tinyllm/llama.cpp: ' "$m"; python3 tools/compare_logits.py "$OUT/rs_$m.json" "$OUT/ll_$m.json" --atol 1e-4 --rtol 1e-4 || fail=1
  printf '%-10s tinyllm/numpy:     ' "$m"; python3 tools/compare_logits.py "$OUT/rs_$m.json" "$OUT/np_$m.json" --atol 1e-4 --rtol 1e-4 || fail=1
done

echo "== tokenizer"
python3 tools/compare_tokenizer.py "$OUT/fixtures/tiny_f32.gguf" ./target/release/tinyllm \
    "$LLAMACPP_DIR/build/bin/llama-tokenize" --bpe-suite || fail=1
exit $fail
