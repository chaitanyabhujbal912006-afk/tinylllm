#!/usr/bin/env bash
set -euo pipefail

# End-to-end showcase demo for tinyllm: info, greedy generation, benchmark JSON, and HTTP server.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${TINYLLM_BIN:-}"
if [[ -z "$BIN" ]]; then
  if [[ -x "$ROOT/target/release/tinyllm.exe" ]]; then
    BIN="$ROOT/target/release/tinyllm.exe"
  elif [[ -x "$ROOT/target/release/tinyllm" ]]; then
    BIN="$ROOT/target/release/tinyllm"
  else
    cargo build --release --locked
    if [[ -x "$ROOT/target/release/tinyllm.exe" ]]; then
      BIN="$ROOT/target/release/tinyllm.exe"
    else
      BIN="$ROOT/target/release/tinyllm"
    fi
  fi
fi

TMP_DIR=""
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

MODEL="${1:-${TINYLLM_DEMO_MODEL:-}}"
if [[ -z "$MODEL" ]]; then
  if [[ -f "$ROOT/models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf" ]]; then
    MODEL="$ROOT/models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
  else
    TMP_DIR="$(mktemp -d)"
    PY="${PYTHON:-python3}"
    command -v "$PY" >/dev/null 2>&1 || PY=python
    "$PY" "$ROOT/tools/make_tiny_models.py" "$TMP_DIR" --only tiny_q8_0 >/dev/null 2>&1 \
      || "$PY" "$ROOT/tools/make_tiny_models.py" "$TMP_DIR" >/dev/null
    MODEL="$TMP_DIR/tiny_q8_0.gguf"
  fi
fi

echo "== tinyllm info =="
"$BIN" info "$MODEL" | head -n 20

echo ""
echo "== tinyllm gen (greedy) =="
"$BIN" gen "$MODEL" -p "The capital of France is" -n 24 --temp 0 --threads 4 --stats

echo ""
echo "== tinyllm bench (--kv-f16 --repack --json) =="
"$BIN" bench "$MODEL" --pp 32 --tg 16 --reps 2 --threads 4 --kv-f16 --repack --json

PORT="${TINYLLM_DEMO_PORT:-18089}"
ADDR="127.0.0.1:${PORT}"
echo ""
echo "== tinyllm serve (${ADDR}) =="
"$BIN" serve "$MODEL" --addr "$ADDR" --threads 4 --kv-f16 >/dev/null 2>&1 &
SERVER_PID="$!"

for _ in $(seq 1 50); do
  if curl --noproxy "*" -fsS "http://${ADDR}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done

echo "--- GET /health ---"
curl --noproxy "*" -fsS "http://${ADDR}/health"
echo ""
echo "--- POST /v1/chat/completions ---"
curl --noproxy "*" -fsS -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":24,"temperature":0}' \
  "http://${ADDR}/v1/chat/completions"
echo ""
