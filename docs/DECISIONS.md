# Decisions and discrepancies

Record of choices where reality differed from the plan, and where a
dependency or tooling choice needed justification (AGENT_PROMPTS.md rules 2 and 5).
Dates are the date the decision was recorded.

## 2026-12-15 — Windows verification harness (`tools/verify_against_llamacpp.ps1`)

Discrepancy: the canonical harness `tools/verify_against_llamacpp.sh` assumes a
POSIX shell, `g++`, `python3`, and `-Wl,-rpath` linking. On Windows 11 / MSVC
none of those hold, so the script cannot run as written.

Decision: keep the `.sh` harness as the canonical POSIX version and add a
Windows counterpart, `tools/verify_against_llamacpp.ps1`, that performs the
same three-way comparison (tinyllm vs NumPy reference vs llama.cpp, synthetic
fixtures f32/f16/q8_0/q4_0/qwen2_f32, plus the tokenizer comparison):

- builds `llamacpp_logits.exe` with MSVC `cl` via `vcvars64.bat`
  (`$env:VCVARS64` overrides the default VS2022 Community path),
- links the built `llama.lib` / `ggml*.lib` from `$env:LLAMACPP_DIR\build`,
- invokes the logits tool through `cmd /c "... 2>..."` instead of PowerShell
  stderr redirection, which hung/timed out when capturing the tool's stderr
  (native-command stderr redirection in Windows PowerShell 5.1), and
- writes JSON captures with `[IO.File]::WriteAllText` instead of `>` because
  PowerShell redirection produces UTF-16 output.

No new dependencies were added for this; it uses only cargo, Python
(NumPy + `gguf`), MSVC, and an already-built llama.cpp checkout.

Re-running this harness on 2026-12-15 (Windows 11, x86-64 AVX2) passes:
f32 max_abs 6.798e-06, f16 4.531e-06, q8_0 2.383e-07, q4_0 2.346e-07,
qwen2_f32 5.606e-06 vs llama.cpp at `--atol 1e-4 --rtol 1e-4`; tokenizer
54/54 identical. See `docs/VERIFICATION.md`.

## 2026-12-17 — K-quant fixture generation in `tools/make_tiny_models.py`

Discrepancy: `AGENT_PROMPTS.md` P2 assumes `tools/make_tiny_models.py` can
quantize K-quant fixtures via `gguf.quants.quantize`. Verifying against the
installed `gguf` Python package showed that `gguf.quants.quantize` raises
`NotImplementedError` for `Q2_K`–`Q6_K` (`quantize_blocks` is only implemented
for `BF16`, `MXFP4`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `TQ1_0`, `TQ2_0`),
whereas `gguf.quants.dequantize` supports `Q2_K`–`Q6_K`.

Decision: keep the CI `python-tools` job dependency-free (`numpy` + `gguf`
only, no `llama-quantize` binary required) by implementing deterministic NumPy
block packers for `Q2_K`–`Q6_K` in `tools/make_tiny_models.py` and writing the
256-dim fixtures (`tiny_q2_k.gguf`..`tiny_q6_k.gguf`) with `GGUFWriter`. Both
`gguf.quants.dequantize` (in `tools/reference_forward.py`) and `llama.cpp`
consume these fixtures directly.

## 2026-12-18 — BPE pre-tokenizers and chat templates without extra crates

Discrepancy: GGUF GPT-2 byte-level BPE pre-tokenization patterns (`llama3`,
`qwen2`, `gpt-2`, `default`) use regex features like negative lookahead
`\s+(?!\S)` and `\p{L}` / `\p{N}`, while `tokenizer.chat_template` stores HF
Jinja2 template strings. Adding `fancy-regex` and `minijinja` would introduce
external crates when P3 allows either embedded templates or llama.cpp-style
family detection and rule 5 prefers `std`.

Decision: implement both in pure `std`:
- `src/tokenizer.rs` implements the exact codepoint-based pre-tokenizers from
  `llama.cpp/src/unicode.cpp` (`pretokenize_llama3_or_qwen2`,
  `pretokenize_gpt2`, `pretokenize_default`) and compile-time `BYTE_TO_CHAR` /
  `CHAR_TO_BYTE` tables. Differential testing via `tools/compare_tokenizer.py
  --bpe-suite` verified 1590/1590 identical token ID sequences against
  `llama-tokenize.exe` across SPM and all four BPE `pre` modes.
- `src/chat.rs` implements `llama.cpp/src/llama-chat.cpp`-style template
  detection and rendering for ChatML, Llama-3, Zephyr / TinyLlama, Llama-2,
  Mistral (v1/v3/v7), Gemma, and Phi-3/4, verified against Python `jinja2`
  with HF flags (`trim_blocks=True, lstrip_blocks=True`). Template framing and
  message payloads stay separated via `Tokenizer::encode_fragments`
  (`allow_special = true` vs `false`) so literal special tokens in user text
  never emit control IDs.

Revisit trigger: if we need to support arbitrary custom GGUF `tokenizer.chat_template`
Jinja2 scripts (such as complex tool-calling or reasoning-tag logic not covered by
the built-in families), add `minijinja` behind clear `encode_fragments` isolation.

## 2026-12-20 — MCP server: pure-`std` JSON-RPC (`2026-07-28`) vs `rmcp`

Discrepancy / choice: P5 asks to compare the official Rust MCP SDK (`rmcp`) against
a hand-rolled JSON-RPC 2.0 layer targeting MCP specification `2026-07-28` (stateless
core: no `initialize` handshake, no `Mcp-Session-Id`, per-request `_meta`,
`server/discover`, and HTTP `Mcp-Method`/`Mcp-Name` routing headers). Checking
`crates.io` / `docs.rs` confirms `rmcp` is at `3.15.0` (supporting `2026-07-28` and
stateless Streamable HTTP), built on `tokio`, `axum`, `serde`, and `schemars`.

Decision: implement the MCP server in `src/mcp.rs` using `std` + the existing
`serde_json` dependency behind `[features] mcp = []`:

- **Zero new runtime crates / MSRV 1.75 preserved:** adding `rmcp` (`3.15`) pulls in
  `tokio`, `axum`, `hyper`, `tower`, and `schemars` (~150+ transitive crates), turns a
  pure synchronous `std::net::TcpListener` / `rayon` engine async, breaks offline /
  locked builds where `crates.io` TLS access is unavailable, and risks breaking CI's
  `rustc 1.75` MSRV check.
- **Exact `2026-07-28` surface control:** stateless MCP for 4 read-only inference tools
  requires ~500 lines (`server/discover`, `tools/list`, `tools/call`, `ping`, stdio
  NDJSON, and Streamable HTTP validating `Origin`/`Host`, >= 32-char bearer tokens,
  `Mcp-Protocol-Version`, `Mcp-Method`, `Mcp-Name`, and `_meta`), reusing our existing
  synchronous `Model`/`Session`/`Tokenizer` code directly.

Revisit trigger: if `tinyllm` later needs stateful server-initiated sampling,
elicitation (MRTR), or dynamic resources/subscriptions, switch `--features mcp` to
`rmcp` `3.15+`.

## P8 stretch feature: prompt-lookup speculative decoding (Option A)

Choice: **Option A (Prompt-lookup speculative decoding)** over Option B (`wgpu`) or Option C (`Q8` KV cache).

Why:
- **Exact lossless parity & zero new dependencies:** `wgpu` pulls ~100+ graphics/shader crates
  (unavailable offline in this build environment and inflating CI/MSRV complexity), whereas
  prompt-lookup decoding uses `Session::prefill_all_logits` (`m.mm` across the draft window in one
  weight read) + `Session::truncate` rollback with zero added dependencies or `unsafe`.
- **Natural complement to P4 batched prefill & `--kv-f16`:** Since P4 already delivers F16 KV
  (`0.96x pp / 1.23x tg` vs `llama.cpp` at 4k context) and fast tiled `mm` prefill (`2–5x` decode
  bandwidth on `Q4_0`/`Q8_0`), verifying `k` draft tokens in one `mm` pass turns memory-bound decode
  steps into higher-arithmetic-intensity batched passes on repetitive, summarization, and code-edit
  prompts while guaranteeing identical greedy output.
