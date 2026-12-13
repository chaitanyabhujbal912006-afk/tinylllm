# AGENT_PROMPTS.md

Copy-paste prompts for AI coding agents (Claude Code, Sonnet, etc.) that continue `tinyllm` from the
current state. **Run them in order**; each one starts from a green `main` and must leave it green.
Every prompt is self-contained: paste the **Shared context** block first, then one prompt.

Suggested workflow per prompt: new git branch → run the prompt → review the diff and the agent's
final report → merge only if `cargo fmt --check && cargo clippy --all-targets -- -D warnings &&
cargo test --release` is green and the prompt's acceptance criteria are demonstrably met.

---

## Shared context (paste this at the top of every prompt)

```text
You are working on `tinyllm`, a from-scratch LLM inference engine in Rust (repo root = current
directory). Read README.md, docs/ARCHITECTURE.md, docs/VERIFICATION.md and docs/BENCHMARKS.md first.

STATE OF THE PROJECT
- Implemented: GGUF v2/v3 parser (mmap, hardened), SentencePiece ("llama") tokenizer, LLaMA and Qwen2
  forward pass (RMSNorm, RoPE adjacent-pair and split-half, GQA, SwiGLU, KV cache, batched prefill),
  F32/F16/Q4_0/Q8_0 weights with Q8_0 activations (scalar + AVX2/FMA/F16C kernels, 4-row kernels),
  sampler, generation loop, std::net OpenAI-compatible /v1/completions server, CLI.
- Verified ONLY on generated random-weight models (tools/make_tiny_models.py) against a NumPy
  reference and real llama.cpp. 63 tests pass. NO real pretrained checkpoint has been run yet.
- Not implemented: K-quants, BPE/GPT-2 tokenizers, chat templates, NEON kernels, MoE, GPU.

COMMANDS (must all be green before you finish any task)
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test --release
  tools/verify_against_llamacpp.sh      # needs LLAMACPP_DIR (see below); logits + tokenizer vs llama.cpp

GROUND-TRUTH TOOLING
- tools/reference_forward.py (NumPy reference), tools/compare_logits.py, tools/compare_tokenizer.py,
  tools/llamacpp_logits.cpp (dumps llama.cpp logits), tools/make_tiny_models.py (official gguf writer).
- Python deps: `pip install numpy gguf`. Rust >= 1.75.
- llama.cpp: `git clone --depth 1 https://github.com/ggml-org/llama.cpp`, then
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON \
      -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_OPENMP=OFF
    ninja -C build llama-tokenize llama-bench llama-quantize llama-completion
  Target names and the C API change between llama.cpp versions: run `ninja -C build -t targets all`
  and read include/llama.h; adapt tools/llamacpp_logits.cpp if it no longer compiles. Export
  LLAMACPP_DIR=<checkout>.

RULES (non-negotiable)
1. Never weaken, delete, or loosen an existing test or tolerance to make something pass. If a test is
   genuinely wrong, explain why in the commit message and the final report.
2. Never guess external APIs, file formats, or numbers. Read the installed crate docs / llama.cpp source /
   gguf-py source, and verify by running code. When this prompt's facts conflict with reality, reality
   wins; record the discrepancy in docs/DECISIONS.md (create it if missing).
3. Every new numerical path needs a test against an independent reference (NumPy/gguf-py or llama.cpp).
   "It runs and the text looks plausible" is not verification.
4. Keep `unsafe` minimal; each unsafe block needs a `// SAFETY:` comment and a length/feature check.
   Treat model files and network input as hostile: no unchecked arithmetic on file-supplied sizes.
5. Do not add dependencies without a reason written in docs/DECISIONS.md. Prefer std.
6. Do not claim results you did not measure. Put real numbers (with hardware, command, date) in docs.
7. Commit in small logical steps with clear messages. Update README/docs for every user-visible change.
8. Do not download or commit model weights into the repo. Check each model's license before use.
9. If you are blocked by something only a human can do (credentials, GPU, hardware), write it to
   docs/TODO_HUMAN.md with exact steps and continue with what you can.
10. Finish with a report: what changed, evidence (command + output) for each acceptance criterion,
    deviations, known gaps.
```

---

## P1 — Validate on real checkpoints (do this first)

```text
GOAL
Prove tinyllm works on a real pretrained model, not just random weights, and fix whatever breaks.

TASKS
1. Obtain a real llama-architecture, SentencePiece-vocab model <= 2 GB in Q8_0, Q4_0 or F16 GGUF.
   Preferred: TinyLlama-1.1B-Chat-v1.0 (Apache-2.0). Search Hugging Face for GGUF builds
   (e.g. a "TinyLlama-1.1B-Chat-v1.0-GGUF" repo with Q8_0/Q4_0 files). If only K-quant or F16 files
   exist, convert/quantize with llama.cpp: `llama-quantize in-f16.gguf out-q8_0.gguf Q8_0` (and Q4_0).
   Put files under ./models/ (git-ignored).
2. Build llama.cpp (see Shared context) and run tools/verify_against_llamacpp.sh to confirm the harness works.
3. Real-model logits check: extend tools/ so that, for the real model and >= 5 diverse prompts
   (English, code, non-ASCII, a 300-token prompt, a prompt with special tokens), you tokenize with
   llama-tokenize, then compare tinyllm vs llama.cpp logits at every position
   (tools/llamacpp_logits.cpp + tools/compare_logits.py). Target: max abs error <= 1e-3 for Q8_0/Q4_0
   (investigate anything larger; do not just raise the tolerance).
4. Greedy equality: write tools/llamacpp_greedy.cpp (or reuse llama-completion with temperature 0) and show
   that for >= 5 prompts the first 64 greedy token IDs are identical between tinyllm and llama.cpp.
   Investigate and explain any divergence (a one-ulp tie-break is acceptable only if you show the
   top-2 logits are within float noise at that position).
5. Sanity: `tinyllm gen` must produce coherent English for "The capital of France is" and a short story
   prompt at temperature 0.7. Include the transcript in docs/VERIFICATION.md.
6. Add tests/real_model.rs, gated by env var TINYLLM_TEST_MODEL (skip with a clear message when unset),
   which checks: model loads, tokenizer round-trips 20 strings, logits for a fixed prompt match a committed
   small JSON of expected top-10 (id, logit) pairs from llama.cpp within tolerance, greedy generation of 16
   tokens equals the committed ids.
7. If the model has a context window > 2048 or uses RoPE scaling, test a prompt that crosses 2k tokens.
8. Fix every bug the above reveals (likely suspects: tokenizer edge cases, RoPE/rope_freqs handling,
   Q4_0/Q8_0 alignment, tied embeddings, metadata defaults). Each fix gets a regression test that does
   not need the real model (a synthetic fixture that reproduces the bug).
9. Update docs/VERIFICATION.md (real-model section with exact model name, file hash, commands, numbers)
   and README status banner.

ACCEPTANCE
- Evidence of items 3, 4, 5 in the final report; tests green; docs updated; no weakened tolerances.
```

---

## P2 — K-quants (Q4_K, Q5_K, Q6_K, Q2_K, Q3_K)

```text
GOAL
Run the most common downloadable GGUF files (Q4_K_M / Q5_K_M / Q6_K / Q3_K / Q2_K, which mix several K-types
per file) and match llama.cpp's numbers.

BACKGROUND (verify against llama.cpp ggml/src/ggml-quants.c and gguf-py/gguf/quants.py before relying on it)
- K-quants use 256-element super-blocks (row length must be a multiple of 256). Block sizes in bytes:
  Q2_K 84, Q3_K 110, Q4_K 144, Q5_K 176, Q6_K 210. Their activation type is Q8_K (f32 scale, 256 x i8,
  16 x i16 partial sums), NOT Q8_0.
- A "Q4_K_M" file mixes Q4_K and Q6_K tensors, so each matrix must carry its own type.

TASKS
1. Extend GgmlType (src/gguf.rs) with the K-quant types (ids: Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
   Q8_K=15 is activation-only), block_elems=256, correct block_bytes, and row-size validation.
2. Implement dequantize_row for each type; test against gguf.quants.dequantize on random blocks produced
   with gguf.quants.quantize (add a Python helper that writes test vectors to tests/fixtures/*.bin or json).
3. Implement Q8_K activation quantization exactly like ggml (check rounding: nearest_int, scale sign
   conventions, bsums), with tests against a Python port.
4. Implement scalar dot kernels (vec_dot) for each K-type x Q8_K, then AVX2 kernels. Every SIMD kernel
   is tested against the scalar kernel on random and adversarial data (all-max, all-min, zeros).
5. Make Act (src/ops.rs) hold whichever quantized activation forms the model needs (Q8_0 and/or Q8_K),
   quantized once per activation and shared across matrices. Update matvec/matmat dispatch.
6. Extend tools/make_tiny_models.py with variants using K-quants. The tiny models need row lengths that
   are multiples of 256: add a second tiny config (dim 256, ffn 512, 2 layers) rather than changing the
   existing fixtures. Generate expected logits with the NumPy reference (extend reference_forward.py to
   simulate Q8_K activation quantization) and compare against llama.cpp via the existing harness.
   Target: <= 1e-3 max abs logit error vs llama.cpp.
7. If a real Q4_K_M model is available (see P1), run the P1 checks on it too.
8. Update README (supported types), docs/ARCHITECTURE.md (K-quant layouts), docs/VERIFICATION.md.

ACCEPTANCE
- All new kernels covered by scalar-vs-SIMD and reference tests; tiny K-quant models match llama.cpp; the
  real-model P1 checks pass on a Q4_K_M file if available; benchmark numbers recorded in docs/BENCHMARKS.md.
```

---

## P3 — BPE tokenizer, chat templates, `/v1/chat/completions`

```text
GOAL
Support Llama-3 / Qwen2 / Mistral-v0.3-style vocabularies and chat models.

BACKGROUND (verify in llama.cpp src/llama-vocab.cpp)
- GGUF key tokenizer.ggml.model = "gpt2" means byte-level BPE: tokens use the GPT-2 byte<->unicode mapping,
  merges come from tokenizer.ggml.merges (array of "a b" strings, earlier = higher priority), and
  tokenizer.ggml.pre selects a pre-tokenizer regex ("llama-bpe", "qwen2", "default", ...). The regexes
  need look-ahead, so the `regex` crate is not enough (evaluate `fancy-regex`, or hand-write the splitter).
- tokenizer.chat_template holds a Jinja template string.

TASKS
1. Implement the "gpt2" tokenizer model: byte-to-unicode table, pre-tokenization per tokenizer.ggml.pre
   (at least llama-bpe, qwen2, default), BPE merge loop (priority-based, O(n log n) for long inputs),
   special/added tokens, decode (including partial UTF-8 across tokens via Utf8Stream), BOS/EOS flags.
   Keep the existing SPM path unchanged; pick the implementation from tokenizer.ggml.model.
2. Compare against llama-tokenize on a >= 100-string corpus (multilingual text, code, emoji, long runs of
   spaces/newlines, digits, special tokens in text, empty string). Extend tools/compare_tokenizer.py and
   add the corpus under tests/fixtures. 100 % identical ids required; explain any exception.
   Add a tiny synthetic BPE fixture (generated by an extended tools/make_tiny_models.py) so tests do not need
   a real model, plus a real-model test gated by TINYLLM_TEST_MODEL.
3. Chat templates: implement rendering of tokenizer.chat_template for messages [{role, content}]. Choose one
   and justify in docs/DECISIONS.md: (a) a minimal Jinja subset interpreter, (b) the `minijinja` crate, or
   (c) recognizing the well-known templates (ChatML, Llama-2/3, Mistral) like llama.cpp's
   llama_chat_apply_template. Verify output against llama.cpp's `llama-chat-template`/server rendering
   (or the Hugging Face `jinja2` render in Python) for >= 3 template families.
4. SECURITY: user-supplied message text must be tokenized with parse_special = false so users cannot inject
   control tokens such as <|im_start|>; only template-inserted special tokens are parsed. Test this.
5. Add POST /v1/chat/completions to src/server.rs: messages, max_tokens, temperature, top_p, top_k, seed,
   stop, stream (SSE with delta chunks and role in the first chunk), finish_reason, usage. Reuse the existing
   limits (body size, deadlines, max_tokens cap). Validate roles/content lengths; reject > N messages.
   Add integration tests mirroring tests/server.rs, including the injection test from item 4.
6. Add `tinyllm chat <model>` interactive CLI (keeps history, respects the context window by dropping the
   oldest turns, handles Ctrl-D).
7. Docs: README usage, supported tokenizers, known template limitations.

ACCEPTANCE
- Token ids identical to llama.cpp on the corpus; chat rendering matches reference for 3 template families;
  injection test passes; server tests green.
```

---

## P4 — Performance (target >= 90 % of llama.cpp)

```text
GOAL
Close the remaining gap to llama.cpp and make the numbers trustworthy.

CURRENT STATE (docs/BENCHMARKS.md): single core, 125M-param synthetic model, tinyllm/llama.cpp =
Q8_0 prefill 0.64, decode 0.81; Q4_0 prefill 0.44, decode 0.86.

RULES SPECIFIC TO THIS PROMPT
- Measure before and after every change with the commands in docs/BENCHMARKS.md; keep a table of the
  progression (like docs/BENCHMARKS.md "How we got here"). Revert changes that do not help.
- Every optimization must keep tests/reference.rs and tests/*.rs green with unchanged tolerances.
- Use `perf` / `cargo flamegraph` / `valgrind --tool=callgrind` if available to find real bottlenecks.

TASKS
1. Prefill: implement tiled GEMM for quantized weights. Idea (verify against ggml's repacked formats):
   repack weights at load time into interleaved 4- or 8-row tiles so one pass over activations feeds
   several rows, process 4+ tokens per tile with register blocking. Keep an unrepacked fallback path.
   Repacked weights live in memory, so also report RSS vs mmap trade-off.
2. Decode: prefetching (`_mm_prefetch`), multi-row kernels for F16/F32 weights, fused ops where it removes
   passes over memory (e.g. fuse rmsnorm + quantize; fuse SwiGLU + quantize).
3. AVX-512 / VNNI (`avx512vnni`, `avxvnni`) kernels behind runtime detection if the hardware is available;
   otherwise write them and mark untested in docs/TODO_HUMAN.md (do not ship untested SIMD as "verified").
4. ARM: NEON kernels using the dot-product instructions (`vdotq_s32`). Check which of these intrinsics and
   target features are stable in the installed Rust version. Test on aarch64 (GitHub Actions macos-14 runner or
   qemu-aarch64); add the CI job. Scalar-vs-NEON parity tests mirror the AVX2 ones.
5. Attention: f16 KV cache option (--kv-f16) with tests of accuracy impact; blocked/online-softmax attention
   to avoid materializing long score vectors; verify long-context (>= 4k) throughput and memory.
6. Threading: study scaling with 1/2/4/8 threads on the available machine; fix false sharing / task
   granularity problems; document the curve versus llama.cpp's.
7. Re-run the full benchmark against llama.cpp built the same way, plus at least one REAL model (P1).
   Record hardware (CPU model, cores, RAM), exact commands, and date in docs/BENCHMARKS.md. If tinyllm is
   slower than 90 % somewhere, say so and show the profile.

ACCEPTANCE
- Benchmark tables updated with before/after; no test tolerances changed; new kernels have parity tests;
  unverifiable hardware paths are labeled as such.
```

---

## P5 — MCP server for the local model

```text
GOAL
Expose tinyllm as a Model Context Protocol server so any MCP client (Claude Desktop, Claude Code, IDEs)
can use the local model as a tool, built against MCP spec revision 2026-07-28 (stateless: no initialize
handshake, no Mcp-Session-Id, per-request protocol version/capabilities in _meta, Mcp-Method/Mcp-Name
HTTP headers). VERIFY all of this against the published spec and the SDK you choose.

TASKS
1. Research and record in docs/DECISIONS.md: the official Rust SDK (`rmcp`; check crates.io for the
   current major version and that it supports 2026-07-28 and stateless Streamable HTTP) vs a hand-rolled
   JSON-RPC layer. Do not guess APIs: read the installed crate's docs and examples.
2. Add `tinyllm mcp <model.gguf>` with stdio transport (default) and `--http ADDR` Streamable HTTP with
   bearer-token auth (token from env, >= 32 chars; refuse non-loopback bind without it; Host/Origin checks
   against DNS rebinding). Put the MCP code behind a cargo feature `mcp` so the default build stays tiny.
3. Tools (all with JSON Schemas, strict input validation, tool annotations: readOnlyHint=true,
   openWorldHint=false, idempotentHint appropriately):
   - complete(prompt, max_tokens<=cap, temperature, top_p, top_k, seed, stop[])  -> text + usage + finish_reason
   - tokenize(text, add_bos) -> ids ; detokenize(ids) -> text
   - model_info() -> architecture, params, context length, quantization, vocab size, kernels
   Generation is serialized by a lock with a queue limit; return a clear tool error when busy.
4. Safety: the server never reads/writes the filesystem or the network on behalf of a client; model path
   is fixed at startup; hard caps on prompt length, max_tokens, stop strings; per-call timeout with
   cooperative cancellation (use the generate() callback); audit log lines to stderr without prompt text.
5. Statelessness: no per-client state; two server instances behind a load balancer must be
   interchangeable (add a test that starts two instances and alternates requests).
6. Tests: use the SDK's client (or raw HTTP with the 2026-07-28 headers) to list tools, call each tool,
   and verify error cases (oversized input, unknown tool, bad auth). Test with the MCP Inspector manually
   and note the result in docs/MCP.md.
7. Docs: docs/MCP.md with Claude Desktop / Claude Code config snippets (verify current syntax) and the
   threat model for exposing a local model.

ACCEPTANCE
- `cargo test --features mcp` green; default `cargo test` unaffected; docs/MCP.md written; spec version
  stated in README.
```

---

## P6 — Hardening and release engineering

```text
GOAL
Make the project safe to publish and easy to trust.

TASKS
1. Fuzzing with cargo-fuzz (libFuzzer): targets for gguf::parse_header, tokenizer encode/decode (random
   vocab + random text), sampler inputs, and the HTTP request parser (refactor read_request to be generic
   over `Read` so it can be fuzzed without sockets). Run each >= 10 minutes (longer if possible), fix every
   crash/hang/OOM, commit minimized regression inputs under fuzz/corpus and as unit tests. Record runtimes.
2. Server threat model in docs/SECURITY_MODEL.md: slow clients (the total request deadline now exists:
   verify it also bounds *writing* to a stalled reader of an SSE stream and add a write deadline if not),
   header count/line length limits, request pipelining, connection accounting, memory per request (KV cache
   per request!), prompt-length amplification, model-file TOCTOU (mmap + file truncation => SIGBUS: document
   and consider a read() fallback), and log injection. Add tests for each fixed item.
3. Add `#![forbid(unsafe_code)]` to every module except gguf (mmap) and quant (SIMD); run `cargo geiger` or
   grep to report the unsafe surface. Run miri on the pure-Rust modules (tokenizer, sampler, ops scalar paths).
4. Supply chain: cargo-deny (licenses, bans, advisories) and cargo-audit in CI; pin GitHub Actions to full
   commit SHAs (look them up; do not invent); minimal permissions; Dependabot config.
5. Release pipeline (.github/workflows/release.yml) on tags: build and test on linux x86_64/aarch64,
   macOS arm64, windows x86_64; attach binaries + SHA256SUMS; build provenance attestation; `cargo publish
   --dry-run` check. Do NOT publish; write the manual steps (crates.io token, tag) to docs/TODO_HUMAN.md.
6. SECURITY.md (reporting process placeholder -> TODO_HUMAN), CHANGELOG.md (Keep a Changelog), CONTRIBUTING.md,
   issue templates.
7. Windows/macOS correctness: run the full test suite on both via CI and fix portability bugs (path
   handling, mmap behaviour, line endings in tests).

ACCEPTANCE
- Fuzz logs with run durations and zero open findings; CI green on all OSes; documented unsafe surface.
```

---

## P7 — Showcase: article, charts, demo

```text
GOAL
Turn the verified work into something a reader or interviewer can absorb in 10 minutes. Requires P1 (real
model) and ideally P4 (performance) results; use only numbers that exist in docs/.

TASKS
1. docs/blog/how-tinyllm-works.md (1 500-2 500 words): the journey from a GGUF file to a token, with Mermaid
   diagrams, short code excerpts from the repo, and a section "How I know it's correct" (the three-way
   verification). Include the performance story honestly (kernel micro-benchmark finding, 4-row kernels,
   batched prefill) with the real tables.
2. scripts/plot_benchmarks.py producing docs/img/*.svg charts (matplotlib or plain SVG) from a CSV generated
   by `tinyllm bench --json`; no hard-coded numbers in the plotting script.
3. A demo script (docs/demo.md + scripts/demo.sh) that runs: info, tokenize, greedy generate with --stats,
   server + curl streaming, and the verification script. Provide an asciinema cast recipe; do not fake output.
4. README polish: badges (CI), a 30-second quickstart, the benchmark chart, an honest comparison table with
   llama.cpp (what tinyllm does NOT do), and a "What I learned" section.
5. Check every claim in README/blog against docs/VERIFICATION.md and docs/BENCHMARKS.md; delete or soften
   anything unsupported.

ACCEPTANCE
- Reader can reproduce every number from the commands shown; no unsupported claims.
```

---

## P8 (stretch) — pick ONE

```text
Choose one, state the choice and why in docs/DECISIONS.md, and complete it to the same standard as above.

A) Speculative / prompt-lookup decoding. Implement prompt-lookup decoding (n-gram match from the prompt as
   draft tokens, verify the draft with one batched forward pass using the prefill path). Greedy output must be
   IDENTICAL to non-speculative greedy output (test on every fixture + real model); report speedup on
   summarization-style and code-edit prompts. Then, if time permits, add a small-draft-model variant.

B) wgpu compute backend for decode: WGSL kernels for Q8_0/Q4_0 matvec, RMSNorm, RoPE, attention; weights
   uploaded once; logits parity test against the CPU path (tolerance justified); benchmark on available GPU or
   software adapter; clear fallback to CPU. Put behind a cargo feature.

C) Q8 KV cache with per-block scales: memory/accuracy trade-off study (perplexity on a fixed text, logits
   error vs f32 cache), long-context throughput, and a flag to enable it.
```

---

## After each prompt

1. Read the agent's final report; re-run `cargo fmt --check && cargo clippy --all-targets -- -D warnings &&
   cargo test --release` yourself.
2. Spot-check one acceptance claim by running its command.
3. Skim the diff for weakened tests, new `unsafe`, new dependencies, and unverifiable claims in docs.
4. Merge, then start the next prompt from the updated `main`.
