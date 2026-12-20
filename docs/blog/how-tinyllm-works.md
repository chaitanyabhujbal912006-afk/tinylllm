# How `tinyllm` Works: Writing a Quantized LLM Inference Engine in Pure Rust

When people talk about running local LLMs, they almost always mean wrapping `llama.cpp`, PyTorch, or
`candle`. `tinyllm` was built to answer a simpler engineering question: **what does it actually take
to go from a raw `.gguf` file on disk to streaming tokens over an OpenAI-compatible HTTP API and
MCP endpoint with only three runtime crate dependencies (`memmap2`, `rayon`, `serde_json`)?**

No `ggml` C++ bindings, no ML framework, and `#![forbid(unsafe_code)]` across every module except
the GGUF mmap boundary (`src/gguf.rs`) and SIMD dot-product kernels (`src/quant.rs`).

## Architecture Overview

Every subsystem sits in a single small module you can read in an afternoon:

```mermaid
flowchart LR
    G["GGUF v2/v3 File (mmap)"] --> M["Model Loader (config + tensor slices)"]
    T["Text Prompt / Chat Messages"] --> C["Chat Template Engine (injection-safe)"]
    C --> TK["Tokenizer (SPM / BPE)"]
    TK --> TF["Transformer Forward + Prefill"]
    M --> TF
    TF --> Q["SIMD Kernels (AVX2 / AVX-VNNI / NEON / Scalar)"]
    TF --> KV["KV Cache (F32 or --kv-f16, online attention)"]
    TF --> S["Sampler (rep penalty / top-k / top-p / temp)"]
    S --> ST["UTF-8 Stream Decoder"]
    ST --> O["CLI / HTTP SSE (/v1/chat/completions) / MCP (2026-07-28)"]
```

A single `tinyllm` binary embeds inspection (`info`), greedy/sampled generation (`gen`, `chat`),
throughput benchmarking (`bench --json`), an OpenAI-compatible HTTP/SSE server (`serve`), and an
optional stateless MCP server (`mcp`, behind `--features mcp`).

## 1. Zero-Copy GGUF Parsing Without Trusting File Headers

GGUF files store architecture metadata alongside tensor descriptors and packed block weights. Even
when the host trusts the weights locally, a truncated or malformed file should return a clean error
rather than panicking or causing out-of-bounds memory access.

`src/gguf.rs` memory-maps the file read-only via `memmap2` and bounds-checks every metadata key,
string length, array nesting depth (capped at 16), tensor dimension, and alignment offset up front
during `parse_header`. That makes every subsequent tensor lookup (`tensor_bytes`) an O(1) checked
slice operation whose range `[offset, offset + byte_size)` is already guaranteed to stay within the
mapped file. To prevent silent misreads on unusual layouts, `#[forbid(unsafe_code)]` protects all
11 sibling modules while `gguf.rs` keeps its unsafe surface confined to the single `Mmap::map` call
with documented lifetime and external-modification invariants in [`docs/SECURITY_MODEL.md`](../SECURITY_MODEL.md).

## 2. Quantized Kernels and Why Integer Arithmetic Matters

Most weight memory in local models is stored in compact block formats rather than FP32 floats:

- **Legacy blocks (32 weights):** `Q8_0` (1 FP16 scale + 32 signed bytes = 34 B) and `Q4_0` (1 FP16
  scale + 16 packed nibble bytes = 18 B).
- **K-quants (256 weights):** `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K`, which store hierarchical
  super-block scales and mins alongside packed 2–6 bit quants and multiply against quantized `Q8_K`
  activations.

During matrix-vector multiplication (`decode`) and matrix-matrix prefill (`matmat`), activations are
quantized on the fly (`f32 -> Q8_0` or `Q8_K`), so inner loops stay in 8-bit/16-bit integer SIMD
until scaling each block's accumulator back to `f32`:

```text
w (Q4_0 block: d_w, 16B nibbles) ─┐
                                  ├─▶ maddubs / dpbusd / vdotq_s32 ─▶ i32 sum * (d_w * d_x)
x (Q8_0 block: d_x, 32B i8)      ─┘
```

In `src/quant.rs`, `KernelSet` detects host ISA features once at runtime via
`is_x86_feature_detected!` / `is_aarch64_feature_detected!` and dispatches to:
1. **AVX2 + FMA + F16C** (with optional VEX **AVX-VNNI** `_mm256_dpbusd_avx_epi32` on `Q4_0`
   decode, plus gated AVX-512 VNNI behind `--cfg tinyllm_avx512` on Rust >= 1.89).
2. **ARM NEON** on `aarch64`, using `vdotq_s32` when `dotprod` is available (`macos-14` CI).
3. **Portable scalar Rust** everywhere else, matching the same block structure.

One subtle discovery during P4 optimization: in Rust's `stdarch`, `_mm256_dpbusd_epi32` lowers to an
EVEX AVX-512 VNNI instruction (raising `STATUS_ILLEGAL_INSTRUCTION` on consumer Intel CPUs without
AVX-512, such as the 13th Gen i7-13620H!), whereas VEX AVX-VNNI requires `_mm256_dpbusd_avx_epi32`.
Moreover, comparing exhaustive byte pairs showed AVX2 `_mm256_sign_epi8` wraps `-128 * -1` while
VNNI saturates/differs slightly — so keeping `Q8_0` and tiled prefill on `avx2` gave both faster
prefill on Raptor Lake *and* exact `llama.cpp` AVX2 tie parity, while `avxvnni` accelerated `Q4_0`
decode.

## 3. Correctness First: Three-Way Verification

Writing SIMD kernels by hand makes silent off-by-one bugs dangerously easy: a swapped nibble order
or wrong super-block scale index can still produce vaguely plausible English while subtly wrecking
logit calibration.

`tinyllm` avoids guesswork with **three-way verification** documented in [`docs/VERIFICATION.md`](../VERIFICATION.md):

1. **Official `gguf` fixtures (`tools/make_tiny_models.py`):** 10 synthetic models covering `F32`,
   `F16`, `Q8_0` (with tied embeddings), `Q4_0`, `Qwen2` (split-half NeoX RoPE + Q/K/V biases),
   and `Q2_K`–`Q6_K`, plus GPT-2/LLaMA-3/Qwen2 BPE tokenizers.
2. **Independent NumPy forward pass (`tools/reference_forward.py`):** mirrors ggml block layout and
   `Q8_0` activation rounding in pure Python/NumPy.
3. **Real `llama.cpp` C++ logits (`tools/llamacpp_logits.cpp`):** dumps full vocabulary logits at
   every prompt position.

Across all 10 synthetic variants, `tinyllm` agrees with `llama.cpp` to `2.3e-7–5.7e-6` max abs
logit error (100% top-1 token agreement, cosine similarity `1.00000000`), and matches
`llama-tokenize` on **1,590 / 1,590** corpus/mode pairs across SentencePiece and all four BPE
pre-tokenizers. On **TinyLlama-1.1B-Chat-v1.0 `Q8_0`**, tokenizer IDs match 100% on all 6
evaluation prompts, top-1 logits agree 97.9–100%, and greedy 64-token runs are identical where no
sub-`0.12` tie occurs.

## 4. What Profiling Actually Changed (P4 Performance Story)

Guesses about performance are almost always wrong; every speedup in [`docs/BENCHMARKS.md`](../BENCHMARKS.md)
came from measuring bottlenecks on Windows 11 (`Intel Core i7-13620H`, AVX2 / AVX-VNNI) against
`llama-bench`:

| Bottleneck Identified | Change Made | Measured Effect |
|---|---|---|
| Single-row matvec underutilized DRAM concurrency | 4-row weight kernels (`dot4`) + tiled `dot2x4` prefill | `125M Q4_K_M` jumped `73.1 / 42.5` -> `401.9 / 114.6 tok/s` (`1T`) |
| Strided weight reads across blocks on decode | Opt-in 4-row interleaved repacking (`--repack`) | `125M Q4_0` `+15.8% pp / +13.8% tg`; kept opt-in because doubling `TinyLlama Q8_0` (`1.09 GiB` + `1.02 GiB`) triggered paging (`73.9 -> 26.4 pp`) |
| Per-key `exp()` + scalar `f16` KV in long attention | Blocked 64-key online softmax + AVX2 `axpy_f16` | `pp4096 --kv-f16` jumped `72.3 / 55.0` -> **`279.6 / 97.5 tok/s`** (**`0.96x pp / 1.23x tg`** vs `llama.cpp`, `96 MiB` KV) |
| Rayon `ROWS_PER_TASK=16` thrashing hybrid P+E cores | Adaptive `task_rows` (~`rows / (threads * 4)`, clamped `[16, 128]`) | `TinyLlama Q4_0` 4-thread throughput doubled from `29.1 / 13.9` -> **`63.4 / 31.4 tok/s`** |

## 5. Injection-Safe Chat, Bounded HTTP Serving, and Stateless MCP

Real model inference is only half the application surface; tokenization and network I/O have their
own failure modes:

- **Prompt-injection defense (`src/chat.rs`, `src/tokenizer.rs`):** User and assistant message strings
  are encoded with `parse_special = false`, while template framing (`<|user|>`, `<|im_start|>`,
  `[INST]`) uses `parse_special = true`. A user typing literal control tokens cannot forge a system
  turn.
- **Bounded HTTP/SSE (`src/server.rs`):** Loops bind to loopback by default, reject non-loopback
  addresses without `--api-key` (constant-time `ct_eq`), cap header lines (`4 KiB`), header count
  (`64`), body size (`1 MiB`), request deadlines (`15 s`), and per-chunk SSE write deadlines, reject
  `Transfer-Encoding: chunked` and duplicate `Content-Length`, and return `503` via graceful close
  above the connection limit.
- **Stateless MCP (`src/mcp.rs`, `--features mcp`):** Implements MCP `2026-07-28` over stdio
  (line-delimited JSON-RPC) and Streamable HTTP (`/mcp`) with strict `Host` and `Origin` checks to
  block DNS-rebinding attacks, zero session tables, and bounded queue backpressure.

## Where `tinyllm` Stops (and What Comes Next)

Being honest about scope matters as much as benchmarks. Today, `tinyllm` focuses strictly on
CPU-portable `llama` and `qwen2` GGUF inference (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q2_K`–`Q6_K`). It
does **not** implement GPU backends (`CUDA`/`Vulkan`/`wgpu`), `IQ*` quants, `MoE`, or general Jinja2
execution. Where `llama.cpp` still leads in CPU prefill (`0.28–0.52x` on synthetic `pp64`), the gap
comes from wider `4x8` register tiles and persistent barrier synchronization rather than individual
instruction counts — cleanly scoped and easy to inspect in a single ~10.2k-line Rust codebase (`src/`).
