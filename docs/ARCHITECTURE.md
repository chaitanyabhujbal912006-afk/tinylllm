# Architecture

## Data flow

```mermaid
flowchart LR
  F[model.gguf] -->|mmap| G[gguf.rs<br/>header + tensor table]
  G --> M[model.rs<br/>Config + weight views]
  G --> T[tokenizer.rs<br/>SPM + GPT-2 BPE]
  P[prompt text] --> T --> IDS[token ids]
  IDS --> S[Session<br/>KV cache + scratch]
  M --> S
  S -->|logits| SM[sampler.rs]
  SM -->|token| T2[tokenizer decode<br/>+ Utf8Stream]
  T2 --> OUT[text chunks]
  SM -->|token| S
```

`generate.rs` owns the loop: encode prompt → `Session::prefill` (batched) → repeat
{ sample → decode → `Session::forward` }. `server.rs` and `main.rs` are thin front ends over it.

## Modules

| module | responsibility | notes |
|---|---|---|
| `gguf` | parse header, metadata, tensor table; mmap tensor bytes | all lengths capped and bounds-checked; unsupported tensor types are listed by `info` but refused by the loader |
| `quant` | f16 conversion, `Q8_0`/`Q4_0` & K-quants (`Q2_K`–`Q6_K`, `Q8_K`), repacked tiles, SIMD dot kernels | scalar fallback + AVX2/FMA/F16C, VEX AVX-VNNI (`Q4_0` decode), gated AVX-512 VNNI, ARM NEON (`+dotprod`), 4-row & 2x4 tiled kernels |
| `ops` | `matvec`/`matvec_packed`, `matmat`/`matmat_packed`, RMSNorm, softmax, SiLU, RoPE | `Act` holds `Q8_0` and/or `Q8_K` quantized activations; adaptive Rayon row chunks; optional 4-row interleaved weight repacking |
| `model` | `Config`, weight binding + shape validation, `Session` (`forward`, `prefill`, `prefill_all_logits`, `truncate`) | `llama` + `qwen2`; F32 or `--kv-f16` KV cache; blocked 64-key online attention |
| `tokenizer` | SentencePiece + GPT-2 byte-level BPE encode/decode, special tokens, streaming UTF-8 | mirrors `llama-vocab.cpp` SPM and `unicode.cpp` pre-tokenizers (`llama-bpe`, `qwen2`, `gpt-2`, `default`) |
| `chat` | GGUF chat-template detection, rendering, history trimming, injection-safe encoding | ChatML, Llama-3, Zephyr/TinyLlama, Llama-2, Mistral, Gemma, Phi-3/4 via `encode_fragments` |
| `sampler` | repetition penalty, temperature, top-k, top-p, greedy | xorshift64* PRNG, seedable |
| `generate` | generation loop, stats, cancellation, speculative decoding | streams text through `Utf8Stream`, optional EOG stop IDs, `--speculative` prompt-lookup and `--draft-model` verification |
| `server` | HTTP/1.1 + SSE, OpenAI-style `/v1/completions` & `/v1/chat/completions` | `std::net`, bounded headers/body/deadlines/SSE writes, 503 graceful close |
| `mcp` | stateless MCP `2026-07-28` server (feature `mcp`) | stdio NDJSON + Streamable HTTP (`/mcp`), Host/Origin checks, `complete`/`tokenize`/`detokenize`/`model_info` |

## The forward pass (one token, one layer)

```
xn  = rmsnorm(x, attn_norm)
q,k,v = Wq·xn (+bq), Wk·xn (+bk), Wv·xn (+bv)       # xn quantized to Q8_0 once, shared
q,k = rope(q,k, pos)                                  # llama: pairs (2i,2i+1); qwen2: (i, i+n/2)
cache[layer][pos] = (k, v)
for each head h:   p = softmax(q_h · K[0..=pos] / √d);  out_h = Σ p_t V_t     # GQA: kv head = h / group
x += Wo · out
xn  = rmsnorm(x, ffn_norm)
x  += Wdown · (silu(Wgate·xn) ⊙ (Wup·xn))
```
After the last layer: `rmsnorm(output_norm)` → `output.weight` (or tied `token_embd.weight`) → logits.

## Quantization

* `Q8_0`: 34-byte block = f16 scale + 32 × i8. `Q4_0`: 18-byte block = f16 scale + 16 nibble bytes
  (element j = low nibble of byte j, element j+16 = high nibble; value = scale × (nibble − 8)).
* Weights stay quantized in the mmap. Each activation vector is quantized once per required format
  (`Q8_0` for `Q8_0`/`Q4_0` weights, `Q8_K` for K-quants) and the dot product is an **integer** dot
  per block, scaled by `d_w × d_x` — the same arithmetic as ggml, which is why results match llama.cpp
  to ~1e-7..5e-6.
* **K-quants (`QK_K = 256` elements per super-block, row length multiple of 256):**
  * `Q2_K` (84 B): 16 B nibble-packed 4-bit scale/min pairs | 64 B packed 2-bit quants | `f16 d` | `f16 dmin`.
  * `Q3_K` (110 B): 32 B high-bit mask | 64 B low 2-bit quants | 12 B packed 6-bit scales | `f16 d`.
  * `Q4_K` (144 B): `f16 d` | `f16 dmin` | 12 B packed 6-bit scales/mins | 128 B nibble-packed 4-bit quants.
  * `Q5_K` (176 B): `f16 d` | `f16 dmin` | 12 B packed 6-bit scales/mins | 32 B high-bit mask | 128 B low 4-bit quants.
  * `Q6_K` (210 B): 128 B low 4-bit quants | 64 B high 2-bit quants | 16 B signed `i8` scales | `f16 d`.
  * `Q8_K` (292 B, activation format): `f32 d` (`-max / 127`) | 256 × `i8` quants | 16 × `i16` 16-element partial sums (`bsums`) used to fold K-quant `dmin` / `-32` offsets directly.
* AVX2 kernel trick: `maddubs` needs unsigned × signed, so use `|w|` and `x·sign(w)`; no i16
  saturation is possible because |w| ≤ 128 and |x| ≤ 127 (covered by a test at the extremes).

## Performance design

* **Decode** is memory-bound: stream every weight once per token. The 4-row kernels interleave four
  independent weight streams (more outstanding loads) and share the activation loads.
* **Prefill** uses `matmat`: each weight row is computed against all prompt tokens in a batch while
  it is hot in L1, and only the last token's logits are produced.
* **Parallelism:** rayon splits output rows (decode) and (token, head) pairs (prefill attention).

## Safety notes

* `#![forbid(unsafe_code)]` is enforced on every module outside `gguf` (`mmap`) and `quant` (SIMD intrinsics) — see [SECURITY_MODEL.md](SECURITY_MODEL.md). Every intrinsic function asserts slice lengths before touching raw pointers and is only called after runtime feature detection.
* Model files are untrusted input: size limits on strings/arrays/counts, no allocation before
  validation, all tensor ranges checked against file length, shapes validated against the config.
  Tests truncate the header at many lengths and randomly corrupt thousands of files.
* The server treats network input as hostile (see README) and never touches the filesystem.
