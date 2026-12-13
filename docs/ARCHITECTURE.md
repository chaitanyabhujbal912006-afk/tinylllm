# Architecture

## Data flow

```mermaid
flowchart LR
  F[model.gguf] -->|mmap| G[gguf.rs<br/>header + tensor table]
  G --> M[model.rs<br/>Config + weight views]
  G --> T[tokenizer.rs<br/>SPM vocab]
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
| `quant` | f16 conversion, Q8_0/Q4_0 layouts, activation quantization, dot kernels | scalar reference + AVX2/FMA/F16C kernels chosen at runtime; 4-row kernels |
| `ops` | `matvec`, `matmat`, RMSNorm, softmax, SiLU, RoPE | rayon over output rows |
| `model` | `Config`, weight binding + shape validation, `Session` (forward, prefill) | `llama` + `qwen2`; dense only |
| `tokenizer` | SentencePiece-style encode/decode, special tokens, byte fallback | mirrors llama.cpp's SPM algorithm incl. space-prefix rules |
| `sampler` | repetition penalty, temperature, top-k, top-p, greedy | xorshift64* PRNG, seedable |
| `generate` | generation loop, stats, cancellation | streams text through `Utf8Stream` |
| `server` | HTTP/1.1 + SSE, OpenAI-style `/v1/completions` | `std::net`, bounded everything |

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
* Weights stay quantized in the mmap. Each activation vector is quantized to Q8_0 once and the dot
  product is an **integer** dot per block, scaled by `d_w × d_x` — the same arithmetic as ggml, which
  is why results match llama.cpp to ~1e-7.
* AVX2 kernel trick: `maddubs` needs unsigned × signed, so use `|w|` and `x·sign(w)`; no i16
  saturation is possible because |w| ≤ 128 and |x| ≤ 127 (covered by a test at the extremes).

## Performance design

* **Decode** is memory-bound: stream every weight once per token. The 4-row kernels interleave four
  independent weight streams (more outstanding loads) and share the activation loads.
* **Prefill** uses `matmat`: each weight row is computed against all prompt tokens in a batch while
  it is hot in L1, and only the last token's logits are produced.
* **Parallelism:** rayon splits output rows (decode) and (token, head) pairs (prefill attention).

## Safety notes

* `unsafe` appears in exactly two places: the `mmap` call and the AVX2 intrinsics module. Every
  intrinsic function asserts slice lengths before touching raw pointers and is only called after
  runtime feature detection.
* Model files are untrusted input: size limits on strings/arrays/counts, no allocation before
  validation, all tensor ranges checked against file length, shapes validated against the config.
  Tests truncate the header at many lengths and randomly corrupt thousands of files.
* The server treats network input as hostile (see README) and never touches the filesystem.
