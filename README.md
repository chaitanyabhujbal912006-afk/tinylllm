# tinyllm

A **from-scratch LLM inference engine in Rust**. No PyTorch, no `candle`, no `llama.cpp` bindings:
it memory-maps a GGUF model file and generates text with code in this repository.

```text
GGUF file ──mmap──▶ model (forward pass) ──▶ sampler ──▶ tokenizer ──▶ text
                      │  RMSNorm · RoPE · GQA attention · SwiGLU · KV cache
                      └─ quantized kernels: Q8_0 / Q4_0 / F16 / F32 (AVX2 + scalar)
```

* **Parser:** hardened GGUF v2/v3 reader (every length bounds-checked; fuzz-style tests).
* **Tokenizer:** SentencePiece-style (`llama`) with score-based merges and byte fallback.
* **Math:** hand-written RMSNorm, RoPE (adjacent-pair *and* split-half), grouped-query attention,
  SwiGLU, KV cache, batched prompt prefill.
* **Quantization:** `Q8_0` and `Q4_0` weights with `Q8_0` activations, AVX2 kernels with runtime
  detection and a portable scalar fallback.
* **Sampling:** greedy, temperature, top-k, top-p, repetition penalty, seeded and reproducible.
* **Serving:** dependency-light OpenAI-compatible HTTP server (`/v1/completions`, SSE streaming,
  API key, hard limits).
* **Architectures:** `llama` (LLaMA/Mistral-style) and `qwen2` (biases + NeoX-style RoPE).

> **Status: v0.1, verified on synthetic models, not yet on real checkpoints.**
> The engine's logits match llama.cpp to ~1e-7 (quantized) / ~5e-6 (float) on five generated
> models, and the tokenizer is identical to llama.cpp on 54/54 test strings
> (see [docs/VERIFICATION.md](docs/VERIFICATION.md)). The environment this was built in had no
> access to model hubs, so validation on a real pretrained model is the **first item** in
> [AGENT_PROMPTS.md](AGENT_PROMPTS.md). Most community GGUFs use K-quants (`Q4_K_M`, ...) which
> are **not supported yet**; use `Q8_0`/`Q4_0`/`F16` files (see below).

## Build

Requires Rust 1.75+.

```bash
cargo build --release
./target/release/tinyllm --help
```

## Get a model

tinyllm needs a GGUF file whose weights are `F32`, `F16`, `Q4_0` or `Q8_0`, architecture `llama` or
`qwen2`, and a SentencePiece (`tokenizer.ggml.model = "llama"`) vocabulary (e.g. TinyLlama,
Llama-2, Mistral-7B). If you only have a K-quant or F16 file, produce a supported one with
llama.cpp's quantizer:

```bash
llama-quantize model-f16.gguf model-q8_0.gguf Q8_0     # or Q4_0
```

Check the license of any model before using or redistributing it.

## Use

```bash
# Inspect a model
tinyllm info model-q8_0.gguf --tensors

# Generate (greedy: --temp 0). Stats go to stderr.
tinyllm gen model-q8_0.gguf -p "The capital of France is" -n 48 --temp 0 --stats

# Sample with a fixed seed
tinyllm gen model-q8_0.gguf -p "Once upon a time" -n 100 --temp 0.8 --top-p 0.95 --seed 7

# Token ids (compatible with llama.cpp's tokenizer for supported vocabularies)
tinyllm tokenize model-q8_0.gguf -p "hello world"

# Throughput
tinyllm bench model-q8_0.gguf --pp 128 --tg 64 --threads 4
```

### HTTP server

```bash
export TINYLLM_API_KEY=change-me          # required if you bind a non-loopback address
tinyllm serve model-q8_0.gguf --addr 127.0.0.1:8080

curl -s localhost:8080/v1/completions \
  -H "Authorization: Bearer $TINYLLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":32,"temperature":0}'

# Server-sent events:
curl -sN localhost:8080/v1/completions -H "Authorization: Bearer $TINYLLM_API_KEY" \
  -d '{"prompt":"Hello","max_tokens":32,"stream":true}'
```

Server safety defaults: binds to loopback, refuses non-loopback binds without an API key,
constant-time key comparison, 1 MiB body / 16 KiB header limits, 15 s total request deadline (slow-loris safe), capped
connections, `max_tokens` capped, generation serialized (the engine already uses all cores),
chunked request bodies rejected (no request-smuggling ambiguity). It is a small server for local
and trusted-network use, not an internet-facing gateway; put TLS and rate limiting in front of it.

### As a library

```rust
use tinyllm::{generate::{generate, GenOptions}, model::{Model, Session},
              sampler::{Sampler, SamplerParams}, tokenizer::Tokenizer};

let model = Model::open("model-q8_0.gguf")?;
let tok = Tokenizer::from_gguf(model.gguf())?;
let mut session = Session::new(&model, 2048)?;
let mut sampler = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
generate(&mut session, &tok, "The meaning of life is", &GenOptions::default(), &mut sampler,
         &mut |chunk| { print!("{chunk}"); true })?;
# Ok::<(), tinyllm::Error>(())
```

## How correct is it?

Three independent implementations are compared on identical weights and tokens:
**tinyllm**, a short **NumPy reference** (`tools/reference_forward.py`), and real **llama.cpp**
(`tools/llamacpp_logits.cpp`). Weights come from the official `gguf` Python writer.

| model variant | tinyllm vs llama.cpp (max abs logit error) | top-1 agreement |
|---|---|---|
| F32 | 4.5e-6 | 100 % |
| F16 | 5.7e-6 | 100 % |
| Q8_0 (tied embeddings) | 2.4e-7 | 100 % |
| Q4_0 (mixed with Q8_0 output) | 2.3e-7 | 100 % |
| Qwen2 (NeoX RoPE + biases) | 4.4e-6 | 100 % |

Reproduce with [`tools/verify_against_llamacpp.sh`](tools/verify_against_llamacpp.sh).

## Performance (honest numbers)

Measured on one CPU core (x86-64, AVX2) with a generated 125M-parameter model, against
`llama-bench` built from llama.cpp master on the same machine (AVX2 build, 1 thread, best of 5).
Details and caveats in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| | prefill (64 tok) | decode (64 tok) |
|---|---|---|
| Q8_0 tinyllm / llama.cpp | 274 / 429 tok/s (64 %) | 55 / 68 tok/s (81 %) |
| Q4_0 tinyllm / llama.cpp | 219 / 499 tok/s (44 %) | 103 / 119 tok/s (86 %) |

So: the same order of magnitude as llama.cpp, not faster. The remaining gap (mostly prefill) is
tiled GEMM kernels over repacked weights; it is item P4 in the agent prompts.

## Layout

```
src/gguf.rs        GGUF parser (mmap, bounds checks)         src/quant.rs   f16, Q8_0/Q4_0, kernels
src/tokenizer.rs   SPM tokenizer + streaming UTF-8 decode    src/ops.rs     matvec/matmat, norm, rope
src/model.rs       config, weights, forward + prefill        src/sampler.rs token sampling
src/generate.rs    generation loop                           src/server.rs  HTTP server
tools/             fixture generators, NumPy reference, llama.cpp comparison tools
tests/             63 tests incl. numerical reference, corruption fuzzing, HTTP end-to-end
docs/              architecture, verification log, benchmarks, roadmap
```

## Develop

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
cargo run --release --example kernel_bench       # kernel micro-benchmark
python tools/make_tiny_models.py tests/fixtures  # regenerate fixtures (pip install numpy gguf)
python tools/make_expected.py tests/fixtures     # regenerate expected logits from the NumPy reference
```

## Known limitations

* No K-quants (`Q4_K`, `Q6_K`, ...), no BF16, no MoE, no GPU.
* SentencePiece tokenizers only (no GPT-2/BPE, so Llama-3/Qwen vocabularies don't load yet).
* No chat-template handling or `/v1/chat/completions` yet.
* x86-64 AVX2 and a portable scalar path; no NEON kernels (the scalar path is used on ARM).
* The mmap'd model file must not be modified or truncated while running.

## License

MIT. See [LICENSE](LICENSE).
