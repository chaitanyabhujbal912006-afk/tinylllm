# tinyllm

A **from-scratch LLM inference engine in Rust**. No PyTorch, no `candle`, no `llama.cpp` bindings:
it memory-maps a GGUF model file and generates text with code in this repository.

```text
GGUF file ──mmap──▶ model (forward pass) ──▶ sampler ──▶ tokenizer ──▶ text
                      │  RMSNorm · RoPE · GQA attention · SwiGLU · KV cache
                      └─ quantized kernels: Q8_0 / Q4_0 / Q2_K..Q6_K / F16 / F32 (AVX2 + scalar)
```

* **Parser:** hardened GGUF v2/v3 reader (every length bounds-checked; fuzz-style tests).
* **Tokenizer:** SentencePiece (`llama`) and GPT-2 byte-level BPE (`gpt2`, supporting `llama3`/`llama-bpe`, `qwen2`, `gpt-2`, and `default` pre-tokenizers).
* **Chat:** GGUF `tokenizer.chat_template` detection (`ChatML`, `Llama-3`, `Zephyr`/`TinyLlama`, `Llama-2`, `Mistral`, `Gemma`, `Phi-3/4`) with prompt-injection isolation (`parse_special = false` on message content).
* **Math:** hand-written RMSNorm, RoPE (adjacent-pair *and* split-half), grouped-query attention,
  SwiGLU, KV cache, batched prompt prefill.
* **Quantization:** `Q8_0`, `Q4_0`, and K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) with `Q8_0`
  and `Q8_K` activation quantization, AVX2 kernels with runtime detection and a portable scalar fallback.
* **Sampling:** greedy, temperature, top-k, top-p, repetition penalty, seeded and reproducible.
* **Serving:** dependency-light OpenAI-compatible HTTP server (`/v1/completions`, `/v1/chat/completions`,
  SSE streaming, API key, hard limits), plus an optional stateless **MCP server** (`tinyllm mcp`,
  spec revision `2026-07-28`, `--features mcp`).
* **Architectures:** `llama` (LLaMA/Mistral-style) and `qwen2` (biases + NeoX-style RoPE).

> **Status: v0.1, verified on 11 synthetic models (incl. K-quants `Q2_K`–`Q6_K` and GPT-2 BPE) + TinyLlama-1.1B-Chat-v1.0 (`Q8_0` & `Q4_0`/`Q6_K`).**
> The engine's logits match llama.cpp to ~2.3e-7–6.8e-6 on ten generated models (64-dim `F32`/`F16`/`Q8_0`/`Q4_0`/`Qwen2`
> and 256-dim `Q2_K`–`Q6_K`), and the tokenizer is identical to `llama-tokenize` on 1590/1590 cases
> across SPM and all four BPE pre-tokenizers (see [docs/VERIFICATION.md](docs/VERIFICATION.md)). Real-model verification on
> TinyLlama-1.1B-Chat-v1.0 (`Q8_0` and `Q4_0` with `Q6_K` `output.weight`) shows:
> tokenizer 100 % match on 6 prompts; top-1 logits 94–100 % agreement; greedy 64-token
> equality on 3/6 prompts (divergences are first-max ties within float noise).

## Build

Requires Rust 1.75+.

```bash
cargo build --release
./target/release/tinyllm --help
```

## Get a model

tinyllm needs a GGUF file whose weights are `F32`, `F16`, `Q4_0`, `Q8_0`, or K-quants
(`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), architecture `llama` or `qwen2`, and a SentencePiece (`llama`)
or GPT-2 byte-level BPE (`gpt2`: Llama-3, Qwen2, GPT-2, ...) vocabulary. If you have
an unsupported quant or F16 file, produce a supported one with llama.cpp's quantizer:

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

# Interactive chat (auto-detects GGUF chat template)
tinyllm chat model-q8_0.gguf --system "You are helpful." -n 256

# Token ids (compatible with llama.cpp's tokenizer for SPM & BPE vocabularies)
tinyllm tokenize model-q8_0.gguf -p "hello world"

# Throughput
tinyllm bench model-q8_0.gguf --pp 128 --tg 64 --threads 4 --repack
```

### MCP server (spec `2026-07-28`)

Build with `--features mcp` for stateless Model Context Protocol support over stdio or Streamable HTTP
(`complete`, `tokenize`, `detokenize`, `model_info`; see [docs/MCP.md](docs/MCP.md)):

```bash
cargo build --release --features mcp
tinyllm mcp model-q4_0.gguf                       # stdio (default)
tinyllm mcp model-q4_0.gguf --http 127.0.0.1:8090 # stateless Streamable HTTP (/mcp)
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

# OpenAI chat completions (streaming or non-streaming):
curl -s localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $TINYLLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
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

### Synthetic models (71 tests, exact input/output matching)

| model variant | tinyllm vs llama.cpp (max abs logit error) | top-1 agreement |
|---|---|---|
| F32 | 6.8e-6 | 100 % |
| F16 | 4.5e-6 | 100 % |
| Q8_0 (tied embeddings) | 2.4e-7 | 100 % |
| Q4_0 (mixed with Q8_0 output) | 2.3e-7 | 100 % |
| Qwen2 (NeoX RoPE + biases) | 5.6e-6 | 100 % |
| Q2_K / Q3_K / Q4_K / Q5_K / Q6_K (256-dim) | 2.9e-6–5.7e-6 | 100 % |

### Real pretrained model (TinyLlama-1.1B-Chat-v1.0 Q8_0, TheBloke, Apache-2.0)

| prompt | tokens | tokenizer match | top-1 agreement | max abs logit error | greedy 64 ids |
|---|---|---|---|---|---|
| English ("The capital of France is") | 6 | ✓ | 100 % | 1.98e-1 | diverges at idx 8 (tie) |
| Code (Python function) | 51 | ✓ | 100 % | 1.19 | **64/64 identical** |
| Non-ASCII (Japanese + accented) | 47 | ✓ | 97.9 % | 3.07e-1 | **64/64 identical** |
| Long (310 tokens) | 310 | ✓ | 99.7 % | 2.95e-1 | **64/64 identical** |
| Special tokens (chat template) | 27 | ✓ | 100 % | 4.71e-1 | diverges at idx 11 (tie) |
| Numbers / math | 47 | ✓ | 97.9 % | 3.21e-1 | diverges at idx 34 (tie) |

Divergences occur at tie-breaks where top-2 logits differ by <0.12 in both engines (within
float noise). The larger logit errors (0.2–1.2) are Q8_0 activation-quantization amplification
of sub-ulp float differences, not architectural bugs — F16-converted weights match to 8e-5.

Reproduce with:
```bash
# synthetic
tools/verify_against_llamacpp.ps1          # Windows (MSVC)
tools/verify_against_llamacpp.sh           # Linux/macOS (g++)
# real model (requires TINYLLM_TEST_MODEL env var)
python tools/verify_real_model.py --model models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf ...
```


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
src/gguf.rs        GGUF parser (mmap, bounds checks)         src/quant.rs   f16, Q8_0/Q4_0, K-quants, kernels
src/tokenizer.rs   SPM + GPT-2 BPE tokenizers, UTF-8 stream  src/ops.rs     matvec/matmat, norm, rope
src/chat.rs        chat templates + injection defense        src/model.rs   config, weights, forward + prefill
src/generate.rs    generation loop                           src/sampler.rs token sampling
src/server.rs      HTTP server (/completions, /chat/...)     src/mcp.rs     stateless MCP 2026-07-28 server (`mcp`)
src/main.rs        CLI (`gen`, `chat`, `serve`, `mcp`, ...)
tools/             fixture generators, NumPy reference, llama.cpp comparison tools
tests/             90+ tests + 3 gated real-model tests (numerical ref, BPE, HTTP, MCP, fuzzing)
docs/              architecture, verification log, benchmarks, MCP guide, roadmap
```

## Develop

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --release
cargo run --release --example kernel_bench       # kernel micro-benchmark
python tools/make_tiny_models.py tests/fixtures  # regenerate fixtures (pip install numpy gguf)
python tools/make_expected.py tests/fixtures     # regenerate expected logits from the NumPy reference
```

## Known limitations

* No IQ-quants (`IQ2`, `IQ3`, `IQ4`), no BF16, no MoE, no GPU.
* Chat templating uses family detection rather than full arbitrary Jinja2 execution (custom tool-call/macro templates fall back or error cleanly; see [docs/DECISIONS.md](docs/DECISIONS.md)).
* x86-64 AVX2/AVX-VNNI, AVX-512 VNNI (compiled, untested locally), ARM NEON (`+dotprod` `vdotq_s32` on CI `macos-14`), and portable scalar fallback (see [docs/TODO_HUMAN.md](docs/TODO_HUMAN.md)).
* The mmap'd model file must not be modified or truncated while running.

## License

MIT. See [LICENSE](LICENSE).
