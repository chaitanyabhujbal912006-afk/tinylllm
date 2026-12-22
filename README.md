# tinyllm

[![CI](https://github.com/chaitanyabhujbal912006-afk/tinylllm/actions/workflows/ci.yml/badge.svg)](https://github.com/chaitanyabhujbal912006-afk/tinylllm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **from-scratch LLM inference engine in Rust**. No PyTorch, no `candle`, no `llama.cpp` bindings:
it memory-maps a GGUF model file and generates text, benchmarks throughput, serves an OpenAI-compatible
HTTP/SSE API, and optionally exposes a stateless MCP `2026-07-28` server with code in this repository.

```text
GGUF file ──mmap──▶ model (forward + prefill) ──▶ sampler ──▶ tokenizer ──▶ CLI / HTTP / MCP
                      │  RMSNorm · RoPE · GQA attention · SwiGLU · F32/F16 KV cache
                      └─ SIMD kernels: Q8_0 / Q4_0 / Q2_K..Q6_K / F16 / F32 (AVX2/AVX-VNNI/NEON/Scalar)
```

## 30-second quickstart

Requires Rust `1.75+`.

```bash
cargo build --release
./target/release/tinyllm gen models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf \
  -p "The capital of France is" -n 32 --temp 0 --kv-f16 --repack --stats

# Or run the automated end-to-end tour (uses a local GGUF or creates a tiny synthetic fixture):
bash scripts/demo.sh
```

See [docs/demo.md](docs/demo.md) for full CLI + HTTP + SSE walkthrough output and
[docs/blog/how-tinyllm-works.md](docs/blog/how-tinyllm-works.md) for the deep dive.

## Capabilities & architecture

* **Parser:** hardened GGUF v2/v3 reader (`mmap`, bounds-checked strings/arrays/tensors, fuzz corpus + regressions).
* **Security boundary:** `#![forbid(unsafe_code)]` across every module except `src/gguf.rs` (`mmap`) and `src/quant.rs` (SIMD intrinsics); see [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md) and [SECURITY.md](SECURITY.md).
* **Tokenizer:** SentencePiece (`llama`) and GPT-2 byte-level BPE (`gpt2`: `llama3`/`llama-bpe`, `qwen2`, `gpt-2`, `default`).
* **Chat:** GGUF `tokenizer.chat_template` detection (`ChatML`, `Llama-3`, `Zephyr`/`TinyLlama`, `Llama-2`, `Mistral`, `Gemma`, `Phi-3/4`) with prompt-injection isolation (`parse_special = false` on user/assistant text).
* **Quantization & SIMD:** `Q8_0`, `Q4_0`, `F16`, `F32`, and K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) with `Q8_0`/`Q8_K` activation quantization, opt-in 4-row repacking (`--repack`), runtime dispatch (AVX2/FMA/F16C, VEX AVX-VNNI `Q4_0` decode, ARM NEON `+dotprod`, gated AVX-512 VNNI), and portable scalar fallback.
* **Attention & KV cache:** GQA attention, adjacent-pair & NeoX split-half RoPE, blocked 64-key online softmax, `--kv-f16` with AVX2 `axpy_f16`.
* **Sampling:** greedy (`--temp 0`), temperature, top-k, top-p, repetition penalty, seeded and reproducible.
* **Serving & MCP:** OpenAI-compatible HTTP/SSE server (`/v1/completions`, `/v1/chat/completions`, `/v1/models`, `/health`) with `--api-key` and slow-loris/write deadlines, plus optional stateless MCP `2026-07-28` (`--features mcp`; see [docs/MCP.md](docs/MCP.md)).

## Verification

Three independent implementations run on identical weights and tokens: **tinyllm**, a pure
**NumPy reference** (`tools/reference_forward.py`), and real **llama.cpp**
(`tools/llamacpp_logits.cpp`). Weights come from the official `gguf` Python writer. Details in
[docs/VERIFICATION.md](docs/VERIFICATION.md).

### Synthetic models (10 variants, 18 positions each)

| model variant | tinyllm vs llama.cpp (max abs logit error) | tinyllm vs NumPy | top-1 agreement |
|---|---|---|---|
| `F32` (64-dim) | `4.5e-6` | `4.3e-6` | 100 % |
| `F16` (64-dim) | `5.7e-6` | `5.7e-6` | 100 % |
| `Q8_0` (tied embeddings) | `2.4e-7` | `2.4e-6` | 100 % |
| `Q4_0` (mixed with `Q8_0` output) | `2.3e-7` | `2.1e-6` | 100 % |
| `Qwen2` (NeoX RoPE + biases) | `4.4e-6` | `4.8e-6` | 100 % |
| `Q2_K` / `Q3_K` / `Q4_K` / `Q5_K` / `Q6_K` (256-dim) | `2.9e-6–5.7e-6` | `5.2e-6–7.2e-6` | 100 % |

* **Tokenizer parity:** `1590/1590` cases identical to `llama-tokenize` across SPM and `llama-bpe`,
  `qwen2`, `gpt-2`, and `default` BPE (`tools/compare_tokenizer.py --bpe-suite`).
* **Real pretrained model (`TinyLlama-1.1B-Chat-v1.0 Q8_0`, 6 prompts):** `100 %` tokenizer match,
  `97.9–100 %` top-1 logit agreement, and `64/64` exact greedy token equality on 3/6 prompts
  (the remaining 3 diverge at tie-breaks where top-2 logits differ by `< 0.12`).

## Performance (measured vs `llama.cpp`)

Measured on Windows 11 (`Intel Core i7-13620H`, AVX2 / AVX-VNNI) against `llama-bench` (`ead0e29`,
MSVC AVX2 build). Full tables, hardware caveats, `--repack` RAM trade-offs, and methodology live in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). Charts are generated cleanly by `python scripts/plot_benchmarks.py`:

![tinyllm vs llama.cpp prefill and decode throughput](docs/img/prefill_decode_comparison.svg)

| scenario | tinyllm (`pp / tg` tok/s) | llama.cpp (`pp / tg` tok/s) | ratio (`pp / tg`) | notes |
|---|---|---|---|---|
| `125M Q8_0` (1T, `--repack`) | `293.1 / 108.8` | `565.2 / 156.4` | `0.52 / 0.70` | best of 3 (`mmap`: `289.9 / 100.9`) |
| `125M Q4_0` (1T, `--repack`) | `307.5 / 139.2` | `725.2 / 249.8` | `0.42 / 0.56` | `+15.8% pp / +13.8% tg` over mmap |
| `125M Q4_K_M` (1T, `mmap`) | `319.2 / 120.4` | `1015.8 / 141.9` | `0.31 / 0.85` | super-block K-quants |
| `TinyLlama-1.1B Q8_0` (4T, `mmap`) | **`73.9 / 17.3`** | `57.3 / 18.7` | **`1.29 / 0.92`** | `--repack` hurts here (`16 GiB` paging) |
| `TinyLlama-1.1B Q4_0` (4T, `--repack`) | `63.4 / 31.4` | `169.4 / 35.3` | `0.37 / 0.89` | `69.5 / 33.2` isolated single run |
| `125M Q4_0` 4k ctx (`--kv-f16 --repack`, 4T) | **`279.6 / 97.5`** | `289.8 / 79.5` | **`0.96 / 1.23`** | `96 MiB` KV cache vs `192 MiB` F32 |

![Long-context 4k optimization](docs/img/long_context_4k.svg)

![Multi-thread scaling 1/2/4/8 threads](docs/img/thread_scaling.svg)

## CLI, HTTP server, MCP, and library usage

```bash
# Inspect GGUF metadata & tensor types
tinyllm info model-q4_0.gguf --tensors

# Greedy generation & interactive chat
tinyllm gen model-q4_0.gguf -p "The capital of France is" -n 48 --temp 0 --kv-f16 --repack --stats
tinyllm chat model-q4_0.gguf --system "You are helpful." -n 256 --kv-f16

# Benchmark (--json supported)
tinyllm bench model-q4_0.gguf --pp 64 --tg 64 --threads 4 --kv-f16 --repack --json

# OpenAI-compatible HTTP/SSE server (TINYLLM_API_KEY required on non-loopback binds)
tinyllm serve model-q4_0.gguf --addr 127.0.0.1:8080 --kv-f16

# Stateless MCP 2026-07-28 server (requires --features mcp)
cargo run --release --features mcp -- mcp model-q4_0.gguf
cargo run --release --features mcp -- mcp model-q4_0.gguf --http 127.0.0.1:8090
```

As a Rust library:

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

## Honest comparison with `llama.cpp`

| Area | `tinyllm` | `llama.cpp` |
|---|---|---|
| Scope & size | Pure Rust (`3` runtime deps, ~10.2k LOC in `src/`), easy to audit | Full C++/CUDA/Metal/Vulkan ecosystem, hundreds of KLOC |
| Memory safety | `#![forbid(unsafe_code)]` outside `gguf` mmap + `quant` SIMD | C/C++ with manual bounds/lifetime management |
| Architectures & quants | `llama`, `qwen2`; `F32/F16/Q8_0/Q4_0/Q2_K..Q6_K` | Dozens of architectures; `IQ*`, `BF16`, `MoE`, vision, LoRA |
| CPU speed | Competitive on memory-bound decode (`0.89–1.39x`) and 4k `--kv-f16` (`0.96 / 1.23x`) | Faster prefill (`2–3x`) via `4x8` register tiles & persistent barriers |
| Hardware backends | CPU (`AVX2`/`AVX-VNNI`/`AVX-512` gated/`NEON`/scalar) | CPU + CUDA + Metal + Vulkan + SYCL + RPC |
| Agent integration | Built-in stateless MCP `2026-07-28` (`--features mcp`) + OpenAI HTTP/SSE | OpenAI HTTP server (`llama-server`); MCP via external adapters |

## What I learned

1. **Integer SIMD edge cases dominate subtle accuracy bugs:** AVX2 `_mm256_sign_epi8`, EVEX vs VEX
   AVX-VNNI intrinsic lowering (`_mm256_dpbusd_avx_epi32`), and tie-breaking in activation
   quantization all needed exhaustive `0..=255` tests and three-way NumPy/`llama.cpp` comparison.
2. **Memory layout often beats clever arithmetic:** 4-row streaming (`dot4`), adaptive Rayon chunk
   sizing on hybrid P+E cores, and 64-key blocked online softmax with `--kv-f16` each delivered
   larger real-world speedups than micro-optimizing single dot products.
3. **Repacking is not free:** duplicating `1.09 GiB` of `Q8_0` weights on a `16 GiB` desktop pushed
   working memory into paging (`73.9 -> 26.4 pp tok/s`), proving why opt-in flags belong behind real
   memory-pressure benchmarks.

## Repository layout

```text
src/gguf.rs        GGUF parser (mmap, bounds checks)         src/quant.rs   f16, Q8_0/Q4_0, K-quants, SIMD kernels
src/tokenizer.rs   SPM + GPT-2 BPE tokenizers, UTF-8 stream  src/ops.rs     matvec/matmat, norm, rope
src/chat.rs        chat templates + injection defense        src/model.rs   config, weights, forward + prefill
src/generate.rs    generation loop                           src/sampler.rs token sampling
src/server.rs      HTTP/SSE server (/v1/chat/completions)    src/mcp.rs     stateless MCP 2026-07-28 server (`mcp`)
src/main.rs        CLI (`info`, `gen`, `chat`, `bench`, `serve`, `mcp`)
fuzz/              4 libFuzzer harnesses + seed corpora
scripts/           benchmark SVG plotter (plot_benchmarks.py) + end-to-end demo (demo.sh)
tools/             fixture generators, NumPy reference, llama.cpp comparison tools
tests/             113 non-gated (`--features mcp`; 107 default) + 4 gated real-model tests (CLI, ref, BPE, HTTP, MCP, fuzz)
docs/              architecture, verification log, benchmarks, blog, MCP, security model, roadmap
```

## Develop

```bash
cargo fmt --check
cargo clippy --features mcp --all-targets -- -D warnings
cargo test --release --features mcp
python scripts/plot_benchmarks.py
```

## Known limitations

* No IQ-quants (`IQ2`, `IQ3`, `IQ4`), no BF16, no MoE, no GPU backends.
* Chat templating uses GGUF family detection rather than full arbitrary Jinja2 execution (see [docs/DECISIONS.md](docs/DECISIONS.md)).
* Untested hardware paths (`avx512vnni`, `aarch64` NEON locally, Linux `cargo-fuzz` 10-min runs, `miri`, `cargo-geiger`) are explicitly tracked in [docs/TODO_HUMAN.md](docs/TODO_HUMAN.md).
* The mmap'd model file must not be modified or truncated while running.

## License

MIT. See [LICENSE](LICENSE).
