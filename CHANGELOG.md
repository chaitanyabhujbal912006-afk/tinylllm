# Changelog

All notable changes to `tinyllm` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Architecture & Formats:** GGUF v2/v3 parser (`mmap`), LLaMA, Mistral, and Qwen2 transformer
  runtime with RoPE, GQA, SwiGLU, `Q8_0`, `Q4_0`, `F16`, `F32`, and `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`
  weights, plus F16 KV cache (`--kv-f16`) and 4-row weight repacking (`--repack`).
- **SIMD & Performance:** AVX2/FMA, AVX-VNNI (`Q4_0` decode), AVX-512 VNNI (gated), and ARM NEON
  (`+dotprod`) kernels with runtime CPU feature detection and Rayon prefill/decode parallelism.
- **Tokenizer, Chat & Sampling:** SentencePiece unigram and GPT-2/LLaMA-3/Qwen2 byte-level BPE
  tokenizers, prompt injection-hardened chat templates, repetition penalty, temperature, top-k, and top-p.
- **Serving & MCP:** Multi-threaded OpenAI-compatible HTTP/SSE server (`POST /v1/completions`,
  `POST /v1/chat/completions`, `/v1/models`, `/health`) with `--api-key` and strict timeouts, plus
  optional stateless MCP `2026-07-28` server (`--features mcp`) over stdio and Streamable HTTP.
- **Speculative Decoding & CLI Tests:** Prompt-lookup speculative decoding (`--speculative` /
  `--speculative-draft N`) and small-draft-model speculative decoding (`--draft-model <draft.gguf>`,
  `generate_with_draft`), plus end-to-end binary harness tests in `tests/cli.rs`.
- **Hardening:** `#![forbid(unsafe_code)]` outside `gguf` and `quant`, HTTP/SSE header and write
  deadlines, fuzz targets (`fuzz/`) with seed corpora and regression tests, and `cargo-deny`/`cargo-audit` CI.
