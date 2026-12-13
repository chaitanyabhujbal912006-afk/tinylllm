# Roadmap

Ordered by value. Each item has a matching self-contained prompt in `AGENT_PROMPTS.md`.

1. **P1 — Validate on real checkpoints** (TinyLlama / Mistral-style `Q8_0` & `Q4_0`): logits vs llama.cpp,
   greedy-token equality, coherent text, perplexity. Fix whatever it finds.
2. **P2 — K-quants** (`Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q3_K`): most downloadable GGUFs use them.
3. **P3 — BPE tokenizer + chat templates + `/v1/chat/completions`**: unlocks Llama-3 / Qwen / Mistral-v0.3 vocabularies.
4. **P4 — Performance**: repacked/tiled GEMM for prefill, NEON dot-product kernels, f16 KV cache,
   thread-scaling study, target ≥ 90 % of llama.cpp on the benchmark.
5. **P5 — MCP server** exposing the local model as tools (official Rust SDK, spec 2026-07-28).
6. **P6 — Hardening & release**: cargo-fuzz targets, cargo-audit/deny, release binaries, SBOM.
7. **P7 — Showcase**: benchmark charts, demo recording, "how it works" article.
8. **P8 (stretch) — one of**: speculative decoding / prompt-lookup decoding, `wgpu` backend, Q8 KV cache.
