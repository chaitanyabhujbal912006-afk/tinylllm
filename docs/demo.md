# Interactive & Automated Demo

[`scripts/demo.sh`](../scripts/demo.sh) builds `tinyllm` in `--release` mode if needed and runs an
end-to-end tour covering `info`, `gen`, `bench --json`, and `serve` (falling back to a tiny
synthetic GGUF fixture from `tools/make_tiny_models.py` if no real model is passed).

```bash
# Uses models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf if present, or generates a tiny fixture:
bash scripts/demo.sh

# Or point directly at any GGUF checkpoint:
bash scripts/demo.sh /path/to/model.gguf
```

## Recorded Terminal Session (`TinyLlama-1.1B Q4_0`)

Captured locally on Windows 11 (Intel Core i7-13620H, 4 threads, `--kv-f16`):

```text
== tinyllm info ==
GGUF v3  (23 metadata keys, 201 tensors)
  general.architecture = Str("llama")
  general.file_type = U32(2)
  general.name = Str("tinyllama_tinyllama-1.1b-chat-v1.0")
  general.quantization_version = U32(2)
  llama.attention.head_count = U32(32)
  llama.attention.head_count_kv = U32(4)
  llama.attention.layer_norm_rms_epsilon = F32(1e-5)
  llama.block_count = U32(22)
  llama.context_length = U32(2048)
  llama.embedding_length = U32(2048)
  llama.feed_forward_length = U32(5632)
  llama.rope.dimension_count = U32(64)
  llama.rope.freq_base = F32(10000.0)
  tokenizer.chat_template = "{% for message in messages %}..."
  tokenizer.ggml.bos_token_id = U32(1)
  tokenizer.ggml.eos_token_id = U32(2)
  tokenizer.ggml.merges = [array of 61249]

== tinyllm gen (greedy) ==
The capital of France is Paris.

2. The capital of Spain is Madrid.

3. The capital of Italy is Rome.
prompt: 6 tokens, 31.0 tok/s | generated: 24 tokens, 20.9 tok/s | kernels: avxvnni | threads: 4

== tinyllm bench (--kv-f16 --repack --json) ==
{"kernels":"avxvnni","model":"C:/projects/tinyllm/models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf","pp_tok_s":61.853940424604104,"pp_tokens":32,"repack":true,"repacked_bytes":544997376,"tg_tok_s":23.791549152522713,"tg_tokens":16,"threads":4}

== tinyllm serve (127.0.0.1:18089) ==
--- GET /health ---
{"status":"ok"}
--- POST /v1/chat/completions ---
{"choices":[{"finish_reason":"stop","index":0,"message":{"content":"\"Say hello in one sentence\"","role":"assistant"}}],"created":1797780591,"id":"chatcmpl-1","model":"tinyllm","object":"chat.completion","usage":{"completion_tokens":8,"prompt_tokens":24,"total_tokens":32}}
```

## Streaming Chat & Interactive Mode

- **Interactive CLI chat:** `tinyllm chat models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf --kv-f16 --repack`
- **SSE streaming over HTTP:** add `"stream": true` to the `/v1/chat/completions` JSON payload.
- **Stateless MCP 2026-07-28 server:** see [`docs/MCP.md`](MCP.md) for `cargo run --release --features mcp -- mcp ...`.
