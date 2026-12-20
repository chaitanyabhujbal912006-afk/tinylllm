# Security Model & Threat Analysis

`tinyllm` is designed as a minimal-dependency local inference engine, OpenAI-compatible HTTP
server (`tinyllm serve`), and optional stateless MCP server (`tinyllm mcp`, `--features mcp`).
The servers are built for **localhost and trusted LAN deployments**; for public exposure,
terminate TLS and enforce per-IP rate limiting at a reverse proxy.

## 1. Unsafe Code Surface

`#[forbid(unsafe_code)]` is enforced at compile time on `src/main.rs` and every library module
in `src/lib.rs` (`chat`, `error`, `generate`, `mcp`, `model`, `ops`, `sampler`, `server`,
`tokenizer`) **except two audited modules**:

- `src/gguf.rs` (**1 call**): `unsafe { Mmap::map(&file)? }` to memory-map the read-only GGUF file.
- `src/quant.rs` (**SIMD kernels only**): `std::arch::{x86_64, aarch64}` intrinsics behind runtime
  CPU feature detection (`is_x86_feature_detected!` / `is_aarch64_feature_detected!`) with scalar
  reference fallbacks and explicit slice length assertions on entry.

## 2. GGUF & Input Parsing Bounds

- **GGUF allocation-bomb defense (`src/gguf.rs`):** string lengths (`<= 16 MiB`), array lengths
  (`<= 1M`), nesting depth (`<= 32`), tensor counts, tensor offsets, and overflow checks are
  verified eagerly before any allocation. Verified by `tests/gguf_files.rs` (every-byte truncation
  and random byte corruption never panic).
- **Model-file TOCTOU (mmap truncation / modification):** `Mmap::map` assumes the backing GGUF
  file is immutable while mapped. If an external process truncates or overwrites the GGUF file
  while `tinyllm` is reading tensors, the OS raises `SIGBUS` (POSIX) or an in-page I/O exception
  (Windows) — a known property of POSIX/Windows memory mapping across all mmap-based engines.
  **Mitigation:** store model weights in a root/service read-only directory; never map files on
  untrusted writable network mounts without first copying locally.
- **Tokenizer / template injection defense (`src/chat.rs`, `src/tokenizer.rs`):** user message
  roles are validated strictly against `[a-z0-9_-]` (`<= 32` chars) and control tokens are never
  parsed inside user/assistant/system text (`parse_special = false` via `encode_fragments`).

## 3. HTTP Server Threat Model (`src/server.rs`)

- **Slow-loris & stalled SSE readers:**
  - Request reads share one total `request_timeout` (`15 s` default) via `TimedReader`, closing
    slow-trickle clients with `408 Request Timeout`.
  - SSE streams share one total `write_timeout` (`30 s` default, `AppState::with_write_timeout`),
    applied per write (`set_write_timeout(remaining)`), cooperatively returning `false` from
    `generate()`'s callback so a stalled reader cannot wedge `gen_lock`.
- **Header limits & request smuggling:**
  - `parse_http_request<R: Read>` bounds total headers (`16 KiB`), single header lines (`4096 B`),
    and header count (`64`), returning `431` when exceeded.
  - `Transfer-Encoding: chunked` is rejected (`501`) and duplicate `Content-Length` headers are
    rejected (`400`) to avoid proxy/origin smuggling desynchronization.
  - Responses always send `Connection: close` and discard any pipelined bytes past `Content-Length`.
- **Connection accounting & overload protection:**
  - Active connections are tracked atomically; connections above `max_connections` (`32` default)
    receive immediate `503 Service Unavailable` followed by `graceful_close` (TCP FIN drain) without
    entering threads or unbounded queues.
- **Memory per request (KV cache & amplification):**
  - Body size is capped at `max_body_bytes` (`1 MiB`), prompt tokens `< n_ctx`, `max_tokens <=
    max_tokens_cap` (`512` default), and stop sequences at `8`.
  - Each active request allocates one `Session` KV cache:
    `2 * n_layers * n_ctx * n_kv_heads * head_dim * elem_bytes` (`4` for F32, `2` with `--kv-f16`),
    and generation is serialized via `gen_lock` so concurrent requests never allocate simultaneous
    KV caches (`O(1)` simultaneous KV memory).
- **Authentication & log injection:**
  - Non-loopback binds without `--api-key` / `TINYLLM_API_KEY` fail at startup. Bearer tokens use
    constant-time comparison (`ct_eq`).
  - HTTP/MCP audit logs emit only structural metadata (method, tool, status, timing, token counts)
    and never echo raw prompts, message payloads, or generated outputs.

## 4. MCP Server Threat Model (`src/mcp.rs`, `--features mcp`)

- Stateless `2026-07-28` implementation (zero server session state, no `Mcp-Session-Id`).
- Loopback HTTP binds reject foreign `Host` and `Origin` headers (`403`) against DNS rebinding.
- Bearer tokens must be `>= 32` chars; non-loopback `--http` binds without one are refused.
- Per-call `call_timeout` and `max_queue_depth` (`4`) prevent queue exhaustion and stalled tasks.
