# tinyllm MCP Server

`tinyllm mcp` exposes a loaded GGUF model to any Model Context Protocol (MCP) client over
**stdio** (default) or **Streamable HTTP** (`--http ADDR`).

It implements **MCP specification revision `2026-07-28`** (stateless core):
- No mandatory `initialize` / `initialized` handshake before `tools/list` or `tools/call`
  (`server/discover` is supported; `initialize` is accepted statelessly for older clients).
- No `Mcp-Session-Id` header is issued or required; any server instance behind a load balancer
  can serve any request interchangeably.
- Requests can carry `_meta["io.modelcontextprotocol/protocolVersion"] = "2026-07-28"` plus
  Streamable HTTP routing headers `Mcp-Protocol-Version`, `Mcp-Method`, and `Mcp-Name`.

Compile with the optional `mcp` feature:

```bash
cargo build --release --features mcp
```

## Tools Exposed

All tools enforce strict JSON Schemas (`additionalProperties: false`) and carry MCP annotations
(`readOnlyHint: true`, `openWorldHint: false`):

1. `complete(prompt, max_tokens?, temperature?, top_p?, top_k?, seed?, stop?)`
   -> `{ text, finish_reason, usage: { prompt_tokens, completion_tokens, total_tokens } }`
2. `tokenize(text, add_bos?)` -> `{ ids, count }`
3. `detokenize(ids)` -> `{ text }`
4. `model_info()` -> `{ architecture, params, layers, dim, ffn_dim, heads, kv_heads, context_length, quantization, vocab_size, kernels, repacked_bytes, kv_f16, protocol_version }`

## Running

```bash
# Stdio transport (for local MCP clients)
tinyllm mcp model-q4_0.gguf --ctx 2048 --kv-f16

# Streamable HTTP on loopback
tinyllm mcp model-q4_0.gguf --http 127.0.0.1:8090 --ctx 2048 --max-tokens 512

# Streamable HTTP on a LAN interface (requires >= 32-char bearer token)
export TINYLLM_MCP_TOKEN="replace-with-at-least-32-random-characters"
tinyllm mcp model-q4_0.gguf --http 0.0.0.0:8090 --repack
```

## Client Configuration

### Claude Desktop (`claude_desktop_config.json`)

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "tinyllm": {
      "command": "/path/to/tinyllm",
      "args": ["mcp", "/path/to/model.gguf", "--ctx", "2048", "--kv-f16"]
    }
  }
}
```

### Claude Code (`.mcp.json` or `~/.claude.json`)

Local stdio:

```json
{
  "mcpServers": {
    "tinyllm": {
      "type": "stdio",
      "command": "/path/to/tinyllm",
      "args": ["mcp", "/path/to/model.gguf", "--ctx", "2048"]
    }
  }
}
```

Remote Streamable HTTP (`POST /mcp`):

```json
{
  "mcpServers": {
    "tinyllm": {
      "type": "http",
      "url": "http://127.0.0.1:8090/mcp",
      "headers": {
        "Authorization": "Bearer ${TINYLLM_MCP_TOKEN}"
      }
    }
  }
}
```

## Threat Model & Hardening

- **No ambient filesystem or network tools:** the model path is fixed at CLI startup; clients
  can only run inference and tokenization against that read-only mmap'd GGUF file.
- **DNS rebinding defense:** HTTP transport validates `Host` (must be `127.0.0.1`, `localhost`,
  or `[::1]` on loopback binds) and `Origin` (rejects cross-origin non-loopback `Origin` headers
  with `403 Forbidden`).
- **Authentication:** binding any non-loopback address without a bearer token `>= 32` chars
  (`--token` / `TINYLLM_MCP_TOKEN` / `TINYLLM_API_KEY`) is refused at startup; tokens are
  checked with constant-time comparison (`ct_eq`).
- **Resource & queue caps:** prompt length (`32 KiB`), `max_tokens` (`512` default cap), stop
  strings (`8` x `128` bytes), HTTP headers (`16 KiB`), body (`1 MiB`), request read deadline
  (`15 s`), active HTTP connections (`16`), queue depth (`4` waiting callers before returning
  `server busy`), and per-call inference timeout (`30 s` default, cooperatively aborting in
  `generate()`'s callback).
- **Privacy:** audit logs on `stderr` log only method, tool name, status, timing, and token
  counts — never prompt or completion text. Never log to `stdout` on stdio transport.

## Manual Verification Note

- Automated tests in `tests/mcp.rs` verify `server/discover`, `tools/list`, schemas and
  annotations, all four tools, validation errors, `2026-07-28` HTTP headers (`Mcp-Protocol-Version`,
  `Mcp-Method`, `Mcp-Name`), auth/DNS-rebinding rejections, queue/timeout limits, and
  stateless alternation across two HTTP instances (`cargo test --release --features mcp`).
- Not run locally: interactive MCP Inspector (`npx @modelcontextprotocol/inspector`) UI session.
