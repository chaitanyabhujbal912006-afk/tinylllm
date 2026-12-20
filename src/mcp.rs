//! Stateless Model Context Protocol (MCP) server built against spec revision `2026-07-28`.
//!
//! Supports newline-delimited JSON-RPC over stdio (default) and Streamable HTTP (`POST /mcp`)
//! without sessions (`Mcp-Session-Id` is neither required nor emitted) and without a mandatory
//! `initialize` handshake. Per-request `_meta`, `Mcp-Protocol-Version`, `Mcp-Method`,
//! `Mcp-Name`, bearer auth, and `Host`/`Origin` DNS-rebinding checks are enforced per request.

use std::io::{BufRead, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::error::{Error, Result};
use crate::generate::{generate, FinishReason, GenOptions};
use crate::model::{Model, Session};
use crate::quant;
use crate::sampler::{Sampler, SamplerParams};
use crate::server::{ct_eq, StopFilter};
use crate::tokenizer::Tokenizer;

pub const PROTOCOL_VERSION: &str = "2026-07-28";

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_STOP_STRINGS: usize = 8;
const MAX_STOP_BYTES: usize = 128;

#[derive(Clone, Debug)]
pub struct McpOptions {
    pub bearer_token: Option<String>,
    pub n_ctx: usize,
    pub max_tokens_cap: usize,
    pub max_prompt_chars: usize,
    pub call_timeout: Duration,
    pub max_queue_depth: usize,
    pub max_body_bytes: usize,
    pub max_connections: usize,
    pub kv_f16: bool,
    pub loopback_only: bool,
}

impl Default for McpOptions {
    fn default() -> Self {
        Self {
            bearer_token: None,
            n_ctx: 2048,
            max_tokens_cap: 512,
            max_prompt_chars: 32 * 1024,
            call_timeout: Duration::from_secs(30),
            max_queue_depth: 4,
            max_body_bytes: 1024 * 1024,
            max_connections: 16,
            kv_f16: false,
            loopback_only: true,
        }
    }
}

pub fn is_loopback_addr(addr: &str) -> bool {
    let host = extract_host(addr).unwrap_or("");
    matches!(host, "127.0.0.1" | "localhost" | "[::1]" | "::1")
}

/// Validate bind address and bearer token constraints before starting HTTP transport.
pub fn validate_http_security(addr: &str, token: Option<&str>) -> Result<()> {
    if let Some(t) = token {
        if t.len() < 32 {
            return Err(Error::Invalid("MCP bearer token must be at least 32 characters".into()));
        }
    }
    if !is_loopback_addr(addr) && token.is_none() {
        return Err(Error::Invalid(
            "refusing to bind MCP HTTP server on a non-loopback address without a >= 32-char bearer token"
                .into(),
        ));
    }
    Ok(())
}

pub struct McpState {
    pub model: Model,
    pub tok: Tokenizer,
    pub opts: McpOptions,
    gen_lock: Mutex<()>,
    queued: AtomicUsize,
    active_conns: AtomicUsize,
}

impl McpState {
    pub fn new(model: Model, tok: Tokenizer, opts: McpOptions) -> Self {
        Self {
            model,
            tok,
            opts,
            gen_lock: Mutex::new(()),
            queued: AtomicUsize::new(0),
            active_conns: AtomicUsize::new(0),
        }
    }
}

struct QueueGuard<'a>(&'a AtomicUsize);
impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn try_enter_queue(counter: &AtomicUsize, limit: usize) -> Option<QueueGuard<'_>> {
    let prev = counter.fetch_add(1, Ordering::SeqCst);
    if prev >= limit {
        counter.fetch_sub(1, Ordering::SeqCst);
        return None;
    }
    Some(QueueGuard(counter))
}

/// Run the stateless MCP server over `stdin` / `stdout` (newline-delimited JSON-RPC 2.0).
pub fn serve_stdio(state: Arc<McpState>) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    serve_stdio_rw(stdin.lock(), stdout.lock(), &state)
}

/// Testable stdio loop generic over buffered reader and writer.
pub fn serve_stdio_rw<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    state: &McpState,
) -> std::io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => handle_jsonrpc(state, &req),
            Err(_) => Some(rpc_error(Value::Null, -32700, "parse error")),
        };
        if let Some(v) = resp {
            serde_json::to_writer(&mut writer, &v).map_err(std::io::Error::other)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// Run the stateless Streamable HTTP MCP server (`POST /mcp`, `GET /health`).
pub fn serve_http(listener: TcpListener, state: Arc<McpState>) -> Result<()> {
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        if state.active_conns.fetch_add(1, Ordering::SeqCst) >= state.opts.max_connections {
            state.active_conns.fetch_sub(1, Ordering::SeqCst);
            let _ = write_http_json(&mut stream, 503, &json!({"error": "server busy"}));
            graceful_close(&mut stream);
            continue;
        }
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            handle_http_conn(&mut stream, &st);
            graceful_close(&mut stream);
            st.active_conns.fetch_sub(1, Ordering::SeqCst);
        });
    }
    Ok(())
}

struct HttpReq {
    method: String,
    path: String,
    host: Option<String>,
    origin: Option<String>,
    authorization: Option<String>,
    mcp_version: Option<String>,
    mcp_method: Option<String>,
    mcp_name: Option<String>,
    body: Vec<u8>,
}

struct HttpErr {
    status: u16,
    msg: String,
}

fn http_err(status: u16, msg: impl Into<String>) -> HttpErr {
    HttpErr { status, msg: msg.into() }
}

fn extract_host(s: &str) -> Option<&str> {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix('[') {
        let end = rest.find(']')?;
        Some(&s[..end + 2])
    } else {
        Some(s.split(':').next().unwrap_or(s))
    }
}

fn is_allowed_origin(origin: &str) -> bool {
    let rest = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://"));
    let Some(authority) = rest else { return false };
    let authority = authority.split('/').next().unwrap_or("");
    matches!(extract_host(authority), Some("127.0.0.1" | "localhost" | "[::1]"))
}

fn handle_http_conn(stream: &mut TcpStream, state: &McpState) {
    let req = match read_http_request(stream, state.opts.max_body_bytes, Duration::from_secs(15)) {
        Ok(r) => r,
        Err(e) => {
            let _ = write_http_json(stream, e.status, &json!({"error": e.msg}));
            return;
        }
    };
    if let Err(e) = route_http(stream, state, &req) {
        let _ = write_http_json(stream, e.status, &json!({"error": e.msg}));
    }
}

fn route_http(stream: &mut TcpStream, state: &McpState, req: &HttpReq) -> std::result::Result<(), HttpErr> {
    // Reject DNS-rebinding Host/Origin headers before routing.
    if let Some(origin) = &req.origin {
        if !is_allowed_origin(origin) {
            return Err(http_err(403, "forbidden Origin header"));
        }
    }
    let Some(host) = &req.host else {
        return Err(http_err(400, "missing Host header"));
    };
    if state.opts.loopback_only && !matches!(extract_host(host), Some("127.0.0.1" | "localhost" | "[::1]")) {
        return Err(http_err(403, "forbidden Host header for loopback bind"));
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            write_http_json(stream, 200, &json!({"status": "ok"})).map_err(|_| http_err(500, "write failed"))
        }
        (_, "/health") => Err(http_err(405, "method not allowed")),
        _ => {
            if let Some(tok) = &state.opts.bearer_token {
                let ok = req
                    .authorization
                    .as_deref()
                    .and_then(|h| h.strip_prefix("Bearer "))
                    .is_some_and(|given| ct_eq(given.as_bytes(), tok.as_bytes()));
                if !ok {
                    return Err(http_err(401, "invalid or missing bearer token"));
                }
            }
            if req.path != "/mcp" {
                return Err(http_err(404, "not found"));
            }
            if req.method != "POST" {
                return Err(http_err(405, "method not allowed; use POST /mcp"));
            }
            if let Some(ver) = &req.mcp_version {
                if ver != PROTOCOL_VERSION {
                    return Err(http_err(
                        400,
                        format!("unsupported Mcp-Protocol-Version '{ver}'; expected {PROTOCOL_VERSION}"),
                    ));
                }
            }
            let rpc: Value =
                serde_json::from_slice(&req.body).map_err(|_| http_err(400, "invalid JSON-RPC payload"))?;
            if let Some(hdr_method) = &req.mcp_method {
                let body_method = rpc.get("method").and_then(Value::as_str).unwrap_or("");
                if hdr_method != body_method {
                    return Err(http_err(400, "Mcp-Method header does not match JSON-RPC method"));
                }
            }
            if let Some(hdr_name) = &req.mcp_name {
                let body_name = rpc.get("params").and_then(|p| p.get("name")).and_then(Value::as_str);
                if body_name != Some(hdr_name.as_str()) {
                    return Err(http_err(400, "Mcp-Name header does not match params.name"));
                }
            }
            match handle_jsonrpc(state, &rpc) {
                Some(resp) => write_http_json(stream, 200, &resp).map_err(|_| http_err(500, "write failed")),
                None => write_http_accepted(stream).map_err(|_| http_err(500, "write failed")),
            }
        }
    }
}

fn find_sub(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

fn read_http_request(
    stream: &mut TcpStream,
    max_body: usize,
    timeout: Duration,
) -> std::result::Result<HttpReq, HttpErr> {
    let deadline = Instant::now() + timeout;
    let timed_read = |stream: &mut TcpStream, buf: &mut [u8]| -> std::result::Result<usize, HttpErr> {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(http_err(408, "request timed out"));
        }
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(buf) {
            Ok(n) => Ok(n),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                Err(http_err(408, "request timed out"))
            }
            Err(_) => Err(http_err(400, "could not read request")),
        }
    };

    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(p) = find_sub(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(http_err(431, "headers too large"));
        }
        let n = timed_read(stream, &mut chunk)?;
        if n == 0 {
            return Err(http_err(400, "connection closed before headers completed"));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split(' ');
    let (method, path, ver) =
        (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if method.is_empty() || path.is_empty() || !ver.starts_with("HTTP/1.") {
        return Err(http_err(400, "malformed request line"));
    }

    let (mut content_length, mut host, mut origin, mut authorization) = (0usize, None, None, None);
    let (mut mcp_version, mut mcp_method, mut mcp_name) = (None, None, None);
    for line in lines {
        let Some((k, v)) = line.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_string());
        match k.as_str() {
            "content-length" => {
                content_length = v.parse().map_err(|_| http_err(400, "invalid Content-Length"))?;
            }
            "transfer-encoding" => return Err(http_err(501, "chunked requests are not supported")),
            "host" => host = Some(v),
            "origin" => origin = Some(v),
            "authorization" => authorization = Some(v),
            "mcp-protocol-version" => mcp_version = Some(v),
            "mcp-method" => mcp_method = Some(v),
            "mcp-name" => mcp_name = Some(v),
            _ => {}
        }
    }
    if content_length > max_body {
        return Err(http_err(413, "request body too large"));
    }
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        let n = timed_read(stream, &mut chunk)?;
        if n == 0 {
            return Err(http_err(400, "truncated request body"));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);

    Ok(HttpReq {
        method: method.to_string(),
        path: path.split('?').next().unwrap_or(path).to_string(),
        host,
        origin,
        authorization,
        mcp_version,
        mcp_method,
        mcp_name,
        body,
    })
}

fn write_http_json(stream: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let b = body.to_string();
    let msg = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {msg}\r\nContent-Type: application/json\r\nMcp-Protocol-Version: {PROTOCOL_VERSION}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    )?;
    stream.flush()
}

fn write_http_accepted(stream: &mut TcpStream) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 202 Accepted\r\nMcp-Protocol-Version: {PROTOCOL_VERSION}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )?;
    stream.flush()
}

fn graceful_close(stream: &mut TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let mut buf = [0u8; 256];
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    while let Ok(n) = stream.read(&mut buf) {
        if n == 0 {
            break;
        }
    }
}

fn rpc_ok(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn rpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

fn check_meta_version(params: &Value) -> std::result::Result<(), String> {
    if let Some(ver) = params
        .get("_meta")
        .and_then(|m| m.get("io.modelcontextprotocol/protocolVersion"))
        .and_then(Value::as_str)
    {
        if ver != PROTOCOL_VERSION {
            return Err(format!("unsupported _meta protocolVersion '{ver}'; expected {PROTOCOL_VERSION}"));
        }
    }
    Ok(())
}

/// Dispatch one JSON-RPC 2.0 request/notification statelessly (`None` for notifications).
pub fn handle_jsonrpc(state: &McpState, req: &Value) -> Option<Value> {
    let obj = match req.as_object() {
        Some(o) => o,
        None => return Some(rpc_error(Value::Null, -32600, "request must be a JSON object")),
    };
    let id = obj.get("id").cloned();
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return id.map(|i| rpc_error(i, -32600, "jsonrpc must be '2.0'"));
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return id.map(|i| rpc_error(i, -32600, "missing method"));
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
    if let Err(msg) = check_meta_version(&params) {
        return id.map(|i| rpc_error(i, -32602, msg));
    }

    // Notifications carry no `id` and never emit a response.
    let id = id?;
    let started = Instant::now();
    let res = match method {
        "server/discover" => Ok(json!({
            "resultType": "complete",
            "supportedVersions": [PROTOCOL_VERSION],
            "capabilities": {"tools": {}},
            "_meta": {
                "io.modelcontextprotocol/serverInfo": {
                    "name": "tinyllm",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }
        })),
        // Optional stateless compatibility for clients that still send `initialize`.
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {
                "name": "tinyllm",
                "version": env!("CARGO_PKG_VERSION"),
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tool_definitions(state)})),
        "tools/call" => call_tool(state, &params),
        _ => Err((-32601, format!("method '{method}' not found"))),
    };

    if method != "tools/call" {
        let ms = started.elapsed().as_millis();
        eprintln!("mcp method={method} ok={} ms={ms}", res.is_ok());
    }
    Some(match res {
        Ok(v) => rpc_ok(id, v),
        Err((code, msg)) => rpc_error(id, code, msg),
    })
}

fn tool_definitions(state: &McpState) -> Value {
    let max_tok = state.opts.max_tokens_cap;
    let max_chars = state.opts.max_prompt_chars;
    let max_ctx = state.opts.n_ctx.min(state.model.cfg.ctx_len);
    json!([
        {
            "name": "complete",
            "description": "Generate text completion from the loaded local GGUF model.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["prompt"],
                "properties": {
                    "prompt": {"type": "string", "minLength": 1, "maxLength": max_chars},
                    "max_tokens": {"type": "integer", "minimum": 1, "maximum": max_tok},
                    "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                    "top_p": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                    "top_k": {"type": "integer", "minimum": 0},
                    "seed": {"type": "integer", "minimum": 0},
                    "stop": {
                        "type": "array",
                        "maxItems": MAX_STOP_STRINGS,
                        "items": {"type": "string", "minLength": 1, "maxLength": MAX_STOP_BYTES}
                    }
                }
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": false
            }
        },
        {
            "name": "tokenize",
            "description": "Encode UTF-8 text into model token IDs.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["text"],
                "properties": {
                    "text": {"type": "string", "maxLength": max_chars},
                    "add_bos": {"type": "boolean"}
                }
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        },
        {
            "name": "detokenize",
            "description": "Decode model token IDs back into UTF-8 text.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["ids"],
                "properties": {
                    "ids": {
                        "type": "array",
                        "maxItems": max_ctx,
                        "items": {"type": "integer", "minimum": 0}
                    }
                }
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        },
        {
            "name": "model_info",
            "description": "Return loaded model architecture, parameter count, quantization, context length, and SIMD kernels.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            },
            "annotations": {
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }
    ])
}

fn call_tool(state: &McpState, params: &Value) -> std::result::Result<Value, (i64, String)> {
    let p_obj = params.as_object().ok_or_else(|| (-32602, "params must be an object".to_string()))?;
    let name =
        p_obj.get("name").and_then(Value::as_str).ok_or_else(|| (-32602, "missing tool name".to_string()))?;
    let args = match p_obj.get("arguments") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err((-32602, "arguments must be an object".to_string())),
    };
    let started = Instant::now();
    let res = match name {
        "complete" => tool_complete(state, &args, started),
        "tokenize" => tool_tokenize(state, &args),
        "detokenize" => tool_detokenize(state, &args),
        "model_info" => tool_model_info(state, &args),
        _ => return Err((-32602, format!("unknown tool '{name}'"))),
    };
    let ms = started.elapsed().as_millis();
    match &res {
        Ok((structured, pt, gt)) => {
            eprintln!("mcp method=tools/call tool={name} ok=true ms={ms} prompt_toks={pt} gen_toks={gt}");
            Ok(json!({
                "content": [{"type": "text", "text": structured.to_string()}],
                "structuredContent": structured,
                "isError": false
            }))
        }
        Err((code, msg)) if *code == -32001 => {
            eprintln!("mcp method=tools/call tool={name} ok=false busy=true ms={ms}");
            Ok(json!({
                "content": [{"type": "text", "text": msg}],
                "isError": true
            }))
        }
        Err((code, msg)) => {
            eprintln!("mcp method=tools/call tool={name} ok=false code={code} ms={ms}");
            Err((*code, msg.clone()))
        }
    }
}

fn check_allowed_keys(args: &Map<String, Value>, allowed: &[&str]) -> std::result::Result<(), (i64, String)> {
    for k in args.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err((-32602, format!("unexpected argument '{k}'")));
        }
    }
    Ok(())
}

fn tool_complete(
    state: &McpState,
    args: &Map<String, Value>,
    started: Instant,
) -> std::result::Result<(Value, usize, usize), (i64, String)> {
    check_allowed_keys(args, &["prompt", "max_tokens", "temperature", "top_p", "top_k", "seed", "stop"])?;
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| (-32602, "prompt must be a string".to_string()))?;
    if prompt.is_empty() {
        return Err((-32602, "prompt must not be empty".to_string()));
    }
    if prompt.len() > state.opts.max_prompt_chars {
        return Err((-32602, format!("prompt exceeds max_prompt_chars ({})", state.opts.max_prompt_chars)));
    }

    let max_tokens = match args.get("max_tokens") {
        None => 64usize.min(state.opts.max_tokens_cap),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| (-32602, "max_tokens must be an integer".to_string()))?;
            let n = usize::try_from(n).map_err(|_| (-32602, "max_tokens out of range".to_string()))?;
            if n == 0 || n > state.opts.max_tokens_cap {
                return Err((-32602, format!("max_tokens must be in 1..={}", state.opts.max_tokens_cap)));
            }
            n
        }
    };
    let temperature = match args.get("temperature") {
        None => 0.0f32,
        Some(v) => {
            let x = v.as_f64().ok_or_else(|| (-32602, "temperature must be a number".to_string()))? as f32;
            if !x.is_finite() || !(0.0..=2.0).contains(&x) {
                return Err((-32602, "temperature must be in 0.0..=2.0".to_string()));
            }
            x
        }
    };
    let top_p = match args.get("top_p") {
        None => 0.95f32,
        Some(v) => {
            let x = v.as_f64().ok_or_else(|| (-32602, "top_p must be a number".to_string()))? as f32;
            if !x.is_finite() || x <= 0.0 || x > 1.0 {
                return Err((-32602, "top_p must be in (0.0, 1.0]".to_string()));
            }
            x
        }
    };
    let top_k = match args.get("top_k") {
        None => 40usize,
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| (-32602, "top_k must be a non-negative integer".to_string()))?;
            usize::try_from(n).map_err(|_| (-32602, "top_k out of range".to_string()))?
        }
    };
    let seed = match args.get("seed") {
        None => 0x5eed_u64,
        Some(v) => v.as_u64().ok_or_else(|| (-32602, "seed must be an unsigned integer".to_string()))?,
    };
    let stop: Vec<String> = match args.get("stop") {
        None => Vec::new(),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| (-32602, "stop must be an array of strings".to_string()))?;
            if arr.len() > MAX_STOP_STRINGS {
                return Err((-32602, format!("at most {MAX_STOP_STRINGS} stop sequences allowed")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| (-32602, "stop items must be strings".to_string()))?;
                if s.is_empty() || s.len() > MAX_STOP_BYTES {
                    return Err((-32602, format!("each stop sequence must be 1..={MAX_STOP_BYTES} bytes")));
                }
                out.push(s.to_string());
            }
            out
        }
    };

    let n_ctx = state.opts.n_ctx.min(state.model.cfg.ctx_len);
    let _q = try_enter_queue(&state.queued, state.opts.max_queue_depth)
        .ok_or_else(|| (-32001, "server busy: inference queue full".to_string()))?;
    let _lock = state.gen_lock.lock().unwrap_or_else(|e| e.into_inner());

    let mut session = Session::new_with_kv_f16(&state.model, n_ctx, state.opts.kv_f16)
        .map_err(|e| (-32603, e.to_string()))?;
    let mut sampler = Sampler::new(SamplerParams {
        temperature,
        top_k,
        top_p,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        seed,
    });
    let gen_opts = GenOptions {
        max_new_tokens: max_tokens,
        add_bos: true,
        parse_special: false,
        stop_at_eos: true,
        speculative_draft: 0,
    };

    let mut filter = StopFilter::new(stop);
    let mut text = String::new();
    let mut stopped_by_filter = false;
    let mut timed_out = false;
    let stats = generate(&mut session, &state.tok, prompt, &gen_opts, &mut sampler, &mut |piece| {
        if started.elapsed() >= state.opts.call_timeout {
            timed_out = true;
            return false;
        }
        let (chunk, cut) = filter.push(piece);
        text.push_str(&chunk);
        if cut {
            stopped_by_filter = true;
            return false;
        }
        true
    })
    .map_err(|e| (-32602, e.to_string()))?;

    if !stopped_by_filter && !timed_out {
        text.push_str(&filter.finish());
    }
    let finish_reason = if timed_out {
        "timeout"
    } else if stopped_by_filter || stats.finish == FinishReason::Stop {
        "stop"
    } else {
        "length"
    };
    let out = json!({
        "text": text,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.generated_tokens,
            "total_tokens": stats.prompt_tokens + stats.generated_tokens,
        }
    });
    Ok((out, stats.prompt_tokens, stats.generated_tokens))
}

fn tool_tokenize(
    state: &McpState,
    args: &Map<String, Value>,
) -> std::result::Result<(Value, usize, usize), (i64, String)> {
    check_allowed_keys(args, &["text", "add_bos"])?;
    let text = args
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| (-32602, "text must be a string".to_string()))?;
    if text.len() > state.opts.max_prompt_chars {
        return Err((-32602, format!("text exceeds max_prompt_chars ({})", state.opts.max_prompt_chars)));
    }
    let add_bos = match args.get("add_bos") {
        None => true,
        Some(v) => v.as_bool().ok_or_else(|| (-32602, "add_bos must be a boolean".to_string()))?,
    };
    let ids = state.tok.encode(text, add_bos, false);
    let count = ids.len();
    Ok((json!({"ids": ids, "count": count}), count, 0))
}

fn tool_detokenize(
    state: &McpState,
    args: &Map<String, Value>,
) -> std::result::Result<(Value, usize, usize), (i64, String)> {
    check_allowed_keys(args, &["ids"])?;
    let arr = args
        .get("ids")
        .and_then(Value::as_array)
        .ok_or_else(|| (-32602, "ids must be an array of token integers".to_string()))?;
    let max_ids = state.opts.n_ctx.min(state.model.cfg.ctx_len);
    if arr.len() > max_ids {
        return Err((-32602, format!("ids length exceeds context cap ({max_ids})")));
    }
    let vocab = state.model.cfg.vocab_size as u64;
    let mut ids = Vec::with_capacity(arr.len());
    for item in arr {
        let id =
            item.as_u64().ok_or_else(|| (-32602, "ids must contain non-negative integers".to_string()))?;
        if id >= vocab {
            return Err((-32602, format!("token id {id} out of range (vocab_size={vocab})")));
        }
        ids.push(id as u32);
    }
    let text = state.tok.decode(&ids, false);
    Ok((json!({"text": text}), ids.len(), 0))
}

fn tool_model_info(
    state: &McpState,
    args: &Map<String, Value>,
) -> std::result::Result<(Value, usize, usize), (i64, String)> {
    check_allowed_keys(args, &[])?;
    let g = state.model.gguf();
    let cfg = &state.model.cfg;
    let mut params: u64 = 0;
    let mut q_counts: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for t in &g.header.tensors {
        let elems: u64 = t.dims.iter().product();
        params = params.saturating_add(elems);
        let ty = crate::gguf::type_name(t.ty_id).to_string();
        *q_counts.entry(ty).or_insert(0) += elems;
    }
    // Primary weight quantization (ignore F32 norm vectors unless the entire model is F32).
    let quantization = q_counts
        .iter()
        .filter(|(k, _)| k.as_str() != "F32")
        .max_by_key(|(_, c)| *c)
        .map(|(k, _)| k.clone())
        .unwrap_or_else(|| "F32".to_string());

    let out = json!({
        "architecture": cfg.arch,
        "params": params,
        "layers": cfg.n_layers,
        "dim": cfg.dim,
        "ffn_dim": cfg.ffn_dim,
        "heads": cfg.n_heads,
        "kv_heads": cfg.n_kv_heads,
        "context_length": state.opts.n_ctx.min(cfg.ctx_len),
        "model_context_length": cfg.ctx_len,
        "quantization": quantization,
        "vocab_size": cfg.vocab_size,
        "kernels": quant::kernel_name(),
        "repacked_bytes": state.model.repacked_bytes(),
        "kv_f16": state.opts.kv_f16,
        "protocol_version": PROTOCOL_VERSION,
    });
    Ok((out, 0, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_origin_validation_blocks_rebinding() {
        assert!(is_loopback_addr("127.0.0.1:8080"));
        assert!(is_loopback_addr("localhost:3000"));
        assert!(is_loopback_addr("[::1]:8080"));
        assert!(!is_loopback_addr("0.0.0.0:8080"));
        assert!(!is_loopback_addr("192.168.1.10:8080"));

        assert!(is_allowed_origin("http://localhost:5173"));
        assert!(is_allowed_origin("https://127.0.0.1:8443"));
        assert!(is_allowed_origin("http://[::1]:6274"));
        assert!(!is_allowed_origin("http://evil.example"));
        assert!(!is_allowed_origin("https://localhost.evil.com"));
        assert!(!is_allowed_origin("file://"));

        assert!(validate_http_security("127.0.0.1:0", None).is_ok());
        assert!(validate_http_security("127.0.0.1:0", Some("short")).is_err());
        assert!(validate_http_security("0.0.0.0:8080", None).is_err());
        assert!(validate_http_security("0.0.0.0:8080", Some(&"a".repeat(32))).is_ok());
    }
}
