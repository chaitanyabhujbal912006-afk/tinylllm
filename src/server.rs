//! A small OpenAI-compatible HTTP server (`/v1/completions`, `/v1/chat/completions`) built on `std::net`.
//!
//! Design: one thread per connection (capped), requests are serialized through a single
//! generation lock because the model already uses every core via rayon. Hard limits on
//! header size, body size, timeouts, prompt length, and `max_tokens` bound resource use.
//! The server binds to loopback by default; an optional bearer API key is supported.

use crate::chat::{ChatMessage, ChatTemplate};
use crate::generate::{run_with_stops, FinishReason, GenOptions, GenStats};
use crate::model::{Model, Session};
use crate::sampler::{Sampler, SamplerParams};
use crate::tokenizer::Tokenizer;
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct ServerOptions {
    pub model_name: String,
    pub api_key: Option<String>,
    /// Upper bound applied to every request's `max_tokens`.
    pub max_tokens_cap: usize,
    /// Context window allocated per request.
    pub n_ctx: usize,
    pub max_body_bytes: usize,
    pub max_connections: usize,
    /// Total time allowed to receive a complete request (headers + body). Bounds slow-loris
    /// style clients that trickle bytes to hold a connection slot.
    pub request_timeout: Duration,
}

impl Default for ServerOptions {
    fn default() -> Self {
        ServerOptions {
            model_name: "tinyllm".into(),
            api_key: None,
            max_tokens_cap: 512,
            n_ctx: 2048,
            max_body_bytes: 1 << 20,
            max_connections: 32,
            request_timeout: Duration::from_secs(15),
        }
    }
}

pub struct AppState {
    pub model: Model,
    pub tok: Tokenizer,
    pub opts: ServerOptions,
    kv_f16: bool,
    write_timeout: Duration,
    chat_template: std::result::Result<ChatTemplate, String>,
    gen_lock: Mutex<()>,
    active: AtomicUsize,
    next_id: AtomicU64,
}

impl AppState {
    pub fn new(model: Model, tok: Tokenizer, opts: ServerOptions) -> AppState {
        let chat_template = ChatTemplate::from_gguf(model.gguf(), &tok).map_err(|e| e.to_string());
        AppState {
            model,
            tok,
            opts,
            kv_f16: false,
            write_timeout: Duration::from_secs(30),
            chat_template,
            gen_lock: Mutex::new(()),
            active: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn with_kv_f16(mut self, kv_f16: bool) -> Self {
        self.kv_f16 = kv_f16;
        self
    }

    pub fn with_write_timeout(mut self, write_timeout: Duration) -> Self {
        self.write_timeout = write_timeout;
        self
    }
}

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_HEADER_LINE: usize = 4096;
const MAX_HEADERS: usize = 64;

#[derive(Debug, Clone)]
pub struct HttpError {
    pub status: u16,
    pub msg: String,
}

fn err(status: u16, msg: impl Into<String>) -> HttpError {
    HttpError { status, msg: msg.into() }
}

#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub authorization: Option<String>,
    pub body: Vec<u8>,
}

/// Serve connections forever (until the listener errors).
pub fn serve(listener: TcpListener, state: Arc<AppState>) -> std::io::Result<()> {
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        if state.active.fetch_add(1, Ordering::SeqCst) >= state.opts.max_connections {
            state.active.fetch_sub(1, Ordering::SeqCst);
            let _ = write_json(&mut stream, 503, &error_body("server busy", "overloaded"));
            graceful_close(&mut stream);
            continue;
        }
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            handle(&mut stream, &st);
            st.active.fetch_sub(1, Ordering::SeqCst);
        });
    }
    Ok(())
}

fn error_body(msg: &str, kind: &str) -> Value {
    json!({"error": {"message": msg, "type": kind}})
}

fn status_text(s: u16) -> &'static str {
    match s {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        408 => "Request Timeout",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_json(s: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let b = body.to_string();
    write!(
        s,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        status_text(status),
        b.len()
    )?;
    s.flush()
}

fn graceful_close(stream: &mut TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut buf = [0u8; 4096];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let _ = stream.set_read_timeout(Some(remaining.min(Duration::from_secs(1))));
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => continue,
        }
    }
}

struct TimedReader<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
}

impl Read for TimedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "request timed out"));
        }
        let _ = self.stream.set_read_timeout(Some(remaining));
        self.stream.read(buf)
    }
}

/// Parse one HTTP/1.x request from any `Read` stream, enforcing header, line, count, and body bounds.
pub fn parse_http_request<R: Read>(
    reader: &mut R,
    max_body: usize,
) -> std::result::Result<Request, HttpError> {
    let map_io = |e: std::io::Error| -> HttpError {
        if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) {
            err(408, "request timed out")
        } else {
            err(400, "could not read request")
        }
    };
    let mut buf: Vec<u8> = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(p) = find_subsequence(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(err(431, "headers too large"));
        }
        let n = reader.read(&mut chunk).map_err(map_io)?;
        if n == 0 {
            return Err(err(400, "connection closed before request completed"));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    if header_end > MAX_HEADER_BYTES {
        return Err(err(431, "headers too large"));
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    if request_line.len() > MAX_HEADER_LINE {
        return Err(err(431, "request line too long"));
    }
    let mut parts = request_line.split(' ');
    let (method, path, version) =
        (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if method.is_empty() || path.is_empty() || !version.starts_with("HTTP/1.") {
        return Err(err(400, "malformed request line"));
    }
    let mut content_length = 0usize;
    let mut saw_content_length = false;
    let mut authorization = None;
    let mut header_count = 0usize;
    for line in lines {
        if line.len() > MAX_HEADER_LINE {
            return Err(err(431, "header line too large"));
        }
        header_count += 1;
        if header_count > MAX_HEADERS {
            return Err(err(431, "too many headers"));
        }
        let Some((k, v)) = line.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "content-length" => {
                if saw_content_length {
                    return Err(err(400, "duplicate Content-Length"));
                }
                saw_content_length = true;
                content_length = v.parse().map_err(|_| err(400, "invalid Content-Length"))?;
            }
            "transfer-encoding" => return Err(err(501, "chunked request bodies are not supported")),
            "authorization" => authorization = Some(v.to_string()),
            _ => {}
        }
    }
    if content_length > max_body {
        return Err(err(413, "request body too large"));
    }
    let mut body = buf[header_end + 4..].to_vec();
    if body.len() > content_length {
        body.truncate(content_length);
    }
    while body.len() < content_length {
        let n = reader.read(&mut chunk).map_err(map_io)?;
        if n == 0 {
            return Err(err(400, "body shorter than Content-Length"));
        }
        let take = n.min(content_length - body.len());
        body.extend_from_slice(&chunk[..take]);
    }
    Ok(Request {
        method: method.to_string(),
        path: path.split('?').next().unwrap_or("").to_string(),
        authorization,
        body,
    })
}

fn read_request(stream: &mut TcpStream, max_body: usize, timeout: Duration) -> Result<Request, HttpError> {
    let mut timed = TimedReader { stream, deadline: Instant::now() + timeout };
    parse_http_request(&mut timed, max_body)
}

fn find_subsequence(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// Constant-time byte comparison (does not short-circuit on the first mismatch).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().max(b.len()) {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

fn authorized(state: &AppState, req: &Request) -> bool {
    match &state.opts.api_key {
        None => true,
        Some(key) => req
            .authorization
            .as_deref()
            .and_then(|h| h.strip_prefix("Bearer "))
            .is_some_and(|t| ct_eq(t.as_bytes(), key.as_bytes())),
    }
}

fn handle(stream: &mut TcpStream, state: &AppState) {
    let req = match read_request(stream, state.opts.max_body_bytes, state.opts.request_timeout) {
        Ok(r) => r,
        Err(e) => {
            let _ = write_json(stream, e.status, &error_body(&e.msg, "invalid_request_error"));
            graceful_close(stream);
            return;
        }
    };
    let result = route(stream, state, &req);
    if let Err(e) = result {
        let _ = write_json(
            stream,
            e.status,
            &error_body(
                &e.msg,
                if e.status == 401 { "authentication_error" } else { "invalid_request_error" },
            ),
        );
    }
}

fn route(stream: &mut TcpStream, state: &AppState, req: &Request) -> Result<(), HttpError> {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => write_json(stream, 200, &json!({"status": "ok"})).map_err(|_| err(500, "write failed")),
        (_, "/health") => Err(err(405, "method not allowed")),
        _ if !authorized(state, req) => Err(err(401, "invalid or missing API key")),
        ("GET", "/v1/models") => write_json(
            stream,
            200,
            &json!({"object": "list", "data": [{"id": state.opts.model_name, "object": "model", "owned_by": "tinyllm"}]}),
        )
        .map_err(|_| err(500, "write failed")),
        ("POST", "/v1/completions") => completions(stream, state, req),
        ("POST", "/v1/chat/completions") => chat_completions(stream, state, req),
        (_, "/v1/models") | (_, "/v1/completions") | (_, "/v1/chat/completions") => {
            Err(err(405, "method not allowed"))
        }
        _ => Err(err(404, "not found")),
    }
}

struct CommonParams {
    max_tokens: usize,
    sampler: SamplerParams,
    stop: Vec<String>,
    stream: bool,
    parse_special: bool,
}

struct CompletionRequest {
    prompt: String,
    common: CommonParams,
}

struct ChatRequest {
    messages: Vec<ChatMessage>,
    common: CommonParams,
}

fn parse_json_obj(body: &[u8]) -> Result<Map<String, Value>, HttpError> {
    let v: Value = serde_json::from_slice(body).map_err(|_| err(400, "body is not valid JSON"))?;
    v.as_object().cloned().ok_or_else(|| err(400, "body must be a JSON object"))
}

fn parse_common_params(state: &AppState, obj: &Map<String, Value>) -> Result<CommonParams, HttpError> {
    let num = |k: &str, default: f64, lo: f64, hi: f64| -> Result<f64, HttpError> {
        match obj.get(k) {
            None | Some(Value::Null) => Ok(default),
            Some(x) => {
                let f = x.as_f64().ok_or_else(|| err(400, format!("'{k}' must be a number")))?;
                if !f.is_finite() || f < lo || f > hi {
                    return Err(err(400, format!("'{k}' must be between {lo} and {hi}")));
                }
                Ok(f)
            }
        }
    };
    let max_tok_key =
        if obj.contains_key("max_completion_tokens") { "max_completion_tokens" } else { "max_tokens" };
    let max_tokens = (num(max_tok_key, 128.0, 1.0, 1e9)? as usize).min(state.opts.max_tokens_cap);
    let mut stop = Vec::new();
    match obj.get("stop") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => stop.push(s.clone()),
        Some(Value::Array(a)) if a.len() <= 4 => {
            for s in a {
                stop.push(s.as_str().ok_or_else(|| err(400, "'stop' entries must be strings"))?.to_string());
            }
        }
        _ => return Err(err(400, "'stop' must be a string or an array of at most 4 strings")),
    }
    if stop.iter().any(|s| s.is_empty() || s.len() > 64) {
        return Err(err(400, "'stop' strings must be 1..=64 bytes"));
    }
    let flag = |k: &str, d: bool| match obj.get(k) {
        None | Some(Value::Null) => Ok(d),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(err(400, format!("'{k}' must be a boolean"))),
    };
    Ok(CommonParams {
        max_tokens,
        sampler: SamplerParams {
            temperature: num("temperature", 0.8, 0.0, 5.0)? as f32,
            top_p: num("top_p", 1.0, 0.0001, 1.0)? as f32,
            top_k: num("top_k", 40.0, 0.0, 1e6)? as usize,
            repeat_penalty: num("repeat_penalty", 1.0, 0.5, 5.0)? as f32,
            repeat_last_n: 64,
            seed: num("seed", 0.0, 0.0, 9.0e15)? as u64
                ^ if obj.contains_key("seed") { 0 } else { now_secs() },
        },
        stop,
        stream: flag("stream", false)?,
        parse_special: flag("parse_special", false)?,
    })
}

fn parse_completion(state: &AppState, body: &[u8]) -> Result<CompletionRequest, HttpError> {
    let obj = parse_json_obj(body)?;
    let prompt = match obj.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return Err(err(400, "'prompt' must be a string")),
    };
    let common = parse_common_params(state, &obj)?;
    Ok(CompletionRequest { prompt, common })
}

fn parse_chat(state: &AppState, body: &[u8]) -> Result<ChatRequest, HttpError> {
    let obj = parse_json_obj(body)?;
    let arr = obj
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| err(400, "'messages' must be a non-empty array"))?;
    if arr.is_empty() {
        return Err(err(400, "'messages' must be a non-empty array"));
    }
    let mut messages = Vec::with_capacity(arr.len());
    for item in arr {
        let m = item.as_object().ok_or_else(|| err(400, "each message must be a JSON object"))?;
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| err(400, "each message must have a string 'role'"))?;
        let content = m
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| err(400, "each message must have a string 'content'"))?;
        messages.push(ChatMessage::new(role, content));
    }
    let common = parse_common_params(state, &obj)?;
    Ok(ChatRequest { messages, common })
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Holds back text that might be the start of a stop sequence.
pub struct StopFilter {
    stops: Vec<String>,
    held: String,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> StopFilter {
        StopFilter { stops, held: String::new() }
    }

    /// Feed new text. Returns `(text safe to emit, stopped)`.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        self.held.push_str(s);
        let earliest = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min();
        if let Some(p) = earliest {
            let out = self.held[..p].to_string();
            self.held.clear();
            return (out, true);
        }
        // Longest suffix of `held` that is a proper prefix of some stop string stays held.
        let mut keep = 0;
        for st in &self.stops {
            let max = st.len().saturating_sub(1).min(self.held.len());
            for l in (1..=max).rev() {
                if self.held.is_char_boundary(self.held.len() - l)
                    && st.is_char_boundary(l)
                    && self.held.ends_with(&st[..l])
                {
                    keep = keep.max(l);
                    break;
                }
            }
        }
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        (out, false)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

fn completions(stream: &mut TcpStream, state: &AppState, req: &Request) -> Result<(), HttpError> {
    let cr = parse_completion(state, &req.body)?;
    let mut prompt_ids = state.tok.encode(&cr.prompt, true, cr.common.parse_special);
    if prompt_ids.is_empty() {
        match state.tok.bos {
            Some(b) => prompt_ids.push(b),
            None => return Err(err(400, "empty prompt and the model has no BOS token")),
        }
    }
    serve_generation(stream, state, &prompt_ids, &cr.common, &[], false)
}

fn chat_completions(stream: &mut TcpStream, state: &AppState, req: &Request) -> Result<(), HttpError> {
    let cr = parse_chat(state, &req.body)?;
    let tmpl = state.chat_template.as_ref().map_err(|e| err(400, e.clone()))?;
    let mut prompt_ids = tmpl.encode(&state.tok, &cr.messages, true).map_err(|e| err(400, e.to_string()))?;
    if prompt_ids.is_empty() {
        match state.tok.bos {
            Some(b) => prompt_ids.push(b),
            None => return Err(err(400, "empty chat prompt and the model has no BOS token")),
        }
    }
    let mut common = cr.common;
    for s in tmpl.stop_strings() {
        if !common.stop.contains(&s) {
            common.stop.push(s);
        }
    }
    let stop_ids = tmpl.stop_token_ids(&state.tok);
    serve_generation(stream, state, &prompt_ids, &common, &stop_ids, true)
}

fn serve_generation(
    stream: &mut TcpStream,
    state: &AppState,
    prompt_ids: &[u32],
    common: &CommonParams,
    stop_ids: &[u32],
    is_chat: bool,
) -> Result<(), HttpError> {
    let id = format!(
        "{}-{:x}",
        if is_chat { "chatcmpl" } else { "cmpl" },
        state.next_id.fetch_add(1, Ordering::SeqCst)
    );
    let created = now_secs();
    let model = state.opts.model_name.clone();

    let _guard = state.gen_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut session = Session::new_with_kv_f16(&state.model, state.opts.n_ctx, state.kv_f16)
        .map_err(|e| err(500, e.to_string()))?;
    let mut sampler = Sampler::new(common.sampler.clone());
    let opts = GenOptions {
        max_new_tokens: common.max_tokens,
        add_bos: true,
        parse_special: common.parse_special,
        stop_at_eos: true,
        speculative_draft: 0,
    };
    let mut filter = StopFilter::new(common.stop.clone());

    let make_chunk = |delta_obj: Value, text: &str, finish: Option<&str>| {
        if is_chat {
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": finish}],
            })
        } else {
            json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"text": text, "index": 0, "finish_reason": finish}],
            })
        }
    };

    if common.stream {
        // Prompt errors (too long, ...) must surface as a normal HTTP error, so generate the
        // first event lazily: headers are written on the first token or at the end.
        let mut started = false;
        let mut stopped_by_filter = false;
        let mut write_failed = false;
        let stream_deadline = Instant::now() + state.write_timeout;
        let timed_write = |s: &mut TcpStream, bytes: &[u8]| -> bool {
            let rem = stream_deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let _ = s.set_write_timeout(Some(rem));
            s.write_all(bytes).and_then(|_| s.flush()).is_ok()
        };
        let write_sse_head = |s: &mut TcpStream, started: &mut bool| -> bool {
            if *started {
                return true;
            }
            let h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            if !timed_write(s, h.as_bytes()) {
                return false;
            }
            *started = true;
            if is_chat {
                let role_ev = format!(
                    "data: {}\n\n",
                    make_chunk(json!({"role": "assistant", "content": ""}), "", None)
                );
                if !timed_write(s, role_ev.as_bytes()) {
                    return false;
                }
            }
            true
        };
        let emit = |s: &mut TcpStream, text: &str, started: &mut bool| -> bool {
            if !write_sse_head(s, started) {
                return false;
            }
            let ev = format!("data: {}\n\n", make_chunk(json!({"content": text}), text, None));
            timed_write(s, ev.as_bytes())
        };
        let res =
            run_with_stops(&mut session, &state.tok, prompt_ids, &opts, stop_ids, &mut sampler, &mut |t| {
                let (out, stopped) = filter.push(t);
                if !out.is_empty() && !emit(stream, &out, &mut started) {
                    write_failed = true;
                    return false;
                }
                if stopped {
                    stopped_by_filter = true;
                    return false;
                }
                true
            });
        let stats: GenStats = res.map_err(|e| err(400, e.to_string()))?;
        if write_failed {
            return Ok(());
        }
        if !stopped_by_filter {
            let rest = filter.finish();
            if !rest.is_empty() && !emit(stream, &rest, &mut started) {
                return Ok(());
            }
        }
        let finish = if stopped_by_filter || stats.finish == FinishReason::Stop { "stop" } else { "length" };
        if write_sse_head(stream, &mut started) {
            let last = format!("data: {}\n\ndata: [DONE]\n\n", make_chunk(json!({}), "", Some(finish)));
            let _ = timed_write(stream, last.as_bytes());
        }
        return Ok(());
    }

    let mut text = String::new();
    let mut stopped_by_filter = false;
    let stats =
        run_with_stops(&mut session, &state.tok, prompt_ids, &opts, stop_ids, &mut sampler, &mut |t| {
            let (out, stopped) = filter.push(t);
            text.push_str(&out);
            if stopped {
                stopped_by_filter = true;
                return false;
            }
            true
        })
        .map_err(|e| err(400, e.to_string()))?;
    if !stopped_by_filter {
        text.push_str(&filter.finish());
    }
    let finish = if stopped_by_filter || stats.finish == FinishReason::Stop { "stop" } else { "length" };
    let mut body = if is_chat {
        json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }],
        })
    } else {
        make_chunk(json!({}), &text, Some(finish))
    };
    body["usage"] = json!({
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.generated_tokens,
        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
    });
    write_json(stream, 200, &body).map_err(|_| err(500, "write failed"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ct_eq_behaves() {
        assert!(ct_eq(b"secret", b"secret"));
        assert!(!ct_eq(b"secret", b"secreT"));
        assert!(!ct_eq(b"secret", b"secre"));
        assert!(!ct_eq(b"", b"x"));
        assert!(ct_eq(b"", b""));
    }

    #[test]
    fn stop_filter_cuts_and_holds_partial_matches() {
        let mut f = StopFilter::new(vec!["END".into()]);
        assert_eq!(f.push("hello E"), ("hello ".to_string(), false)); // "E" held
        assert_eq!(f.push("N"), (String::new(), false)); // "EN" held
        assert_eq!(f.push("D tail"), (String::new(), true)); // stop found, nothing before it
        let mut f = StopFilter::new(vec!["END".into()]);
        assert_eq!(f.push("abcEN"), ("abc".to_string(), false));
        assert_eq!(f.push("x"), ("ENx".to_string(), false)); // false alarm is released
        let mut f = StopFilter::new(vec!["END".into()]);
        assert_eq!(f.push("ab"), ("ab".to_string(), false));
        assert_eq!(f.push("cENDz"), ("c".to_string(), true));
        let mut f = StopFilter::new(vec!["日本".into()]);
        let (o, s) = f.push("a日");
        assert_eq!((o.as_str(), s), ("a", false)); // "日" could start the stop, so it is held
        let mut f = StopFilter::new(vec!["xyz".into()]);
        f.push("ab x");
        assert_eq!(f.finish(), "x");
    }
}
