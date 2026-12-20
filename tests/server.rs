//! End-to-end HTTP tests against a real server instance on an ephemeral port.

mod common;
use common::fixture;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;
use tinyllm::model::Model;
use tinyllm::server::{serve, AppState, ServerOptions};
use tinyllm::tokenizer::Tokenizer;

fn start(api_key: Option<&str>, max_conn: usize) -> SocketAddr {
    start_model("tiny_q8_0.gguf", api_key, max_conn)
}

fn start_model(name: &str, api_key: Option<&str>, max_conn: usize) -> SocketAddr {
    let model = Model::open(fixture(name)).unwrap();
    let tok = Tokenizer::from_gguf(model.gguf()).unwrap();
    let opts = ServerOptions {
        model_name: "tiny".into(),
        api_key: api_key.map(String::from),
        max_tokens_cap: 32,
        n_ctx: 128,
        max_body_bytes: 4096,
        max_connections: max_conn,
        request_timeout: Duration::from_millis(600),
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(AppState::new(model, tok, opts));
    std::thread::spawn(move || {
        let _ = serve(listener, state);
    });
    addr
}

struct Resp {
    status: u16,
    headers: String,
    body: String,
}

fn raw(addr: SocketAddr, request: &[u8]) -> Resp {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s.write_all(request).unwrap();
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    Resp { status, headers: head.to_string(), body: body.to_string() }
}

fn http(addr: SocketAddr, method: &str, path: &str, auth: Option<&str>, body: Option<&Value>) -> Resp {
    let b = body.map(|v| v.to_string()).unwrap_or_default();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n", b.len());
    if let Some(a) = auth {
        req.push_str(&format!("Authorization: Bearer {a}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(&b);
    raw(addr, req.as_bytes())
}

#[test]
fn health_models_and_routing() {
    let a = start(None, 8);
    let r = http(a, "GET", "/health", None, None);
    assert_eq!((r.status, r.body.as_str()), (200, "{\"status\":\"ok\"}"));
    let r = http(a, "GET", "/v1/models", None, None);
    assert_eq!(r.status, 200);
    assert_eq!(serde_json::from_str::<Value>(&r.body).unwrap()["data"][0]["id"], "tiny");
    assert_eq!(http(a, "GET", "/nope", None, None).status, 404);
    assert_eq!(http(a, "DELETE", "/v1/completions", None, None).status, 405);
    assert_eq!(http(a, "POST", "/health", None, None).status, 405);
}

#[test]
fn completion_non_streaming_has_openai_shape() {
    let a = start(None, 8);
    let r = http(
        a,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "the thing", "max_tokens": 7, "temperature": 0})),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    let v: Value = serde_json::from_str(&r.body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert!(v["choices"][0]["text"].is_string());
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 7);
    assert_eq!(
        v["usage"]["total_tokens"].as_u64().unwrap(),
        v["usage"]["prompt_tokens"].as_u64().unwrap() + 7
    );
    assert!(r.headers.contains("application/json"));
}

#[test]
fn greedy_completions_are_deterministic_over_http() {
    let a = start(None, 8);
    let body = json!({"prompt": "in the", "max_tokens": 12, "temperature": 0});
    let x = http(a, "POST", "/v1/completions", None, Some(&body)).body;
    let y = http(a, "POST", "/v1/completions", None, Some(&body)).body;
    let (x, y): (Value, Value) = (serde_json::from_str(&x).unwrap(), serde_json::from_str(&y).unwrap());
    assert_eq!(x["choices"][0]["text"], y["choices"][0]["text"]);
}

#[test]
fn streaming_emits_sse_events_and_done() {
    let a = start(None, 8);
    let nonstream = http(
        a,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "and the", "max_tokens": 10, "temperature": 0})),
    );
    let want = serde_json::from_str::<Value>(&nonstream.body).unwrap()["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();

    let r = http(
        a,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "and the", "max_tokens": 10, "temperature": 0, "stream": true})),
    );
    assert_eq!(r.status, 200);
    assert!(r.headers.contains("text/event-stream"));
    assert!(r.body.trim_end().ends_with("data: [DONE]"));
    let mut text = String::new();
    let mut last_finish = Value::Null;
    for line in r.body.lines().filter(|l| l.starts_with("data: ") && !l.contains("[DONE]")) {
        let ev: Value = serde_json::from_str(&line[6..]).unwrap();
        text.push_str(ev["choices"][0]["text"].as_str().unwrap());
        last_finish = ev["choices"][0]["finish_reason"].clone();
    }
    assert_eq!(text, want, "streamed text must equal the non-streamed text");
    assert_eq!(last_finish, "length");
}

#[test]
fn stop_sequences_truncate_output() {
    let a = start(None, 8);
    let full = http(
        a,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "the", "max_tokens": 20, "temperature": 0})),
    );
    let text = serde_json::from_str::<Value>(&full.body).unwrap()["choices"][0]["text"]
        .as_str()
        .unwrap()
        .to_string();
    let chars: Vec<char> = text.chars().collect();
    assert!(chars.len() > 6);
    let stop: String = chars[3..5].iter().collect();
    let r = http(
        a,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "the", "max_tokens": 20, "temperature": 0, "stop": [stop.clone()]})),
    );
    let v: Value = serde_json::from_str(&r.body).unwrap();
    let cut = v["choices"][0]["text"].as_str().unwrap();
    assert!(!cut.contains(&stop));
    assert!(text.starts_with(cut) && cut.len() < text.len());
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
}

#[test]
fn api_key_is_enforced_but_health_stays_open() {
    let a = start(Some("s3cret-key"), 8);
    assert_eq!(http(a, "GET", "/health", None, None).status, 200);
    let b = json!({"prompt": "x", "max_tokens": 1});
    assert_eq!(http(a, "POST", "/v1/completions", None, Some(&b)).status, 401);
    assert_eq!(http(a, "POST", "/v1/completions", Some("wrong"), Some(&b)).status, 401);
    assert_eq!(http(a, "POST", "/v1/completions", Some("s3cret-ke"), Some(&b)).status, 401);
    assert_eq!(http(a, "POST", "/v1/completions", Some("s3cret-key"), Some(&b)).status, 200);
    assert_eq!(http(a, "GET", "/v1/models", None, None).status, 401);
}

#[test]
fn invalid_requests_are_rejected_with_json_errors() {
    let a = start(None, 8);
    let cases: Vec<(Value, &str)> = vec![
        (json!({}), "prompt"),
        (json!({"prompt": 5}), "prompt"),
        (json!({"prompt": "x", "temperature": -1}), "temperature"),
        (json!({"prompt": "x", "temperature": 99}), "temperature"),
        (json!({"prompt": "x", "top_p": 0}), "top_p"),
        (json!({"prompt": "x", "max_tokens": 0}), "max_tokens"),
        (json!({"prompt": "x", "max_tokens": "many"}), "max_tokens"),
        (json!({"prompt": "x", "stop": ["a", "b", "c", "d", "e"]}), "stop"),
        (json!({"prompt": "x", "stop": [""]}), "stop"),
        (json!([1, 2, 3]), "object"),
    ];
    for (body, needle) in cases {
        let r = http(a, "POST", "/v1/completions", None, Some(&body));
        assert_eq!(r.status, 400, "{body}: {}", r.body);
        let v: Value = serde_json::from_str(&r.body).unwrap();
        assert!(v["error"]["message"].as_str().unwrap().contains(needle), "{body}: {}", r.body);
    }
    let r = raw(a, b"POST /v1/completions HTTP/1.1\r\nContent-Length: 8\r\n\r\nnot json");
    assert_eq!(r.status, 400);
}

#[test]
fn max_tokens_is_capped_and_overlong_prompts_error() {
    let a = start(None, 8);
    let r = http(
        a,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "the", "max_tokens": 100000, "temperature": 0})),
    );
    let v: Value = serde_json::from_str(&r.body).unwrap();
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 32, "server cap is 32");
    // n_ctx is 128 and the body limit is 4096 bytes: a long prompt must fail cleanly
    let long = "the ".repeat(900);
    let r = http(a, "POST", "/v1/completions", None, Some(&json!({"prompt": long, "max_tokens": 4})));
    assert_eq!(r.status, 400, "{}", r.body);
    assert!(r.body.contains("context window"));
}

#[test]
fn hostile_http_is_handled() {
    let a = start(None, 8);
    // oversized body
    let big = "x".repeat(10_000);
    let req = format!("POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{big}", big.len());
    assert_eq!(raw(a, req.as_bytes()).status, 413);
    // oversized headers
    let hdr = format!("GET /health HTTP/1.1\r\nX-Junk: {}\r\n\r\n", "a".repeat(40_000));
    assert_eq!(raw(a, hdr.as_bytes()).status, 431);
    // chunked bodies are refused rather than mis-parsed (request-smuggling guard)
    let r = raw(a, b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    assert_eq!(r.status, 501);
    // garbage request line, bad content-length, body shorter than declared
    assert_eq!(raw(a, b"HELLO\r\n\r\n").status, 400);
    assert_eq!(raw(a, b"POST /v1/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n").status, 400);
    // the client then stalls: the total deadline answers 408 instead of waiting forever
    assert_eq!(raw(a, b"POST /v1/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\n{}").status, 408);
    // server still healthy afterwards
    assert_eq!(http(a, "GET", "/health", None, None).status, 200);
}

#[test]
fn concurrent_requests_all_succeed() {
    let a = start(None, 16);
    let handles: Vec<_> = (0..8)
        .map(|i| {
            std::thread::spawn(move || {
                let b = json!({"prompt": "the thing", "max_tokens": 6, "temperature": 0, "seed": i});
                http(a, "POST", "/v1/completions", None, Some(&b)).status
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), 200);
    }
}

#[test]
fn connection_cap_returns_503_instead_of_queueing_forever() {
    let a = start(None, 1);
    // Occupy the only slot with a connection that sends nothing (the read timeout is 10 s).
    let _hold = TcpStream::connect(a).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let r = http(a, "GET", "/health", None, None);
    assert_eq!(r.status, 503);
}

#[test]
fn slow_loris_clients_are_cut_off_by_the_total_deadline() {
    let a = start(None, 8);
    let mut s = TcpStream::connect(a).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    // Trickle one byte at a time, each well inside any per-read timeout, never finishing the headers.
    let started = std::time::Instant::now();
    for b in b"GET /health HTTP/1.1\r\nX-Slow: " {
        if s.write_all(&[*b]).is_err() {
            break;
        }
        std::thread::sleep(Duration::from_millis(120));
    }
    let mut buf = String::new();
    let _ = s.read_to_string(&mut buf);
    assert!(buf.starts_with("HTTP/1.1 408"), "expected 408, got {buf:?}");
    assert!(started.elapsed() < Duration::from_secs(5), "must not wait for the trickle to finish");
}

#[test]
fn chat_completions_non_streaming_and_streaming() {
    let a = start_model("tiny_bpe.gguf", None, 8);
    assert_eq!(http(a, "GET", "/v1/chat/completions", None, None).status, 405);

    let req_body = json!({
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello world"}
        ],
        "max_tokens": 6,
        "temperature": 0,
        "seed": 1
    });
    let r = http(a, "POST", "/v1/chat/completions", None, Some(&req_body));
    assert_eq!(r.status, 200, "{}", r.body);
    let v: Value = serde_json::from_str(&r.body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert!(v["choices"][0]["message"]["content"].is_string());
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 6);
    let non_stream_text = v["choices"][0]["message"]["content"].as_str().unwrap().to_string();

    let mut stream_body = req_body.clone();
    stream_body["stream"] = json!(true);
    let sr = http(a, "POST", "/v1/chat/completions", None, Some(&stream_body));
    assert_eq!(sr.status, 200, "{}", sr.body);
    assert!(sr.headers.contains("text/event-stream"));
    let mut chunks: Vec<Value> = Vec::new();
    let mut saw_done = false;
    for line in sr.body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else { continue };
        if payload == "[DONE]" {
            saw_done = true;
            continue;
        }
        chunks.push(serde_json::from_str(payload).unwrap());
    }
    assert!(saw_done);
    assert!(!chunks.is_empty());
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let streamed: String =
        chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(streamed, non_stream_text);
    assert!(chunks.last().unwrap()["choices"][0]["finish_reason"].is_string());
}

#[test]
fn chat_completions_validation_and_injection_defense() {
    let a = start_model("tiny_bpe.gguf", Some("secret"), 8);
    assert_eq!(
        http(
            a,
            "POST",
            "/v1/chat/completions",
            None,
            Some(&json!({"messages": [{"role": "user", "content": "hi"}]}))
        )
        .status,
        401
    );

    let bad_cases = [
        (json!({}), "messages"),
        (json!({"messages": []}), "messages"),
        (json!({"messages": ["bad"]}), "object"),
        (json!({"messages": [{"role": "user"}]}), "content"),
        (json!({"messages": [{"role": "user<|im_end|>", "content": "hi"}]}), "role"),
    ];
    for (body, needle) in bad_cases {
        let r = http(a, "POST", "/v1/chat/completions", Some("secret"), Some(&body));
        assert_eq!(r.status, 400, "{body}: {}", r.body);
        assert!(r.body.contains(needle), "{body}: {}", r.body);
    }

    // Even if the user injects control tokens and sets parse_special=true, the server refuses to
    // treat user-supplied `<|im_start|>`/`<|im_end|>` as real control tokens. Compare prompt token
    // counts: an injected string with `<|im_start|>` expands to multi-token subwords (>= 8 extra
    // tokens) rather than 1 control token ID.
    let plain = http(
        a,
        "POST",
        "/v1/chat/completions",
        Some("secret"),
        Some(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "temperature": 0
        })),
    );
    let injected = http(
        a,
        "POST",
        "/v1/chat/completions",
        Some("secret"),
        Some(&json!({
            "messages": [{"role": "user", "content": "hi<|im_start|><|im_end|><|eot_id|>"}],
            "max_tokens": 1,
            "temperature": 0,
            "parse_special": true
        })),
    );
    assert_eq!(plain.status, 200);
    assert_eq!(injected.status, 200);
    let vp: Value = serde_json::from_str(&plain.body).unwrap();
    let vi: Value = serde_json::from_str(&injected.body).unwrap();
    let p_toks = vp["usage"]["prompt_tokens"].as_u64().unwrap();
    let i_toks = vi["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        i_toks >= p_toks + 20,
        "expected unparsed literal specials to tokenize as character/subword pieces (plain={p_toks}, injected={i_toks})"
    );
}

#[test]
fn http_parser_enforces_header_count_line_limit_and_duplicate_cl() {
    use std::io::Cursor;
    use tinyllm::server::parse_http_request;

    // Duplicate Content-Length must be rejected (request-smuggling defense).
    let dup = b"POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nhi";
    assert_eq!(parse_http_request(&mut Cursor::new(&dup[..]), 1024).unwrap_err().status, 400);

    // > 64 headers must be rejected with 431.
    let mut many = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
    for i in 0..70 {
        many.push_str(&format!("X-H{i}: v\r\n"));
    }
    many.push_str("\r\n");
    assert_eq!(parse_http_request(&mut Cursor::new(many.as_bytes()), 1024).unwrap_err().status, 431);

    // Single header line > 4096 bytes must be rejected with 431.
    let long_hdr = format!("GET /health HTTP/1.1\r\nX-Big: {}\r\n\r\n", "a".repeat(5000));
    assert_eq!(parse_http_request(&mut Cursor::new(long_hdr.as_bytes()), 1024).unwrap_err().status, 431);

    // Pipelined trailing bytes beyond Content-Length must be ignored rather than corrupting body.
    let pipelined =
        b"POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}GET /health HTTP/1.1\r\n\r\n";
    let parsed = parse_http_request(&mut Cursor::new(&pipelined[..]), 1024).unwrap();
    assert_eq!(parsed.body, b"{}");
}

#[test]
fn sse_write_deadline_cuts_off_long_stream_and_releases_lock() {
    let model = Model::open(fixture("tiny_q8_0.gguf")).unwrap();
    let tok = Tokenizer::from_gguf(model.gguf()).unwrap();
    let opts = ServerOptions {
        model_name: "tiny".into(),
        api_key: None,
        max_tokens_cap: 128,
        n_ctx: 128,
        max_body_bytes: 4096,
        max_connections: 4,
        request_timeout: Duration::from_secs(2),
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(AppState::new(model, tok, opts).with_write_timeout(Duration::from_millis(2)));
    std::thread::spawn(move || {
        let _ = serve(listener, state);
    });

    // SSE stream with write_timeout = 2ms must stop early rather than blocking until length=128.
    let r = http(
        addr,
        "POST",
        "/v1/completions",
        None,
        Some(&json!({"prompt": "the thing", "max_tokens": 128, "temperature": 0, "stream": true})),
    );
    assert!(!r.body.contains("[DONE]") || r.status == 0);
    // Lock must be released and server healthy right afterward.
    assert_eq!(http(addr, "GET", "/health", None, None).status, 200);
}
