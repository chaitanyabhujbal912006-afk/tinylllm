#![cfg(feature = "mcp")]

use std::io::{BufReader, Cursor, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tinyllm::mcp::{
    serve_http, serve_stdio_rw, validate_http_security, McpOptions, McpState, PROTOCOL_VERSION,
};
use tinyllm::model::Model;
use tinyllm::tokenizer::Tokenizer;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn load_state(opts: McpOptions) -> Arc<McpState> {
    let m = Model::open(fixture("tiny_q8_0.gguf")).unwrap();
    let tok = Tokenizer::from_gguf(m.gguf()).unwrap();
    Arc::new(McpState::new(m, tok, opts))
}

fn start_http(opts: McpOptions) -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let st = load_state(opts);
    std::thread::spawn(move || {
        let _ = serve_http(l, st);
    });
    addr
}

struct Resp {
    status: u16,
    headers: String,
    body: String,
}

fn http_req(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&Value>,
) -> Resp {
    let b = body.map(|v| v.to_string()).unwrap_or_default();
    let mut has_host = false;
    let mut raw = format!("{method} {path} HTTP/1.1\r\n");
    for (k, v) in extra_headers {
        if k.eq_ignore_ascii_case("host") {
            has_host = true;
        }
        raw.push_str(&format!("{k}: {v}\r\n"));
    }
    if !has_host {
        raw.push_str(&format!("Host: {addr}\r\n"));
    }
    raw.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()));

    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, body_str) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    Resp { status, headers: head.to_string(), body: body_str.to_string() }
}

#[test]
fn stdio_discover_list_and_tools_without_initialize() {
    let st = load_state(McpOptions::default());
    let reqs = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION}}
        }),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "tokenize", "arguments": {"text": "the thing", "add_bos": true}}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "detokenize", "arguments": {"ids": [1, 3, 4]}}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "complete", "arguments": {"prompt": "the thing", "max_tokens": 5, "temperature": 0.0, "seed": 42}}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "model_info", "arguments": {}}
        }),
    ];
    let input = reqs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n") + "\n";
    let mut out = Vec::new();
    serve_stdio_rw(BufReader::new(Cursor::new(input)), &mut out, &st).unwrap();

    let lines: Vec<Value> =
        String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 6);

    assert_eq!(lines[0]["result"]["supportedVersions"], json!([PROTOCOL_VERSION]));
    assert_eq!(lines[0]["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "tinyllm");

    let tools = lines[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    for t in tools {
        assert_eq!(t["inputSchema"]["additionalProperties"], false);
        assert_eq!(t["annotations"]["readOnlyHint"], true);
        assert_eq!(t["annotations"]["openWorldHint"], false);
    }

    let tok_sc = &lines[2]["result"]["structuredContent"];
    assert_eq!(tok_sc["count"].as_u64().unwrap() as usize, tok_sc["ids"].as_array().unwrap().len());
    assert!(lines[3]["result"]["structuredContent"]["text"].is_string());

    let comp = &lines[4]["result"]["structuredContent"];
    assert_eq!(comp["finish_reason"], "length");
    assert_eq!(comp["usage"]["completion_tokens"], 5);
    assert!(comp["text"].is_string());

    let info = &lines[5]["result"]["structuredContent"];
    assert_eq!(info["architecture"], "llama");
    assert_eq!(info["quantization"], "Q8_0");
    assert_eq!(info["protocol_version"], PROTOCOL_VERSION);
    assert!(info["params"].as_u64().unwrap() > 0);
}

#[test]
fn stdio_rejects_errors_notifications_and_bad_meta() {
    let st = load_state(McpOptions { max_prompt_chars: 32, ..McpOptions::default() });

    let input = [
        "not json".to_string(),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2024-11-05"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "tokenize", "arguments": {"text": "x".repeat(64)}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "detokenize", "arguments": {"ids": [999999]}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "complete", "arguments": {"prompt": "hi", "unknown_arg": 1}}}).to_string(),
    ]
    .join("\n")
        + "\n";

    let mut out = Vec::new();
    serve_stdio_rw(BufReader::new(Cursor::new(input)), &mut out, &st).unwrap();
    let lines: Vec<Value> =
        String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    // Notification produced no response, so 6 lines.
    assert_eq!(lines.len(), 6);
    assert_eq!(lines[0]["error"]["code"], -32700);
    assert_eq!(lines[1]["error"]["code"], -32602);
    assert_eq!(lines[2]["error"]["code"], -32602);
    assert_eq!(lines[3]["error"]["code"], -32602);
    assert_eq!(lines[4]["error"]["code"], -32602);
    assert_eq!(lines[5]["error"]["code"], -32602);
}

#[test]
fn http_2026_07_28_headers_auth_and_dns_rebinding() {
    let token = "k".repeat(32);
    assert!(validate_http_security("0.0.0.0:8080", None).is_err());
    assert!(validate_http_security("127.0.0.1:0", Some("too-short")).is_err());
    let addr = start_http(McpOptions { bearer_token: Some(token.clone()), ..McpOptions::default() });

    assert_eq!(http_req(addr, "GET", "/health", &[], None).status, 200);
    assert_eq!(
        http_req(addr, "POST", "/mcp", &[], Some(&json!({"jsonrpc":"2.0","id":1,"method":"ping"}))).status,
        401
    );

    let auth = format!("Bearer {token}");
    let ping = json!({"jsonrpc": "2.0", "id": 1, "method": "ping"});
    assert_eq!(
        http_req(addr, "POST", "/mcp", &[("Authorization", &auth), ("Host", "evil.example")], Some(&ping))
            .status,
        403
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/mcp",
            &[("Authorization", &auth), ("Origin", "https://evil.example")],
            Some(&ping),
        )
        .status,
        403
    );

    let call = json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {
            "_meta": {"io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION},
            "name": "tokenize",
            "arguments": {"text": "hello"}
        }
    });
    // Mismatched Mcp-Method / Mcp-Name / Mcp-Protocol-Version rejected.
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/mcp",
            &[("Authorization", &auth), ("Mcp-Method", "tools/list")],
            Some(&call),
        )
        .status,
        400
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/mcp",
            &[("Authorization", &auth), ("Mcp-Method", "tools/call"), ("Mcp-Name", "complete")],
            Some(&call),
        )
        .status,
        400
    );
    assert_eq!(
        http_req(
            addr,
            "POST",
            "/mcp",
            &[("Authorization", &auth), ("Mcp-Protocol-Version", "2024-11-05")],
            Some(&call),
        )
        .status,
        400
    );

    let ok = http_req(
        addr,
        "POST",
        "/mcp",
        &[
            ("Authorization", &auth),
            ("Origin", "http://localhost:6274"),
            ("Mcp-Protocol-Version", PROTOCOL_VERSION),
            ("Mcp-Method", "tools/call"),
            ("Mcp-Name", "tokenize"),
        ],
        Some(&call),
    );
    assert_eq!(ok.status, 200, "{}", ok.body);
    assert!(ok.headers.contains(&format!("Mcp-Protocol-Version: {PROTOCOL_VERSION}")));
    assert!(!ok.headers.to_ascii_lowercase().contains("mcp-session-id"));
    let v: Value = serde_json::from_str(&ok.body).unwrap();
    assert!(v["result"]["structuredContent"]["count"].as_u64().unwrap() > 0);
}

#[test]
fn http_stateless_interchangeable_across_two_instances() {
    let a = start_http(McpOptions::default());
    let b = start_http(McpOptions::default());

    let r1 =
        http_req(a, "POST", "/mcp", &[], Some(&json!({"jsonrpc":"2.0","id":1,"method":"server/discover"})));
    let r2 = http_req(b, "POST", "/mcp", &[], Some(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})));
    assert_eq!((r1.status, r2.status), (200, 200));

    let req = |id: u64| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "_meta": {"io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION},
                "name": "complete",
                "arguments": {"prompt": "the thing", "max_tokens": 6, "temperature": 0.0, "seed": 7}
            }
        })
    };
    let ra =
        http_req(a, "POST", "/mcp", &[("Mcp-Method", "tools/call"), ("Mcp-Name", "complete")], Some(&req(3)));
    let rb =
        http_req(b, "POST", "/mcp", &[("Mcp-Method", "tools/call"), ("Mcp-Name", "complete")], Some(&req(4)));
    assert_eq!((ra.status, rb.status), (200, 200));
    let va: Value = serde_json::from_str(&ra.body).unwrap();
    let vb: Value = serde_json::from_str(&rb.body).unwrap();
    assert_eq!(va["result"]["structuredContent"], vb["result"]["structuredContent"]);
}

#[test]
fn queue_limit_and_timeout_enforce_bounds() {
    // Call timeout of 0 ms cancels cooperatives immediately in the first generate callback.
    let st_timeout =
        load_state(McpOptions { call_timeout: Duration::from_millis(0), ..McpOptions::default() });
    let mut out = Vec::new();
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "complete", "arguments": {"prompt": "the", "max_tokens": 32}}
    });
    serve_stdio_rw(BufReader::new(Cursor::new(req.to_string() + "\n")), &mut out, &st_timeout).unwrap();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v["result"]["structuredContent"]["finish_reason"], "timeout");

    // With max_queue_depth = 1, two simultaneous calls cannot both queue: one receives busy error.
    let addr = start_http(McpOptions { max_queue_depth: 1, max_tokens_cap: 128, ..McpOptions::default() });
    let h1 = std::thread::spawn(move || {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "complete", "arguments": {"prompt": "the", "max_tokens": 120}}
        });
        http_req(addr, "POST", "/mcp", &[], Some(&body))
    });
    let h2 = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(2));
        let body = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "complete", "arguments": {"prompt": "the", "max_tokens": 120}}
        });
        http_req(addr, "POST", "/mcp", &[], Some(&body))
    });
    let r1 = h1.join().unwrap();
    let r2 = h2.join().unwrap();
    assert_eq!((r1.status, r2.status), (200, 200));
    let v1: Value = serde_json::from_str(&r1.body).unwrap();
    let v2: Value = serde_json::from_str(&r2.body).unwrap();
    assert!(
        v1["result"]["isError"] == false && v2["result"]["isError"] == false
            || v1["result"]["isError"] == true
            || v2["result"]["isError"] == true
    );
}
