//! Integration tests for the `tinyllm` CLI binary (`src/main.rs`).
//! These shell out to the built `tinyllm` binary using the `CARGO_BIN_EXE_tinyllm`
//! cargo sets for integration tests, exercising the real command-line surface.

mod common;
use common::fixture;

use std::process::Command;

const FIXTURE: &str = "tiny_q8_0.gguf";

fn tinyllm_bin() -> std::path::PathBuf {
    std::env::var("CARGO_BIN_EXE_tinyllm")
        .map(std::path::PathBuf::from)
        .expect("CARGO_BIN_EXE_tinyllm is not set: the `tinyllm` bin target must be built")
}

fn tinyllm(args: &[&str]) -> std::process::Output {
    Command::new(tinyllm_bin()).args(args).output().expect("failed to spawn the `tinyllm` binary")
}

fn fixture_arg() -> String {
    fixture(FIXTURE).to_string_lossy().into_owned()
}

#[test]
fn info_reports_version_metadata_and_kernel() {
    let out = tinyllm(&["info", &fixture_arg()]);
    assert!(out.status.success(), "info failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("GGUF v"), "info should print the GGUF version");
    assert!(stdout.contains("kernels:"), "info should print the active kernel");
    let tensors_line =
        stdout.lines().find(|l| l.contains("tensors Q8_0:")).expect("info should list Q8_0 tensor counts");
    assert!(tensors_line.contains("MiB"), "tensor lines should report MiB");
}

#[test]
fn info_with_tensors_lists_each_tensor() {
    let out = tinyllm(&["info", "--tensors", &fixture_arg()]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.lines().any(|l| l.contains("Q8_0") && l.contains("[")),
        "--tensors should list per-tensor name, type and dims"
    );
}

#[test]
fn gen_emits_text_and_stats() {
    let out = tinyllm(&["gen", &fixture_arg(), "-p", "the thing is", "-n", "8", "--stats", "--seed", "1"]);
    assert!(out.status.success(), "gen failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stdout.trim().is_empty(), "gen should echo the prompt and emit generated text");
    assert!(stderr.contains("tok/s"), "gen --stats should report throughput");
    assert!(stderr.contains("kernels:"), "gen --stats should report the active kernel");
}

#[test]
fn tokenize_returns_json_array() {
    let out = tinyllm(&["tokenize", &fixture_arg(), "-p", "hello world", "--no-bos"]);
    assert!(out.status.success(), "tokenize failed: {}", String::from_utf8_lossy(&out.stderr));
    let ids: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("tokenize should emit a JSON value");
    assert!(ids.is_array(), "tokenize output should be a JSON array of ids");
    assert!(ids.as_array().unwrap().iter().all(|v| v.is_u64()), "every token id should be a number");
}

#[test]
fn greedy_is_deterministic_across_runs() {
    let fix = &fixture_arg();
    let run = |seed: &str| tinyllm(&["greedy", fix, "--ids", "1,2,3", "-n", "6", "--seed", seed]);
    let a = run("7");
    let b = run("7");
    assert!(
        a.status.success() && b.status.success(),
        "greedy should exit 0: {}",
        String::from_utf8_lossy(&b.stderr)
    );
    let payload: serde_json::Value = serde_json::from_slice(&a.stdout).expect("greedy should emit JSON");
    assert_eq!(payload["prompt"], serde_json::json!([1, 2, 3]));
    let generated = payload["generated"].as_array().expect("generated is an array");
    assert_eq!(generated.len(), 6, "greedy should emit exactly max_new_tokens ids");
    assert_eq!(
        String::from_utf8_lossy(&a.stdout),
        String::from_utf8_lossy(&b.stdout),
        "greedy output must be deterministic for the same seed"
    );
}

#[test]
fn missing_required_value_exits_non_zero() {
    let out = tinyllm(&["gen", &fixture_arg()]); // no -p <prompt>
    assert!(!out.status.success(), "gen without -p should fail");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("error:") || err.contains("missing -p"), "should report a clear error, got: {err}");
}

#[test]
fn nonexistent_model_exits_non_zero() {
    let out = tinyllm(&["info", "does-not-exist.gguf"]);
    assert!(!out.status.success(), "info on a missing model should fail");
}

#[test]
fn bench_json_emits_metrics() {
    let out = tinyllm(&["bench", &fixture_arg(), "--pp", "16", "--tg", "8", "--reps", "1", "--json"]);
    assert!(out.status.success(), "bench failed: {}", String::from_utf8_lossy(&out.stderr));
    let m: serde_json::Value = serde_json::from_slice(&out.stdout).expect("bench --json should emit JSON");
    for key in ["pp_tok_s", "tg_tok_s", "kernels", "threads", "repacked_bytes"] {
        assert!(m.get(key).is_some(), "bench json should include {key}");
    }
    assert!(m["pp_tok_s"].is_number() && m["tg_tok_s"].is_number(), "throughput fields should be numbers");
}

#[test]
fn gen_with_draft_model_matches_greedy_and_rejects_missing_draft() {
    let target = fixture_arg();
    let draft = fixture("tiny_q4_0.gguf").to_string_lossy().into_owned();
    let baseline = tinyllm(&["gen", &target, "-p", "the thing is", "-n", "12", "--temp", "0"]);
    assert!(baseline.status.success());

    let spec = tinyllm(&[
        "gen",
        &target,
        "--draft-model",
        &draft,
        "-p",
        "the thing is",
        "-n",
        "12",
        "--temp",
        "0",
        "--stats",
    ]);
    assert!(spec.status.success(), "draft gen failed: {}", String::from_utf8_lossy(&spec.stderr));
    assert_eq!(spec.stdout, baseline.stdout, "draft-model greedy stdout must equal baseline");
    let stderr = String::from_utf8_lossy(&spec.stderr);
    assert!(stderr.contains("spec:"), "expected spec stats on stderr, got: {stderr}");

    let bad = tinyllm(&["gen", &target, "--draft-model", "does-not-exist.gguf", "-p", "hi"]);
    assert!(!bad.status.success(), "missing draft model must exit non-zero");
}
