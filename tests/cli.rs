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
    Command::new(tinyllm_bin())
        .args(args)
        .output()
        .expect("failed to spawn the `tinyllm` binary")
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
    let tensors_line = stdout
        .lines()
        .find(|l| l.contains("tensors Q8_0:"))
        .expect("info should list Q8_0 tensor counts");
    assert!(tensors_line.contains("MiB"), "tensor lines should report MiB");
}

#[test]
fn info_with_tensors_lists_each_tensor() {
    let out = tinyllm(&["info", "--tensors", &fixture_arg()]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.lines().any(|l| l.contains("Q8_0") && l.contains("[")),
        "--tensors should list per-tensor name, type and dims");
}
