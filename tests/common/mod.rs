#![allow(dead_code)]
use std::path::PathBuf;

pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

pub const MODELS: &[&str] =
    &["f32", "f16", "q8_0", "q4_0", "qwen2_f32", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k"];

/// Unique temp path for files a test needs to write.
pub fn temp_path(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("tinyllm-test-{}-{}-{:?}", tag, std::process::id(), std::thread::current().id()));
    p
}

/// Tiny deterministic generator for fuzz-style tests.
pub struct Lcg(pub u64);
impl Lcg {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}
