# Contributing to tinyllm

Thank you for helping improve `tinyllm`!

## Development Prerequisites

- Rust `1.75` or newer (tested on `stable`, MSRV `1.75`).
- Optional: Python 3.10+ with `numpy` and `gguf` for regenerating synthetic fixtures under
  `tests/fixtures/`.

## Workflow

1. Format and lint before pushing:
   ```bash
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo clippy --features mcp --all-targets -- -D warnings
   ```
2. Run the test suite:
   ```bash
   cargo test --release
   cargo test --release --features mcp
   ```
3. If modifying `src/gguf.rs`, `src/quant.rs`, `src/ops.rs`, `src/model.rs`, or `src/tokenizer.rs`,
   maintain numerical and semantic parity against the fixture reference suites (`tests/reference.rs`,
   `tests/k_quant.rs`, `tests/gguf_files.rs`) and verify `#![forbid(unsafe_code)]` boundaries are
   preserved (`docs/SECURITY_MODEL.md`).
4. Never weaken test tolerances or commit broken code. Update `CHANGELOG.md` and relevant files
   under `docs/` when adding user-visible behavior or changing measured performance numbers.

## Bug Reports

Please use the issue templates under `.github/ISSUE_TEMPLATE/` and include `tinyllm --version`,
command flags, OS/CPU details, and reproduction steps (or GGUF metadata summary via `tinyllm info`).
