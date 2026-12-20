# Items Requiring Target Hardware or Human Action

This file tracks hardware-specific code paths and operational checks that could not be
executed on the local development host (Windows 11, x86-64 Intel Core i7-13620H). Do not
mark any item below as verified until run on matching hardware.

## Untested SIMD Paths (`src/quant.rs`)

- **`avx512` (`avx512vnni`)**: Implemented for `dot4_q8_0_q8_0`, `dot4_q4_0_q8_0`,
  `dot_packed4_q8_0_q8_0`, and `dot_packed4_q4_0_q8_0` behind `#[cfg(tinyllm_avx512)]`
  (Rust >= 1.89) and runtime `is_x86_feature_detected!("avx512vnni")`. The local CPU
  (`i7-13620H`) does not implement AVX-512, so execution is **untested locally**.
  Verify on an AVX-512 VNNI host (Ice Lake / Sapphire Rapids / Zen 4+) with:
  ```bash
  cargo test --release -p tinyllm avxvnni_and_avx512_match_scalar
  ```
- **`neon` + `dotprod` (`vdotq_s32`)**: Implemented for `Q8_0`, `Q4_0`, `F32`, `F16`, and
  repacked `Q8_0`/`Q4_0` under `#[cfg(target_arch = "aarch64")]` (with `vdotq_s32` gated on
  Rust >= 1.98 + `is_aarch64_feature_detected!("dotprod")`). Not executed on Windows
  x86-64 locally; covered by the `macos-14` (`aarch64`) job in `.github/workflows/ci.yml`
  or locally on Apple Silicon / Linux ARM64 with:
  ```bash
  cargo test --release -p tinyllm neon_kernels_match_scalar
  ```

## Verified Locally on `i7-13620H`

- **`avxvnni` (`_mm256_dpbusd_avx_epi32`, `Q4_0` decode)**: Executed and verified against scalar
  and end-to-end tests (`kernels=avxvnni`). `Q8_0` and `dot2x4` prefill intentionally stay on
  `avx2` because AVX2 `dot2x4` prefill outperformed `avxvnni` on Raptor Lake and matches
  `llama.cpp` AVX2 reference semantics on `Q8_0`.

## Fuzzing, Sanitizers, and Static Audits (Linux / Nightly Required)

The repository includes `fuzz/` targets (`gguf_parse`, `tokenizer_roundtrip`, `sampler_input`,
`http_request`) and seed corpora under `fuzz/corpus/`, plus in-tree deterministic corpus and
mutation tests in `tests/fuzz_regressions.rs` (which run on `cargo test --release`). Full
libFuzzer campaigns, Miri UB checks, and unsafe crate audits require `cargo-fuzz`, `cargo-geiger`,
and `nightly` + `miri` (not installed locally / blocked by offline TLS in this environment):

```bash
# Run each fuzz target for 10 minutes on Linux/macOS with clang + libFuzzer:
cargo +nightly fuzz run gguf_parse -- -max_total_time=600
cargo +nightly fuzz run tokenizer_roundtrip -- -max_total_time=600
cargo +nightly fuzz run sampler_input -- -max_total_time=600
cargo +nightly fuzz run http_request -- -max_total_time=600

# Run Miri on unsafe GGUF / quant kernel unit tests:
cargo +nightly miri test --lib gguf:: quant::

# Verify zero unsafe outside gguf and quant across tinyllm + inspect dependencies:
cargo geiger --all-features
```

## Release & Repository Operational Checklist (Human Action)

- **GitHub Security Advisories:** Enable **Settings -> Code security -> Private vulnerability reporting**
  so the workflow referenced in [`SECURITY.md`](../SECURITY.md) is live (and optionally add a
  dedicated security contact email to `SECURITY.md`).
- **`cargo-deny` / `cargo-audit` in CI:** Both tools require online crates.io advisory DB fetches
  and could not execute locally behind the corporate/sandbox TLS root; confirm the `security` job
  in `.github/workflows/ci.yml` passes green on GitHub Actions.
- **Release Tag & crates.io Publish:** Creating `.github/workflows/release.yml` runs
  `cargo publish --dry-run --locked` and uploads signed (`attest-build-provenance`) binaries +
  `SHA256SUMS.txt` on any `v*.*.*` tag. When ready for the first release:
  ```bash
  git tag -a v0.1.0 -m "tinyllm v0.1.0"
  git push origin v0.1.0
  # Optional, once a crates.io API token is configured:
  cargo publish --locked
  ```
