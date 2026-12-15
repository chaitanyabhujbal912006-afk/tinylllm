# Decisions and discrepancies

Record of choices where reality differed from the plan, and where a
dependency or tooling choice needed justification (AGENT_PROMPTS.md rules 2 and 5).
Dates are the date the decision was recorded.

## 2026-12-15 — Windows verification harness (`tools/verify_against_llamacpp.ps1`)

Discrepancy: the canonical harness `tools/verify_against_llamacpp.sh` assumes a
POSIX shell, `g++`, `python3`, and `-Wl,-rpath` linking. On Windows 11 / MSVC
none of those hold, so the script cannot run as written.

Decision: keep the `.sh` harness as the canonical POSIX version and add a
Windows counterpart, `tools/verify_against_llamacpp.ps1`, that performs the
same three-way comparison (tinyllm vs NumPy reference vs llama.cpp, synthetic
fixtures f32/f16/q8_0/q4_0/qwen2_f32, plus the tokenizer comparison):

- builds `llamacpp_logits.exe` with MSVC `cl` via `vcvars64.bat`
  (`$env:VCVARS64` overrides the default VS2022 Community path),
- links the built `llama.lib` / `ggml*.lib` from `$env:LLAMACPP_DIR\build`,
- invokes the logits tool through `cmd /c "... 2>..."` instead of PowerShell
  stderr redirection, which hung/timed out when capturing the tool's stderr
  (native-command stderr redirection in Windows PowerShell 5.1), and
- writes JSON captures with `[IO.File]::WriteAllText` instead of `>` because
  PowerShell redirection produces UTF-16 output.

No new dependencies were added for this; it uses only cargo, Python
(NumPy + `gguf`), MSVC, and an already-built llama.cpp checkout.

Re-running this harness on 2026-12-15 (Windows 11, x86-64 AVX2) passes:
f32 max_abs 6.798e-06, f16 4.531e-06, q8_0 2.383e-07, q4_0 2.346e-07,
qwen2_f32 5.606e-06 vs llama.cpp at `--atol 1e-4 --rtol 1e-4`; tokenizer
54/54 identical. See `docs/VERIFICATION.md`.
