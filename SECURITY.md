# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` / `main` | Yes |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub's **Security -> Advisories -> Report a
vulnerability** workflow on this repository so maintainers can triage, reproduce, and coordinate
a fix before public disclosure.

Include as much of the following as possible:

- A minimal proof-of-concept input (crafted GGUF file, HTTP request, or MCP payload) and the
  command / flags used to run `tinyllm`.
- Operating system, CPU architecture, and Rust toolchain version (`rustc --version`).
- Observed impact (panic, out-of-bounds access, denial of service, authentication bypass, etc.).

## Scope and Threat Model

See [`docs/SECURITY_MODEL.md`](docs/SECURITY_MODEL.md) for `tinyllm`'s explicit trust boundaries
around GGUF parsing (`mmap`), quantized SIMD kernels (`#![forbid(unsafe_code)]` everywhere else),
HTTP/SSE connection and deadline caps, and stateless MCP `2026-07-28` origin/host checks.
