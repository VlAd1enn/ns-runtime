# Security Policy

## Local-First Security Model

NC Runtime is designed as a **local-first, least-privilege** machine learning runtime and training framework.

### 1. Binary Model, Adapter & Checkpoint Loader Hardening (`nc-formats`, `nc-checkpoint`, `nc-nn`, `nc-data`)
- **Zero arbitrary code execution:** Loaders (`GGUF`, `SafeTensors`, `NCM1`, `R5M1`, `NCK1`, `NCLA`) treat all model, tokenizer, checkpoint, and dataset files strictly as untrusted data — no `pickle` or remote code execution paths exist.
- **Checked arithmetic & bounded parsing:** Tensor element counts, byte offsets, strides, and alignments use checked arithmetic (`checked_mul`/`checked_add`). JSON headers, metadata counts, and RFC-8259 parser depth (`max 64`) are bounded against OOM and stack-overflow DoS.
- **Integrity & pre-mutation validation:** Tensor slices are bounds-checked against file length; `NCM1`, `NCK1`, and `NCLA` verify IEEE CRC32 checksums on load. Strict checkpoint restore validates architecture, shapes, optimizer, and scaler states before mutating live weights.
- **Atomic writes:** Checkpoints and model exporters write to sibling temporary files, flush, and atomically rename.

### 2. Local Network & IPC Hardening (`nc-server`, `nc-cli`)
- **Loopback by default:** `ncr serve` binds to `127.0.0.1` by default. Binding to non-loopback addresses fails closed unless `--api-key` (`Authorization: Bearer <key>`) is explicitly configured.
- **Strict HTTP/1.1 ingress:** Enforces single valid `Host` authority, origin-form request targets, CRLF framing, duplicate singleton-header rejection, request/header size caps, absolute read deadlines (`408`), and connection/queue backpressure (`503`).
- **Explicit local IPC boundaries:** Unix domain sockets use owner-private directories; Windows Named Pipes use protected current-user DACLs with remote-client rejection.
- **No autonomous code execution:** Structured JSON outputs and typed single-tool proposals are strictly post-validated data; the runtime never executes shell commands or generated code.
- **Zero telemetry:** Prompts, corpora, and model outputs are never transmitted externally.

### 3. FFI & Unsafe Code Discipline
- `#![deny(unsafe_op_in_unsafe_fn)]` is enforced across all 27 workspace crates.
- All C ABI entry points in `nc-ffi` validate pointers/UTF-8/bounds and isolate panics via `catch_unwind`.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately via [GitHub Security Advisories](https://github.com/VlAd1enn/nc-runtime/security/advisories/new) with:
- A clear description of the vulnerability and affected crate/component
- Minimal reproduction steps or proof-of-concept input
- Any suggested mitigation or patch

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
