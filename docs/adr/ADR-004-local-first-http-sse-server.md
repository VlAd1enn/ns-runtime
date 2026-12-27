# ADR-004: Local-First Zero-Dependency HTTP/SSE Inference Server

- **Status:** Accepted
- **Date:** 2026-12-21
- **Context:** Section 18 specifies an OpenAI-compatible localhost HTTP/SSE inference server with `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/api/generate`, and `/metrics`, prioritizing local security and zero privacy leaks.
- **Decision:** Implement `ns-server` in pure Rust (`std::net::TcpListener` + isolated per-request `Session::reset()` + SSE streaming + Bearer authentication guard for non-localhost binds + body-size and timeout limits), keeping `ns-cli`'s `server` feature completely zero-dependency.
- **Consequences:**
  - Instant offline builds, tiny binary overhead (~110 KB), verified E2E tests (`server_e2e.rs`).
  - Migration to Tokio/Axum remains clean inside `crates/ns-server` when high-concurrency continuous batching is added in future releases.
