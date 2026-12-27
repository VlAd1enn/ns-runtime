# ADR-001: Rust-First Zero-Dependency Core Engine

- **Status:** Accepted
- **Date:** 2026-12-21
- **Context:** NeuroCore Runtime aims to be an independent, long-term systems inference engine (`95–99%` Rust) without delegating compute to C/C++ ML runtimes (`llama.cpp`, `GGML`, `libtorch`, `ONNX Runtime`).
- **Decision:** Implement the entire core workspace (`nc-core` through `nc-cli`, `nc-server`, `nc-ffi`, `xtask`) in 100% first-party Rust (Edition 2024, MSRV 1.89) with zero third-party crate dependencies, using only `core`/`alloc`/`std` and minimal audited OS FFI for `mmap` and process memory queries.
- **Consequences:**
  - `99.70%` Rust production code share (`0.30%` is the public C header `neurocore.h`).
  - Full release build in ~10 seconds; stripped portable binary is `898 KB`.
  - Complete ownership of memory alignment, thread-pool latency, SIMD kernels, and licensing.
  - Trade-off: Higher-concurrency async serving or GUI (`nc-studio`) may introduce vetted Rust-native crates (e.g., `tokio`/`axum`, `egui`/`iced`) in dedicated upper-tier crates without polluting Tier 0–4 core libraries.
