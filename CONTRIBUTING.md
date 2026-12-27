# Contributing to NS Runtime

Thank you for your interest in contributing to **NS Runtime (Neural Systems ML)**!

## Engineering Standards

1. **Rust-first & minimal dependencies:** Production runtime, training, server, and FFI crates are written in stable Rust (Edition 2024, MSRV `1.89`) with zero external compute frameworks (`llama.cpp`, GGML, libtorch, ONNX, Python, etc.). Do not add new third-party crates without strong justification.
2. **Correctness first:** Every new compute kernel, backward op, or quantization format must be verified against a scalar CPU reference implementation (including odd/unaligned tensor shapes and numerical edge cases).
3. **Zero panics on untrusted input:** Never use `.unwrap()` or `.expect()` on file I/O, binary headers, network requests, or CLI arguments. Return typed errors from `ns-core`.
4. **Explicit `unsafe` hygiene:** `#![deny(unsafe_op_in_unsafe_fn)]` is enforced workspace-wide. Training crates `ns-autograd` through `ns-graph` and CPU-only `ns-train --no-default-features` must remain `0` unsafe. Every `unsafe` block must carry a `// SAFETY:` invariant comment.
5. **CPU-only portability:** Avoid `target-cpu=native` in portable builds; gate x86 SIMD paths behind runtime `is_x86_feature_detected!` with safe scalar fallbacks. CPU-only targets must build cleanly without CUDA drivers or toolkits.

## Pre-PR Verification Checklist

Run the following checks from the repository root before submitting a pull request:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --no-default-features --features ns-cli/server -- -D warnings
cargo check -p ns-core --no-default-features
cargo check -p ns-cli --no-default-features
cargo check -p ns-train --no-default-features
cargo test --workspace --no-default-features --features ns-cli/server
cargo run -p xtask -- audit
```

If you have an NVIDIA GPU and modified CUDA code, also run:

```bash
cargo clippy --workspace --all-targets --features ns-cli/cuda -- -D warnings
cargo run -p xtask -- parity
```

## Licensing

By submitting a contribution, you agree that your contribution will be dual-licensed under **MIT OR Apache-2.0**, matching the repository license.
