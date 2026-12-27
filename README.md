# Neural Systems ML / NS Runtime

[![CI](https://github.com/VlAd1enn/ns-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/VlAd1enn/ns-runtime/actions/workflows/ci.yml)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B%20(Edition%202024)-orange.svg)](https://www.rust-lang.org/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Workspace Crates](https://img.shields.io/badge/crates-27%20workspace%20members-informational.svg)](ARCHITECTURE.md)
[![GPU Kernels](https://img.shields.io/badge/PTX%20kernels-107%20pure%20PTX-76B900.svg)](docs/cuda-backend.md)

**Independent, Rust-First Machine Learning Training & Inference Platform**  
*Native CPU (AVX-512 / AVX2) + Dynamic NVIDIA CUDA/PTX Training (`nst`), Inference (`nsr`), Unified Local Client (`ns`), Protocol Adapters (`MCP`/`ACP`/`LSP`/`IPC`), Multi-Language SDKs & Editor Plugins.*

---

## Overview

**NS Runtime (Neural Systems ML)** is a standalone, unified Rust workspace for both **training** and **running** large language models without Python, PyTorch, `llama.cpp`, GGML, ONNX Runtime, Candle, or Burn.

- **Pure-Rust Compute Core:** 26 core/training/runtime/server/FFI/CLI crates + `xtask`. Zero external Rust crates across all core, training, runtime, server, and FFI crates (and 0 external crates on Linux/macOS; Windows `ns-cli` uses `windows-sys` for local Named Pipes & console signal hooks).
- **Zero-Toolkit NVIDIA CUDA Backend (`ns-cuda`):** Dynamically loads `nvcuda.dll` / `libcuda.so.1` and optional `cublas64_12.dll` / `libcublas.so.12` at runtime, JIT-compiling **107 embedded PTX kernels** with zero `nvcc` or CUDA Toolkit build dependency. Pure CPU-only builds compile zero CUDA code.
- **Native Training (`nst`):** Reverse-mode autograd, BF16/FP16 native mixed precision, `O(S)` SRAM-tiled online-softmax Ampere MMA attention, Training CUDA Graphs, block-wise 8-bit `AdamW8`, LoRA & QLoRA (`Q4_0`/`Q8_0`), DPO/GRPO adapter training, deterministic exact resume (`NSK1` v3), and direct zero-Python export to `NSM1` / `R5M1` / `SafeTensors`.
- **Universal Inference (`nsr`):** Runs **GGUF v2/v3** (11 quant types), **SafeTensors**, **NSM1** (`F32`/`F16`/`BF16`/`Q8_0`/`Q6_0`/`Q5_0`/`Q4_0`/`Q3_0`/`Q2_0`), and **R5M1** with built-in HuggingFace BPE/WordPiece/Unigram tokenizers, compressed/paged/prefix KV-cache (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`), hybrid CPU+GPU layer offloading, `NS AutoTune`, and exact greedy **Speculative Decoding** (`--draft-model`).
- **Local Daemon, Unified CLI & Ecosystem:** OpenAI-compatible local HTTP/SSE daemon (`nsr serve`), unified client (`ns`), stdio adapters for **MCP** (`ns_mcp`), **ACP** (`ns_acp`), **LSP** (`ns_lsp`), and local **Unix socket / Windows Named Pipe IPC** (`ns_ipc`), plus **C, C++17, Python, JS/TS, and LuaJIT SDKs** and **Vim / Neovim** integrations.

---

## Key Highlights & Benchmarks

Measured on **Windows 11 x64 | Intel Core i5-11400F (AVX-512) | NVIDIA RTX 3070 Laptop GPU (8 GiB VRAM, `sm_86`)** (`v0.21.0`):

### Training Throughput vs. PyTorch `2.14.1+cu126` (BF16 AMP + SDPA + Fused AdamW)

| Model | Configuration | PyTorch (tok/s) | **NS Runtime (tok/s)** | Speedup | PyTorch VRAM (`alloc/res`) | **NS VRAM** |
|---|---|---:|---:|---:|---:|---:|
| **RustAI-5M** | `BF16`, `4×512×2`, `AdamW` | 40,803 | **240,342** | **5.89×** | 412 / 480 MiB | **247 MiB** |
| **RustAI-25M** | `BF16`, `4×512×2`, `AdamW` | 29,781 | **84,704** | **2.84×** | 1,240 / 1,308 MiB | **839 MiB** |
| **RustAI-100M** | `BF16`, `4×1024×4`, `AdamW8` | 20,845 | **30,120** | **1.44×** | 4,748 / 5,080 MiB | **2,830 MiB** |
| **RustAI-100M** | `BF16`, `4×1024×4`, `GradCkpt + AdamW8` | 16,745 | **23,480** | **1.40×** | 2,349 / 2,548 MiB | **1,574 MiB** |
| **RustAI-100M** | `BF16`, `--vram-budget 1800M --auto-memory-plan` | — | **20,238** | — | — | **1,276 MiB** |
| **Full 3-Epoch SFT** | `1,236 steps` (`13,176` dialogs, zero Python) | 17,569 (`26m 31s`) | **29,005 (`13m 34s`)** | **1.95× wall** | 5,136 / 5,886 MiB | **3,393 MiB** |

### Inference Throughput & Capacity (8 GiB Laptop GPU & CPU)

| Model | Format | Mode | Decode (tok/s) | Peak VRAM |
|---|---|---|---:|---:|
| **RustAI-100M** (`Q8_0`) | `NSM1` | CUDA Full (`KV=Q4`, CUDA Graph) | **1,102.5** | **112 MiB** |
| **Qwen2.5-0.5B** (`BF16`) | `SafeTensors` | CUDA Full (`KV=F16`, Prefill `11,971 tok/s`) | **268.8** | 977 MiB |
| **Qwen2.5-0.5B** (`Q8_0`) | `GGUF` | CUDA Full (`KV=Q4`) | **390.7** | 654 MiB |
| **Qwen2.5-3B** (`Q4_K_M`) | `GGUF` | CUDA Full (`KV=Q8`) / CPU 6T | **72.6** / **9.3** | 2.04 GiB / 0 |
| **Qwen2.5-7B** (`Q4_K_M`, 7.62B) | `GGUF` | CUDA Full (`28/28`, `KV=Q8`) | **36.3** | **4.52 GiB** |
| **Qwen2.5-7B** (`Q4_K_M`, 7.62B) | `GGUF` | Hybrid (`20/28`) / CPU AVX-512 | **11.7** / **5.0** | 2.68 GiB / 0 |

---

## Quick Start

### Prerequisites

- **Rust `1.89+`** (Edition 2024, `rustfmt`, `clippy` via `rust-toolchain.toml`)
- **Optional (GPU):** Any NVIDIA GPU with a recent NVIDIA Driver (`nvcuda.dll` / `libcuda.so.1`). No CUDA Toolkit (`nvcc`) or Python required.

### Build

```bash
# Inference CLI suite (nsr, ns, ns_mcp, ns_acp, ns_lsp, ns_ipc) + Training CLI (nst) — CPU-only
cargo build --release -p ns-cli --no-default-features
cargo build --release -p ns-train --no-default-features

# Full build with HTTP/SSE server and dynamic NVIDIA CUDA + Hybrid GPU support
cargo build --release -p ns-cli --features cuda
cargo build --release -p ns-train

# C ABI shared library (ns_ffi.dll / libnc_ffi.so / libnc_ffi.dylib)
cargo build --release -p ns-ffi --no-default-features
```

### Inference & Local Server (`nsr` / `ns`)

```bash
# Inspect detected CPU SIMD capabilities & CUDA GPUs
./target/release/nsr doctor --cuda

# Run interactive chat or single-prompt generation (GGUF, SafeTensors, NSM1, R5M1)
./target/release/nsr chat Qwen2.5-7B-Instruct-Q4_K_M.gguf --backend cuda --kv-dtype q8 --max-ctx 2048
./target/release/nsr run model.gguf --backend cpu --prompt "Explain Rust ownership."

# Exact greedy speculative decoding
./target/release/nsr run qwen2.5-3b-q4_k_m.gguf --draft-model qwen2.5-0.5b-q4_k_m.gguf --draft-k 4 --backend cuda --temp 0

# Budget-aware quantization & empirical autotuning
./target/release/nsr quantize-auto model_fp32.bin --memory-budget 72M --output model_72m.nsm --eval
./target/release/nsr autotune model.gguf --backend cuda --objective balanced

# Start local OpenAI-compatible HTTP/SSE daemon (binds 127.0.0.1 by default)
./target/release/nsr serve model.gguf --host 127.0.0.1 --port 8080

# Unified local client (named sessions, streaming, snapshots, tokenization, scoped memory)
./target/release/ns ask --port 8080 "Summarize zero-cost abstractions in Rust."
./target/release/ns ask --port 8080 --session dev --stream "Continue with an example."
./target/release/ns tokenize --port 8080 "Hello Rust"
```

### Native Training (`nst`)

```bash
# Hardware diagnostics & VRAM memory planner
./target/release/nst doctor
./target/release/nst estimate --preset 100m --precision bf16 --micro-batch 4 --grad-accum 8 --seq-len 1024 --vram-budget 1800M --auto-memory-plan

# Training benchmark (CPU or CUDA)
./target/release/nst benchmark --preset 5m --backend cpu --seq-len 128
./target/release/nst benchmark --preset 100m --backend cuda --precision bf16 --optimizer adamw8
```

### Verification & Release Packaging (`xtask`)

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --no-default-features --features ns-cli/server -- -D warnings
cargo test --workspace --no-default-features --features ns-cli/server
cargo run -p xtask -- audit
cargo run -p xtask -- package   # Builds portable CPU, CUDA, and C/C++ SDK ZIPs into dist/
```

---

## Binaries, SDKs & Editor Integrations

| Component | Path | Description |
|---|---|---|
| **`nsr`** | `crates/ns-cli/src/main.rs` | Core inference, quantization, autotune, benchmark, and HTTP/SSE server CLI |
| **`nst`** | `crates/ns-train` | Native Rust training, LoRA/QLoRA, DPO/GRPO, checkpointing, and export CLI |
| **`ns`** | `crates/ns-cli/src/bin/ns.rs` | Unified local daemon client (named sessions, SSE streaming, snapshots, `ns memory`, shell completion) |
| **`ns_mcp` / `ns_acp` / `ns_lsp` / `ns_ipc`** | `crates/ns-cli/src/bin/` | Local stdio adapters for MCP, ACP v1, LSP, and Unix socket / Windows Named Pipe IPC |
| **C & C++17 SDK** | [`examples/c_sdk`](examples/c_sdk/README.md), [`examples/cpp_sdk`](examples/cpp_sdk/README.md) | Stable C ABI (`neural_systems.h`) and header-only RAII C++17 wrapper (`neural_systems.hpp`) |
| **Python SDK** | [`examples/python_sdk`](examples/python_sdk/README.md) | Zero-dependency `ctypes` binding to `ns_ffi` |
| **JavaScript / TypeScript SDK** | [`examples/javascript_sdk`](examples/javascript_sdk/README.md) | Zero-dependency Node 18+ ESM client with `.d.mts` types, SSE, structured JSON & typed tool proposals |
| **LuaJIT SDK** | [`examples/lua_sdk`](examples/lua_sdk/README.md) | Standalone LuaJIT FFI client over system `libcurl` |
| **Vim & Neovim Plugins** | [`integrations/vim`](integrations/vim/README.md), [`integrations/neovim`](integrations/neovim/README.md) | Async completion, code explain/refactor previews, and local bearer auth |

---

## Repository Structure

```text
ns-runtime/
├── crates/               # 26 Rust workspace crates (core, compute, training, inference, server, FFI, CLI)
├── xtask/                # Pure-Rust CI, language/unsafe audit, and portable archive packaging
├── examples/             # C, C++17, Python, JS/TS, and LuaJIT SDKs & smoke tests
├── integrations/         # Vim & Neovim plugins
├── docs/                 # Subsystem guides & Architectural Decision Records (docs/adr/)
├── ARCHITECTURE.md       # Workspace crate dependency graph & design overview
├── CHANGELOG.md          # Release & milestone history
├── CONTRIBUTING.md       # Contribution guidelines & engineering standards
└── SECURITY.md           # Local-first security model & vulnerability reporting
```

---

## Documentation

- **Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md) | [ADRs](docs/adr/)
- **Inference & Formats:** [Universal Inference](docs/universal-inference.md) | [GGUF](docs/gguf.md) | [SafeTensors](docs/safetensors.md) | [Tokenizers](docs/tokenizers.md) | [Quantization](docs/quantization.md) | [Advanced Quantization](docs/advanced-quantization.md) | [KV-Cache Compression](docs/kv-cache-compression.md)
- **GPU & Hybrid Compute:** [CUDA Backend](docs/cuda-backend.md) | [Hybrid Compute](docs/hybrid-compute.md)
- **Training:** [Training Engine](docs/training-engine.md) | [Training CLI](docs/training-cli.md) | [Training API](docs/training-api.md) | [Training Data](docs/training-data.md) | [Autograd](docs/autograd.md) | [Low-Memory Training & LoRA/QLoRA](docs/low-memory-training.md)
- **Server & Protocols:** [Server API](docs/server-api.md) | [MCP Stdio](docs/mcp-stdio.md) | [ACP Stdio](docs/acp-stdio.md) | [LSP Stdio](docs/lsp-stdio.md)

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
