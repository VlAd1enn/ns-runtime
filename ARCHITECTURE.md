# System Architecture

**NS Runtime (Neural Systems ML)** is organized as a strictly acyclic **27-crate Rust workspace** (26 runtime/training/CLI crates + `xtask`). A single adaptive engine spans pure-CPU execution, constrained-VRAM hybrid offloading, and full NVIDIA CUDA acceleration without separate forks.

---

## 1. Crate Dependency Graph

```mermaid
flowchart TB
    NST["ns-train (nst CLI + Trainer + AutoTune)"] --> NN["ns-nn (+ LoRA/QLoRA)"]
    NST --> DATA["ns-data"]
    NST --> CKPT["ns-checkpoint"]
    NST --> GRAPH["ns-graph"]
    NST --> OPTIM["ns-optim (+ AdamW8)"]
    NST --> SCHED["ns-scheduler"]
    NST --> LOSS["ns-loss"]
    NST --> AMP["ns-amp"]
    NST --> PROF["ns-profiler (+ AutoTune)"]
    NST --> CUDA["ns-cuda (optional, 107 PTX kernels)"]
    NN --> AUTO["ns-autograd"]
    NN --> FMT["ns-formats"]
    NN --> QUANT["ns-quant (+ NS Quant v2)"]
    LOSS --> AUTO
    OPTIM --> AUTO
    CKPT --> FMT
    CKPT --> AMP
    CKPT --> DATA
    CKPT --> NN
    CKPT --> OPTIM
    DATA --> MEM["ns-memory (+ Planner v3)"]
    GRAPH --> AMP
    GRAPH --> MEM
    CLI["ns-cli (nsr, ns, ns_mcp, ns_acp, ns_lsp, ns_ipc)"] --> RT["ns-runtime (+ Speculative)"]
    CLI --> SRV["ns-server"]
    CLI --> CUDA
    FFI["ns-ffi (C / C++17 ABI)"] --> RT
    SRV --> RT
    RT --> MODEL["ns-model"]
    RT --> TOK["ns-tokenizer"]
    RT --> SAMP["ns-sampling"]
    RT --> FMT
    RT --> CUDA
    MODEL --> ATTN["ns-attention (+ Compressed/Paged/Prefix KV)"]
    MODEL --> CPU["ns-cpu (+ AVX-512/AVX2)"]
    MODEL --> CUDA
    MODEL --> FMT
    MODEL --> QUANT
    MODEL --> PROF
    ATTN --> CPU
    CPU --> QUANT
    CPU --> MEM
    FMT --> MEM
    FMT --> CORE["ns-core (no_std + alloc)"]
    TENS["ns-tensor"] --> CORE
    AUTO --> CORE
    AMP --> CORE
    CUDA --> CORE
```

---

## 2. Crate Responsibilities

### Shared Core & Compute Layer (8 Crates)

| Crate | Purpose | Highlights |
|---|---|---|
| `ns-core` | Primitives, configs, typed errors, RFC-8259 JSON, weight mappers | `DType` (`F32`/`F16`/`BF16`/`Q8_0`–`Q2_0`, 11 GGUF types), `no_std + alloc` verified |
| `ns-memory` | Zero-copy `mmap`, 64B-aligned buffers, scratch arenas, RSS tracker, Memory Planner v3 | Checked admission accounting, bounded pool leases, `MemoryBudget`, `AllocationPlan` |
| `ns-tensor` | Contiguous & strided tensors, broadcasting, views, log-probabilities | `Tensor`, `TensorView`, `TensorStorage` |
| `ns-profiler` | Zero-overhead-when-off profiler (JSON/CSV/Chrome Trace) & AutoTune | `Profiler`, `AutoTuneProfile`, `AutoTuneObjective` (`speed`/`memory`/`balanced`) |
| `ns-quant` | IEEE-754 RNE FP16/BF16, `NS Quant v2`, 11 GGUF formats, budget planner | `Q8_0`/`Q6_0`/`Q5_0`/`Q4_0`/`Q3_0`/`Q2_0`, sensitivity-aware `quantize-auto` |
| `ns-cpu` | Runtime-dispatched x86-64 AVX-512 / AVX2+FMA+F16C / scalar kernels & `ThreadPool` | Runtime `is_x86_feature_detected!`, direct NSM `Q6_0` SIMD, bounded prefill panels |
| `ns-cuda` | Optional NVIDIA CUDA backend via dynamic `nvcuda` + `cublas` + **107 PTX kernels** | Native BF16/FP16 activations, `O(S)` SRAM-tiled MMA attention, Fusion v3, `AdamW8`, CUDA Graphs, Hybrid `plan_v2` |
| `ns-attention` | Causal MHA/GQA/MQA, RoPE, Sliding Window, Compressed/Paged/Prefix KV-Cache | `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0` KV + FP32 recent ring, CoW `PagedKvCache`, bounded scratch pool |

### Native Training Framework Layer (10 Crates)

9 of the 10 training crates (`ns-autograd` through `ns-graph`) contain **zero `unsafe` code**; pure CPU-only `ns-train --no-default-features` contains **zero `unsafe` across the entire training stack**.

| Crate | Purpose |
|---|---|
| `ns-autograd` | Reverse-mode AD tape, 35+ ops, in-place mutation guard, finite-difference `gradcheck` |
| `ns-amp` | Mixed-precision policies (`FP32`/`BF16`/`FP16`) & dynamic `GradScaler` |
| `ns-scheduler` | 9 step-based and token-based learning-rate schedulers (`CosineWithWarmup`, etc.) |
| `ns-loss` | `CrossEntropyLoss`, `AssistantSftLoss`, Fused Chunked Linear CE, stable log-softmax |
| `ns-optim` | `AdamW`, block-wise 8-bit `AdamW8` (`-74.6%` optimizer VRAM), `Adam`, `Sgd`, `RmsProp` |
| `ns-nn` | Modular layers, `CausalLanguageModel`, `LoRA` & `QLoRA` (`Q4_0`/`Q8_0`), `NSLA` CRC32 adapters |
| `ns-data` | Deterministic lazy streaming dataset iterators (`uint16` CPT, SFT JSONL, DPO/GRPO pairs) |
| `ns-checkpoint` | Atomic crash-safe `NSK1` v3 checkpoints with strict pre-mutation restore & exact resume |
| `ns-graph` | Activation checkpointing (`GradCkpt`) & execution graph scheduling |
| `ns-train` | `nst` CLI, CPU/CUDA trainers, CUDA Graph training loop, SwiGLU recomputation, zero-Python export |

### Inference, Serving, FFI & CLI Layer (8 Crates + `xtask`)

| Crate | Purpose |
|---|---|
| `ns-formats` | Untrusted-data-hardened loaders & exporters: `GGUF` v2/v3, `SafeTensors`, `NSM1` (CRC32), `R5M1` |
| `ns-tokenizer` | Universal HuggingFace BPE/WordPiece/Unigram & native `R5TK` tokenizers |
| `ns-sampling` | Greedy, Top-K, Top-P, Min-P, temperature, repetition penalty, extreme-logit stability |
| `ns-model` | Universal decoder transformer (`Llama`, `Qwen2.5`/`3`, `Mistral`, `RustAI`), CPU & CUDA/Hybrid execution |
| `ns-runtime` | High-level `Model`, `Session`, model catalog, private prefix reuse, exact greedy `SpeculativeDecoder`, reasoning/retrieval/task-graph APIs |
| `ns-server` | Local-first HTTP/1.1 + SSE daemon (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/tokenize`, `/v1/detokenize`, named sessions, structured JSON validation, typed single-tool proposals) |
| `ns-ffi` | Stable C ABI (`neural_systems.h`) & C++17 RAII adapter (`neural_systems.hpp`) with `catch_unwind` FFI boundary |
| `ns-cli` | Binaries: `nsr` (inference/server/quantize/autotune), `ns` (unified local client + `ns memory` + shell completions), `ns_mcp`, `ns_acp`, `ns_lsp`, `ns_ipc` |
| `xtask` | Workspace CI, language/unsafe surface audit, differential parity runner, and portable ZIP packaging |

---

## 3. External Dependency & Dynamic Linking Policy

- **Core, Training, Inference, Server & FFI Crates (26 of 27 members):** **0 external Rust crates** — built strictly on Rust `core` / `alloc` / `std`.
- **Linux & macOS:** **0 external Rust crates** workspace-wide.
- **Windows (`ns-cli` only):** Uses `windows-sys` solely for Windows Named Pipe IPC (`ns_ipc`) and console `CTRL+C` shutdown signal registration.
- **Dynamic System Libraries:** Standard OS APIs (`kernel32.dll`/`psapi.dll` on Windows, `libc` on Unix), plus optional runtime-loaded NVIDIA Driver (`nvcuda.dll` / `libcuda.so.1`) and optional `cublas64_12.dll` / `libcublas.so.12` when compiled with `--features cuda`.

---

## 4. Memory Accounting Boundaries

NS Runtime explicitly distinguishes between logical and physical memory measurements:

| Metric | What It Measures |
|---|---|
| **Encoded model size** | Serialized `GGUF` / `SafeTensors` / `NSM1` / `R5M1` file bytes on disk |
| **Logical planner / tracker (`--ram-budget`, `--vram-budget`)** | Checked runtime allocations (weights, KV-cache, retained prefill scratch, bounded attention pool) |
| **Process RSS / CUDA allocator peak** | Observed OS working set and driver-allocated device memory |
