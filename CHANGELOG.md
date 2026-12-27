# Changelog

All notable changes to **NS Runtime (Neural Systems ML)** are documented in this file.

## [Unreleased]

### Added
- **Unified Local Client (`ns`):** Bounded local daemon client supporting named sessions (`--session`), SSE streaming, explicit transcript snapshot export/restore, `ns memory` immutable local snapshots, resident `ns tokenize` / `ns detokenize`, and static shell completion (`ns completion`).
- **Local Protocol & IPC Adapters:** Standalone stdio binaries for **MCP** (`ns_mcp`, 2025-11-25 & stateless 2026-07-28), **ACP v1** (`ns_acp`), **LSP** (`ns_lsp`), and local **Unix domain socket / Windows Named Pipe IPC** (`ns_ipc`).
- **Multi-Language SDKs & Editor Plugins:** Header-only C++17 RAII SDK (`neural_systems.hpp`), zero-dependency Python `ctypes` SDK, Node 18+ ESM JavaScript/TypeScript SDK (`.d.mts`, SSE, structured JSON & typed single-tool proposals), standalone LuaJIT FFI SDK, plus **Vim** and **Neovim** editor integrations.
- **Structured Outputs & Tool Proposals (`ns-server`):** Strict non-streaming JSON / JSON-Schema post-validation (`422` on mismatch) and bounded single-tool typed proposal & continuation protocol.
- **Exact Deterministic Training Resume:** Versioned `NSK1` v3 snapshots with deterministic lazy batch iterators for bitwise-exact SFT and CPT resume (`--exact-resume`, `--stop-at-step`), plus opt-in SwiGLU recomputation (`--recompute-swiglu-output`) and DPO/GRPO LoRA adapter routes.
- **CPU & Memory Optimizations:** Direct ISA-gated `NSM1` `Q6_0` AVX2/FMA SIMD kernels, adaptive bounded prefill panels, private session CPU F32 prefix reuse, coherent checked memory tracking, and bounded active/idle attention scratch pool leases.

### Fixed
- Hardened HTTP/1.1 framing in `ns-server`: strict origin-form / CRLF validation, duplicate critical header rejection, absolute read deadlines (`408` with bounded half-close/discard), and busy-reload preservation of parked sessions.
- Hardened GGUF/NSM1 geometry, RoPE policy, FP32 angle overflow checks, `R5M1` pre-allocation extent checks, HF ranked BPE `ignore_merges`, extreme-logit numerical stability in softmax/CE/min-p, CUDA allocator atomic admission/rollback, and CUDA model graph submission exclusion/cleanup.
- Graceful OS signal shutdown handling (`SIGINT`/`SIGTERM` on Unix, console ctrl handler on Windows) for `nsr serve`.

## [0.21.0] — 2026-12-22

- **LoRA & QLoRA (`ns-nn`):** Added `LoraConfig`, `LoraLinear`, `QLoraLinear` (`Q4_0`/`Q8_0` frozen base weights + FP32 adapters), `LoraTransformer`, lossless weight merge, and CRC32-verified standalone `NSLA` adapter persistence.
- **Exact Greedy Speculative Decoding (`ns-runtime`, `ns-cli`):** Added `SpeculativeDecoder` (`--draft-model`, `--draft-k`) with exact acceptance/rejection, bonus token emission, and `KvCache::truncate` rollback.
- **Release Pipeline (`xtask`):** Added portable CPU, CUDA, and SDK ZIP packaging and isolated verification.

## [0.20.0] — 2026-12-22

- **Training Benchmarks v4:** Outperformed PyTorch `2.14.1+cu126` (BF16 AMP + SDPA + Fused AdamW) by `1.12×–6.01×` across all 13 tested CUDA configurations with up to `-44.3%` VRAM reduction.
- **Full 3-Epoch `RustAI-100M` SFT:** Completed 1,236 optimizer steps end-to-end with zero Python at `29,005 tok/s` (`13m 34s` wall clock, `1.95×` faster than PyTorch) with zero-Python export to `FP32`/`BF16`/`Q8_0`/`Q4-mixed`.

## [0.19.0] — 2026-12-22

- Added hardware-keyed **`NS AutoTune`** (`nsr autotune`, `nst autotune`), **Hybrid Compute v2** (`CudaExecutionPlan::plan_v2`), CPU prefetch/int-dot optimizations, and experimental pure-PTX `NsNativeGemm`.
- Fixed Stream-0 H2D synchronization race in multi-token quantized CUDA prefill.
- Verified interactive **`Qwen2.5-7B-Instruct Q4_K_M`** (`7.62B`) on an 8 GiB GPU (`36.3 tok/s` full GPU, `11.7 tok/s` hybrid, `5.0 tok/s` CPU AVX-512).

## [0.18.0] — 2026-12-22

- Added **`NS Quant v2`** (`Q6_0`, `Q5_0`, `Q3_0`, `Q2_0`, sensitivity-aware `nsr quantize-auto`).
- Added compressed KV-cache (`F16`/`BF16`/`Q8_0`/`Q4_0` + recent FP32 ring), `PagedKvCache` (CoW), `PrefixCache`, and 8-warp Flash-Decoding PTX attention.

## [0.17.0] — 2026-12-22

- Added **Memory Planner v3** (`--vram-budget`, `--auto-memory-plan`) and block-wise 8-bit **`AdamW8`** (`-74.6%` optimizer VRAM).

## [0.16.0] — 2026-12-22

- Added `PinnedHostBuffer` async DMA, 1-launch Multi-Tensor Fusion v3 PTX kernels (`GradNorm`/`AdamW`/`ZeroGrad`), vectorized decode GEMV, and Training CUDA Graphs.

## [0.15.0] — 2026-12-22

- Added `O(S)` SRAM-tiled online-softmax attention (20 pure-PTX kernels, `sm_70` FP32 + `sm_80` Ampere MMA `BF16`/`FP16` forward & backward with GQA support).

## [0.14.0] — 2026-12-22

- Added native 2-byte `BF16`/`FP16` activation storage and 13 native half-precision PTX kernels (`ns-cuda` v3).

## [0.13.0] — 2026-12-22

- Complete 10-crate native Rust training framework (`ns-autograd` through `ns-train` + `nst` CLI) with dynamic cuBLAS Tensor Core GEMM and zero-Python training-to-inference export.

## [0.1.0] – [0.12.0] — 2026-12-21..22

- Initial core tensor, aligned memory/mmap, AVX-512/AVX2 CPU SIMD backend, `NSM1` format, `GGUF` v2/v3 & `SafeTensors` loaders, HuggingFace tokenizer, Qwen2.5/Llama architectures, dynamic `nvcuda` PTX JIT backend, Hybrid offload, HTTP/SSE server, and C ABI FFI.
