# NS CUDA Backend (`docs/cuda-backend.md`)

`crates/ns-cuda` implements an independent, zero-`nvcc`, zero-external-crate NVIDIA CUDA compute backend compiled cleanly under the optional Cargo feature `--features cuda`.

## Key Design: Dynamic `nvcuda.dll` + Pure-Rust PTX 7.0 JIT

Many Windows workstations have an NVIDIA GPU driver installed without the 3+ GB CUDA Toolkit (`nvcc`). `ns-cuda` solves this cleanly:
1. **Dynamic Driver Loading (`src/driver.rs`):** Loads `nvcuda.dll` on Windows (`LoadLibraryA` / `GetProcAddress`) or `libcuda.so.1` on Linux (`dlopen` / `dlsym`) at runtime. CPU-only builds (`cargo build --release`) compile zero CUDA code and link zero GPU libraries.
2. **PTX 7.0 JIT Compilation (`src/module.rs` & `src/ptx_kernels.rs`):** Embeds 24 hand-tuned PTX 7.0 (`sm_70`+) compute kernels compiled directly by the NVIDIA driver (`cuModuleLoadDataEx`) into native target SASS (e.g. Ampere `sm_86` on RTX 3070M) in ~15 ms on startup.
3. **RAII Resource Management:** `CudaContext` (primary context retain/release), `CudaBuffer`, `CudaStream`, `CudaEvent`, `CudaModule`, `CudaMemoryPool`, and `CudaProfiler` all release GPU resources deterministically on `Drop`.

## Verified Hardware Target
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU (`sm_86`, Ampere, 40 SMs, 8.00 GiB VRAM)
- **Driver:** CUDA Driver API `13.4` (`nvcuda.dll`)
- **Self-Test:** `nsr doctor --cuda` dynamically loads `nvcuda.dll`, compiles PTX, allocates VRAM, executes a live GPU vector-add kernel, verifies exact D2H parity, and frees all VRAM (`PASS`).

## Stream Ordering Guarantee
`CudaStream` uses default CUDA stream flags (`0`, Legacy Stream-synchronized) rather than `CU_STREAM_NON_BLOCKING` (`1`). This guarantees hardware-enforced strict ordering between synchronous pageable `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2` calls (which execute on Legacy Stream 0) and kernel launches on our stream without requiring redundant `cuCtxSynchronize` stalls.

## Implemented Kernel Suite (24 Kernels — Stages A–D)
- **Stage A:** `ns_add_f32`, `ns_add_inplace_f32`, `ns_mul_f32`, `ns_scale_f32`, `ns_copy_f32`, `ns_silu_mul_inplace_f32`, `ns_rmsnorm_f32`, `ns_qk_rmsnorm_f32`, `ns_softmax_f32`, `ns_embedding_f32`, `ns_embedding_f16`, `ns_embedding_bf16`, `ns_rope_half_split_f32`, `ns_rope_interleaved_f32`
- **Stage B:** 1-warp-per-row `ns_gemv_f32`, `ns_gemv_f16`, `ns_gemv_bf16`, `ns_gemm_nt_f32`
- **Stage C:** `ns_kv_write_f32`, Online Flash-style O(1) shared-memory `ns_gqa_decode_attn_f32`
- **Stage D (Fused 32-lane Quantized GEMV):** `ns_gemv_ns_q8_0`, `ns_gemv_ns_q4_0`, `ns_gemv_gguf_q8_0`, `ns_gemv_gguf_q4_0`, `ns_gemv_gguf_q5_0`, `ns_gemv_gguf_q4_k`, `ns_gemv_gguf_q6_k`

All 24 kernels are verified to `< 1e-4` max absolute error vs CPU in `crates/ns-cuda/tests/cuda_kernels_parity.rs`.
