# Hybrid CPU + GPU Compute v2 & Hardware Adaptation (`docs/hybrid-compute.md`)

**Introduced:** `v0.19.0` (Phase IV, Spec §13)  
**Primary Crates:** `ns-cuda` (`plan.rs`), `ns-model` (`cuda_exec.rs`), `ns-runtime` (`model.rs`), `ns-cpu` (`simd_x86.rs`)

---

## 1. Unified Single-Engine Architecture (No Separate "NS Lite")

Neural Systems ML runs as a single binary (`nsr` / `nst`) that smoothly adapts across:
- **Weak CPU-only laptops (no GPU):** Scalar fallback → AVX2/FMA/F16C → AVX-512 SIMD with `_mm_prefetch` software cache-line prefetching and AVX2 integer dot-product (`_mm256_maddubs_epi16` / `_mm256_madd_epi16`) (`CPU Backend v3`).
- **Mid-range / constrained VRAM GPUs (4–8 GB):** Automatic Hybrid layer offload (`CudaExecutionPlan::plan_v2`) splitting layers between GPU VRAM and host RAM without OOM.
- **Full-GPU RTX acceleration:** All layers, compressed KV-cache, and CUDA Graphs resident on GPU.

## 2. Hybrid Execution Planner v2 (`CudaExecutionPlan::plan_v2`)

Unlike Phase II's naive FP32-only layer-count estimator, `plan_v2` computes exact per-layer VRAM costs using:
- **Actual native weight dtype** (`Q4_K` = `0.56 B/param`, `Q4_0` = `0.625 B/param`, `Q8_0` = `1.125 B/param`, `BF16`/`F16` = `2 B/param`, `F32` = `4 B/param`).
- **Actual compressed KV-cache dtype** (`F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`) × `max_seq_len`.
- **Independent Embedding & LM-Head Placement:** `offload_embeddings` and `offload_lm_head` are planned explicitly so tight VRAM budgets can keep large vocabulary tables (`152k × 3584` = `306 MiB` on `Qwen2.5-7B`) in host RAM while keeping maximum Transformer decoder layers in VRAM.
- **Analytical Cost Estimator (`HybridCostEstimate`):** Models `gpu_compute_ms`, `cpu_compute_ms`, and `pcie_transfer_ms` (PCIe Gen3/4 x16 hidden-state ping-pong `[d_model × 4 B]`) to forecast hybrid `tok/s` before loading.

## 3. Verified Real-World Scaling (`reports/MAXIMUM_MODEL_CAPACITY.md`)

| Model | Pure CPU (`6T–12T`, `0 MiB` VRAM) | Hybrid CPU+GPU | Full CUDA GPU (`RTX 3070M 8 GB`) |
|---|---|---|---|
| `Qwen2.5-0.5B Q4_K_M` | `38.9 tok/s` (`520 MiB` RAM) | — | **`305.3 tok/s`** (`512.6 MiB` VRAM) |
| `TinyLlama-1.1B Q4_0` | `25.5 tok/s` (`660 MiB` RAM) | **`28.5 tok/s`** (`11/22` layers, `282.6 MiB` VRAM) | **`198.7 tok/s`** (`651.2 MiB` VRAM) |
| `Qwen2.5-3B Q4_K_M` | `9.3 tok/s` (`2.15 GiB` RAM) | **`10.2 tok/s`** (`18/36` layers, `832.9 MiB` VRAM) | **`72.6 tok/s`** (`2.04 GiB` VRAM) |
| **`Qwen2.5-7B Q4_K_M`** | **`5.0 tok/s`** (`4.61 GiB` RAM) | **`11.7 tok/s`** (`20/28` layers, `2.68 GiB` VRAM) | **`36.3 tok/s`** (`28/28` layers, `4.52 GiB` VRAM) |
