# Training Engine (`docs/training-engine.md`)

The high-level training engine lives in `crates/nc-train` and exposes both a Rust library API (`nc_train::prelude::*`) and the standalone `nct` CLI binary (`crates/nc-train/src/bin/nct.rs`).

## Dual Execution Backends

| Backend | Struct | Execution Model | Primary Use |
|---|---|---|---|
| **CPU Reference** | `CpuTransformerTrainer` | Reverse-mode `nc-autograd` tape + `nc-nn::CausalLanguageModel` + `nc-optim::AdamW` | Reference parity, CPU-only deployments (`--no-default-features`), small models |
| **CUDA Tensor Core** | `CudaTransformerTrainer` | Explicit GPU activation buffers + cuBLAS 12.6 Tensor Core GEMM/Strided-Batched Attention + 20 PTX 7.0 training kernels + fused GPU AdamW | Production training (`RustAI-5M`, `25M`, `100M`) on NVIDIA GPUs |

Both backends implement identical mathematical semantics verified against each other and against PyTorch 2.14.1+cu126 (`max |loss_nc - loss_pt| = 2.45e-6` over 10 steps on real `RustAI-5M` FP32).

## Training Loop Semantics

1. **Exact Global Supervised-Token Normalization:** Across `grad_accum_steps` microbatches, gradients are accumulated in unnormalized sum space and divided once by total active (`target != -100`) tokens across the entire accumulation window (`global_token_norm = true`). This prevents bias when variable-length SFT microbatches have different supervised token counts.
2. **Global L2 Gradient Clipping:** Computed once across all unique parameters (respecting tied `tok_emb.weight` == `lm_head.weight` without double-counting) using GPU block reduction (`nc_grad_norm_sq_f32`) + scaling (`nc_scale_inplace_f32`).
3. **Mixed Precision & Overflow Guard:** FP16 runs dynamic `GradScaler` overflow checks (non-finite L2 norm triggers skip); overflow skips the optimizer step cleanly and halves the loss scale. BF16 runs natively on `sm_80+` with FP32 master weights, FP32 gradient accumulation, and FP32 AdamW moments.
4. **Validation Synchronization:** `CudaTransformerTrainer::evaluate()` synchronizes the compute stream between batches before Legacy Stream-0 `cuMemcpyHtoD_v2` writes the next batch, guaranteeing deterministic multi-batch validation parity.
5. **Lifecycle Hooks:** Structured JSONL + CSV metrics (`MetricsLogger`), periodic validation with best-checkpoint tracking (`best.nck`), atomic rolling checkpoints (`step_XXXXXX.nck`) with retention pruning, and cooperative `Arc<AtomicBool>` graceful stop.
