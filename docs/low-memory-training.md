# Low-Memory Training: 8-bit AdamW, Gradient Checkpointing, LoRA & QLoRA (`docs/low-memory-training.md`)

**Introduced:** `v0.17.0` (`AdamW8` + Memory Planner v3) & `v0.21.0` (`LoRA` / `QLoRA`)  
**Primary Crates:** `ns-optim` (`adamw8.rs`), `ns-cuda` (`ptx_adamw8.rs`), `ns-nn` (`lora.rs`), `ns-graph`, `ns-train`

---

## 1. Block-Wise 8-bit `AdamW8` (`-74.6%` Optimizer VRAM)

Standard `FP32` `AdamW` consumes **`8 bytes/parameter`** (`4 B` for `m` + `4 B` for `v`) — `762 MiB` on `RustAI-100M` alone. `AdamW8` (`crates/ns-optim/src/adamw8.rs` + GPU kernel `ns_multi_tensor_adamw8_f32`) reduces optimizer state to **`2.03 bytes/parameter`** (`-74.6%`):
- Partitioned into `256`-element blocks (`block_size = 256`).
- First moment `m`: signed `i8` (`[-127, +127]`) + 1 `f32` absmax scale per 256 elements.
- Second moment `sqrt(v)` (stored as root-variance for dramatically better dynamic range across small/large gradients!): unsigned `u8` (`[0, 255]`) + 1 `f32` max scale per 256 elements.
- **Safety Guard:** 1D tensors (norms, biases) and small tensors (`numel < 4096`) automatically stay in exact `FP32`.
- **Measured Bonus:** Because `AdamW8` reads/writes `4×` less optimizer state from GPU DRAM, the fused 1-launch GPU step is actually **30% faster** (`6.52 ms` vs `9.33 ms` on `RustAI-100M`!), while matching FP32 `AdamW` parameter updates to `< 5e-5` per step!

## 2. Gradient Checkpointing (`Disabled` / `EveryN(k)` / `EveryBlock`)

Recomputes attention + FFN activations from saved block inputs (`[B, S, D]` in native 2-byte `BF16`/`FP16`) during backward pass. Combined with `AdamW8` and `TiledSram` attention on `RustAI-100M BF16 4×1024×4`:
- `No-Ckpt + AdamW` (`v0.13.0` baseline): `4,884.9 MiB` (`14,330 tok/s`)
- `No-Ckpt + AdamW8` (`v0.20.0`): **`2,830.0 MiB`** (**`30,119.6 tok/s`**)
- `GradCkpt + AdamW8` (`v0.20.0`): **`1,574.2 MiB`** (**`23,479.5 tok/s`**, `1.40×` faster than PyTorch GradCkpt!)
- `Auto-Plan 1800M` (`mb=1×32 + GradCkpt + AdamW8`): **`1,276.3 MiB`** (**`20,238.0 tok/s`** — `-73.9%` VRAM vs `v0.13.0`!)

## 3. Parameter-Efficient Fine-Tuning: LoRA & QLoRA (`v0.21.0`, `crates/ns-nn/src/lora.rs`)

- **LoRA (`LoraLinear`):** Freezes base weight `W ∈ ℝ^{out × in}` (`requires_grad = false`) and trains low-rank adapters `A ∈ ℝ^{r × in}` (Kaiming uniform) and `B ∈ ℝ^{out × r}` (zero-initialized so initial delta is identically zero):
  $$y = x W^\top + \frac{\alpha}{r} \cdot (x A^\top) B^\top$$
  - Trainable parameters drop by **`~98%–99.5%`** (e.g., rank `r=8` on `RustAI-100M` reduces trainable weights from `99.9M` to `< 1.5M`), shrinking gradients + optimizer state from `1,143 MiB` down to `< 20 MiB`.
  - **Lossless Merge (`merge_into_base`):** Folds `W_merged = W + (α / r) · (B @ A)` directly back into standard inference weights with zero inference overhead (verified numerically to `< 1e-6`).
  - **Adapter Persistence:** Save/load standalone LoRA adapter weights independently of the base checkpoint.
- **QLoRA (`QLoraLinear`):** Stores the frozen base weight `W` quantized in **`Q4_0`** (`5.0 bpw`) or **`Q8_0`** (`9.0 bpw`), dequantizing on-the-fly during forward/backward while keeping the small LoRA adapters `A, B` in trainable `FP32` — enabling fine-tuning of `0.5B–3B+` scale models inside consumer 8 GB VRAM!
