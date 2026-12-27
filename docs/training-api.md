# Rust Training SDK API (`docs/training-api.md`)

Import the ergonomic prelude in any Rust binary or library depending on `ns-train`:

```rust
use ns_train::prelude::*;
```

## Two API Levels

### 1. Low-Level Module + Autograd Loop (Custom Architectures)

```rust
let mut rng = Rng::seed_from_u64(42);
let net = Sequential::new()
    .with(Linear::new("fc1", 2, 16, true, InitScheme::KaimingUniform, &mut rng)?)
    .with(Activation::Silu)
    .with(Linear::new("fc2", 16, 1, true, InitScheme::XavierUniform, &mut rng)?);
let store = net.param_store();
let mut opt = AdamW::new(AdamWConfig { lr: 0.05, ..AdamWConfig::default() });

let g = Graph::new();
let x = g.tensor(vec![4, 2], x_data, false)?;
let y = g.tensor(vec![4, 1], y_data, false)?;
let loss = MseLoss::new(Reduction::Mean).forward(&net.forward(&x)?, &y)?;
opt.zero_grad(&store);
let grads = loss.backward()?;
store.accumulate_from(&grads, 1.0);
opt.step(&store);
```

### 2. High-Level `Trainer` API (CPU & CUDA Tensor-Core LLMs)

```rust
let model_cfg = presets::rustai_5m();
let model = CausalLanguageModel::new(model_cfg.clone(), 0.0, 42)?;
let cfg = TrainingConfig {
    backend: TrainBackend::Auto,
    precision: Precision::Bf16,
    model_config: model_cfg,
    micro_batch_size: 4,
    grad_accum_steps: 4,
    seq_len: 512,
    ..TrainingConfig::default()
};
let mut trainer = Trainer::new(model, cfg, 100)?;
let report = trainer.train_step(&microbatches, 0.0)?;
let ckpt = trainer.snapshot_checkpoint()?;
ckpt.save_atomic("run/step_000100.nsk")?;
```

## Runnable Examples (`crates/ns-train/examples/`)

All 8 examples compile and execute cleanly via `cargo run --release -p ns-train --example <name>`:
1. `linear_regression` — linear fit with `Linear` + `MseLoss` + `AdamW`
2. `train_xor` — non-linear XOR convergence with `Sequential`
3. `train_mlp` — 3-layer `LayerNorm` + `GELU` classifier with `CosineWithWarmup`
4. `train_transformer` — end-to-end Causal LM overfit on `Trainer`
5. `train_rustai_5m` — `RustAI-5M` pretraining with optional real CPT `.bin`
6. `train_rustai_100m` — `RustAI-100M` BF16 + GradCkpt + Chunked CE configuration
7. `resume_training` — atomic `NSK1` save/load proving `0.00e0` resume drift
8. `export_model` — zero-Python export to `NSM1` (F32/BF16), `R5M1`, and `SafeTensors`
