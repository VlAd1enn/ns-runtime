# Training CLI Reference (`nct`) (`docs/training-cli.md`)

`nct` (`crates/nc-train/src/bin/nct.rs`) is the standalone, zero-Python training CLI for NeuroCore ML. Build with:

```bash
cargo build --release -p nc-train               # CUDA + CPU
cargo build --release -p nc-train --no-default-features  # Pure CPU-only
```

## Subcommands (13)

| Command | Purpose |
|---|---|
| `nct doctor` | Verifies CPU SIMD features, NVIDIA CUDA Driver API, dynamic cuBLAS 12.6, and PTX JIT readiness |
| `nct devices [--json]` | Lists CPU topology and discovered CUDA GPUs (`sm_XX`, VRAM, BF16/FP16/TF32 support) |
| `nct inspect <ckpt_or_model>` | Inspects `NCK1`, `R5M1`, `NCM1`, or `SafeTensors` metadata, parameter counts, and progress |
| `nct estimate --preset <5m\|25m\|100m> ...` | Runs the analytical VRAM planner before launching a training run |
| `nct train --config <run.toml>` | Runs declarative TOML-configured training |
| `nct pretrain ...` | Launches Causal Language Modeling CPT on a memory-mapped `uint16` `.bin` token stream |
| `nct sft ...` | Launches Assistant-only Supervised Fine-Tuning on tokenized JSONL (`-100` masked prompts) |
| `nct resume --checkpoint <path.nck> ...` | Resumes weights, optimizer moments, LR schedule, GradScaler, and DataLoader cursor atomically |
| `nct evaluate --checkpoint <path> --data <path> ...` | Computes deterministic validation loss and perplexity |
| `nct benchmark --preset <5m\|25m\|100m> [--json]` | Measures warmed steady-state step time, Fwd/Bwd/Opt split, tok/s, TFLOPS, and peak VRAM |
| `nct parity ...` | Runs live CPU vs CUDA numerical training parity checks |
| `nct export --checkpoint <path.nck> --format <ncm\|r5m1\|safetensors> --dtype <f32\|bf16\|f16> --output <out>` | Zero-Python export to inference-ready models |
| `nct profile --preset <5m\|25m\|100m> ...` | Profiles per-phase latency (`data / fwd / bwd / opt`) and flags the dominant bottleneck |

## Common End-to-End Workflow (Zero Python)

```bash
# 1. Estimate RTX 3070M 8 GiB VRAM budget for RustAI-100M SFT
nct estimate --preset 100m --precision bf16 --micro-batch 4 --seq-len 1024 --grad-ckpt

# 2. Run RustAI-100M SFT directly from R5M1 checkpoint
nct sft --preset 100m --init rust_ai_100m_v31_s1.bin \
  --train-data sft_v32_train_tok.jsonl --val-data sft_v31_val_tok.jsonl \
  --precision bf16 --grad-ckpt --micro-batch 4 --grad-accum 8 --seq-len 1024 \
  --lr 4e-5 --min-lr 3e-6 --warmup-steps 61 --epochs 3 --out training_runs/sft_v32

# 3. Export directly to NCM1 BF16 and quantize to Q8_0 for fast CPU/GPU inference
nct export --checkpoint training_runs/sft_v32/checkpoints/best.nck \
  --format ncm --dtype bf16 --output rustai_100m_bf16.ncm
ncr quantize rustai_100m_bf16.ncm --type q8 --output rustai_100m_q8.ncm
ncr verify rustai_100m_q8.ncm --backend cpu
ncr run rustai_100m_q8.ncm --prompt "fn sum(a: &[i32]) -> i32 {"
```
