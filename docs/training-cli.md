# Training CLI Reference (`nst`) (`docs/training-cli.md`)

`nst` (`crates/ns-train/src/bin/nst.rs`) is the standalone, zero-Python training CLI for Neural Systems ML. Build with:

```bash
cargo build --release -p ns-train               # CUDA + CPU
cargo build --release -p ns-train --no-default-features  # Pure CPU-only
```

## Subcommands (13)

| Command | Purpose |
|---|---|
| `nst doctor` | Verifies CPU SIMD features, NVIDIA CUDA Driver API, dynamic cuBLAS 12.6, and PTX JIT readiness |
| `nst devices [--json]` | Lists CPU topology and discovered CUDA GPUs (`sm_XX`, VRAM, BF16/FP16/TF32 support) |
| `nst inspect <ckpt_or_model>` | Inspects `NSK1`, `R5M1`, `NSM1`, or `SafeTensors` metadata, parameter counts, and progress |
| `nst estimate --preset <5m\|25m\|100m> ...` | Runs the analytical VRAM planner before launching a training run |
| `nst train --config <run.toml>` | Runs declarative TOML-configured training |
| `nst pretrain ...` | Launches Causal Language Modeling CPT on a memory-mapped `uint16` `.bin` token stream |
| `nst sft ...` | Launches Assistant-only Supervised Fine-Tuning on tokenized JSONL (`-100` masked prompts) |
| `nst resume --checkpoint <path.nsk> ...` | Resumes weights, optimizer moments, LR schedule, GradScaler, and DataLoader cursor atomically |
| `nst evaluate --checkpoint <path> --data <path> ...` | Computes deterministic validation loss and perplexity |
| `nst benchmark --preset <5m\|25m\|100m> [--json]` | Measures warmed steady-state step time, Fwd/Bwd/Opt split, tok/s, TFLOPS, and peak VRAM |
| `nst parity ...` | Runs live CPU vs CUDA numerical training parity checks |
| `nst export --checkpoint <path.nsk> --format <nsm\|r5m1\|safetensors> --dtype <f32\|bf16\|f16> --output <out>` | Zero-Python export to inference-ready models |
| `nst profile --preset <5m\|25m\|100m> ...` | Profiles per-phase latency (`data / fwd / bwd / opt`) and flags the dominant bottleneck |

## Common End-to-End Workflow (Zero Python)

```bash
# 1. Estimate RTX 3070M 8 GiB VRAM budget for RustAI-100M SFT
nst estimate --preset 100m --precision bf16 --micro-batch 4 --seq-len 1024 --grad-ckpt

# 2. Run RustAI-100M SFT directly from R5M1 checkpoint
nst sft --preset 100m --init rust_ai_100m_v31_s1.bin \
  --train-data sft_v32_train_tok.jsonl --val-data sft_v31_val_tok.jsonl \
  --precision bf16 --grad-ckpt --micro-batch 4 --grad-accum 8 --seq-len 1024 \
  --lr 4e-5 --min-lr 3e-6 --warmup-steps 61 --epochs 3 --out training_runs/sft_v32

# 3. Export directly to NSM1 BF16 and quantize to Q8_0 for fast CPU/GPU inference
nst export --checkpoint training_runs/sft_v32/checkpoints/best.nsk \
  --format nsm --dtype bf16 --output rustai_100m_bf16.nsm
nsr quantize rustai_100m_bf16.nsm --type q8 --output rustai_100m_q8.nsm
nsr verify rustai_100m_q8.nsm --backend cpu
nsr run rustai_100m_q8.nsm --prompt "fn sum(a: &[i32]) -> i32 {"
```
