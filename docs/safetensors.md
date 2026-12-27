# SafeTensors & HuggingFace Directory Loader (`docs/safetensors.md`)

`crates/nc-formats/src/safetensors.rs` provides full zero-Python, zero-`trust_remote_code` loading of HuggingFace model directories and standalone `.safetensors` files.

## Supported Files
- Single-file `model.safetensors`
- Sharded models via `model.safetensors.index.json` (`model-00001-of-0000N.safetensors`, ...)
- `config.json` (architecture, dimensions, `head_dim`, `rope_theta`, `rms_norm_eps`, `tie_word_embeddings`, `sliding_window`, `model_type`)
- `generation_config.json` (default EOS token IDs, temperature, top-p, top-k)
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`

## Safety & Integrity Guarantees
1. **Strict Bounds & Overflow Checks:** Header length capped to prevent OOM DoS; every `[data_start, data_end)` range verified against `shape × dtype.byte_size()` and actual file size before mapping.
2. **Unaligned F32 Safety:** SafeTensors headers have variable JSON length, so `F32` tensor data may not be 4-byte aligned in memory. `ModelWeights` checks alignment (`ptr % 4 == 0`) and copies into an aligned `Vec<f32>` fallback when needed — eliminating UB.
3. **Zero Code Execution:** Arbitrary Python scripts inside model repositories are completely ignored.

## CLI Workflow
```powershell
ncr inspect ./models_cache/qwen2.5-0.5b-instruct
ncr verify  ./models_cache/qwen2.5-0.5b-instruct
ncr run     ./models_cache/qwen2.5-0.5b-instruct --prompt "Explain Rust borrowing"
ncr convert ./models_cache/qwen2.5-0.5b-instruct --output qwen25_f32.ncm
ncr quantize ./models_cache/qwen2.5-0.5b-instruct --type q8 --output qwen25_q8.ncm
```

## Verified Numerical Parity
On real `Qwen/Qwen2.5-0.5B-Instruct` (`SafeTensors BF16`, `988.1 MB`), differential validation against PyTorch `2.14.1+cu126` (`scripts/diff_test_qwen25_pytorch.py`, `reports/qwen25_pytorch_parity.json`) achieved:
- **Max Absolute Logit Error:** `3.934e-5`
- **Mean Absolute Logit Error:** `6.424e-6`
- **Cosine Similarity:** `1.000000`
- **Top-10 Token Agreement:** `10/10`
- **Prefill vs Incremental Decode Max Error:** `0.000e0`
