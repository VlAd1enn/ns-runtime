# Advanced Weight Quantization (`NC Quant v2`) (`docs/advanced-quantization.md`)

**Introduced:** `v0.18.0` (Phase IV, Spec §12)  
**Primary Crates:** `nc-core` (`DType`), `nc-quant` (`quant_v2.rs`), `nc-cpu` (`simd_x86.rs`), `nc-cuda` (`ptx_kv_v2.rs`), `nc-model` (`convert.rs`), `nc-cli` (`ncr quantize`, `ncr quantize-auto`)

---

## 1. Native `NCM1` Weight Formats (`block_size = 32`)

| DType | Block Bytes / 32 Weights | Effective Bits/Weight | Formula | Status |
|---|---:|---:|---|---|
| `F32` | 128 B | 32.0 bpw | Exact IEEE-754 | Production (`VERIFIED`) |
| `F16` / `BF16` | 64 B | 16.0 bpw | Half / BrainFloat16 | Production (`VERIFIED`) |
| `Q8_0` | 36 B (`f32` + `32×i8`) | 9.0 bpw | `q * scale` | Production (`VERIFIED`) |
| **`Q6_0`** *(v0.18.0)* | **28 B** (`f32` + `24 B` 6-bit) | **7.0 bpw** | `(q - 32) * scale` | Production (`VERIFIED`) |
| **`Q5_0`** *(v0.18.0)* | **24 B** (`f32` + `4 B qh` + `16 B ql`) | **6.0 bpw** | `(q - 16) * scale` | Production (`VERIFIED`) |
| `Q4_0` | 20 B (`f32` + `16 B` nibbles) | 5.0 bpw | `(q - 8) * scale` | Production (`VERIFIED`) |
| **`Q3_0`** *(v0.18.0)* | **16 B** (`f32` + `12 B` 3-bit) | **4.0 bpw** | `(q - 4) * scale` | Production (`VERIFIED`) |
| **`Q2_0`** *(v0.18.0)* | **12 B** (`f16 scale` + `f16 min` + `8 B` 2-bit) | **3.0 bpw** | `q * scale + min` (asymmetric) | **`EXPERIMENTAL`** |

*(Plus full native read/compute support for GGUF v2/v3 formats: `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`.)*

## 2. Sensitivity-Aware Budget Quantization (`ncr quantize-auto`)

Not all Transformer tensors tolerate aggressive compression equally (`tok_emb` / `lm_head`, first/last layers, and `wo`/`w_down` residual projections are substantially more sensitive than mid-network `w_gate`/`w_up`).

```powershell
ncr quantize-auto rust_ai_100m_v32.bin --memory-budget 72M --output rustai_72m.ncm --eval
```

`plan_mixed_quantization_for_budget` assigns every tensor a sensitivity weight and greedily upgrades the highest-sensitivity tensors from the lowest bit-width up to the highest precision (`Q4_0 → Q5_0 → Q6_0 → Q8_0`) that fits strictly inside `--memory-budget`, while always keeping 1D norms/biases in exact `F32`.

## 3. Verified Quality vs Size Ladder on `RustAI-100M v3.2` (`381.10 MiB` FP32, `PPL_ref = 8.8538`)

| Variant | File Size (MiB) | Compression | Logit Cosine vs FP32 | Eval PPL | Status |
|---|---:|---:|---:|---:|---|
| `FP32` reference | 381.10 | `1.00×` | `1.000000` | `8.8538` | Reference |
| `q6-mixed` | 84.95 | `4.49×` | `0.999913` | `8.9395` | `VERIFIED` |
| `q5-mixed` | 73.79 | `5.16×` | `0.999678` | `8.9223` | `VERIFIED` |
| **`quantize-auto --memory-budget 72M`** | **71.79** (`6.03 bpw`) | **`5.31×`** | `KL = 0.017`, `top1=100%`, `top5=5/5` | — | `VERIFIED` |
| `q3-mixed` | 51.48 | `7.40×` | `0.994636` | — | `VERIFIED` |
| `q2-mixed` *(EXPERIMENTAL)* | 40.32 | `9.45×` | degraded | `18.35` | `EXPERIMENTAL` |
