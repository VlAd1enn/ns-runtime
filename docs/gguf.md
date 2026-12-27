# GGUF v2/v3 Loader & Quantized Compute (`docs/gguf.md`)

Neural Systems Runtime implements a **100% pure-Rust, zero-GGML, zero-llama.cpp** GGUF v2/v3 parser, dequantizer, CPU AVX2+FMA kernels, and CUDA PTX kernels (`crates/ns-formats/src/gguf.rs`, `crates/ns-quant/src/gguf_quants.rs`, `crates/ns-cpu/src/simd_x86.rs`, `crates/ns-cuda/src/ptx_kernels.rs`).

## Supported GGUF Features
- **Container Versions:** GGUF v2 and v3 with full metadata KV decoding (scalars, strings, arrays), configurable tensor alignment (`general.alignment`, default 32 bytes), overflow-checked offsets, and mmap backing.
- **Metadata Extraction:** Architecture (`llama`, `qwen2`, `qwen3`), dimensions, GQA head counts, `rope.freq_base`, `attention.layer_norm_rms_epsilon`, `sliding_window`, embedded tokenizer (`tokens`, `scores`, `token_types`, `merges`, `bos`, `eos`, `chat_template`), and automatic `Interleaved` vs `HalfSplit` RoPE detection (`llama` uses GGML interleaved pairs; `qwen2`/`qwen3` uses half-split pairs).
- **Per-Tensor Mixed Precision:** Every tensor stores its own `ggml_type` independently (for example, `Q4_K_M` models combine `Q4_K`/`Q5_0`, `Q6_K`, and `Q8_0` tensors within the same file).

## Supported GGML Quantization Types (11 Block Formats + 3 Dense Float Formats)

| GGML Type | Block Size | Bytes / Block | Reference Scalar | CPU AVX2+FMA Kernel | CUDA PTX Fused Kernel |
|---|---:|---:|---|---|---|
| `F32` / `F16` / `BF16` | 1 | 4 / 2 / 2 | VERIFIED | VERIFIED (AVX-512 / AVX2+F16C) | VERIFIED |
| `Q8_0` | 32 | 34 | VERIFIED | **VERIFIED** (`dot_gguf_q8_0_avx2`) | **VERIFIED** (`ns_gemv_gguf_q8_0`) |
| `Q4_0` | 32 | 18 | VERIFIED | **VERIFIED** (`dot_gguf_q4_0_avx2`) | **VERIFIED** (`ns_gemv_gguf_q4_0`) |
| `Q4_1` | 32 | 20 | VERIFIED | Scalar/Auto-vec | FP16 upload fallback |
| `Q5_0` | 32 | 22 | VERIFIED | **VERIFIED** (`dot_gguf_q5_0_avx2`) | **VERIFIED** (`ns_gemv_gguf_q5_0`) |
| `Q5_1` | 32 | 24 | VERIFIED | Scalar/Auto-vec | FP16 upload fallback |
| `Q2_K` | 256 | 84 | VERIFIED | Scalar/Auto-vec | FP16 upload fallback |
| `Q3_K` | 256 | 110 | VERIFIED | Scalar/Auto-vec | FP16 upload fallback |
| `Q4_K` | 256 | 144 | VERIFIED | **VERIFIED** (`dot_gguf_q4_k_avx2`) | **VERIFIED** (`ns_gemv_gguf_q4_k`) |
| `Q5_K` | 256 | 176 | VERIFIED | Scalar/Auto-vec | FP16 upload fallback |
| `Q6_K` | 256 | 210 | VERIFIED | **VERIFIED** (`dot_gguf_q6_k_avx2`) | **VERIFIED** (`ns_gemv_gguf_q6_k`) |
| `Q8_K` | 256 | 292 | VERIFIED | Scalar/Auto-vec | FP16 upload fallback |

All 11 block formats are differentially tested in `crates/ns-cpu/tests/gguf_simd_differential.rs` against exact dequantized FP32 reference dot products.
