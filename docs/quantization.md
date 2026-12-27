# Quantization Architecture (`docs/quantization.md`)

## Implemented Formats (`ns-quant` + `ns-cpu` + `ns-model`)

| Format | Block Size | Bytes / Block | Effective Bits/Param | SIMD Kernel | Policy for Norms |
|---|---:|---:|---:|---|---|
| `F32` | 1 | 4 | 32.0 | AVX-512F / AVX2+FMA | `F32` |
| `F16` | 1 | 2 | 16.0 | AVX2 + FMA + F16C (`_mm256_cvtph_ps`) | `F32` |
| `BF16` | 1 | 2 | 16.0 | AVX2 + FMA (`cvtepu16 + slli 16`) | `F32` |
| `Q8_0` | 32 | 36 (`f32` scale + `32×i8`) | 9.0 | AVX2 + FMA fused dequant+dot (no FP32 expansion) | `F32` |
| `Q4_0` | 32 | 20 (`f32` scale + `16×u8` nibbles) | 5.0 | AVX2 + FMA fused nibble unpack+dot (no FP32 expansion) | `F32` |
| `Q4_0-mixed` | 32 | Mixed (`Q8_0` emb, `Q4_0` linears) | ~5.25 | Fused AVX2 + FMA | `F32` |

## Practical Quality Guidance (Measured on `RustAI-100M v3.2`)
- **Best overall production choice:** **`Q8_0`** (`107.26 MB`, `261.9 tok/s`, `cos=0.999982`, `Top-10=10/10`, `ΔPPL=-0.0020`, word-for-word chat parity).
- **Zero-loss floating-point choice:** **`FP16`** (`190.60 MB`, `168.7 tok/s`, `cos=1.000000`, `ΔPPL=-0.0001`).
- **Ultra-compact edge choice:** **`Q4_0-mixed`** (`62.64 MB`, `347.1 tok/s`, `ΔPPL=+0.1562`, minor self-ID drift on small 100M models).
