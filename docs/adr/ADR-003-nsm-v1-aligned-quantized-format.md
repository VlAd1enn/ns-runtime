# ADR-003: Neural Systems Model Format (`.nsm` v1)

- **Status:** Accepted
- **Date:** 2026-12-21
- **Context:** Legacy RustAI `R5M1` `.bin` files store only unaligned 4-byte-offset FP32 tensors with no per-tensor dtype metadata and no integrity checksum.
- **Decision:** Introduce `.nsm` v1 (`NSM1`) strictly to support mixed-precision and quantized weights (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`), 64-byte SIMD cache-line alignment for every tensor payload, and IEEE 802.3 CRC-32 header + payload verification, while retaining full zero-copy compatibility with `R5M1` `.bin`.
- **Consequences:**
  - `3.55×`–`6.39×` smaller model files (`107 MB` Q8_0, `60 MB` Q4_0) with `~2 ms` zero-copy mmap load and automatic corruption detection.
