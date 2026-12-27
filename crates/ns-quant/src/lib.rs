//! Neural Systems Quantization Engine (`ns-quant`).
//!
//! Pure Rust implementation of:
//! - IEEE 754 binary16 (`FP16`) bit-exact conversion (round-to-nearest-even)
//! - Brain Floating Point (`BF16`) conversion (round-to-nearest-even)
//! - Block-wise symmetric `Q8_0` (block size 32: `f32` scale + `32 × i8`, 36 bytes/block)
//! - Block-wise symmetric `Q4_0` (block size 32: `f32` scale + `16` packed nibbles, 20 bytes/block)
//! - Per-tensor symmetric INT8 calibration helpers
//! - Fused scalar dequantize-and-dot kernels (no full FP32 weight expansion)

use ns_core::{DType, TensorError};

pub mod calibrated;
pub mod gguf_quants;
pub mod quant_v2;
pub use gguf_quants::{
    GGUF_Q2_K_BYTES, GGUF_Q3_K_BYTES, GGUF_Q4_0_BYTES, GGUF_Q4_1_BYTES, GGUF_Q4_K_BYTES,
    GGUF_Q5_0_BYTES, GGUF_Q5_1_BYTES, GGUF_Q5_K_BYTES, GGUF_Q6_K_BYTES, GGUF_Q8_0_BYTES,
    GGUF_Q8_K_BYTES, GGUF_QK32, GGUF_QK256, dequantize_gguf_q2_k, dequantize_gguf_q3_k,
    dequantize_gguf_q4_0, dequantize_gguf_q4_1, dequantize_gguf_q4_k, dequantize_gguf_q5_0,
    dequantize_gguf_q5_1, dequantize_gguf_q5_k, dequantize_gguf_q6_k, dequantize_gguf_q8_0,
    dequantize_gguf_q8_k, dequantize_row_to_f32, dot_gguf_q2_k_f32_scalar,
    dot_gguf_q3_k_f32_scalar, dot_gguf_q4_0_f32_scalar, dot_gguf_q4_1_f32_scalar,
    dot_gguf_q4_k_f32_scalar, dot_gguf_q5_0_f32_scalar, dot_gguf_q5_1_f32_scalar,
    dot_gguf_q5_k_f32_scalar, dot_gguf_q6_k_f32_scalar, dot_gguf_q8_0_f32_scalar,
    dot_gguf_q8_k_f32_scalar,
};
pub use quant_v2::{
    BudgetQuantPlan, LogitQualityMetrics, Q2_0_BLOCK_BYTES, Q3_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES,
    Q6_0_BLOCK_BYTES, TensorSensitivitySpec, compare_logits_quality, default_tensor_sensitivity,
    dequantize_q2_0, dequantize_q3_0, dequantize_q5_0, dequantize_q6_0, dot_q2_0_f32_scalar,
    dot_q3_0_f32_scalar, dot_q5_0_f32_scalar, dot_q6_0_f32_scalar,
    plan_mixed_quantization_for_aligned_budget, plan_mixed_quantization_for_budget, quantize_q2_0,
    quantize_q3_0, quantize_q5_0, quantize_q6_0,
};

/// Block size for `Q8_0` and `Q4_0` block-wise quantization.
pub const QUANT_BLOCK_SIZE: usize = 32;
/// Byte size of one `Q8_0` block: 4-byte `f32` scale + 32 `i8` values.
pub const Q8_0_BLOCK_BYTES: usize = 36;
/// Byte size of one `Q4_0` block: 4-byte `f32` scale + 16 packed bytes (32 4-bit unsigned nibbles offset by +8).
pub const Q4_0_BLOCK_BYTES: usize = 20;

/// Converts `f32` to IEEE 754 binary16 (`u16`) using round-to-nearest-even.
#[must_use]
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        // Strictly below the halfway point of the smallest half subnormal.
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half-float
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) + 13;
        let half_mant = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    // Normal half-float
    let half_exp = ((unbiased + 15) as u32) << 10;
    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut out = half_exp | half_mant;
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    sign | (out as u16)
}

/// Converts IEEE 754 binary16 (`u16`) to `f32`.
#[must_use]
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Converts `f32` to `BF16` (`u16`) with round-to-nearest-even.
#[must_use]
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // NaN: quieten
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts `BF16` (`u16`) to `f32`.
#[must_use]
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Encodes an `f32` slice into little-endian `FP16` bytes.
#[must_use]
pub fn quantize_f16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Decodes little-endian `FP16` bytes into `Vec<f32>`.
pub fn dequantize_f16(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(2) {
        return Err(TensorError::BufferSizeMismatch {
            expected: src.len() - (src.len() % 2),
            actual: src.len(),
        });
    }
    let mut out = Vec::with_capacity(src.len() / 2);
    for &chunk in src.as_chunks::<2>().0 {
        out.push(f16_bits_to_f32(u16::from_le_bytes(chunk)));
    }
    Ok(out)
}

/// Encodes an `f32` slice into little-endian `BF16` bytes.
#[must_use]
pub fn quantize_bf16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

/// Decodes little-endian `BF16` bytes into `Vec<f32>`.
pub fn dequantize_bf16(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(2) {
        return Err(TensorError::BufferSizeMismatch {
            expected: src.len() - (src.len() % 2),
            actual: src.len(),
        });
    }
    let mut out = Vec::with_capacity(src.len() / 2);
    for &chunk in src.as_chunks::<2>().0 {
        out.push(bf16_bits_to_f32(u16::from_le_bytes(chunk)));
    }
    Ok(out)
}

/// Quantizes `src` (`src.len() % 32 == 0`) into block-wise symmetric `Q8_0` bytes.
pub fn quantize_q8_0(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.len().is_multiple_of(QUANT_BLOCK_SIZE) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype: DType::Q8_0,
            numel: src.len(),
            block_size: QUANT_BLOCK_SIZE,
        });
    }
    let n_blocks = src.len() / QUANT_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q8_0_BLOCK_BYTES);

    for block in src.as_chunks::<QUANT_BLOCK_SIZE>().0 {
        let mut amax = 0.0f32;
        for &v in block {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = amax / 127.0f32;
        let inv_scale = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
        out.extend_from_slice(&scale.to_le_bytes());
        for &v in block {
            let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Dequantizes `Q8_0` bytes back to `Vec<f32>`.
pub fn dequantize_q8_0(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(Q8_0_BLOCK_BYTES) {
        return Err(TensorError::BufferSizeMismatch {
            expected: (src.len() / Q8_0_BLOCK_BYTES) * Q8_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    let n_blocks = src.len() / Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QUANT_BLOCK_SIZE);
    for blk in src.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        for &b in &blk[4..] {
            out.push(f32::from(b as i8) * scale);
        }
    }
    Ok(out)
}

/// Quantizes `src` (`src.len() % 32 == 0`) into block-wise symmetric `Q4_0` bytes.
///
/// Each block stores a 4-byte `f32` scale followed by 16 packed bytes where low nibble holds
/// element `2*i` (`q + 8` in `0..=15`) and high nibble holds element `2*i + 1` (`q + 8` in `0..=15`).
pub fn quantize_q4_0(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.len().is_multiple_of(QUANT_BLOCK_SIZE) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype: DType::Q4_0,
            numel: src.len(),
            block_size: QUANT_BLOCK_SIZE,
        });
    }
    let n_blocks = src.len() / QUANT_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q4_0_BLOCK_BYTES);

    for block in src.as_chunks::<QUANT_BLOCK_SIZE>().0 {
        let mut amax = 0.0f32;
        for &v in block {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        // Symmetric range [-8, +7] mapped with +8 offset into [0, 15]; scale = amax / 7.5
        let scale = amax / 7.0f32;
        let inv_scale = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
        out.extend_from_slice(&scale.to_le_bytes());

        for pair in block.as_chunks::<2>().0 {
            let q0 = ((pair[0] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let q1 = ((pair[1] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    Ok(out)
}

/// Dequantizes `Q4_0` bytes back to `Vec<f32>`.
pub fn dequantize_q4_0(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(Q4_0_BLOCK_BYTES) {
        return Err(TensorError::BufferSizeMismatch {
            expected: (src.len() / Q4_0_BLOCK_BYTES) * Q4_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    let n_blocks = src.len() / Q4_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QUANT_BLOCK_SIZE);
    for blk in src.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        for &packed in &blk[4..] {
            let q0 = i32::from(packed & 0x0F) - 8;
            let q1 = i32::from(packed >> 4) - 8;
            out.push((q0 as f32) * scale);
            out.push((q1 as f32) * scale);
        }
    }
    Ok(out)
}

/// Fused scalar dot product between an `FP16` weight row (`cols * 2` bytes) and an `f32` vector `x`.
#[inline]
#[must_use]
pub fn dot_f16_f32_scalar(w_f16: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&chunk, &xv) in w_f16.as_chunks::<2>().0.iter().zip(x.iter()) {
        let wv = f16_bits_to_f32(u16::from_le_bytes(chunk));
        acc += wv * xv;
    }
    acc
}

/// Fused scalar dot product between a `BF16` weight row (`cols * 2` bytes) and an `f32` vector `x`.
#[inline]
#[must_use]
pub fn dot_bf16_f32_scalar(w_bf16: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&chunk, &xv) in w_bf16.as_chunks::<2>().0.iter().zip(x.iter()) {
        let wv = bf16_bits_to_f32(u16::from_le_bytes(chunk));
        acc += wv * xv;
    }
    acc
}

/// Fused scalar dot product between a `Q8_0` weight row and an `f32` vector `x` (zero FP32 expansion!).
#[inline]
#[must_use]
pub fn dot_q8_0_f32_scalar(w_q8: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, x_blk) in w_q8
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QUANT_BLOCK_SIZE>().0.iter())
    {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let mut blk_sum = 0.0f32;
        for (&qb, &xv) in blk[4..].iter().zip(x_blk.iter()) {
            blk_sum += f32::from(qb as i8) * xv;
        }
        acc += blk_sum * scale;
    }
    acc
}

/// Fused scalar dot product between a `Q4_0` weight row and an `f32` vector `x` (zero FP32 expansion!).
#[inline]
#[must_use]
pub fn dot_q4_0_f32_scalar(w_q4: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, x_blk) in w_q4
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QUANT_BLOCK_SIZE>().0.iter())
    {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let mut blk_sum = 0.0f32;
        for (i, &packed) in blk[4..].iter().enumerate() {
            let q0 = (i32::from(packed & 0x0F) - 8) as f32;
            let q1 = (i32::from(packed >> 4) - 8) as f32;
            blk_sum += q0 * x_blk[2 * i] + q1 * x_blk[2 * i + 1];
        }
        acc += blk_sum * scale;
    }
    acc
}

/// Calibration statistics computed over a weight tensor to evaluate quantization distortion.
#[derive(Debug, Clone, Copy)]
pub struct QuantMetrics {
    pub max_abs_error: f32,
    pub mean_abs_error: f32,
    pub sqnr_db: f32,
}

/// Evaluates reconstruction error between original `f32` values and dequantized values.
#[must_use]
pub fn evaluate_quant_error(orig: &[f32], recon: &[f32]) -> QuantMetrics {
    let n = orig.len().min(recon.len());
    if n == 0 {
        return QuantMetrics {
            max_abs_error: 0.0,
            mean_abs_error: 0.0,
            sqnr_db: f32::INFINITY,
        };
    }
    let mut max_ae = 0.0f32;
    let mut sum_ae = 0.0f64;
    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    for i in 0..n {
        let a = f64::from(orig[i]);
        let b = f64::from(recon[i]);
        let d = (a - b).abs();
        if (d as f32) > max_ae {
            max_ae = d as f32;
        }
        sum_ae += d;
        sig_pow += a * a;
        err_pow += d * d;
    }
    let sqnr_db = if err_pow <= 1e-30 {
        f32::INFINITY
    } else {
        (10.0 * (sig_pow / err_pow).log10()) as f32
    };
    QuantMetrics {
        max_abs_error: max_ae,
        mean_abs_error: (sum_ae / (n as f64)) as f32,
        sqnr_db,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_and_bf16_roundtrip() {
        let vals = [
            0.0f32,
            -0.0,
            1.0,
            -1.5,
            0.00012207031,
            65504.0,
            -std::f32::consts::PI,
        ];
        for &v in &vals {
            let h = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!(
                (h - v).abs() <= v.abs() * 1e-3 + 1e-5,
                "f16 mismatch for {v}: {h}"
            );
            let b = bf16_bits_to_f32(f32_to_bf16_bits(v));
            assert!(
                (b - v).abs() <= v.abs() * 1e-2 + 1e-5,
                "bf16 mismatch for {v}: {b}"
            );
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn q8_and_q4_quantize_and_fused_dot() {
        let w: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.03).collect();
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin()).collect();
        let ref_dot: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

        let q8 = quantize_q8_0(&w).unwrap();
        let dq8 = dequantize_q8_0(&q8).unwrap();
        let m8 = evaluate_quant_error(&w, &dq8);
        assert!(m8.sqnr_db > 40.0, "Q8 SQNR too low: {}", m8.sqnr_db);
        let dot8 = dot_q8_0_f32_scalar(&q8, &x);
        assert!((dot8 - ref_dot).abs() < 0.05, "dot8={dot8}, ref={ref_dot}");

        let q4 = quantize_q4_0(&w).unwrap();
        let dq4 = dequantize_q4_0(&q4).unwrap();
        let m4 = evaluate_quant_error(&w, &dq4);
        assert!(m4.sqnr_db > 18.0, "Q4 SQNR too low: {}", m4.sqnr_db);
        let dot4 = dot_q4_0_f32_scalar(&q4, &x);
        assert!((dot4 - ref_dot).abs() < 0.35, "dot4={dot4}, ref={ref_dot}");
    }
}
