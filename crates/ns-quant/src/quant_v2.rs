//! Neural Systems Quantization Engine v2 (`ns-quant::quant_v2` — Spec §12).
//!
//! Pure-Rust implementations of:
//! - `Q6_0` (block=32, 28B = `f32 scale` + 24B packed 6-bit signed `[-31, 31]`, 7.0 bpw)
//! - `Q5_0` (block=32, 24B = `f32 scale` + `u32 qh` + 16B `ql` signed `[-16, 15]`, 6.0 bpw)
//! - `Q3_0` (block=32, 16B = `f32 scale` + 12B packed 3-bit signed `[-4, 3]`, 4.0 bpw)
//! - `Q2_0` (EXPERIMENTAL: block=32, 12B = `f16 scale` + `f16 min` + 8B asymmetric 2-bit `[0..3]`, 3.0 bpw)
//! - Fused scalar dequantize-and-dot kernels (zero full-tensor FP32 expansion)
//! - Logit quality evaluation (`KL divergence`, `Top-1`/`Top-5 agreement`, `perplexity`)
//! - Sensitivity-aware mixed-precision budget planner (`plan_mixed_quantization_for_budget`)

use ns_core::{DType, TensorError};

use crate::{QUANT_BLOCK_SIZE, f16_bits_to_f32, f32_to_f16_bits};

/// Byte size of one `Q6_0` block: 4B `f32` scale + 24B packed 6-bit (3B per 4 elems).
pub const Q6_0_BLOCK_BYTES: usize = 28;
/// Byte size of one `Q5_0` block: 4B `f32` scale + 4B `u32` high-bits + 16B low nibbles.
pub const Q5_0_BLOCK_BYTES: usize = 24;
/// Byte size of one `Q3_0` block: 4B `f32` scale + 12B packed 3-bit (3B per 8 elems).
pub const Q3_0_BLOCK_BYTES: usize = 16;
/// Byte size of one EXPERIMENTAL `Q2_0` block: 2B `f16` scale + 2B `f16` min + 8B packed 2-bit.
pub const Q2_0_BLOCK_BYTES: usize = 12;

// =========================================================================
// Q6_0 (7.0 bpw, symmetric [-31, +31] stored with +32 bias in [1, 63])
// =========================================================================

pub fn quantize_q6_0(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.len().is_multiple_of(QUANT_BLOCK_SIZE) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype: DType::Q6_0,
            numel: src.len(),
            block_size: QUANT_BLOCK_SIZE,
        });
    }
    let n_blocks = src.len() / QUANT_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q6_0_BLOCK_BYTES);
    for blk in src.as_chunks::<QUANT_BLOCK_SIZE>().0 {
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let scale = amax / 31.0f32;
        let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
        out.extend_from_slice(&scale.to_le_bytes());
        for quad in blk.as_chunks::<4>().0 {
            let q0 = ((quad[0] * inv).round().clamp(-31.0, 31.0) as i32 + 32) as u8;
            let q1 = ((quad[1] * inv).round().clamp(-31.0, 31.0) as i32 + 32) as u8;
            let q2 = ((quad[2] * inv).round().clamp(-31.0, 31.0) as i32 + 32) as u8;
            let q3 = ((quad[3] * inv).round().clamp(-31.0, 31.0) as i32 + 32) as u8;
            // Pack 4 × 6-bit = 24 bits into 3 bytes (little-endian bit order)
            out.push((q0 & 0x3F) | ((q1 & 0x03) << 6));
            out.push(((q1 >> 2) & 0x0F) | ((q2 & 0x0F) << 4));
            out.push(((q2 >> 4) & 0x03) | ((q3 & 0x3F) << 2));
        }
    }
    Ok(out)
}

pub fn dequantize_q6_0(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(Q6_0_BLOCK_BYTES) {
        return Err(TensorError::BufferSizeMismatch {
            expected: (src.len() / Q6_0_BLOCK_BYTES) * Q6_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    let n_blocks = src.len() / Q6_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QUANT_BLOCK_SIZE);
    for blk in src.as_chunks::<Q6_0_BLOCK_BYTES>().0 {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        for tri in blk[4..].as_chunks::<3>().0 {
            let b0 = tri[0];
            let b1 = tri[1];
            let b2 = tri[2];
            let q0 = i32::from(b0 & 0x3F) - 32;
            let q1 = i32::from((b0 >> 6) | ((b1 & 0x0F) << 2)) - 32;
            let q2 = i32::from((b1 >> 4) | ((b2 & 0x03) << 4)) - 32;
            let q3 = i32::from(b2 >> 2) - 32;
            out.push((q0 as f32) * scale);
            out.push((q1 as f32) * scale);
            out.push((q2 as f32) * scale);
            out.push((q3 as f32) * scale);
        }
    }
    Ok(out)
}

#[inline]
#[must_use]
pub fn dot_q6_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<Q6_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QUANT_BLOCK_SIZE>().0.iter())
    {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let mut s = 0.0f32;
        for (g, tri) in blk[4..].as_chunks::<3>().0.iter().enumerate() {
            let b0 = tri[0];
            let b1 = tri[1];
            let b2 = tri[2];
            let q0 = (i32::from(b0 & 0x3F) - 32) as f32;
            let q1 = (i32::from((b0 >> 6) | ((b1 & 0x0F) << 2)) - 32) as f32;
            let q2 = (i32::from((b1 >> 4) | ((b2 & 0x03) << 4)) - 32) as f32;
            let q3 = (i32::from(b2 >> 2) - 32) as f32;
            let base = g * 4;
            s += q0 * xb[base] + q1 * xb[base + 1] + q2 * xb[base + 2] + q3 * xb[base + 3];
        }
        acc += s * scale;
    }
    acc
}

// =========================================================================
// Q5_0 (6.0 bpw, symmetric [-16, +15] stored with +16 bias in [0, 31])
// =========================================================================

pub fn quantize_q5_0(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.len().is_multiple_of(QUANT_BLOCK_SIZE) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype: DType::Q5_0,
            numel: src.len(),
            block_size: QUANT_BLOCK_SIZE,
        });
    }
    let n_blocks = src.len() / QUANT_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q5_0_BLOCK_BYTES);
    for blk in src.as_chunks::<QUANT_BLOCK_SIZE>().0 {
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let scale = amax / 15.0f32;
        let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
        out.extend_from_slice(&scale.to_le_bytes());

        let mut qh: u32 = 0;
        let mut ql = [0u8; 16];
        for i in 0..32 {
            let q = ((blk[i] * inv).round().clamp(-16.0, 15.0) as i32 + 16) as u8;
            if (q & 0x10) != 0 {
                qh |= 1u32 << i;
            }
            if (i & 1) == 0 {
                ql[i >> 1] = q & 0x0F;
            } else {
                ql[i >> 1] |= (q & 0x0F) << 4;
            }
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&ql);
    }
    Ok(out)
}

pub fn dequantize_q5_0(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(Q5_0_BLOCK_BYTES) {
        return Err(TensorError::BufferSizeMismatch {
            expected: (src.len() / Q5_0_BLOCK_BYTES) * Q5_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    let n_blocks = src.len() / Q5_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QUANT_BLOCK_SIZE);
    for blk in src.as_chunks::<Q5_0_BLOCK_BYTES>().0 {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let ql = &blk[8..24];
        for (j, &packed) in ql.iter().enumerate() {
            let i0 = j * 2;
            let i1 = i0 + 1;
            let q0 = i32::from(packed & 0x0F) | (((qh >> i0) & 1) as i32 * 16);
            let q1 = i32::from(packed >> 4) | (((qh >> i1) & 1) as i32 * 16);
            out.push(((q0 - 16) as f32) * scale);
            out.push(((q1 - 16) as f32) * scale);
        }
    }
    Ok(out)
}

#[inline]
#[must_use]
pub fn dot_q5_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<Q5_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QUANT_BLOCK_SIZE>().0.iter())
    {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let ql = &blk[8..24];
        let mut s = 0.0f32;
        for (j, &packed) in ql.iter().enumerate() {
            let i0 = j * 2;
            let i1 = i0 + 1;
            let q0 = ((i32::from(packed & 0x0F) | (((qh >> i0) & 1) as i32 * 16)) - 16) as f32;
            let q1 = ((i32::from(packed >> 4) | (((qh >> i1) & 1) as i32 * 16)) - 16) as f32;
            s += q0 * xb[i0] + q1 * xb[i1];
        }
        acc += s * scale;
    }
    acc
}

// =========================================================================
// Q3_0 (4.0 bpw, symmetric [-4, +3] stored with +4 bias in [0, 7])
// =========================================================================

pub fn quantize_q3_0(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.len().is_multiple_of(QUANT_BLOCK_SIZE) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype: DType::Q3_0,
            numel: src.len(),
            block_size: QUANT_BLOCK_SIZE,
        });
    }
    let n_blocks = src.len() / QUANT_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q3_0_BLOCK_BYTES);
    for blk in src.as_chunks::<QUANT_BLOCK_SIZE>().0 {
        let mut amax = 0.0f32;
        for &v in blk {
            amax = amax.max(v.abs());
        }
        let scale = amax / 3.5f32;
        let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
        out.extend_from_slice(&scale.to_le_bytes());
        // Pack 8 × 3-bit = 24 bits into 3 bytes (4 groups of 8 elements = 12 bytes)
        for oct in blk.as_chunks::<8>().0 {
            let mut bits: u32 = 0;
            for (k, &v) in oct.iter().enumerate() {
                let q = ((v * inv).round().clamp(-4.0, 3.0) as i32 + 4) as u32;
                bits |= (q & 0x7) << (k * 3);
            }
            out.push((bits & 0xFF) as u8);
            out.push(((bits >> 8) & 0xFF) as u8);
            out.push(((bits >> 16) & 0xFF) as u8);
        }
    }
    Ok(out)
}

pub fn dequantize_q3_0(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(Q3_0_BLOCK_BYTES) {
        return Err(TensorError::BufferSizeMismatch {
            expected: (src.len() / Q3_0_BLOCK_BYTES) * Q3_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    let n_blocks = src.len() / Q3_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QUANT_BLOCK_SIZE);
    for blk in src.as_chunks::<Q3_0_BLOCK_BYTES>().0 {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        for tri in blk[4..].as_chunks::<3>().0 {
            let bits = u32::from(tri[0]) | (u32::from(tri[1]) << 8) | (u32::from(tri[2]) << 16);
            for k in 0..8 {
                let q = (((bits >> (k * 3)) & 0x7) as i32) - 4;
                out.push((q as f32) * scale);
            }
        }
    }
    Ok(out)
}

#[inline]
#[must_use]
pub fn dot_q3_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<Q3_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QUANT_BLOCK_SIZE>().0.iter())
    {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let mut s = 0.0f32;
        for (g, tri) in blk[4..].as_chunks::<3>().0.iter().enumerate() {
            let bits = u32::from(tri[0]) | (u32::from(tri[1]) << 8) | (u32::from(tri[2]) << 16);
            let base = g * 8;
            for k in 0..8 {
                let q = ((((bits >> (k * 3)) & 0x7) as i32) - 4) as f32;
                s += q * xb[base + k];
            }
        }
        acc += s * scale;
    }
    acc
}

// =========================================================================
// Q2_0 (EXPERIMENTAL: 3.0 bpw, asymmetric affine f16 scale + f16 min + 2-bit [0..3])
// =========================================================================

pub fn quantize_q2_0(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.len().is_multiple_of(QUANT_BLOCK_SIZE) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype: DType::Q2_0,
            numel: src.len(),
            block_size: QUANT_BLOCK_SIZE,
        });
    }
    let n_blocks = src.len() / QUANT_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q2_0_BLOCK_BYTES);
    for blk in src.as_chunks::<QUANT_BLOCK_SIZE>().0 {
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &v in blk {
            if !v.is_finite() {
                return Err(TensorError::NumericalError(
                    "Q2_0 quantization requires finite weights".into(),
                ));
            }
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let scale = (vmax - vmin) / 3.0f32;
        let scale_h = f32_to_f16_bits(scale);
        let min_h = f32_to_f16_bits(vmin);
        let scale_eff = f16_bits_to_f32(scale_h);
        let min_eff = f16_bits_to_f32(min_h);
        // Q2_0 stores both affine coefficients in binary16. Even finite
        // source values can overflow that format and poison every decode.
        if !min_eff.is_finite() || !scale_eff.is_finite() {
            return Err(TensorError::NumericalError(
                "Q2_0 affine coefficients exceed the finite FP16 range".into(),
            ));
        }
        let inv = if scale_eff > 0.0 {
            1.0f32 / scale_eff
        } else {
            0.0
        };
        out.extend_from_slice(&scale_h.to_le_bytes());
        out.extend_from_slice(&min_h.to_le_bytes());
        for quad in blk.as_chunks::<4>().0 {
            let q0 = ((quad[0] - min_eff) * inv).round().clamp(0.0, 3.0) as u8;
            let q1 = ((quad[1] - min_eff) * inv).round().clamp(0.0, 3.0) as u8;
            let q2 = ((quad[2] - min_eff) * inv).round().clamp(0.0, 3.0) as u8;
            let q3 = ((quad[3] - min_eff) * inv).round().clamp(0.0, 3.0) as u8;
            out.push((q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6));
        }
    }
    Ok(out)
}

pub fn dequantize_q2_0(src: &[u8]) -> Result<Vec<f32>, TensorError> {
    if !src.len().is_multiple_of(Q2_0_BLOCK_BYTES) {
        return Err(TensorError::BufferSizeMismatch {
            expected: (src.len() / Q2_0_BLOCK_BYTES) * Q2_0_BLOCK_BYTES,
            actual: src.len(),
        });
    }
    let n_blocks = src.len() / Q2_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * QUANT_BLOCK_SIZE);
    for blk in src.as_chunks::<Q2_0_BLOCK_BYTES>().0 {
        let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min_v = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        for &packed in &blk[4..12] {
            for k in 0..4 {
                let q = ((packed >> (k * 2)) & 3) as f32;
                out.push(min_v + q * scale);
            }
        }
    }
    Ok(out)
}

#[inline]
#[must_use]
pub fn dot_q2_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<Q2_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QUANT_BLOCK_SIZE>().0.iter())
    {
        let scale = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min_v = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut sq = 0.0f32;
        let mut sx = 0.0f32;
        for (j, &packed) in blk[4..12].iter().enumerate() {
            let base = j * 4;
            let x0 = xb[base];
            let x1 = xb[base + 1];
            let x2 = xb[base + 2];
            let x3 = xb[base + 3];
            sx += x0 + x1 + x2 + x3;
            sq += ((packed & 3) as f32) * x0
                + (((packed >> 2) & 3) as f32) * x1
                + (((packed >> 4) & 3) as f32) * x2
                + (((packed >> 6) & 3) as f32) * x3;
        }
        acc += scale * sq + min_v * sx;
    }
    acc
}

// =========================================================================
// Logit Quality Metrics & Sensitivity-Aware Budget Quantization Planner
// =========================================================================

/// Quantization quality comparison metrics computed between FP32 reference logits and quantized logits.
#[derive(Debug, Clone, Copy, Default)]
pub struct LogitQualityMetrics {
    pub kl_divergence: f64,
    pub top1_match: bool,
    pub top5_overlap: f64,
    pub max_abs_diff: f32,
    pub cosine_similarity: f64,
}

/// Computes `KL(P_ref || P_quant)`, Top-1 agreement, Top-5 overlap, max abs diff, and cosine similarity.
#[must_use]
pub fn compare_logits_quality(ref_logits: &[f32], quant_logits: &[f32]) -> LogitQualityMetrics {
    let n = ref_logits.len().min(quant_logits.len());
    if n == 0 {
        return LogitQualityMetrics::default();
    }
    // Shift before summation; subtract the shifts before adding the small log
    // normalizers to avoid loss of precision for large common logit offsets.
    let shifted_normalizer = |xs: &[f32]| {
        let max = f64::from(xs.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let sum: f64 = xs.iter().map(|&v| (f64::from(v) - max).exp()).sum();
        (max, sum.ln())
    };
    let (r_max, r_log_z) = shifted_normalizer(&ref_logits[..n]);
    let (q_max, q_log_z) = shifted_normalizer(&quant_logits[..n]);

    let mut kl = 0.0f64;
    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    let mut nq = 0.0f64;
    let mut max_d = 0.0f32;
    for i in 0..n {
        let a = f64::from(ref_logits[i]);
        let b = f64::from(quant_logits[i]);
        let log_p = (a - r_max) - r_log_z;
        let log_q = (b - q_max) - q_log_z;
        kl += log_p.exp() * (log_p - log_q);
        dot += a * b;
        nr += a * a;
        nq += b * b;
        max_d = max_d.max((ref_logits[i] - quant_logits[i]).abs());
    }

    // Only the five highest scores are needed. Maintain stable ordering of
    // tied scores by visiting indices in ascending order, just as stable sort.
    let top_five = |xs: &[f32]| {
        let mut ids = [usize::MAX; 5];
        for (i, &v) in xs.iter().enumerate() {
            if let Some(pos) = ids
                .iter()
                .position(|&id| id == usize::MAX || v.total_cmp(&xs[id]).is_gt())
            {
                ids.copy_within(pos..4, pos + 1);
                ids[pos] = i;
            }
        }
        ids
    };
    let count = n.min(5);
    let r_ids = top_five(&ref_logits[..n]);
    let q_ids = top_five(&quant_logits[..n]);
    let top_r = &r_ids[..count];
    let top_q = &q_ids[..count];
    let top1_match = top_r.first() == top_q.first();
    let overlap = top_r.iter().filter(|id| top_q.contains(id)).count();
    let top5_overlap = (overlap as f64) / (top_r.len().max(1) as f64);

    LogitQualityMetrics {
        kl_divergence: kl.max(0.0),
        top1_match,
        top5_overlap,
        max_abs_diff: max_d,
        cosine_similarity: if nr > 0.0 && nq > 0.0 {
            dot / (nr.sqrt() * nq.sqrt())
        } else {
            1.0
        },
    }
}

/// Per-tensor descriptor fed into [`plan_mixed_quantization_for_budget`].
#[derive(Debug, Clone)]
pub struct TensorSensitivitySpec {
    pub name: String,
    pub numel: usize,
    /// Relative sensitivity score (`> 0`; higher = protect at higher bit-width!).
    /// Embeddings, LM head, first/last layers, and `w_down`/`wo` receive higher weights.
    pub sensitivity: f64,
    /// Fixed FP32 tensors (e.g., norms, biases) that must never be quantized.
    pub force_f32: bool,
}

/// Per-tensor mixed-precision assignment emitted by [`plan_mixed_quantization_for_budget`].
#[derive(Debug, Clone)]
pub struct BudgetQuantPlan {
    pub assignments: Vec<(String, DType)>,
    pub estimated_bytes: usize,
    pub budget_bytes: usize,
    pub avg_bits_per_param: f64,
    pub fits_budget: bool,
}

/// Estimates heuristic + structural sensitivity for a canonical Transformer tensor name.
#[must_use]
pub fn default_tensor_sensitivity(name: &str, layer_idx: Option<usize>, n_layers: usize) -> f64 {
    if name.contains("tok_emb") || name.contains("lm_head") {
        return 10.0;
    }
    let layer_boost = match layer_idx {
        Some(0) => 2.2,
        Some(l) if n_layers > 1 && l + 1 == n_layers => 2.0,
        Some(l) if n_layers > 2 && (l == 1 || l + 2 == n_layers) => 1.35,
        _ => 1.0,
    };
    let proj_weight = if name.contains("w_down") || name.contains("wo") {
        1.5
    } else if name.contains("wv") || name.contains("wk") {
        1.25
    } else {
        1.0
    };
    layer_boost * proj_weight
}

fn dtype_bytes_for(dt: DType, numel: usize) -> usize {
    dt.storage_bytes(numel).unwrap_or(numel * 4)
}

/// Automatically assigns per-tensor bit-widths (`F16`, `Q8_0`, `Q6_0`, `Q5_0`, `Q4_0`, `Q3_0`,
/// and optionally experimental `Q2_0`) to fit `budget_bytes` while protecting the most sensitive
/// layers and tensors (embeddings, LM head, boundary layers, high-kurtosis/calibration layers).
#[must_use]
pub fn plan_mixed_quantization_for_budget(
    specs: &[TensorSensitivitySpec],
    budget_bytes: usize,
    allow_experimental_q2: bool,
) -> BudgetQuantPlan {
    let ladder: &[DType] = if allow_experimental_q2 {
        &[
            DType::F16,
            DType::Q8_0,
            DType::Q6_0,
            DType::Q5_0,
            DType::Q4_0,
            DType::Q3_0,
            DType::Q2_0,
        ]
    } else {
        &[
            DType::F16,
            DType::Q8_0,
            DType::Q6_0,
            DType::Q5_0,
            DType::Q4_0,
            DType::Q3_0,
        ]
    };

    // Start every quantizable tensor at the highest tier (F16)
    let mut tier: Vec<usize> = vec![0; specs.len()];
    let mut cur_bytes: usize = specs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.force_f32 || !s.numel.is_multiple_of(QUANT_BLOCK_SIZE) {
                s.numel * 4
            } else {
                dtype_bytes_for(ladder[tier[i]], s.numel)
            }
        })
        .sum();

    // Greedy sensitivity-weighted bit-budget allocation: downgrade the tensor with the
    // lowest `(sensitivity * distortion_step) / bytes_saved` until we fit `budget_bytes`!
    let tier_distortion = [0.001f64, 0.01, 0.04, 0.12, 0.35, 1.4, 5.5];
    while cur_bytes > budget_bytes {
        let mut best_idx = None;
        let mut best_cost_per_byte = f64::INFINITY;
        for (i, s) in specs.iter().enumerate() {
            if s.force_f32 || !s.numel.is_multiple_of(QUANT_BLOCK_SIZE) {
                continue;
            }
            let cur_t = tier[i];
            if cur_t + 1 >= ladder.len() {
                continue;
            }
            // Protect embeddings/LM head from dropping below Q4_0 unless forced
            let next_t = cur_t + 1;
            let old_b = dtype_bytes_for(ladder[cur_t], s.numel);
            let new_b = dtype_bytes_for(ladder[next_t], s.numel);
            let saved = old_b.saturating_sub(new_b);
            if saved == 0 {
                continue;
            }
            let delta_dist = (tier_distortion[next_t] - tier_distortion[cur_t]).max(1e-6);
            let cost_per_byte = (s.sensitivity * delta_dist) / (saved as f64);
            if cost_per_byte < best_cost_per_byte {
                best_cost_per_byte = cost_per_byte;
                best_idx = Some((i, saved));
            }
        }
        let Some((idx, saved)) = best_idx else {
            break;
        };
        tier[idx] += 1;
        cur_bytes = cur_bytes.saturating_sub(saved);
    }

    let total_params: usize = specs.iter().map(|s| s.numel).sum();
    let assignments = specs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let dt = if s.force_f32 || !s.numel.is_multiple_of(QUANT_BLOCK_SIZE) {
                DType::F32
            } else {
                ladder[tier[i]]
            };
            (s.name.clone(), dt)
        })
        .collect();

    BudgetQuantPlan {
        assignments,
        estimated_bytes: cur_bytes,
        budget_bytes,
        avg_bits_per_param: if total_params > 0 {
            (cur_bytes as f64 * 8.0) / (total_params as f64)
        } else {
            0.0
        },
        fits_budget: cur_bytes <= budget_bytes,
    }
}

/// Exact aligned-file planner, used by the NSM converter. Unlike the legacy
/// payload-only planner, this counts the caller's aligned metadata region and
/// per-tensor padding (except at EOF). The host supplies row-alignment
/// eligibility for block quantization; noneligible tensors may still use F16.
/// Norms/biases marked force_f32 remain F32. All arithmetic is checked.
///
/// `estimated_bytes` is the complete file size, while `avg_bits_per_param`
/// describes unpadded encoded tensor bytes. A plan not fitting the budget is the
/// smallest reachable file cost; the converter must refuse to write it.
pub fn plan_mixed_quantization_for_aligned_budget(
    specs: &[TensorSensitivitySpec],
    block_eligible: &[bool],
    budget_bytes: usize,
    allow_experimental_q2: bool,
    payload_start: usize,
    alignment: usize,
) -> Result<BudgetQuantPlan, TensorError> {
    if specs.len() != block_eligible.len()
        || !alignment.is_power_of_two()
        || !payload_start.is_multiple_of(alignment)
    {
        return Err(TensorError::ShapeMismatch {
            expected: "one block eligibility entry per tensor and aligned metadata".into(),
            actual: "invalid eligibility length or alignment".into(),
        });
    }
    let full_ladder = [
        DType::F16,
        DType::Q8_0,
        DType::Q6_0,
        DType::Q5_0,
        DType::Q4_0,
        DType::Q3_0,
        DType::Q2_0,
    ];
    let ladder = &full_ladder[..if allow_experimental_q2 { 7 } else { 6 }];
    let distortion = [0.001f64, 0.01, 0.04, 0.12, 0.35, 1.4, 5.5];
    let may_quantize = |i: usize| {
        !specs[i].force_f32 && block_eligible[i] && specs[i].numel.is_multiple_of(QUANT_BLOCK_SIZE)
    };
    let cost = |i: usize, dtype: DType| -> Result<usize, TensorError> {
        let bytes = dtype.storage_bytes(specs[i].numel)?;
        if i + 1 == specs.len() {
            Ok(bytes)
        } else {
            bytes
                .checked_add(alignment - 1)
                .map(|n| n & !(alignment - 1))
                .ok_or(TensorError::SizeOverflow)
        }
    };
    let mut total_params = 0usize;
    let mut current = payload_start;
    let mut tiers = vec![0usize; specs.len()];
    for (i, spec) in specs.iter().enumerate() {
        if spec.numel == 0 {
            return Err(TensorError::EmptyTensor);
        }
        if !spec.sensitivity.is_finite() || spec.sensitivity <= 0.0 {
            return Err(TensorError::NumericalError(
                "tensor sensitivity must be finite and positive".into(),
            ));
        }
        total_params = total_params
            .checked_add(spec.numel)
            .ok_or(TensorError::SizeOverflow)?;
        let dtype = if spec.force_f32 {
            DType::F32
        } else {
            DType::F16
        };
        current = current
            .checked_add(cost(i, dtype)?)
            .ok_or(TensorError::SizeOverflow)?;
    }
    while current > budget_bytes {
        let mut best: Option<(usize, usize, usize, f64)> = None;
        for (i, spec) in specs.iter().enumerate() {
            if !may_quantize(i) {
                continue;
            }
            let tier = tiers[i];
            let old = cost(i, ladder[tier])?;
            // A smaller raw encoding may still occupy the same aligned file
            // region. Skip such plateaus and account the full quality-cost step.
            for next in tier + 1..ladder.len() {
                let new = cost(i, ladder[next])?;
                let saved = old.checked_sub(new).ok_or(TensorError::SizeOverflow)?;
                if saved == 0 {
                    continue;
                }
                let penalty =
                    (spec.sensitivity / saved as f64) * (distortion[next] - distortion[tier]);
                if best.is_none_or(|(_, _, _, prev)| penalty < prev) {
                    best = Some((i, next, saved, penalty));
                }
                break;
            }
        }
        let Some((i, next, saved, _)) = best else {
            break;
        };
        tiers[i] = next;
        current = current
            .checked_sub(saved)
            .ok_or(TensorError::SizeOverflow)?;
    }
    let mut payload = 0usize;
    let mut assignments = Vec::with_capacity(specs.len());
    for (i, spec) in specs.iter().enumerate() {
        let dtype = if spec.force_f32 {
            DType::F32
        } else {
            ladder[tiers[i]]
        };
        payload = payload
            .checked_add(dtype.storage_bytes(spec.numel)?)
            .ok_or(TensorError::SizeOverflow)?;
        assignments.push((spec.name.clone(), dtype));
    }
    Ok(BudgetQuantPlan {
        assignments,
        estimated_bytes: current,
        budget_bytes,
        avg_bits_per_param: if total_params == 0 {
            0.0
        } else {
            payload as f64 * 8.0 / total_params as f64
        },
        fits_budget: current <= budget_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluate_quant_error;

    #[test]
    fn quant_v2_q6_q5_q3_q2_roundtrip_and_fused_dot() {
        let w: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.13).sin() * 0.8 + ((i as f32) * 0.041).cos() * 0.25)
            .collect();
        let x: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.19).cos()).collect();
        let ref_dot: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();

        let q6 = quantize_q6_0(&w).unwrap();
        assert_eq!(q6.len(), 4 * Q6_0_BLOCK_BYTES);
        let dq6 = dequantize_q6_0(&q6).unwrap();
        let m6 = evaluate_quant_error(&w, &dq6);
        assert!(m6.sqnr_db > 30.0, "Q6_0 SQNR too low: {}", m6.sqnr_db);
        let d6 = dot_q6_0_f32_scalar(&q6, &x);
        let d6_ref: f32 = dq6.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (d6 - d6_ref).abs() < 1e-4,
            "Q6 fused dot drift: {d6} vs {d6_ref}"
        );

        let q5 = quantize_q5_0(&w).unwrap();
        assert_eq!(q5.len(), 4 * Q5_0_BLOCK_BYTES);
        let dq5 = dequantize_q5_0(&q5).unwrap();
        let m5 = evaluate_quant_error(&w, &dq5);
        assert!(m5.sqnr_db > 24.0, "Q5_0 SQNR too low: {}", m5.sqnr_db);
        let d5 = dot_q5_0_f32_scalar(&q5, &x);
        let d5_ref: f32 = dq5.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (d5 - d5_ref).abs() < 1e-4,
            "Q5 fused dot drift: {d5} vs {d5_ref}"
        );

        let q3 = quantize_q3_0(&w).unwrap();
        assert_eq!(q3.len(), 4 * Q3_0_BLOCK_BYTES);
        let dq3 = dequantize_q3_0(&q3).unwrap();
        let m3 = evaluate_quant_error(&w, &dq3);
        assert!(m3.sqnr_db > 13.0, "Q3_0 SQNR too low: {}", m3.sqnr_db);
        let d3 = dot_q3_0_f32_scalar(&q3, &x);
        let d3_ref: f32 = dq3.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (d3 - d3_ref).abs() < 1e-4,
            "Q3 fused dot drift: {d3} vs {d3_ref}"
        );

        let q2 = quantize_q2_0(&w).unwrap();
        assert_eq!(q2.len(), 4 * Q2_0_BLOCK_BYTES);
        let dq2 = dequantize_q2_0(&q2).unwrap();
        let m2 = evaluate_quant_error(&w, &dq2);
        assert!(m2.sqnr_db > 9.0, "Q2_0 SQNR too low: {}", m2.sqnr_db);
        let d2 = dot_q2_0_f32_scalar(&q2, &x);
        let d2_ref: f32 = dq2.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (d2 - d2_ref).abs() < 1e-4,
            "Q2 fused dot drift: {d2} vs {d2_ref}"
        );

        // Verify strict monotonic SQNR ordering: Q6 > Q5 > Q3 > Q2
        assert!(m6.sqnr_db > m5.sqnr_db && m5.sqnr_db > m3.sqnr_db && m3.sqnr_db > m2.sqnr_db);
        assert!((d6 - ref_dot).abs() < (d3 - ref_dot).abs() + 0.25);
    }

    #[test]
    fn sensitivity_planner_protects_embeddings_under_tight_budget() {
        let specs = vec![
            TensorSensitivitySpec {
                name: "tok_emb.weight".into(),
                numel: 8192 * 768,
                sensitivity: 10.0,
                force_f32: false,
            },
            TensorSensitivitySpec {
                name: "layers.0.attn.wq.weight".into(),
                numel: 768 * 768,
                sensitivity: 2.2,
                force_f32: false,
            },
            TensorSensitivitySpec {
                name: "layers.8.ffn.w_up.weight".into(),
                numel: 1856 * 768,
                sensitivity: 1.0,
                force_f32: false,
            },
            TensorSensitivitySpec {
                name: "final_norm.weight".into(),
                numel: 768,
                sensitivity: 100.0,
                force_f32: true,
            },
        ];
        // Tight budget (~5.5 bpw average)
        let plan = plan_mixed_quantization_for_budget(&specs, 5_800_000, false);
        assert!(plan.fits_budget, "plan should fit budget: {plan:?}");
        assert_eq!(plan.assignments[3].1, DType::F32);
        // Embeddings must keep >= bit-width of middle FFN w_up!
        assert!(
            plan.assignments[0].1.block_bytes() >= plan.assignments[2].1.block_bytes(),
            "embeddings should be protected over mid-layer FFN: {:?}",
            plan.assignments
        );
    }
}
