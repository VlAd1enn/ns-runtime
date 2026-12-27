//! Pure-Rust binary decoders and fused scalar dot-product kernels for all standard GGUF
//! quantization block layouts:
//! - Stage 1 (32-element blocks): `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`
//! - Stage 2 (256-element K-quant superblocks): `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
//!
//! All layouts match the official GGUF / GGML specification byte-for-byte without depending
//! on llama.cpp or GGML.

use ns_core::{DType, TensorError};

use crate::{bf16_bits_to_f32, f16_bits_to_f32};

pub const GGUF_QK32: usize = 32;
pub const GGUF_QK256: usize = 256;

pub const GGUF_Q8_0_BYTES: usize = 34; // f16 d (2B) + 32 i8 (32B)
pub const GGUF_Q4_0_BYTES: usize = 18; // f16 d (2B) + 16 packed (16B)
pub const GGUF_Q4_1_BYTES: usize = 20; // f16 d (2B) + f16 m (2B) + 16 packed (16B)
pub const GGUF_Q5_0_BYTES: usize = 22; // f16 d (2B) + u32 qh (4B) + 16 packed (16B)
pub const GGUF_Q5_1_BYTES: usize = 24; // f16 d (2B) + f16 m (2B) + u32 qh (4B) + 16 packed (16B)

pub const GGUF_Q2_K_BYTES: usize = 84; // 16 scales + 64 qs + 2 d + 2 dmin
pub const GGUF_Q3_K_BYTES: usize = 110; // 32 hmask + 64 qs + 12 scales + 2 d
pub const GGUF_Q4_K_BYTES: usize = 144; // 2 d + 2 dmin + 12 scales + 128 qs
pub const GGUF_Q5_K_BYTES: usize = 176; // 2 d + 2 dmin + 12 scales + 32 qh + 128 qs
pub const GGUF_Q6_K_BYTES: usize = 210; // 128 ql + 64 qh + 16 scales + 2 d
pub const GGUF_Q8_K_BYTES: usize = 292; // 4 f32 d + 256 qs + 32 bsums

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
fn f32_at(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Unpacks 6-bit scale and 6-bit min for sub-block `j in 0..8` from 12-byte `scales` in `Q4_K`/`Q5_K`.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

// =========================================================================
// Stage 1: 32-element GGUF blocks (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1)
// =========================================================================

/// Dequantizes GGUF `Q8_0` blocks into `out` (`out.len() == n_blocks * 32`).
pub fn dequantize_gguf_q8_0(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q8_0_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK32>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        for (slot, &qb) in dst.iter_mut().zip(&blk[2..34]) {
            *slot = f32::from(qb as i8) * d;
        }
    }
}

/// Fused scalar dot product for GGUF `Q8_0`.
#[inline]
#[must_use]
pub fn dot_gguf_q8_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q8_0_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK32>().0.iter())
    {
        let d = f16_at(blk, 0);
        let mut s = 0.0f32;
        for (&qb, &xv) in blk[2..34].iter().zip(xb.iter()) {
            s += f32::from(qb as i8) * xv;
        }
        acc += s * d;
    }
    acc
}

/// Dequantizes GGUF `Q4_0` (split-half nibble layout: low nibbles = `0..16`, high nibbles = `16..32`).
pub fn dequantize_gguf_q4_0(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q4_0_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK32>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        for j in 0..16 {
            let byte = blk[2 + j];
            let x0 = (i32::from(byte & 0x0F) - 8) as f32;
            let x1 = (i32::from(byte >> 4) - 8) as f32;
            dst[j] = x0 * d;
            dst[j + 16] = x1 * d;
        }
    }
}

/// Fused scalar dot product for GGUF `Q4_0`.
#[inline]
#[must_use]
pub fn dot_gguf_q4_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q4_0_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK32>().0.iter())
    {
        let d = f16_at(blk, 0);
        let mut s = 0.0f32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let q0 = (i32::from(byte & 0x0F) - 8) as f32;
            let q1 = (i32::from(byte >> 4) - 8) as f32;
            s += q0 * xb[j] + q1 * xb[j + 16];
        }
        acc += s * d;
    }
    acc
}

/// Dequantizes GGUF `Q4_1` (split-half unsigned nibbles: `q * d + m`).
pub fn dequantize_gguf_q4_1(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q4_1_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK32>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        let m = f16_at(blk, 2);
        for j in 0..16 {
            let byte = blk[4 + j];
            dst[j] = f32::from(byte & 0x0F) * d + m;
            dst[j + 16] = f32::from(byte >> 4) * d + m;
        }
    }
}

/// Fused scalar dot product for GGUF `Q4_1`.
#[inline]
#[must_use]
pub fn dot_gguf_q4_1_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q4_1_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK32>().0.iter())
    {
        let d = f16_at(blk, 0);
        let m = f16_at(blk, 2);
        let mut sq = 0.0f32;
        let mut sx = 0.0f32;
        for j in 0..16 {
            let byte = blk[4 + j];
            let x0 = xb[j];
            let x1 = xb[j + 16];
            sq += f32::from(byte & 0x0F) * x0 + f32::from(byte >> 4) * x1;
            sx += x0 + x1;
        }
        acc += sq * d + sx * m;
    }
    acc
}

/// Dequantizes GGUF `Q5_0` (5-bit signed symmetric: `((nibble | high_bit<<4) - 16) * d`).
pub fn dequantize_gguf_q5_0(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q5_0_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK32>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        let qh = u32_at(blk, 2);
        for j in 0..16 {
            let byte = blk[6 + j];
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let q0 = ((i32::from(byte & 0x0F) | xh0) - 16) as f32;
            let q1 = ((i32::from(byte >> 4) | xh1) - 16) as f32;
            dst[j] = q0 * d;
            dst[j + 16] = q1 * d;
        }
    }
}

/// Fused scalar dot product for GGUF `Q5_0`.
#[inline]
#[must_use]
pub fn dot_gguf_q5_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q5_0_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK32>().0.iter())
    {
        let d = f16_at(blk, 0);
        let qh = u32_at(blk, 2);
        let mut s = 0.0f32;
        for j in 0..16 {
            let byte = blk[6 + j];
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let q0 = ((i32::from(byte & 0x0F) | xh0) - 16) as f32;
            let q1 = ((i32::from(byte >> 4) | xh1) - 16) as f32;
            s += q0 * xb[j] + q1 * xb[j + 16];
        }
        acc += s * d;
    }
    acc
}

/// Dequantizes GGUF `Q5_1` (5-bit unsigned affine: `(nibble | high_bit<<4) * d + m`).
pub fn dequantize_gguf_q5_1(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q5_1_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK32>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        let m = f16_at(blk, 2);
        let qh = u32_at(blk, 4);
        for j in 0..16 {
            let byte = blk[8 + j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            dst[j] = ((u32::from(byte & 0x0F) | xh0) as f32) * d + m;
            dst[j + 16] = ((u32::from(byte >> 4) | xh1) as f32) * d + m;
        }
    }
}

/// Fused scalar dot product for GGUF `Q5_1`.
#[inline]
#[must_use]
pub fn dot_gguf_q5_1_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q5_1_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK32>().0.iter())
    {
        let d = f16_at(blk, 0);
        let m = f16_at(blk, 2);
        let qh = u32_at(blk, 4);
        let mut sq = 0.0f32;
        let mut sx = 0.0f32;
        for j in 0..16 {
            let byte = blk[8 + j];
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = (u32::from(byte & 0x0F) | xh0) as f32;
            let q1 = (u32::from(byte >> 4) | xh1) as f32;
            let x0 = xb[j];
            let x1 = xb[j + 16];
            sq += q0 * x0 + q1 * x1;
            sx += x0 + x1;
        }
        acc += sq * d + sx * m;
    }
    acc
}

// =========================================================================
// Stage 2: 256-element GGUF K-quant superblocks (Q4_K, Q5_K, Q6_K, Q8_K, Q2_K, Q3_K)
// =========================================================================

/// Dequantizes GGUF `Q4_K` superblocks (256 elements / 144 bytes).
pub fn dequantize_gguf_q4_k(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q4_K_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK256>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        let dmin = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q_off = chunk * 32;
            let out_off = chunk * 64;
            for l in 0..32 {
                let byte = qs[q_off + l];
                dst[out_off + l] = d1 * f32::from(byte & 0x0F) - min1;
                dst[out_off + 32 + l] = d2 * f32::from(byte >> 4) - min2;
            }
            is += 2;
        }
    }
}

/// Fused scalar dot product for GGUF `Q4_K` (zero FP32 weight expansion).
#[inline]
#[must_use]
pub fn dot_gguf_q4_k_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q4_K_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK256>().0.iter())
    {
        let d = f16_at(blk, 0);
        let dmin = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q_off = chunk * 32;
            let x_off = chunk * 64;
            let mut s1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let byte = qs[q_off + l];
                let xl1 = xb[x_off + l];
                let xl2 = xb[x_off + 32 + l];
                s1 += f32::from(byte & 0x0F) * xl1;
                sx1 += xl1;
                s2 += f32::from(byte >> 4) * xl2;
                sx2 += xl2;
            }
            acc += (d1 * s1 - min1 * sx1) + (d2 * s2 - min2 * sx2);
            is += 2;
        }
    }
    acc
}

/// Dequantizes GGUF `Q5_K` superblocks (256 elements / 176 bytes).
pub fn dequantize_gguf_q5_k(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q5_K_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK256>().0.iter_mut())
    {
        let d = f16_at(blk, 0);
        let dmin = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q_off = chunk * 32;
            let out_off = chunk * 64;
            for l in 0..32 {
                let byte = qs[q_off + l];
                let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                dst[out_off + l] = d1 * f32::from((byte & 0x0F) + h1) - min1;
                dst[out_off + 32 + l] = d2 * f32::from((byte >> 4) + h2) - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Fused scalar dot product for GGUF `Q5_K`.
#[inline]
#[must_use]
pub fn dot_gguf_q5_k_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q5_K_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK256>().0.iter())
    {
        let d = f16_at(blk, 0);
        let dmin = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q_off = chunk * 32;
            let x_off = chunk * 64;
            let mut s1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let byte = qs[q_off + l];
                let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                let xl1 = xb[x_off + l];
                let xl2 = xb[x_off + 32 + l];
                s1 += f32::from((byte & 0x0F) + h1) * xl1;
                sx1 += xl1;
                s2 += f32::from((byte >> 4) + h2) * xl2;
                sx2 += xl2;
            }
            acc += (d1 * s1 - min1 * sx1) + (d2 * s2 - min2 * sx2);
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc
}

/// Dequantizes GGUF `Q6_K` superblocks (256 elements / 210 bytes: `128 ql + 64 qh + 16 scales + 2 f16 d`).
pub fn dequantize_gguf_q6_k(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q6_K_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK256>().0.iter_mut())
    {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_at(blk, 208);

        for half in 0..2 {
            let ql_b = half * 64;
            let qh_b = half * 32;
            let sc_b = half * 8;
            let out_b = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (i32::from(ql[ql_b + l] & 0x0F) | (i32::from(qh[qh_b + l] & 3) << 4)) - 32;
                let q2 = (i32::from(ql[ql_b + l + 32] & 0x0F)
                    | (i32::from((qh[qh_b + l] >> 2) & 3) << 4))
                    - 32;
                let q3 =
                    (i32::from(ql[ql_b + l] >> 4) | (i32::from((qh[qh_b + l] >> 4) & 3) << 4)) - 32;
                let q4 = (i32::from(ql[ql_b + l + 32] >> 4)
                    | (i32::from((qh[qh_b + l] >> 6) & 3) << 4))
                    - 32;
                dst[out_b + l] = d * f32::from(sc[sc_b + is] as i8) * (q1 as f32);
                dst[out_b + l + 32] = d * f32::from(sc[sc_b + is + 2] as i8) * (q2 as f32);
                dst[out_b + l + 64] = d * f32::from(sc[sc_b + is + 4] as i8) * (q3 as f32);
                dst[out_b + l + 96] = d * f32::from(sc[sc_b + is + 6] as i8) * (q4 as f32);
            }
        }
    }
}

/// Fused scalar dot product for GGUF `Q6_K`.
#[inline]
#[must_use]
pub fn dot_gguf_q6_k_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q6_K_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK256>().0.iter())
    {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_at(blk, 208);

        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let ql_b = half * 64;
            let qh_b = half * 32;
            let sc_b = half * 8;
            let x_b = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((i32::from(ql[ql_b + l] & 0x0F) | (i32::from(qh[qh_b + l] & 3) << 4))
                    - 32) as f32;
                let q2 = ((i32::from(ql[ql_b + l + 32] & 0x0F)
                    | (i32::from((qh[qh_b + l] >> 2) & 3) << 4))
                    - 32) as f32;
                let q3 = ((i32::from(ql[ql_b + l] >> 4)
                    | (i32::from((qh[qh_b + l] >> 4) & 3) << 4))
                    - 32) as f32;
                let q4 = ((i32::from(ql[ql_b + l + 32] >> 4)
                    | (i32::from((qh[qh_b + l] >> 6) & 3) << 4))
                    - 32) as f32;
                blk_sum += f32::from(sc[sc_b + is] as i8) * q1 * xb[x_b + l]
                    + f32::from(sc[sc_b + is + 2] as i8) * q2 * xb[x_b + l + 32]
                    + f32::from(sc[sc_b + is + 4] as i8) * q3 * xb[x_b + l + 64]
                    + f32::from(sc[sc_b + is + 6] as i8) * q4 * xb[x_b + l + 96];
            }
        }
        acc += d * blk_sum;
    }
    acc
}

/// Dequantizes GGUF `Q8_K` superblocks (256 elements / 292 bytes).
pub fn dequantize_gguf_q8_k(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q8_K_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK256>().0.iter_mut())
    {
        let d = f32_at(blk, 0);
        for (slot, &qb) in dst.iter_mut().zip(&blk[4..260]) {
            *slot = f32::from(qb as i8) * d;
        }
    }
}

/// Fused scalar dot product for GGUF `Q8_K`.
#[inline]
#[must_use]
pub fn dot_gguf_q8_k_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q8_K_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK256>().0.iter())
    {
        let d = f32_at(blk, 0);
        let mut s = 0.0f32;
        for (&qb, &xv) in blk[4..260].iter().zip(xb.iter()) {
            s += f32::from(qb as i8) * xv;
        }
        acc += s * d;
    }
    acc
}

/// Dequantizes GGUF `Q2_K` superblocks (256 elements / 84 bytes).
pub fn dequantize_gguf_q2_k(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q2_K_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK256>().0.iter_mut())
    {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_at(blk, 80);
        let dmin = f16_at(blk, 82);

        let mut is = 0usize;
        let mut out_idx = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let mut shift = 0u32;
            for _ in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0F);
                let ml = dmin * f32::from(sc >> 4);
                for &qb in &q[..16] {
                    dst[out_idx] = dl * f32::from((qb >> shift) & 3) - ml;
                    out_idx += 1;
                }
                let sc2 = scales[is];
                is += 1;
                let dl2 = d * f32::from(sc2 & 0x0F);
                let ml2 = dmin * f32::from(sc2 >> 4);
                for &qb in &q[16..32] {
                    dst[out_idx] = dl2 * f32::from((qb >> shift) & 3) - ml2;
                    out_idx += 1;
                }
                shift += 2;
            }
        }
    }
}

/// Fused scalar dot product for GGUF `Q2_K`.
#[inline]
#[must_use]
pub fn dot_gguf_q2_k_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut tmp = [0.0f32; GGUF_QK256];
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q2_K_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK256>().0.iter())
    {
        dequantize_gguf_q2_k(blk, &mut tmp);
        for i in 0..GGUF_QK256 {
            acc += tmp[i] * xb[i];
        }
    }
    acc
}

/// Dequantizes GGUF `Q3_K` superblocks (256 elements / 110 bytes).
pub fn dequantize_gguf_q3_k(src: &[u8], out: &mut [f32]) {
    for (blk, dst) in src
        .as_chunks::<GGUF_Q3_K_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<GGUF_QK256>().0.iter_mut())
    {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let raw_sc = &blk[96..108];
        let d_all = f16_at(blk, 108);

        let a0 = u32_at(raw_sc, 0);
        let a1 = u32_at(raw_sc, 4);
        let a2 = u32_at(raw_sc, 8);
        const KMASK1: u32 = 0x0303_0303;
        const KMASK2: u32 = 0x0F0F_0F0F;
        let u0 = (a0 & KMASK2) | (((a2) & KMASK1) << 4);
        let u1 = (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4);
        let u2 = ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4);
        let u3 = ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4);
        let mut sc = [0i8; 16];
        for (chunk_i, word) in [u0, u1, u2, u3].into_iter().enumerate() {
            for (b_i, byte) in word.to_le_bytes().into_iter().enumerate() {
                sc[chunk_i * 4 + b_i] = (i32::from(byte) - 32) as i8;
            }
        }

        let mut is = 0usize;
        let mut out_idx = 0usize;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let mut shift = 0u32;
            for _ in 0..4 {
                let dl1 = d_all * f32::from(sc[is]);
                is += 1;
                for l in 0..16 {
                    let qv =
                        i32::from((q[l] >> shift) & 3) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    dst[out_idx] = dl1 * (qv as f32);
                    out_idx += 1;
                }
                let dl2 = d_all * f32::from(sc[is]);
                is += 1;
                for l in 0..16 {
                    let qv = i32::from((q[l + 16] >> shift) & 3)
                        - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                    dst[out_idx] = dl2 * (qv as f32);
                    out_idx += 1;
                }
                shift += 2;
                m <<= 1;
            }
        }
    }
}

/// Fused scalar dot product for GGUF `Q3_K`.
#[inline]
#[must_use]
pub fn dot_gguf_q3_k_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut tmp = [0.0f32; GGUF_QK256];
    let mut acc = 0.0f32;
    for (blk, xb) in w
        .as_chunks::<GGUF_Q3_K_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<GGUF_QK256>().0.iter())
    {
        dequantize_gguf_q3_k(blk, &mut tmp);
        for i in 0..GGUF_QK256 {
            acc += tmp[i] * xb[i];
        }
    }
    acc
}

/// Generic row dequantizer supporting F32, F16, BF16, NSM Q8_0/Q4_0, and all GGUF quant types.
pub fn dequantize_row_to_f32(dtype: DType, src: &[u8], out: &mut [f32]) -> Result<(), TensorError> {
    let req = dtype.storage_bytes(out.len())?;
    if src.len() < req {
        return Err(TensorError::BufferSizeMismatch {
            expected: req,
            actual: src.len(),
        });
    }
    let s = &src[..req];
    match dtype {
        DType::F32 => {
            for (slot, &c) in out.iter_mut().zip(s.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes(c);
            }
        }
        DType::F16 => {
            for (slot, &c) in out.iter_mut().zip(s.as_chunks::<2>().0) {
                *slot = f16_bits_to_f32(u16::from_le_bytes(c));
            }
        }
        DType::BF16 => {
            for (slot, &c) in out.iter_mut().zip(s.as_chunks::<2>().0) {
                *slot = bf16_bits_to_f32(u16::from_le_bytes(c));
            }
        }
        DType::Q8_0 => {
            let v = crate::dequantize_q8_0(s)?;
            out.copy_from_slice(&v);
        }
        DType::Q4_0 => {
            let v = crate::dequantize_q4_0(s)?;
            out.copy_from_slice(&v);
        }
        DType::Q6_0 => {
            let v = crate::dequantize_q6_0(s)?;
            out.copy_from_slice(&v);
        }
        DType::Q5_0 => {
            let v = crate::dequantize_q5_0(s)?;
            out.copy_from_slice(&v);
        }
        DType::Q3_0 => {
            let v = crate::dequantize_q3_0(s)?;
            out.copy_from_slice(&v);
        }
        DType::Q2_0 => {
            let v = crate::dequantize_q2_0(s)?;
            out.copy_from_slice(&v);
        }
        DType::GgufQ8_0 => dequantize_gguf_q8_0(s, out),
        DType::GgufQ4_0 => dequantize_gguf_q4_0(s, out),
        DType::GgufQ4_1 => dequantize_gguf_q4_1(s, out),
        DType::GgufQ5_0 => dequantize_gguf_q5_0(s, out),
        DType::GgufQ5_1 => dequantize_gguf_q5_1(s, out),
        DType::GgufQ2K => dequantize_gguf_q2_k(s, out),
        DType::GgufQ3K => dequantize_gguf_q3_k(s, out),
        DType::GgufQ4K => dequantize_gguf_q4_k(s, out),
        DType::GgufQ5K => dequantize_gguf_q5_k(s, out),
        DType::GgufQ6K => dequantize_gguf_q6_k(s, out),
        DType::GgufQ8K => dequantize_gguf_q8_k(s, out),
        other => return Err(TensorError::UnsupportedDType(other)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f32_to_f16_bits;

    #[test]
    fn gguf_all_quant_formats_fused_dot_matches_dequant_dot() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
        let d_bits = f32_to_f16_bits(0.25).to_le_bytes();
        let m_bits = f32_to_f16_bits(-0.125).to_le_bytes();

        // 1. GGUF Q8_0 (8 blocks = 256 elems)
        let mut q8 = Vec::new();
        for b in 0..8u8 {
            q8.extend_from_slice(&d_bits);
            for j in 0..32u8 {
                q8.push(((j as i8).wrapping_mul(3).wrapping_add(b as i8)) as u8);
            }
        }
        let mut dq = vec![0.0f32; 256];
        dequantize_gguf_q8_0(&q8, &mut dq);
        let ref_dot: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q8_0_f32_scalar(&q8, &x) - ref_dot).abs() < 1e-4);

        // 2. GGUF Q4_0
        let mut q4 = Vec::new();
        for b in 0..8u8 {
            q4.extend_from_slice(&d_bits);
            for j in 0..16u8 {
                q4.push(((j + b) & 0x0F) | (((15 - j) & 0x0F) << 4));
            }
        }
        dequantize_gguf_q4_0(&q4, &mut dq);
        let ref_dot: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q4_0_f32_scalar(&q4, &x) - ref_dot).abs() < 1e-4);

        // 3. GGUF Q4_1
        let mut q41 = Vec::new();
        for b in 0..8u8 {
            q41.extend_from_slice(&d_bits);
            q41.extend_from_slice(&m_bits);
            for j in 0..16u8 {
                q41.push(((j * 3 + b) & 0x0F) | (((j * 5 + 1) & 0x0F) << 4));
            }
        }
        dequantize_gguf_q4_1(&q41, &mut dq);
        let ref_dot: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q4_1_f32_scalar(&q41, &x) - ref_dot).abs() < 1e-4);

        // 4. GGUF Q5_0 & Q5_1
        let mut q50 = Vec::new();
        let mut q51 = Vec::new();
        for b in 0..8u32 {
            q50.extend_from_slice(&d_bits);
            q50.extend_from_slice(&(0xA5A5_5A5Au32 ^ b).to_le_bytes());
            q51.extend_from_slice(&d_bits);
            q51.extend_from_slice(&m_bits);
            q51.extend_from_slice(&(0x3C3C_C3C3u32 ^ b).to_le_bytes());
            for j in 0..16u8 {
                q50.push(j.wrapping_mul(17));
                q51.push(j.wrapping_mul(19));
            }
        }
        dequantize_gguf_q5_0(&q50, &mut dq);
        let ref50: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q5_0_f32_scalar(&q50, &x) - ref50).abs() < 1e-4);

        dequantize_gguf_q5_1(&q51, &mut dq);
        let ref51: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q5_1_f32_scalar(&q51, &x) - ref51).abs() < 1e-4);

        // 5. GGUF Q4_K, Q5_K, Q6_K, Q8_K, Q2_K, Q3_K
        let mut q4k = vec![0u8; GGUF_Q4_K_BYTES];
        q4k[0..2].copy_from_slice(&d_bits);
        q4k[2..4].copy_from_slice(&m_bits);
        for (i, b) in q4k.iter_mut().enumerate().skip(4) {
            *b = ((i * 37) & 0xFF) as u8;
        }
        dequantize_gguf_q4_k(&q4k, &mut dq);
        let ref4k: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q4_k_f32_scalar(&q4k, &x) - ref4k).abs() < 1e-3);

        let mut q5k = vec![0u8; GGUF_Q5_K_BYTES];
        q5k[0..2].copy_from_slice(&d_bits);
        q5k[2..4].copy_from_slice(&m_bits);
        for (i, b) in q5k.iter_mut().enumerate().skip(4) {
            *b = ((i * 53) & 0xFF) as u8;
        }
        dequantize_gguf_q5_k(&q5k, &mut dq);
        let ref5k: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q5_k_f32_scalar(&q5k, &x) - ref5k).abs() < 1e-3);

        let mut q6k = vec![0u8; GGUF_Q6_K_BYTES];
        for (i, b) in q6k[..208].iter_mut().enumerate() {
            *b = ((i * 29) & 0xFF) as u8;
        }
        q6k[208..210].copy_from_slice(&d_bits);
        dequantize_gguf_q6_k(&q6k, &mut dq);
        let ref6k: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q6_k_f32_scalar(&q6k, &x) - ref6k).abs() < 1e-3);

        let mut q8k = vec![0u8; GGUF_Q8_K_BYTES];
        q8k[0..4].copy_from_slice(&0.125f32.to_le_bytes());
        for (i, b) in q8k[4..260].iter_mut().enumerate() {
            *b = (((i + 4) as i32 - 128) as i8) as u8;
        }
        dequantize_gguf_q8_k(&q8k, &mut dq);
        let ref8k: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q8_k_f32_scalar(&q8k, &x) - ref8k).abs() < 1e-4);

        let mut q2k = vec![0u8; GGUF_Q2_K_BYTES];
        for (i, b) in q2k[..80].iter_mut().enumerate() {
            *b = ((i * 41) & 0xFF) as u8;
        }
        q2k[80..82].copy_from_slice(&d_bits);
        q2k[82..84].copy_from_slice(&m_bits);
        dequantize_gguf_q2_k(&q2k, &mut dq);
        let ref2k: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q2_k_f32_scalar(&q2k, &x) - ref2k).abs() < 1e-4);

        let mut q3k = vec![0u8; GGUF_Q3_K_BYTES];
        for (i, b) in q3k[..108].iter_mut().enumerate() {
            *b = ((i * 47) & 0xFF) as u8;
        }
        q3k[108..110].copy_from_slice(&d_bits);
        dequantize_gguf_q3_k(&q3k, &mut dq);
        let ref3k: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_gguf_q3_k_f32_scalar(&q3k, &x) - ref3k).abs() < 1e-4);
    }
}
