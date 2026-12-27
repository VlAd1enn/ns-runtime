//! Safe portable scalar CPU reference kernels (100% safe Rust, zero `unsafe`).

use nc_core::DType;
use nc_quant::{
    Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QUANT_BLOCK_SIZE, dot_bf16_f32_scalar, dot_f16_f32_scalar,
    dot_gguf_q2_k_f32_scalar, dot_gguf_q3_k_f32_scalar, dot_gguf_q4_0_f32_scalar,
    dot_gguf_q4_1_f32_scalar, dot_gguf_q4_k_f32_scalar, dot_gguf_q5_0_f32_scalar,
    dot_gguf_q5_1_f32_scalar, dot_gguf_q5_k_f32_scalar, dot_gguf_q6_k_f32_scalar,
    dot_gguf_q8_0_f32_scalar, dot_gguf_q8_k_f32_scalar, dot_q2_0_f32_scalar, dot_q3_0_f32_scalar,
    dot_q4_0_f32_scalar, dot_q5_0_f32_scalar, dot_q6_0_f32_scalar, dot_q8_0_f32_scalar,
};

#[inline]
pub fn rmsnorm_scalar(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * weight[i];
    }
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let limit = n & !7;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut i = 0;
    while i < limit {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
        i += 8;
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

#[inline]
pub fn axpy_f32_scalar(dst: &mut [f32], alpha: f32, src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

#[inline]
pub fn matvec_f32_scalar(out: &mut [f32], w: &[f32], x: &[f32], cols: usize) {
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        *slot = dot_f32_scalar(row, x);
    }
}

/// Computes `out[t, r] = dot(x[t, :], w[r, :])` for `t in 0..m`, `r in 0..n`
/// where `x` is `[m, k]`, `w` is `[n, k]`, and `out_ptr` has row stride `out_stride` (`>= out_col_offset + n`).
///
/// Writes strictly to columns `[out_col_offset..out_col_offset + n]` of each row `t in 0..m`,
/// avoiding overlapping `&mut [f32]` aliasing across parallel workers.
///
/// # Safety
/// Caller must guarantee `x.len() >= m * k`, `w.len() >= n * k`, and exclusive write access to
/// `out_ptr[t * out_stride + out_col_offset .. t * out_stride + out_col_offset + n]` for `t in 0..m`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_nt_f32_scalar_ptr(
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_offset: usize,
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
) {
    for t in 0..m {
        let x_row = &x[t * k..(t + 1) * k];
        let row_base = t * out_stride + out_col_offset;
        for r in 0..n {
            let w_row = &w[r * k..(r + 1) * k];
            let val = dot_f32_scalar(w_row, x_row);
            // SAFETY: Caller guarantees exclusive write access to `row_base + r` (`r < n`, `t < m`).
            unsafe {
                *out_ptr.add(row_base + r) = val;
            }
        }
    }
}

/// Safe slice wrapper for [`matmul_nt_f32_scalar_ptr`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn matmul_nt_f32_scalar(
    out: &mut [f32],
    out_stride: usize,
    out_col_offset: usize,
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
) {
    for t in 0..m {
        let x_row = &x[t * k..(t + 1) * k];
        let out_row =
            &mut out[t * out_stride + out_col_offset..t * out_stride + out_col_offset + n];
        for r in 0..n {
            let w_row = &w[r * k..(r + 1) * k];
            out_row[r] = dot_f32_scalar(w_row, x_row);
        }
    }
}

#[inline]
pub fn softmax_inplace_scalar(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals.iter() {
        if v.is_nan() {
            vals.fill(f32::NAN);
            return;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if max_v == f32::NEG_INFINITY {
        vals.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum == 0.0 || !sum.is_finite() {
        let uniform = 1.0f32 / (vals.len() as f32);
        vals.fill(uniform);
        return;
    }
    let inv = 1.0f32 / sum;
    for v in vals.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn apply_rope_head_scalar(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let x1 = head[i];
        let x2 = head[i + half];
        let c = cos[i];
        let s = sin[i];
        head[i] = x1 * c - x2 * s;
        head[i + half] = x2 * c + x1 * s;
    }
}

/// Interleaved adjacent-pair RoPE matching GGUF Llama/Mistral weights: rotates `(head[2*i], head[2*i+1])`.
#[inline]
pub fn apply_rope_head_interleaved_scalar(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let x0 = head[2 * i];
        let x1 = head[2 * i + 1];
        let c = cos[i];
        let s = sin[i];
        head[2 * i] = x0 * c - x1 * s;
        head[2 * i + 1] = x0 * s + x1 * c;
    }
}

#[inline]
pub fn swiglu_inplace_scalar(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let v = *g;
        let silu = v / (1.0f32 + (-v).exp());
        *g = silu * u;
    }
}

#[inline]
pub fn add_inplace_scalar(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
pub fn matvec_f16_scalar(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let row_bytes = cols * 2;
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        *slot = dot_f16_f32_scalar(row, x);
    }
}

#[inline]
pub fn matvec_bf16_scalar(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let row_bytes = cols * 2;
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        *slot = dot_bf16_f32_scalar(row, x);
    }
}

#[inline]
pub fn matvec_q8_0_scalar(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let row_bytes = (cols / QUANT_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        *slot = dot_q8_0_f32_scalar(row, x);
    }
}

#[inline]
pub fn matvec_q4_0_scalar(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let row_bytes = (cols / QUANT_BLOCK_SIZE) * Q4_0_BLOCK_BYTES;
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        *slot = dot_q4_0_f32_scalar(row, x);
    }
}

type PackedRowDot = fn(&[u8], &[f32]) -> f32;

// The checked backend uses the same decoder table as the scalar fallback.
#[inline]
pub(crate) fn packed_row_dot(dtype: DType) -> Option<PackedRowDot> {
    Some(match dtype {
        DType::Q6_0 => dot_q6_0_f32_scalar,
        DType::Q5_0 => dot_q5_0_f32_scalar,
        DType::Q3_0 => dot_q3_0_f32_scalar,
        DType::Q2_0 => dot_q2_0_f32_scalar,
        DType::GgufQ8_0 => dot_gguf_q8_0_f32_scalar,
        DType::GgufQ4_0 => dot_gguf_q4_0_f32_scalar,
        DType::GgufQ4_1 => dot_gguf_q4_1_f32_scalar,
        DType::GgufQ5_0 => dot_gguf_q5_0_f32_scalar,
        DType::GgufQ5_1 => dot_gguf_q5_1_f32_scalar,
        DType::GgufQ2K => dot_gguf_q2_k_f32_scalar,
        DType::GgufQ3K => dot_gguf_q3_k_f32_scalar,
        DType::GgufQ4K => dot_gguf_q4_k_f32_scalar,
        DType::GgufQ5K => dot_gguf_q5_k_f32_scalar,
        DType::GgufQ6K => dot_gguf_q6_k_f32_scalar,
        DType::GgufQ8K => dot_gguf_q8_k_f32_scalar,
        _ => return None,
    })
}

/// Scalar reference GEMV for GGUF block formats and native Q2_0/Q3_0/Q5_0/Q6_0.
///
/// # Panics
/// Panics on unsupported formats. Use [`crate::CpuBackend::matvec_weight`]
/// for checked format, alignment and buffer-length errors.
#[inline]
pub fn matvec_gguf_scalar(out: &mut [f32], dtype: DType, w_bytes: &[u8], x: &[f32], cols: usize) {
    let dot = packed_row_dot(dtype).expect("unsupported packed GEMV weight representation");
    let row_bytes = (cols / dtype.block_size()) * dtype.block_bytes();
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        *slot = dot(row, x);
    }
}
