//! Explicit x86/x86-64 SIMD compute micro-kernels using `std::arch` intrinsics
//! with runtime CPUID feature dispatch (works in portable builds without `-C target-cpu=native`).
//!
//! Includes:
//! - AVX2 + FMA 4-row register-blocked FP32 GEMV and 4x2 register-tiled GEMM
//! - AVX-512F 4-row register-blocked FP32 GEMV and 4x4 register-tiled GEMM
//! - AVX2 + FMA + F16C hardware FP16 GEMV
//! - AVX2 + FMA fused Q8_0 and Q4_0 GEMV (zero FP32 weight expansion)
//! - Vectorized RMSNorm, dot product, and AXPY

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use nc_quant::{
    GGUF_Q4_0_BYTES, GGUF_Q4_K_BYTES, GGUF_Q5_0_BYTES, GGUF_Q6_K_BYTES, GGUF_Q8_0_BYTES, GGUF_QK32,
    GGUF_QK256, Q4_0_BLOCK_BYTES, Q6_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QUANT_BLOCK_SIZE,
    f16_bits_to_f32,
};

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// AVX2 + FMA vectorized dot product.
///
/// # Safety
/// Caller must guarantee AVX2 and FMA are supported on this CPU and `a.len() == b.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let limit16 = n & !15;

    // SAFETY: `i + 16 <= n` guarantees all 16-float unaligned loads stay within `a` and `b`.
    unsafe {
        while i < limit16 {
            let va0 = _mm256_loadu_ps(ap.add(i));
            let vb0 = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

            let va1 = _mm256_loadu_ps(ap.add(i + 8));
            let vb1 = _mm256_loadu_ps(bp.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let va0 = _mm256_loadu_ps(ap.add(i));
            let vb0 = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
}

/// AVX2 + FMA vectorized AXPY (`dst[i] += alpha * src[i]`).
///
/// # Safety
/// Caller must guarantee AVX2 and FMA support and `dst.len() == src.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_avx2_fma(dst: &mut [f32], alpha: f32, src: &[f32]) {
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;

    // SAFETY: Loop guard `i + 8 <= n` ensures valid unaligned 8-float accesses.
    unsafe {
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(dp.add(i));
            let vs = _mm256_loadu_ps(sp.add(i));
            let res = _mm256_fmadd_ps(va, vs, vd);
            _mm256_storeu_ps(dp.add(i), res);
            i += 8;
        }
        while i < n {
            *dp.add(i) += alpha * *sp.add(i);
            i += 1;
        }
    }
}

/// AVX2 + FMA vectorized RMSNorm.
///
/// # Safety
/// Caller must guarantee AVX2 and FMA support and `out.len() == x.len() == weight.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rmsnorm_avx2_fma(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    // SAFETY: All pointer offsets are strictly `< n`.
    unsafe {
        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(xp.add(i));
            let v1 = _mm256_loadu_ps(xp.add(i + 8));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let v0 = _mm256_loadu_ps(xp.add(i));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            i += 8;
        }
        let mut ss = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            let v = *xp.add(i);
            ss += v * v;
            i += 1;
        }
        let scale = 1.0f32 / (ss / (n as f32) + eps).sqrt();
        let vs = _mm256_set1_ps(scale);

        let mut j = 0usize;
        while j + 8 <= n {
            let vx = _mm256_loadu_ps(xp.add(j));
            let vw = _mm256_loadu_ps(wp.add(j));
            let scaled = _mm256_mul_ps(_mm256_mul_ps(vx, vs), vw);
            _mm256_storeu_ps(op.add(j), scaled);
            j += 8;
        }
        while j < n {
            *op.add(j) = *xp.add(j) * scale * *wp.add(j);
            j += 1;
        }
    }
}

/// AVX2 + FMA 4-row register-blocked FP32 GEMV (`out = w * x`).
///
/// Loads each 8-float chunk of `x` once and multiplies against 4 matrix rows simultaneously,
/// cutting `x` loads by 4× and saturating dual FMA execution units.
///
/// # Safety
/// Caller must guarantee AVX2 and FMA support, `w.len() >= out.len() * cols`, and `x.len() >= cols`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_f32_avx2_fma(out: &mut [f32], w: &[f32], x: &[f32], cols: usize) {
    let rows = out.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut r = 0usize;

    // SAFETY: Every pointer arithmetic step is bounded by `rows * cols <= w.len()` and `cols <= x.len()`.
    unsafe {
        while r + 4 <= rows {
            let r0 = wp.add(r * cols);
            let r1 = wp.add((r + 1) * cols);
            let r2 = wp.add((r + 2) * cols);
            let r3 = wp.add((r + 3) * cols);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut b0 = _mm256_setzero_ps();
            let mut b1 = _mm256_setzero_ps();
            let mut b2 = _mm256_setzero_ps();
            let mut b3 = _mm256_setzero_ps();

            let mut c = 0usize;
            while c + 16 <= cols {
                let xv0 = _mm256_loadu_ps(xp.add(c));
                let xv1 = _mm256_loadu_ps(xp.add(c + 8));

                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(c)), xv0, a0);
                b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(c + 8)), xv1, b0);

                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(c)), xv0, a1);
                b1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(c + 8)), xv1, b1);

                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(c)), xv0, a2);
                b2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(c + 8)), xv1, b2);

                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(c)), xv0, a3);
                b3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(c + 8)), xv1, b3);
                c += 16;
            }
            while c + 8 <= cols {
                let xv0 = _mm256_loadu_ps(xp.add(c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(c)), xv0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(c)), xv0, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(c)), xv0, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(c)), xv0, a3);
                c += 8;
            }

            let mut s0 = hsum256_ps(_mm256_add_ps(a0, b0));
            let mut s1 = hsum256_ps(_mm256_add_ps(a1, b1));
            let mut s2 = hsum256_ps(_mm256_add_ps(a2, b2));
            let mut s3 = hsum256_ps(_mm256_add_ps(a3, b3));

            while c < cols {
                let xv = *xp.add(c);
                s0 += *r0.add(c) * xv;
                s1 += *r1.add(c) * xv;
                s2 += *r2.add(c) * xv;
                s3 += *r3.add(c) * xv;
                c += 1;
            }

            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }

        while r < rows {
            let row = &w[r * cols..(r + 1) * cols];
            out[r] = dot_f32_avx2_fma(row, &x[..cols]);
            r += 1;
        }
    }
}

/// AVX2 + FMA register-tiled batched GEMM (`out[t, r] = dot(x[t, :], w[r, :])`).
///
/// Uses a `4 token rows × 2 weight rows` register tile (8 YMM accumulators + 6 operand regs)
/// and writes directly through `out_ptr` to strictly disjoint column ranges `[out_col_offset..+n]`
/// (zero overlapping `&mut [f32]` aliasing across parallel workers!).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `x.len() >= m * k`, `w.len() >= n * k`,
/// and exclusive write access to `out_ptr[t * out_stride + out_col_offset + (0..n)]`.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_nt_f32_avx2_fma(
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_offset: usize,
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let xp = x.as_ptr();
    let wp = w.as_ptr();

    // SAFETY: All accesses stay within `[0..m*k]`, `[0..n*k]`, and caller's exclusive columns in `out_ptr`.
    unsafe {
        let mut t = 0usize;
        while t + 4 <= m {
            let x0 = xp.add(t * k);
            let x1 = xp.add((t + 1) * k);
            let x2 = xp.add((t + 2) * k);
            let x3 = xp.add((t + 3) * k);

            let mut r = 0usize;
            while r + 2 <= n {
                let w0 = wp.add(r * k);
                let w1 = wp.add((r + 1) * k);

                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c30 = _mm256_setzero_ps();
                let mut c31 = _mm256_setzero_ps();

                let mut p = 0usize;
                while p + 8 <= k {
                    let wv0 = _mm256_loadu_ps(w0.add(p));
                    let wv1 = _mm256_loadu_ps(w1.add(p));

                    let xv0 = _mm256_loadu_ps(x0.add(p));
                    c00 = _mm256_fmadd_ps(xv0, wv0, c00);
                    c01 = _mm256_fmadd_ps(xv0, wv1, c01);

                    let xv1 = _mm256_loadu_ps(x1.add(p));
                    c10 = _mm256_fmadd_ps(xv1, wv0, c10);
                    c11 = _mm256_fmadd_ps(xv1, wv1, c11);

                    let xv2 = _mm256_loadu_ps(x2.add(p));
                    c20 = _mm256_fmadd_ps(xv2, wv0, c20);
                    c21 = _mm256_fmadd_ps(xv2, wv1, c21);

                    let xv3 = _mm256_loadu_ps(x3.add(p));
                    c30 = _mm256_fmadd_ps(xv3, wv0, c30);
                    c31 = _mm256_fmadd_ps(xv3, wv1, c31);

                    p += 8;
                }

                let mut s00 = hsum256_ps(c00);
                let mut s01 = hsum256_ps(c01);
                let mut s10 = hsum256_ps(c10);
                let mut s11 = hsum256_ps(c11);
                let mut s20 = hsum256_ps(c20);
                let mut s21 = hsum256_ps(c21);
                let mut s30 = hsum256_ps(c30);
                let mut s31 = hsum256_ps(c31);

                while p < k {
                    let wv0 = *w0.add(p);
                    let wv1 = *w1.add(p);
                    s00 += *x0.add(p) * wv0;
                    s01 += *x0.add(p) * wv1;
                    s10 += *x1.add(p) * wv0;
                    s11 += *x1.add(p) * wv1;
                    s20 += *x2.add(p) * wv0;
                    s21 += *x2.add(p) * wv1;
                    s30 += *x3.add(p) * wv0;
                    s31 += *x3.add(p) * wv1;
                    p += 1;
                }

                let col = out_col_offset + r;
                *out_ptr.add(t * out_stride + col) = s00;
                *out_ptr.add(t * out_stride + col + 1) = s01;
                *out_ptr.add((t + 1) * out_stride + col) = s10;
                *out_ptr.add((t + 1) * out_stride + col + 1) = s11;
                *out_ptr.add((t + 2) * out_stride + col) = s20;
                *out_ptr.add((t + 2) * out_stride + col + 1) = s21;
                *out_ptr.add((t + 3) * out_stride + col) = s30;
                *out_ptr.add((t + 3) * out_stride + col + 1) = s31;
                r += 2;
            }

            while r < n {
                let w_row = &w[r * k..(r + 1) * k];
                let col = out_col_offset + r;
                for dt in 0..4 {
                    let x_row = &x[(t + dt) * k..(t + dt + 1) * k];
                    *out_ptr.add((t + dt) * out_stride + col) = dot_f32_avx2_fma(w_row, x_row);
                }
                r += 1;
            }
            t += 4;
        }

        // Remaining 1..3 token rows: disjoint per-row slice `[t * out_stride + out_col_offset .. +n]`
        while t < m {
            let x_row = &x[t * k..(t + 1) * k];
            let dst =
                std::slice::from_raw_parts_mut(out_ptr.add(t * out_stride + out_col_offset), n);
            matvec_f32_avx2_fma(dst, w, x_row, k);
            t += 1;
        }
    }
}

/// AVX-512F 4-row register-blocked FP32 GEMV (16 floats per ZMM register!).
///
/// # Safety
/// Caller must guarantee `avx512f` support and valid slice dimensions.
#[target_feature(enable = "avx512f")]
pub unsafe fn matvec_f32_avx512(out: &mut [f32], w: &[f32], x: &[f32], cols: usize) {
    let rows = out.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut r = 0usize;

    // SAFETY: All pointer offsets are strictly within `w` and `x`.
    unsafe {
        while r + 4 <= rows {
            let r0 = wp.add(r * cols);
            let r1 = wp.add((r + 1) * cols);
            let r2 = wp.add((r + 2) * cols);
            let r3 = wp.add((r + 3) * cols);

            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut b0 = _mm512_setzero_ps();
            let mut b1 = _mm512_setzero_ps();
            let mut b2 = _mm512_setzero_ps();
            let mut b3 = _mm512_setzero_ps();

            let mut c = 0usize;
            while c + 32 <= cols {
                let xv0 = _mm512_loadu_ps(xp.add(c));
                let xv1 = _mm512_loadu_ps(xp.add(c + 16));

                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(c)), xv0, a0);
                b0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(c + 16)), xv1, b0);

                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(c)), xv0, a1);
                b1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(c + 16)), xv1, b1);

                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(c)), xv0, a2);
                b2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(c + 16)), xv1, b2);

                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(c)), xv0, a3);
                b3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(c + 16)), xv1, b3);
                c += 32;
            }
            while c + 16 <= cols {
                let xv0 = _mm512_loadu_ps(xp.add(c));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(c)), xv0, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(c)), xv0, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(c)), xv0, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(c)), xv0, a3);
                c += 16;
            }

            let mut s0 = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
            let mut s1 = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
            let mut s2 = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
            let mut s3 = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));

            while c < cols {
                let xv = *xp.add(c);
                s0 += *r0.add(c) * xv;
                s1 += *r1.add(c) * xv;
                s2 += *r2.add(c) * xv;
                s3 += *r3.add(c) * xv;
                c += 1;
            }

            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }

        while r < rows {
            let row = wp.add(r * cols);
            let mut a0 = _mm512_setzero_ps();
            let mut c = 0usize;
            while c + 16 <= cols {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(row.add(c)), _mm512_loadu_ps(xp.add(c)), a0);
                c += 16;
            }
            let mut s = _mm512_reduce_add_ps(a0);
            while c < cols {
                s += *row.add(c) * *xp.add(c);
                c += 1;
            }
            out[r] = s;
            r += 1;
        }
    }
}

/// AVX-512F 4×4 register-tiled batched GEMM (`out[t, r] = dot(x[t, :], w[r, :])`).
///
/// Writes directly through `out_ptr` to disjoint columns `[out_col_offset..+n]` (zero aliasing UB!).
///
/// # Safety
/// Caller must guarantee `avx512f` support, `x.len() >= m * k`, `w.len() >= n * k`,
/// and exclusive write access to `out_ptr[t * out_stride + out_col_offset + (0..n)]`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn matmul_nt_f32_avx512(
    out_ptr: *mut f32,
    out_stride: usize,
    out_col_offset: usize,
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let xp = x.as_ptr();
    let wp = w.as_ptr();

    // SAFETY: All pointer offsets remain within `[0..m*k]`, `[0..n*k]`, and caller's exclusive columns.
    unsafe {
        let mut t = 0usize;
        while t + 4 <= m {
            let x0 = xp.add(t * k);
            let x1 = xp.add((t + 1) * k);
            let x2 = xp.add((t + 2) * k);
            let x3 = xp.add((t + 3) * k);

            let mut r = 0usize;
            while r + 4 <= n {
                let w0 = wp.add(r * k);
                let w1 = wp.add((r + 1) * k);
                let w2 = wp.add((r + 2) * k);
                let w3 = wp.add((r + 3) * k);

                let mut c00 = _mm512_setzero_ps();
                let mut c01 = _mm512_setzero_ps();
                let mut c02 = _mm512_setzero_ps();
                let mut c03 = _mm512_setzero_ps();
                let mut c10 = _mm512_setzero_ps();
                let mut c11 = _mm512_setzero_ps();
                let mut c12 = _mm512_setzero_ps();
                let mut c13 = _mm512_setzero_ps();
                let mut c20 = _mm512_setzero_ps();
                let mut c21 = _mm512_setzero_ps();
                let mut c22 = _mm512_setzero_ps();
                let mut c23 = _mm512_setzero_ps();
                let mut c30 = _mm512_setzero_ps();
                let mut c31 = _mm512_setzero_ps();
                let mut c32 = _mm512_setzero_ps();
                let mut c33 = _mm512_setzero_ps();

                let mut p = 0usize;
                while p + 16 <= k {
                    let wv0 = _mm512_loadu_ps(w0.add(p));
                    let wv1 = _mm512_loadu_ps(w1.add(p));
                    let wv2 = _mm512_loadu_ps(w2.add(p));
                    let wv3 = _mm512_loadu_ps(w3.add(p));

                    let xv0 = _mm512_loadu_ps(x0.add(p));
                    c00 = _mm512_fmadd_ps(xv0, wv0, c00);
                    c01 = _mm512_fmadd_ps(xv0, wv1, c01);
                    c02 = _mm512_fmadd_ps(xv0, wv2, c02);
                    c03 = _mm512_fmadd_ps(xv0, wv3, c03);

                    let xv1 = _mm512_loadu_ps(x1.add(p));
                    c10 = _mm512_fmadd_ps(xv1, wv0, c10);
                    c11 = _mm512_fmadd_ps(xv1, wv1, c11);
                    c12 = _mm512_fmadd_ps(xv1, wv2, c12);
                    c13 = _mm512_fmadd_ps(xv1, wv3, c13);

                    let xv2 = _mm512_loadu_ps(x2.add(p));
                    c20 = _mm512_fmadd_ps(xv2, wv0, c20);
                    c21 = _mm512_fmadd_ps(xv2, wv1, c21);
                    c22 = _mm512_fmadd_ps(xv2, wv2, c22);
                    c23 = _mm512_fmadd_ps(xv2, wv3, c23);

                    let xv3 = _mm512_loadu_ps(x3.add(p));
                    c30 = _mm512_fmadd_ps(xv3, wv0, c30);
                    c31 = _mm512_fmadd_ps(xv3, wv1, c31);
                    c32 = _mm512_fmadd_ps(xv3, wv2, c32);
                    c33 = _mm512_fmadd_ps(xv3, wv3, c33);

                    p += 16;
                }

                let mut s = [
                    [
                        _mm512_reduce_add_ps(c00),
                        _mm512_reduce_add_ps(c01),
                        _mm512_reduce_add_ps(c02),
                        _mm512_reduce_add_ps(c03),
                    ],
                    [
                        _mm512_reduce_add_ps(c10),
                        _mm512_reduce_add_ps(c11),
                        _mm512_reduce_add_ps(c12),
                        _mm512_reduce_add_ps(c13),
                    ],
                    [
                        _mm512_reduce_add_ps(c20),
                        _mm512_reduce_add_ps(c21),
                        _mm512_reduce_add_ps(c22),
                        _mm512_reduce_add_ps(c23),
                    ],
                    [
                        _mm512_reduce_add_ps(c30),
                        _mm512_reduce_add_ps(c31),
                        _mm512_reduce_add_ps(c32),
                        _mm512_reduce_add_ps(c33),
                    ],
                ];

                while p < k {
                    let wv = [*w0.add(p), *w1.add(p), *w2.add(p), *w3.add(p)];
                    let xv = [*x0.add(p), *x1.add(p), *x2.add(p), *x3.add(p)];
                    for dt in 0..4 {
                        for dr in 0..4 {
                            s[dt][dr] += xv[dt] * wv[dr];
                        }
                    }
                    p += 1;
                }

                let col = out_col_offset + r;
                for (dt, row_s) in s.iter().enumerate() {
                    let row_base = (t + dt) * out_stride + col;
                    *out_ptr.add(row_base) = row_s[0];
                    *out_ptr.add(row_base + 1) = row_s[1];
                    *out_ptr.add(row_base + 2) = row_s[2];
                    *out_ptr.add(row_base + 3) = row_s[3];
                }
                r += 4;
            }

            while r < n {
                let col = out_col_offset + r;
                let w_row = &w[r * k..(r + 1) * k];
                for dt in 0..4 {
                    let x_row = &x[(t + dt) * k..(t + dt + 1) * k];
                    let mut acc = _mm512_setzero_ps();
                    let mut p = 0usize;
                    while p + 16 <= k {
                        acc = _mm512_fmadd_ps(
                            _mm512_loadu_ps(w_row.as_ptr().add(p)),
                            _mm512_loadu_ps(x_row.as_ptr().add(p)),
                            acc,
                        );
                        p += 16;
                    }
                    let mut sum = _mm512_reduce_add_ps(acc);
                    while p < k {
                        sum += w_row[p] * x_row[p];
                        p += 1;
                    }
                    *out_ptr.add((t + dt) * out_stride + col) = sum;
                }
                r += 1;
            }
            t += 4;
        }

        while t < m {
            let x_row = &x[t * k..(t + 1) * k];
            let dst =
                std::slice::from_raw_parts_mut(out_ptr.add(t * out_stride + out_col_offset), n);
            matvec_f32_avx512(dst, w, x_row, k);
            t += 1;
        }
    }
}

/// Hardware F16C + AVX2 + FMA fused FP16 GEMV (4-row register blocked).
///
/// # Safety
/// Caller must guarantee `avx2`, `fma`, and `f16c` support and valid buffer dimensions.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matvec_f16_avx2_f16c(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let rows = out.len();
    let row_bytes = cols * 2;
    let wp = w_bytes.as_ptr();
    let xp = x.as_ptr();
    let mut r = 0usize;

    // SAFETY: All loads are bounded by `rows * row_bytes <= w_bytes.len()` and `cols <= x.len()`.
    unsafe {
        while r + 4 <= rows {
            let r0 = wp.add(r * row_bytes);
            let r1 = wp.add((r + 1) * row_bytes);
            let r2 = wp.add((r + 2) * row_bytes);
            let r3 = wp.add((r + 3) * row_bytes);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut c = 0usize;
            while c + 8 <= cols {
                let xv = _mm256_loadu_ps(xp.add(c));
                let boff = c * 2;
                let w0 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(boff).cast::<__m128i>()));
                let w1 = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(boff).cast::<__m128i>()));
                let w2 = _mm256_cvtph_ps(_mm_loadu_si128(r2.add(boff).cast::<__m128i>()));
                let w3 = _mm256_cvtph_ps(_mm_loadu_si128(r3.add(boff).cast::<__m128i>()));

                a0 = _mm256_fmadd_ps(w0, xv, a0);
                a1 = _mm256_fmadd_ps(w1, xv, a1);
                a2 = _mm256_fmadd_ps(w2, xv, a2);
                a3 = _mm256_fmadd_ps(w3, xv, a3);
                c += 8;
            }

            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            while c < cols {
                let xv = *xp.add(c);
                let boff = c * 2;
                let b0 = u16::from_le_bytes([*r0.add(boff), *r0.add(boff + 1)]);
                let b1 = u16::from_le_bytes([*r1.add(boff), *r1.add(boff + 1)]);
                let b2 = u16::from_le_bytes([*r2.add(boff), *r2.add(boff + 1)]);
                let b3 = u16::from_le_bytes([*r3.add(boff), *r3.add(boff + 1)]);
                s0 += nc_quant::f16_bits_to_f32(b0) * xv;
                s1 += nc_quant::f16_bits_to_f32(b1) * xv;
                s2 += nc_quant::f16_bits_to_f32(b2) * xv;
                s3 += nc_quant::f16_bits_to_f32(b3) * xv;
                c += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }

        while r < rows {
            let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = _mm256_setzero_ps();
            let mut c = 0usize;
            while c + 8 <= cols {
                let xv = _mm256_loadu_ps(xp.add(c));
                let wv =
                    _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(c * 2).cast::<__m128i>()));
                acc = _mm256_fmadd_ps(wv, xv, acc);
                c += 8;
            }
            let mut s = hsum256_ps(acc);
            while c < cols {
                let b = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
                s += nc_quant::f16_bits_to_f32(b) * x[c];
                c += 1;
            }
            out[r] = s;
            r += 1;
        }
    }
}

/// AVX2 + FMA 4-row register-blocked BF16 GEMV (works on any AVX2 CPU via zero-extend + << 16).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support and valid buffer dimensions.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_bf16_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let rows = out.len();
    let row_bytes = cols * 2;
    let wp = w_bytes.as_ptr();
    let xp = x.as_ptr();
    let mut r = 0usize;

    // SAFETY: All loads are bounded by `rows * row_bytes <= w_bytes.len()` and `cols <= x.len()`.
    unsafe {
        while r + 4 <= rows {
            let r0 = wp.add(r * row_bytes);
            let r1 = wp.add((r + 1) * row_bytes);
            let r2 = wp.add((r + 2) * row_bytes);
            let r3 = wp.add((r + 3) * row_bytes);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut c = 0usize;
            while c + 8 <= cols {
                let xv = _mm256_loadu_ps(xp.add(c));
                let boff = c * 2;
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(r0.add(boff).cast::<__m128i>())),
                    16,
                ));
                let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(r1.add(boff).cast::<__m128i>())),
                    16,
                ));
                let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(r2.add(boff).cast::<__m128i>())),
                    16,
                ));
                let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(r3.add(boff).cast::<__m128i>())),
                    16,
                ));

                a0 = _mm256_fmadd_ps(w0, xv, a0);
                a1 = _mm256_fmadd_ps(w1, xv, a1);
                a2 = _mm256_fmadd_ps(w2, xv, a2);
                a3 = _mm256_fmadd_ps(w3, xv, a3);
                c += 8;
            }

            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            while c < cols {
                let xv = *xp.add(c);
                let boff = c * 2;
                s0 += nc_quant::bf16_bits_to_f32(u16::from_le_bytes([
                    *r0.add(boff),
                    *r0.add(boff + 1),
                ])) * xv;
                s1 += nc_quant::bf16_bits_to_f32(u16::from_le_bytes([
                    *r1.add(boff),
                    *r1.add(boff + 1),
                ])) * xv;
                s2 += nc_quant::bf16_bits_to_f32(u16::from_le_bytes([
                    *r2.add(boff),
                    *r2.add(boff + 1),
                ])) * xv;
                s3 += nc_quant::bf16_bits_to_f32(u16::from_le_bytes([
                    *r3.add(boff),
                    *r3.add(boff + 1),
                ])) * xv;
                c += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }

        while r < rows {
            let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = _mm256_setzero_ps();
            let mut c = 0usize;
            while c + 8 <= cols {
                let xv = _mm256_loadu_ps(xp.add(c));
                let wv = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(
                        row.as_ptr().add(c * 2).cast::<__m128i>(),
                    )),
                    16,
                ));
                acc = _mm256_fmadd_ps(wv, xv, acc);
                c += 8;
            }
            let mut s = hsum256_ps(acc);
            while c < cols {
                s += nc_quant::bf16_bits_to_f32(u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]))
                    * x[c];
                c += 1;
            }
            out[r] = s;
            r += 1;
        }
    }
}

/// AVX2 + FMA fused Q8_0 GEMV (dequantizes in registers, zero FP32 weight buffer!).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 32 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_q8_0_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / QUANT_BLOCK_SIZE;
    let row_bytes = n_blocks * Q8_0_BLOCK_BYTES;
    let xp = x.as_ptr();

    // SAFETY: Each block is 36 bytes (4-byte scale + 32 i8 quants) matching 32 floats in `x`.
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                let scale_bits = std::ptr::read_unaligned(blk_ptr.cast::<u32>());
                let scale = _mm256_set1_ps(f32::from_bits(scale_bits));
                let qptr = blk_ptr.add(4);
                let xptr = xp.add(b * 32);

                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.cast::<__m128i>(),
                )));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.add(8).cast::<__m128i>(),
                )));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.add(16).cast::<__m128i>(),
                )));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.add(24).cast::<__m128i>(),
                )));

                let mut blk_acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xptr));
                blk_acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xptr.add(8)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xptr.add(16)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xptr.add(24)), blk_acc);

                total = _mm256_fmadd_ps(blk_acc, scale, total);
                blk_ptr = blk_ptr.add(Q8_0_BLOCK_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

/// AVX2 + FMA fused Q4_0 GEMV (unpacks nibbles in registers, zero FP32 weight buffer!).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 32 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_q4_0_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / QUANT_BLOCK_SIZE;
    let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
    let xp = x.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);

    // SAFETY: Each Q4_0 block is 20 bytes (4-byte scale + 16 packed bytes = 32 elements).
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                if b + 2 < n_blocks {
                    _mm_prefetch::<_MM_HINT_T0>(blk_ptr.add(2 * Q4_0_BLOCK_BYTES).cast::<i8>());
                }
                let scale_bits = std::ptr::read_unaligned(blk_ptr.cast::<u32>());
                let scale = _mm256_set1_ps(f32::from_bits(scale_bits));
                let packed = _mm_loadu_si128(blk_ptr.add(4).cast::<__m128i>());

                // Low nibbles = even indices [0,2,4,...,30], High nibbles = odd indices [1,3,5,...,31]
                let lo_u8 = _mm_and_si128(packed, mask_lo);
                let hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                let lo_i8 = _mm_sub_epi8(lo_u8, bias8);
                let hi_i8 = _mm_sub_epi8(hi_u8, bias8);

                // Interleave back into sequential order [0..16] and [16..32]
                let seq0 = _mm_unpacklo_epi8(lo_i8, hi_i8);
                let seq1 = _mm_unpackhi_epi8(lo_i8, hi_i8);

                let xptr = xp.add(b * 32);

                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(seq0));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(seq0, 8)));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(seq1));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(seq1, 8)));

                let mut blk_acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xptr));
                blk_acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xptr.add(8)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xptr.add(16)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xptr.add(24)), blk_acc);

                total = _mm256_fmadd_ps(blk_acc, scale, total);
                blk_ptr = blk_ptr.add(Q4_0_BLOCK_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

/// AVX2 + FMA fused GGUF `Q8_0` GEMV (34-byte blocks: `f16` scale + 32 `i8`).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 32 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_gguf_q8_0_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / GGUF_QK32;
    let row_bytes = n_blocks * GGUF_Q8_0_BYTES;
    let xp = x.as_ptr();

    // SAFETY: Each GGUF Q8_0 block is 34 bytes (2B f16 scale + 32 i8 quants) matching 32 floats in `x`.
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                if b + 2 < n_blocks {
                    _mm_prefetch::<_MM_HINT_T0>(blk_ptr.add(2 * GGUF_Q8_0_BYTES).cast::<i8>());
                }
                let d_bits = std::ptr::read_unaligned(blk_ptr.cast::<u16>());
                let scale = _mm256_set1_ps(f16_bits_to_f32(d_bits));
                let qptr = blk_ptr.add(2);
                let xptr = xp.add(b * 32);

                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.cast::<__m128i>(),
                )));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.add(8).cast::<__m128i>(),
                )));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.add(16).cast::<__m128i>(),
                )));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    qptr.add(24).cast::<__m128i>(),
                )));

                let mut blk_acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xptr));
                blk_acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xptr.add(8)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xptr.add(16)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xptr.add(24)), blk_acc);

                total = _mm256_fmadd_ps(blk_acc, scale, total);
                blk_ptr = blk_ptr.add(GGUF_Q8_0_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

/// Experimental sixteen-lane GGUF Q8_0 and Q5_0 GEMV. Q5_0 high bits become
/// AVX-512 predicate masks rather than four variable shift/and pipelines.
/// Activations remain FP32; reduction order differs from AVX2.
///
/// # Safety
/// Caller has verified AVX512F, AVX512BW, FMA, and complete rows with columns
/// divisible by 32, exact activation bounds and packed byte lengths.
#[target_feature(enable = "avx512f,avx512bw,fma")]
pub(crate) unsafe fn matvec_gguf_q8_0_avx512_fma(
    out: &mut [f32],
    weights: &[u8],
    x: &[f32],
    cols: usize,
) {
    let stride = cols / GGUF_QK32 * GGUF_Q8_0_BYTES;
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * stride..(r + 1) * stride];
        let mut acc = _mm512_setzero_ps();
        for (block, xb) in row
            .as_chunks::<GGUF_Q8_0_BYTES>()
            .0
            .iter()
            .zip(x[..cols].as_chunks::<32>().0.iter())
        {
            let scale = _mm512_set1_ps(f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]])));
            // SAFETY: block is exactly 34 bytes, the two 16-byte code loads
            // begin at offsets 2 and 18; xb is 32 FP32 values (two 16-wide loads).
            let (q0, q1, x0, x1) = unsafe {
                (
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        block[2..].as_ptr().cast(),
                    ))),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                        block[18..].as_ptr().cast(),
                    ))),
                    _mm512_loadu_ps(xb.as_ptr()),
                    _mm512_loadu_ps(xb[16..].as_ptr()),
                )
            };
            let sum = _mm512_fmadd_ps(q1, x1, _mm512_mul_ps(q0, x0));
            acc = _mm512_fmadd_ps(sum, scale, acc);
        }
        *slot = _mm512_reduce_add_ps(acc);
    }
}

/// Wide exact-code GGUF Q5_0 variant; a cleared high bit subtracts 16 from
/// the corresponding unsigned nibble, while a set high bit leaves it intact.
///
/// # Safety
/// Same ISA and complete row bounds as the wide Q8_0 function.
#[target_feature(enable = "avx512f,avx512bw,fma")]
pub(crate) unsafe fn matvec_gguf_q5_0_avx512_fma(
    out: &mut [f32],
    weights: &[u8],
    x: &[f32],
    cols: usize,
) {
    let stride = cols / GGUF_QK32 * GGUF_Q5_0_BYTES;
    let nibble = _mm_set1_epi8(15);
    let bias = _mm512_set1_epi32(16);
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * stride..(r + 1) * stride];
        let mut acc = _mm512_setzero_ps();
        for (block, xb) in row
            .as_chunks::<GGUF_Q5_0_BYTES>()
            .0
            .iter()
            .zip(x[..cols].as_chunks::<32>().0.iter())
        {
            let scale = _mm512_set1_ps(f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]])));
            let high = u32::from_le_bytes(block[2..6].try_into().unwrap());
            // SAFETY: block has exactly 22 bytes and complete 16-byte nibble
            // payload at offset 6; xb has exactly 32 elements.
            let (packed, x0, x1) = unsafe {
                (
                    _mm_loadu_si128(block[6..].as_ptr().cast()),
                    _mm512_loadu_ps(xb.as_ptr()),
                    _mm512_loadu_ps(xb[16..].as_ptr()),
                )
            };
            let lo = _mm512_cvtepu8_epi32(_mm_and_si128(packed, nibble));
            let hi = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(packed, 4), nibble));
            let q0 = _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(lo, !(high as u16), lo, bias));
            let q1 =
                _mm512_cvtepi32_ps(_mm512_mask_sub_epi32(hi, !((high >> 16) as u16), hi, bias));
            let sum = _mm512_fmadd_ps(q1, x1, _mm512_mul_ps(q0, x0));
            acc = _mm512_fmadd_ps(sum, scale, acc);
        }
        *slot = _mm512_reduce_add_ps(acc);
    }
}

/// AVX2 + FMA fused GGUF `Q4_0` GEMV (18-byte blocks: `f16` scale + 16 split-half packed bytes).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 32 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_gguf_q4_0_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / GGUF_QK32;
    let row_bytes = n_blocks * GGUF_Q4_0_BYTES;
    let xp = x.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);

    // SAFETY: Each GGUF Q4_0 block is 18 bytes (2B f16 scale + 16 packed bytes = 32 split-half elements).
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                if b + 2 < n_blocks {
                    _mm_prefetch::<_MM_HINT_T0>(blk_ptr.add(2 * GGUF_Q4_0_BYTES).cast::<i8>());
                }
                let d_bits = std::ptr::read_unaligned(blk_ptr.cast::<u16>());
                let scale = _mm256_set1_ps(f16_bits_to_f32(d_bits));
                let packed = _mm_loadu_si128(blk_ptr.add(2).cast::<__m128i>());

                // GGUF Q4_0 split-half layout: low nibbles = [0..16], high nibbles = [16..32]!
                let lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask_lo), bias8);
                let hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo), bias8);

                let xptr = xp.add(b * 32);
                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

                let mut blk_acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xptr));
                blk_acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xptr.add(8)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xptr.add(16)), blk_acc);
                blk_acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xptr.add(24)), blk_acc);

                total = _mm256_fmadd_ps(blk_acc, scale, total);
                blk_ptr = blk_ptr.add(GGUF_Q4_0_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

#[inline]
fn q4k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// AVX2 + FMA fused GGUF `Q4_K` GEMV (144-byte superblocks covering 256 elements).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 256 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_gguf_q4_k_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / GGUF_QK256;
    let row_bytes = n_blocks * GGUF_Q4_K_BYTES;
    let xp = x.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);

    // SAFETY: Each Q4_K block is 144 bytes (2 d + 2 dmin + 12 scales + 128 qs) for 256 floats in `x`.
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                if b + 1 < n_blocks {
                    _mm_prefetch::<_MM_HINT_T0>(blk_ptr.add(GGUF_Q4_K_BYTES).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(blk_ptr.add(GGUF_Q4_K_BYTES + 64).cast::<i8>());
                }
                let d = f16_bits_to_f32(std::ptr::read_unaligned(blk_ptr.cast::<u16>()));
                let dmin = f16_bits_to_f32(std::ptr::read_unaligned(blk_ptr.add(2).cast::<u16>()));
                let scales = std::slice::from_raw_parts(blk_ptr.add(4), 12);
                let qs_base = blk_ptr.add(16);
                let x_base = xp.add(b * 256);

                for chunk in 0..4 {
                    let (sc1, m1) = q4k_scale_min(chunk * 2, scales);
                    let (sc2, m2) = q4k_scale_min(chunk * 2 + 1, scales);
                    let vd1 = _mm256_set1_ps(d * f32::from(sc1));
                    let vm1 = _mm256_set1_ps(-(dmin * f32::from(m1)));
                    let vd2 = _mm256_set1_ps(d * f32::from(sc2));
                    let vm2 = _mm256_set1_ps(-(dmin * f32::from(m2)));

                    let qp = qs_base.add(chunk * 32);
                    let x1 = x_base.add(chunk * 64);
                    let x2 = x1.add(32);

                    let p0 = _mm_loadu_si128(qp.cast::<__m128i>());
                    let p1 = _mm_loadu_si128(qp.add(16).cast::<__m128i>());

                    let lo0 = _mm_and_si128(p0, mask_lo);
                    let lo1 = _mm_and_si128(p1, mask_lo);
                    let hi0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo);
                    let hi1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo);

                    // Low nibbles -> x1[0..32]
                    let xv0 = _mm256_loadu_ps(x1);
                    let xv1 = _mm256_loadu_ps(x1.add(8));
                    let xv2 = _mm256_loadu_ps(x1.add(16));
                    let xv3 = _mm256_loadu_ps(x1.add(24));
                    let mut s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), xv0);
                    s1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))),
                        xv1,
                        s1,
                    );
                    s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), xv2, s1);
                    s1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))),
                        xv3,
                        s1,
                    );
                    let sx1 = _mm256_add_ps(_mm256_add_ps(xv0, xv1), _mm256_add_ps(xv2, xv3));
                    total = _mm256_fmadd_ps(vd1, s1, total);
                    total = _mm256_fmadd_ps(vm1, sx1, total);

                    // High nibbles -> x2[0..32]
                    let yv0 = _mm256_loadu_ps(x2);
                    let yv1 = _mm256_loadu_ps(x2.add(8));
                    let yv2 = _mm256_loadu_ps(x2.add(16));
                    let yv3 = _mm256_loadu_ps(x2.add(24));
                    let mut s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), yv0);
                    s2 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))),
                        yv1,
                        s2,
                    );
                    s2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), yv2, s2);
                    s2 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))),
                        yv3,
                        s2,
                    );
                    let sx2 = _mm256_add_ps(_mm256_add_ps(yv0, yv1), _mm256_add_ps(yv2, yv3));
                    total = _mm256_fmadd_ps(vd2, s2, total);
                    total = _mm256_fmadd_ps(vm2, sx2, total);
                }
                blk_ptr = blk_ptr.add(GGUF_Q4_K_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

/// Reuse the activation vectors and their group sums for two adjacent Q4_K
/// output rows. Each row keeps the legacy accumulation order and FMA formula.
/// An odd leftover row uses the existing single-output-row kernel.
///
/// # Safety
/// Caller must guarantee AVX2+FMA, whole 256-column blocks, an x slice of
/// at least cols elements and complete Q4_K weight rows for all output elements.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_gguf_q4_k_paired_rows_avx2_fma(
    out: &mut [f32],
    weights: &[u8],
    x: &[f32],
    cols: usize,
) {
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    let row_bytes = (cols / GGUF_QK256) * GGUF_Q4_K_BYTES;
    let paired = out.len() - out.len() % 2;
    let mask = _mm_set1_epi8(0x0F);
    for (r, slots) in out[..paired].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let start = 2 * r * row_bytes;
        let row0 = &weights[start..start + row_bytes];
        let row1 = &weights[start + row_bytes..start + 2 * row_bytes];
        let mut total = [_mm256_setzero_ps(); 2];
        for ((b0, b1), xb) in row0
            .as_chunks::<GGUF_Q4_K_BYTES>()
            .0
            .iter()
            .zip(row1.as_chunks::<GGUF_Q4_K_BYTES>().0)
            .zip(x[..cols].as_chunks::<GGUF_QK256>().0)
        {
            let blocks = [b0, b1];
            let ds = blocks.map(|b| {
                (
                    f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])),
                    f16_bits_to_f32(u16::from_le_bytes([b[2], b[3]])),
                )
            });
            for chunk in 0..4 {
                let pairs = blocks.map(|b| {
                    let bytes = &b[16 + chunk * 32..16 + (chunk + 1) * 32];
                    // SAFETY: exactly 32 bytes, so both unaligned 16-byte loads fit.
                    unsafe {
                        let p = bytes.as_ptr();
                        (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(16).cast()))
                    }
                });
                for half in 0..2 {
                    let group = 2 * chunk + half;
                    let values = &xb[group * 32..(group + 1) * 32];
                    // SAFETY: exactly 32 floats, so all four unaligned AVX loads fit.
                    let (x0, x1, x2, x3) = unsafe {
                        let p = values.as_ptr();
                        (
                            _mm256_loadu_ps(p),
                            _mm256_loadu_ps(p.add(8)),
                            _mm256_loadu_ps(p.add(16)),
                            _mm256_loadu_ps(p.add(24)),
                        )
                    };
                    let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                    for (((b, (d, dmin)), (p0, p1)), acc) in
                        blocks.into_iter().zip(ds).zip(pairs).zip(&mut total)
                    {
                        let (lo, hi) = if half == 0 {
                            (p0, p1)
                        } else {
                            (_mm_srli_epi16(p0, 4), _mm_srli_epi16(p1, 4))
                        };
                        let lo = _mm_and_si128(lo, mask);
                        let hi = _mm_and_si128(hi, mask);
                        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)));
                        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)));
                        let dot = _mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0));
                        let dot = _mm256_fmadd_ps(w2, x2, dot);
                        let dot = _mm256_fmadd_ps(w3, x3, dot);
                        let (scale, min) = q4k_scale_min(group, &b[4..16]);
                        let scale = _mm256_set1_ps(d * f32::from(scale));
                        let bias = _mm256_set1_ps(-(dmin * f32::from(min)));
                        *acc = _mm256_fmadd_ps(bias, sx, _mm256_fmadd_ps(scale, dot, *acc));
                    }
                }
            }
        }
        // SAFETY: caller verified AVX2 and both accumulators hold eight lanes.
        unsafe {
            slots[0] = hsum256_ps(total[0]);
            slots[1] = hsum256_ps(total[1]);
        }
    }
    if paired != out.len() {
        // SAFETY: remaining output has one complete weight row, x and CPU features
        // were validated by the same caller as for the paired path.
        unsafe {
            matvec_gguf_q4_k_avx2_fma(&mut out[paired..], &weights[paired * row_bytes..], x, cols);
        }
    }
}

/// Reuse each packed weight and its scale/minimum for two prefill tokens. This is
/// opt-in; each token keeps exactly the floating-point reduction order of GEMV.
///
/// # Safety
/// Caller verified AVX2+FMA, whole 256-column blocks, two x slices of `cols`
/// floats, same-sized disjoint output slices and sufficient packed weight rows.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_gguf_q4_k_pair_avx2_fma(
    dst: [&mut [f32]; 2],
    w: &[u8],
    x: [&[f32]; 2],
    cols: usize,
) {
    if cols == 0 {
        for out in dst {
            out.fill(0.0);
        }
        return;
    }
    let row_bytes = (cols / GGUF_QK256) * GGUF_Q4_K_BYTES;
    let mask = _mm_set1_epi8(15);
    let [o0, o1] = dst;
    for ((a, b), row) in o0.iter_mut().zip(o1).zip(w.chunks_exact(row_bytes)) {
        let mut acc = [_mm256_setzero_ps(); 2];
        for (bi, block) in row.as_chunks::<GGUF_Q4_K_BYTES>().0.iter().enumerate() {
            let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales = &block[4..16];
            for (chunk, pairs) in block[16..].as_chunks::<32>().0.iter().enumerate() {
                // SAFETY: pairs is exactly 32 bytes; unaligned lanes at 0 and 16 fit.
                let (p0, p1) = unsafe {
                    (
                        _mm_loadu_si128(pairs.as_ptr().cast()),
                        _mm_loadu_si128(pairs.as_ptr().add(16).cast()),
                    )
                };
                for half in 0..2 {
                    let (lo, hi) = if half == 0 {
                        (p0, p1)
                    } else {
                        (_mm_srli_epi16(p0, 4), _mm_srli_epi16(p1, 4))
                    };
                    let lo = _mm_and_si128(lo, mask);
                    let hi = _mm_and_si128(hi, mask);
                    let w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                    let w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)));
                    let w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                    let w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)));
                    let group = 2 * chunk + half;
                    let (sc, min) = q4k_scale_min(group, scales);
                    let scale = _mm256_set1_ps(d * f32::from(sc));
                    let bias = _mm256_set1_ps(-(dmin * f32::from(min)));
                    for (token, sum) in x.iter().zip(&mut acc) {
                        let base = bi * GGUF_QK256 + group * 32;
                        let values = &token[base..base + 32];
                        // SAFETY: values contains exactly 32 floats; all four unaligned loads fit.
                        let (x0, x1, x2, x3) = unsafe {
                            let ptr = values.as_ptr();
                            (
                                _mm256_loadu_ps(ptr),
                                _mm256_loadu_ps(ptr.add(8)),
                                _mm256_loadu_ps(ptr.add(16)),
                                _mm256_loadu_ps(ptr.add(24)),
                            )
                        };
                        let dot = _mm256_fmadd_ps(w1, x1, _mm256_mul_ps(w0, x0));
                        let dot = _mm256_fmadd_ps(w2, x2, dot);
                        let dot = _mm256_fmadd_ps(w3, x3, dot);
                        let sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
                        *sum = _mm256_fmadd_ps(bias, sx, _mm256_fmadd_ps(scale, dot, *sum));
                    }
                }
            }
        }
        // SAFETY: this function is entered only on AVX2+FMA CPUs.
        (*a, *b) = unsafe { (hsum256_ps(acc[0]), hsum256_ps(acc[1])) };
    }
}

/// Decodes two replicated packed 24-bit words (four 6-bit codes each)
/// to eight signed F32 lanes. All modifications are confined to registers.
#[target_feature(enable = "avx2")]
#[inline]
fn ncm_q6_unpack8(packed: __m256i, shuffle: __m256i, shifts: __m256i) -> __m256 {
    let words = _mm256_shuffle_epi8(packed, shuffle);
    let shifted = _mm256_srlv_epi32(words, shifts);
    _mm256_cvtepi32_ps(_mm256_sub_epi32(
        _mm256_and_si256(shifted, _mm256_set1_epi32(63)),
        _mm256_set1_epi32(32),
    ))
}

/// Native NCM Q6_0 GEMV, not GGUF Q6_K: 28 bytes (4-byte FP32 scale,
/// 24-byte little-endian bitstream of 32 six-bit codes). Unpacks weights into
/// registers, never an expanded FP32 row or buffer.
///
/// # Safety
/// Caller verified AVX2+FMA, whole 32-element blocks, x length at least cols,
/// and complete native Q6_0 weight rows for all output elements.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matvec_ncm_q6_0_avx2_fma(
    out: &mut [f32],
    weights: &[u8],
    x: &[f32],
    cols: usize,
) {
    let row_bytes = (cols / QUANT_BLOCK_SIZE) * Q6_0_BLOCK_BYTES;
    let shifts = _mm256_setr_epi32(0, 6, 12, 18, 0, 6, 12, 18);
    // Each 128-bit half replicates one three-byte word four times.
    // The negative byte-shuffle selectors zero the fourth byte of each word.
    let shuffle0 = _mm256_setr_epi8(
        0, 1, 2, -128, 0, 1, 2, -128, 0, 1, 2, -128, 0, 1, 2, -128, 3, 4, 5, -128, 3, 4, 5, -128,
        3, 4, 5, -128, 3, 4, 5, -128,
    );
    let shuffle6 = _mm256_add_epi8(shuffle0, _mm256_set1_epi8(6));
    let shuffle4 = _mm256_add_epi8(shuffle0, _mm256_set1_epi8(4));
    let shuffle10 = _mm256_add_epi8(shuffle0, _mm256_set1_epi8(10));

    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let mut total = _mm256_setzero_ps();
        for (block, xb) in row
            .as_chunks::<Q6_0_BLOCK_BYTES>()
            .0
            .iter()
            .zip(x[..cols].as_chunks::<QUANT_BLOCK_SIZE>().0)
        {
            let scale =
                _mm256_set1_ps(f32::from_le_bytes([block[0], block[1], block[2], block[3]]));
            // SAFETY: packed payload is exactly 24 bytes after the 4-byte
            // scale. Both 16-byte windows, at payload offsets 0 and 8, fit.
            // xb has exactly 32 floats; all four unaligned 8-float loads fit.
            let (lo, hi, x0, x1, x2, x3) = unsafe {
                let p = block[4..].as_ptr();
                let xp = xb.as_ptr();
                (
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(p.cast())),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(p.add(8).cast())),
                    _mm256_loadu_ps(xp),
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_loadu_ps(xp.add(24)),
                )
            };
            let q0 = ncm_q6_unpack8(lo, shuffle0, shifts);
            let q1 = ncm_q6_unpack8(lo, shuffle6, shifts);
            let q2 = ncm_q6_unpack8(hi, shuffle4, shifts);
            let q3 = ncm_q6_unpack8(hi, shuffle10, shifts);
            let acc = _mm256_mul_ps(q0, x0);
            let acc = _mm256_fmadd_ps(q1, x1, acc);
            let acc = _mm256_fmadd_ps(q2, x2, acc);
            let acc = _mm256_fmadd_ps(q3, x3, acc);
            total = _mm256_fmadd_ps(acc, scale, total);
        }
        // SAFETY: caller verified AVX2 and total holds eight lanes.
        *slot = unsafe { hsum256_ps(total) };
    }
}

/// AVX2 + FMA fused GGUF `Q5_0` GEMV (22-byte blocks: `2B f16 d + 4B u32 qh + 16B packed nibbles`).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 32 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_gguf_q5_0_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / GGUF_QK32;
    let row_bytes = n_blocks * GGUF_Q5_0_BYTES;
    let xp = x.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let bit_shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let one_i32 = _mm256_set1_epi32(1);
    let bias16 = _mm256_set1_epi32(16);

    // SAFETY: Each Q5_0 block is 22 bytes covering 32 floats in `x`; caller verified `cols % 32 == 0`.
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            let mut blk_ptr = row.as_ptr();
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                // Only form a pointer to a byte in this Q5_0 row, never a Q4_K-sized lookahead.
                if let Some(next) = row.get((b + 1) * GGUF_Q5_0_BYTES) {
                    _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(next).cast::<i8>());
                }
                let d = f16_bits_to_f32(std::ptr::read_unaligned(blk_ptr.cast::<u16>()));
                let qh = std::ptr::read_unaligned(blk_ptr.add(2).cast::<u32>());
                let packed = _mm_loadu_si128(blk_ptr.add(6).cast::<__m128i>());
                let lo_u8 = _mm_and_si128(packed, mask_lo);
                let hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

                let qh0 = _mm256_slli_epi32(
                    _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(qh as i32), bit_shifts),
                        one_i32,
                    ),
                    4,
                );
                let qh1 = _mm256_slli_epi32(
                    _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32((qh >> 8) as i32), bit_shifts),
                        one_i32,
                    ),
                    4,
                );
                let qh2 = _mm256_slli_epi32(
                    _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32((qh >> 16) as i32), bit_shifts),
                        one_i32,
                    ),
                    4,
                );
                let qh3 = _mm256_slli_epi32(
                    _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32((qh >> 24) as i32), bit_shifts),
                        one_i32,
                    ),
                    4,
                );

                let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(lo_u8), qh0),
                    bias16,
                ));
                let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_u8, 8)), qh1),
                    bias16,
                ));
                let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(hi_u8), qh2),
                    bias16,
                ));
                let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_u8, 8)), qh3),
                    bias16,
                ));

                let xptr = xp.add(b * 32);
                let mut acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xptr));
                acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xptr.add(8)), acc);
                acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xptr.add(16)), acc);
                acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xptr.add(24)), acc);
                total = _mm256_fmadd_ps(acc, _mm256_set1_ps(d), total);
                blk_ptr = blk_ptr.add(GGUF_Q5_0_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

/// AVX2 + FMA fused GGUF `Q6_K` GEMV (210-byte superblocks covering 256 elements).
///
/// # Safety
/// Caller must guarantee `avx2` and `fma` support, `cols % 256 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_gguf_q6_k_avx2_fma(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / GGUF_QK256;
    let row_bytes = n_blocks * GGUF_Q6_K_BYTES;
    let xp = x.as_ptr();
    let mask_lo4 = _mm_set1_epi8(0x0F);
    let mask_2b = _mm_set1_epi8(0x03);
    let bias32 = _mm_set1_epi8(32);

    // SAFETY: Each Q6_K superblock is 210 bytes (128 ql + 64 qh + 16 i8 scales + 2 f16 d) for 256 floats.
    unsafe {
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut total = _mm256_setzero_ps();

            for b in 0..n_blocks {
                let ql_base = blk_ptr;
                let qh_base = blk_ptr.add(128);
                let sc_base = blk_ptr.add(192);
                let d = f16_bits_to_f32(std::ptr::read_unaligned(blk_ptr.add(208).cast::<u16>()));
                let vd = _mm256_set1_ps(d);
                let mut blk_acc = _mm256_setzero_ps();

                for half in 0..2 {
                    let ql_h = ql_base.add(half * 64);
                    let qh_h = qh_base.add(half * 32);
                    let sc_h = sc_base.add(half * 8);
                    let x_h = xp.add(b * 256 + half * 128);

                    for sub in 0..2 {
                        let off = sub * 16;
                        let ql0 = _mm_loadu_si128(ql_h.add(off).cast::<__m128i>());
                        let ql1 = _mm_loadu_si128(ql_h.add(32 + off).cast::<__m128i>());
                        let qh_v = _mm_loadu_si128(qh_h.add(off).cast::<__m128i>());

                        let q1_i8 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(ql0, mask_lo4),
                                _mm_slli_epi16(_mm_and_si128(qh_v, mask_2b), 4),
                            ),
                            bias32,
                        );
                        let q2_i8 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(ql1, mask_lo4),
                                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 2), mask_2b), 4),
                            ),
                            bias32,
                        );
                        let q3_i8 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(_mm_srli_epi16(ql0, 4), mask_lo4),
                                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 4), mask_2b), 4),
                            ),
                            bias32,
                        );
                        let q4_i8 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(_mm_srli_epi16(ql1, 4), mask_lo4),
                                _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 6), mask_2b), 4),
                            ),
                            bias32,
                        );

                        let sc0 = _mm256_set1_ps(f32::from(*sc_h.add(sub) as i8));
                        let sc2 = _mm256_set1_ps(f32::from(*sc_h.add(sub + 2) as i8));
                        let sc4 = _mm256_set1_ps(f32::from(*sc_h.add(sub + 4) as i8));
                        let sc6 = _mm256_set1_ps(f32::from(*sc_h.add(sub + 6) as i8));

                        let x0 = x_h.add(off);
                        let d1 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_i8, 8))),
                            _mm256_loadu_ps(x0.add(8)),
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_i8)),
                                _mm256_loadu_ps(x0),
                            ),
                        );
                        blk_acc = _mm256_fmadd_ps(sc0, d1, blk_acc);

                        let x1 = x_h.add(32 + off);
                        let d2 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2_i8, 8))),
                            _mm256_loadu_ps(x1.add(8)),
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2_i8)),
                                _mm256_loadu_ps(x1),
                            ),
                        );
                        blk_acc = _mm256_fmadd_ps(sc2, d2, blk_acc);

                        let x2 = x_h.add(64 + off);
                        let d3 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3_i8, 8))),
                            _mm256_loadu_ps(x2.add(8)),
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3_i8)),
                                _mm256_loadu_ps(x2),
                            ),
                        );
                        blk_acc = _mm256_fmadd_ps(sc4, d3, blk_acc);

                        let x3 = x_h.add(96 + off);
                        let d4 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q4_i8, 8))),
                            _mm256_loadu_ps(x3.add(8)),
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4_i8)),
                                _mm256_loadu_ps(x3),
                            ),
                        );
                        blk_acc = _mm256_fmadd_ps(sc6, d4, blk_acc);
                    }
                }
                total = _mm256_fmadd_ps(vd, blk_acc, total);
                blk_ptr = blk_ptr.add(GGUF_Q6_K_BYTES);
            }
            *slot = hsum256_ps(total);
        }
    }
}

/// CPU Backend v3: AVX2 Integer-Path `Q4_0 × Q8_0` (on-the-fly activation quantization) GEMV!
///
/// Uses `_mm256_maddubs_epi16` (32× `u8*i8 -> 16× i16`) + `_mm256_madd_epi16` (`-> 8× i32`)
/// to evaluate 32 weights per block in 2 integer SIMD instructions instead of 4× FP32 unpack+FMA!
///
/// # Safety
/// Caller must guarantee `avx2` support, `cols % 32 == 0`, and valid buffer lengths.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn matvec_q4_0_q8_act_avx2(out: &mut [f32], w_bytes: &[u8], x: &[f32], cols: usize) {
    let n_blocks = cols / QUANT_BLOCK_SIZE;
    let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;

    // Quantize activation `x` ONCE per GEMV call into block-32 symmetric Q8_0 (scales + i8 + block sum)
    let mut x_q = vec![0i8; cols];
    let mut x_scales = vec![0.0f32; n_blocks];
    let mut x_qsums = vec![0i32; n_blocks];
    for b in 0..n_blocks {
        let xs = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in xs {
            amax = amax.max(v.abs());
        }
        let sc = amax / 127.0f32;
        x_scales[b] = sc;
        let inv = if sc > 0.0 { 1.0f32 / sc } else { 0.0 };
        let mut qsum = 0i32;
        for i in 0..32 {
            let q = (xs[i] * inv).round().clamp(-127.0, 127.0) as i8;
            x_q[b * 32 + i] = q;
            qsum += i32::from(q);
        }
        x_qsums[b] = qsum;
    }

    let mask_lo = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    // SAFETY: Each Q4_0 block is 20B (4B f32 scale + 16B packed u4 nibbles +8).
    // Note: dot((q_u4 - 8), x_q) = dot(q_u4, x_q) - 8 * sum(x_q)!
    // Since `q_u4 in [0, 15]` is unsigned and `x_q in [-127, 127]` is signed, `_mm256_maddubs_epi16`
    // computes `sum(q_u4 * x_q)` directly with ZERO overflow (`15 * 127 * 2 = 3810 < 32767`)!
    unsafe {
        let xq_ptr = x_q.as_ptr();
        for (r, slot) in out.iter_mut().enumerate() {
            let mut blk_ptr = w_bytes.as_ptr().add(r * row_bytes);
            let mut acc_f = 0.0f32;
            for b in 0..n_blocks {
                if b + 2 < n_blocks {
                    _mm_prefetch::<_MM_HINT_T0>(blk_ptr.add(2 * Q4_0_BLOCK_BYTES).cast::<i8>());
                }
                let w_scale = f32::from_bits(std::ptr::read_unaligned(blk_ptr.cast::<u32>()));
                let packed = _mm_loadu_si128(blk_ptr.add(4).cast::<__m128i>());
                let lo_u8 = _mm_and_si128(packed, mask_lo);
                let hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                let seq0 = _mm_unpacklo_epi8(lo_u8, hi_u8);
                let seq1 = _mm_unpackhi_epi8(lo_u8, hi_u8);
                let w_u8_256 = _mm256_set_m128i(seq1, seq0);
                let x_i8_256 = _mm256_loadu_si256(xq_ptr.add(b * 32).cast::<__m256i>());

                let prod16 = _mm256_maddubs_epi16(w_u8_256, x_i8_256);
                let sum32 = _mm256_madd_epi16(prod16, ones16);
                // Horizontal sum of 8 × i32
                let hi128 = _mm256_extracti128_si256(sum32, 1);
                let lo128 = _mm256_castsi256_si128(sum32);
                let s128 = _mm_add_epi32(lo128, hi128);
                let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
                let dot_u4_q8 = _mm_cvtsi128_si32(s32);
                let dot_signed = dot_u4_q8 - 8 * x_qsums[b];
                acc_f += (dot_signed as f32) * (w_scale * x_scales[b]);

                blk_ptr = blk_ptr.add(Q4_0_BLOCK_BYTES);
            }
            *slot = acc_f;
        }
    }
}

#[cfg(test)]
mod v3_tests {
    use super::*;
    use crate::scalar::matvec_q4_0_scalar;
    use nc_quant::quantize_q4_0;

    #[test]
    fn cpu_v3_q4_q8_integer_maddubs_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let rows = 16usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.043).sin() * 0.6)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).cos() * 1.1).collect();
        let wq = quantize_q4_0(&w).unwrap();
        let mut y_ref = vec![0.0f32; rows];
        let mut y_int = vec![0.0f32; rows];
        matvec_q4_0_scalar(&mut y_ref, &wq, &x, cols);
        // SAFETY: Checked `avx2` + `fma` above and `cols % 32 == 0`.
        unsafe { matvec_q4_0_q8_act_avx2(&mut y_int, &wq, &x, cols) };
        for r in 0..rows {
            assert!(
                (y_ref[r] - y_int[r]).abs() < 0.08,
                "row {r}: scalar={} vs q4xq8_int={}",
                y_ref[r],
                y_int[r]
            );
        }
    }
}

// Candidate remains test-only until its exact-code differential and performance
// probes pass independently. Production dispatch and public API are unchanged.
#[cfg(test)]
#[path = "../tests/support/s2_q5_shuffle.rs"]
mod s2_q5_shuffle;
