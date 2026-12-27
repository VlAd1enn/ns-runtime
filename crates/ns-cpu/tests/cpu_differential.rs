//! Comprehensive differential tests for `ns-cpu`:
//! - Randomized SIMD (AVX2/AVX-512) vs Scalar across odd & non-SIMD-aligned shapes
//! - All weight formats (F32, F16, BF16, Q8_0, Q4_0) for GEMV, fused pair/triple, and GEMM
//! - Upfront bounds validation & safety regression tests (P0-02, P2-01, P2-02)
//! - Multi-threaded scalability & ThreadPool stress across thread counts 1, 2, 4, 6, 8, 12

use std::sync::atomic::{AtomicUsize, Ordering};

use ns_core::{Backend, BackendKind};
use ns_cpu::{CpuBackend, ThreadPool, WeightMatrixRef};
use ns_quant::{quantize_bf16, quantize_f16, quantize_q4_0, quantize_q8_0};

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn dot_f32_simd_vs_scalar_odd_and_aligned_lengths() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let mut rng = Lcg::new(101);
    for len in [
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131, 513,
    ] {
        let a = rng.vec(len);
        let b = rng.vec(len);
        let d_sc = sc.dot_f32(&a, &b);
        let d_si = si.dot_f32(&a, &b);
        assert!(
            (d_sc - d_si).abs() < 1e-4,
            "dot len={len}: scalar={d_sc} simd={d_si}"
        );
    }
}

#[test]
fn dot_and_axpy_clamp_mismatched_lengths_safely() {
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let a = [1.0f32; 19];
    let b = [2.0f32; 11];
    assert!((si.dot_f32(&a, &b) - 22.0).abs() < 1e-5);
    assert!((si.dot_f32(&b, &a) - 22.0).abs() < 1e-5);

    let mut dst = [1.0f32; 13];
    let src = [3.0f32; 25];
    si.axpy_f32(&mut dst, 2.0, &src);
    assert!(dst.iter().all(|&v| (v - 7.0).abs() < 1e-5));
}

#[test]
fn axpy_f32_simd_vs_scalar_odd_lengths() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let mut rng = Lcg::new(202);
    for len in [0, 1, 3, 7, 8, 9, 15, 17, 31, 65, 257] {
        let init = rng.vec(len);
        let src = rng.vec(len);
        let mut d_sc = init.clone();
        let mut d_si = init;
        sc.axpy_f32(&mut d_sc, -0.375, &src);
        si.axpy_f32(&mut d_si, -0.375, &src);
        assert!(max_abs_err(&d_sc, &d_si) < 1e-5, "axpy len={len}");
    }
}

#[test]
fn rmsnorm_simd_vs_scalar_odd_and_extreme() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let mut rng = Lcg::new(303);
    for len in [1, 3, 7, 8, 9, 15, 16, 17, 31, 63, 65, 127, 257, 768] {
        let x = rng.vec(len);
        let w = rng.vec(len);
        let mut o_sc = vec![0.0; len];
        let mut o_si = vec![0.0; len];
        sc.rmsnorm(&mut o_sc, &x, &w, 1e-6).unwrap();
        si.rmsnorm(&mut o_si, &x, &w, 1e-6).unwrap();
        assert!(max_abs_err(&o_sc, &o_si) < 1e-5, "rmsnorm len={len}");
    }
    // All-zero input must remain finite (eps protects division by zero)
    let zeros = vec![0.0f32; 17];
    let ones = vec![1.0f32; 17];
    let mut out = vec![0.0f32; 17];
    si.rmsnorm(&mut out, &zeros, &ones, 1e-6).unwrap();
    assert!(out.iter().all(|v| v.is_finite() && *v == 0.0));
}

#[test]
fn matvec_f32_simd_vs_scalar_odd_shapes_and_threads() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let mut rng = Lcg::new(404);
    let shapes = [
        (1, 1),
        (1, 7),
        (3, 13),
        (4, 17),
        (5, 33),
        (7, 65),
        (17, 131),
        (129, 67),
        (513, 311), // triggers multi-thread parallel_for (>120k work)
    ];
    for threads in [1, 2, 4, 6] {
        let si = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
        for &(rows, cols) in &shapes {
            let w = rng.vec(rows * cols);
            let x = rng.vec(cols);
            let mut y_sc = vec![0.0; rows];
            let mut y_si = vec![0.0; rows];
            sc.matvec_f32(&mut y_sc, &w, &x, rows, cols).unwrap();
            si.matvec_f32(&mut y_si, &w, &x, rows, cols).unwrap();
            let err = max_abs_err(&y_sc, &y_si);
            assert!(err < 2e-4, "matvec {rows}x{cols} T={threads}: maxAE={err}");
        }
    }
}

#[test]
fn matmul_nt_f32_simd_vs_scalar_odd_shapes_and_threads() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let mut rng = Lcg::new(505);
    let shapes = [
        (1, 7, 13),
        (2, 5, 9),
        (3, 11, 17),
        (4, 33, 31),
        (5, 65, 63),
        (9, 131, 97),
        (17, 73, 41),
    ];
    for threads in [1, 2, 4] {
        let si = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
        for &(m, n, k) in &shapes {
            let x = rng.vec(m * k);
            let w = rng.vec(n * k);
            let mut c_sc = vec![0.0; m * n];
            let mut c_si = vec![0.0; m * n];
            sc.matmul_nt_f32(&mut c_sc, &x, &w, m, n, k).unwrap();
            si.matmul_nt_f32(&mut c_si, &x, &w, m, n, k).unwrap();
            let err = max_abs_err(&c_sc, &c_si);
            assert!(err < 2e-4, "gemm {m}x{n}x{k} T={threads}: maxAE={err}");
        }
    }
}

#[test]
fn fused_pair_and_triple_gemv_match_independent_matvecs() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(4));
    let mut rng = Lcg::new(606);
    // Enough work to hit parallel path (>= 120,000)
    let cols = 256;
    let ra = 301;
    let rb = 197;
    let rc = 149;
    let wa = rng.vec(ra * cols);
    let wb = rng.vec(rb * cols);
    let wc = rng.vec(rc * cols);
    let x = rng.vec(cols);

    let (mut ya_ref, mut yb_ref, mut yc_ref) = (vec![0.0; ra], vec![0.0; rb], vec![0.0; rc]);
    sc.matvec_f32(&mut ya_ref, &wa, &x, ra, cols).unwrap();
    sc.matvec_f32(&mut yb_ref, &wb, &x, rb, cols).unwrap();
    sc.matvec_f32(&mut yc_ref, &wc, &x, rc, cols).unwrap();

    // Pair (F32)
    let (mut ya, mut yb) = (vec![0.0; ra], vec![0.0; rb]);
    si.matvec_weight_pair(
        &mut ya,
        WeightMatrixRef::F32(&wa),
        ra,
        &mut yb,
        WeightMatrixRef::F32(&wb),
        rb,
        &x,
        cols,
    )
    .unwrap();
    assert!(max_abs_err(&ya, &ya_ref) < 2e-4);
    assert!(max_abs_err(&yb, &yb_ref) < 2e-4);

    // Triple (F32)
    let (mut ya3, mut yb3, mut yc3) = (vec![0.0; ra], vec![0.0; rb], vec![0.0; rc]);
    si.matvec_weight_triple(
        &mut ya3,
        WeightMatrixRef::F32(&wa),
        ra,
        &mut yb3,
        WeightMatrixRef::F32(&wb),
        rb,
        &mut yc3,
        WeightMatrixRef::F32(&wc),
        rc,
        &x,
        cols,
    )
    .unwrap();
    assert!(max_abs_err(&ya3, &ya_ref) < 2e-4);
    assert!(max_abs_err(&yb3, &yb_ref) < 2e-4);
    assert!(max_abs_err(&yc3, &yc_ref) < 2e-4);
}

#[test]
fn quantized_gemv_and_gemm_all_formats_simd_matches_scalar() {
    let sc = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(4));
    let mut rng = Lcg::new(707);

    for &(m, rows, cols) in &[(1, 1, 32), (3, 17, 64), (5, 131, 128), (7, 513, 256)] {
        let w = rng.vec(rows * cols);
        let x = rng.vec(m * cols);
        let wf16 = quantize_f16(&w);
        let wbf16 = quantize_bf16(&w);
        let wq8 = quantize_q8_0(&w).unwrap();
        let wq4 = quantize_q4_0(&w).unwrap();

        let variants: [(&str, WeightMatrixRef<'_>); 4] = [
            ("f16", WeightMatrixRef::F16(&wf16)),
            ("bf16", WeightMatrixRef::BF16(&wbf16)),
            ("q8_0", WeightMatrixRef::Q8_0(&wq8)),
            ("q4_0", WeightMatrixRef::Q4_0(&wq4)),
        ];
        for (name, wref) in variants {
            let mut o_sc = vec![0.0; m * rows];
            let mut o_si = vec![0.0; m * rows];
            sc.matmul_nt_weight(&mut o_sc, &x, wref, m, rows, cols)
                .unwrap();
            si.matmul_nt_weight(&mut o_si, &x, wref, m, rows, cols)
                .unwrap();
            let err = max_abs_err(&o_sc, &o_si);
            assert!(err < 3e-4, "{name} {m}x{rows}x{cols}: maxAE={err}");
        }
    }
}

#[test]
fn weight_bounds_and_quant_alignment_validation_rejects_bad_inputs() {
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(4));
    let x = vec![1.0f32; 64];
    let mut out = vec![0.0f32; 16];

    // Truncated FP32 weight matrix
    let short_f32 = vec![0.0f32; 16 * 64 - 1];
    assert!(
        si.matvec_weight(&mut out, WeightMatrixRef::F32(&short_f32), &x, 16, 64)
            .is_err()
    );

    // Truncated F16 weight matrix
    let short_f16 = vec![0u8; 16 * 64 * 2 - 2];
    assert!(
        si.matvec_weight(&mut out, WeightMatrixRef::F16(&short_f16), &x, 16, 64)
            .is_err()
    );

    // Non-block-aligned cols for Q8_0 / Q4_0 (cols = 33 % 32 != 0)
    let x33 = vec![1.0f32; 33];
    let buf = vec![0u8; 4096];
    assert!(
        si.matvec_weight(&mut out, WeightMatrixRef::Q8_0(&buf), &x33, 4, 33)
            .is_err()
    );
    assert!(
        si.matvec_weight(&mut out, WeightMatrixRef::Q4_0(&buf), &x33, 4, 33)
            .is_err()
    );

    // Truncated Q8_0 in fused pair
    let mut out_b = vec![0.0f32; 16];
    let good_q8 = vec![0u8; 16 * 2 * 36];
    let bad_q8 = vec![0u8; 16 * 2 * 36 - 1];
    assert!(
        si.matvec_weight_pair(
            &mut out,
            WeightMatrixRef::Q8_0(&good_q8),
            16,
            &mut out_b,
            WeightMatrixRef::Q8_0(&bad_q8),
            16,
            &x,
            64
        )
        .is_err()
    );

    // Truncated weight in GEMM
    let x_gemm = vec![1.0f32; 4 * 64];
    let mut out_gemm = vec![0.0f32; 4 * 16];
    assert!(
        si.matmul_nt_weight(
            &mut out_gemm,
            &x_gemm,
            WeightMatrixRef::F32(&short_f32),
            4,
            16,
            64
        )
        .is_err()
    );
}

#[test]
fn softmax_inplace_handles_extreme_and_masked_rows() {
    let si = CpuBackend::new(BackendKind::CpuSimd, Some(1));

    // All -inf causal masked row must become clean zeros (not NaN!)
    let mut masked = [f32::NEG_INFINITY; 5];
    si.softmax_inplace(&mut masked).unwrap();
    assert_eq!(masked, [0.0; 5]);

    // NaN propagates as NaN rather than panicking
    let mut with_nan = [1.0, f32::NAN, 2.0];
    si.softmax_inplace(&mut with_nan).unwrap();
    assert!(with_nan.iter().all(|v| v.is_nan()));

    // Large values remain normalized and finite
    let mut big = [1e30, 1e30 + 1.0, 1e30 - 1.0];
    si.softmax_inplace(&mut big).unwrap();
    let sum: f32 = big.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    // Empty rejected cleanly
    assert!(si.softmax_inplace(&mut []).is_err());
}

#[test]
fn thread_pool_stress_across_thread_counts() {
    for threads in [1, 2, 4, 6, 8, 12] {
        let pool = ThreadPool::new(threads);
        assert_eq!(pool.num_threads(), threads);
        for iter in 0..40usize {
            let n = 100 + iter * 7;
            let sum = AtomicUsize::new(0);
            pool.parallel_for(n, 3, |s, e| {
                let local: usize = (s..e).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Acquire), n * (n - 1) / 2);
        }
    }
}
