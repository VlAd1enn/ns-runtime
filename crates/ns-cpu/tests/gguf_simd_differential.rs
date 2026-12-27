//! Differential SIMD vs scalar tests for all GGUF quantized GEMV/GEMM kernels,
//! Interleaved RoPE, and L2-cache-tiled prefill.

use ns_core::{BackendKind, DType, RopeStyle};
use ns_cpu::{CpuBackend, WeightMatrixRef};
use ns_quant::dequantize_row_to_f32;

fn make_pseudo_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((s >> 56) as u8);
    }
    out
}

/// Sanitize f16 scale bytes in GGUF blocks to small well-behaved finite scales (avoids random NaN/Inf f16).
fn sanitize_f16(buf: &mut [u8], off: usize) {
    // f16 0x3400 = 0.25, 0xB400 = -0.25, 0x3000 = 0.125
    let choice = buf[off] & 3;
    let bits: u16 = match choice {
        0 => 0x3000,
        1 => 0x3400,
        2 => 0xB000,
        _ => 0x2C00,
    };
    let le = bits.to_le_bytes();
    buf[off] = le[0];
    buf[off + 1] = le[1];
}

fn build_valid_gguf_matrix(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let blk_elems = dtype.block_size();
    let blk_bytes = dtype.block_bytes();
    assert_eq!(cols % blk_elems, 0);
    let n_blks = rows * (cols / blk_elems);
    let mut data = make_pseudo_bytes(n_blks * blk_bytes, seed);
    for b in 0..n_blks {
        let off = b * blk_bytes;
        match dtype {
            DType::GgufQ8_0 | DType::GgufQ4_0 | DType::GgufQ5_0 => sanitize_f16(&mut data, off),
            DType::GgufQ4_1 | DType::GgufQ5_1 | DType::GgufQ4K | DType::GgufQ5K => {
                sanitize_f16(&mut data, off);
                sanitize_f16(&mut data, off + 2);
            }
            DType::GgufQ2K => {
                sanitize_f16(&mut data, off + 80);
                sanitize_f16(&mut data, off + 82);
            }
            DType::GgufQ3K => sanitize_f16(&mut data, off + 108),
            DType::GgufQ6K => sanitize_f16(&mut data, off + 208),
            DType::GgufQ8K => {
                let le = 0.125f32.to_le_bytes();
                data[off..off + 4].copy_from_slice(&le);
            }
            _ => unreachable!(),
        }
    }
    data
}

#[test]
fn all_11_gguf_types_simd_matches_scalar_and_dequant_f32_reference() {
    let simd = CpuBackend::new(BackendKind::CpuSimd, Some(2));
    let scalar = CpuBackend::new(BackendKind::CpuScalar, Some(1));

    let all_types = [
        DType::GgufQ8_0,
        DType::GgufQ4_0,
        DType::GgufQ4_1,
        DType::GgufQ5_0,
        DType::GgufQ5_1,
        DType::GgufQ2K,
        DType::GgufQ3K,
        DType::GgufQ4K,
        DType::GgufQ5K,
        DType::GgufQ6K,
        DType::GgufQ8K,
    ];

    let rows = 19usize; // intentionally odd, not multiple of 8
    let cols = 512usize; // divisible by 256 & 32
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).sin()).collect();

    for (idx, &dtype) in all_types.iter().enumerate() {
        let w_bytes = build_valid_gguf_matrix(dtype, rows, cols, 1000 + idx as u64);
        let w_ref = WeightMatrixRef::Gguf {
            dtype,
            data: &w_bytes,
        };

        let mut out_simd = vec![0.0f32; rows];
        let mut out_scalar = vec![0.0f32; rows];
        simd.matvec_weight(&mut out_simd, w_ref, &x, rows, cols)
            .unwrap();
        scalar
            .matvec_weight(&mut out_scalar, w_ref, &x, rows, cols)
            .unwrap();

        // Also compare against explicit dequantize_row_to_f32 + F32 dot product
        let row_bytes = (cols / dtype.block_size()) * dtype.block_bytes();
        let mut deq_row = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_to_f32(
                dtype,
                &w_bytes[r * row_bytes..(r + 1) * row_bytes],
                &mut deq_row,
            )
            .unwrap();
            let ref_dot: f32 = deq_row.iter().zip(&x).map(|(a, b)| a * b).sum();
            let l1_norm: f32 = deq_row.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            let err_sc = (out_scalar[r] - ref_dot).abs();
            let err_sm = (out_simd[r] - out_scalar[r]).abs();
            let tol = 1e-4 + 1e-5 * l1_norm;
            assert!(
                err_sc <= tol,
                "{dtype} row {r}: scalar={:.5} vs deq_ref={:.5} (err={err_sc}, tol={tol})",
                out_scalar[r],
                ref_dot
            );
            assert!(
                err_sm <= tol,
                "{dtype} row {r}: simd={:.5} vs scalar={:.5} (err={err_sm}, tol={tol})",
                out_simd[r],
                out_scalar[r]
            );
        }
    }
}

#[test]
fn l2_tiled_quantized_prefill_matches_matvec_for_gguf_and_bf16() {
    let simd = CpuBackend::new(BackendKind::CpuSimd, Some(4));
    let m = 7usize; // odd batch
    let n = 35usize; // odd output rows across 8-row tiles
    let k = 256usize;
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.07).cos()).collect();

    for &dtype in &[
        DType::GgufQ8_0,
        DType::GgufQ5_0,
        DType::GgufQ4K,
        DType::GgufQ6K,
    ] {
        let w_bytes = build_valid_gguf_matrix(dtype, n, k, 777);
        let w_ref = WeightMatrixRef::Gguf {
            dtype,
            data: &w_bytes,
        };
        let mut gemm_out = vec![0.0f32; m * n];
        simd.matmul_nt_weight(&mut gemm_out, &x, w_ref, m, n, k)
            .unwrap();

        let mut mv_out = vec![0.0f32; n];
        for t in 0..m {
            simd.matvec_weight(&mut mv_out, w_ref, &x[t * k..(t + 1) * k], n, k)
                .unwrap();
            for r in 0..n {
                let err = (gemm_out[t * n + r] - mv_out[r]).abs();
                assert!(err < 1e-4, "{dtype} prefill[{t},{r}] err={err}");
            }
        }
    }
}

#[test]
fn interleaved_rope_preserves_norm_and_relative_dot_invariance() {
    let be = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let hd = 64usize;
    let half = hd / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / hd as f32))
        .collect();
    let cos_sin = |pos: usize| -> (Vec<f32>, Vec<f32>) {
        let cos = inv_freq.iter().map(|&f| (pos as f32 * f).cos()).collect();
        let sin = inv_freq.iter().map(|&f| (pos as f32 * f).sin()).collect();
        (cos, sin)
    };

    let q_orig: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.31).sin()).collect();
    let k_orig: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.19).cos()).collect();
    let norm_before: f32 = q_orig.iter().map(|v| v * v).sum::<f32>().sqrt();

    // Rotate (q at pos=5, k at pos=2) vs (q at pos=13, k at pos=10) -> same relative delta=3!
    let mut q1 = q_orig.clone();
    let mut k1 = k_orig.clone();
    let (c5, s5) = cos_sin(5);
    let (c2, s2) = cos_sin(2);
    be.apply_rope_head_styled(&mut q1, &c5, &s5, RopeStyle::Interleaved)
        .unwrap();
    be.apply_rope_head_styled(&mut k1, &c2, &s2, RopeStyle::Interleaved)
        .unwrap();

    let norm_after: f32 = q1.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm_before - norm_after).abs() < 1e-5);

    let mut q2 = q_orig;
    let mut k2 = k_orig;
    let (c13, s13) = cos_sin(13);
    let (c10, s10) = cos_sin(10);
    be.apply_rope_head_styled(&mut q2, &c13, &s13, RopeStyle::Interleaved)
        .unwrap();
    be.apply_rope_head_styled(&mut k2, &c10, &s10, RopeStyle::Interleaved)
        .unwrap();

    let dot1: f32 = q1.iter().zip(&k1).map(|(a, b)| a * b).sum();
    let dot2: f32 = q2.iter().zip(&k2).map(|(a, b)| a * b).sum();
    assert!(
        (dot1 - dot2).abs() < 1e-4,
        "Interleaved RoPE relative dot mismatch: {dot1} vs {dot2}"
    );
}

#[test]
fn q5_0_exact_length_rows_and_unaligned_blocks() {
    // The final row has no readable weight padding. In particular, at 2 blocks
    // the only valid lookahead from block 0 is inside the next 22-byte block.
    let simd = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let scalar = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    for blocks in [1, 2, 3] {
        let n = 3;
        let k = blocks * 32;
        let mut storage = vec![0x5a];
        storage.extend(build_valid_gguf_matrix(DType::GgufQ5_0, n, k, 19));
        let w = WeightMatrixRef::Gguf {
            dtype: DType::GgufQ5_0,
            data: &storage[1..],
        };
        let x: Vec<_> = (0..k).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut observed = vec![0.0; n];
        let mut expected = vec![0.0; n];
        simd.matvec_weight(&mut observed, w, &x, n, k).unwrap();
        scalar.matvec_weight(&mut expected, w, &x, n, k).unwrap();
        for (a, b) in observed.iter().zip(expected) {
            assert!((a - b).abs() <= 1e-4, "{blocks} blocks: {a} versus {b}");
        }
    }
}

#[test]
fn paired_q4k_prefill_matches_independent_gemv_bits_and_scalar_reference() {
    let mut candidate = CpuBackend::new(BackendKind::CpuSimd, Some(3));
    candidate.set_q4k_paired_prefill(true);
    let mut direct = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    direct.set_q4k_paired_prefill(false);
    let m = 5;
    let n = 37;
    for k in [0, 256, 512, 8960] {
        // large inner dimension, partial final panel, odd token count
        let mut packed = vec![0x5a];
        packed.extend(build_valid_gguf_matrix(DType::GgufQ4K, n, k, 89));
        let w = WeightMatrixRef::Gguf {
            dtype: DType::GgufQ4K,
            data: &packed[1..],
        };
        let x: Vec<_> = (0..m * k + 1)
            .map(|i| {
                ((i as f32 * 0.31).sin() + 0.01) * if i.is_multiple_of(2) { 0.375 } else { -1.5 }
            })
            .collect();
        let mut result = vec![f32::INFINITY; m * n + 2];
        candidate
            .matmul_nt_weight(&mut result[1..], &x[1..], w, m, n, k)
            .unwrap();
        assert_eq!(result[0], f32::INFINITY);
        assert_eq!(result[m * n + 1], f32::INFINITY);
        for t in 0..m {
            let xr = &x[1 + t * k..1 + (t + 1) * k];
            let mut expected = vec![0.0; n];
            direct.matvec_weight(&mut expected, w, xr, n, k).unwrap();
            let stride = k / 256 * DType::GgufQ4K.block_bytes();
            let mut deq = vec![0.0; k];
            for (r, individual) in expected.iter().enumerate() {
                let value = result[1 + t * n + r];
                assert_eq!(value.to_bits(), individual.to_bits(), "k={k} t={t} r={r}");
                if k != 0 {
                    dequantize_row_to_f32(
                        DType::GgufQ4K,
                        &packed[1 + r * stride..1 + (r + 1) * stride],
                        &mut deq,
                    )
                    .unwrap();
                }
                let (sum, abs_sum) = deq.iter().zip(xr).fold((0.0f64, 0.0f64), |(s, a), (w, v)| {
                    let p = f64::from(*w) * f64::from(*v);
                    (s + p, a + p.abs())
                });
                assert!(
                    (f64::from(value) - sum).abs() <= 1e-4 + abs_sum * 1e-5,
                    "k={k} t={t} r={r}: {value} vs f64={sum}"
                );
            }
        }
    }
}
