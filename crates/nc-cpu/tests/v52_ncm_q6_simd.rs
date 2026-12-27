use nc_core::{BackendKind, DType};
use nc_cpu::{CpuBackend, WeightMatrixRef};

// Independent little-endian bitstream writer; no production quantizer or
// unpacker is used. Retain the integer codes for the F64 mathematical oracle.
fn pack(scale: f32, codes: [u8; 32]) -> [u8; 28] {
    let mut block = [0u8; 28];
    block[..4].copy_from_slice(&scale.to_le_bytes());
    for (i, code) in codes.into_iter().enumerate() {
        let shift = i * 6 % 8;
        let byte = 4 + i * 6 / 8;
        let bits = u16::from(code) << shift;
        block[byte] |= bits as u8;
        if shift > 2 {
            block[byte + 1] |= (bits >> 8) as u8;
        }
    }
    block
}

fn native(bytes: &[u8]) -> WeightMatrixRef<'_> {
    WeightMatrixRef::Gguf {
        dtype: DType::Q6_0,
        data: bytes,
    }
}

fn fixture(n: usize, k: usize, input: &[f32]) -> (Vec<u8>, Vec<(f64, f64)>) {
    let mut data = vec![0x5a];
    let mut expected = Vec::new();
    let scales = [0.125_f32, -0.5, 0.0, 0.00391, 1.0, -0.027, 1e-12];
    for r in 0..n {
        let (mut value, mut magnitude) = (0.0_f64, 0.0_f64);
        for b in 0..k / 32 {
            let scale = scales[(r + b) % scales.len()];
            let codes = std::array::from_fn(|i| ((r * 7 + b * 3 + i * 13 + 19) % 64) as u8);
            for (i, q) in codes.iter().enumerate() {
                let v =
                    f64::from(i32::from(*q) - 32) * f64::from(scale) * f64::from(input[32 * b + i]);
                value += v;
                magnitude += v.abs();
            }
            data.extend_from_slice(&pack(scale, codes));
        }
        expected.push((value, magnitude));
    }
    (data, expected)
}

fn assert_oracle(output: &[f32], expected: &[(f64, f64)]) {
    assert_eq!(output.len(), expected.len());
    for (i, (&v, &(want, magnitude))) in output.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(v) - want).abs() <= 1e-4 + magnitude * 1e-5,
            "row {i}: {v} vs {want}, abs sum {magnitude}"
        );
    }
}

#[test]
fn native_q6_every_code_in_little_endian_stream_is_addressable() {
    let mut simd = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    simd.set_ncm_q6_simd(true);
    let mut bytes = vec![0x5a];
    bytes.extend(pack(0.125, std::array::from_fn(|i| i as u8)));
    bytes.extend(pack(-0.5, std::array::from_fn(|i| i as u8 + 32)));
    let w = native(&bytes[1..]);
    for i in 0..32 {
        let mut x = [0.0; 33];
        x[i + 1] = 1.0;
        let mut out = [f32::INFINITY; 4];
        simd.matvec_weight(&mut out[1..], w, &x[1..], 2, 32)
            .unwrap();
        assert_eq!(
            out,
            [
                f32::INFINITY,
                (i as f32 - 32.0) * 0.125,
                -(i as f32) * 0.5,
                f32::INFINITY
            ],
            "position {i}"
        );
    }
}

#[test]
fn native_q6_matvec_and_fused_pair_match_f64_oracle_and_legacy() {
    let available = std::thread::available_parallelism().unwrap().get();
    let mut legacy = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    legacy.set_ncm_q6_simd(false);
    for &(n, k) in &[(3, 0), (1, 32), (3, 64), (37, 384), (1856, 768)] {
        let x: Vec<_> = (0..k + 1)
            .map(|i| (i as f32 * 0.137).sin() - 0.13)
            .collect();
        let x = &x[1..];
        let (bytes, expected) = fixture(n, k, x);
        let w = native(&bytes[1..]);
        let mut base = vec![0.0; n];
        legacy.matvec_weight(&mut base, w, x, n, k).unwrap();
        assert_oracle(&base, &expected);
        for threads in [1, 2, 6].into_iter().filter(|&t| t <= available) {
            let mut simd = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
            simd.set_ncm_q6_simd(true);
            let mut out = vec![f32::INFINITY; n + 2];
            simd.matvec_weight(&mut out[1..], w, x, n, k).unwrap();
            assert_eq!(out[0], f32::INFINITY);
            assert_eq!(out[n + 1], f32::INFINITY);
            assert_oracle(&out[1..n + 1], &expected);
            for ((&actual, &prior), &(_, magnitude)) in
                out[1..n + 1].iter().zip(&base).zip(&expected)
            {
                assert!((f64::from(actual) - f64::from(prior)).abs() <= 2e-4 + magnitude * 2e-5);
            }
            if k != 0 {
                assert!(
                    simd.matvec_weight(&mut out[1..], native(&bytes[1..bytes.len() - 1]), x, n, k)
                        .is_err()
                );
                assert!(simd.matvec_weight(&mut out[1..], w, x, n, k - 1).is_err());
                assert!(simd.matvec_weight(&mut out[..n - 1], w, x, n, k).is_err());
            }
            if n > 1 {
                let a = n / 2;
                let b = n - a;
                let stride = k / 32 * 28;
                let mut first = vec![0.0; a];
                let mut second = vec![0.0; b];
                simd.matvec_weight_pair(
                    &mut first,
                    native(&bytes[1..1 + a * stride]),
                    a,
                    &mut second,
                    native(&bytes[1 + a * stride..]),
                    b,
                    x,
                    k,
                )
                .unwrap();
                assert_oracle(&first, &expected[..a]);
                assert_oracle(&second, &expected[a..]);
            }
        }
        let mut scalar = CpuBackend::new(BackendKind::CpuScalar, Some(1));
        scalar.set_ncm_q6_simd(true);
        let mut s = vec![0.0; n];
        scalar.matvec_weight(&mut s, w, x, n, k).unwrap();
        assert_eq!(s, base, "forced scalar must retain prior arithmetic");
    }
}
