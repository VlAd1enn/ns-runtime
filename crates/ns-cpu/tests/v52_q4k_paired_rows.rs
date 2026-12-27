use ns_core::{BackendKind, DType};
use ns_cpu::{CpuBackend, WeightMatrixRef};

// Construct legal packed groups and compute the reference from the original
// analytic scale/min/nibble values, not from either production unpacker.
fn fixture(rows: usize, k: usize, x: &[f32]) -> (Vec<u8>, Vec<(f64, f64)>) {
    let mut weights = vec![0x5a]; // exact-length, deliberately unaligned
    let mut oracle = Vec::new();
    for row in 0..rows {
        let mut sum = 0.0;
        let mut abs_sum = 0.0;
        for block in 0..(k / 256) {
            let mut packed = [0u8; 144];
            let (d_bits, d) = if (row + block).is_multiple_of(2) {
                (0x3000_u16, 0.125_f64)
            } else {
                (0xb800, -0.5)
            };
            let (min_bits, dmin) = if block.is_multiple_of(3) {
                (0x2c00_u16, 0.0625_f64)
            } else {
                (0xb400, -0.25)
            };
            packed[..2].copy_from_slice(&d_bits.to_le_bytes());
            packed[2..4].copy_from_slice(&min_bits.to_le_bytes());
            let sc: [u8; 8] = std::array::from_fn(|g| ((row * 17 + block * 3 + g * 11) % 64) as u8);
            let min: [u8; 8] =
                std::array::from_fn(|g| ((row * 7 + block * 13 + g * 23 + 5) % 64) as u8);
            for j in 0..4 {
                packed[4 + j] = sc[j] | ((sc[j + 4] >> 4) << 6);
                packed[8 + j] = min[j] | ((min[j + 4] >> 4) << 6);
                packed[12 + j] = (sc[j + 4] & 15) | ((min[j + 4] & 15) << 4);
                for i in 0..32 {
                    let lo = ((row + block * 9 + j * 7 + i * 13) % 16) as u8;
                    let hi = ((row * 3 + block * 7 + j * 11 + i * 5 + 6) % 16) as u8;
                    packed[16 + j * 32 + i] = lo | (hi << 4);
                    for (g, q) in [(2 * j, lo), (2 * j + 1, hi)] {
                        let decoded =
                            d * f64::from(sc[g]) * f64::from(q) - dmin * f64::from(min[g]);
                        let term = decoded * f64::from(x[block * 256 + g * 32 + i]);
                        sum += term;
                        abs_sum += term.abs();
                    }
                }
            }
            weights.extend_from_slice(&packed);
        }
        oracle.push((sum, abs_sum));
    }
    (weights, oracle)
}

#[test]
fn paired_rows_match_legacy_bits_and_independent_packed_weight_oracle() {
    let mut legacy = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    legacy.set_q4k_paired_rows(false);
    for &(n, k) in &[(3, 0), (1, 256), (2, 256), (3, 512), (37, 4864)] {
        let x: Vec<_> = (0..k + 1)
            .map(|i| ((i as f32 * 0.137).sin() - 0.13) * 0.75)
            .collect();
        let x = &x[1..];
        let (packed, oracle) = fixture(n, k, x);
        let w = WeightMatrixRef::Gguf {
            dtype: DType::GgufQ4K,
            data: &packed[1..],
        };
        let mut expected = vec![0.0; n];
        legacy.matvec_weight(&mut expected, w, x, n, k).unwrap();
        let available = std::thread::available_parallelism().unwrap().get();
        for threads in [1, 2, 6].into_iter().filter(|&t| t <= available) {
            let mut backend = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
            backend.set_q4k_paired_rows(true);
            let mut out = vec![f32::INFINITY; n + 2];
            backend.matvec_weight(&mut out[1..], w, x, n, k).unwrap();
            assert_eq!(out[0], f32::INFINITY);
            assert_eq!(out[n + 1], f32::INFINITY);
            for (r, (&value, &(reference, abs_sum))) in
                out[1..n + 1].iter().zip(&oracle).enumerate()
            {
                assert_eq!(
                    value.to_bits(),
                    expected[r].to_bits(),
                    "n={n} k={k} row={r}"
                );
                assert!(
                    (f64::from(value) - reference).abs() <= 1e-4 + abs_sum * 1e-5,
                    "n={n} k={k} row={r}: {value} vs {reference}"
                );
            }
            // Complete validation before any experimental access.
            if k != 0 {
                let truncated = WeightMatrixRef::Gguf {
                    dtype: DType::GgufQ4K,
                    data: &packed[1..packed.len() - 1],
                };
                assert!(
                    backend
                        .matvec_weight(&mut out[1..], truncated, x, n, k)
                        .is_err()
                );
            }
        }
        let mut scalar = CpuBackend::new(BackendKind::CpuScalar, Some(1));
        scalar.set_q4k_paired_rows(true);
        let mut s = vec![0.0; n];
        scalar.matvec_weight(&mut s, w, x, n, k).unwrap();
        for (&value, &(reference, abs_sum)) in s.iter().zip(&oracle) {
            assert!((f64::from(value) - reference).abs() <= 1e-4 + abs_sum * 1e-5);
        }
    }
}
