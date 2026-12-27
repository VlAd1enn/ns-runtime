//! Independent GGUF Q5_0/Q8_0 code-layout and wide dispatch checks.
use nc_core::{BackendKind, DType};
use nc_cpu::{CpuBackend, WeightMatrixRef};
use nc_quant::f16_bits_to_f32;

fn packed(dtype: DType, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = vec![0xa5]; // intentional unaligned input start
    let mut floats = Vec::new();
    for b in 0..rows * cols / 32 {
        let d = [0x3000u16, 0xb400, 0x0001, 0x3800][b % 4];
        let scale = f16_bits_to_f32(d);
        bytes.extend(d.to_le_bytes());
        if dtype == DType::GgufQ5_0 {
            // Independent code generator covers low/high nibbles and all 32 high-mask positions.
            let codes: [u8; 32] =
                std::array::from_fn(|i| ((i * 17 + b * 11 + (b >> 3)) % 32) as u8);
            let mut high = 0u32;
            for (i, &q) in codes.iter().enumerate() {
                high |= u32::from(q >> 4) << i;
            }
            bytes.extend(high.to_le_bytes());
            for i in 0..16 {
                bytes.push((codes[i] & 15) | ((codes[i + 16] & 15) << 4));
            }
            floats.extend(codes.map(|q| (f32::from(q) - 16.0) * scale));
        } else {
            for i in 0..32 {
                let q = (((i * 97 + b * 31) % 256) as i16 - 128) as i8;
                bytes.push(q as u8);
                floats.push(f32::from(q) * scale);
            }
        }
    }
    (bytes, floats)
}

#[test]
fn wide_quantized_kernels_match_independent_f64_reference() {
    for threads in [1, 2, 6] {
        let mut baseline = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
        baseline.set_gguf_wide_simd(false);
        let mut wide = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
        wide.set_gguf_wide_simd(true);
        let mut scalar = CpuBackend::new(BackendKind::CpuScalar, Some(1));
        scalar.set_gguf_wide_simd(true);
        assert!(!scalar.gguf_wide_simd_active());
        for dtype in [DType::GgufQ5_0, DType::GgufQ8_0] {
            for cols in [32, 96, 896] {
                let rows = 19;
                let (packed, reference) = packed(dtype, rows, cols);
                let mut x = vec![123.0];
                x.extend((0..cols).map(|i| (((i * 23) % 157) as f32 - 78.) / 128.));
                let x = &x[1..];
                let w = WeightMatrixRef::Gguf {
                    dtype,
                    data: &packed[1..],
                };
                let mut a = vec![0.; rows];
                let mut b = vec![123.; rows + 2];
                let mut c = vec![0.; rows];
                baseline.matvec_weight(&mut a, w, x, rows, cols).unwrap();
                wide.matvec_weight(&mut b[1..rows + 1], w, x, rows, cols)
                    .unwrap();
                scalar.matvec_weight(&mut c, w, x, rows, cols).unwrap();
                assert_eq!(b[0], 123.);
                assert_eq!(b[rows + 1], 123.);
                for r in 0..rows {
                    let products = reference[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(&w, &x)| f64::from(w) * f64::from(x));
                    let expected = products.clone().sum::<f64>();
                    let tolerance = 1e-4 + 1e-5 * products.map(f64::abs).sum::<f64>();
                    for v in [a[r], b[r + 1], c[r]] {
                        assert!(
                            (f64::from(v) - expected).abs() <= tolerance,
                            "{dtype} row{r}: got {v}, expected {expected}"
                        );
                    }
                    if !wide.gguf_wide_simd_active() {
                        assert_eq!(a[r].to_bits(), b[r + 1].to_bits());
                    }
                }
                let bad = WeightMatrixRef::Gguf {
                    dtype,
                    data: &packed[1..packed.len() - 1],
                };
                assert!(wide.matvec_weight(&mut a, bad, x, rows, cols).is_err());
            }
        }
    }
    let mut b = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    b.set_gguf_wide_simd(true);
    println!(
        "GGUF wide AVX512 actually selected: {}",
        b.gguf_wide_simd_active()
    );
}
