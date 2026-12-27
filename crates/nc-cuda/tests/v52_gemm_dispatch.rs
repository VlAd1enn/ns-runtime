//! Explicit real-device verification of the production GEMM dispatcher.
//! Invoke with --ignored to require CUDA, MMA and cuBLAS (no false passes).

use nc_cuda::{CudaBackend, GemmBackend, GemmDataType, GemmOp};
use nc_quant::{quantize_bf16, quantize_f16};

#[test]
#[ignore = "controlled CUDA validation; requires a real Ampere or newer device"]
fn gemm_dispatch_odd_and_vector_shapes_match_cpu() {
    let gpu = CudaBackend::new(0, Some(64 * 1024 * 1024)).unwrap();
    assert!(gpu.has_cublas() && gpu.has_native_mma_gemm());
    let alloc = gpu.allocator();
    // Reject invalid shape/stride arithmetic before any attempt to launch.
    assert!(
        gpu.native_mma_gemm_nt_raw(12, 4, 8, 1, 2, usize::MAX, 1.0, 0.0, GemmDataType::BF16)
            .is_err()
    );
    assert!(
        gpu.native_mma_gemm_nt_raw(
            12,
            4,
            8,
            65535 * 32 + 1,
            2,
            16,
            1.0,
            0.0,
            GemmDataType::BF16
        )
        .is_err()
    );
    assert!(
        gpu.gemm_f32_tiled_raw(
            12,
            4,
            8,
            1,
            2,
            usize::MAX,
            GemmOp::NoTrans,
            GemmOp::Trans,
            1.0,
            0.0
        )
        .is_err()
    );
    assert!(
        gpu.gemm_f32_tiled_raw(
            12,
            4,
            8,
            65535 * 16 + 1,
            2,
            16,
            GemmOp::NoTrans,
            GemmOp::Trans,
            1.0,
            0.0
        )
        .is_err()
    );
    assert!(
        gpu.native_mma_gemm_nt_raw(12, 1, 8, 1, 2, 16, 1.0, 0.0, GemmDataType::BF16)
            .is_err()
    );
    gpu.native_mma_gemm_nt_raw(0, 0, 0, 0, 2, 16, 1.0, 0.0, GemmDataType::BF16)
        .unwrap();

    // Aligned K and ragged M/N (vector path); odd K and misaligned 2-byte valid
    // input pointers (scalar paths). FP16 and BF16 share the staging algorithm.
    for (m, n, k, shift) in [
        (53, 67, 80, 0),
        (53, 67, 79, 0),
        (53, 67, 80, 2),
        (1, 5, 16, 0),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 % 23) as f32 - 11.0) / 16.0)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) / 16.0)
            .collect();
        let c: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32 / 16.0).collect();
        let expected: Vec<f32> = (0..m * n)
            .map(|i| {
                let (r, col) = (i / n, i % n);
                let dot = (0..k).map(|j| a[r * k + j] * b[col * k + j]).sum::<f32>();
                1.25 * dot + 0.5 * c[i]
            })
            .collect();

        for (dt, ab, bb) in [
            (GemmDataType::BF16, quantize_bf16(&a), quantize_bf16(&b)),
            (GemmDataType::F16, quantize_f16(&a), quantize_f16(&b)),
        ] {
            let d_a = alloc.upload_bytes(&[vec![0; shift], ab].concat()).unwrap();
            let d_b = alloc.upload_bytes(&[vec![0; shift], bb].concat()).unwrap();
            let mut d_c = alloc.upload_f32(&c).unwrap();
            for route in [GemmBackend::Native, GemmBackend::Auto, GemmBackend::Cublas] {
                // Vendor paths can have stricter alignment than our native tail kernel.
                // The explicit misaligned case is intended to exercise native only.
                if shift != 0 && route != GemmBackend::Native {
                    continue;
                }
                d_c.copy_from_host_f32(&c).unwrap();
                gpu.gemm_row_major_with_backend_raw(
                    route,
                    GemmOp::NoTrans,
                    GemmOp::Trans,
                    m,
                    n,
                    k,
                    1.25,
                    d_a.device_ptr() + shift as u64,
                    dt,
                    d_b.device_ptr() + shift as u64,
                    dt,
                    0.5,
                    d_c.device_ptr(),
                    GemmDataType::F32,
                    false,
                )
                .unwrap();
                gpu.synchronize().unwrap();
                let mut actual = vec![0.0; m * n];
                d_c.copy_to_host_f32(&mut actual).unwrap();
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(&x, &y)| x.is_finite() && (x - y).abs() <= 0.005),
                    "{route:?} {dt:?}, {m}x{n}x{k}, shift={shift}"
                );
            }
            assert!(
                gpu.gemm_row_major_with_backend_raw(
                    GemmBackend::Native,
                    GemmOp::NoTrans,
                    GemmOp::NoTrans,
                    m,
                    n,
                    k,
                    1.0,
                    d_a.device_ptr(),
                    dt,
                    d_b.device_ptr(),
                    dt,
                    0.0,
                    d_c.device_ptr(),
                    GemmDataType::F32,
                    false,
                )
                .is_err()
            );
        }
    }

    // The F32 explicit path covers all four transpose combinations.
    let a = [1., 2., 3., 4., 5., 6.]; // row-major 2 x 3
    let at = [1., 4., 2., 5., 3., 6.];
    let b = [7., 8., 9., 10., 11., 12.]; // row-major 3 x 2
    let bt = [7., 9., 11., 8., 10., 12.];
    for (op_a, x) in [(GemmOp::NoTrans, a), (GemmOp::Trans, at)] {
        for (op_b, y) in [(GemmOp::NoTrans, b), (GemmOp::Trans, bt)] {
            let da = alloc.upload_f32(&x).unwrap();
            let db = alloc.upload_f32(&y).unwrap();
            let dc = alloc.alloc_zeroed(4 * 4).unwrap();
            gpu.gemm_row_major_with_backend_raw(
                GemmBackend::Native,
                op_a,
                op_b,
                2,
                2,
                3,
                1.,
                da.device_ptr(),
                GemmDataType::F32,
                db.device_ptr(),
                GemmDataType::F32,
                0.,
                dc.device_ptr(),
                GemmDataType::F32,
                false,
            )
            .unwrap();
            gpu.synchronize().unwrap();
            let mut out = [0.; 4];
            dc.copy_to_host_f32(&mut out).unwrap();
            assert_eq!(out, [58., 64., 139., 154.]);
        }
    }
    println!(
        "explicit native, auto/vendor BF16+FP16 NT: ragged/aligned/misaligned; F32 all transposes; invalid extents refused"
    );
}
