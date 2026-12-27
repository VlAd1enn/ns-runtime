//! EXPERIMENTAL `NsNativeGemm` (`sm_80` Pure-Rust Tensor Core MMA GEMM) parity & TFLOPS test
//! against dynamic `cuBLAS` (Spec §15).

use std::time::Instant;

use ns_cuda::{CudaBackend, GemmDataType, GemmOp, discover_cuda_devices};
use ns_quant::{quantize_bf16, quantize_f16};

#[test]
fn experimental_native_mma_gemm_matches_cublas_and_reports_tflops() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        eprintln!("Skipping NsNativeGemm MMA test (no CUDA GPU)");
        return;
    }
    let gpu = CudaBackend::new(0, None).unwrap();
    if !gpu.has_native_mma_gemm() {
        eprintln!("Skipping NsNativeGemm MMA test (requires Ampere sm_80+)");
        return;
    }
    let alloc = gpu.allocator();

    // 1. Odd unaligned dimensions (M=53, N=67, K=80) with alpha=1.25, beta=0.5!
    let (m, n, k) = (53usize, 67usize, 80usize);
    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.037).sin() * 0.5)
        .collect();
    let b_f32: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.053).cos() * 0.5)
        .collect();
    let c_init: Vec<f32> = (0..m * n)
        .map(|i| ((i as f32) * 0.019).sin() * 0.2)
        .collect();

    for (gdt, a_bytes, b_bytes, tol) in [
        (
            GemmDataType::BF16,
            quantize_bf16(&a_f32),
            quantize_bf16(&b_f32),
            2e-2f32,
        ),
        (
            GemmDataType::F16,
            quantize_f16(&a_f32),
            quantize_f16(&b_f32),
            5e-3f32,
        ),
    ] {
        let d_a = alloc.upload_bytes(&a_bytes).unwrap();
        let d_b = alloc.upload_bytes(&b_bytes).unwrap();
        let d_c_nat = alloc.upload_f32(&c_init).unwrap();
        let d_c_ref = alloc.upload_f32(&c_init).unwrap();

        gpu.native_mma_gemm_nt_raw(
            d_c_nat.device_ptr(),
            d_a.device_ptr(),
            d_b.device_ptr(),
            m,
            n,
            k,
            1.25,
            0.5,
            gdt,
        )
        .unwrap();
        gpu.gemm_row_major_raw(
            GemmOp::NoTrans,
            GemmOp::Trans,
            m,
            n,
            k,
            1.25,
            d_a.device_ptr(),
            gdt,
            d_b.device_ptr(),
            gdt,
            0.5,
            d_c_ref.device_ptr(),
            GemmDataType::F32,
            false,
        )
        .unwrap();
        gpu.synchronize().unwrap();

        let mut c_nat = vec![0.0f32; m * n];
        let mut c_ref = vec![0.0f32; m * n];
        d_c_nat.copy_to_host_f32(&mut c_nat).unwrap();
        d_c_ref.copy_to_host_f32(&mut c_ref).unwrap();

        let max_err = c_nat
            .iter()
            .zip(&c_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < tol,
            "NsNativeGemm {gdt:?} vs cuBLAS mismatch: max_err={max_err:.4e} (tol={tol})"
        );
    }

    // 2. Honest TFLOPS comparison at Transformer FFN shape: M=1024, N=1856, K=768 (BF16)
    let (bm, bn, bk) = (1024usize, 1856usize, 768usize);
    let a_b = alloc.upload_bytes(&vec![0u8; bm * bk * 2]).unwrap();
    let b_b = alloc.upload_bytes(&vec![0u8; bn * bk * 2]).unwrap();
    let c_b = alloc.alloc_zeroed(bm * bn * 4).unwrap();
    let flops = 2.0 * (bm as f64) * (bn as f64) * (bk as f64);

    // Warmup + measure Native MMA
    for _ in 0..3 {
        gpu.native_mma_gemm_nt_raw(
            c_b.device_ptr(),
            a_b.device_ptr(),
            b_b.device_ptr(),
            bm,
            bn,
            bk,
            1.0,
            0.0,
            GemmDataType::BF16,
        )
        .unwrap();
    }
    gpu.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..20 {
        gpu.native_mma_gemm_nt_raw(
            c_b.device_ptr(),
            a_b.device_ptr(),
            b_b.device_ptr(),
            bm,
            bn,
            bk,
            1.0,
            0.0,
            GemmDataType::BF16,
        )
        .unwrap();
    }
    gpu.synchronize().unwrap();
    let nat_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    let nat_tflops = (flops / (nat_ms * 1e-3)) / 1e12;

    // Warmup + measure cuBLAS
    for _ in 0..3 {
        gpu.gemm_row_major_raw(
            GemmOp::NoTrans,
            GemmOp::Trans,
            bm,
            bn,
            bk,
            1.0,
            a_b.device_ptr(),
            GemmDataType::BF16,
            b_b.device_ptr(),
            GemmDataType::BF16,
            0.0,
            c_b.device_ptr(),
            GemmDataType::F32,
            false,
        )
        .unwrap();
    }
    gpu.synchronize().unwrap();
    let t1 = Instant::now();
    for _ in 0..20 {
        gpu.gemm_row_major_raw(
            GemmOp::NoTrans,
            GemmOp::Trans,
            bm,
            bn,
            bk,
            1.0,
            a_b.device_ptr(),
            GemmDataType::BF16,
            b_b.device_ptr(),
            GemmDataType::BF16,
            0.0,
            c_b.device_ptr(),
            GemmDataType::F32,
            false,
        )
        .unwrap();
    }
    gpu.synchronize().unwrap();
    let cb_ms = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
    let cb_tflops = (flops / (cb_ms * 1e-3)) / 1e12;

    eprintln!(
        "[NsNativeGemm EXPERIMENTAL] BF16 1024x1856x768: Native MMA = {nat_tflops:.2} TFLOPS ({nat_ms:.3} ms) vs cuBLAS = {cb_tflops:.2} TFLOPS ({cb_ms:.3} ms)"
    );
}
