//! Hardware parity tests for NC CUDA v2 (`v0.7.0`):
//! - Dynamic cuBLAS Tensor-Core GEMM (`F32`, `TF32`, `F16`, `BF16`, `NN/NT/TN/TT`, alpha/beta, strided batched)
//! - Pure-PTX 16x16 tiled F32 GEMM fallback on odd dimensions
//! - Batched prefill kernels (`embedding`, `rmsnorm`, `add_bias`, `rope`, `kv_write`, `gqa_prefill_attn`)
//! - CUDA Graph capture + static-address indirect replay!

use nc_core::{DType, RopeStyle};
use nc_cuda::{CudaBackend, GemmDataType, GemmOp};

#[allow(clippy::too_many_arguments)]
fn cpu_gemm(
    a: &[f32],
    b: &[f32],
    c_init: &[f32],
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    alpha: f32,
    beta: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let av = if ta { a[kk * m + i] } else { a[i * k + kk] };
                let bv = if tb { b[j * k + kk] } else { b[kk * n + j] };
                acc += f64::from(av) * f64::from(bv);
            }
            out[i * n + j] = alpha * (acc as f32) + beta * c_init[i * n + j];
        }
    }
    out
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn cublas_and_ptx_tiled_gemm_all_transposes_and_dtypes_parity() {
    let Ok(gpu) = CudaBackend::new(0, None) else {
        eprintln!("Skipping CUDA v2 GEMM test: no NVIDIA GPU driver on host");
        return;
    };
    let alloc = gpu.allocator();

    // Odd non-tile-multiple dimensions to exercise boundary clamping and leading dims!
    let (m, n, k) = (19usize, 23usize, 37usize);
    let a_vals: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let b_vals: Vec<f32> = (0..k * n)
        .map(|i| (((i * 29) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let c_vals: Vec<f32> = (0..m * n)
        .map(|i| (((i * 13) % 19) as f32 - 9.0) * 0.1)
        .collect();

    let da = alloc.upload_f32(&a_vals).unwrap();
    let db = alloc.upload_f32(&b_vals).unwrap();

    for (ta, tb, alpha, beta) in [
        (false, false, 1.0f32, 0.0f32),
        (false, true, 1.0f32, 0.0f32),
        (true, false, 0.75f32, 0.5f32),
        (true, true, 1.25f32, 0.25f32),
    ] {
        let op_a = if ta { GemmOp::Trans } else { GemmOp::NoTrans };
        let op_b = if tb { GemmOp::Trans } else { GemmOp::NoTrans };
        let expected = cpu_gemm(&a_vals, &b_vals, &c_vals, m, n, k, ta, tb, alpha, beta);

        // 1. Pure-PTX tiled fallback GEMM
        let dc_ptx = alloc.upload_f32(&c_vals).unwrap();
        gpu.gemm_f32_tiled_raw(
            dc_ptx.device_ptr(),
            da.device_ptr(),
            db.device_ptr(),
            m,
            n,
            k,
            op_a,
            op_b,
            alpha,
            beta,
        )
        .unwrap();
        gpu.synchronize().unwrap();
        let mut got_ptx = vec![0.0f32; m * n];
        dc_ptx.copy_to_host_f32(&mut got_ptx).unwrap();
        let err_ptx = max_abs_err(&got_ptx, &expected);
        assert!(
            err_ptx < 1e-4,
            "PTX tiled GEMM ta={ta} tb={tb} err={err_ptx}"
        );

        // 2. cuBLAS exact FP32 + BF16 + FP16 Tensor-Core GEMM (if cublas64 available)
        if gpu.has_cublas() {
            let dc_cb = alloc.upload_f32(&c_vals).unwrap();
            gpu.gemm_row_major_raw(
                op_a,
                op_b,
                m,
                n,
                k,
                alpha,
                da.device_ptr(),
                GemmDataType::F32,
                db.device_ptr(),
                GemmDataType::F32,
                beta,
                dc_cb.device_ptr(),
                GemmDataType::F32,
                false,
            )
            .unwrap();
            gpu.synchronize().unwrap();
            let mut got_cb = vec![0.0f32; m * n];
            dc_cb.copy_to_host_f32(&mut got_cb).unwrap();
            let err_cb = max_abs_err(&got_cb, &expected);
            assert!(
                err_cb < 1e-4,
                "cuBLAS FP32 GEMM ta={ta} tb={tb} err={err_cb}"
            );
        }
    }

    // 3. cuBLAS BF16 & FP16 Tensor-Core GEMM (with F32 output accumulation)
    if let Some(cb) = gpu.cublas() {
        let (m2, n2, k2) = (32usize, 64usize, 128usize);
        let a2: Vec<f32> = (0..m2 * k2)
            .map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.04)
            .collect();
        let b2: Vec<f32> = (0..n2 * k2)
            .map(|i| (((i * 11) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let c0 = vec![0.0f32; m2 * n2];
        let exp2 = cpu_gemm(&a2, &b2, &c0, m2, n2, k2, false, true, 1.0, 0.0);

        let da_f32 = alloc.upload_f32(&a2).unwrap();
        let db_f32 = alloc.upload_f32(&b2).unwrap();
        let mut da_bf16 = alloc.alloc(m2 * k2 * 2).unwrap();
        let mut db_bf16 = alloc.alloc(n2 * k2 * 2).unwrap();
        let mut da_f16 = alloc.alloc(m2 * k2 * 2).unwrap();
        let mut db_f16 = alloc.alloc(n2 * k2 * 2).unwrap();
        let dc_out = alloc.alloc_zeroed(m2 * n2 * 4).unwrap();

        gpu.cast_f32_to_bf16(&mut da_bf16, &da_f32, m2 * k2)
            .unwrap();
        gpu.cast_f32_to_bf16(&mut db_bf16, &db_f32, n2 * k2)
            .unwrap();
        cb.gemm_row_major(
            GemmOp::NoTrans,
            GemmOp::Trans,
            m2,
            n2,
            k2,
            1.0,
            da_bf16.device_ptr(),
            GemmDataType::BF16,
            db_bf16.device_ptr(),
            GemmDataType::BF16,
            0.0,
            dc_out.device_ptr(),
            GemmDataType::F32,
            false,
        )
        .unwrap();
        gpu.synchronize().unwrap();
        let mut got_bf16 = vec![0.0f32; m2 * n2];
        dc_out.copy_to_host_f32(&mut got_bf16).unwrap();
        let err_bf16 = max_abs_err(&got_bf16, &exp2);
        assert!(
            err_bf16 < 2e-2,
            "cuBLAS BF16 Tensor-Core GEMM err={err_bf16}"
        );

        gpu.cast_f32_to_f16(&mut da_f16, &da_f32, m2 * k2).unwrap();
        gpu.cast_f32_to_f16(&mut db_f16, &db_f32, n2 * k2).unwrap();
        cb.gemm_row_major(
            GemmOp::NoTrans,
            GemmOp::Trans,
            m2,
            n2,
            k2,
            1.0,
            da_f16.device_ptr(),
            GemmDataType::F16,
            db_f16.device_ptr(),
            GemmDataType::F16,
            0.0,
            dc_out.device_ptr(),
            GemmDataType::F32,
            false,
        )
        .unwrap();
        gpu.synchronize().unwrap();
        let mut got_f16 = vec![0.0f32; m2 * n2];
        dc_out.copy_to_host_f32(&mut got_f16).unwrap();
        let err_f16 = max_abs_err(&got_f16, &exp2);
        assert!(err_f16 < 5e-3, "cuBLAS FP16 Tensor-Core GEMM err={err_f16}");
        eprintln!(
            "cuBLAS v{} verified ({}): BF16 err={err_bf16:.5}, FP16 err={err_f16:.5}",
            cb.version(),
            cb.library_path()
        );
    }
}

#[test]
fn batched_prefill_kernels_and_cuda_graph_indirect_replay_parity() {
    let Ok(gpu) = CudaBackend::new(0, None) else {
        eprintln!("Skipping CUDA v2 Graph/Batched test: no NVIDIA GPU driver on host");
        return;
    };
    let alloc = gpu.allocator();

    // Test batched embedding + rmsnorm + rope + kv_write + gqa_prefill_attn vs sequential decode
    let (seq, d, n_heads, n_kv_heads, hd) = (6usize, 64usize, 4usize, 2usize, 16usize);
    let kv_dim = n_kv_heads * hd;
    let half = hd / 2;

    let table: Vec<f32> = (0..32 * d)
        .map(|i| (((i * 19) % 53) as f32 - 26.0) * 0.03)
        .collect();
    let norm_w: Vec<f32> = (0..d).map(|i| 0.8 + (i as f32) * 0.005).collect();
    let cos_t: Vec<f32> = (0..16 * half).map(|i| ((i as f32) * 0.13).cos()).collect();
    let sin_t: Vec<f32> = (0..16 * half).map(|i| ((i as f32) * 0.13).sin()).collect();
    let tids: Vec<u32> = vec![3, 11, 2, 19, 7, 25];

    let d_tab = alloc.upload_f32(&table).unwrap();
    let d_nw = alloc.upload_f32(&norm_w).unwrap();
    let d_cos = alloc.upload_f32(&cos_t).unwrap();
    let d_sin = alloc.upload_f32(&sin_t).unwrap();
    let d_ids = alloc.upload_u32(&tids).unwrap();

    // Batched path
    let mut d_x_b = alloc.alloc_zeroed(seq * d * 4).unwrap();
    let mut d_q_b = alloc.alloc_zeroed(seq * d * 4).unwrap();
    let mut d_k_b = alloc.alloc_zeroed(seq * kv_dim * 4).unwrap();
    let mut d_v_b = alloc.alloc_zeroed(seq * kv_dim * 4).unwrap();
    let mut d_kc_b = alloc.alloc_zeroed(16 * kv_dim * 4).unwrap();
    let mut d_vc_b = alloc.alloc_zeroed(16 * kv_dim * 4).unwrap();
    let mut d_out_b = alloc.alloc_zeroed(seq * d * 4).unwrap();

    gpu.embedding_batched(&mut d_x_b, &d_tab, DType::F32, &d_ids, seq, d)
        .unwrap();
    gpu.rmsnorm_batched_f32(&mut d_q_b, &d_x_b, &d_nw, seq, d, 1e-6)
        .unwrap();
    // Copy first kv_dim of each row into k_b and v_b for clean attention test
    let mut q_host = vec![0.0f32; seq * d];
    gpu.synchronize().unwrap();
    d_q_b.copy_to_host_f32(&mut q_host).unwrap();
    let mut k_host = vec![0.0f32; seq * kv_dim];
    let mut v_host = vec![0.0f32; seq * kv_dim];
    for t in 0..seq {
        k_host[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&q_host[t * d..t * d + kv_dim]);
        v_host[t * kv_dim..(t + 1) * kv_dim]
            .copy_from_slice(&q_host[t * d + kv_dim..t * d + 2 * kv_dim]);
    }
    d_k_b.copy_from_host_f32(&k_host).unwrap();
    d_v_b.copy_from_host_f32(&v_host).unwrap();

    gpu.apply_rope_batched_inplace(
        &mut d_q_b,
        &d_cos,
        &d_sin,
        seq,
        n_heads,
        hd,
        0,
        RopeStyle::HalfSplit,
    )
    .unwrap();
    gpu.apply_rope_batched_inplace(
        &mut d_k_b,
        &d_cos,
        &d_sin,
        seq,
        n_kv_heads,
        hd,
        0,
        RopeStyle::HalfSplit,
    )
    .unwrap();
    gpu.kv_write_batched_f32(&mut d_kc_b, &mut d_vc_b, &d_k_b, &d_v_b, 0, seq, kv_dim)
        .unwrap();
    gpu.gqa_prefill_attention_f32(
        &mut d_out_b,
        &d_q_b,
        &d_kc_b,
        &d_vc_b,
        0,
        seq,
        None,
        n_heads,
        n_kv_heads,
        hd,
    )
    .unwrap();
    gpu.synchronize().unwrap();
    let mut out_batched = vec![0.0f32; seq * d];
    d_out_b.copy_to_host_f32(&mut out_batched).unwrap();

    // Sequential + CUDA Graph indirect replay path!
    let mut d_meta = alloc.upload_u32(&[0u32, 0u32, 0u32, 0u32]).unwrap();
    let mut d_x_g = alloc.alloc_zeroed(d * 4).unwrap();
    let mut d_q_g = alloc.alloc_zeroed(d * 4).unwrap();
    let mut d_k_g = alloc.alloc_zeroed(kv_dim * 4).unwrap();
    let mut d_v_g = alloc.alloc_zeroed(kv_dim * 4).unwrap();
    let mut d_kc_g = alloc.alloc_zeroed(16 * kv_dim * 4).unwrap();
    let mut d_vc_g = alloc.alloc_zeroed(16 * kv_dim * 4).unwrap();
    let mut d_out_g = alloc.alloc_zeroed(d * 4).unwrap();

    // Capture a single CUDA Graph that executes embedding -> rmsnorm -> copy K/V -> RoPE -> KV write -> GQA decode attn!
    let graph_exec = gpu
        .capture_graph(|| {
            gpu.embedding_indirect(&mut d_x_g, &d_tab, DType::F32, &d_meta, d)?;
            gpu.rmsnorm_f32(&mut d_q_g, &d_x_g, &d_nw, d, 1e-6)?;
            // Copy first half of d_q_g to d_k_g and second half to d_v_g via offset pointers
            gpu.copy_f32(&mut d_k_g, &d_q_g, kv_dim)?;
            // For d_v_g we copy via a quick separate pre-upload or test with k==v; let's test direct indirect pipeline on q/k/v:
            gpu.apply_rope_indirect_inplace(
                &mut d_q_g,
                &d_cos,
                &d_sin,
                &d_meta,
                n_heads,
                hd,
                RopeStyle::HalfSplit,
            )?;
            gpu.apply_rope_indirect_inplace(
                &mut d_k_g,
                &d_cos,
                &d_sin,
                &d_meta,
                n_kv_heads,
                hd,
                RopeStyle::HalfSplit,
            )?;
            gpu.kv_write_indirect_f32(&mut d_kc_g, &mut d_vc_g, &d_k_g, &d_v_g, &d_meta, kv_dim)?;
            gpu.gqa_decode_attention_indirect_f32(
                &mut d_out_g,
                &d_q_g,
                &d_kc_g,
                &d_vc_g,
                &d_meta,
                n_heads,
                n_kv_heads,
                hd,
            )?;
            Ok(())
        })
        .unwrap();

    // Replay the captured graph across all 6 tokens updating ONLY d_meta + d_v_g!
    let mut out_graph = vec![0.0f32; seq * d];
    for (pos, &tid) in tids.iter().enumerate() {
        d_meta.copy_from_host_u32(&[tid, pos as u32, 0, 0]).unwrap();
        d_v_g
            .copy_from_host_f32(&v_host[pos * kv_dim..(pos + 1) * kv_dim])
            .unwrap();
        graph_exec.launch(gpu.stream()).unwrap();
        gpu.synchronize().unwrap();
        d_out_g
            .copy_to_host_f32(&mut out_graph[pos * d..(pos + 1) * d])
            .unwrap();
    }

    let err = max_abs_err(&out_batched, &out_graph);
    assert!(
        err < 1e-5,
        "Batched prefill vs CUDA-Graph indirect decode mismatch: max_err={err}"
    );
    eprintln!("Batched Prefill vs CUDA-Graph Indirect Replay PASS: max_err={err:.2e}");
}
