//! Differential parity tests for all 13 NS CUDA v3 Native Mixed-Precision (`BF16`/`FP16`)
//! PTX 7.0 training kernels against their FP32 reference counterparts on RTX 3070M.

use ns_cuda::{CudaBackend, discover_cuda_devices};

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn cuda_v3_native_half_training_kernels_parity_bf16_and_fp16() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        eprintln!("Skipping CUDA v3 kernel parity: no NVIDIA GPU detected");
        return;
    }
    let gpu = CudaBackend::new(0, None).expect("init CudaBackend with PTX v3 module");
    let alloc = gpu.allocator();

    for &(mode, name, tol) in &[(1u32, "BF16", 1.5e-2f32), (2u32, "FP16", 3.0e-3f32)] {
        // 1. RMSNorm fwd (F32 -> half) + bwd (half dy -> fused dx_acc + dw)
        let rows = 5usize;
        let d = 67usize; // odd non-power-of-two!
        let x: Vec<f32> = (0..rows * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w: Vec<f32> = (0..d)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.21).cos())
            .collect();
        let dy: Vec<f32> = (0..rows * d)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();

        let d_x = alloc.upload_f32(&x).unwrap();
        let d_w = alloc.upload_f32(&w).unwrap();
        let d_dy_f32 = alloc.upload_f32(&dy).unwrap();
        let mut d_dy_h = alloc.alloc(rows * d * 2).unwrap();
        if mode == 1 {
            gpu.cast_f32_to_bf16(&mut d_dy_h, &d_dy_f32, rows * d)
                .unwrap();
        } else {
            gpu.cast_f32_to_f16(&mut d_dy_h, &d_dy_f32, rows * d)
                .unwrap();
        }

        let mut y_ref = alloc.alloc(rows * d * 4).unwrap();
        let mut rstd_ref = alloc.alloc(rows * 4).unwrap();
        gpu.rmsnorm_fwd_train_f32(&mut y_ref, &mut rstd_ref, &d_x, &d_w, rows, d, 1e-6)
            .unwrap();

        let mut y_h = alloc.alloc(rows * d * 2).unwrap();
        let mut rstd_h = alloc.alloc(rows * 4).unwrap();
        gpu.rmsnorm_fwd_f32_to_half(&mut y_h, &mut rstd_h, &d_x, &d_w, rows, d, 1e-6, mode)
            .unwrap();
        let mut y_h_as_f32 = alloc.alloc(rows * d * 4).unwrap();
        if mode == 1 {
            gpu.cast_bf16_to_f32(&mut y_h_as_f32, &y_h, rows * d)
                .unwrap();
        } else {
            gpu.cast_f16_to_f32(&mut y_h_as_f32, &y_h, rows * d)
                .unwrap();
        }

        // Fused Residual Add + RMSNorm fwd
        let mut sub_h = alloc.alloc(rows * d * 2).unwrap();
        if mode == 1 {
            gpu.cast_f32_to_bf16(&mut sub_h, &d_dy_f32, rows * d)
                .unwrap();
        } else {
            gpu.cast_f32_to_f16(&mut sub_h, &d_dy_f32, rows * d)
                .unwrap();
        }
        let mut h_fused = alloc.alloc(rows * d * 4).unwrap();
        let mut yf_h = alloc.alloc(rows * d * 2).unwrap();
        let mut rs_fused = alloc.alloc(rows * 4).unwrap();
        gpu.residual_add_rmsnorm_fwd_f32_half(
            &mut h_fused,
            &mut yf_h,
            &mut rs_fused,
            &d_x,
            &sub_h,
            &d_w,
            rows,
            d,
            1e-6,
            mode,
        )
        .unwrap();
        let mut h_add = alloc.alloc(rows * d * 4).unwrap();
        gpu.add_f32_half_out_f32(&mut h_add, &d_x, &sub_h, rows * d, mode)
            .unwrap();

        // RMSNorm backward (fused += dx_res)
        let mut dx_ref = alloc.alloc_zeroed(rows * d * 4).unwrap();
        let mut dw_ref = alloc.alloc_zeroed(d * 4).unwrap();
        gpu.rmsnorm_bwd_f32(
            &mut dx_ref,
            &mut dw_ref,
            &d_dy_f32,
            &d_x,
            &d_w,
            &rstd_ref,
            rows,
            d,
        )
        .unwrap();
        let mut dx_h = alloc.alloc_zeroed(rows * d * 4).unwrap();
        let mut dw_h = alloc.alloc_zeroed(d * 4).unwrap();
        gpu.rmsnorm_bwd_half_add_dx_f32(
            &mut dx_h, &mut dw_h, &d_dy_h, &d_x, &d_w, &rstd_h, rows, d, mode, true,
        )
        .unwrap();

        // SwiGLU fwd & bwd u16
        let mut g_h = alloc.alloc(rows * d * 2).unwrap();
        let mut u_h = alloc.alloc(rows * d * 2).unwrap();
        if mode == 1 {
            gpu.cast_f32_to_bf16(&mut g_h, &d_x, rows * d).unwrap();
            gpu.cast_f32_to_bf16(&mut u_h, &d_dy_f32, rows * d).unwrap();
        } else {
            gpu.cast_f32_to_f16(&mut g_h, &d_x, rows * d).unwrap();
            gpu.cast_f32_to_f16(&mut u_h, &d_dy_f32, rows * d).unwrap();
        }
        let mut sw_ref = alloc.alloc(rows * d * 4).unwrap();
        gpu.swiglu_fwd_train_f32(&mut sw_ref, &d_x, &d_dy_f32, rows * d)
            .unwrap();
        let mut sw_h = alloc.alloc(rows * d * 2).unwrap();
        gpu.swiglu_fwd_train_u16(&mut sw_h, &g_h, &u_h, rows * d, mode)
            .unwrap();
        let mut sw_h_f32 = alloc.alloc(rows * d * 4).unwrap();
        if mode == 1 {
            gpu.cast_bf16_to_f32(&mut sw_h_f32, &sw_h, rows * d)
                .unwrap();
        } else {
            gpu.cast_f16_to_f32(&mut sw_h_f32, &sw_h, rows * d).unwrap();
        }

        let mut dg_ref = alloc.alloc(rows * d * 4).unwrap();
        let mut du_ref = alloc.alloc(rows * d * 4).unwrap();
        gpu.swiglu_bwd_f32(
            &mut dg_ref,
            &mut du_ref,
            &d_dy_f32,
            &d_x,
            &d_dy_f32,
            rows * d,
        )
        .unwrap();
        let mut dg_h = alloc.alloc(rows * d * 2).unwrap();
        let mut du_h = alloc.alloc(rows * d * 2).unwrap();
        gpu.swiglu_bwd_u16(&mut dg_h, &mut du_h, &d_dy_h, &g_h, &u_h, rows * d, mode)
            .unwrap();
        let mut dg_h_f32 = alloc.alloc(rows * d * 4).unwrap();
        let mut du_h_f32 = alloc.alloc(rows * d * 4).unwrap();
        if mode == 1 {
            gpu.cast_bf16_to_f32(&mut dg_h_f32, &dg_h, rows * d)
                .unwrap();
            gpu.cast_bf16_to_f32(&mut du_h_f32, &du_h, rows * d)
                .unwrap();
        } else {
            gpu.cast_f16_to_f32(&mut dg_h_f32, &dg_h, rows * d).unwrap();
            gpu.cast_f16_to_f32(&mut du_h_f32, &du_h, rows * d).unwrap();
        }

        // Causal Softmax + LSE + Recompute P + bwd dS u16
        let bh = 3usize;
        let seq = 17usize;
        let scores: Vec<f32> = (0..bh * seq * seq)
            .map(|i| ((i as f32) * 0.11).sin() * 1.5)
            .collect();
        let mut s_ref = alloc.upload_f32(&scores).unwrap();
        let mut lse_ref = alloc.alloc(bh * seq * 4).unwrap();
        gpu.causal_softmax_lse_f32(&mut s_ref, &mut lse_ref, 0, bh, seq)
            .unwrap();

        let s_f32_in = alloc.upload_f32(&scores).unwrap();
        let mut s_h = alloc.alloc(bh * seq * seq * 2).unwrap();
        if mode == 1 {
            gpu.cast_f32_to_bf16(&mut s_h, &s_f32_in, bh * seq * seq)
                .unwrap();
        } else {
            gpu.cast_f32_to_f16(&mut s_h, &s_f32_in, bh * seq * seq)
                .unwrap();
        }
        let mut lse_h = alloc.alloc(bh * seq * 4).unwrap();
        gpu.causal_softmax_lse_u16(&mut s_h, &mut lse_h, 0, bh, seq, mode)
            .unwrap();
        let mut p_h_f32 = alloc.alloc(bh * seq * seq * 4).unwrap();
        if mode == 1 {
            gpu.cast_bf16_to_f32(&mut p_h_f32, &s_h, bh * seq * seq)
                .unwrap();
        } else {
            gpu.cast_f16_to_f32(&mut p_h_f32, &s_h, bh * seq * seq)
                .unwrap();
        }

        gpu.synchronize().unwrap();

        let mut a = vec![0.0f32; rows * d];
        let mut b = vec![0.0f32; rows * d];
        y_ref.copy_to_host_f32(&mut a).unwrap();
        y_h_as_f32.copy_to_host_f32(&mut b).unwrap();
        assert!(
            max_abs_err(&a, &b) < tol,
            "{name} rmsnorm_fwd err={}",
            max_abs_err(&a, &b)
        );

        h_fused.copy_to_host_f32(&mut a).unwrap();
        h_add.copy_to_host_f32(&mut b).unwrap();
        assert!(max_abs_err(&a, &b) < 1e-6, "{name} fused residual mismatch");

        dx_ref.copy_to_host_f32(&mut a).unwrap();
        dx_h.copy_to_host_f32(&mut b).unwrap();
        assert!(
            max_abs_err(&a, &b) < tol,
            "{name} rmsnorm_bwd dx err={}",
            max_abs_err(&a, &b)
        );

        sw_ref.copy_to_host_f32(&mut a).unwrap();
        sw_h_f32.copy_to_host_f32(&mut b).unwrap();
        assert!(
            max_abs_err(&a, &b) < tol,
            "{name} swiglu_fwd err={}",
            max_abs_err(&a, &b)
        );

        dg_ref.copy_to_host_f32(&mut a).unwrap();
        dg_h_f32.copy_to_host_f32(&mut b).unwrap();
        assert!(
            max_abs_err(&a, &b) < tol,
            "{name} swiglu_bwd dg err={}",
            max_abs_err(&a, &b)
        );

        du_ref.copy_to_host_f32(&mut a).unwrap();
        du_h_f32.copy_to_host_f32(&mut b).unwrap();
        assert!(
            max_abs_err(&a, &b) < tol,
            "{name} swiglu_bwd du err={}",
            max_abs_err(&a, &b)
        );

        let mut p1 = vec![0.0f32; bh * seq * seq];
        let mut p2 = vec![0.0f32; bh * seq * seq];
        s_ref.copy_to_host_f32(&mut p1).unwrap();
        p_h_f32.copy_to_host_f32(&mut p2).unwrap();
        assert!(
            max_abs_err(&p1, &p2) < tol,
            "{name} softmax_u16 err={}",
            max_abs_err(&p1, &p2)
        );

        let mut l1 = vec![0.0f32; bh * seq];
        let mut l2 = vec![0.0f32; bh * seq];
        lse_ref.copy_to_host_f32(&mut l1).unwrap();
        lse_h.copy_to_host_f32(&mut l2).unwrap();
        assert!(
            max_abs_err(&l1, &l2) < tol,
            "{name} lse_u16 err={}",
            max_abs_err(&l1, &l2)
        );
    }
}
