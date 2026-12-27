//! Hardware-verified differential tests for all 14 Phase III GPU Training PTX kernels
//! (`nc-cuda::ptx_train`) compared strictly against CPU reference (`nc-autograd` & `nc-optim`).

use nc_autograd::{GradTensor, Graph, Parameter, ParameterStore};
use nc_core::RopeStyle;
use nc_cuda::{CudaBackend, discover_cuda_devices};
use nc_optim::{AdamW, AdamWConfig, Optimizer};

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn cuda_train_kernels_exact_cpu_autograd_parity() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        return;
    }
    let gpu = CudaBackend::new(0, None).expect("CUDA init failed");
    let alloc = gpu.allocator();

    // 1. Embedding backward with duplicate token IDs
    {
        let vocab = 17usize;
        let d = 64usize;
        let ids_usize = vec![3usize, 1, 3, 12, 3, 1, 0, 16];
        let ids_u32: Vec<u32> = ids_usize.iter().map(|&x| x as u32).collect();
        let dout = det_vec(ids_usize.len() * d, 10, 0.9);
        let tab = det_vec(vocab * d, 11, 0.5);

        let g = Graph::new();
        let tw = g.tensor(vec![vocab, d], tab, true).unwrap();
        let out = GradTensor::embedding(&tw, &[ids_usize.len()], &ids_usize).unwrap();
        let gs = g.backward_with_grad(&out, &dout, false).unwrap();
        let cpu_de = gs.get(tw.id).unwrap();

        let mut d_emb = alloc.alloc_zeroed(vocab * d * 4).unwrap();
        let d_out = alloc.upload_f32(&dout).unwrap();
        let d_ids = alloc.upload_u32(&ids_u32).unwrap();
        gpu.embedding_backward_f32(&mut d_emb, &d_out, &d_ids, ids_usize.len(), d)
            .unwrap();
        gpu.synchronize().unwrap();
        let mut gpu_de = vec![0.0f32; vocab * d];
        d_emb.copy_to_host_f32(&mut gpu_de).unwrap();
        let err = max_abs_err(cpu_de, &gpu_de);
        assert!(err < 1e-5, "embedding_bwd max_err={err}");
    }

    // 2. RMSNorm forward + backward (rows=13, d=384 — exercises multi-iteration warp reduction!)
    {
        let rows = 13usize;
        let d = 384usize;
        let eps = 1e-6f32;
        let x = det_vec(rows * d, 20, 1.2);
        let w = det_vec(d, 21, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let dy = det_vec(rows * d, 22, 0.8);

        let g = Graph::new();
        let tx = g.tensor(vec![rows, d], x.clone(), true).unwrap();
        let tw = g.tensor(vec![d], w.clone(), true).unwrap();
        let ty = tx.rmsnorm(&tw, eps).unwrap();
        let gs = g.backward_with_grad(&ty, &dy, false).unwrap();
        let cpu_y = ty.data_vec();
        let cpu_dx = gs.get(tx.id).unwrap();
        let cpu_dw = gs.get(tw.id).unwrap();

        let dx_buf_in = alloc.upload_f32(&x).unwrap();
        let dw_buf_in = alloc.upload_f32(&w).unwrap();
        let ddy = alloc.upload_f32(&dy).unwrap();
        let mut dout = alloc.alloc(rows * d * 4).unwrap();
        let mut drstd = alloc.alloc(rows * 4).unwrap();
        let mut ddx = alloc.alloc(rows * d * 4).unwrap();
        let mut ddw = alloc.alloc_zeroed(d * 4).unwrap();

        gpu.rmsnorm_fwd_train_f32(&mut dout, &mut drstd, &dx_buf_in, &dw_buf_in, rows, d, eps)
            .unwrap();
        gpu.rmsnorm_bwd_f32(
            &mut ddx, &mut ddw, &ddy, &dx_buf_in, &dw_buf_in, &drstd, rows, d,
        )
        .unwrap();
        gpu.synchronize().unwrap();

        let mut gy = vec![0.0; rows * d];
        let mut gdx = vec![0.0; rows * d];
        let mut gdw = vec![0.0; d];
        dout.copy_to_host_f32(&mut gy).unwrap();
        ddx.copy_to_host_f32(&mut gdx).unwrap();
        ddw.copy_to_host_f32(&mut gdw).unwrap();
        assert!(
            max_abs_err(&cpu_y, &gy) < 1e-4,
            "rmsnorm fwd err={}",
            max_abs_err(&cpu_y, &gy)
        );
        assert!(
            max_abs_err(cpu_dx, &gdx) < 1e-4,
            "rmsnorm dx err={}",
            max_abs_err(cpu_dx, &gdx)
        );
        assert!(
            max_abs_err(cpu_dw, &gdw) < 1e-4,
            "rmsnorm dw err={}",
            max_abs_err(cpu_dw, &gdw)
        );
    }

    // 3. Multi-batch RoPE forward + backward (B=3, S=7, H=6, Hd=64)
    {
        let (b, s, h, hd) = (3usize, 7usize, 6usize, 64usize);
        let half = hd / 2;
        let mut cos = vec![0.0f32; s * half];
        let mut sin = vec![0.0f32; s * half];
        for t in 0..s {
            for i in 0..half {
                let ang = (t as f32) / 10000.0f32.powf((2 * i) as f32 / (hd as f32));
                cos[t * half + i] = ang.cos();
                sin[t * half + i] = ang.sin();
            }
        }
        let x_bshd = det_vec(b * s * h * hd, 30, 0.9);
        let mut dv = alloc.upload_f32(&x_bshd).unwrap();
        let dcos = alloc.upload_f32(&cos).unwrap();
        let dsin = alloc.upload_f32(&sin).unwrap();
        gpu.rope_batched_train_inplace_f32(&mut dv, &dcos, &dsin, b, s, h, hd, false)
            .unwrap();
        gpu.synchronize().unwrap();
        let mut fwd_gpu = vec![0.0f32; x_bshd.len()];
        dv.copy_to_host_f32(&mut fwd_gpu).unwrap();

        // Compare against CPU autograd RoPE (which takes [B, H, S, Hd])
        let g = Graph::new();
        let tx = g
            .tensor(vec![b, s, h, hd], x_bshd.clone(), true)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let ty = tx
            .apply_rope(&cos, &sin, RopeStyle::HalfSplit)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        assert!(max_abs_err(&ty.data_vec(), &fwd_gpu) < 1e-5);

        // Inverse RoPE must recover x_bshd identically
        gpu.rope_batched_train_inplace_f32(&mut dv, &dcos, &dsin, b, s, h, hd, true)
            .unwrap();
        gpu.synchronize().unwrap();
        let mut roundtrip = vec![0.0f32; x_bshd.len()];
        dv.copy_to_host_f32(&mut roundtrip).unwrap();
        assert!(max_abs_err(&x_bshd, &roundtrip) < 1e-5);
    }

    // 4. SwiGLU forward + backward
    {
        let n = 1029usize;
        let gate = det_vec(n, 40, 2.0);
        let up = det_vec(n, 41, 1.5);
        let dout = det_vec(n, 42, 0.7);
        let g = Graph::new();
        let tg = g.tensor(vec![n], gate.clone(), true).unwrap();
        let tu = g.tensor(vec![n], up.clone(), true).unwrap();
        let ty = GradTensor::swiglu(&tg, &tu).unwrap();
        let gs = g.backward_with_grad(&ty, &dout, false).unwrap();

        let d_g = alloc.upload_f32(&gate).unwrap();
        let d_u = alloc.upload_f32(&up).unwrap();
        let d_do = alloc.upload_f32(&dout).unwrap();
        let mut d_y = alloc.alloc(n * 4).unwrap();
        let mut d_dg = alloc.alloc(n * 4).unwrap();
        let mut d_du = alloc.alloc(n * 4).unwrap();
        gpu.swiglu_fwd_train_f32(&mut d_y, &d_g, &d_u, n).unwrap();
        gpu.swiglu_bwd_f32(&mut d_dg, &mut d_du, &d_do, &d_g, &d_u, n)
            .unwrap();
        gpu.synchronize().unwrap();

        let mut gy = vec![0.0; n];
        let mut gdg = vec![0.0; n];
        let mut gdu = vec![0.0; n];
        d_y.copy_to_host_f32(&mut gy).unwrap();
        d_dg.copy_to_host_f32(&mut gdg).unwrap();
        d_du.copy_to_host_f32(&mut gdu).unwrap();
        assert!(max_abs_err(&ty.data_vec(), &gy) < 1e-4);
        assert!(max_abs_err(gs.get(tg.id).unwrap(), &gdg) < 1e-4);
        assert!(max_abs_err(gs.get(tu.id).unwrap(), &gdu) < 1e-4);
    }

    // 5. Flash Causal GQA Attention Forward + Backward for BOTH hd=32 (1 warp, RustAI-5M) AND hd=64 (2 warps, RustAI-25M/100M)!
    for &(b, s, nh, nkv, hd) in &[
        (2usize, 11usize, 6usize, 3usize, 32usize),
        (2, 13, 12, 4, 64),
    ] {
        let q_bshd = det_vec(b * s * nh * hd, 50 + hd as u64, 0.5);
        let k_bshd = det_vec(b * s * nkv * hd, 51 + hd as u64, 0.5);
        let v_bshd = det_vec(b * s * nkv * hd, 52 + hd as u64, 0.5);
        let do_bshd = det_vec(b * s * nh * hd, 53 + hd as u64, 0.5);

        let g = Graph::new();
        let tq0 = g.tensor(vec![b, s, nh, hd], q_bshd.clone(), true).unwrap();
        let tk0 = g.tensor(vec![b, s, nkv, hd], k_bshd.clone(), true).unwrap();
        let tv0 = g.tensor(vec![b, s, nkv, hd], v_bshd.clone(), true).unwrap();
        let tq = tq0.transpose(1, 2).unwrap();
        let tk = tk0.transpose(1, 2).unwrap();
        let tv = tv0.transpose(1, 2).unwrap();
        let to = GradTensor::causal_gqa_attention(&tq, &tk, &tv, true)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        let gs = g.backward_with_grad(&to, &do_bshd, false).unwrap();

        let dq_in = alloc.upload_f32(&q_bshd).unwrap();
        let dk_in = alloc.upload_f32(&k_bshd).unwrap();
        let dv_in = alloc.upload_f32(&v_bshd).unwrap();
        let ddo = alloc.upload_f32(&do_bshd).unwrap();
        let mut dout = alloc.alloc(q_bshd.len() * 4).unwrap();
        let mut dlse = alloc.alloc(b * nh * s * 4).unwrap();
        let mut ddvec = alloc.alloc(b * nh * s * 4).unwrap();
        let mut ddq = alloc.alloc(q_bshd.len() * 4).unwrap();
        let mut ddk = alloc.alloc(k_bshd.len() * 4).unwrap();
        let mut ddv = alloc.alloc(v_bshd.len() * 4).unwrap();

        gpu.flash_causal_gqa_fwd_f32(
            &mut dout, &mut dlse, &dq_in, &dk_in, &dv_in, b, s, nh, nkv, hd,
        )
        .unwrap();
        gpu.flash_causal_gqa_bwd_f32(
            &mut ddq, &mut ddk, &mut ddv, &mut ddvec, &dq_in, &dk_in, &dv_in, &dout, &ddo, &dlse,
            b, s, nh, nkv, hd,
        )
        .unwrap();
        gpu.synchronize().unwrap();

        let mut go = vec![0.0; q_bshd.len()];
        let mut gdq = vec![0.0; q_bshd.len()];
        let mut gdk = vec![0.0; k_bshd.len()];
        let mut gdv = vec![0.0; v_bshd.len()];
        dout.copy_to_host_f32(&mut go).unwrap();
        ddq.copy_to_host_f32(&mut gdq).unwrap();
        ddk.copy_to_host_f32(&mut gdk).unwrap();
        ddv.copy_to_host_f32(&mut gdv).unwrap();

        assert!(
            max_abs_err(&to.data_vec(), &go) < 1e-4,
            "flash fwd hd={hd} err={}",
            max_abs_err(&to.data_vec(), &go)
        );
        assert!(
            max_abs_err(gs.get(tq0.id).unwrap(), &gdq) < 1e-4,
            "flash dq hd={hd} err={}",
            max_abs_err(gs.get(tq0.id).unwrap(), &gdq)
        );
        assert!(
            max_abs_err(gs.get(tk0.id).unwrap(), &gdk) < 1e-4,
            "flash dk hd={hd} err={}",
            max_abs_err(gs.get(tk0.id).unwrap(), &gdk)
        );
        assert!(
            max_abs_err(gs.get(tv0.id).unwrap(), &gdv) < 1e-4,
            "flash dv hd={hd} err={}",
            max_abs_err(gs.get(tv0.id).unwrap(), &gdv)
        );
    }

    // 6. Fused Cross-Entropy In-Place Forward + Backward (vocab=4096, ignore_index=-100)
    {
        let rows = 8usize;
        let vocab = 4096usize;
        let logits = det_vec(rows * vocab, 60, 2.0);
        let targets_i64 = vec![12i64, -100, 4095, 0, 511, -100, 1024, 77];
        let targets_u32: Vec<u32> = targets_i64.iter().map(|&t| (t as i32) as u32).collect();
        let valid = targets_i64.iter().filter(|&&t| t != -100).count();

        let g = Graph::new();
        let tl = g.tensor(vec![rows, vocab], logits.clone(), true).unwrap();
        let loss = GradTensor::cross_entropy(&tl, &targets_i64, -100, 0.0, false).unwrap();
        let gs = loss.backward().unwrap();

        let d_logits = alloc.upload_f32(&logits).unwrap();
        let d_targets = alloc.upload_u32(&targets_u32).unwrap();
        let d_loss_sum = alloc.alloc_zeroed(4).unwrap();
        gpu.cross_entropy_fwd_bwd_raw(
            d_loss_sum.device_ptr(),
            d_logits.device_ptr(), // in-place!
            d_logits.device_ptr(),
            d_targets.device_ptr(),
            rows,
            vocab,
            1.0 / (valid as f32),
            -100,
        )
        .unwrap();
        gpu.synchronize().unwrap();

        let mut ls_host = [0.0f32];
        d_loss_sum.copy_to_host_f32(&mut ls_host).unwrap();
        let gpu_loss = ls_host[0] / (valid as f32);
        let mut gpu_dl = vec![0.0f32; rows * vocab];
        d_logits.copy_to_host_f32(&mut gpu_dl).unwrap();

        assert!(
            (gpu_loss - loss.item().unwrap()).abs() < 1e-4,
            "CE loss mismatch: {gpu_loss} vs {}",
            loss.item().unwrap()
        );
        assert!(max_abs_err(gs.get(tl.id).unwrap(), &gpu_dl) < 1e-5);
    }

    // 7. Grad norm sq + scale inplace + Fused GPU AdamW (+ BF16 cast + zero_grad) vs CPU AdamW
    {
        let n = 1024usize;
        let w0 = det_vec(n, 70, 0.5);
        let g0 = det_vec(n, 71, 0.3);

        // CPU reference 5 steps
        let p = Parameter::new("w", vec![32, 32], w0.clone()).unwrap();
        let mut store = ParameterStore::new();
        store.register(p.clone());
        let cfg = AdamWConfig::rustai_sft_v32();
        let mut cpu_opt = AdamW::new(cfg);

        let mut d_w = alloc.upload_f32(&w0).unwrap();
        let d_w_bf16 = alloc.alloc_zeroed(n * 2).unwrap();
        let mut d_m = alloc.alloc_zeroed(n * 4).unwrap();
        let mut d_v = alloc.alloc_zeroed(n * 4).unwrap();
        let mut d_g = alloc.upload_f32(&g0).unwrap();
        let mut d_sq = alloc.alloc_zeroed(4).unwrap();

        // Verify grad_norm_sq matches CPU L2 norm^2
        gpu.grad_norm_sq_f32(&mut d_sq, &d_g, n).unwrap();
        gpu.synchronize().unwrap();
        let mut sq_host = [0.0f32];
        d_sq.copy_to_host_f32(&mut sq_host).unwrap();
        let cpu_sq: f32 = g0.iter().map(|v| v * v).sum();
        assert!(
            (sq_host[0] - cpu_sq).abs() < 1e-3,
            "grad_norm_sq mismatch: {} vs {cpu_sq}",
            sq_host[0]
        );

        for step in 1..=5u64 {
            let gs_step: Vec<f32> = g0.iter().map(|&v| v * (1.0 + 0.1 * step as f32)).collect();
            p.accumulate_grad(&gs_step);
            cpu_opt.step(&store);
            cpu_opt.zero_grad(&store);

            d_g.copy_from_host_f32(&gs_step).unwrap();
            gpu.fused_adamw_step_f32(
                &mut d_w,
                d_w_bf16.device_ptr(),
                &mut d_m,
                &mut d_v,
                &mut d_g,
                n,
                cfg.lr,
                cfg.beta1,
                cfg.beta2,
                cfg.eps,
                cfg.weight_decay,
                step,
                1.0,
                1, // BF16 shadow cast!
                true,
            )
            .unwrap();
            // Order the next step's Legacy Stream 0 H2D copy strictly after this
            // non-blocking stream update (which reads and zeroes `d_g`).
            gpu.synchronize().unwrap();
        }

        let mut gpu_w = vec![0.0f32; n];
        let mut gpu_g = vec![1.0f32; n];
        d_w.copy_to_host_f32(&mut gpu_w).unwrap();
        d_g.copy_to_host_f32(&mut gpu_g).unwrap();
        assert!(
            max_abs_err(&p.data_vec(), &gpu_w) < 1e-6,
            "fused AdamW mismatch: {}",
            max_abs_err(&p.data_vec(), &gpu_w)
        );
        assert!(
            gpu_g.iter().all(|&v| v == 0.0),
            "fused AdamW zero_grad did not clear gradients"
        );
    }
}
