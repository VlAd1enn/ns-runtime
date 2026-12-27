//! Hardware verification & CPU differential parity tests for `ns-cuda` Stages A, B, C, and D.

use ns_core::{BackendKind, DType, DeviceError, ModelConfig, RopeStyle};
use ns_cuda::{CudaBackend, CudaExecutionPlan, CudaProfiler, ExecutionMode, discover_cuda_devices};
use ns_quant::{
    GGUF_Q4_0_BYTES, GGUF_Q4_K_BYTES, GGUF_Q5_0_BYTES, GGUF_Q6_K_BYTES, GGUF_Q8_0_BYTES,
    dequantize_row_to_f32, quantize_bf16, quantize_f16, quantize_q4_0, quantize_q8_0,
};

fn try_cuda() -> Option<CudaBackend> {
    match CudaBackend::new(0, None) {
        Ok(b) => Some(b),
        Err(DeviceError::Unavailable(msg)) => {
            eprintln!("SKIPPING CUDA hardware test (no GPU driver): {msg}");
            None
        }
        Err(e) => panic!("unexpected CUDA init failure: {e}"),
    }
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn cuda_discovery_context_pool_oom_and_profiler() {
    let Ok(devs) = discover_cuda_devices() else {
        return;
    };
    assert!(!devs.is_empty());
    let d0 = &devs[0];
    println!(
        "CUDA GPU[0]: {} | {} | {} SMs | {:.2} GiB VRAM | Driver {}",
        d0.name,
        d0.sm_target(),
        d0.multiprocessor_count,
        d0.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        d0.driver_version_string(),
    );

    // Budget enforcement / OOM test (1 MiB budget rejects 4 MiB allocation)
    let limited = CudaBackend::new(0, Some(1024 * 1024)).unwrap();
    let oom = limited.allocator().alloc(4 * 1024 * 1024);
    assert!(matches!(oom, Err(DeviceError::OutOfMemory { .. })));

    // Pool reuse test
    let b1 = limited.pool().acquire(4096).unwrap();
    let ptr1 = b1.device_ptr();
    limited.pool().release(b1);
    let b2 = limited.pool().acquire(4096).unwrap();
    assert_eq!(b2.device_ptr(), ptr1);
    drop(b2);
    limited.pool().clear();
    assert_eq!(limited.memory_stats().allocated_bytes, 0);

    // Profiler test
    let mut prof = CudaProfiler::new(limited.context().clone(), true);
    let a = limited.allocator().upload_f32(&[1.0f32; 256]).unwrap();
    let mut dst = limited.allocator().alloc_zeroed(256 * 4).unwrap();
    let ev = prof.begin(limited.stream()).unwrap();
    limited.copy_f32(&mut dst, &a, 256).unwrap();
    prof.end("copy_f32", ev, limited.stream()).unwrap();
    prof.flush().unwrap();
    assert_eq!(prof.stats().get("copy_f32").unwrap().calls, 1);
}

#[test]
fn softmax_masked_nonfinite_and_prefix_parity() {
    let Some(gpu) = try_cuda() else { return };
    // Two full CTA strides and one tail element. Guard the unused suffix.
    let n = 513;
    let run = |mut row: Vec<f32>| {
        assert_eq!(row.len(), n);
        row.push(17.0);
        let mut buf = gpu.allocator().upload_f32(&row).unwrap();
        gpu.softmax_inplace_f32(&mut buf, n).unwrap();
        gpu.synchronize().unwrap();
        buf.copy_to_host_f32(&mut row).unwrap();
        assert_eq!(row.pop(), Some(17.0));
        row
    };

    let masked = vec![f32::NEG_INFINITY; n];
    assert!(run(masked.clone()).iter().all(|&x| x == 0.0));
    let mut row = masked.clone();
    row[n - 1] = -1000.0;
    let out = run(row);
    assert_eq!(out[n - 1], 1.0);
    assert!(out[..n - 1].iter().all(|&x| x == 0.0));

    let mut row = masked.clone();
    row[31] = 2.0;
    row[n - 1] = f32::INFINITY;
    assert!(
        run(row.clone())
            .iter()
            .all(|&x| (x - 1.0 / n as f32).abs() < 1e-8)
    );
    row[256] = f32::NAN;
    assert!(run(row).iter().all(|x| x.is_nan()));
    let mut row = masked;
    row[n - 1] = f32::NAN;
    assert!(run(row).iter().all(|x| x.is_nan()));

    let mut short = gpu.allocator().upload_f32(&[42.0]).unwrap();
    gpu.softmax_inplace_f32(&mut short, 0).unwrap();
    assert!(gpu.softmax_inplace_f32(&mut short, 2).is_err());
    assert!(gpu.softmax_inplace_f32(&mut short, usize::MAX).is_err());
    gpu.synchronize().unwrap();
    let mut host = [0.0];
    short.copy_to_host_f32(&mut host).unwrap();
    assert_eq!(host, [42.0]);
}

#[test]
fn stage_a_elementwise_rmsnorm_softmax_silu_embedding_rope_parity() {
    let Some(gpu) = try_cuda() else {
        return;
    };
    let n = 384usize;
    let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 1.5).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 1.2).collect();
    let w: Vec<f32> = (0..n)
        .map(|i| 0.8 + ((i as f32) * 0.05).sin() * 0.2)
        .collect();

    let d_a = gpu.allocator().upload_f32(&a).unwrap();
    let d_b = gpu.allocator().upload_f32(&b).unwrap();
    let d_w = gpu.allocator().upload_f32(&w).unwrap();
    let mut d_out = gpu.allocator().alloc(n * 4).unwrap();
    let mut host = vec![0.0f32; n];

    // Add
    gpu.add_f32(&mut d_out, &d_a, &d_b, n).unwrap();
    gpu.synchronize().unwrap();
    d_out.copy_to_host_f32(&mut host).unwrap();
    let ref_add: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    assert!(max_abs_err(&host, &ref_add) < 1e-6);

    // Mul
    gpu.mul_f32(&mut d_out, &d_a, &d_b, n).unwrap();
    gpu.synchronize().unwrap();
    d_out.copy_to_host_f32(&mut host).unwrap();
    let ref_mul: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
    assert!(max_abs_err(&host, &ref_mul) < 1e-6);

    // Scale
    gpu.scale_f32(&mut d_out, &d_a, 2.75, n).unwrap();
    gpu.synchronize().unwrap();
    d_out.copy_to_host_f32(&mut host).unwrap();
    let ref_sc: Vec<f32> = a.iter().map(|x| x * 2.75).collect();
    assert!(max_abs_err(&host, &ref_sc) < 1e-6);

    // SiLU * up
    let mut d_gate = gpu.allocator().upload_f32(&a).unwrap();
    gpu.silu_mul_inplace_f32(&mut d_gate, &d_b, n).unwrap();
    gpu.synchronize().unwrap();
    d_gate.copy_to_host_f32(&mut host).unwrap();
    let ref_silu: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let err_silu = max_abs_err(&host, &ref_silu);
    assert!(
        err_silu < 1e-5,
        "silu_mul err={err_silu} host[0..4]={:?} ref[0..4]={:?} a[0..4]={:?} b[0..4]={:?}",
        &host[..4],
        &ref_silu[..4],
        &a[..4],
        &b[..4]
    );

    // RMSNorm
    let eps = 1e-6f32;
    gpu.rmsnorm_f32(&mut d_out, &d_a, &d_w, n, eps).unwrap();
    gpu.synchronize().unwrap();
    d_out.copy_to_host_f32(&mut host).unwrap();
    let ss: f32 = a.iter().map(|v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    let ref_rms: Vec<f32> = a.iter().zip(&w).map(|(&x, &wi)| x * inv * wi).collect();
    let err_rms = max_abs_err(&host, &ref_rms);
    assert!(err_rms < 1e-5, "rmsnorm err={err_rms}");

    // Softmax
    let mut d_sm = gpu.allocator().upload_f32(&a).unwrap();
    gpu.softmax_inplace_f32(&mut d_sm, n).unwrap();
    gpu.synchronize().unwrap();
    d_sm.copy_to_host_f32(&mut host).unwrap();
    let max_v = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = a.iter().map(|&v| (v - max_v).exp()).collect();
    let sum_e: f32 = exps.iter().sum();
    let ref_sm: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
    let err_sm = max_abs_err(&host, &ref_sm);
    assert!(err_sm < 1e-6, "softmax err={err_sm}");

    // Embedding F32 / F16 / BF16
    let d_bf16 = gpu.allocator().upload_bytes(&quantize_bf16(&a)).unwrap();
    let mut d_emb = gpu.allocator().alloc(64 * 4).unwrap();
    gpu.embedding_lookup(&mut d_emb, &d_bf16, DType::BF16, 3, 64)
        .unwrap();
    gpu.synchronize().unwrap();
    let mut emb_out = vec![0.0f32; 64];
    d_emb.copy_to_host_f32(&mut emb_out).unwrap();
    for i in 0..64 {
        assert!((emb_out[i] - a[3 * 64 + i]).abs() < 2e-2);
    }

    // HalfSplit & Interleaved RoPE
    let hd = 64usize;
    let n_heads = 4usize;
    let cos: Vec<f32> = (0..hd / 2).map(|i| ((i as f32) * 0.2).cos()).collect();
    let sin: Vec<f32> = (0..hd / 2).map(|i| ((i as f32) * 0.2).sin()).collect();
    let d_cos = gpu.allocator().upload_f32(&cos).unwrap();
    let d_sin = gpu.allocator().upload_f32(&sin).unwrap();

    let q_in = a[..n_heads * hd].to_vec();
    let mut d_q = gpu.allocator().upload_f32(&q_in).unwrap();
    gpu.apply_rope_inplace(
        &mut d_q,
        d_cos.device_ptr(),
        d_sin.device_ptr(),
        n_heads,
        hd,
        RopeStyle::HalfSplit,
    )
    .unwrap();
    gpu.synchronize().unwrap();
    let mut q_gpu = vec![0.0f32; n_heads * hd];
    d_q.copy_to_host_f32(&mut q_gpu).unwrap();
    let mut q_ref = q_in.clone();
    for h in 0..n_heads {
        let base = h * hd;
        for i in 0..hd / 2 {
            let x0 = q_ref[base + i];
            let x1 = q_ref[base + i + hd / 2];
            q_ref[base + i] = x0 * cos[i] - x1 * sin[i];
            q_ref[base + i + hd / 2] = x1 * cos[i] + x0 * sin[i];
        }
    }
    assert!(max_abs_err(&q_gpu, &q_ref) < 1e-5);

    // Interleaved RoPE
    let mut d_qi = gpu.allocator().upload_f32(&q_in).unwrap();
    gpu.apply_rope_inplace(
        &mut d_qi,
        d_cos.device_ptr(),
        d_sin.device_ptr(),
        n_heads,
        hd,
        RopeStyle::Interleaved,
    )
    .unwrap();
    gpu.synchronize().unwrap();
    d_qi.copy_to_host_f32(&mut q_gpu).unwrap();
    let mut qi_ref = q_in;
    for h in 0..n_heads {
        let base = h * hd;
        for i in 0..hd / 2 {
            let x0 = qi_ref[base + 2 * i];
            let x1 = qi_ref[base + 2 * i + 1];
            qi_ref[base + 2 * i] = x0 * cos[i] - x1 * sin[i];
            qi_ref[base + 2 * i + 1] = x1 * cos[i] + x0 * sin[i];
        }
    }
    assert!(max_abs_err(&q_gpu, &qi_ref) < 1e-5);
}

#[test]
fn stage_b_c_d_gemv_gemm_attention_and_all_quantized_gpu_kernels_parity() {
    let Some(gpu) = try_cuda() else {
        return;
    };

    let rows = 37usize;
    let cols = 512usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17 + 3) % 97) as f32 / 48.5 - 1.0) * 0.4)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).sin()).collect();
    let d_x = gpu.allocator().upload_f32(&x).unwrap();
    let mut d_out = gpu.allocator().alloc(rows * 4).unwrap();
    let mut gpu_out = vec![0.0f32; rows];

    // 1. FP32 GEMV
    let ref_f32: Vec<f32> = (0..rows)
        .map(|r| {
            w_f32[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let d_wf32 = gpu.allocator().upload_f32(&w_f32).unwrap();
    gpu.gemv_weight(&mut d_out, &d_wf32, DType::F32, &d_x, rows, cols)
        .unwrap();
    gpu.synchronize().unwrap();
    d_out.copy_to_host_f32(&mut gpu_out).unwrap();
    assert!(max_abs_err(&gpu_out, &ref_f32) < 1e-4, "FP32 GEMV mismatch");

    // 2. FP16, BF16, NS Q8_0, NS Q4_0 GEMV
    for (dtype, bytes, tol) in [
        (DType::F16, quantize_f16(&w_f32), 2e-2),
        (DType::BF16, quantize_bf16(&w_f32), 6e-2),
        (DType::Q8_0, quantize_q8_0(&w_f32).unwrap(), 5e-2),
        (DType::Q4_0, quantize_q4_0(&w_f32).unwrap(), 0.45),
    ] {
        let d_w = gpu.allocator().upload_bytes(&bytes).unwrap();
        gpu.gemv_weight(&mut d_out, &d_w, dtype, &d_x, rows, cols)
            .unwrap();
        gpu.synchronize().unwrap();
        d_out.copy_to_host_f32(&mut gpu_out).unwrap();
        let err = max_abs_err(&gpu_out, &ref_f32);
        assert!(
            err < tol,
            "{dtype} GPU GEMV vs FP32 err={err} (tol={tol}) gpu[0..4]={:?} ref[0..4]={:?}",
            &gpu_out[..4],
            &ref_f32[..4]
        );
    }

    // 3. GGUF native GPU kernels: Q8_0, Q4_0, Q5_0, Q4_K, Q6_K compared EXACTLY vs dequantize_row_to_f32!
    let make_gguf = |dtype: DType, blk_bytes: usize, blk_elems: usize, seed: u64| -> Vec<u8> {
        let n_blks = rows * (cols / blk_elems);
        let mut s = seed;
        let mut data = vec![0u8; n_blks * blk_bytes];
        for b in &mut data {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
        let f16_quarter = 0x3400u16.to_le_bytes(); // 0.25
        for bi in 0..n_blks {
            let off = bi * blk_bytes;
            match dtype {
                DType::GgufQ8_0 | DType::GgufQ4_0 | DType::GgufQ5_0 => {
                    data[off..off + 2].copy_from_slice(&f16_quarter);
                }
                DType::GgufQ4K => {
                    data[off..off + 2].copy_from_slice(&f16_quarter);
                    data[off + 2..off + 4].copy_from_slice(&0x3000u16.to_le_bytes());
                }
                DType::GgufQ6K => {
                    data[off + 208..off + 210].copy_from_slice(&f16_quarter);
                }
                _ => unreachable!(),
            }
        }
        data
    };

    for (dtype, blk_bytes, blk_elems, seed) in [
        (DType::GgufQ8_0, GGUF_Q8_0_BYTES, 32, 11),
        (DType::GgufQ4_0, GGUF_Q4_0_BYTES, 32, 22),
        (DType::GgufQ5_0, GGUF_Q5_0_BYTES, 32, 33),
        (DType::GgufQ4K, GGUF_Q4_K_BYTES, 256, 44),
        (DType::GgufQ6K, GGUF_Q6_K_BYTES, 256, 55),
    ] {
        let bytes = make_gguf(dtype, blk_bytes, blk_elems, seed);
        let d_w = gpu.allocator().upload_bytes(&bytes).unwrap();
        gpu.gemv_weight(&mut d_out, &d_w, dtype, &d_x, rows, cols)
            .unwrap();
        gpu.synchronize().unwrap();
        d_out.copy_to_host_f32(&mut gpu_out).unwrap();

        let row_bytes = (cols / blk_elems) * blk_bytes;
        let mut dq = vec![0.0f32; cols];
        for r in 0..rows {
            dequantize_row_to_f32(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes], &mut dq)
                .unwrap();
            let ref_v: f32 = dq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let l1: f32 = dq.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            let err = (gpu_out[r] - ref_v).abs();
            let tol = 1e-4 + 1e-5 * l1;
            assert!(
                err <= tol,
                "{dtype} GPU row {r}: gpu={} vs cpu_deq={} (err={err}, tol={tol})",
                gpu_out[r],
                ref_v
            );
        }
    }

    // 4. Batched FP32 GEMM
    let m = 5usize;
    let x_mat: Vec<f32> = (0..m * cols).map(|i| ((i as f32) * 0.09).cos()).collect();
    let d_xmat = gpu.allocator().upload_f32(&x_mat).unwrap();
    let mut d_gemm = gpu.allocator().alloc(m * rows * 4).unwrap();
    gpu.gemm_nt_f32(&mut d_gemm, &d_xmat, &d_wf32, m, rows, cols)
        .unwrap();
    gpu.synchronize().unwrap();
    let mut gemm_host = vec![0.0f32; m * rows];
    d_gemm.copy_to_host_f32(&mut gemm_host).unwrap();
    for t in 0..m {
        for r in 0..rows {
            let ref_v: f32 = x_mat[t * cols..(t + 1) * cols]
                .iter()
                .zip(&w_f32[r * cols..(r + 1) * cols])
                .map(|(a, b)| a * b)
                .sum();
            assert!((gemm_host[t * rows + r] - ref_v).abs() < 1e-4);
        }
    }

    // 5. Stage C: GPU KV-cache write + online Flash-style GQA decode attention!
    let n_heads = 12usize;
    let n_kv = 4usize;
    let hd = 64usize;
    let kv_dim = n_kv * hd;
    let seq = 17usize;
    let mut d_kc = gpu.allocator().alloc_zeroed(32 * kv_dim * 4).unwrap();
    let mut d_vc = gpu.allocator().alloc_zeroed(32 * kv_dim * 4).unwrap();
    let mut cpu_k = Vec::new();
    let mut cpu_v = Vec::new();
    for pos in 0..seq {
        let k_vec: Vec<f32> = (0..kv_dim)
            .map(|i| (((pos * 31 + i) as f32) * 0.07).sin())
            .collect();
        let v_vec: Vec<f32> = (0..kv_dim)
            .map(|i| (((pos * 19 + i) as f32) * 0.09).cos())
            .collect();
        let d_k = gpu.allocator().upload_f32(&k_vec).unwrap();
        let d_v = gpu.allocator().upload_f32(&v_vec).unwrap();
        gpu.kv_write_f32(&mut d_kc, &mut d_vc, &d_k, &d_v, pos, kv_dim)
            .unwrap();
        cpu_k.push(k_vec);
        cpu_v.push(v_vec);
    }
    let q_vec: Vec<f32> = (0..n_heads * hd)
        .map(|i| ((i as f32) * 0.17).sin())
        .collect();
    let d_q = gpu.allocator().upload_f32(&q_vec).unwrap();
    let mut d_attn = gpu.allocator().alloc(n_heads * hd * 4).unwrap();
    gpu.gqa_decode_attention_f32(
        &mut d_attn,
        &d_q,
        &d_kc,
        &d_vc,
        0,
        seq - 1,
        n_heads,
        n_kv,
        hd,
    )
    .unwrap();
    gpu.synchronize().unwrap();
    let mut attn_gpu = vec![0.0f32; n_heads * hd];
    d_attn.copy_to_host_f32(&mut attn_gpu).unwrap();

    // CPU exact GQA attention reference
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn_ref = vec![0.0f32; n_heads * hd];
    for h in 0..n_heads {
        let kvh = h / (n_heads / n_kv);
        let qh = &q_vec[h * hd..(h + 1) * hd];
        let mut scores: Vec<f32> = (0..seq)
            .map(|t| {
                let kh = &cpu_k[t][kvh * hd..(kvh + 1) * hd];
                qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for v in &mut scores {
            *v = (*v - m).exp();
            s += *v;
        }
        for (t, &p) in scores.iter().enumerate() {
            let p = p / s;
            let vh = &cpu_v[t][kvh * hd..(kvh + 1) * hd];
            for i in 0..hd {
                attn_ref[h * hd + i] += p * vh[i];
            }
        }
    }
    let attn_err = max_abs_err(&attn_gpu, &attn_ref);
    assert!(attn_err < 1e-5, "GPU GQA attention err={attn_err}");
}

#[test]
fn execution_plan_handles_full_gpu_hybrid_and_tiny_model_cpu_policy() {
    let cfg_100m = ModelConfig::default();
    let full = CudaExecutionPlan::plan(
        BackendKind::Auto,
        &cfg_100m,
        DType::F16,
        DType::F16,
        1024,
        6 * 1024 * 1024 * 1024,
        None,
        None,
    );
    assert_eq!(full.mode, ExecutionMode::FullGpu);
    assert_eq!(full.gpu_layers, cfg_100m.n_layers);

    // Constrained VRAM budget forces Hybrid partial offloading
    let hybrid = CudaExecutionPlan::plan(
        BackendKind::Cuda,
        &cfg_100m,
        DType::F32,
        DType::F32,
        1024,
        6 * 1024 * 1024 * 1024,
        None,
        Some(260 * 1024 * 1024),
    );
    assert!(matches!(hybrid.mode, ExecutionMode::Hybrid { .. }));
    assert!(hybrid.gpu_layers > 0 && hybrid.gpu_layers < cfg_100m.n_layers);

    // Tiny 5M model in Auto mode stays on CPU
    let tiny = ModelConfig {
        vocab_size: 4096,
        d_model: 256,
        n_layers: 6,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 640,
        ..ModelConfig::default()
    };
    let auto_tiny = CudaExecutionPlan::plan(
        BackendKind::Auto,
        &tiny,
        DType::F32,
        DType::F32,
        512,
        6 * 1024 * 1024 * 1024,
        None,
        None,
    );
    assert_eq!(auto_tiny.mode, ExecutionMode::CpuOnly);
}
