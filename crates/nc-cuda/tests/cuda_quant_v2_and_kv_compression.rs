//! Phase IV Step 6 (`v0.18.0`): CUDA PTX verification for NC Quant v2 (`Q6_0`/`Q5_0`/`Q3_0`/`Q2_0`)
//! native GPU GEMV kernels AND 5-dtype Compressed 4-Warp Flash-Decoding GPU KV-Cache (`F32`/`F16`/`BF16`/`Q8`/`Q4`).

use nc_core::DType;
use nc_cuda::{CudaBackend, discover_cuda_devices, kv_token_stride_bytes};
use nc_quant::{
    dot_q2_0_f32_scalar, dot_q3_0_f32_scalar, dot_q5_0_f32_scalar, dot_q6_0_f32_scalar,
    quantize_q2_0, quantize_q3_0, quantize_q5_0, quantize_q6_0,
};

#[test]
fn cuda_quant_v2_gemv_q6_q5_q3_q2_exact_parity() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        eprintln!("Skipping CUDA Quant v2 test (no GPU)");
        return;
    }
    let gpu = CudaBackend::new(0, None).unwrap();
    let alloc = gpu.allocator();

    let rows = 37usize; // odd rows not multiple of 4!
    let cols = 256usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.7 + ((i as f32) * 0.017).cos() * 0.2)
        .collect();
    let x_f32: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).cos()).collect();
    let d_x = alloc.upload_f32(&x_f32).unwrap();
    let mut d_y = alloc.alloc_zeroed(rows * 4).unwrap();

    type DotFn = fn(&[u8], &[f32]) -> f32;
    let cases: [(DType, Vec<u8>, DotFn); 4] = [
        (
            DType::Q6_0,
            quantize_q6_0(&w_f32).unwrap(),
            dot_q6_0_f32_scalar,
        ),
        (
            DType::Q5_0,
            quantize_q5_0(&w_f32).unwrap(),
            dot_q5_0_f32_scalar,
        ),
        (
            DType::Q3_0,
            quantize_q3_0(&w_f32).unwrap(),
            dot_q3_0_f32_scalar,
        ),
        (
            DType::Q2_0,
            quantize_q2_0(&w_f32).unwrap(),
            dot_q2_0_f32_scalar,
        ),
    ];
    for (dt, bytes, cpu_dot) in cases {
        assert!(CudaBackend::has_native_gemv_kernel(dt));
        let d_w = alloc.upload_bytes(&bytes).unwrap();
        gpu.gemv_weight(&mut d_y, &d_w, dt, &d_x, rows, cols)
            .unwrap();
        gpu.synchronize().unwrap();
        let mut y_gpu = vec![0.0f32; rows];
        d_y.copy_to_host_f32(&mut y_gpu).unwrap();

        let row_bytes = (cols / dt.block_size()) * dt.block_bytes();
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let y_cpu = cpu_dot(&bytes[r * row_bytes..(r + 1) * row_bytes], &x_f32);
            max_err = max_err.max((y_gpu[r] - y_cpu).abs());
        }
        assert!(
            max_err < 1e-4,
            "GPU vs CPU GEMV mismatch for {dt}: max_err={max_err:.3e}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_causal_gqa_ref(
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    pos: usize,
    t_start: usize,
    n_heads: usize,
    n_kv_heads: usize,
    hd: usize,
) -> Vec<f32> {
    let groups = n_heads / n_kv_heads;
    let kv_dim = n_kv_heads * hd;
    let inv = 1.0f32 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; n_heads * hd];
    for h in 0..n_heads {
        let kvh = h / groups;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = Vec::with_capacity(pos + 1 - t_start);
        let mut mx = f32::NEG_INFINITY;
        for t in t_start..=pos {
            let kh = &k_all[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
            let s: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * inv;
            mx = mx.max(s);
            scores.push(s);
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let oh = &mut out[h * hd..(h + 1) * hd];
        for (idx, &p) in scores.iter().enumerate() {
            let t = t_start + idx;
            let vh = &v_all[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
            let w = p / sum;
            for d in 0..hd {
                oh[d] += w * vh[d];
            }
        }
    }
    out
}

#[test]
fn cuda_compressed_kv_cache_4warp_decode_and_prefill_parity() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        eprintln!("Skipping CUDA KV compression test (no GPU)");
        return;
    }
    let gpu = CudaBackend::new(0, None).unwrap();
    let alloc = gpu.allocator();

    for hd in [64usize, 128] {
        let n_heads = 12usize;
        let n_kv_heads = 4usize;
        let kv_dim = n_kv_heads * hd;
        let seq = 137usize; // odd length -> uneven 4-warp split!
        let max_seq = 256usize;

        let k_seq: Vec<f32> = (0..seq * kv_dim)
            .map(|i| ((i as f32) * 0.073).sin() * 0.9)
            .collect();
        let v_seq: Vec<f32> = (0..seq * kv_dim)
            .map(|i| ((i as f32) * 0.059).cos() * 0.8)
            .collect();
        let q_last: Vec<f32> = (0..n_heads * hd)
            .map(|i| ((i as f32) * 0.131).sin() * 0.7)
            .collect();

        let ref_full =
            cpu_causal_gqa_ref(&q_last, &k_seq, &v_seq, seq - 1, 0, n_heads, n_kv_heads, hd);
        let ref_win = cpu_causal_gqa_ref(
            &q_last,
            &k_seq,
            &v_seq,
            seq - 1,
            seq - 32,
            n_heads,
            n_kv_heads,
            hd,
        );

        let d_k_src = alloc.upload_f32(&k_seq).unwrap();
        let d_v_src = alloc.upload_f32(&v_seq).unwrap();
        let d_q = alloc.upload_f32(&q_last).unwrap();
        let mut d_out = alloc.alloc_zeroed(n_heads * hd * 4).unwrap();

        let stride_f32 = kv_token_stride_bytes(DType::F32, n_kv_heads, hd);
        for (dt, tol) in [
            (DType::F32, 2e-4f32),
            (DType::F16, 2e-3),
            (DType::BF16, 1.5e-2),
            (DType::Q8_0, 1.5e-2),
            (DType::Q4_0, 0.15),
        ] {
            let stride = kv_token_stride_bytes(dt, n_kv_heads, hd);
            if dt != DType::F32 {
                assert!(
                    stride < stride_f32,
                    "{dt} stride {stride} should be < F32 {stride_f32}"
                );
            }
            let mut kc = alloc.alloc_zeroed(max_seq * stride).unwrap();
            let mut vc = alloc.alloc_zeroed(max_seq * stride).unwrap();

            // Write 0..seq-1 via batched write, then write last token via indirect write!
            gpu.kv_write_batch_typed(
                &mut kc,
                &mut vc,
                &d_k_src,
                &d_v_src,
                0,
                seq - 1,
                n_kv_heads,
                hd,
                dt,
            )
            .unwrap();

            let d_k_last = alloc.upload_f32(&k_seq[(seq - 1) * kv_dim..]).unwrap();
            let d_v_last = alloc.upload_f32(&v_seq[(seq - 1) * kv_dim..]).unwrap();
            let d_meta = alloc
                .upload_u32(&[0u32, (seq - 1) as u32, 0u32, 0u32])
                .unwrap();
            gpu.kv_write_indirect_typed(
                &mut kc, &mut vc, &d_k_last, &d_v_last, &d_meta, n_kv_heads, hd, dt,
            )
            .unwrap();

            // 1. Decode 4-warp Flash-Decoding full context
            gpu.gqa_decode_attention_warp_typed(
                &mut d_out, &d_q, &kc, &vc, &d_meta, n_heads, n_kv_heads, hd, dt,
            )
            .unwrap();
            gpu.synchronize().unwrap();
            let mut o_gpu = vec![0.0f32; n_heads * hd];
            d_out.copy_to_host_f32(&mut o_gpu).unwrap();
            let max_e = o_gpu
                .iter()
                .zip(&ref_full)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_e < tol,
                "hd={hd} {dt} decode max_err={max_e:.4e} (tol={tol})"
            );

            // 2. Decode 4-warp with sliding window (t_start = seq - 32)
            let d_meta_win = alloc
                .upload_u32(&[0u32, (seq - 1) as u32, (seq - 32) as u32, 0u32])
                .unwrap();
            gpu.gqa_decode_attention_warp_typed(
                &mut d_out,
                &d_q,
                &kc,
                &vc,
                &d_meta_win,
                n_heads,
                n_kv_heads,
                hd,
                dt,
            )
            .unwrap();
            gpu.synchronize().unwrap();
            d_out.copy_to_host_f32(&mut o_gpu).unwrap();
            let max_ew = o_gpu
                .iter()
                .zip(&ref_win)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_ew < tol,
                "hd={hd} {dt} sliding-win max_err={max_ew:.4e} (tol={tol})"
            );

            // 3. Prefill typed attention on last token matches decode exactly!
            gpu.prefill_gqa_attention_typed(
                &mut d_out,
                &d_q,
                &kc,
                &vc,
                seq - 1,
                1,
                None,
                n_heads,
                n_kv_heads,
                hd,
                dt,
            )
            .unwrap();
            gpu.synchronize().unwrap();
            let mut o_pf = vec![0.0f32; n_heads * hd];
            d_out.copy_to_host_f32(&mut o_pf).unwrap();
            let max_ep = o_pf
                .iter()
                .zip(&ref_full)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_ep < tol,
                "hd={hd} {dt} prefill max_err={max_ep:.4e} (tol={tol})"
            );
        }
    }
}
