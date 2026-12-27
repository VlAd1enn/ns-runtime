//! Differential Parity Tests for `v0.16.0` Fusion v3, Multi-Tensor Optimizer,
//! Pinned Host Buffers, and Vectorized Decode GEMV (`ptx_fusion_v3.rs`).

use nc_core::DType;
use nc_cuda::{
    CudaBackend, ParamMetaGpu, PinnedHostBuffer, build_multi_tensor_chunks, discover_cuda_devices,
};

fn dl_f32(b: &nc_cuda::CudaBuffer) -> Vec<f32> {
    let mut v = vec![0.0f32; b.f32_len()];
    b.copy_to_host_f32(&mut v).unwrap();
    v
}

#[test]
fn fusion_v3_multi_tensor_adamw_norm_zero_pinned_and_vec_gemv_parity() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        return;
    }
    let gpu = CudaBackend::new(0, None).unwrap();
    let alloc = gpu.allocator();

    // 1. PinnedHostBuffer async DMA H2D round-trip
    let mut pinned = PinnedHostBuffer::new(gpu.context().clone(), 4096).unwrap();
    assert!(
        pinned.is_pinned(),
        "expected real cuMemHostAlloc pinned memory on RTX 3070M"
    );
    let src_u32: Vec<u32> = (0..256).map(|i| i * 3 + 7).collect();
    let nb = pinned.write_u32(&src_u32).unwrap();
    let mut d_u32 = alloc.alloc(nb).unwrap();
    d_u32
        .copy_from_pinned_async(&pinned, nb, gpu.stream())
        .unwrap();
    gpu.synchronize().unwrap();
    let mut back = vec![0u8; nb];
    d_u32.copy_to_host_bytes(&mut back).unwrap();
    for (i, &ch) in back.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(u32::from_le_bytes(ch), src_u32[i]);
    }

    // 2. Multi-tensor GradNorm + Multi-tensor AdamW vs per-tensor reference (3 tensors: decay + nodecay + >16k)
    let sizes = [19usize, 513, 20_000];
    let decays = [true, false, true];
    let mut w_mt = Vec::new();
    let mut wh_mt = Vec::new();
    let mut g_mt = Vec::new();
    let mut m_mt = Vec::new();
    let mut v_mt = Vec::new();

    let mut w_ref = Vec::new();
    let mut wh_ref = Vec::new();
    let mut g_ref = Vec::new();
    let mut m_ref = Vec::new();
    let mut v_ref = Vec::new();

    let mut metas = Vec::new();
    for (idx, (&n, &dec)) in sizes.iter().zip(decays.iter()).enumerate() {
        let w0: Vec<f32> = (0..n)
            .map(|i| ((i + idx * 7) as f32 * 0.01).sin() * 0.2)
            .collect();
        let g0: Vec<f32> = (0..n)
            .map(|i| ((i + idx * 13) as f32 * 0.03).cos() * 0.05)
            .collect();
        let dw = alloc.upload_f32(&w0).unwrap();
        let dwh = alloc.alloc_zeroed(n * 2).unwrap();
        let dg = alloc.upload_f32(&g0).unwrap();
        let dm = alloc.alloc_zeroed(n * 4).unwrap();
        let dv = alloc.alloc_zeroed(n * 4).unwrap();
        metas.push(ParamMetaGpu {
            w_f32: dw.device_ptr(),
            w_half: if dec { dwh.device_ptr() } else { 0 },
            g_f32: dg.device_ptr(),
            m_f32: dm.device_ptr(),
            v_f32: dv.device_ptr(),
            numel: n as u32,
            decay: u32::from(dec),
        });
        w_mt.push(dw);
        wh_mt.push(dwh);
        g_mt.push(dg);
        m_mt.push(dm);
        v_mt.push(dv);

        w_ref.push(alloc.upload_f32(&w0).unwrap());
        wh_ref.push(alloc.alloc_zeroed(n * 2).unwrap());
        g_ref.push(alloc.upload_f32(&g0).unwrap());
        m_ref.push(alloc.alloc_zeroed(n * 4).unwrap());
        v_ref.push(alloc.alloc_zeroed(n * 4).unwrap());
    }

    let chunks = build_multi_tensor_chunks(&metas);
    // SAFETY: `ParamMetaGpu` and `ChunkDescGpu` are `#[repr(C)]` plain old data.
    let meta_bytes = unsafe {
        std::slice::from_raw_parts(
            metas.as_ptr().cast::<u8>(),
            std::mem::size_of_val(metas.as_slice()),
        )
    };
    let chunk_bytes = unsafe {
        std::slice::from_raw_parts(
            chunks.as_ptr().cast::<u8>(),
            std::mem::size_of_val(chunks.as_slice()),
        )
    };
    let d_metas = alloc.upload_bytes(meta_bytes).unwrap();
    let d_chunks = alloc.upload_bytes(chunk_bytes).unwrap();

    // Compare multi-tensor grad norm sq vs per-tensor grad norm sq
    let mut sq_mt = alloc.alloc_zeroed(4).unwrap();
    let mut sq_ref = alloc.alloc_zeroed(4).unwrap();
    gpu.multi_tensor_grad_norm_sq_f32(&d_metas, &d_chunks, chunks.len(), &mut sq_mt)
        .unwrap();
    for (g, &n) in g_ref.iter().zip(sizes.iter()) {
        gpu.grad_norm_sq_f32(&mut sq_ref, g, n).unwrap();
    }
    gpu.synchronize().unwrap();
    let n_mt = dl_f32(&sq_mt)[0];
    let n_ref = dl_f32(&sq_ref)[0];
    assert!(
        (n_mt - n_ref).abs() < 1e-4,
        "multi-tensor grad norm sq mismatch: mt={n_mt} ref={n_ref}"
    );

    // Compare multi-tensor AdamW vs per-tensor AdamW (exact parity!)
    let lr = 1e-3f32;
    let b1 = 0.9f32;
    let b2 = 0.95f32;
    let eps = 1e-8f32;
    let dm = 1.0 - lr * 0.04;
    let bc1 = 1.0 - b1;
    let bc2 = 1.0 - b2;
    let ss = lr / bc1;
    let isbc2 = 1.0 / bc2.sqrt();
    gpu.multi_tensor_adamw_f32(
        &d_metas,
        &d_chunks,
        chunks.len(),
        dm,
        b1,
        1.0 - b1,
        b2,
        1.0 - b2,
        ss,
        isbc2,
        eps,
        1.0,
        1,
    )
    .unwrap();
    for i in 0..sizes.len() {
        gpu.fused_adamw_step_f32(
            &mut w_ref[i],
            if decays[i] { wh_ref[i].device_ptr() } else { 0 },
            &mut m_ref[i],
            &mut v_ref[i],
            &mut g_ref[i],
            sizes[i],
            f64::from(lr),
            f64::from(b1),
            f64::from(b2),
            f64::from(eps),
            if decays[i] { 0.04 } else { 0.0 },
            1,
            1.0,
            if decays[i] { 1 } else { 0 },
            true,
        )
        .unwrap();
    }
    gpu.synchronize().unwrap();
    for i in 0..sizes.len() {
        let a = dl_f32(&w_mt[i]);
        let b = dl_f32(&w_ref[i]);
        let err = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-7, "tensor {i} multi-tensor AdamW weight err={err}");
        // Verify gradient zeroed
        let gm = dl_f32(&g_mt[i]);
        assert!(gm.iter().all(|&x| x == 0.0), "tensor {i} grad not zeroed");
    }

    // 3. Vectorized Decode GEMV parity (F32 vec4, BF16 vec8, F16 vec8, NC Q8_0 vec4)
    let rows = 37usize;
    let cols = 768usize; // RustAI-100M exact d_model!
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17 + 5) % 97) as f32 / 97.0 - 0.5) * 0.5)
        .collect();
    let x_f32: Vec<f32> = (0..cols)
        .map(|i| (((i * 23 + 3) % 83) as f32 / 83.0 - 0.5) * 1.2)
        .collect();
    let mut y_cpu = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f32;
        for c in 0..cols {
            s += w_f32[r * cols + c] * x_f32[c];
        }
        y_cpu[r] = s;
    }

    let d_x = alloc.upload_f32(&x_f32).unwrap();
    let d_wf32 = alloc.upload_f32(&w_f32).unwrap();
    let mut d_y = alloc.alloc_zeroed(rows * 4).unwrap();

    gpu.gemv_weight(&mut d_y, &d_wf32, DType::F32, &d_x, rows, cols)
        .unwrap();
    gpu.synchronize().unwrap();
    let err_f32 = dl_f32(&d_y)
        .iter()
        .zip(&y_cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_f32 < 1e-4, "vec4 F32 GEMV err={err_f32}");

    let mut d_wbf16 = alloc.alloc(rows * cols * 2).unwrap();
    gpu.cast_f32_to_bf16(&mut d_wbf16, &d_wf32, rows * cols)
        .unwrap();
    gpu.gemv_weight(&mut d_y, &d_wbf16, DType::BF16, &d_x, rows, cols)
        .unwrap();
    gpu.synchronize().unwrap();
    let err_bf16 = dl_f32(&d_y)
        .iter()
        .zip(&y_cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_bf16 < 5e-2, "vec8 BF16 GEMV err={err_bf16}");

    let mut d_wf16 = alloc.alloc(rows * cols * 2).unwrap();
    gpu.cast_f32_to_f16(&mut d_wf16, &d_wf32, rows * cols)
        .unwrap();
    gpu.gemv_weight(&mut d_y, &d_wf16, DType::F16, &d_x, rows, cols)
        .unwrap();
    gpu.synchronize().unwrap();
    let err_f16 = dl_f32(&d_y)
        .iter()
        .zip(&y_cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_f16 < 5e-3, "vec8 F16 GEMV err={err_f16}");

    // NC Q8_0 vec4 parity
    let mut q8_bytes = Vec::with_capacity(rows * (cols / 32) * 36);
    for r in 0..rows {
        for blk in 0..(cols / 32) {
            let sl = &w_f32[r * cols + blk * 32..r * cols + (blk + 1) * 32];
            let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            q8_bytes.extend_from_slice(&sc.to_le_bytes());
            for &v in sl {
                q8_bytes.push((v / sc).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
    }
    let d_wq8 = alloc.upload_bytes(&q8_bytes).unwrap();
    gpu.gemv_weight(&mut d_y, &d_wq8, DType::Q8_0, &d_x, rows, cols)
        .unwrap();
    gpu.synchronize().unwrap();
    let err_q8 = dl_f32(&d_y)
        .iter()
        .zip(&y_cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_q8 < 5e-2, "vec4 NC Q8_0 GEMV err={err_q8}");
    println!(
        "v0.16.0 Fusion v3 & Vec GEMV PASS: grad_norm_diff={:.2e} | vec4_f32={err_f32:.2e} vec8_bf16={err_bf16:.2e} vec8_f16={err_f16:.2e} vec4_q8={err_q8:.2e}",
        (n_mt - n_ref).abs()
    );
}
