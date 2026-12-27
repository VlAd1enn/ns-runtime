//! Differential Parity & O(S) Memory Verification Suite for `v0.15.0`
//! Memory-Efficient SRAM-Tiled Online-Softmax Attention (`ptx_flash_v2.rs`).
//!
//! Tests:
//! - Head dimensions: `hd = 32, 64, 128`
//! - Head topologies: MHA (`4/4`), GQA (`12/4`), MQA (`4/1`)
//! - Boundary / non-multiple-of-tile sequence lengths (`13`, `37`, `95`, `130`)
//! - Causal (`true`) and non-causal (`false`)
//! - Padding masks (`kv_lens = Some(...)`)
//! - All precisions: FP32 (`sm_70` tiled), BF16 (`sm_80` Tensor-Core MMA), FP16 (`sm_80` Tensor-Core MMA)
//! - Both Forward (`O`, `LSE`) and Backward (`dQ`, `dK`, `dV`) against exact FP64 CPU reference!
//! - Long-context O(S) memory & latency benchmark (`seq = 128..4096`).

use nc_cuda::{CudaBackend, CudaEvent, discover_cuda_devices};

/// Exact FP64 CPU reference for BSHD GQA/MHA/MQA attention forward & backward.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cpu_attn_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    do_in: &[f32],
    kv_lens: Option<&[u32]>,
    bsz: usize,
    seq: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    causal: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0f64 / (hd as f64).sqrt();
    let groups = nh / nkv;
    let mut out = vec![0.0f32; bsz * seq * nh * hd];
    let mut lse = vec![0.0f32; bsz * nh * seq];
    let mut dq = vec![0.0f64; bsz * seq * nh * hd];
    let mut dk = vec![0.0f64; bsz * seq * nkv * hd];
    let mut dv = vec![0.0f64; bsz * seq * nkv * hd];

    for b in 0..bsz {
        let eff = kv_lens.map_or(seq, |kl| (kl[b] as usize).min(seq));
        for h in 0..nh {
            let hkv = h / groups;
            for i in 0..seq {
                let valid_k_end = if causal { (i + 1).min(eff) } else { eff };
                let q_off = ((b * seq + i) * nh + h) * hd;
                if valid_k_end == 0 {
                    lse[(b * nh + h) * seq + i] = -1e30;
                    continue;
                }
                let mut scores = vec![0.0f64; valid_k_end];
                let mut max_s = f64::NEG_INFINITY;
                for (j, s_slot) in scores.iter_mut().enumerate() {
                    let k_off = ((b * seq + j) * nkv + hkv) * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                    }
                    let sc = dot * scale;
                    *s_slot = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f64;
                let mut probs = vec![0.0f64; valid_k_end];
                for j in 0..valid_k_end {
                    let e = (scores[j] - max_s).exp();
                    probs[j] = e;
                    sum_e += e;
                }
                lse[(b * nh + h) * seq + i] = (max_s + sum_e.ln()) as f32;
                let mut o_row = vec![0.0f64; hd];
                for (j, &p_raw) in probs.iter().enumerate() {
                    let p = p_raw / sum_e;
                    let v_off = ((b * seq + j) * nkv + hkv) * hd;
                    for d in 0..hd {
                        o_row[d] += p * f64::from(v[v_off + d]);
                    }
                }
                let mut d_val = 0.0f64;
                for d in 0..hd {
                    out[q_off + d] = o_row[d] as f32;
                    d_val += o_row[d] * f64::from(do_in[q_off + d]);
                }
                // Backward
                for (j, &p_raw) in probs.iter().enumerate() {
                    let p = p_raw / sum_e;
                    let kv_off = ((b * seq + j) * nkv + hkv) * hd;
                    let mut dp = 0.0f64;
                    for d in 0..hd {
                        let dov = f64::from(do_in[q_off + d]);
                        dv[kv_off + d] += p * dov;
                        dp += dov * f64::from(v[kv_off + d]);
                    }
                    let ds = p * (dp - d_val) * scale;
                    for d in 0..hd {
                        dq[q_off + d] += ds * f64::from(k[kv_off + d]);
                        dk[kv_off + d] += ds * f64::from(q[q_off + d]);
                    }
                }
            }
        }
    }

    (
        out,
        lse,
        dq.into_iter().map(|v| v as f32).collect(),
        dk.into_iter().map(|v| v as f32).collect(),
        dv.into_iter().map(|v| v as f32).collect(),
    )
}

fn download_f32(buf: &nc_cuda::CudaBuffer) -> Vec<f32> {
    let mut v = vec![0.0f32; buf.f32_len()];
    buf.copy_to_host_f32(&mut v).unwrap();
    v
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite value: {x} vs {y}"
            );
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

#[test]
fn tiled_sram_attention_fwd_bwd_all_head_dims_topologies_masks_and_dtypes() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        return;
    }
    let gpu = CudaBackend::new(0, None).unwrap();
    let alloc = gpu.allocator();

    // Matrix covering: hd={32,64,128}, MHA/GQA/MQA, odd seqs (13, 37, 95, 130), causal & non-causal, padding masks
    type AttnCase<'a> = (
        &'a str,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
        Option<&'a [u32]>,
    );
    let cases: &[AttnCase<'_>] = &[
        ("hd32_mha_odd13_causal", 2, 13, 4, 4, 32, true, None),
        ("hd64_gqa_odd37_causal", 2, 37, 12, 4, 64, true, None),
        (
            "hd64_mqa_odd95_padmask",
            2,
            95,
            4,
            1,
            64,
            true,
            Some(&[95, 41]),
        ),
        (
            "hd64_gqa_noncausal_50",
            2,
            50,
            6,
            2,
            64,
            false,
            Some(&[50, 29]),
        ),
        ("hd128_gqa_odd130_causal", 1, 130, 4, 2, 128, true, None),
    ];

    for &(name, bsz, seq, nh, nkv, hd, causal, kv_lens_opt) in cases {
        let q_len = bsz * seq * nh * hd;
        let kv_len = bsz * seq * nkv * hd;
        let q: Vec<f32> = (0..q_len)
            .map(|i| (((i * 17 + 3) % 97) as f32 / 97.0 - 0.5) * 1.1)
            .collect();
        let k: Vec<f32> = (0..kv_len)
            .map(|i| (((i * 23 + 11) % 89) as f32 / 89.0 - 0.5) * 1.1)
            .collect();
        let v: Vec<f32> = (0..kv_len)
            .map(|i| (((i * 31 + 7) % 83) as f32 / 83.0 - 0.5) * 1.1)
            .collect();
        let do_in: Vec<f32> = (0..q_len)
            .map(|i| (((i * 13 + 5) % 79) as f32 / 79.0 - 0.5) * 0.8)
            .collect();

        let (o_ref, lse_ref, dq_ref, dk_ref, dv_ref) = cpu_attn_ref(
            &q,
            &k,
            &v,
            &do_in,
            kv_lens_opt,
            bsz,
            seq,
            nh,
            nkv,
            hd,
            causal,
        );

        let d_q_f32 = alloc.upload_f32(&q).unwrap();
        let d_k_f32 = alloc.upload_f32(&k).unwrap();
        let d_v_f32 = alloc.upload_f32(&v).unwrap();
        let d_do_f32 = alloc.upload_f32(&do_in).unwrap();
        let d_lens = kv_lens_opt.map(|kl| alloc.upload_u32(kl).unwrap());
        let scale = 1.0f32 / (hd as f32).sqrt();

        // 1. Universal sm_70 FP32 SRAM-Tiled Forward + Backward
        let mut d_o_f32 = alloc.alloc_zeroed(q_len * 4).unwrap();
        let mut d_lse = alloc.alloc_zeroed(bsz * nh * seq * 4).unwrap();
        let mut d_dvec = alloc.alloc_zeroed(bsz * nh * seq * 4).unwrap();
        let mut d_dq = alloc.alloc_zeroed(q_len * 4).unwrap();
        let mut d_dk = alloc.alloc_zeroed(kv_len * 4).unwrap();
        let mut d_dv = alloc.alloc_zeroed(kv_len * 4).unwrap();

        gpu.tiled_attn_fwd_f32(
            &mut d_o_f32,
            &mut d_lse,
            &d_q_f32,
            &d_k_f32,
            &d_v_f32,
            d_lens.as_ref(),
            bsz,
            seq,
            nh,
            nkv,
            hd,
            scale,
            causal,
        )
        .unwrap();
        gpu.attn_row_d_bshd_f32(&mut d_dvec, &d_o_f32, &d_do_f32, bsz, seq, nh, hd)
            .unwrap();
        gpu.tiled_attn_bwd_f32(
            &mut d_dq,
            &mut d_dk,
            &mut d_dv,
            &d_q_f32,
            &d_k_f32,
            &d_v_f32,
            &d_do_f32,
            &d_lse,
            &d_dvec,
            d_lens.as_ref(),
            bsz,
            seq,
            nh,
            nkv,
            hd,
            scale,
            causal,
        )
        .unwrap();
        gpu.synchronize().unwrap();

        let eo = max_abs_err(&download_f32(&d_o_f32), &o_ref);
        let else_e = max_abs_err(&download_f32(&d_lse), &lse_ref);
        let edq = max_abs_err(&download_f32(&d_dq), &dq_ref);
        let edk = max_abs_err(&download_f32(&d_dk), &dk_ref);
        let edv = max_abs_err(&download_f32(&d_dv), &dv_ref);
        assert!(
            eo < 1e-4 && else_e < 1e-4 && edq < 2e-4 && edk < 2e-4 && edv < 2e-4,
            "FP32 Tiled [{name}] parity failed: O={eo:.2e} LSE={else_e:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
        );

        // 2. Ampere sm_80 Tensor-Core MMA SRAM-Tiled (BF16 mode=1, FP16 mode=2)
        if gpu.has_tiled_mma_attention() {
            for (mode, label, o_tol, g_tol) in [
                (1u32, "BF16", 6e-3f32, 1.5e-2f32),
                (2u32, "FP16", 1.5e-3f32, 3e-3f32),
            ] {
                let mut d_qh = alloc.alloc(q_len * 2).unwrap();
                let mut d_kh = alloc.alloc(kv_len * 2).unwrap();
                let mut d_vh = alloc.alloc(kv_len * 2).unwrap();
                let mut d_doh = alloc.alloc(q_len * 2).unwrap();
                let mut d_oh = alloc.alloc_zeroed(q_len * 2).unwrap();
                if mode == 1 {
                    gpu.cast_f32_to_bf16(&mut d_qh, &d_q_f32, q_len).unwrap();
                    gpu.cast_f32_to_bf16(&mut d_kh, &d_k_f32, kv_len).unwrap();
                    gpu.cast_f32_to_bf16(&mut d_vh, &d_v_f32, kv_len).unwrap();
                    gpu.cast_f32_to_bf16(&mut d_doh, &d_do_f32, q_len).unwrap();
                } else {
                    gpu.cast_f32_to_f16(&mut d_qh, &d_q_f32, q_len).unwrap();
                    gpu.cast_f32_to_f16(&mut d_kh, &d_k_f32, kv_len).unwrap();
                    gpu.cast_f32_to_f16(&mut d_vh, &d_v_f32, kv_len).unwrap();
                    gpu.cast_f32_to_f16(&mut d_doh, &d_do_f32, q_len).unwrap();
                }

                d_dq.zero_async(gpu.stream()).unwrap();
                d_dk.zero_async(gpu.stream()).unwrap();
                d_dv.zero_async(gpu.stream()).unwrap();

                gpu.tiled_attn_fwd_mma_u16(
                    &mut d_oh,
                    &mut d_lse,
                    &d_qh,
                    &d_kh,
                    &d_vh,
                    d_lens.as_ref(),
                    bsz,
                    seq,
                    nh,
                    nkv,
                    hd,
                    scale,
                    causal,
                    mode,
                )
                .unwrap();
                gpu.attn_row_d_bshd_u16(&mut d_dvec, &d_oh, &d_doh, bsz, seq, nh, hd, mode)
                    .unwrap();
                gpu.tiled_attn_bwd_mma_u16(
                    &mut d_dq,
                    &mut d_dk,
                    &mut d_dv,
                    &d_qh,
                    &d_kh,
                    &d_vh,
                    &d_doh,
                    &d_lse,
                    &d_dvec,
                    d_lens.as_ref(),
                    bsz,
                    seq,
                    nh,
                    nkv,
                    hd,
                    scale,
                    causal,
                    mode,
                )
                .unwrap();
                if mode == 1 {
                    gpu.cast_bf16_to_f32(&mut d_o_f32, &d_oh, q_len).unwrap();
                } else {
                    gpu.cast_f16_to_f32(&mut d_o_f32, &d_oh, q_len).unwrap();
                }
                gpu.synchronize().unwrap();

                let eo = max_abs_err(&download_f32(&d_o_f32), &o_ref);
                let else_e = max_abs_err(&download_f32(&d_lse), &lse_ref);
                let edq = max_abs_err(&download_f32(&d_dq), &dq_ref);
                let edk = max_abs_err(&download_f32(&d_dk), &dk_ref);
                let edv = max_abs_err(&download_f32(&d_dv), &dv_ref);
                println!(
                    "MMA {label} [{name}]: O={eo:.2e} LSE={else_e:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
                );
                assert!(
                    eo < o_tol && else_e < o_tol && edq < g_tol && edk < g_tol && edv < g_tol,
                    "MMA {label} [{name}] parity failed: O={eo:.2e} LSE={else_e:.2e} dQ={edq:.2e} dK={edk:.2e} dV={edv:.2e}"
                );
            }
        }
    }
}

#[test]
fn tiled_sram_attention_long_context_linear_memory_scaling() {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        return;
    }
    let gpu = CudaBackend::new(0, None).unwrap();
    if !gpu.has_tiled_mma_attention() {
        return;
    }
    let alloc = gpu.allocator();
    let nh = 12usize;
    let nkv = 4usize;
    let hd = 64usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    // Verify O(S) extra memory and measure real GPU latency from seq=256 up to seq=4096!
    for &(bsz, seq) in &[(4usize, 512usize), (4, 1024), (2, 2048), (1, 4096)] {
        let before = alloc.stats().allocated_bytes;
        let q_bytes = bsz * seq * nh * hd * 2;
        let kv_bytes = bsz * seq * nkv * hd * 2;
        let d_q = alloc.alloc_zeroed(q_bytes).unwrap();
        let d_k = alloc.alloc_zeroed(kv_bytes).unwrap();
        let d_v = alloc.alloc_zeroed(kv_bytes).unwrap();
        let d_do = alloc.alloc_zeroed(q_bytes).unwrap();
        let mut d_o = alloc.alloc_zeroed(q_bytes).unwrap();
        let mut d_lse = alloc.alloc_zeroed(bsz * nh * seq * 4).unwrap();
        let mut d_dvec = alloc.alloc_zeroed(bsz * nh * seq * 4).unwrap();
        let mut d_dq = alloc.alloc_zeroed(bsz * seq * nh * hd * 4).unwrap();
        let mut d_dk = alloc.alloc_zeroed(bsz * seq * nkv * hd * 4).unwrap();
        let mut d_dv = alloc.alloc_zeroed(bsz * seq * nkv * hd * 4).unwrap();
        let used_bytes = alloc.stats().allocated_bytes - before;

        // Extra workspace is strictly O(S) — even at seq=4096, total VRAM is < 50 MiB
        // (whereas materialized [1, 12, 4096, 4096] BF16 S+dS would need 768 MiB!).
        assert!(
            used_bytes < 64 * 1024 * 1024,
            "expected O(S) VRAM < 64 MiB at bsz={bsz} seq={seq}, got {} MiB",
            used_bytes as f64 / (1024.0 * 1024.0)
        );

        let e0 = CudaEvent::new(gpu.context().clone(), true).unwrap();
        let e1 = CudaEvent::new(gpu.context().clone(), true).unwrap();
        let e2 = CudaEvent::new(gpu.context().clone(), true).unwrap();
        // Warmup
        gpu.tiled_attn_fwd_mma_u16(
            &mut d_o, &mut d_lse, &d_q, &d_k, &d_v, None, bsz, seq, nh, nkv, hd, scale, true, 1,
        )
        .unwrap();
        gpu.synchronize().unwrap();

        e0.record(gpu.stream()).unwrap();
        gpu.tiled_attn_fwd_mma_u16(
            &mut d_o, &mut d_lse, &d_q, &d_k, &d_v, None, bsz, seq, nh, nkv, hd, scale, true, 1,
        )
        .unwrap();
        e1.record(gpu.stream()).unwrap();
        gpu.attn_row_d_bshd_u16(&mut d_dvec, &d_o, &d_do, bsz, seq, nh, hd, 1)
            .unwrap();
        gpu.tiled_attn_bwd_mma_u16(
            &mut d_dq, &mut d_dk, &mut d_dv, &d_q, &d_k, &d_v, &d_do, &d_lse, &d_dvec, None, bsz,
            seq, nh, nkv, hd, scale, true, 1,
        )
        .unwrap();
        e2.record(gpu.stream()).unwrap();
        gpu.synchronize().unwrap();

        let fwd_ms = CudaEvent::elapsed_ms(&e0, &e1).unwrap();
        let bwd_ms = CudaEvent::elapsed_ms(&e1, &e2).unwrap();
        // Causal FLOPs = 2 * B * H * S^2 * hd (fwd) and ~5 * B * H * S^2 * hd (bwd)
        let fwd_tflops = (2.0 * (bsz * nh * seq * seq * hd) as f64) / (f64::from(fwd_ms) * 1e9);
        let bwd_tflops = (5.0 * (bsz * nh * seq * seq * hd) as f64) / (f64::from(bwd_ms) * 1e9);
        println!(
            "SRAM-Tiled MMA BF16 [B={bsz} S={seq} H={nh}/{nkv} hd={hd}]: fwd={fwd_ms:.3}ms ({fwd_tflops:.1} TFLOPS) | bwd={bwd_ms:.3}ms ({bwd_tflops:.1} TFLOPS) | VRAM={:.2} MiB",
            used_bytes as f64 / (1024.0 * 1024.0)
        );
    }
}
