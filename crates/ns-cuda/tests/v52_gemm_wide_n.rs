//! Host geometry proof plus explicitly required real-device wide-N GEMM parity.
use ns_cuda::ptx_native_gemm::{
    build_sm80_native_gemm_ldmatrix_ptx, build_sm80_native_gemm_wide_n_ptx,
};
use ns_cuda::{CudaBackend, GemmDataType};
use ns_quant::{f16_bits_to_f32, quantize_bf16, quantize_f16};

#[test]
fn wide_n_tile_staging_shared_fragments_and_output_partition_cover_exactly() {
    // All 256 threads cover B's 64x16 tile; only the first 128 write A's
    // 32x16 tile in the vector case. Each packet covers four half elements.
    let mut av = [0u8; 512];
    let mut bv = [0u8; 1024];
    let mut ass = [0u8; 512];
    let mut bs = [0u8; 1024];
    for tid in 0..256 {
        let start = tid * 4;
        assert_eq!((2 * start) % 8, 0);
        for count in &mut bv[start..start + 4] {
            *count += 1;
        }
        if tid < 128 {
            for count in &mut av[start..start + 4] {
                *count += 1;
            }
        }
        // Scalar fallback loops over four rounds, with A guarded by sidx<512.
        for round in 0..4 {
            let at = round * 256 + tid;
            bs[at] += 1;
            if at < 512 {
                ass[at] += 1;
            }
        }
    }
    for count in av.into_iter().chain(bv).chain(ass).chain(bs) {
        assert_eq!(count, 1);
    }
    // Eight warps form 2x4 16x16 output subtiles. Independently enumerate
    // output owners and per-lane collective row addresses.
    let mut output = [0u8; 32 * 64];
    for warp in 0..8 {
        for lane in 0..32 {
            let wm = warp / 4;
            let wn = warp % 4;
            let a = (wm * 16 + lane % 16) * 16 + 8 * (lane / 16);
            assert_eq!((a * 2) % 16, 0);
            assert!(a + 8 <= 512);
            for half in 0..2 {
                let b = (wn * 16 + half * 8 + lane % 8) * 16 + 8 * ((lane / 8) % 2);
                assert_eq!((b * 2) % 16, 0);
                assert!(b + 8 <= 1024);
            }
            for row in [wm * 16 + lane / 4, wm * 16 + lane / 4 + 8] {
                for col in [wn * 16 + 2 * (lane % 4), wn * 16 + 2 * (lane % 4) + 8] {
                    output[row * 64 + col] += 1;
                    output[row * 64 + col + 1] += 1;
                }
            }
        }
    }
    assert!(output.into_iter().all(|count| count == 1));
    let narrow = build_sm80_native_gemm_ldmatrix_ptx();
    let wide = build_sm80_native_gemm_wide_n_ptx();
    assert!(narrow.contains("sB[512]"));
    assert!(!narrow.contains("L_NG_VA_DONE"));
    assert!(wide.contains("sB[1024]"));
    assert!(wide.contains("setp.ge.u32 %p4, %rtid, 128;"));
    assert!(wide.contains("setp.ge.u32 %p4, %sidx, 512;"));
    for token in [
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16",
        "mma.sync.aligned.m16n8k16",
        "bar.sync 0;",
    ] {
        assert_eq!(narrow.matches(token).count(), wide.matches(token).count());
    }
}

fn decoded(raw: &[u8], dtype: GemmDataType) -> Vec<f64> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| {
            let bits = u16::from_le_bytes(*b);
            let x = if dtype == GemmDataType::BF16 {
                f32::from_bits(u32::from(bits) << 16)
            } else {
                f16_bits_to_f32(bits)
            };
            f64::from(x)
        })
        .collect()
}

#[test]
#[ignore = "requires actual sm80+ CUDA device; no simulated or skipped success"]
fn actual_wide_n_bf16_f16_odd_shapes_alpha_beta_and_bounds() {
    let gpu = CudaBackend::new(0, Some(64 * 1024 * 1024)).expect("CUDA device 0");
    assert!(gpu.has_native_mma_gemm());
    let narrow = gpu.load_experimental_ldmatrix_gemm().expect("LDMATRIX JIT");
    let variant = gpu.load_experimental_wide_n_gemm().expect("wide-N JIT");
    let alloc = gpu.allocator();
    // Reject malformed dimensions before submission, identical to legacy.
    assert!(
        variant
            .gemm_nt_raw(12, 4, 8, 1, 2, usize::MAX, 1.0, 0.0, GemmDataType::BF16)
            .is_err()
    );
    assert!(
        variant
            .gemm_nt_raw(12, 1, 8, 1, 2, 16, 1.0, 0.0, GemmDataType::BF16)
            .is_err()
    );
    assert!(
        variant
            .gemm_nt_raw(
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
        variant
            .gemm_nt_raw(12, 4, 8, 1, 2, 16, 1.0, 0.0, GemmDataType::F32)
            .is_err()
    );
    variant
        .gemm_nt_raw(0, 0, 0, 0, 1, 16, 1.0, 0.0, GemmDataType::BF16)
        .unwrap();

    for (m, n, k, shift) in [
        (53, 67, 80, 0),
        (53, 67, 79, 0),
        (53, 67, 80, 2),
        (1, 5, 16, 0),
        (32, 64, 16, 0),
        (65, 129, 79, 0),
        (33, 63, 31, 2),
    ] {
        let av: Vec<_> = (0..m * k)
            .map(|i| (i as f32 * 0.391).sin() * if i % 7 == 0 { 1.8 } else { 0.227 })
            .collect();
        let bv: Vec<_> = (0..n * k)
            .map(|i| (i as f32 * 0.127).cos() * if i % 5 == 1 { 0.93 } else { -0.157 })
            .collect();
        let mut initial = vec![12345.25];
        initial.extend((0..m * n).map(|i| ((i % 23) as f32 - 11.0) * 0.0625));
        initial.push(-23456.5);
        for (dt, ab, bb) in [
            (GemmDataType::BF16, quantize_bf16(&av), quantize_bf16(&bv)),
            (GemmDataType::F16, quantize_f16(&av), quantize_f16(&bv)),
        ] {
            let a = decoded(&ab, dt);
            let b = decoded(&bb, dt);
            let da = alloc.upload_bytes(&[vec![0; shift], ab].concat()).unwrap();
            let db = alloc.upload_bytes(&[vec![0; shift], bb].concat()).unwrap();
            let dc0 = alloc.upload_f32(&initial).unwrap();
            let dc1 = alloc.upload_f32(&initial).unwrap();
            let dc2 = alloc.upload_f32(&initial).unwrap();
            let ap = da.device_ptr() + shift as u64;
            let bp = db.device_ptr() + shift as u64;
            gpu.native_mma_gemm_nt_raw(dc0.device_ptr() + 4, ap, bp, m, n, k, 1.25, 0.5, dt)
                .unwrap();
            variant
                .gemm_nt_raw(dc1.device_ptr() + 4, ap, bp, m, n, k, 1.25, 0.5, dt)
                .unwrap();
            narrow
                .gemm_nt_raw(dc2.device_ptr() + 4, ap, bp, m, n, k, 1.25, 0.5, dt)
                .unwrap();
            gpu.synchronize().unwrap();
            let mut old = vec![0.0; m * n + 2];
            let mut actual = old.clone();
            let mut narrow_result = old.clone();
            dc0.copy_to_host_f32(&mut old).unwrap();
            dc1.copy_to_host_f32(&mut actual).unwrap();
            dc2.copy_to_host_f32(&mut narrow_result).unwrap();
            assert_eq!(narrow_result, actual, "narrow vs wide LDMATRIX");
            let mut max_err = 0.0_f64;
            assert_eq!(actual[0], initial[0]);
            assert_eq!(actual[m * n + 1], initial[m * n + 1]);
            assert_eq!(
                old, actual,
                "{m}x{n}x{k} shift={shift} dtype={dt:?}: legacy vs wide-N"
            );
            for (i, &found) in actual[1..m * n + 1].iter().enumerate() {
                let r = i / n;
                let c = i % n;
                let (dot, abs) = (0..k).fold((0.0_f64, 0.0_f64), |(sum, mag), j| {
                    let p = a[r * k + j] * b[c * k + j];
                    (sum + p, mag + p.abs())
                });
                let want = 1.25 * dot + 0.5 * f64::from(initial[i + 1]);
                let err = (f64::from(found) - want).abs();
                assert!(
                    err <= 2e-5 + 2e-6 * (1.25 * abs + f64::from(initial[i + 1]).abs()),
                    "{m}x{n}x{k} dtype={dt:?} cell={i}: {found} vs {want}"
                );
                max_err = max_err.max(err);
            }
            println!(
                "wide_n_parity,m={m},n={n},k={k},shift={shift},type={dt:?},cells={},max_abs_cpu={max_err:.9}",
                m * n
            );
        }
    }
    // K=0 must not load null inputs; epilogue still applies beta.
    let d = alloc.upload_f32(&[2.0, -3.0, 4.0, 1.0]).unwrap();
    variant
        .gemm_nt_raw(d.device_ptr(), 0, 0, 2, 2, 0, 1.0, 0.5, GemmDataType::BF16)
        .unwrap();
    gpu.synchronize().unwrap();
    let mut tiny = [0.0; 4];
    d.copy_to_host_f32(&mut tiny).unwrap();
    assert_eq!(tiny, [1.0, -1.5, 2.0, 0.5]);
}
