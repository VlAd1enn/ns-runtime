//! Host layout proof and explicitly required real-device native LDMATRIX parity.
use nc_cuda::ptx_native_gemm::{build_sm80_native_gemm_ldmatrix_ptx, build_sm80_native_gemm_ptx};
use nc_cuda::{CudaBackend, GemmDataType};
use nc_quant::{f16_bits_to_f32, quantize_bf16, quantize_f16};

#[test]
fn ldmatrix_row_addresses_recover_legacy_fragments_inside_shared_tiles() {
    // CUDA PTX ldmatrix m8n8 rule: eight address lanes per matrix,
    // each group of four destination lanes consumes two adjacent halfs.
    let index = |r: usize, c: usize| r * 16 + c;
    let addr_a = |warp: usize, lane: usize| index(16 * (warp / 2) + lane % 16, 8 * (lane / 16));
    let addr_b = |warp: usize, lane: usize, half: usize| {
        index(16 * (warp % 2) + lane % 8 + 8 * half, 8 * ((lane / 8) % 2))
    };
    for warp in 0..4 {
        for lane in 0..32 {
            for addr in [
                addr_a(warp, lane),
                addr_b(warp, lane, 0),
                addr_b(warp, lane, 1),
            ] {
                assert_eq!((addr * 2) % 16, 0);
                assert!(addr + 8 <= 512);
            }
            let gid = lane / 4;
            let col = 2 * (lane % 4);
            let legacy_a = [
                index(16 * (warp / 2) + gid, col),
                index(16 * (warp / 2) + gid + 8, col),
                index(16 * (warp / 2) + gid, col + 8),
                index(16 * (warp / 2) + gid + 8, col + 8),
            ];
            for (matrix, expected) in legacy_a.into_iter().enumerate() {
                let address_lane = matrix * 8 + gid;
                assert_eq!(addr_a(warp, address_lane) + col, expected);
            }
            for b_half in 0..2 {
                for matrix in 0..2 {
                    let address_lane = matrix * 8 + gid;
                    let want = index(16 * (warp % 2) + b_half * 8 + gid, 8 * matrix + col);
                    assert_eq!(addr_b(warp, address_lane, b_half) + col, want);
                }
            }
        }
    }
    let old = build_sm80_native_gemm_ptx();
    let candidate = build_sm80_native_gemm_ldmatrix_ptx();
    assert!(!old.contains("ldmatrix.sync"));
    assert_eq!(old.matches("ld.shared.b32 ").count(), 16);
    assert_eq!(
        candidate
            .matches("ldmatrix.sync.aligned.m8n8.x4.shared.b16")
            .count(),
        2
    );
    assert_eq!(
        candidate
            .matches("ldmatrix.sync.aligned.m8n8.x2.shared.b16")
            .count(),
        4
    );
    assert_eq!(
        old.matches("mma.sync.aligned.m16n8k16").count(),
        candidate.matches("mma.sync.aligned.m16n8k16").count()
    );
    assert_eq!(
        old.matches("bar.sync 0;").count(),
        candidate.matches("bar.sync 0;").count()
    );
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
fn actual_ldmatrix_bf16_f16_odd_shapes_alpha_beta_and_bounds() {
    let gpu = CudaBackend::new(0, Some(64 * 1024 * 1024)).expect("CUDA device 0");
    assert!(gpu.has_native_mma_gemm());
    let variant = gpu.load_experimental_ldmatrix_gemm().expect("LDMATRIX JIT");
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
        (32, 32, 16, 0),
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
            let ap = da.device_ptr() + shift as u64;
            let bp = db.device_ptr() + shift as u64;
            gpu.native_mma_gemm_nt_raw(dc0.device_ptr() + 4, ap, bp, m, n, k, 1.25, 0.5, dt)
                .unwrap();
            variant
                .gemm_nt_raw(dc1.device_ptr() + 4, ap, bp, m, n, k, 1.25, 0.5, dt)
                .unwrap();
            gpu.synchronize().unwrap();
            let mut old = vec![0.0; m * n + 2];
            let mut actual = old.clone();
            dc0.copy_to_host_f32(&mut old).unwrap();
            dc1.copy_to_host_f32(&mut actual).unwrap();
            let mut max_err = 0.0_f64;
            assert_eq!(actual[0], initial[0]);
            assert_eq!(actual[m * n + 1], initial[m * n + 1]);
            assert_eq!(
                old, actual,
                "{m}x{n}x{k} shift={shift} dtype={dt:?}: legacy vs LDMATRIX"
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
                "ldmatrix_parity,m={m},n={n},k={k},shift={shift},type={dt:?},cells={},max_abs_cpu={max_err:.9}",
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
