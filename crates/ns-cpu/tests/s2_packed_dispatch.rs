//! A public packed weight tag must name a supported decoder, not just fit the byte count.
use ns_core::{BackendKind, DType, RuntimeError, TensorError};
use ns_cpu::{CpuBackend, WeightMatrixRef};

fn assert_unsupported(result: Result<(), RuntimeError>, want: DType) {
    assert!(
        matches!(result, Err(RuntimeError::Tensor(TensorError::UnsupportedDType(got))) if got == want)
    );
}

#[test]
fn rejects_mistagged_storage_in_single_and_batched_dispatch_before_writing() {
    // All buffers below are large enough. A shape/length failure cannot mask a dispatch bug.
    for kind in [BackendKind::CpuScalar, BackendKind::CpuSimd] {
        let cpu = CpuBackend::new(kind, Some(2));
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I32,
            DType::U8,
            DType::Q4_0,
            DType::Q8_0,
        ] {
            let bytes = vec![0x11; dtype.storage_bytes(64).unwrap()];
            let w = WeightMatrixRef::Gguf {
                dtype,
                data: &bytes,
            };
            let mut out = [91.0; 7];
            let x = [1.0; 96];
            assert_unsupported(cpu.matvec_weight(&mut out, w, &x, 2, 32), dtype);
            assert_unsupported(cpu.matmul_nt_weight(&mut out, &x, w, 1, 2, 32), dtype);
            assert_unsupported(cpu.matmul_nt_weight(&mut out, &x, w, 3, 2, 32), dtype);
            assert_unsupported(cpu.matmul_nt_weight(&mut out, &[], w, 0, 2, 32), dtype);
            assert_eq!(out, [91.0; 7]);
        }
    }
}

#[test]
fn bad_weight_on_last_fused_projection_preserves_earlier_outputs() {
    let cpu = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let good = WeightMatrixRef::F32(&[2.0; 8]);
    let bad = WeightMatrixRef::Gguf {
        dtype: DType::I8,
        data: &[3; 8],
    };
    let (mut a, mut b, mut c) = ([21.0; 2], [22.0; 2], [23.0; 2]);
    assert_unsupported(
        cpu.matvec_weight_pair(&mut a, good, 2, &mut b, bad, 2, &[1.0; 4], 4),
        DType::I8,
    );
    assert_unsupported(
        cpu.matvec_weight_triple(
            &mut a, good, 2, &mut b, good, 2, &mut c, bad, 2, &[1.0; 4], 4,
        ),
        DType::I8,
    );
    assert_eq!(a, [21.0; 2]);
    assert_eq!(b, [22.0; 2]);
    assert_eq!(c, [23.0; 2]);
}

#[test]
fn known_q5_0_block_remains_accepted_by_single_and_batched_paths() {
    // Packed 32 ones: FP16 d=1, all high bits set and all low nibbles equal to 1.
    let mut block = [0x11; 22];
    block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    block[2..6].fill(0xff);
    let w = WeightMatrixRef::Gguf {
        dtype: DType::GgufQ5_0,
        data: &block,
    };
    let mut activations = [1.0; 64];
    activations[32..].fill(-0.5);
    for kind in [BackendKind::CpuScalar, BackendKind::CpuSimd] {
        let cpu = CpuBackend::new(kind, Some(1));
        let mut out = [99.0; 3];
        cpu.matvec_weight(&mut out, w, &activations, 1, 32).unwrap();
        assert_eq!(out, [32.0, 99.0, 99.0]);
        cpu.matmul_nt_weight(&mut out, &activations, w, 2, 1, 32)
            .unwrap();
        assert_eq!(out, [32.0, -16.0, 99.0]);
    }
}
