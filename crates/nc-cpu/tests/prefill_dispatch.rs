//! Regression coverage for checked single-token dispatch and direct panel stores.
use nc_core::BackendKind;
use nc_cpu::{CpuBackend, WeightMatrixRef};

#[test]
fn single_token_rejects_short_buffers_without_partial_write() {
    let backend = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let weights = WeightMatrixRef::F32(&[1.; 6]);
    let mut out = [19.; 2];
    assert!(
        backend
            .matmul_nt_weight(&mut out[..1], &[1.; 3], weights, 1, 2, 3)
            .is_err()
    );
    assert!(
        backend
            .matmul_nt_weight(&mut out, &[], weights, 1, 2, 3)
            .is_err()
    );
    assert_eq!(out, [19.; 2]);
}

#[test]
fn bf16_panel_store_preserves_tail_and_matches_integer_reference() {
    const M: usize = 3;
    const N: usize = 41;
    const K: usize = 13;
    let weights: Vec<u8> = (0..N * K)
        .flat_map(|i| ((((i % 7) as f32 - 3.).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let x: Vec<_> = (0..M * K).map(|i| (i % 5) as f32 - 2.).collect();
    for kind in [BackendKind::CpuScalar, BackendKind::CpuSimd] {
        let backend = CpuBackend::new(kind, Some(3));
        let mut out = vec![987.; M * N + 5];
        backend
            .matmul_nt_weight(&mut out, &x, WeightMatrixRef::BF16(&weights), M, N, K)
            .unwrap();
        for t in 0..M {
            for r in 0..N {
                let expected: f32 = (0..K)
                    .map(|i| (((r * K + i) % 7) as f32 - 3.) * x[t * K + i])
                    .sum();
                assert_eq!(out[t * N + r], expected);
            }
        }
        assert_eq!(&out[M * N..], &[987.; 5]);
    }
}
