use ns_core::{DType, TensorError};
use ns_quant::{TensorSensitivitySpec, plan_mixed_quantization_for_aligned_budget};

fn spec(name: &str, numel: usize, force_f32: bool) -> TensorSensitivitySpec {
    TensorSensitivitySpec {
        name: name.into(),
        numel,
        sensitivity: 1.0,
        force_f32,
    }
}

#[test]
fn skips_alignment_plateaus_and_counts_exact_file_bytes() {
    // First tensor: 64 weights, F16=128 B; Q8=72 B still aligns to
    // 128 B. Q6=56 B aligns to 64 B. Last norm is 32 FP32=128 B.
    let specs = [spec("linear", 64, false), spec("norm", 32, true)];
    let plan =
        plan_mixed_quantization_for_aligned_budget(&specs, &[true, false], 320, false, 128, 64)
            .unwrap();
    assert!(plan.fits_budget);
    assert_eq!(plan.estimated_bytes, 320);
    assert_eq!(plan.assignments[0].1, DType::Q6_0);
    assert_eq!(plan.assignments[1].1, DType::F32);
    assert_eq!(plan.avg_bits_per_param, (56.0 + 128.0) * 8.0 / 96.0);

    let too_small =
        plan_mixed_quantization_for_aligned_budget(&specs, &[true, false], 319, false, 128, 64)
            .unwrap();
    assert!(!too_small.fits_budget);
    assert_eq!(too_small.estimated_bytes, 320);
}

#[test]
fn last_tensor_no_padding_and_ineligible_row_stays_f16() {
    let specs = [spec("misaligned_rows", 64, false), spec("last", 32, false)];
    let plan = plan_mixed_quantization_for_aligned_budget(
        &specs,
        &[false, true],
        256 + 128 + 16,
        false,
        256,
        64,
    )
    .unwrap();
    assert!(plan.fits_budget);
    assert_eq!(plan.estimated_bytes, 400);
    assert_eq!(plan.assignments[0].1, DType::F16);
    assert_eq!(plan.assignments[1].1, DType::Q3_0);
}

#[test]
fn checked_alignment_and_sizes_reject_invalid_geometry() {
    assert!(
        plan_mixed_quantization_for_aligned_budget(
            &[spec("x", 32, false)],
            &[],
            100,
            false,
            64,
            64
        )
        .is_err()
    );
    assert!(
        plan_mixed_quantization_for_aligned_budget(
            &[spec("x", 32, false)],
            &[true],
            100,
            false,
            65,
            64
        )
        .is_err()
    );
    assert!(matches!(
        plan_mixed_quantization_for_aligned_budget(
            &[spec("huge", usize::MAX, true)],
            &[false],
            usize::MAX,
            false,
            64,
            64
        ),
        Err(TensorError::SizeOverflow)
    ));
}
