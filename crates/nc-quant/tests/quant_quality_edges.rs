use nc_quant::{compare_logits_quality, f32_to_f16_bits};

#[test]
fn fp16_underflow_rounds_both_signs_to_nearest_even() {
    // At halfway, the even result is signed zero; the very next f32 rounds up.
    let halfway = 2.0_f32.powi(-25);
    for sign in [0_u32, 1_u32 << 31] {
        let sign16 = (sign >> 16) as u16;
        for (delta, expected) in [(0, 0), (1, 1)] {
            let value = f32::from_bits((halfway.to_bits() + delta) | sign);
            assert_eq!(f32_to_f16_bits(value), sign16 | expected);
        }
    }
}

#[test]
fn divergent_distributions_are_not_artificially_capped() {
    let m = compare_logits_quality(&[1000.0, -1000.0], &[-1000.0, 1000.0]);
    assert!((m.kl_divergence - 2000.0).abs() < 1e-8);
    assert!(!m.top1_match);
    assert_eq!(m.top5_overlap, 1.0);
}

#[test]
fn top_five_ties_preserve_original_index_order() {
    let m = compare_logits_quality(&[1.; 8], &[1., 1., 1., 1., 1., 1., 1., 2.]);
    assert!(!m.top1_match);
    assert!((m.top5_overlap - 0.8).abs() < 1e-12);
    let same = compare_logits_quality(&[f32::MAX; 4], &[f32::MAX; 4]);
    assert!(same.top1_match);
    assert_eq!(same.top5_overlap, 1.);
    assert_eq!(same.kl_divergence, 0.);
}
