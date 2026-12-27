//! Comprehensive unit & boundary tests for `nc-quant`:
//! IEEE 754 FP16/BF16 special values, subnormals, RNE ties,
//! Q8_0/Q4_0 edge cases, fused dot parity, and error handling.

use nc_quant::{
    bf16_bits_to_f32, dequantize_bf16, dequantize_f16, dequantize_q4_0, dequantize_q8_0,
    dot_bf16_f32_scalar, dot_f16_f32_scalar, dot_q4_0_f32_scalar, dot_q8_0_f32_scalar,
    evaluate_quant_error, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, quantize_bf16,
    quantize_f16, quantize_q4_0, quantize_q8_0,
};

#[test]
fn f16_special_values_signed_zero_inf_nan_overflow() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());

    // Overflow -> signed Inf
    assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
    assert_eq!(f32_to_f16_bits(-100_000.0), 0xFC00);
    assert!(f16_bits_to_f32(0x7C00).is_infinite() && f16_bits_to_f32(0x7C00).is_sign_positive());
    assert!(f16_bits_to_f32(0xFC00).is_infinite() && f16_bits_to_f32(0xFC00).is_sign_negative());

    // Underflow -> signed zero
    assert_eq!(f32_to_f16_bits(1e-12), 0x0000);
    assert_eq!(f32_to_f16_bits(-1e-12), 0x8000);

    // NaN preserved
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
}

#[test]
fn f16_subnormals_and_max_normal_exact() {
    // Smallest positive f16 subnormal is 2^-24 (bits = 0x0001)
    let min_sub = 2.0f32.powi(-24);
    assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
    assert_eq!(f16_bits_to_f32(0x0001), min_sub);

    // Largest f16 subnormal: 0x03FF = 1023 * 2^-24
    let max_sub = 1023.0f32 * 2.0f32.powi(-24);
    assert_eq!(f32_to_f16_bits(max_sub), 0x03FF);
    assert_eq!(f16_bits_to_f32(0x03FF), max_sub);

    // Smallest normal: 2^-14 (0x0400)
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-14)), 0x0400);
    assert_eq!(f16_bits_to_f32(0x0400), 2.0f32.powi(-14));

    // Max finite f16: 65504.0 (0x7BFF)
    assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
    assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
}

#[test]
fn f16_round_to_nearest_even_ties() {
    // 1.0 = 0x3C00 (even mantissa 0), ulp = 2^-10. Halfway 1.0 + 2^-11 must round to even (0x3C00).
    let half_ulp = 2.0f32.powi(-11);
    assert_eq!(f32_to_f16_bits(1.0 + half_ulp), 0x3C00);
    // 1.0 + 2^-10 = 0x3C01 (odd mantissa 1). Halfway 1.0 + 3*2^-11 must round UP to even (0x3C02).
    assert_eq!(f32_to_f16_bits(1.0 + 3.0 * half_ulp), 0x3C02);
}

#[test]
fn bf16_special_values_and_rne_ties() {
    assert_eq!(
        bf16_bits_to_f32(f32_to_bf16_bits(0.0)).to_bits(),
        0.0f32.to_bits()
    );
    assert_eq!(
        bf16_bits_to_f32(f32_to_bf16_bits(-0.0)).to_bits(),
        (-0.0f32).to_bits()
    );
    assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::INFINITY)).is_infinite());
    assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NEG_INFINITY)).is_infinite());
    assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());
    // Large exponent preserved in BF16 (unlike F16!)
    let big = 1e30f32;
    let rt = bf16_bits_to_f32(f32_to_bf16_bits(big));
    assert!((rt - big).abs() / big < 0.01);
}

#[test]
fn q8_and_q4_zero_constant_and_extreme_blocks() {
    // All zeros must produce zero scale and exact zeros (no NaN from 0/0!)
    let zeros = vec![0.0f32; 64];
    let q8z = quantize_q8_0(&zeros).unwrap();
    let dq8z = dequantize_q8_0(&q8z).unwrap();
    assert!(dq8z.iter().all(|&v| v == 0.0));

    let q4z = quantize_q4_0(&zeros).unwrap();
    let dq4z = dequantize_q4_0(&q4z).unwrap();
    assert!(dq4z.iter().all(|&v| v == 0.0));

    // Negative constant block
    let negs = vec![-3.5f32; 32];
    let dq8n = dequantize_q8_0(&quantize_q8_0(&negs).unwrap()).unwrap();
    assert!(dq8n.iter().all(|&v| (v + 3.5).abs() < 0.05));

    // Tiny scale block
    let tiny = vec![1e-18f32; 32];
    let dq8t = dequantize_q8_0(&quantize_q8_0(&tiny).unwrap()).unwrap();
    assert!(dq8t.iter().all(|v| v.is_finite()));
}

#[test]
fn fused_quantized_dots_exactly_match_dequantized_dots() {
    let w: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 2.5).collect();
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.19).cos() * 1.3).collect();

    let f16b = quantize_f16(&w);
    let df16 = dequantize_f16(&f16b).unwrap();
    let ref_f16: f32 = df16.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    assert!((dot_f16_f32_scalar(&f16b, &x) - ref_f16).abs() < 1e-4);

    let bf16b = quantize_bf16(&w);
    let dbf16 = dequantize_bf16(&bf16b).unwrap();
    let ref_bf16: f32 = dbf16.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    assert!((dot_bf16_f32_scalar(&bf16b, &x) - ref_bf16).abs() < 1e-4);

    let q8b = quantize_q8_0(&w).unwrap();
    let dq8 = dequantize_q8_0(&q8b).unwrap();
    let ref_q8: f32 = dq8.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    assert!((dot_q8_0_f32_scalar(&q8b, &x) - ref_q8).abs() < 1e-4);

    let q4b = quantize_q4_0(&w).unwrap();
    let dq4 = dequantize_q4_0(&q4b).unwrap();
    let ref_q4: f32 = dq4.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    assert!((dot_q4_0_f32_scalar(&q4b, &x) - ref_q4).abs() < 1e-4);
}

#[test]
fn quant_rejects_unaligned_and_truncated_buffers() {
    assert!(quantize_q8_0(&[1.0; 31]).is_err());
    assert!(quantize_q4_0(&[1.0; 33]).is_err());
    assert!(dequantize_f16(&[0u8; 3]).is_err());
    assert!(dequantize_bf16(&[0u8; 5]).is_err());
    assert!(dequantize_q8_0(&[0u8; 35]).is_err());
    assert!(dequantize_q4_0(&[0u8; 19]).is_err());
}

#[test]
fn evaluate_quant_error_edge_cases() {
    let empty = evaluate_quant_error(&[], &[]);
    assert_eq!(empty.max_abs_error, 0.0);
    assert!(empty.sqnr_db.is_infinite());

    let same = evaluate_quant_error(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]);
    assert_eq!(same.max_abs_error, 0.0);
    assert!(same.sqnr_db.is_infinite());

    let diff = evaluate_quant_error(&[1.0, 2.0], &[1.1, 1.8]);
    assert!((diff.max_abs_error - 0.2).abs() < 1e-5);
    assert!((diff.mean_abs_error - 0.15).abs() < 1e-5);
    assert!(diff.sqnr_db > 10.0 && diff.sqnr_db < 30.0);
}
