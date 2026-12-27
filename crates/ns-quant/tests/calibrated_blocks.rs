use ns_quant::{calibrated::quantize_q4_0_calibrated, dequantize_q4_0, quantize_q4_0};

fn sse(reference: &[f32], decoded: &[f32]) -> f64 {
    assert_eq!(reference.len(), decoded.len());
    reference
        .iter()
        .zip(decoded)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum()
}

#[test]
fn signed_extremum_can_reduce_error_without_adding_bytes() {
    // All values lie on the true signed quantization grid [-8,7].
    let values: Vec<f32> = (-8..8).cycle().take(32).map(|v| v as f32 * 0.125).collect();
    let old = quantize_q4_0(&values).unwrap();
    let new = quantize_q4_0_calibrated(&values).unwrap();
    assert_eq!(new.len(), old.len());
    assert!(sse(&values, &dequantize_q4_0(&old).unwrap()) > 0.0);
    assert_eq!(sse(&values, &dequantize_q4_0(&new).unwrap()), 0.0);
}

#[test]
fn never_increases_block_reconstruction_error_and_preserves_wire_format() {
    let mut state = 0x7123_902d_u32;
    let mut values = Vec::new();
    for block in 0..129 {
        for i in 0..32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = (state as i32 as f32 / i32::MAX as f32) * if i == 0 { 53.0 } else { 1.0 };
            values.push(value * 2.0_f32.powi(block % 31 - 15));
        }
    }
    let old = dequantize_q4_0(&quantize_q4_0(&values).unwrap()).unwrap();
    let encoded = quantize_q4_0_calibrated(&values).unwrap();
    assert_eq!(encoded, quantize_q4_0_calibrated(&values).unwrap());
    assert_eq!(encoded.len(), 129 * 20);
    let new = dequantize_q4_0(&encoded).unwrap();
    for ((block, a), b) in values.chunks(32).zip(old.chunks(32)).zip(new.chunks(32)) {
        assert!(sse(block, b) <= sse(block, a));
    }
}

#[test]
fn handles_alignment_zeros_extremes_and_rejects_nonfinite_inputs() {
    assert!(quantize_q4_0_calibrated(&[0.0; 31]).is_err());
    assert!(quantize_q4_0_calibrated(&[]).unwrap().is_empty());
    assert_eq!(
        quantize_q4_0_calibrated(&[0.; 32]).unwrap(),
        quantize_q4_0(&[0.; 32]).unwrap()
    );
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(quantize_q4_0_calibrated(&[x; 32]).is_err());
    }
    for x in [f32::MAX, f32::MIN, f32::MIN_POSITIVE, f32::from_bits(1)] {
        let v = dequantize_q4_0(&quantize_q4_0_calibrated(&[x; 32]).unwrap()).unwrap();
        assert!(v.iter().all(|n| n.is_finite()));
    }
}
