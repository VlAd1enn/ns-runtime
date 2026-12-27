use ns_core::TensorError;
use ns_quant::{dequantize_q2_0, quantize_q2_0};

#[test]
fn rejects_nonfinite_values_even_in_a_later_otherwise_valid_block() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut weights = [1.0; 64];
        weights[45] = invalid;
        assert!(matches!(
            quantize_q2_0(&weights),
            Err(TensorError::NumericalError(_))
        ));
    }
}

#[test]
fn rejects_finite_inputs_if_the_encoded_minimum_or_scale_would_be_infinite() {
    let mut excessive_range = [-65_504.0; 32];
    excessive_range[31] = 200_000.0;
    for block in [[70_000.0; 32], [-70_000.0; 32], excessive_range] {
        assert!(matches!(
            quantize_q2_0(&block),
            Err(TensorError::NumericalError(_))
        ));
    }
}

#[test]
fn finite_affine_blocks_keep_their_bytes_and_round_trip() {
    // All four codes and the largest finite binary16 scale are legitimate.
    let values = [-65_504.0_f32, 0.0, 65_504.0, 131_008.0];
    let block: [f32; 32] = std::array::from_fn(|i| values[i % 4]);
    let bytes = quantize_q2_0(&block).unwrap();
    assert_eq!(&bytes[..4], &[0xff, 0x7b, 0xff, 0xfb]);
    assert_eq!(&bytes[4..], &[0xe4; 8]);
    assert_eq!(dequantize_q2_0(&bytes).unwrap(), block);
    assert_eq!(quantize_q2_0(&[0.0; 32]).unwrap(), vec![0; 12]);
}
