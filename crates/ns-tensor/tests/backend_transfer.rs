//! Backend hand-off must preserve encodings without alignment-dependent casts.
use ns_core::{DType, TensorError};
use ns_tensor::Tensor;

#[test]
fn raw_slice_uses_the_logical_byte_window() {
    let source = Tensor::from_raw_bytes(&[1, 2, 3, 4, 5, 6, 7, 8], [2, 2], DType::F16).unwrap();
    let row = source.slice(0, 1, 2).unwrap();
    let bytes = row.as_raw_bytes().unwrap();
    assert_eq!(bytes, &[5, 6, 7, 8]);
    assert_eq!(bytes.as_ptr(), source.storage().as_bytes()[4..].as_ptr());
    assert_eq!(row.contiguous().unwrap().as_raw_bytes().unwrap(), bytes);
}

#[test]
fn transposed_dense_encodings_are_bit_exact() {
    for dtype in [
        DType::U8,
        DType::I8,
        DType::F16,
        DType::BF16,
        DType::I16,
        DType::F32,
        DType::I32,
        DType::U32,
    ] {
        let w = dtype.element_bytes().unwrap();
        let bytes: Vec<u8> = (0..6 * w).map(|i| (i * 13 + 251) as u8).collect();
        let input = Tensor::from_raw_bytes(&bytes, [2, 3], dtype).unwrap();
        let view = input.transpose(0, 1).unwrap();
        assert!(matches!(
            view.as_raw_bytes(),
            Err(TensorError::NonContiguous)
        ));
        let copied = view.contiguous().unwrap();
        let expected: Vec<u8> = [0, 3, 1, 4, 2, 5]
            .into_iter()
            .flat_map(|i| bytes[i * w..(i + 1) * w].iter().copied())
            .collect();
        assert_eq!(copied.dtype(), dtype);
        assert_eq!(copied.shape().dims(), &[3, 2]);
        assert_eq!(copied.as_raw_bytes().unwrap(), expected);
    }
}

#[test]
fn packed_raw_views_require_complete_blocks() {
    let dtype = DType::GgufQ4_0;
    let bytes: Vec<u8> = (0..36).collect();
    let input = Tensor::from_raw_bytes(&bytes, [64], dtype).unwrap();
    let aligned = input.slice(0, 32, 64).unwrap();
    assert_eq!(aligned.as_raw_bytes().unwrap(), &bytes[18..]);
    assert_eq!(
        aligned.contiguous().unwrap().as_raw_bytes().unwrap(),
        &bytes[18..]
    );
    for (a, b) in [(1, 33), (0, 31)] {
        let invalid = input.slice(0, a, b).unwrap();
        assert!(matches!(
            invalid.as_raw_bytes(),
            Err(TensorError::InvalidQuantBlockAlignment { .. })
        ));
        assert!(invalid.contiguous().is_err());
    }
}

#[test]
fn broadcast_and_empty_views_preserve_dtype() {
    let src = Tensor::from_raw_bytes(&[1, 255, 2, 254], [1, 2], DType::BF16).unwrap();
    let copied = src.broadcast_to([2, 2]).unwrap().contiguous().unwrap();
    assert_eq!(
        copied.as_raw_bytes().unwrap(),
        &[1, 255, 2, 254, 1, 255, 2, 254]
    );
    let empty = src.slice(1, 2, 2).unwrap().contiguous().unwrap();
    assert_eq!(empty.dtype(), DType::BF16);
    assert!(empty.as_raw_bytes().unwrap().is_empty());
}
