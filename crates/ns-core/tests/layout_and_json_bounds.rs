use ns_core::{JsonValue, Layout, Shape, TensorError};

#[test]
fn right_aligned_broadcast_preserves_zero_extents_and_scalar_identity() {
    let a = Shape::from([0, 3]);
    let b = Shape::from([4, 1, 1]);
    let expected = Shape::from([4, 0, 3]);
    assert_eq!(a.broadcast_with(&b), Ok(expected.clone()));
    assert_eq!(b.broadcast_with(&a), Ok(expected));
    assert_eq!(a.broadcast_with(&Shape::scalar()), Ok(a.clone()));
    assert_eq!(Shape::scalar().broadcast_with(&a), Ok(a.clone()));
    assert!(matches!(
        a.broadcast_with(&Shape::from([2, 1])),
        Err(TensorError::BroadcastError { .. })
    ));
}

#[test]
fn extreme_empty_shapes_are_zero_volume_in_any_axis_order() {
    for dims in [[usize::MAX, 2, 0], [usize::MAX, 0, 2], [0, usize::MAX, 2]] {
        let layout = Layout::contiguous(dims).unwrap();
        assert_eq!(layout.numel(), Ok(0));
        assert_eq!(layout.required_storage_elements(), Ok(0));
        assert!(layout.is_contiguous());
        assert!(layout.linear_offset(&[0, 0, 0]).is_err());
        assert_eq!(layout.reshape([0]).unwrap().numel(), Ok(0));
    }
}

#[test]
fn zero_stride_views_still_require_a_representable_logical_size() {
    let scalar = Layout::contiguous(Shape::scalar()).unwrap();
    assert_eq!(
        scalar.broadcast_to(&Shape::from([usize::MAX, 2])),
        Err(TensorError::SizeOverflow)
    );
    let bounded = scalar.broadcast_to(&Shape::from([usize::MAX])).unwrap();
    assert_eq!(bounded.numel(), Ok(usize::MAX));
    assert_eq!(bounded.required_storage_elements(), Ok(1));
    assert_eq!(bounded.linear_offset(&[usize::MAX - 1]), Ok(0));
}

#[test]
fn unicode_escapes_require_exactly_four_ascii_hex_digits() {
    for bad in [r#""\u+012""#, r#""\u1é界""#, r#""\u12""#] {
        assert!(JsonValue::parse(bad).is_err());
    }
    let good = JsonValue::parse(r#""\u00Af\uD83e\uDD80""#).unwrap();
    assert_eq!(good.as_str(), Some("\u{00af}\u{1f980}"));
}

#[test]
fn integer_accessors_reject_fractional_and_rounded_upper_bounds() {
    for input in ["1.5", "-1.5", "0.01"] {
        let value = JsonValue::parse(input).unwrap();
        assert_eq!(value.as_i64(), None);
        assert_eq!(value.as_u64(), None);
    }
    assert_eq!(JsonValue::Float(i64::MAX as f64).as_i64(), None);
    assert_eq!(JsonValue::Float(u64::MAX as f64).as_u64(), None);
    assert_eq!(JsonValue::Float(i64::MIN as f64).as_i64(), Some(i64::MIN));
    assert_eq!(JsonValue::Float(42.0).as_usize(), Some(42));
    assert_eq!(JsonValue::Int(i64::MAX).as_i64(), Some(i64::MAX));
}
