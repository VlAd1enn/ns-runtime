//! Comprehensive unit tests for `nc-core`:
//! DType, Shape/Layout/Strides, ModelConfig validation, and RFC-8259 JsonValue parser.

use nc_core::{DType, JsonValue, Layout, ModelArchitecture, ModelConfig, Shape, json_escape};

#[test]
fn shape_broadcast_and_strides_edge_cases() {
    let a = Shape::new([2, 1, 4]);
    let b = Shape::new([3, 4]);
    assert_eq!(a.broadcast_with(&b).unwrap().dims(), &[2, 3, 4]);

    let scalar = Shape::scalar();
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.numel().unwrap(), 1);
    assert_eq!(a.broadcast_with(&scalar).unwrap().dims(), &[2, 1, 4]);

    // Overflowing numel caught
    assert!(Shape::new([usize::MAX / 2, 4]).numel().is_err());

    // Invalid permute rejected
    let l = Layout::contiguous([2, 3, 4]).unwrap();
    assert!(l.permute(&[0, 0, 1]).is_err());
    assert!(l.permute(&[0, 1]).is_err());
    assert!(l.transpose(0, 5).is_err());
    assert!(l.slice(0, 2, 1).is_err());
    assert!(l.slice(0, 0, 3).is_err());
}

#[test]
fn model_config_validation_rejects_all_invalid_combos() {
    let valid = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 1000,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 256,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };
    valid.validate().unwrap();
    assert_eq!(valid.head_dim(), 16);
    assert_eq!(valid.kv_dim(), 32);
    assert_eq!(valid.kv_groups(), 2);

    let mut bad = valid.clone();
    bad.vocab_size = 0;
    assert!(bad.validate().is_err());

    let mut bad2 = valid.clone();
    bad2.n_heads = 3; // 64 % 3 != 0
    assert!(bad2.validate().is_err());

    let mut bad3 = valid.clone();
    bad3.n_kv_heads = 3; // 4 % 3 != 0
    assert!(bad3.validate().is_err());

    let mut bad4 = valid.clone();
    bad4.d_model = 12; // head_dim = 3 (odd -> invalid for RoPE!)
    assert!(bad4.validate().is_err());

    let mut bad5 = valid;
    bad5.rope_theta = -1.0;
    assert!(bad5.validate().is_err());
}

#[test]
fn dtype_metadata_and_overflow_checks() {
    assert!(DType::F32.is_float());
    assert!(DType::F16.is_float());
    assert!(DType::BF16.is_float());
    assert!(!DType::I8.is_float());
    assert!(DType::Q8_0.is_quantized());
    assert!(DType::Q4_0.is_quantized());
    assert!(!DType::F16.is_quantized());
    assert_eq!(DType::F32.element_bytes(), Some(4));
    assert_eq!(DType::Q8_0.element_bytes(), None);
    assert!(DType::F32.storage_bytes(usize::MAX).is_err());
}

#[test]
fn json_parser_rfc8259_edge_cases_and_escaping() {
    // Surrogate pair (U+1F680 🚀 = \uD83D\uDE80), scientific notation, negative zero, nested arrays
    let raw =
        r#"{"emoji":"\uD83D\uDE80","neg":-42,"sci":1.25e-3,"arr":[true,false,null,[]],"obj":{}}"#;
    let v = JsonValue::parse(raw).unwrap();
    assert_eq!(v.get("emoji").unwrap().as_str(), Some("🚀"));
    assert_eq!(v.get("neg").unwrap().as_i64(), Some(-42));
    assert!(v.get("neg").unwrap().as_usize().is_none());
    assert!((v.get("sci").unwrap().as_f64().unwrap() - 0.00125).abs() < 1e-9);
    assert_eq!(v.get("arr").unwrap().as_array().unwrap().len(), 4);
    assert!(matches!(
        v.get("arr").unwrap().as_array().unwrap()[2],
        JsonValue::Null
    ));

    // Malformed cases
    assert!(JsonValue::parse("").is_err());
    assert!(JsonValue::parse("{trailing}").is_err());
    assert!(JsonValue::parse("123 456").is_err());
    assert!(JsonValue::parse(r#"{"a":1,}"#).is_err());
    assert!(JsonValue::parse(r#""\uD83D""#).is_err()); // lone high surrogate
    assert!(JsonValue::parse(r#""\uDC00""#).is_err()); // lone low surrogate
    assert!(JsonValue::parse("01").is_err()); // leading zero forbidden in RFC-8259

    // Escape roundtrip
    let nasty = "line1\n\"quote\"\\slash\t\x08\x0c\x01";
    let wrapped = format!("\"{}\"", json_escape(nasty));
    let parsed = JsonValue::parse(&wrapped).unwrap();
    assert_eq!(parsed.as_str(), Some(nasty));
}
