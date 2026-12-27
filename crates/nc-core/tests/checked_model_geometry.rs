use nc_core::ModelConfig;

#[test]
fn count_includes_gqa_bias_norm_and_untied_embeddings() {
    let cfg = ModelConfig {
        vocab_size: 3,
        d_model: 4,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim_override: Some(4),
        d_ff: 3,
        has_qkv_bias: true,
        has_qk_norm: true,
        tie_embeddings: false,
        ..ModelConfig::default()
    };
    cfg.validate().unwrap();
    // Per layer: 96 attention weights, 8 RMS scales, 36 FFN weights,
    // 16 projection biases, 8 Q/K scales. Global: 24 embeddings + 4 norm.
    assert_eq!(cfg.param_count(), Some(2 * 164 + 28));
}

#[test]
fn zero_heads_do_not_panic_before_validation() {
    for (n_heads, n_kv_heads) in [(0, 1), (1, 0)] {
        let cfg = ModelConfig {
            n_heads,
            n_kv_heads,
            ..ModelConfig::default()
        };
        assert_eq!(cfg.param_count(), None);
        assert!(cfg.validate().is_err());
    }
}

#[test]
fn invalid_sizes_are_rejected_without_wrapping() {
    let base = ModelConfig {
        d_model: 2,
        n_heads: 1,
        n_kv_heads: 1,
        head_dim_override: Some(usize::MAX - 1),
        ..ModelConfig::default()
    };
    for cfg in [
        ModelConfig {
            n_heads: 2,
            ..base.clone()
        },
        ModelConfig {
            has_qkv_bias: true,
            ..base.clone()
        },
        ModelConfig {
            has_qk_norm: true,
            ..base
        },
        ModelConfig {
            n_layers: usize::MAX,
            ..ModelConfig::default()
        },
    ] {
        assert_eq!(cfg.param_count(), None);
        assert!(cfg.validate().is_err());
    }
}

#[test]
fn rope_arithmetic_must_remain_finite() {
    for cfg in [
        ModelConfig {
            rope_scaling_factor: f32::from_bits(1),
            ..ModelConfig::default()
        },
        ModelConfig {
            rope_scaling_factor: 1e-36,
            ..ModelConfig::default()
        },
        ModelConfig {
            max_seq_len: 42,
            rope_scaling_factor: f32::from_bits(35_913_728),
            ..ModelConfig::default()
        },
        ModelConfig {
            rope_theta: f32::from_bits(1),
            ..ModelConfig::default()
        },
    ] {
        assert!(cfg.validate().is_err(), "{cfg:?}");
    }
    ModelConfig {
        rope_scaling_factor: 2.0,
        ..ModelConfig::default()
    }
    .validate()
    .unwrap();
}
