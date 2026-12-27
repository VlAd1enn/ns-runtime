use ns_attention::RopeCache;
use ns_core::ModelConfig;

#[test]
fn interpolated_position_beyond_declared_has_expected_angles() {
    let base = ModelConfig {
        d_model: 8,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 16,
        n_layers: 1,
        vocab_size: 32,
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    let (cfg, _) = base.linear_context_extension(64, 1024 * 1024).unwrap();
    let declared = RopeCache::new(&base).unwrap();
    let active = RopeCache::new(&cfg).unwrap();
    assert!(declared.slice_at(48).is_err());
    assert_eq!(active.max_seq_len(), 64);
    assert_eq!(active.slice_at(48).unwrap(), declared.slice_at(24).unwrap());
    // Odd positions use fractional, not integer-divided, interpolation.
    let (cos, sin) = active.slice_at(49).unwrap();
    for i in 0..cfg.head_dim() / 2 {
        let angle = (49.0 / 2.0) / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim() as f32);
        assert!((cos[i] - angle.cos()).abs() < 1e-6);
        assert!((sin[i] - angle.sin()).abs() < 1e-6);
    }
    assert!(active.slice_at(64).is_err());
}

#[test]
fn rope_table_overflow_rejected_without_allocation() {
    let cfg = ModelConfig {
        max_seq_len: usize::MAX,
        ..ModelConfig::default()
    };
    assert!(RopeCache::new(&cfg).is_err());
}

#[test]
fn unscaled_extrapolation_retains_every_original_rotation_and_extends_absolute_positions() {
    use ns_core::config::{ContextExtensionMode, ContextExtensionPolicy};
    let base = ModelConfig {
        d_model: 16,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 32,
        n_layers: 1,
        vocab_size: 32,
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    let (extended, _) = base
        .context_extension(ContextExtensionPolicy {
            mode: ContextExtensionMode::UnscaledExtrapolation,
            target: 128,
            storage_budget_bytes: 1 << 20,
        })
        .unwrap();
    let original = RopeCache::new(&base).unwrap();
    let extrapolated = RopeCache::new(&extended).unwrap();
    // Every declared position and every half-head frequency compares exactly.
    for position in 0..base.max_seq_len {
        assert_eq!(
            original.slice_at(position).unwrap(),
            extrapolated.slice_at(position).unwrap()
        );
    }
    assert!(original.slice_at(32).is_err());
    for position in [32, 63, 127] {
        let (cos, sin) = extrapolated.slice_at(position).unwrap();
        for i in 0..base.head_dim() / 2 {
            // Independent f64 reference for the same absolute phase, allowing
            // only normal rounding from native f32 frequency/angle arithmetic.
            let phase = (position as f64)
                / f64::from(base.rope_theta).powf(2.0 * (i as f64) / base.head_dim() as f64);
            assert!((f64::from(cos[i]) - phase.cos()).abs() < 2e-6);
            assert!((f64::from(sin[i]) - phase.sin()).abs() < 2e-6);
        }
    }
    assert!(extrapolated.slice_at(128).is_err());
}
