use ns_core::config::{MAX_LINEAR_CONTEXT_STORAGE_BYTES, MAX_LINEAR_CONTEXT_TOKENS};
use ns_core::{ModelArchitecture, ModelConfig};

#[test]
fn explicit_native_linear_plan_preserves_declared_geometry_and_weights() {
    let c = ModelConfig {
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    let (active, bytes) = c
        .linear_context_extension(64, MAX_LINEAR_CONTEXT_STORAGE_BYTES)
        .unwrap();
    assert_eq!(c.max_seq_len, 32);
    assert_eq!(c.rope_scaling_factor, 1.0);
    assert_eq!(active.max_seq_len, 64);
    assert_eq!(active.rope_scaling_factor, 2.0);
    assert_eq!(active.param_count(), c.param_count());
    assert_eq!(active.tensor_count(), c.tensor_count());
    let expected = 64 * 4 * (2 * c.kv_dim() * c.n_layers + c.head_dim() + c.n_heads + 5);
    assert_eq!(bytes, expected);
    assert!(c.linear_context_extension(64, expected - 1).is_err());
    assert!(
        active
            .linear_context_extension(128, MAX_LINEAR_CONTEXT_STORAGE_BYTES)
            .is_err()
    );
}

#[test]
fn bounds_scaling_and_unsupported_geometry_fail_closed() {
    let c = ModelConfig {
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    for target in [0, 32, 129, usize::MAX] {
        assert!(c.linear_context_extension(target, usize::MAX).is_err());
    }
    for incompatible in [
        ModelConfig {
            architecture: ModelArchitecture::Qwen,
            ..c.clone()
        },
        ModelConfig {
            rope_scaling_factor: 2.0,
            ..c.clone()
        },
        ModelConfig {
            sliding_window: Some(16),
            ..c.clone()
        },
        ModelConfig {
            head_dim_override: Some(c.head_dim()),
            ..c.clone()
        },
    ] {
        assert!(
            incompatible
                .linear_context_extension(64, usize::MAX)
                .is_err()
        );
    }
    let too_large = ModelConfig {
        max_seq_len: MAX_LINEAR_CONTEXT_TOKENS,
        ..c.clone()
    };
    assert!(
        too_large
            .linear_context_extension(MAX_LINEAR_CONTEXT_TOKENS + 1, usize::MAX)
            .is_err()
    );
    let high_storage = ModelConfig {
        max_seq_len: 32768,
        ..c
    };
    assert!(
        high_storage
            .linear_context_extension(65536, usize::MAX)
            .is_err()
    );
}

#[test]
fn explicit_unscaled_policy_preserves_original_geometry_and_bounds() {
    use ns_core::config::{ContextExtensionMode, ContextExtensionPolicy};
    let declared = ModelConfig {
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    let policy = ContextExtensionPolicy {
        mode: ContextExtensionMode::UnscaledExtrapolation,
        target: 128,
        storage_budget_bytes: MAX_LINEAR_CONTEXT_STORAGE_BYTES,
    };
    let (active, bytes) = declared.context_extension(policy).unwrap();
    // Not just the same parameter count: all original architecture/rotation
    // metadata is untouched; the execution window alone is extended.
    assert_eq!(
        active,
        ModelConfig {
            max_seq_len: 128,
            ..declared.clone()
        }
    );
    let (legacy, legacy_bytes) = declared
        .linear_context_extension(128, policy.storage_budget_bytes)
        .unwrap();
    assert_eq!(legacy.rope_scaling_factor, 4.0);
    assert_eq!(legacy_bytes, bytes);
    assert_eq!(
        declared
            .context_extension(ContextExtensionPolicy {
                mode: ContextExtensionMode::LinearInterpolation,
                ..policy
            })
            .unwrap(),
        (legacy, legacy_bytes)
    );
    assert!(
        declared
            .context_extension(ContextExtensionPolicy {
                storage_budget_bytes: bytes - 1,
                ..policy
            })
            .is_err()
    );
    for target in [0, 32, 129, usize::MAX] {
        assert!(
            declared
                .context_extension(ContextExtensionPolicy { target, ..policy })
                .is_err()
        );
    }
    for incompatible in [
        ModelConfig {
            architecture: ModelArchitecture::Qwen,
            ..declared.clone()
        },
        ModelConfig {
            rope_scaling_factor: 2.0,
            ..declared.clone()
        },
        ModelConfig {
            sliding_window: Some(16),
            ..declared.clone()
        },
        ModelConfig {
            rope_style: ns_core::RopeStyle::Interleaved,
            ..declared.clone()
        },
    ] {
        assert!(incompatible.context_extension(policy).is_err());
    }
}
