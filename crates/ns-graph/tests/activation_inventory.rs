use ns_amp::Precision;
use ns_core::ModelConfig;
use ns_graph::{GradientCheckpointing, estimate_transformer_training_vram_v3};

/// Independent field-by-field allocation inventory, not a measured device high-water mark.
#[test]
fn checkpoint_activation_estimate_matches_cuda_slot_inventory() {
    let tokens = 2 * 7;
    for layers in [0, 1, 5, 6] {
        let cfg = ModelConfig {
            n_layers: layers,
            d_model: 48,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 80,
            head_dim_override: Some(10),
            ..ModelConfig::default()
        };
        for policy in [
            GradientCheckpointing::Disabled,
            GradientCheckpointing::EveryBlock,
            GradientCheckpointing::EveryNBlocks(0),
            GradientCheckpointing::EveryNBlocks(1),
            GradientCheckpointing::EveryNBlocks(2),
            GradientCheckpointing::EveryNBlocks(8),
        ] {
            for (precision, act_bytes) in [
                (Precision::Fp32, 4),
                (Precision::Fp16, 2),
                (Precision::Bf16, 2),
            ] {
                // LayerActSlot::alloc: x_norm, rstd1, q, k, v, attn_out,
                // lse, h1, ffn_norm, rstd2, gate, up, swiglu_out.
                let slot: usize = [
                    (48, act_bytes),
                    (1, 4),
                    (40, act_bytes),
                    (20, act_bytes),
                    (20, act_bytes),
                    (40, act_bytes),
                    (4, 4),
                    (48, 4),
                    (48, act_bytes),
                    (1, 4),
                    (80, act_bytes),
                    (80, act_bytes),
                    (80, act_bytes),
                ]
                .iter()
                .map(|(width, bytes)| tokens * width * bytes)
                .sum();
                let mut expected = tokens * (48 * act_bytes + 4); // final norm_out + rstd
                let mut recompute = false;
                for i in 0..=layers {
                    expected += tokens * 48 * 4; // residual stream, including final block output
                    if i < layers {
                        let keep = match policy {
                            GradientCheckpointing::Disabled => true,
                            GradientCheckpointing::EveryBlock => false,
                            GradientCheckpointing::EveryNBlocks(n) => i.is_multiple_of(n.max(1)),
                        };
                        if keep {
                            expected += slot;
                        } else {
                            recompute = true;
                        }
                    }
                }
                if recompute {
                    expected += slot;
                }
                let estimate = estimate_transformer_training_vram_v3(
                    &cfg,
                    precision,
                    2,
                    7,
                    policy,
                    3,
                    false,
                    1 << 30,
                );
                assert_eq!(
                    estimate.activations_bytes, expected as u64,
                    "layers={layers} {policy:?} {precision:?}"
                );
            }
        }
    }
}
