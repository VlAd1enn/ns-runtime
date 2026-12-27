//! Stage B tests for `nc-nn`:
//! 1. Tiny Transformer single-batch overfit (verifies full end-to-end Transformer forward,
//!    tied embedding/LM-head gradients, AdamW + CosineWithWarmup + grad clipping).
//! 2. Exact state_dict save/load & parameter count validation.
//! 3. Real `RustAI-5M` R5M1 checkpoint loading (when present) and forward sanity.

use std::path::Path;

use nc_autograd::Graph;
use nc_core::{ModelArchitecture, ModelConfig};
use nc_loss::CrossEntropyLoss;
use nc_nn::{CausalLanguageModel, Module};
use nc_optim::{AdamW, AdamWConfig, Optimizer};
use nc_scheduler::{CosineWithWarmup, LrScheduler};

fn tiny_transformer_config() -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 64,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 32,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

#[test]
fn stage_b_tiny_transformer_single_batch_overfit_and_save_reload() {
    let cfg = tiny_transformer_config();
    let mut model = CausalLanguageModel::new(cfg.clone(), 0.0, 42).unwrap();
    let store = model.param_store();
    // Tied embeddings must be counted ONCE
    let expected_params = cfg.vocab_size * cfg.d_model
        + cfg.n_layers
            * (cfg.d_model
                + cfg.d_model * cfg.d_model
                + cfg.kv_dim() * cfg.d_model * 2
                + cfg.d_model * cfg.d_model
                + cfg.d_model
                + cfg.d_ff * cfg.d_model * 3)
        + cfg.d_model;
    assert_eq!(model.num_parameters(), expected_params);

    let tokens: Vec<usize> = vec![
        1, 5, 12, 23, 7, 19, 3, 41, 2, 8, 15, 27, 9, 31, 4, 52, 6, 11, 22, 33, 14, 28, 35, 10, 17,
        29, 44, 13, 21, 38, 18, 25,
    ];
    let bsz = 2usize;
    let seq_len = 15usize;
    let mut inputs = Vec::with_capacity(bsz * seq_len);
    let mut targets = Vec::with_capacity(bsz * seq_len);
    for b in 0..bsz {
        let row = &tokens[b * 16..(b + 1) * 16];
        inputs.extend_from_slice(&row[..seq_len]);
        for &t in &row[1..=seq_len] {
            targets.push(t as i64);
        }
    }

    let loss_fn = CrossEntropyLoss::default();
    let mut opt = AdamW::new(AdamWConfig {
        lr: 1.5e-2,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.01,
        decoupled_weight_decay: true,
    });
    let mut sched = CosineWithWarmup::new(1.5e-2, 1e-3, 5, 60);

    let mut loss0 = 0.0f32;
    let mut loss_final = 0.0f32;
    for step in 0..60 {
        let lr = sched.lr_at(step);
        opt.set_lr(lr);
        let g = Graph::new();
        let logits = model.forward(&g, &inputs, bsz, seq_len).unwrap();
        let (loss, valid) = loss_fn.forward(&logits, &targets).unwrap();
        assert_eq!(valid, bsz * seq_len);
        let lv = loss.item().unwrap();
        if step == 0 {
            loss0 = lv;
        }
        loss_final = lv;
        let grads = loss.backward().unwrap();
        store.accumulate_from(&grads, 1.0);
        let _gn = store.clip_grad_norm(1.0);
        opt.step(&store);
        opt.zero_grad(&store);
        sched.step();
    }

    assert!(
        loss_final < 0.08 && loss_final < loss0 * 0.05,
        "Tiny Transformer failed to overfit: {loss0:.4} -> {loss_final:.4}"
    );

    // Save state_dict -> fresh model -> eval() logits must match bit-for-bit!
    model.eval();
    let sd = model.state_dict();
    let mut reloaded = CausalLanguageModel::new(cfg, 0.0, 999).unwrap();
    reloaded.load_state_dict(&sd).unwrap();
    reloaded.eval();

    let g1 = Graph::inference_mode();
    let l1 = model
        .forward(&g1, &inputs, bsz, seq_len)
        .unwrap()
        .data_vec();
    let g2 = Graph::inference_mode();
    let l2 = reloaded
        .forward(&g2, &inputs, bsz, seq_len)
        .unwrap()
        .data_vec();
    assert_eq!(l1, l2);
}

#[test]
fn load_real_rustai_5m_r5m1_checkpoint_if_present() {
    let candidates = [
        Path::new("../rust-ai-5m/checkpoints/rust_ai_5m.bin"),
        Path::new("../../../rust-ai-5m/checkpoints/rust_ai_5m.bin"),
    ];
    let Some(p) = candidates.into_iter().find(|c| c.exists()) else {
        return;
    };
    let mut model = CausalLanguageModel::from_r5m1(p, 0.0, 123).unwrap();
    model.eval();
    assert_eq!(model.config.d_model, 192);
    assert_eq!(model.config.n_layers, 10);
    assert_eq!(model.num_parameters(), 5_029_824);

    let g = Graph::inference_mode();
    let logits = model.forward(&g, &[1, 42, 100, 7], 1, 4).unwrap();
    assert_eq!(logits.shape(), vec![1, 4, model.config.vocab_size]);
    assert!(logits.data_vec().iter().all(|v| v.is_finite()));
}
