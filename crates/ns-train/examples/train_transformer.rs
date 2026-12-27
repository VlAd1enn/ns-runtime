//! Stage B Example 4: Training a Small Causal Language Model (`Transformer` + GQA + RoPE + SwiGLU)
//! using the unified high-level `Trainer` API (automatically uses CUDA on NVIDIA GPUs or CPU).

use ns_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 128,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 176,
        max_seq_len: 64,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    let model = CausalLanguageModel::new(model_cfg.clone(), 0.0, 42)?;
    let cfg = TrainingConfig {
        run_name: "tiny_transformer_example".into(),
        backend: TrainBackend::Auto,
        precision: Precision::Fp32,
        allow_tf32: false,
        model_config: model_cfg,
        micro_batch_size: 2,
        grad_accum_steps: 1,
        seq_len: 32,
        max_lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 5,
        weight_decay: 0.01,
        grad_clip: 1.0,
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 64,
        ..TrainingConfig::default()
    };

    let total_steps = 40u64;
    let mut trainer = Trainer::new(model, cfg, total_steps)?;
    println!("Active backend: {}", trainer.backend_label());

    // Deterministic repeating sequence batch (B=2, S=32)
    let mut input_ids = Vec::with_capacity(64);
    let mut targets = Vec::with_capacity(64);
    for b in 0..2u32 {
        for t in 0..32u32 {
            let tok = ((t * 3 + b * 7) % 120) + 1;
            let next_tok = (((t + 1) * 3 + b * 7) % 120) + 1;
            input_ids.push(tok);
            targets.push(next_tok as i32);
        }
    }
    let batch = TokenBatch {
        bsz: 2,
        seq_len: 32,
        input_ids,
        targets,
        all_tokens: 64,
        non_pad_tokens: 64,
        supervised_tokens: 64,
    };

    let mut first_loss = 0.0f64;
    let mut last_loss = 0.0f64;
    for step in 1..=total_steps {
        let rep = trainer.train_step(std::slice::from_ref(&batch), 0.0)?;
        if step == 1 {
            first_loss = rep.loss;
        }
        last_loss = rep.loss;
        if step == 1 || step % 10 == 0 {
            println!(
                "step {:>2}/{total_steps} | loss={:.4} | grad_norm={:.3} | tok/s={:.0}",
                rep.step,
                rep.loss,
                rep.grad_norm,
                rep.all_tok_per_sec()
            );
        }
    }

    assert!(
        last_loss < first_loss * 0.25,
        "expected strong loss reduction ({first_loss:.4} -> {last_loss:.4})"
    );
    println!("Tiny Transformer overfit succeeded ({first_loss:.4} -> {last_loss:.4}).");
    Ok(())
}
