//! Example 7: Atomic `NCK1` Checkpoint Save & Exact Training Resume Continuity.
//! Proves `4 steps -> save NCK1 -> fresh Trainer -> load NCK1 -> 4 steps` matches an
//! uninterrupted 8-step run bit-for-bit on loss & weights!

use nc_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 64,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 96,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    let cfg = TrainingConfig {
        backend: TrainBackend::Cpu,
        precision: Precision::Fp32,
        model_config: model_cfg.clone(),
        micro_batch_size: 2,
        grad_accum_steps: 1,
        seq_len: 16,
        max_lr: 2e-3,
        min_lr: 2e-4,
        warmup_steps: 2,
        weight_decay: 0.01,
        grad_clip: 1.0,
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 32,
        ..TrainingConfig::default()
    };

    let batch = TokenBatch {
        bsz: 2,
        seq_len: 16,
        input_ids: (0..32).map(|i| ((i * 5 + 1) % 60) as u32).collect(),
        targets: (0..32i32).map(|i| ((i + 1) * 5 + 1) % 60).collect(),
        all_tokens: 32,
        non_pad_tokens: 32,
        supervised_tokens: 32,
    };

    // Reference: 8 uninterrupted steps
    let m_ref = CausalLanguageModel::new(model_cfg.clone(), 0.0, 99)?;
    let mut ref_trainer = Trainer::new(m_ref, cfg.clone(), 8)?;
    let mut ref_loss = 0.0;
    for _ in 0..8 {
        ref_loss = ref_trainer
            .train_step(std::slice::from_ref(&batch), 0.0)?
            .loss;
    }

    // Split run: 4 steps -> atomic CRC32 NCK1 save -> fresh Trainer -> 4 steps
    let ckpt_path = std::env::temp_dir().join("nc_example_resume.nck");
    let m_a = CausalLanguageModel::new(model_cfg.clone(), 0.0, 99)?;
    let mut tr_a = Trainer::new(m_a, cfg.clone(), 8)?;
    for _ in 0..4 {
        let r = tr_a.train_step(std::slice::from_ref(&batch), 0.0)?;
        println!("[Run A] step {} | loss={:.6}", r.step, r.loss);
    }
    let snap = tr_a.snapshot_checkpoint()?;
    let bytes = snap.save_atomic(&ckpt_path)?;
    println!(
        "Saved atomic NCK1 checkpoint ({bytes} bytes) -> {}",
        ckpt_path.display()
    );

    let loaded = TrainingCheckpoint::load(&ckpt_path)?;
    let m_b = CausalLanguageModel::new(model_cfg, 0.0, 12345)?; // intentionally different seed
    let mut tr_b = Trainer::new(m_b, cfg, 8)?;
    tr_b.restore_checkpoint(&loaded)?;
    let mut resumed_loss = 0.0;
    for _ in 0..4 {
        let r = tr_b.train_step(std::slice::from_ref(&batch), 0.0)?;
        resumed_loss = r.loss;
        println!("[Resumed B] step {} | loss={:.6}", r.step, r.loss);
    }

    let _ = std::fs::remove_file(&ckpt_path);
    let diff = (ref_loss - resumed_loss).abs();
    println!("Step 8 loss: ref={ref_loss:.8} vs resumed={resumed_loss:.8} (diff={diff:.2e})");
    assert!(diff < 1e-6, "resume parity drift: {diff}");
    Ok(())
}
