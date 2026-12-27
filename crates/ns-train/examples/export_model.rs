//! Example 8: Zero-Python Model Export Pipeline (`NSK1` -> `NSM1` F32/BF16, `R5M1`, `SafeTensors`).
//! Demonstrates converting a freshly trained Neural Systems ML checkpoint directly into inference-ready
//! artifacts for `nsr` without invoking Python or PyTorch.

use ns_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 128,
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

    let model = CausalLanguageModel::new(model_cfg.clone(), 0.0, 7)?;
    let cfg = TrainingConfig {
        backend: TrainBackend::Cpu,
        precision: Precision::Fp32,
        model_config: model_cfg.clone(),
        micro_batch_size: 1,
        grad_accum_steps: 1,
        seq_len: 16,
        max_lr: 1e-3,
        ..TrainingConfig::default()
    };
    let mut trainer = Trainer::new(model, cfg, 2)?;
    let batch = TokenBatch {
        bsz: 1,
        seq_len: 16,
        input_ids: (1..=16).collect(),
        targets: (2..=17).collect(),
        all_tokens: 16,
        non_pad_tokens: 16,
        supervised_tokens: 16,
    };
    trainer.train_step(&[batch], 0.0)?;

    let out_dir = std::env::temp_dir().join("ns_example_export");
    std::fs::create_dir_all(&out_dir)?;

    let ckpt = trainer.snapshot_checkpoint()?;
    let nsk_path = out_dir.join("model.nsk");
    let nsk_bytes = ckpt.save_atomic(&nsk_path)?;

    let loaded = TrainingCheckpoint::load(&nsk_path)?;
    let nsm_f32 = export_nsm1(
        out_dir.join("model_f32.nsm"),
        &loaded.config,
        &loaded.model_state,
        DType::F32,
    )?;
    let nsm_bf16 = export_nsm1(
        out_dir.join("model_bf16.nsm"),
        &loaded.config,
        &loaded.model_state,
        DType::BF16,
    )?;
    let r5m1 = export_r5m1(
        out_dir.join("model.bin"),
        &loaded.config,
        &loaded.model_state,
    )?;
    let st_dir = out_dir.join("hf");
    let st_bytes = export_safetensors(
        st_dir.join("model.safetensors"),
        &loaded.config,
        &loaded.model_state,
        DType::BF16,
        true,
    )?;

    println!("Exported from {} ({nsk_bytes} bytes):", nsk_path.display());
    println!("  NSM1 FP32        : {nsm_f32} bytes");
    println!("  NSM1 BF16        : {nsm_bf16} bytes");
    println!("  R5M1 FP32 (.bin) : {r5m1} bytes");
    println!("  SafeTensors BF16 : {st_bytes} bytes (+ config.json)");

    let _ = std::fs::remove_dir_all(&out_dir);
    Ok(())
}
