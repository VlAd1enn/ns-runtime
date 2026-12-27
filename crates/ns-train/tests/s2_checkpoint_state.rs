use ns_train::prelude::*;

fn exercise(backend: TrainBackend, eight: bool) {
    let m = ModelConfig {
        vocab_size: 96,
        d_model: 64,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    let cfg = TrainingConfig {
        backend,
        model_config: m.clone(),
        optimizer_8bit: eight,
        precision: Precision::Fp32,
        allow_tf32: false,
        cuda_graphs: false,
        micro_batch_size: 1,
        grad_accum_steps: 1,
        seq_len: 12,
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 8,
        dropout: 0.0,
        warmup_steps: 0,
        lr_schedule: "constant".into(),
        ..TrainingConfig::default()
    };
    let batch = TokenBatch {
        bsz: 1,
        seq_len: 12,
        input_ids: (1..=12).collect(),
        targets: (2..=13).collect(),
        all_tokens: 12,
        non_pad_tokens: 12,
        supervised_tokens: 12,
    };
    let mut source = Trainer::new(
        CausalLanguageModel::new(m.clone(), 0.0, 7).unwrap(),
        cfg.clone(),
        2,
    )
    .unwrap();
    let first = source
        .train_step(std::slice::from_ref(&batch), 0.0)
        .unwrap();
    assert!(first.loss.is_finite() && !first.skipped_overflow);
    let valid = source.snapshot_checkpoint().unwrap();
    assert!(!valid.optimizer_state.params.is_empty());
    drop(source);
    let mut target = Trainer::new(CausalLanguageModel::new(m, 0.0, 123).unwrap(), cfg, 2).unwrap();
    let second = target.train_step(&[batch], 0.0).unwrap();
    assert!(second.loss.is_finite() && !second.skipped_overflow);
    let before = target.snapshot_checkpoint().unwrap();
    assert_ne!(before.model_state, valid.model_state);

    let mut cases = Vec::new();
    let mut bad = valid.clone();
    bad.grad_scaler.scale = 0.0;
    cases.push(bad);
    let mut bad = valid.clone();
    bad.optimizer_state.params[0].exp_avg[0] = f32::NAN;
    cases.push(bad);
    let mut bad = valid.clone();
    bad.optimizer_state.params[0].exp_avg_sq[0] = -1.0;
    cases.push(bad);
    let mut bad = valid.clone();
    bad.optimizer_state.global_step = u64::MAX;
    cases.push(bad);
    let mut bad = valid.clone();
    bad.optimizer_state
        .params
        .push(bad.optimizer_state.params[0].clone());
    cases.push(bad);
    let mut bad = valid.clone();
    bad.progress.attempted_steps = u64::MAX;
    cases.push(bad);
    let mut bad = valid.clone();
    bad.progress.scheduler_step = u64::MAX;
    cases.push(bad);
    let mut bad = valid.clone();
    bad.progress.current_lr = f64::NAN;
    cases.push(bad);
    for corrupt in &cases {
        assert!(target.restore_checkpoint(corrupt).is_err());
        let after = target.snapshot_checkpoint().unwrap();
        assert_eq!(before.model_state, after.model_state);
        assert_eq!(before.optimizer_state, after.optimizer_state);
        assert_eq!(before.grad_scaler, after.grad_scaler);
        assert_eq!(before.progress, after.progress);
    }
    target.restore_checkpoint(&valid).unwrap();
    let restored = target.snapshot_checkpoint().unwrap();
    assert_eq!(restored.model_state, valid.model_state);
    assert_eq!(restored.progress, valid.progress);

    // Explicit weights-only import intentionally disregards corrupt optimizer and scaler state.
    target
        .restore_checkpoint_with_mode(&cases[0], RestoreMode::WeightsOnly)
        .unwrap();
    let weights = target.snapshot_checkpoint().unwrap();
    assert_eq!(weights.model_state, valid.model_state);
    assert_eq!(weights.optimizer_state.global_step, 0);
    assert_eq!(weights.grad_scaler.scale, 1.0);
}

#[test]
fn strict_cpu_invalid_training_state_is_atomic() {
    for eight in [false, true] {
        exercise(TrainBackend::Cpu, eight);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires actual CUDA device and exclusive GPU reservation"]
fn strict_cuda_invalid_training_state_is_atomic() {
    assert!(!ns_cuda::discover_cuda_devices().unwrap().is_empty());
    for eight in [false, true] {
        exercise(TrainBackend::Cuda, eight);
    }
}
