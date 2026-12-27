use nc_train::prelude::*;

fn trainer(global: bool) -> CpuTransformerTrainer {
    let model_config = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 16,
        d_model: 8,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 16,
        max_seq_len: 8,
        ..ModelConfig::default()
    };
    let model = CausalLanguageModel::new(model_config.clone(), 0.0, 7).expect("tiny model");
    let cfg = TrainingConfig {
        model_config,
        precision: Precision::Fp16,
        global_token_norm: global,
        grad_clip: 0.0,
        ..TrainingConfig::default()
    };
    CpuTransformerTrainer::new(model, cfg, 8).unwrap()
}

fn batch(mask: bool) -> TokenBatch {
    TokenBatch {
        bsz: 1,
        seq_len: 3,
        input_ids: vec![1, 2, 3],
        targets: if mask { vec![-100; 3] } else { vec![2, 3, 4] },
        all_tokens: 3,
        non_pad_tokens: 3,
        supervised_tokens: if mask { 0 } else { 3 },
    }
}

#[test]
fn masked_microbatches_do_not_dilute_gradient() {
    for global in [false, true] {
        let mut a = trainer(global);
        let mut b = trainer(global);
        let active = batch(false);
        let expected = a.train_step(std::slice::from_ref(&active), 0.0).unwrap();
        let actual = b
            .train_step(&[batch(true), active, batch(true)], 0.0)
            .unwrap();
        assert!(expected.grad_norm.is_finite() && expected.grad_norm > 0.0);
        assert_eq!(actual.grad_norm, expected.grad_norm);
        assert_eq!(actual.loss, expected.loss);
        assert_eq!(actual.supervised_tokens, 3);
        assert_eq!(actual.samples, 3);
    }
}

#[test]
fn no_supervision_does_not_grow_amp_or_advance_optimizer() {
    let mut cpu = trainer(false);
    let initial = cpu.scaler.state();
    let r = cpu.train_step(&[batch(true)], 0.0).unwrap();
    assert!(!r.skipped_overflow);
    assert_eq!(cpu.scaler.state(), initial);
    assert_eq!(cpu.progress.attempted_steps, 1);
    assert_eq!(cpu.progress.skipped_steps, 1);
    assert_eq!(cpu.progress.global_step, 0);
    assert_eq!(cpu.progress.scheduler_step, 0);
}

#[test]
fn malformed_batch_rejected_before_forward() {
    let mut cpu = trainer(true);
    let mut bad = batch(false);
    bad.seq_len = usize::MAX;
    bad.bsz = 2;
    assert!(matches!(
        cpu.train_step(&[bad], 0.0),
        Err(TrainError::Config(_))
    ));
    assert_eq!(cpu.progress.attempted_steps, 0);
}

#[test]
fn false_supervised_token_counts_rejected_by_training_and_evaluation() {
    for global in [false, true] {
        let mut cpu = trainer(global);
        let mut valid = batch(false);
        valid.targets[1] = -100;
        valid.supervised_tokens = 2;
        for wrong in [0, 1, 3] {
            let mut malformed = valid.clone();
            malformed.supervised_tokens = wrong;
            // Include a preceding valid batch: the whole accumulation window
            // must be validated before attempting an update.
            let window = [valid.clone(), malformed];
            assert!(matches!(
                cpu.train_step(&window, 0.0),
                Err(TrainError::Config(_))
            ));
            assert!(cpu.evaluate_detailed(&window).is_err());
        }
        let mut malformed = batch(true);
        malformed.supervised_tokens = 1;
        assert!(
            cpu.train_step(std::slice::from_ref(&malformed), 0.0)
                .is_err()
        );
        assert!(cpu.evaluate_detailed(&[malformed]).is_err());
        assert_eq!(cpu.progress.attempted_steps, 0);
        assert_eq!(cpu.progress.global_step, 0);
        // Positive control: the correct mixed-mask batch must still train.
        let report = cpu.train_step(&[valid], 0.0).unwrap();
        assert_eq!(report.supervised_tokens, 2);
        assert_eq!(report.step, 1);
    }
}

#[test]
fn input_and_target_vocabulary_checked_even_for_masked_batches() {
    let mut cpu = trainer(true);
    let mut invalid_input = batch(true);
    invalid_input.input_ids[0] = 16;
    let mut invalid_target = batch(false);
    invalid_target.targets[0] = 16;
    for malformed in [invalid_input, invalid_target] {
        let window = [batch(false), malformed];
        assert!(cpu.train_step(&window, 0.).is_err());
        assert!(cpu.evaluate_detailed(&window).is_err());
    }
    assert_eq!(cpu.progress.attempted_steps, 0);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_masked_accumulation_windows() {
    let devices = nc_cuda::discover_cuda_devices().expect("query CUDA devices");
    if devices.is_empty() {
        eprintln!("CUDA_MASKED_WINDOW_SKIP no CUDA device");
        return;
    }
    println!("CUDA_MASKED_WINDOW_RUN");
    let m = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 96,
        d_model: 64,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 32,
        ..ModelConfig::default()
    };
    let make = |global| {
        let model = CausalLanguageModel::new(m.clone(), 0.0, 7).unwrap();
        let cfg = TrainingConfig {
            backend: TrainBackend::Cuda,
            model_config: m.clone(),
            precision: Precision::Fp16,
            allow_tf32: false,
            cuda_graphs: false,
            micro_batch_size: 1,
            grad_accum_steps: 3,
            seq_len: 12,
            global_token_norm: global,
            grad_clip: 0.0,
            grad_checkpointing: GradientCheckpointing::Disabled,
            ce_chunk_size: 8,
            max_lr: 0.001,
            min_lr: 0.001,
            warmup_steps: 0,
            lr_schedule: "constant".into(),
            ..TrainingConfig::default()
        };
        let mut t = Trainer::new(model, cfg, 8).unwrap();
        match &mut t.engine {
            TrainerEngine::Cuda(g) => {
                g.scaler = GradScaler::new(true).with_params(128.0, 2.0, 0.5, 2)
            }
            _ => panic!("CUDA was requested but native backend not used"),
        }
        t
    };
    let mb = |masked: bool| TokenBatch {
        bsz: 1,
        seq_len: 12,
        input_ids: (1..=12).collect(),
        targets: if masked {
            vec![-100; 12]
        } else {
            (2..=13).collect()
        },
        all_tokens: 12,
        non_pad_tokens: 12,
        supervised_tokens: if masked { 0 } else { 12 },
    };
    if !make(false).backend_label().contains("cuBLAS=true") {
        eprintln!("CUDA_MASKED_WINDOW_SKIP cuBLAS unavailable");
        return;
    }
    for global in [false, true] {
        let (expected, base) = {
            let mut a = make(global);
            let r = a.train_step(&[mb(false)], 0.).unwrap();
            assert_eq!(r.step, 1, "active-only CUDA step did not update");
            (r, a.snapshot_checkpoint().unwrap())
        };
        let mut b = make(global);
        let mut malformed = mb(false);
        malformed.supervised_tokens = 0;
        assert!(b.train_step(std::slice::from_ref(&malformed), 0.).is_err());
        assert!(b.evaluate_detailed(&[malformed]).is_err());
        assert_eq!(b.global_step(), 0);
        let actual = b.train_step(&[mb(true), mb(false), mb(true)], 0.).unwrap();
        assert_eq!(actual.step, 1);
        assert_eq!(actual.supervised_tokens, 12);
        assert_eq!(actual.samples, 3);
        assert!(!actual.skipped_overflow && !expected.skipped_overflow);
        assert!(expected.grad_norm.is_finite() && expected.grad_norm > 0.);
        assert!(
            (actual.loss - expected.loss).abs() < 1e-5,
            "loss mismatch global={global}"
        );
        assert!(
            (actual.grad_norm - expected.grad_norm).abs() < 5e-4,
            "gradient mismatch global={global}"
        );
        let mixed = b.snapshot_checkpoint().unwrap();
        assert_eq!(mixed.grad_scaler, base.grad_scaler);
        assert_eq!(
            mixed.optimizer_state.global_step,
            base.optimizer_state.global_step
        );
        assert_eq!(
            mixed.model_state.keys().collect::<Vec<_>>(),
            base.model_state.keys().collect::<Vec<_>>()
        );
        for (name, (_, w)) in &mixed.model_state {
            let bw = &base.model_state[name].1;
            assert_eq!(w.len(), bw.len());
            assert!(
                w.iter().zip(bw).all(|(x, y)| (x - y).abs() < 2e-4),
                "weight mismatch {name} global={global}"
            );
        }
        let skip = b.train_step(&[mb(true), mb(true)], 0.).unwrap();
        let after = b.snapshot_checkpoint().unwrap();
        assert_eq!(skip.supervised_tokens, 0);
        assert!(!skip.skipped_overflow);
        assert_eq!(after.grad_scaler, mixed.grad_scaler);
        assert_eq!(after.model_state, mixed.model_state);
        assert_eq!(
            after.optimizer_state.global_step,
            mixed.optimizer_state.global_step
        );
        assert_eq!(after.progress.global_step, mixed.progress.global_step);
        assert_eq!(after.progress.scheduler_step, mixed.progress.scheduler_step);
        assert_eq!(
            after.progress.attempted_steps,
            mixed.progress.attempted_steps + 1
        );
        assert_eq!(
            after.progress.skipped_steps,
            mixed.progress.skipped_steps + 1
        );
        println!(
            "CUDA_MASKED_WINDOW_OK global={global} active_loss={} mixed_loss={} active_grad={} mixed_grad={} zero_window_kept_scaler=true",
            expected.loss, actual.loss, expected.grad_norm, actual.grad_norm
        );
    }
}
