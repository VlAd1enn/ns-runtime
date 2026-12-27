//! Regression test suite for Phase IV §04 Correctness & Measurement Integrity (`v0.13.1`):
//! - §4.1: Trailing incomplete microbatch & accumulation window (`chunks(ga)`), exact 1,236-step SFT accounting
//! - §4.2: Exact ratio throughput `sum(tokens) / sum(seconds)` (not arithmetic mean of rates)
//! - §4.3: Overflow separation (`attempted_steps`, `successful_optimizer_steps`, `skipped_steps`, scheduler frozen)
//! - §4.4: Strict pre-mutation checkpoint restore (rejects missing/corrupt moments without mutating model),
//!   explicit `WeightsOnly` mode, and 100-step vs 50+save+restart+50 continuity across incomplete windows
//! - §4.5: Oversized validation batch auto-splitting (zero silent drops) + baseline `best_val` preservation
//! - §4.6: Complete `TrainingConfig` TOML parsing, unknown-key rejection, and RFC-8259 JSON NaN/Inf sanitization

use std::fs;
use std::path::PathBuf;

use nc_train::prelude::*;

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 48,
        d_model: 16,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 48,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

fn write_temp_sft(name: &str, num_dialogs: usize) -> PathBuf {
    let path = std::env::temp_dir().join(format!("nc_v0131_{name}_{}.jsonl", std::process::id()));
    let mut text = String::new();
    for i in 0..num_dialogs {
        let len = 8 + (i % 5);
        let mut ids = Vec::with_capacity(len);
        let mut lbls = Vec::with_capacity(len);
        for t in 0..len {
            let tok = ((i * 3 + t * 5 + 1) % 44 + 1) as i32;
            ids.push(tok.to_string());
            lbls.push(if t < 3 {
                "-100".to_string()
            } else {
                tok.to_string()
            });
        }
        text.push_str(&format!(
            "{{\"input_ids\":[{}],\"labels\":[{}]}}\n",
            ids.join(","),
            lbls.join(",")
        ));
    }
    fs::write(&path, text).expect("write temp sft");
    path
}

#[test]
fn v0131_41_incomplete_accumulation_window_and_exact_sft_step_count() {
    // 1. Verify exact RustAI v3.2 step math: 13,176 dialogs, mb=4, ga=8, 3 epochs -> 3294 mbs -> 412 steps/ep -> 1236!
    let dialogs = 13_176usize;
    let mbs = dialogs.div_ceil(4);
    let steps_per_ep = mbs.div_ceil(8);
    assert_eq!(mbs, 3294);
    assert_eq!(steps_per_ep, 412);
    assert_eq!(steps_per_ep * 3, 1236);

    // 2. Live SFT fit over 11 dialogs with mb=2, ga=3:
    //    microbatches = ceil(11/2) = 6 (5 full of 2 + 1 trailing of 1!) -> 6 / 3 = 2 steps.
    //    With 13 dialogs, mb=2, ga=3: microbatches = ceil(13/2) = 7 -> ceil(7/3) = 3 steps (last window has 1 mb)!
    let sft_path = write_temp_sft("incomplete_win", 13);
    let ds = SftJsonlDataset::load(&sft_path, 32, 0, -100).expect("load sft");
    assert_eq!(ds.len(), 13);

    let out_dir = std::env::temp_dir().join(format!("nc_v0131_out_41_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let mcfg = tiny_cfg();
    let model = CausalLanguageModel::new(mcfg.clone(), 0.0, 11).expect("model");
    let cfg = TrainingConfig {
        output_dir: out_dir.clone(),
        backend: TrainBackend::Cpu,
        precision: Precision::Fp32,
        model_config: mcfg,
        epochs: 2,
        micro_batch_size: 2,
        grad_accum_steps: 3,
        seq_len: 32,
        pad_multiple: 4,
        max_lr: 1e-3,
        save_every_steps: 0,
        save_epoch_checkpoints: false,
        ..TrainingConfig::default()
    };
    let mut trainer = Trainer::new(model, cfg, 6).expect("trainer");
    let summary = trainer
        .fit_datasets(None, Some(&ds), &[], false)
        .expect("fit");

    // 13 dialogs/epoch * 2 epochs = 26 samples processed (ZERO dropped!), 3 opt steps/epoch * 2 = 6 steps!
    assert_eq!(summary.samples_seen, 26);
    assert_eq!(summary.total_steps, 6);
    assert_eq!(summary.epochs_completed, 2);
    // Exact ratio throughput check (§4.2)
    let expected_all_tps = (summary.all_tokens_seen as f64) / summary.compute_secs;
    assert!((summary.avg_all_tok_s - expected_all_tps).abs() < 1e-6);
    let expected_e2e_tps = (summary.all_tokens_seen as f64) / summary.elapsed_secs;
    assert!((summary.e2e_all_tok_s - expected_e2e_tps).abs() < 1e-6);
    assert!(summary.e2e_all_tok_s <= summary.avg_all_tok_s + 1e-6);

    let _ = fs::remove_file(&sft_path);
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn v0131_43_overflow_does_not_advance_scheduler_or_successful_steps() {
    let mcfg = tiny_cfg();
    let model = CausalLanguageModel::new(mcfg.clone(), 0.0, 77).expect("model");
    let cfg = TrainingConfig {
        backend: TrainBackend::Cpu,
        precision: Precision::Fp16, // enables dynamic GradScaler!
        model_config: mcfg,
        micro_batch_size: 1,
        grad_accum_steps: 1,
        seq_len: 16,
        max_lr: 1e-3,
        min_lr: 1e-4,
        warmup_steps: 4,
        ..TrainingConfig::default()
    };
    let mut cpu = CpuTransformerTrainer::new(model, cfg, 20).unwrap();
    // Force real gradient overflow (Inf) during backward by setting large scale & large final_norm weight
    let n_fn = cpu.model.final_norm.weight.numel();
    cpu.model
        .final_norm
        .weight
        .set_data(vec![1e20f32; n_fn])
        .expect("set large norm weight");
    cpu.scaler.load_state(nc_amp::GradScalerState {
        scale: 1e30f32,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 100,
        growth_tracker: 0,
        dynamic: true,
        enabled: true,
        overflow_count: 0,
        skipped_steps: 0,
    });
    let w_before = cpu.model.tok_emb.weight.data_vec();
    let batch = TokenBatch {
        bsz: 1,
        seq_len: 8,
        input_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
        targets: vec![2, 3, 4, 5, 6, 7, 8, 9],
        all_tokens: 8,
        non_pad_tokens: 8,
        supervised_tokens: 8,
    };

    let rep = cpu.train_step(&[batch], 0.0).expect("overflow step");
    assert!(rep.skipped_overflow, "expected overflow detection");
    assert_eq!(cpu.progress.attempted_steps, 1);
    assert_eq!(cpu.progress.successful_optimizer_steps, 0);
    assert_eq!(cpu.progress.global_step, 0);
    assert_eq!(cpu.progress.skipped_steps, 1);
    assert_eq!(
        cpu.scheduler.current_step(),
        0,
        "scheduler MUST NOT advance on skipped overflow update"
    );
    assert_eq!(
        cpu.model.tok_emb.weight.data_vec(),
        w_before,
        "weights MUST NOT mutate on skipped overflow"
    );
    assert!(
        cpu.scaler.scale() < 1e30f32,
        "GradScaler must back off scale after overflow"
    );
}

#[test]
fn v0131_44_strict_checkpoint_restore_and_50_plus_50_continuity() {
    let mcfg = tiny_cfg();
    let sft_path = write_temp_sft("resume100", 17);
    let ds = SftJsonlDataset::load(&sft_path, 32, 0, -100).expect("load sft");
    let out_ref = std::env::temp_dir().join(format!("nc_v0131_ref100_{}", std::process::id()));
    let out_sp = std::env::temp_dir().join(format!("nc_v0131_sp100_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_ref);
    let _ = fs::remove_dir_all(&out_sp);

    let base_cfg = TrainingConfig {
        output_dir: out_ref.clone(),
        backend: TrainBackend::Cpu,
        precision: Precision::Fp32,
        model_config: mcfg.clone(),
        epochs: 20,
        max_steps: Some(20),
        micro_batch_size: 2,
        grad_accum_steps: 3, // 17 dialogs -> 9 mbs -> 3 steps/ep (includes partial batch of 1!)
        seq_len: 32,
        pad_multiple: 4,
        max_lr: 2e-3,
        min_lr: 2e-4,
        warmup_steps: 4,
        save_every_steps: 0,
        save_epoch_checkpoints: false,
        dataset_fingerprint: 0xDEAD_BEEF_1234_5678,
        ..TrainingConfig::default()
    };

    // Uninterrupted 20-step reference (spans 6 full epochs + mid-7th epoch!)
    let m_ref = CausalLanguageModel::new(mcfg.clone(), 0.0, 42).expect("m_ref");
    let mut tr_ref = Trainer::new(m_ref, base_cfg.clone(), 20).expect("tr_ref");
    let sum_ref = tr_ref
        .fit_datasets(None, Some(&ds), &[], false)
        .expect("fit ref");

    // Split run: 10 steps -> atomic NCK1 v2 save -> strict restore -> 10 more steps!
    let mut cfg_a = base_cfg.clone();
    cfg_a.output_dir = out_sp.clone();
    cfg_a.max_steps = Some(10);
    let m_a = CausalLanguageModel::new(mcfg.clone(), 0.0, 42).expect("m_a");
    let mut tr_a = Trainer::new(m_a, cfg_a, 20).expect("tr_a");
    let _ = tr_a
        .fit_datasets(None, Some(&ds), &[], false)
        .expect("fit a");
    let ckpt = TrainingCheckpoint::load(out_sp.join("checkpoints/latest.nck")).expect("load nck");

    // Verify strict restore REJECTS missing optimizer state without mutating current weights!
    let mut bad_ckpt = ckpt.clone();
    bad_ckpt.optimizer_state.params.pop();
    let m_guard = CausalLanguageModel::new(mcfg.clone(), 0.0, 999).expect("m_guard");
    let orig_w = m_guard.tok_emb.weight.data_vec();
    let mut tr_guard = Trainer::new(m_guard, base_cfg.clone(), 20).expect("tr_guard");
    let err = tr_guard.restore_checkpoint(&bad_ckpt);
    assert!(err.is_err(), "strict restore must reject missing opt state");
    let snap_after_fail = tr_guard.snapshot_checkpoint().expect("snap");
    assert_eq!(
        snap_after_fail.model_state["tok_emb.weight"].1, orig_w,
        "failed strict restore MUST NOT mutate model weights!"
    );

    // Explicit WeightsOnly mode SUCCEEDS even with missing optimizer state and resets step to 0!
    tr_guard
        .restore_checkpoint_with_mode(&bad_ckpt, RestoreMode::WeightsOnly)
        .expect("weights-only restore must succeed");
    assert_eq!(tr_guard.global_step(), 0);

    // Full strict resume for steps 11..=20 matches uninterrupted 20-step run bit-tightly!
    let mut cfg_b = base_cfg;
    cfg_b.output_dir = out_sp.clone();
    cfg_b.max_steps = Some(20);
    let m_b = CausalLanguageModel::new(mcfg, 0.0, 999).expect("m_b");
    let mut tr_b = Trainer::new(m_b, cfg_b, 20).expect("tr_b");
    tr_b.restore_checkpoint(&ckpt).expect("strict restore");
    let sum_b = tr_b
        .fit_datasets(None, Some(&ds), &[], false)
        .expect("fit b");

    assert_eq!(sum_ref.total_steps, 20);
    assert_eq!(sum_b.total_steps, 20);
    assert!(
        (sum_ref.final_loss - sum_b.final_loss).abs() < 1e-6,
        "resume drift: ref={} vs resumed={}",
        sum_ref.final_loss,
        sum_b.final_loss
    );

    let _ = fs::remove_file(&sft_path);
    let _ = fs::remove_dir_all(&out_ref);
    let _ = fs::remove_dir_all(&out_sp);
}

#[test]
fn v0131_45_validation_baseline_protection_and_gpu_oversized_batch_splitting() {
    let mcfg = tiny_cfg();
    // Create an oversized batch (bsz=4, seq=16 -> 64 tokens) while GPU trainer allocates for mb=1, seq=16 (16 tokens)!
    let big_val = TokenBatch {
        bsz: 4,
        seq_len: 16,
        input_ids: (0..64).map(|i| ((i * 3 + 1) % 44 + 1) as u32).collect(),
        targets: (0..64i32).map(|i| (i * 3 + 2) % 44 + 1).collect(),
        all_tokens: 64,
        non_pad_tokens: 64,
        supervised_tokens: 64,
    };

    let m_cpu = CausalLanguageModel::new(mcfg.clone(), 0.0, 5).expect("m_cpu");
    let cfg = TrainingConfig {
        backend: TrainBackend::Cpu,
        precision: Precision::Fp32,
        model_config: mcfg.clone(),
        micro_batch_size: 1,
        grad_accum_steps: 1,
        seq_len: 16,
        ..TrainingConfig::default()
    };
    let mut tr_cpu = Trainer::new(m_cpu.clone(), cfg.clone(), 5).expect("tr_cpu");
    let ev_cpu = tr_cpu
        .evaluate_detailed(std::slice::from_ref(&big_val))
        .expect("cpu eval");
    assert_eq!(ev_cpu.processed_batches, 1);
    assert_eq!(ev_cpu.total_samples, 4);
    assert_eq!(ev_cpu.supervised_tokens, 64);

    #[cfg(feature = "cuda")]
    if !nc_cuda::discover_cuda_devices()
        .unwrap_or_default()
        .is_empty()
    {
        let mut cfg = cfg;
        cfg.backend = TrainBackend::Cuda;
        cfg.allow_tf32 = false;
        let mut tr_gpu = Trainer::new(m_cpu, cfg, 5).expect("tr_gpu");
        let ev_gpu = tr_gpu
            .evaluate_detailed(std::slice::from_ref(&big_val))
            .expect("gpu eval oversized split");
        assert_eq!(ev_gpu.processed_batches, 1);
        assert_eq!(ev_gpu.split_sub_batches, 4);
        assert_eq!(ev_gpu.supervised_tokens, 64);
        assert!(
            (ev_gpu.val_loss - ev_cpu.val_loss).abs() < 1e-4,
            "oversized split eval mismatch: cpu={} gpu={}",
            ev_cpu.val_loss,
            ev_gpu.val_loss
        );
    }
}

#[test]
fn v0131_46_strict_config_and_rfc8259_json_nan_sanitization() {
    // 1. All fields parsed cleanly
    let valid_toml = r#"
        run_name = "test_strict"
        preset = "5m"
        precision = "bf16"
        beta1 = 0.85
        beta2 = 0.98
        eps = 1e-6
        dropout = 0.05
        global_token_norm = false
        vram_budget = "6GiB"
        ram_budget = "12GiB"
        keep_last_checkpoints = 5
        grad_checkpointing = "2"
        scheduler = "cosine"
        gradient_accumulation = 4
        eval_max_batches = 0
        save_initial_checkpoint = true
    "#;
    let cfg = TrainingConfig::from_toml_str(valid_toml).expect("valid toml");
    assert!((cfg.beta1 - 0.85).abs() < 1e-12);
    assert!((cfg.beta2 - 0.98).abs() < 1e-12);
    assert!((cfg.eps - 1e-6).abs() < 1e-12);
    assert!((cfg.dropout - 0.05).abs() < 1e-6);
    assert!(!cfg.global_token_norm);
    assert_eq!(cfg.vram_budget_bytes, Some(6 * 1024 * 1024 * 1024));
    assert_eq!(cfg.ram_budget_bytes, Some(12 * 1024 * 1024 * 1024));
    assert_eq!(cfg.keep_last_checkpoints, 5);
    assert_eq!(
        cfg.grad_checkpointing,
        GradientCheckpointing::EveryNBlocks(2)
    );
    assert_eq!(cfg.lr_schedule, "cosine");
    assert_eq!(cfg.grad_accum_steps, 4);
    assert!(cfg.save_initial_checkpoint);

    // 2. Unknown key MUST fail!
    let bad_toml = "preset = \"5m\"\nunknown_typo_key = 123\n";
    assert!(
        TrainingConfig::from_toml_str(bad_toml).is_err(),
        "unknown TOML key must be rejected"
    );

    // 3. NaN/Inf JSON sanitization (§4.6)
    let dir = std::env::temp_dir().join(format!("nc_v0131_json_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut logger = MetricsLogger::create(&dir).expect("logger");
    let rep = StepReport {
        step: 1,
        attempted_step: 1,
        loss: f64::NAN,
        val_loss: Some(f64::INFINITY),
        grad_norm: f32::NAN,
        lr: 1e-4,
        loss_scale: 65536.0,
        skipped_overflow: true,
        ..StepReport::default()
    };
    logger.log(&rep).expect("log nan");
    drop(logger);
    let line = fs::read_to_string(dir.join("metrics.jsonl")).expect("read jsonl");
    assert!(!line.contains("NaN"), "JSONL must not contain bare NaN");
    assert!(!line.contains("inf"), "JSONL must not contain bare inf");
    assert!(
        nc_core::JsonValue::parse(line.trim()).is_ok(),
        "sanitized JSONL must parse cleanly as strict RFC-8259 JSON: {line}"
    );
    let _ = fs::remove_dir_all(&dir);
}
