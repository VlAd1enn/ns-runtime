use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ns_train::prelude::*;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("ns-initial-resume-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn emitted_initial_checkpoint_replays_native_updates_exactly() {
    for eight in [false, true] {
        let scratch = Scratch::new();
        let m = ModelConfig {
            vocab_size: 48,
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 32,
            max_seq_len: 16,
            ..ModelConfig::default()
        };
        let cfg = TrainingConfig {
            model_config: m.clone(),
            backend: TrainBackend::Cpu,
            optimizer_8bit: eight,
            precision: Precision::Fp32,
            epochs: 1,
            micro_batch_size: 1,
            grad_accum_steps: 1,
            seq_len: 8,
            max_lr: 1e-3,
            min_lr: 1e-3,
            warmup_steps: 0,
            lr_schedule: "constant".into(),
            save_initial_checkpoint: true,
            save_epoch_checkpoints: false,
            save_every_steps: 0,
            output_dir: scratch.0.join("reference"),
            ..TrainingConfig::default()
        };
        let data = scratch.0.join("cpt.u16");
        fs::write(
            &data,
            (1..=17u16).flat_map(u16::to_le_bytes).collect::<Vec<_>>(),
        )
        .unwrap();
        let ds = BinaryTokenDataset::open(&data, 8, 48).unwrap();

        let mut reference = Trainer::new(
            CausalLanguageModel::new(m.clone(), 0.0, 7).unwrap(),
            cfg.clone(),
            2,
        )
        .unwrap();
        reference.fit_datasets(Some(&ds), None, &[], false).unwrap();
        let expected = reference.snapshot_checkpoint().unwrap();
        let initial =
            TrainingCheckpoint::load(cfg.output_dir.join("checkpoints/initial.nsk")).unwrap();
        assert_eq!(expected.progress.global_step, 2);
        assert!(initial.optimizer_state.params.is_empty());
        assert_ne!(expected.model_state, initial.model_state);

        let mut replay = Trainer::new(
            CausalLanguageModel::new(m, 0.0, 999).unwrap(),
            TrainingConfig {
                output_dir: scratch.0.join("replay"),
                ..cfg
            },
            2,
        )
        .unwrap();
        // Exercise replacement of existing optimizer state, not just a fresh target.
        let prior_batches = ds.build_epoch_batches(1, DataLoaderCursor::default(), Some(1));
        replay.train_step(&prior_batches, 0.0).unwrap();
        let before_rejection = replay.snapshot_checkpoint().unwrap();
        assert_eq!(before_rejection.optimizer_state.global_step, 1);
        assert!(!before_rejection.optimizer_state.params.is_empty());
        let mut stripped = expected.clone();
        stripped.optimizer_state.params.clear();
        assert!(replay.restore_checkpoint(&stripped).is_err());
        let unchanged = replay.snapshot_checkpoint().unwrap();
        assert_eq!(before_rejection.optimizer_state, unchanged.optimizer_state);
        assert_eq!(before_rejection.model_state, unchanged.model_state);
        replay.restore_checkpoint(&initial).unwrap();
        let reset = replay.snapshot_checkpoint().unwrap();
        assert_eq!(reset.optimizer_state, initial.optimizer_state);
        assert_eq!(reset.model_state, initial.model_state);
        assert_eq!(reset.progress.global_step, 0);
        replay.fit_datasets(Some(&ds), None, &[], false).unwrap();
        let actual = replay.snapshot_checkpoint().unwrap();
        assert_eq!(actual.model_state, expected.model_state);
        assert_eq!(actual.optimizer_state, expected.optimizer_state);
        assert_eq!(actual.grad_scaler, expected.grad_scaler);
        assert_eq!(actual.progress, expected.progress);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device and exclusive GPU reservation"]
fn cuda_replaces_dirty_moments_from_lazy_cpu_initial_checkpoint() {
    assert!(!ns_cuda::discover_cuda_devices().unwrap().is_empty());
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
    let batch = TokenBatch {
        bsz: 1,
        seq_len: 12,
        input_ids: (1..=12).collect(),
        targets: (2..=13).collect(),
        all_tokens: 12,
        non_pad_tokens: 12,
        supervised_tokens: 12,
    };
    for eight in [false, true] {
        let cfg = TrainingConfig {
            backend: TrainBackend::Cpu,
            model_config: m.clone(),
            optimizer_8bit: eight,
            precision: Precision::Fp32,
            allow_tf32: false,
            cuda_graphs: false,
            micro_batch_size: 1,
            seq_len: 12,
            grad_checkpointing: GradientCheckpointing::Disabled,
            ce_chunk_size: 8,
            warmup_steps: 0,
            lr_schedule: "constant".into(),
            ..TrainingConfig::default()
        };
        let initial = Trainer::new(
            CausalLanguageModel::new(m.clone(), 0.0, 7).unwrap(),
            cfg.clone(),
            2,
        )
        .unwrap()
        .snapshot_checkpoint()
        .unwrap();
        let mut gpu = Trainer::new(
            CausalLanguageModel::new(m.clone(), 0.0, 99).unwrap(),
            TrainingConfig {
                backend: TrainBackend::Cuda,
                ..cfg
            },
            2,
        )
        .unwrap();
        assert!(matches!(gpu.engine, TrainerEngine::Cuda(_)));
        assert_eq!(
            gpu.train_step(std::slice::from_ref(&batch), 0.0)
                .unwrap()
                .step,
            1
        );
        let dirty = gpu.snapshot_checkpoint().unwrap();
        assert!(
            dirty
                .optimizer_state
                .params
                .iter()
                .any(|p| p.exp_avg_sq.iter().any(|&v| v > 0.0))
        );
        gpu.restore_checkpoint(&initial).unwrap();
        let reset = gpu.snapshot_checkpoint().unwrap();
        assert_eq!(reset.model_state, initial.model_state);
        assert_eq!(reset.progress.global_step, 0);
        assert_eq!(reset.optimizer_state.global_step, 0);
        assert_eq!(reset.optimizer_state.params.len(), reset.model_state.len());
        assert!(
            reset
                .optimizer_state
                .params
                .iter()
                .all(|p| p.step == 0 && p.exp_avg.iter().chain(&p.exp_avg_sq).all(|&x| x == 0.0))
        );
        assert_eq!(
            gpu.train_step(std::slice::from_ref(&batch), 0.0)
                .unwrap()
                .step,
            1
        );
    }
}
