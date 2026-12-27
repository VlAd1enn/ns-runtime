use ns_core::ModelConfig;
use ns_nn::CausalLanguageModel;
use ns_optim::Optimizer;
use ns_train::{CpuTransformerTrainer, RestoreMode, TrainBackend, TrainingConfig};

fn trainer(adamw8: bool, seed: u64) -> CpuTransformerTrainer {
    let cfg = TrainingConfig {
        backend: TrainBackend::Cpu,
        optimizer_8bit: adamw8,
        seq_len: 8,
        model_config: ModelConfig {
            vocab_size: 128,
            d_model: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            ..ModelConfig::default()
        },
        ..TrainingConfig::default()
    };
    let model = CausalLanguageModel::new(cfg.model_config.clone(), 0.0, seed).unwrap();
    CpuTransformerTrainer::new(model, cfg, 2).unwrap()
}

#[test]
fn strict_cpu_restore_rejects_both_optimizer_mismatches_without_mutation() {
    for eight in [true, false] {
        let mut source = trainer(eight, 11);
        for p in source.store.params() {
            p.accumulate_grad(&vec![0.125; p.numel()]);
        }
        source.optimizer.step(&source.store);
        let checkpoint = source.snapshot_checkpoint();
        source
            .validate_checkpoint(&checkpoint, RestoreMode::Strict)
            .unwrap();
        let mut target = trainer(!eight, 12);
        let before = target.snapshot_checkpoint();
        let err = target.restore_checkpoint(&checkpoint).unwrap_err();
        assert!(err.to_string().contains("optimizer mismatch"));
        let after = target.snapshot_checkpoint();
        assert_eq!(before.model_state, after.model_state);
        assert_eq!(before.optimizer_state, after.optimizer_state);
        target
            .restore_checkpoint_with_mode(&checkpoint, RestoreMode::WeightsOnly)
            .unwrap();
        let loaded = target.snapshot_checkpoint();
        assert_eq!(loaded.model_state, checkpoint.model_state);
        assert_eq!(loaded.optimizer_state.global_step, 0);
        assert_eq!(
            loaded.optimizer_state.optimizer_type,
            before.optimizer_state.optimizer_type
        );
    }
}
