//! Explicit actual CUDA FP16 dynamic-loss-scaling acceptance, not a memory stress test.
#![cfg(feature = "cuda")]
use ns_train::prelude::*;

fn assert_bits_equal(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
}
fn assert_update_frozen(a: &TrainingCheckpoint, b: &TrainingCheckpoint) {
    assert_eq!(a.progress.global_step, b.progress.global_step);
    assert_eq!(
        a.progress.successful_optimizer_steps,
        b.progress.successful_optimizer_steps
    );
    assert_eq!(a.progress.scheduler_step, b.progress.scheduler_step);
    assert_eq!(a.optimizer_state.global_step, b.optimizer_state.global_step);
    assert_eq!(a.model_state.len(), b.model_state.len());
    for (name, (shape, values)) in &a.model_state {
        let (bshape, bvalues) = &b.model_state[name];
        assert_eq!(shape, bshape);
        assert_bits_equal(values, bvalues);
    }
    assert_eq!(
        a.optimizer_state.params.len(),
        b.optimizer_state.params.len()
    );
    for (x, y) in a
        .optimizer_state
        .params
        .iter()
        .zip(&b.optimizer_state.params)
    {
        assert_eq!((&x.name, x.step), (&y.name, y.step));
        assert_bits_equal(&x.exp_avg, &y.exp_avg);
        assert_bits_equal(&x.exp_avg_sq, &y.exp_avg_sq);
    }
}
fn set_scale(t: &mut Trainer, scale: f32) {
    let TrainerEngine::Cuda(gpu) = &mut t.engine else {
        panic!("actual CUDA backend required")
    };
    let mut state = gpu.scaler.state();
    state.scale = scale;
    state.growth_tracker = 0;
    gpu.scaler.load_state(state);
}
#[test]
#[ignore = "requires real CUDA FP16 native device and central resource guard"]
fn actual_cuda_fp16_dynamic_growth_backoff_and_recovery() {
    assert!(!ns_cuda::discover_cuda_devices().unwrap().is_empty());
    let m = ModelConfig {
        vocab_size: 96,
        d_model: 64,
        n_layers: 3,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 128,
        max_seq_len: 32,
        ..Default::default()
    };
    let cfg = TrainingConfig {
        backend: TrainBackend::Cuda,
        precision: Precision::Fp16,
        cuda_graphs: false,
        model_config: m.clone(),
        micro_batch_size: 2,
        grad_accum_steps: 1,
        seq_len: 16,
        max_lr: 5e-4,
        min_lr: 5e-5,
        warmup_steps: 1,
        lr_schedule: "cosine_with_warmup".into(),
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 16,
        dropout: 0.0,
        optimizer_8bit: false,
        ..Default::default()
    };
    let mut t = Trainer::new(CausalLanguageModel::new(m, 0.0, 93842).unwrap(), cfg, 8).unwrap();
    assert!(t.backend_label().contains("cuBLAS=true") && t.backend_label().contains("fp16"));
    let TrainerEngine::Cuda(gpu) = &mut t.engine else {
        panic!("actual CUDA backend required")
    };
    gpu.scaler = GradScaler::new(true).with_params(128.0, 2.0, 0.5, 2);
    let ids = (0..32)
        .map(|i| (1 + (i * 13) % 95) as u32)
        .collect::<Vec<_>>();
    let targets = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            if i % 4 == 0 {
                -100
            } else {
                (id % 95 + 1) as i32
            }
        })
        .collect::<Vec<_>>();
    let batch = TokenBatch {
        bsz: 2,
        seq_len: 16,
        input_ids: ids,
        targets,
        all_tokens: 32,
        non_pad_tokens: 32,
        supervised_tokens: 24,
    };
    let first = t.train_step(std::slice::from_ref(&batch), 0.0).unwrap();
    assert!(!first.skipped_overflow && first.loss.is_finite() && first.step == 1);
    let after_first = t.snapshot_checkpoint().unwrap();
    assert_eq!(after_first.grad_scaler.scale, 128.0);
    assert_eq!(after_first.grad_scaler.growth_tracker, 1);
    let mut empty = batch.clone();
    empty.targets.fill(-100);
    empty.supervised_tokens = 0;
    let masked = t.train_step(&[empty], 0.0).unwrap();
    let after_mask = t.snapshot_checkpoint().unwrap();
    assert!(!masked.skipped_overflow && masked.step == 1);
    assert_update_frozen(&after_first, &after_mask);
    assert_eq!(after_first.grad_scaler, after_mask.grad_scaler);
    let second = t.train_step(std::slice::from_ref(&batch), 0.0).unwrap();
    let ready = t.snapshot_checkpoint().unwrap();
    assert!(!second.skipped_overflow && second.loss.is_finite() && second.step == 2);
    assert_eq!(ready.grad_scaler.scale, 256.0);
    assert_eq!(ready.grad_scaler.growth_tracker, 0);
    // Finite supported maximum scaler setting, chosen to experimentally trigger real half backward overflow.
    // No model mutation or unbounded stress. At most 18 attempts, observe automatic backoff/recovery only.
    set_scale(&mut t, 16_777_216.0);
    let mut overflows = 0;
    let mut recovered = false;
    for _ in 0..18 {
        let before = t.snapshot_checkpoint().unwrap();
        let rep = t.train_step(std::slice::from_ref(&batch), 0.0).unwrap();
        let after = t.snapshot_checkpoint().unwrap();
        if rep.skipped_overflow {
            overflows += 1;
            assert!(!rep.grad_norm.is_finite());
            assert_update_frozen(&before, &after);
            assert_eq!(
                after.progress.attempted_steps,
                before.progress.attempted_steps + 1
            );
            assert_eq!(
                after.progress.skipped_steps,
                before.progress.skipped_steps + 1
            );
            assert_eq!(
                after.grad_scaler.overflow_count,
                before.grad_scaler.overflow_count + 1
            );
            assert_eq!(
                after.grad_scaler.scale,
                (before.grad_scaler.scale * 0.5).max(1.0)
            );
            assert_eq!(after.grad_scaler.growth_tracker, 0);
            println!(
                "actual GPU overflow scale {} -> {} scheduler step {} unchanged",
                before.grad_scaler.scale, after.grad_scaler.scale, after.progress.scheduler_step
            );
        } else {
            assert!(
                overflows > 0,
                "stress scale did not actually overflow; no backoff claim"
            );
            assert!(rep.loss.is_finite() && rep.grad_norm.is_finite());
            assert_eq!(after.progress.global_step, 3);
            assert_eq!(
                after.progress.scheduler_step,
                before.progress.scheduler_step + 1
            );
            assert!(before.model_state.iter().any(|(name, (_, values))| {
                values
                    .iter()
                    .zip(&after.model_state[name].1)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            }));
            println!(
                "actual GPU recovered after {overflows} overflow attempts, scale {}, scheduler step {}",
                after.grad_scaler.scale, after.progress.scheduler_step
            );
            recovered = true;
            break;
        }
    }
    assert!(recovered, "bounded automatic backoff did not recover");
}
