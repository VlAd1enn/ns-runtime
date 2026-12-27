//! Device staging stays fixed across accumulation windows; actual graph and
//! eager execution must agree, including after validation overwrites inputs.
#![cfg(feature = "cuda")]

use ns_train::prelude::*;
use ns_train::profiler::CudaGraphExecutionStats;

fn batch(step: usize, micro: usize, bsz: usize, masked: bool) -> TokenBatch {
    let seq_len = 16;
    let n = bsz * seq_len;
    let input_ids = (0..n)
        .map(|i| (1 + (13 * i + 7 * micro + 3 * step) % 95) as u32)
        .collect();
    let targets: Vec<_> = (0..n)
        .map(|i| {
            if masked || (i + step + micro).is_multiple_of(7) {
                -100
            } else {
                (1 + (11 * i + 5 * micro + 17 * step) % 95) as i32
            }
        })
        .collect();
    let supervised_tokens = targets.iter().filter(|&&t| t != -100).count();
    TokenBatch {
        bsz,
        seq_len,
        input_ids,
        targets,
        all_tokens: n,
        non_pad_tokens: n,
        supervised_tokens,
    }
}

struct Observation {
    allocation: u64,
    graph: CudaGraphExecutionStats,
    validation_loss: f64,
    validation_tokens: usize,
    steps: Vec<(StepReport, TrainingCheckpoint)>,
}

fn run(grad_accum_steps: usize, graphs: bool) -> Observation {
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
        precision: Precision::Bf16,
        cuda_graphs: graphs,
        optimizer_8bit: false,
        model_config: m.clone(),
        micro_batch_size: 2,
        grad_accum_steps,
        seq_len: 16,
        max_lr: 5e-4,
        min_lr: 5e-4,
        warmup_steps: 0,
        lr_schedule: "constant".into(),
        beta1: 0.0, // first moment exposes the actual applied gradient
        grad_clip: 0.0,
        dropout: 0.0,
        global_token_norm: true,
        auto_memory_plan: false,
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 16,
        ..Default::default()
    };
    let mut trainer =
        Trainer::new(CausalLanguageModel::new(m, 0.0, 12345).unwrap(), cfg, 3).unwrap();
    assert!(trainer.backend_label().contains("cuBLAS=true"));
    let allocation = trainer.vram_used_bytes();
    let mut steps = Vec::new();
    let mut validation_loss = f64::NAN;
    let mut validation_tokens = 0;
    for step in 0..3 {
        let batches: Vec<_> = (0..if step == 0 { 1 } else { 4 })
            .map(|micro| {
                batch(
                    step,
                    micro,
                    if micro == 2 { 1 } else { 2 },
                    step == 2 && micro == 1,
                )
            })
            .collect();
        let rep = trainer.train_step(&batches, 0.0).unwrap();
        assert!(!rep.skipped_overflow);
        assert_eq!(rep.step, step as u64 + 1);
        assert_eq!(
            rep.all_tokens,
            batches.iter().map(|b| b.all_tokens).sum::<usize>()
        );
        assert_eq!(rep.non_pad_tokens, rep.all_tokens);
        assert_eq!(
            rep.supervised_tokens,
            batches.iter().map(|b| b.supervised_tokens).sum::<usize>()
        );
        assert!(rep.loss.is_finite() && rep.grad_norm.is_finite() && rep.grad_norm > 0.0);
        // Accumulation growth may allocate pinned host slots and CUDA events,
        // but must not allocate another pair of tracked device input buffers.
        assert_eq!(trainer.vram_used_bytes(), allocation);
        let ckpt = trainer.snapshot_checkpoint().unwrap();
        assert_eq!(ckpt.optimizer_state.global_step, rep.step);
        steps.push((rep, ckpt));

        if step == 1 {
            let val = batch(17, 7, 5, false); // oversized evaluation, split 2+2+1
            let eval = trainer
                .evaluate_detailed(std::slice::from_ref(&val))
                .unwrap();
            assert!(eval.val_loss.is_finite());
            assert_eq!(eval.supervised_tokens, val.supervised_tokens);
            validation_loss = eval.val_loss;
            validation_tokens = eval.supervised_tokens;
            assert_eq!(trainer.vram_used_bytes(), allocation);
        }
    }

    let graph = trainer.cuda_graph_execution_stats().unwrap();
    assert_eq!(graph.capture_failures, 0);
    if graphs {
        // First warm-up, one odd-shaped eager fallback in each later window,
        // three then two captured replays; the masked microbatch does no work.
        assert_eq!(graph.capture_attempts, 1);
        assert_eq!(graph.capture_successes, 1);
        assert_eq!(graph.replayed_microbatches, 5);
        assert_eq!(graph.eager_microbatches, 3);
    } else {
        assert_eq!(graph.capture_attempts, 0);
        assert_eq!(graph.replayed_microbatches, 0);
        assert_eq!(graph.eager_microbatches, 8);
    }

    Observation {
        allocation,
        graph,
        validation_loss,
        validation_tokens,
        steps,
    }
}

fn max_delta(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0.0, f32::max)
}

fn assert_parity(reference: &Observation, candidate: &Observation) {
    assert_eq!(reference.allocation, candidate.allocation);
    assert_eq!(reference.validation_tokens, candidate.validation_tokens);
    assert!((reference.validation_loss - candidate.validation_loss).abs() <= 2e-5);
    assert_eq!(reference.steps.len(), candidate.steps.len());
    let mut weight = 0.0f32;
    let mut gradient = 0.0f32;
    let mut second_moment = 0.0f32;
    for ((a, ac), (b, bc)) in reference.steps.iter().zip(&candidate.steps) {
        assert_eq!(a.supervised_tokens, b.supervised_tokens);
        assert!((a.loss - b.loss).abs() <= 2e-5);
        assert!((a.grad_norm - b.grad_norm).abs() <= 5e-4);
        assert_eq!(ac.model_state.len(), bc.model_state.len());
        for (name, (shape, wa)) in &ac.model_state {
            let (shape_b, wb) = &bc.model_state[name];
            assert_eq!(shape, shape_b);
            weight = weight.max(max_delta(wa, wb));
        }
        assert_eq!(
            ac.optimizer_state.params.len(),
            bc.optimizer_state.params.len()
        );
        for (pa, pb) in ac
            .optimizer_state
            .params
            .iter()
            .zip(&bc.optimizer_state.params)
        {
            assert_eq!(pa.name, pb.name);
            assert_eq!(pa.step, pb.step);
            gradient = gradient.max(max_delta(&pa.exp_avg, &pb.exp_avg));
            second_moment = second_moment.max(max_delta(&pa.exp_avg_sq, &pb.exp_avg_sq));
        }
    }
    // Same fixed tolerances as the existing v52 native-half A/B regression;
    // no threshold chosen after observing device results.
    assert!(weight <= 2e-5, "weight max delta {weight}");
    assert!(gradient <= 1e-4, "applied gradient max delta {gradient}");
    assert!(
        second_moment <= 1e-5,
        "second moment max delta {second_moment}"
    );
    println!(
        "tracked live bytes={} graph={:?} weight_max={weight:.9e} gradient_max={gradient:.9e} second_moment_max={second_moment:.9e}",
        candidate.allocation, candidate.graph
    );
}

#[test]
#[ignore = "requires actual native-half CUDA/cuBLAS and exclusive GPU reservation"]
fn actual_cuda_fixed_staging_growth_and_graph_parity() {
    assert!(!ns_cuda::discover_cuda_devices().unwrap().is_empty());
    // Each run owns its own trainer and releases it before the next run.
    let eager = run(4, false);
    let reserved = run(4, true);
    let grows = run(1, true);
    assert_eq!(reserved.graph, grows.graph);
    assert_parity(&eager, &reserved);
    assert_parity(&reserved, &grows);
}
