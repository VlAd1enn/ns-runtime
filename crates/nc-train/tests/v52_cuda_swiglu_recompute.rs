//! Native CUDA activation-lifetime A/B: same math, explicit storage policy.
use nc_train::prelude::*;

#[test]
fn swiglu_recompute_configuration_is_opt_in_and_rejects_cpu_fp32() {
    assert!(!TrainingConfig::default().recompute_swiglu_output);
    let cfg = TrainingConfig::from_toml_str(
        "backend = \"cuda\"\nprecision = \"bf16\"\nrecompute_swiglu_output = true",
    )
    .unwrap();
    assert!(cfg.recompute_swiglu_output);
    assert!(
        TrainingConfig {
            backend: TrainBackend::Cpu,
            ..cfg.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        TrainingConfig {
            precision: Precision::Fp32,
            ..cfg
        }
        .validate()
        .is_err()
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires actual native-half CUDA/cuBLAS and exclusive GPU reservation"]
fn actual_native_half_swiglu_recompute_gradients_weights_graph_and_memory() {
    use nc_train::{TrainerEngine, profiler::CudaGraphExecutionStats};

    assert!(!nc_cuda::discover_cuda_devices().unwrap().is_empty());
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
    struct Capture {
        allocation: u64,
        saved: usize,
        steps: Vec<(f64, f32, TrainingCheckpoint)>,
        graph: CudaGraphExecutionStats,
    }

    let run = |precision, graphs, checkpointing, recompute| {
        let cfg = TrainingConfig {
            backend: TrainBackend::Cuda,
            precision,
            cuda_graphs: graphs,
            recompute_swiglu_output: recompute,
            optimizer_8bit: false,
            model_config: m.clone(),
            micro_batch_size: 2,
            grad_accum_steps: 2,
            seq_len: 16,
            max_lr: 5e-4,
            min_lr: 5e-4,
            warmup_steps: 0,
            lr_schedule: "constant".into(),
            beta1: 0.0, // actual first moment equals the applied gradient
            beta2: 0.95,
            eps: 1e-3,
            grad_clip: 0.0, // no clipping masks gradient differences
            grad_checkpointing: checkpointing,
            ce_chunk_size: 16,
            ..Default::default()
        };
        let mut trainer = Trainer::new(
            CausalLanguageModel::new(m.clone(), 0.0, 12345).unwrap(),
            cfg,
            3,
        )
        .unwrap();
        assert!(trainer.backend_label().contains("cuBLAS=true"));
        // Use the same modest static loss scale in the FP16 comparison to
        // isolate the storage lifetime from dynamic-overflow behavior.
        if precision == Precision::Fp16 {
            let TrainerEngine::Cuda(gpu) = &mut trainer.engine else {
                panic!("expected actual CUDA trainer");
            };
            gpu.scaler = GradScaler::static_scale(128.0);
        }
        let allocation = trainer.vram_used_bytes();
        let saved = trainer.swiglu_output_saved_bytes();
        let mut steps = Vec::new();
        for step in 0..3 {
            let batches = (0..2)
                .map(|micro| {
                    // Vary the last microbatch geometry to exercise actual
                    // eager fallback even when a fixed-shape graph is cached.
                    let bsz = if step == 2 && micro == 1 { 1 } else { 2 };
                    let seq_len = 16;
                    let n = bsz * seq_len;
                    let ids = (0..n)
                        .map(|i| (1 + (i * 13 + micro * 7 + step * 3) % 95) as u32)
                        .collect();
                    let targets: Vec<i32> = (0..n)
                        .map(|i| {
                            if (i + step + micro) % 7 == 0 {
                                -100
                            } else {
                                (1 + (i * 11 + micro * 5 + step * 17) % 95) as i32
                            }
                        })
                        .collect();
                    let supervised_tokens = targets.iter().filter(|&&t| t != -100).count();
                    TokenBatch {
                        bsz,
                        seq_len,
                        input_ids: ids,
                        targets,
                        all_tokens: n,
                        non_pad_tokens: n,
                        supervised_tokens,
                    }
                })
                .collect::<Vec<_>>();
            let rep = trainer.train_step(&batches, 0.0).unwrap();
            assert!(!rep.skipped_overflow);
            assert_eq!(rep.step, step as u64 + 1);
            assert!(rep.loss.is_finite() && rep.grad_norm.is_finite() && rep.grad_norm > 0.0);
            let ckpt = trainer.snapshot_checkpoint().unwrap();
            assert_eq!(ckpt.optimizer_state.global_step, rep.step);
            assert!(ckpt.optimizer_state.params.iter().any(|p| {
                p.name.ends_with("w_down.weight") && p.exp_avg.iter().any(|v| *v != 0.0)
            }));
            steps.push((rep.loss, rep.grad_norm, ckpt));
        }
        let graph = trainer.cuda_graph_execution_stats().unwrap();
        assert_eq!(graph.capture_failures, 0);
        if graphs {
            assert_eq!(graph.capture_attempts, 1);
            assert_eq!(graph.capture_successes, 1);
            assert_eq!(graph.replayed_microbatches, 3);
            assert_eq!(graph.eager_microbatches, 3);
        } else {
            assert_eq!(graph.capture_attempts, 0);
            assert_eq!(graph.replayed_microbatches, 0);
            assert_eq!(graph.eager_microbatches, 6);
        }
        Capture {
            allocation,
            saved,
            steps,
            graph,
        }
    };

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
    for (precision, graphs, checkpointing, omitted_slots) in [
        (Precision::Bf16, false, GradientCheckpointing::Disabled, 3),
        (Precision::Bf16, true, GradientCheckpointing::Disabled, 3),
        (
            Precision::Bf16,
            true,
            GradientCheckpointing::EveryNBlocks(2),
            3,
        ),
        (Precision::Fp16, false, GradientCheckpointing::EveryBlock, 1),
    ] {
        // Sequential runs: do not make two trainers compete for memory
        // or GPU execution during the A/B measurement.
        let reference = run(precision, graphs, checkpointing, false);
        let candidate = run(precision, graphs, checkpointing, true);
        let expected = omitted_slots * 2 * 16 * m.d_ff * 2;
        assert_eq!(reference.saved, 0);
        assert_eq!(candidate.saved, expected);
        assert_eq!(
            reference.allocation.checked_sub(candidate.allocation),
            Some(expected as u64)
        );
        assert_eq!(reference.graph, candidate.graph);
        let mut max_weight = 0.0f32;
        let mut max_gradient = 0.0f32;
        let mut max_second = 0.0f32;
        for ((loss_a, norm_a, a), (loss_b, norm_b, b)) in
            reference.steps.iter().zip(&candidate.steps)
        {
            assert!((loss_a - loss_b).abs() <= 2e-5, "loss {loss_a} vs {loss_b}");
            assert!(
                (norm_a - norm_b).abs() <= 5e-4,
                "gradient norm {norm_a} vs {norm_b}"
            );
            assert_eq!(a.model_state.len(), b.model_state.len());
            for (name, (shape, weights_a)) in &a.model_state {
                let (shape_b, weights_b) = &b.model_state[name];
                assert_eq!(shape, shape_b);
                max_weight = max_weight.max(max_delta(weights_a, weights_b));
            }
            assert_eq!(
                a.optimizer_state.params.len(),
                b.optimizer_state.params.len()
            );
            for (pa, pb) in a
                .optimizer_state
                .params
                .iter()
                .zip(&b.optimizer_state.params)
            {
                assert_eq!(pa.name, pb.name);
                // beta1=0 gives the gradient actually used by AdamW in
                // exp_avg (after unscaling, with clipping disabled).
                max_gradient = max_gradient.max(max_delta(&pa.exp_avg, &pb.exp_avg));
                max_second = max_second.max(max_delta(&pa.exp_avg_sq, &pb.exp_avg_sq));
            }
        }
        println!(
            "native {precision} graphs={graphs} ckpt={checkpointing:?} saved={expected} bytes weight_max={max_weight:.9e} applied_grad_max={max_gradient:.9e} second_moment_max={max_second:.9e} actual_graph={:?}",
            candidate.graph
        );
        // Fixed small tolerances account for native FP32 reduction order;
        // no tolerance is selected after observing a candidate result.
        assert!(max_weight <= 2e-5, "weight max delta {max_weight}");
        assert!(
            max_gradient <= 1e-4,
            "applied gradient max delta {max_gradient}"
        );
        assert!(max_second <= 1e-5, "second moment max delta {max_second}");
    }
}
