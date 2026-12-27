#![cfg(feature = "cuda")]
//! End-to-End Integration Tests for `nc-train`:
//! 1. Exact CPU (`nc-autograd`) vs CUDA (`cuBLAS + 14 PTX kernels + Fused Chunked CE + Fused AdamW`)
//!    multi-step Transformer training parity (loss, grad_norm, weights, AdamW moments).
//! 2. Gradient Checkpointing (`Disabled` vs `EveryBlock`) exact numerical parity on GPU!
//! 3. 10 continuous GPU steps == 5 steps + atomic `NCK1` save + reload + 5 steps exact parity!

use nc_amp::Precision;
use nc_checkpoint::TrainingCheckpoint;
use nc_core::{ModelArchitecture, ModelConfig};
use nc_data::TokenBatch;
use nc_graph::GradientCheckpointing;
use nc_nn::CausalLanguageModel;
use nc_train::{TrainBackend, Trainer, TrainingConfig};

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 96,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

fn make_microbatches(step: usize, vocab: usize) -> Vec<TokenBatch> {
    (0..2)
        .map(|ga| {
            let bsz = 2;
            let seq = 12;
            let n = bsz * seq;
            let ids: Vec<u32> = (0..n)
                .map(|i| (((i * 7 + step * 13 + ga * 5 + 1) % (vocab - 1)) + 1) as u32)
                .collect();
            let tgts: Vec<i32> = (0..n)
                .map(|i| {
                    if (i + ga) % 7 == 0 {
                        -100
                    } else {
                        (((i * 11 + step * 3 + ga * 9 + 1) % (vocab - 1)) + 1) as i32
                    }
                })
                .collect();
            let sup = tgts.iter().filter(|&&t| t != -100).count();
            TokenBatch {
                bsz,
                seq_len: seq,
                input_ids: ids,
                targets: tgts,
                all_tokens: n,
                non_pad_tokens: n,
                supervised_tokens: sup,
            }
        })
        .collect()
}

#[test]
fn cpu_vs_cuda_fp32_multi_step_and_grad_ckpt_and_resume_parity() {
    #[cfg(feature = "cuda")]
    {
        if nc_cuda::discover_cuda_devices()
            .unwrap_or_default()
            .is_empty()
        {
            return;
        }
        let mcfg = tiny_cfg();
        let make_cfg = |backend: TrainBackend, ckpt: GradientCheckpointing| TrainingConfig {
            backend,
            precision: Precision::Fp32,
            allow_tf32: false,
            model_config: mcfg.clone(),
            micro_batch_size: 2,
            grad_accum_steps: 2,
            seq_len: 12,
            max_lr: 2e-3,
            min_lr: 2e-4,
            warmup_steps: 2,
            lr_schedule: "cosine_with_warmup".into(),
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            grad_clip: 1.0,
            grad_checkpointing: ckpt,
            ce_chunk_size: 8, // forces 3 chunks per microbatch!
            ..TrainingConfig::default()
        };

        // 1. CPU reference (6 steps)
        let m_cpu = CausalLanguageModel::new(mcfg.clone(), 0.0, 1234).unwrap();
        let mut t_cpu = Trainer::new(
            m_cpu,
            make_cfg(TrainBackend::Cpu, GradientCheckpointing::Disabled),
            10,
        )
        .unwrap();

        // 2. CUDA FP32 (GradCkpt Disabled, 6 steps)
        let m_gpu = CausalLanguageModel::new(mcfg.clone(), 0.0, 1234).unwrap();
        let mut t_gpu = Trainer::new(
            m_gpu,
            make_cfg(TrainBackend::Cuda, GradientCheckpointing::Disabled),
            10,
        )
        .unwrap();

        // 3. CUDA FP32 (GradCkpt EveryBlock, 6 steps)
        let m_ckpt = CausalLanguageModel::new(mcfg.clone(), 0.0, 1234).unwrap();
        let mut t_ckpt = Trainer::new(
            m_ckpt,
            make_cfg(TrainBackend::Cuda, GradientCheckpointing::EveryBlock),
            10,
        )
        .unwrap();

        let mut saved_step3 = None;

        for s in 0..6 {
            let mbs = make_microbatches(s, mcfg.vocab_size);
            let rc = t_cpu.train_step(&mbs, 0.0).unwrap();
            let rg = t_gpu.train_step(&mbs, 0.0).unwrap();
            let rk = t_ckpt.train_step(&mbs, 0.0).unwrap();

            assert!(
                (rc.loss - rg.loss).abs() < 1e-4,
                "step {s} CPU vs CUDA loss mismatch: cpu={} gpu={}",
                rc.loss,
                rg.loss
            );
            assert!(
                (rc.grad_norm - rg.grad_norm).abs() < 5e-4,
                "step {s} CPU vs CUDA grad_norm mismatch: cpu={} gpu={}",
                rc.grad_norm,
                rg.grad_norm
            );
            assert!(
                (rg.loss - rk.loss).abs() < 1e-5 && (rg.grad_norm - rk.grad_norm).abs() < 1e-5,
                "step {s} CUDA GradCkpt OFF vs ON mismatch: ({}, {}) vs ({}, {})",
                rg.loss,
                rg.grad_norm,
                rk.loss,
                rk.grad_norm
            );

            if s == 2 {
                let tmp = std::env::temp_dir().join("nc_train_resume_parity_step3.nck");
                t_gpu
                    .snapshot_checkpoint()
                    .unwrap()
                    .save_atomic(&tmp)
                    .unwrap();
                saved_step3 = Some(tmp);
            }
        }

        // Compare final FP32 weights across ALL 20 tensors: CPU vs CUDA < 1e-4!
        let sc = t_cpu.snapshot_checkpoint().unwrap();
        let sg = t_gpu.snapshot_checkpoint().unwrap();
        let sk = t_ckpt.snapshot_checkpoint().unwrap();
        for (name, (_, wc)) in &sc.model_state {
            let (_, wg) = &sg.model_state[name];
            let (_, wk) = &sk.model_state[name];
            let err_cg = wc
                .iter()
                .zip(wg)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_gk = wg
                .iter()
                .zip(wk)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_cg < 1e-4,
                "tensor '{name}' CPU vs CUDA weight err={err_cg}"
            );
            assert!(
                err_gk < 1e-5,
                "tensor '{name}' GradCkpt weight err={err_gk}"
            );
        }

        // 4. Resume from step 3 atomic NCK1 checkpoint and run steps 3..6 -> must match continuous 6 steps!
        let ckpt_path = saved_step3.unwrap();
        let loaded = TrainingCheckpoint::load(&ckpt_path).unwrap();
        let m_res = CausalLanguageModel::new(mcfg.clone(), 0.0, 9999).unwrap();
        let mut t_res = Trainer::new(
            m_res,
            make_cfg(TrainBackend::Cuda, GradientCheckpointing::Disabled),
            10,
        )
        .unwrap();
        t_res.restore_checkpoint(&loaded).unwrap();
        for s in 3..6 {
            let mbs = make_microbatches(s, mcfg.vocab_size);
            let _ = t_res.train_step(&mbs, 0.0).unwrap();
        }
        let sr = t_res.snapshot_checkpoint().unwrap();
        for (name, (_, wg)) in &sg.model_state {
            let (_, wr) = &sr.model_state[name];
            let err_res = wg
                .iter()
                .zip(wr)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_res < 1e-6,
                "tensor '{name}' continuous vs resumed weight err={err_res}"
            );
        }
        // 5. Multi-batch validation `evaluate()` parity (guards against Stream-0 H2D vs non-blocking race!)
        let val_batches = [
            make_microbatches(10, mcfg.vocab_size),
            make_microbatches(11, mcfg.vocab_size),
        ]
        .concat();
        let val_cpu = t_cpu.evaluate(&val_batches).unwrap();
        let val_gpu = t_gpu.evaluate(&val_batches).unwrap();
        assert!(
            (val_cpu - val_gpu).abs() < 1e-4,
            "multi-batch evaluate() CPU vs CUDA mismatch: cpu={val_cpu} gpu={val_gpu}"
        );

        let _ = std::fs::remove_file(&ckpt_path);
    }
}

#[test]
fn cuda_v3_native_bf16_and_fp16_end_to_end_and_grad_ckpt_parity() {
    #[cfg(feature = "cuda")]
    {
        if nc_cuda::discover_cuda_devices()
            .unwrap_or_default()
            .is_empty()
        {
            return;
        }
        let mcfg = tiny_cfg();
        let make_cfg = |prec: Precision, ckpt: GradientCheckpointing| TrainingConfig {
            backend: TrainBackend::Cuda,
            precision: prec,
            allow_tf32: false,
            model_config: mcfg.clone(),
            micro_batch_size: 2,
            grad_accum_steps: 2,
            seq_len: 12,
            max_lr: 2e-3,
            min_lr: 2e-4,
            warmup_steps: 2,
            lr_schedule: "cosine_with_warmup".into(),
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            grad_clip: 1.0,
            grad_checkpointing: ckpt,
            ce_chunk_size: 8,
            ..TrainingConfig::default()
        };

        let mut t_f32 = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 2026).unwrap(),
            make_cfg(Precision::Fp32, GradientCheckpointing::Disabled),
            10,
        )
        .unwrap();

        let mut t_bf16 = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 2026).unwrap(),
            make_cfg(Precision::Bf16, GradientCheckpointing::Disabled),
            10,
        )
        .unwrap();

        let mut t_bf16_ckpt = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 2026).unwrap(),
            make_cfg(Precision::Bf16, GradientCheckpointing::EveryBlock),
            10,
        )
        .unwrap();

        let mut t_fp16 = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 2026).unwrap(),
            make_cfg(Precision::Fp16, GradientCheckpointing::Disabled),
            10,
        )
        .unwrap();

        let mut t_fp16_ckpt = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 2026).unwrap(),
            make_cfg(Precision::Fp16, GradientCheckpointing::EveryBlock),
            10,
        )
        .unwrap();

        for s in 0..6 {
            let mbs = make_microbatches(s, mcfg.vocab_size);
            let r32 = t_f32.train_step(&mbs, 0.0).unwrap();
            let rbf = t_bf16.train_step(&mbs, 0.0).unwrap();
            let rbf_k = t_bf16_ckpt.train_step(&mbs, 0.0).unwrap();
            let r16 = t_fp16.train_step(&mbs, 0.0).unwrap();
            let r16_k = t_fp16_ckpt.train_step(&mbs, 0.0).unwrap();

            assert!(rbf.loss.is_finite() && rbf.grad_norm.is_finite());
            assert!(r16.loss.is_finite() && r16.grad_norm.is_finite());

            // Native BF16 / FP16 vs FP32 reference
            assert!(
                (r32.loss - rbf.loss).abs() < 2e-2,
                "step {s} BF16 vs FP32 loss err: f32={} bf16={}",
                r32.loss,
                rbf.loss
            );
            assert!(
                (r32.loss - r16.loss).abs() < 1e-2,
                "step {s} FP16 vs FP32 loss err: f32={} fp16={}",
                r32.loss,
                r16.loss
            );
            // GradCkpt OFF vs ON parity inside Native BF16 & FP16
            // (step 0 forward loss is deterministic < 1e-6; multi-step GPU atomicAdd ULP jitter
            // accumulates slightly faster in 7-bit-mantissa BF16 than 10-bit-mantissa FP16)
            let bf16_ckpt_tol = if s == 0 { 1e-6 } else { 2.5e-4 };
            let fp16_ckpt_tol = if s == 0 { 1e-6 } else { 1e-4 };
            assert!(
                (rbf.loss - rbf_k.loss).abs() < bf16_ckpt_tol
                    && (rbf.grad_norm - rbf_k.grad_norm).abs() < 5e-4,
                "step {s} BF16 GradCkpt OFF vs ON mismatch: ({}, {}) vs ({}, {})",
                rbf.loss,
                rbf.grad_norm,
                rbf_k.loss,
                rbf_k.grad_norm
            );
            assert!(
                (r16.loss - r16_k.loss).abs() < fp16_ckpt_tol
                    && (r16.grad_norm - r16_k.grad_norm).abs() < 5e-4,
                "step {s} FP16 GradCkpt OFF vs ON mismatch: ({}, {}) vs ({}, {})",
                r16.loss,
                r16.grad_norm,
                r16_k.loss,
                r16_k.grad_norm
            );
        }

        // Verify native half activation storage reduces peak VRAM at realistic sequence length
        // (where activation & attention buffers dominate over the 2-byte/param weight shadow).
        let mut big_mcfg = mcfg.clone();
        big_mcfg.n_layers = 4;
        big_mcfg.max_seq_len = 256;
        let mut big_f32_cfg = make_cfg(Precision::Fp32, GradientCheckpointing::Disabled);
        big_f32_cfg.model_config = big_mcfg.clone();
        big_f32_cfg.micro_batch_size = 4;
        big_f32_cfg.seq_len = 256;
        let mut big_bf16_cfg = big_f32_cfg.clone();
        big_bf16_cfg.precision = Precision::Bf16;
        let tf = Trainer::new(
            CausalLanguageModel::new(big_mcfg.clone(), 0.0, 7).unwrap(),
            big_f32_cfg,
            1,
        )
        .unwrap();
        let tb = Trainer::new(
            CausalLanguageModel::new(big_mcfg, 0.0, 7).unwrap(),
            big_bf16_cfg,
            1,
        )
        .unwrap();
        assert!(
            tb.vram_used_bytes() < tf.vram_used_bytes(),
            "expected native BF16 VRAM ({} B) < FP32 ({} B) at bsz=4 seq=256",
            tb.vram_used_bytes(),
            tf.vram_used_bytes()
        );

        // Verify evaluate_detailed parity across FP32, Native BF16, and Native FP16
        let val_batches = make_microbatches(99, mcfg.vocab_size);
        let v32 = t_f32.evaluate(&val_batches).unwrap();
        let vbf = t_bf16.evaluate(&val_batches).unwrap();
        let v16 = t_fp16.evaluate(&val_batches).unwrap();
        assert!(
            (v32 - vbf).abs() < 2e-2 && (v32 - v16).abs() < 1e-2,
            "val parity mismatch: f32={v32} bf16={vbf} fp16={v16}"
        );
    }
}

#[test]
fn tiled_sram_vs_cublas_strided_end_to_end_training_parity_and_vram_savings() {
    #[cfg(feature = "cuda")]
    {
        if nc_cuda::discover_cuda_devices()
            .unwrap_or_default()
            .is_empty()
        {
            return;
        }
        // head_dim = 64 (matches RustAI-100M!), GQA 4/2
        let mcfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 128,
            d_model: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 512,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let make_cfg =
            |prec: Precision, attn: nc_train::AttentionBackend, seq: usize| TrainingConfig {
                backend: TrainBackend::Cuda,
                attention_backend: attn,
                precision: prec,
                allow_tf32: false,
                model_config: mcfg.clone(),
                micro_batch_size: 2,
                grad_accum_steps: 2,
                seq_len: seq,
                max_lr: 5e-4,
                min_lr: 5e-5,
                warmup_steps: 2,
                lr_schedule: "cosine_with_warmup".into(),
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.04,
                grad_clip: 1.0,
                grad_checkpointing: GradientCheckpointing::Disabled,
                ce_chunk_size: 16,
                ..TrainingConfig::default()
            };

        for (prec, loss_tol) in [
            (Precision::Fp32, 2e-4),
            (Precision::Bf16, 2e-2),
            (Precision::Fp16, 5e-3),
        ] {
            let mut t_cublas = Trainer::new(
                CausalLanguageModel::new(mcfg.clone(), 0.0, 555).unwrap(),
                make_cfg(prec, nc_train::AttentionBackend::CublasStrided, 37),
                6,
            )
            .unwrap();
            let mut t_tiled = Trainer::new(
                CausalLanguageModel::new(mcfg.clone(), 0.0, 555).unwrap(),
                make_cfg(prec, nc_train::AttentionBackend::TiledSram, 37),
                6,
            )
            .unwrap();

            for s in 0..4 {
                let bsz = 2usize;
                let seq = 37usize;
                let mbs: Vec<TokenBatch> = (0..2)
                    .map(|g| {
                        let n = bsz * seq;
                        let ids: Vec<u32> = (0..n)
                            .map(|i| (((i * 13 + s * 7 + g * 5 + 1) % 127) + 1) as u32)
                            .collect();
                        let tgts: Vec<i32> = (0..n)
                            .map(|i| {
                                if i % 8 == 0 {
                                    -100
                                } else {
                                    (((i * 19 + s * 3 + g * 7 + 1) % 127) + 1) as i32
                                }
                            })
                            .collect();
                        let sup = tgts.iter().filter(|&&t| t != -100).count();
                        TokenBatch {
                            bsz,
                            seq_len: seq,
                            input_ids: ids,
                            targets: tgts,
                            all_tokens: n,
                            non_pad_tokens: n,
                            supervised_tokens: sup,
                        }
                    })
                    .collect();
                let rc = t_cublas.train_step(&mbs, 0.0).unwrap();
                let rt = t_tiled.train_step(&mbs, 0.0).unwrap();
                assert!(
                    (rc.loss - rt.loss).abs() < loss_tol,
                    "prec={prec} step={s} TiledSram vs CublasStrided loss mismatch: tiled={} cublas={}",
                    rt.loss,
                    rc.loss
                );
            }
        }

        // Verify substantial O(S) VRAM reduction at seq=512 (no [B,H,S,S] scratch!)
        let tc = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 1).unwrap(),
            make_cfg(
                Precision::Bf16,
                nc_train::AttentionBackend::CublasStrided,
                512,
            ),
            1,
        )
        .unwrap();
        let tt = Trainer::new(
            CausalLanguageModel::new(mcfg.clone(), 0.0, 1).unwrap(),
            make_cfg(Precision::Bf16, nc_train::AttentionBackend::TiledSram, 512),
            1,
        )
        .unwrap();
        assert!(
            tt.vram_used_bytes() < tc.vram_used_bytes(),
            "expected TiledSram VRAM ({} B) < CublasStrided ({} B) at seq=512",
            tt.vram_used_bytes(),
            tc.vram_used_bytes()
        );
    }
}
