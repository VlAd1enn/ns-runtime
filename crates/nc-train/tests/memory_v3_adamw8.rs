//! Phase IV Step 5 (`v0.17.0`): NC Memory v3 (`MemoryPlanner`) + Block-Wise 8-Bit `AdamW8`
//! CPU & CUDA parity, VRAM reduction, checkpoint resume, and tight-budget auto-adaptation tests.

use nc_amp::Precision;
#[cfg(feature = "cuda")]
use nc_autograd::{Parameter, ParameterStore};
use nc_core::{ModelArchitecture, ModelConfig};
use nc_data::TokenBatch;
#[cfg(feature = "cuda")]
use nc_graph::GradientCheckpointing;
use nc_nn::CausalLanguageModel;
#[cfg(feature = "cuda")]
use nc_nn::presets;
#[cfg(feature = "cuda")]
use nc_optim::{AdamW8, AdamW8Config, Optimizer};
#[cfg(feature = "cuda")]
use nc_train::RestoreMode;
use nc_train::{TrainBackend, Trainer, TrainingConfig};

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 128,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 64,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

fn synthetic_batch(bsz: usize, seq_len: usize, vocab: u32, seed: u32) -> TokenBatch {
    let mut input_ids = Vec::with_capacity(bsz * seq_len);
    let mut targets = Vec::with_capacity(bsz * seq_len);
    for b in 0..bsz {
        for s in 0..seq_len {
            let tok = ((b * 31 + s * 17 + seed as usize) % (vocab as usize - 2) + 2) as u32;
            let nxt = ((b * 31 + (s + 1) * 17 + seed as usize) % (vocab as usize - 2) + 2) as i32;
            input_ids.push(tok);
            targets.push(nxt);
        }
    }
    TokenBatch {
        bsz,
        seq_len,
        all_tokens: bsz * seq_len,
        non_pad_tokens: bsz * seq_len,
        supervised_tokens: bsz * seq_len,
        input_ids,
        targets,
    }
}

#[test]
fn cpu_adamw8_tracks_fp32_adamw_on_transformer() {
    let mcfg = tiny_cfg();
    let mb = synthetic_batch(2, 16, mcfg.vocab_size as u32, 7);

    let mut cfg_fp32 = TrainingConfig {
        model_config: mcfg.clone(),
        ..TrainingConfig::default()
    };
    cfg_fp32.backend = TrainBackend::Cpu;
    cfg_fp32.precision = Precision::Fp32;
    cfg_fp32.micro_batch_size = 2;
    cfg_fp32.seq_len = 16;
    cfg_fp32.max_lr = 3e-3;
    cfg_fp32.min_lr = 3e-3;
    cfg_fp32.warmup_steps = 0;
    cfg_fp32.optimizer_8bit = false;

    let mut cfg_8b = cfg_fp32.clone();
    cfg_8b.optimizer_8bit = true;

    let mut t_fp32 = Trainer::new(
        CausalLanguageModel::new(mcfg.clone(), 0.0, 42).unwrap(),
        cfg_fp32,
        20,
    )
    .unwrap();
    let mut t_8b =
        Trainer::new(CausalLanguageModel::new(mcfg, 0.0, 42).unwrap(), cfg_8b, 20).unwrap();

    let mut loss_fp32 = 0.0;
    let mut loss_8b = 0.0;
    for _ in 0..12 {
        loss_fp32 = t_fp32
            .train_step(std::slice::from_ref(&mb), 0.0)
            .unwrap()
            .loss;
        loss_8b = t_8b
            .train_step(std::slice::from_ref(&mb), 0.0)
            .unwrap()
            .loss;
    }
    assert!(loss_fp32 < 3.5, "fp32 did not converge: {loss_fp32}");
    assert!(loss_8b < 3.5, "adamw8 did not converge: {loss_8b}");
    assert!(
        (loss_fp32 - loss_8b).abs() < 0.05,
        "loss diverged: fp32={loss_fp32:.5} vs adamw8={loss_8b:.5}"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn gpu_adamw8_kernel_parity_vram_savings_checkpoint_and_auto_plan() {
    use nc_cuda::{ADAMW8_GPU_BLOCK_SIZE, CudaBackend, ParamMeta8Gpu, build_adamw8_blocks};

    if nc_cuda::discover_cuda_devices()
        .unwrap_or_default()
        .is_empty()
    {
        eprintln!("Skipping CUDA AdamW8 test (no CUDA device)");
        return;
    }

    // 1. Direct kernel parity: GPU `nc_multi_tensor_adamw8_f32` vs CPU `AdamW8` across odd sizes
    //    (17 = exact FP32 fallback, 256 = 1 block, 513 = 3 blocks w/ tail = 1!)
    let gpu = CudaBackend::new(0, None).unwrap();
    let alloc = gpu.allocator();
    let shapes: [(&str, Vec<usize>, bool); 3] = [
        ("norm1d", vec![17], false),
        ("mat_exact", vec![16, 16], true),
        ("mat_tail", vec![19, 27], true), // 513 elems -> 2 full blocks + 1 tail elem!
    ];
    let lr = 2e-3f64;
    let beta1 = 0.9f64;
    let beta2 = 0.95f64;
    let eps = 1e-8f64;
    let wd = 0.1f64;

    let mut store = ParameterStore::new();
    let mut cpu_opt = AdamW8::new(AdamW8Config {
        lr,
        beta1,
        beta2,
        eps,
        weight_decay: wd,
        block_size: 256,
        min_8bit_numel: 256,
    });

    struct GpuBufSet {
        w: nc_cuda::CudaBuffer,
        wh: Option<nc_cuda::CudaBuffer>,
        g: nc_cuda::CudaBuffer,
        m: nc_cuda::CudaBuffer,
        s: nc_cuda::CudaBuffer,
        ms: Option<nc_cuda::CudaBuffer>,
        ss: Option<nc_cuda::CudaBuffer>,
        numel: usize,
        decay: bool,
        is8: bool,
    }

    let mut gsets = Vec::new();
    for (pi, (name, sh, is8)) in shapes.iter().enumerate() {
        let numel: usize = sh.iter().product();
        let init: Vec<f32> = (0..numel)
            .map(|i| (((pi * 1000 + i) as f32) * 0.17).sin() * 0.5)
            .collect();
        let p = Parameter::new(*name, sh.clone(), init.clone()).unwrap();
        store.register(p);

        let w = alloc.upload_f32(&init).unwrap();
        let wh = if *is8 {
            Some(alloc.alloc(numel * 2).unwrap())
        } else {
            None
        };
        let g = alloc.alloc_zeroed(numel * 4).unwrap();
        let (m, s, ms, ss) = if *is8 {
            let nb = numel.div_ceil(ADAMW8_GPU_BLOCK_SIZE);
            (
                alloc.alloc_zeroed(numel).unwrap(),
                alloc.alloc_zeroed(numel).unwrap(),
                Some(alloc.alloc_zeroed(nb * 4).unwrap()),
                Some(alloc.alloc_zeroed(nb * 4).unwrap()),
            )
        } else {
            (
                alloc.alloc_zeroed(numel * 4).unwrap(),
                alloc.alloc_zeroed(numel * 4).unwrap(),
                None,
                None,
            )
        };
        gsets.push(GpuBufSet {
            w,
            wh,
            g,
            m,
            s,
            ms,
            ss,
            numel,
            decay: sh.len() >= 2,
            is8: *is8,
        });
    }

    let metas: Vec<ParamMeta8Gpu> = gsets
        .iter()
        .map(|b| ParamMeta8Gpu {
            w_f32: b.w.device_ptr(),
            w_half: b.wh.as_ref().map_or(0, |x| x.device_ptr()),
            g_f32: b.g.device_ptr(),
            m_buf: b.m.device_ptr(),
            s_buf: b.s.device_ptr(),
            m_scales: b.ms.as_ref().map_or(0, |x| x.device_ptr()),
            s_scales: b.ss.as_ref().map_or(0, |x| x.device_ptr()),
            numel: b.numel as u32,
            decay: u32::from(b.decay),
            is_8bit: u32::from(b.is8),
            _pad: 0,
        })
        .collect();
    let blocks = build_adamw8_blocks(&metas);
    let d_metas = alloc
        .upload_bytes(unsafe {
            std::slice::from_raw_parts(
                metas.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&metas[..]),
            )
        })
        .unwrap();
    let d_blocks = alloc
        .upload_bytes(unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&blocks[..]),
            )
        })
        .unwrap();

    for step in 1..=10i32 {
        for (pi, p) in store.params().iter().enumerate() {
            let grad: Vec<f32> = (0..p.numel())
                .map(|i| (((step as usize * 313 + pi * 97 + i) as f32) * 0.073).cos() * 0.2)
                .collect();
            p.accumulate_grad(&grad);
            gsets[pi].g.copy_from_host_f32(&grad).unwrap();
        }
        cpu_opt.step(&store);
        cpu_opt.zero_grad(&store);

        let bc1 = 1.0 - beta1.powi(step);
        let bc2 = 1.0 - beta2.powi(step);
        gpu.multi_tensor_adamw8_f32(
            &d_metas,
            &d_blocks,
            blocks.len(),
            (1.0 - lr * wd) as f32,
            beta1 as f32,
            (1.0 - beta1) as f32,
            beta2 as f32,
            (1.0 - beta2) as f32,
            (lr / bc1) as f32,
            (1.0 / bc2.sqrt()) as f32,
            eps as f32,
            1.0,
            1, // BF16 shadow sync
        )
        .unwrap();
        gpu.synchronize().unwrap();
    }
    gpu.synchronize().unwrap();

    for (pi, p) in store.params().iter().enumerate() {
        let mut gw = vec![0.0f32; p.numel()];
        gsets[pi].w.copy_to_host_f32(&mut gw).unwrap();
        let cw = p.data_vec();
        let max_diff = gw
            .iter()
            .zip(&cw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-5,
            "GPU vs CPU AdamW8 mismatch on param {}: max_diff={max_diff:.3e}",
            p.name
        );
    }

    // 2. End-to-end GPU Transformer test on RustAI-5M: verify VRAM drops & checkpoint resumes!
    let m5 = presets::rustai_5m();
    let mb = synthetic_batch(2, 64, m5.vocab_size as u32, 11);

    let mut cfg_fp32 = TrainingConfig {
        model_config: m5.clone(),
        ..TrainingConfig::default()
    };
    cfg_fp32.backend = TrainBackend::Cuda;
    cfg_fp32.precision = Precision::Bf16;
    cfg_fp32.micro_batch_size = 2;
    cfg_fp32.seq_len = 64;
    cfg_fp32.max_lr = 1e-3;
    cfg_fp32.min_lr = 1e-3;
    cfg_fp32.warmup_steps = 0;
    cfg_fp32.optimizer_8bit = false;

    let mut cfg_8b = cfg_fp32.clone();
    cfg_8b.optimizer_8bit = true;

    let mut t_fp32 = Trainer::new(
        CausalLanguageModel::new(m5.clone(), 0.0, 99).unwrap(),
        cfg_fp32,
        10,
    )
    .unwrap();
    let vram_fp32 = t_fp32.vram_used_bytes();

    let mut t_8b = Trainer::new(
        CausalLanguageModel::new(m5.clone(), 0.0, 99).unwrap(),
        cfg_8b.clone(),
        10,
    )
    .unwrap();
    let vram_8b = t_8b.vram_used_bytes();

    // RustAI-5M (~4.9M params): FP32 AdamW = ~39 MB moments vs AdamW8 = ~10 MB -> >= 25 MB saved!
    assert!(
        vram_fp32 > vram_8b + 25 * 1024 * 1024,
        "expected >=25 MiB VRAM drop on RustAI-5M: fp32={} vs 8b={}",
        vram_fp32,
        vram_8b
    );

    let mut l_fp32 = 0.0;
    let mut l_8b = 0.0;
    for _ in 0..6 {
        l_fp32 = t_fp32
            .train_step(std::slice::from_ref(&mb), 0.0)
            .unwrap()
            .loss;
        l_8b = t_8b
            .train_step(std::slice::from_ref(&mb), 0.0)
            .unwrap()
            .loss;
    }
    assert!(
        (l_fp32 - l_8b).abs() < 0.03,
        "GPU RustAI-5M BF16 loss diverged: fp32={l_fp32:.5} vs adamw8={l_8b:.5}"
    );

    // Checkpoint snapshot & strict restore roundtrip on GPU AdamW8
    let ckpt = t_8b.snapshot_checkpoint().unwrap();
    assert_eq!(ckpt.optimizer_state.optimizer_type, "adamw8");
    let mut t_8b_resumed =
        Trainer::new(CausalLanguageModel::new(m5, 0.0, 1234).unwrap(), cfg_8b, 10).unwrap();
    t_8b_resumed
        .restore_checkpoint_with_mode(&ckpt, RestoreMode::Strict)
        .unwrap();
    let next_a = t_8b
        .train_step(std::slice::from_ref(&mb), 0.0)
        .unwrap()
        .loss;
    let next_b = t_8b_resumed
        .train_step(std::slice::from_ref(&mb), 0.0)
        .unwrap()
        .loss;
    assert!(
        (next_a - next_b).abs() < 1e-4,
        "AdamW8 strict checkpoint resume drift: {next_a:.6} vs {next_b:.6}"
    );

    // 3. Auto Memory Planner on tight budget (2.2 GiB on 100M spec)
    let m100 = presets::rustai_100m();
    let mut tight_cfg = TrainingConfig {
        model_config: m100.clone(),
        ..TrainingConfig::default()
    };
    tight_cfg.precision = Precision::Bf16;
    tight_cfg.micro_batch_size = 4;
    tight_cfg.grad_accum_steps = 8;
    tight_cfg.seq_len = 1024;
    tight_cfg.grad_checkpointing = GradientCheckpointing::Disabled;
    tight_cfg.optimizer_8bit = false;
    tight_cfg.vram_budget_bytes = Some(2200 * 1024 * 1024);
    tight_cfg.auto_memory_plan = true;
    let plan = Trainer::plan_memory(&m100, &tight_cfg, true);
    assert!(
        plan.fits_budget,
        "100M auto plan should fit 2.2 GiB: {plan:?}"
    );
    assert!(plan.grad_ckpt_every_block);
    assert!(plan.optimizer_8bit);
    assert!(plan.effective_batch_size >= 32);
}
