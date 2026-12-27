//! End-to-end CUDA Full GPU and Hybrid CPU/GPU Transformer forward parity tests vs CPU reference.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use nc_attention::KvCache;
use nc_core::{BackendKind, DType, DeviceError, ModelArchitecture, ModelConfig, RopeStyle};
use nc_cpu::CpuBackend;
use nc_cuda::{CudaBackend, CudaExecutionPlan};
use nc_model::{
    DecodeScratch, GpuSessionState, GpuTransformerWeights, ModelWeights, TransformerModel,
};
use nc_profiler::Profiler;

fn verify_full_and_hybrid_gpu_parity(cfg: ModelConfig, seed: f32) {
    let gpu = match CudaBackend::new(0, None) {
        Ok(b) => Arc::new(b),
        Err(DeviceError::Unavailable(_)) => return,
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };
    let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), seed).unwrap());
    let cpu_be = Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(2)));
    let cpu_model = TransformerModel::new(Arc::clone(&weights), cpu_be).unwrap();

    let tokens = [1u32, 7, 15, 3, 29, 12, 5];
    let mut prof = Profiler::disabled();

    // 1. CPU reference logits
    let mut kv_cpu = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_cpu = DecodeScratch::new(&cfg, cfg.max_seq_len);
    for (p, &tid) in tokens.iter().enumerate() {
        cpu_model
            .forward_token(tid, p, &mut kv_cpu, &mut sc_cpu, &mut prof)
            .unwrap();
    }

    // 2. Full GPU (all layers + LM head in VRAM)
    let (free, _) = gpu.context().memory_info().unwrap();
    let full_plan = CudaExecutionPlan::plan(
        BackendKind::Cuda,
        &cfg,
        DType::F32,
        DType::F32,
        cfg.max_seq_len,
        free,
        Some(cfg.n_layers),
        None,
    );
    let gw_full = Arc::new(
        GpuTransformerWeights::upload(Arc::clone(&gpu), &weights, full_plan, cfg.max_seq_len)
            .unwrap(),
    );
    let mut gs_full = GpuSessionState::new(gw_full, &cfg, cfg.max_seq_len).unwrap();
    let mut kv_full = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_full = DecodeScratch::new(&cfg, cfg.max_seq_len);
    gs_full
        .prefill_tokens(
            &cpu_model,
            &tokens,
            0,
            &mut kv_full,
            &mut sc_full,
            &mut prof,
        )
        .unwrap();

    let max_ae_full: f32 = sc_cpu
        .logits
        .iter()
        .zip(&sc_full.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        max_ae_full < 1e-4,
        "Full GPU vs CPU maxAE={max_ae_full} ({:?})",
        cfg.architecture
    );

    // 3. Hybrid CPU/GPU (first half of layers in VRAM, second half + LM head on CPU!)
    let hybrid_layers = (cfg.n_layers / 2).max(1);
    let hybrid_plan = CudaExecutionPlan::plan(
        BackendKind::Cuda,
        &cfg,
        DType::F32,
        DType::F32,
        cfg.max_seq_len,
        free,
        Some(hybrid_layers),
        None,
    );
    let gw_hyb = Arc::new(
        GpuTransformerWeights::upload(Arc::clone(&gpu), &weights, hybrid_plan, cfg.max_seq_len)
            .unwrap(),
    );
    let mut gs_hyb = GpuSessionState::new(gw_hyb, &cfg, cfg.max_seq_len).unwrap();
    let mut kv_hyb = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_hyb = DecodeScratch::new(&cfg, cfg.max_seq_len);
    gs_hyb
        .prefill_tokens(&cpu_model, &tokens, 0, &mut kv_hyb, &mut sc_hyb, &mut prof)
        .unwrap();

    let max_ae_hyb: f32 = sc_cpu
        .logits
        .iter()
        .zip(&sc_hyb.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        max_ae_hyb < 1e-4,
        "Hybrid GPU/CPU ({hybrid_layers}/{}) vs CPU maxAE={max_ae_hyb}",
        cfg.n_layers
    );
}

#[test]
fn full_gpu_and_hybrid_parity_for_rustai_qwen2_qwen3_and_llama() {
    // 1. RustAI / Llama HalfSplit
    verify_full_and_hybrid_gpu_parity(
        ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 64,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 256,
            max_seq_len: 64,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        },
        0.05,
    );

    // 2. Qwen2/2.5 (QKV bias + HalfSplit)
    verify_full_and_hybrid_gpu_parity(
        ModelConfig {
            architecture: ModelArchitecture::Qwen,
            vocab_size: 64,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 256,
            max_seq_len: 64,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            has_qkv_bias: true,
            ..ModelConfig::default()
        },
        0.05,
    );

    // 3. Qwen3 Dense (QK-norm + head_dim_override + untied lm_head)
    verify_full_and_hybrid_gpu_parity(
        ModelConfig {
            architecture: ModelArchitecture::Qwen,
            vocab_size: 64,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 128,
            max_seq_len: 64,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: false,
            head_dim_override: Some(32),
            has_qk_norm: true,
            ..ModelConfig::default()
        },
        0.05,
    );

    // 4. GGUF Llama (Interleaved RoPE + untied lm_head + sliding window)
    verify_full_and_hybrid_gpu_parity(
        ModelConfig {
            architecture: ModelArchitecture::Llama,
            vocab_size: 64,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 256,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            tie_embeddings: false,
            rope_style: RopeStyle::Interleaved,
            sliding_window: Some(4),
            ..ModelConfig::default()
        },
        0.05,
    );
}

/// Regression test for P0 Stream-0 H2D race during sequential quantized prefill (`v0.19.0`).
///
/// When quantized models (`Q8_0`/`Q4_0`) prefill multiple tokens via sequential `forward_token`
/// with host-side embedding lookup (`!did_gpu_emb`), `copy_from_host_f32` runs on CUDA Stream 0
/// while compute runs on a non-blocking stream. Without synchronizing before H2D upload,
/// token `t+1` overwrote `d_x` mid-flight and corrupted KV cache & output logits.
#[test]
fn quantized_multitoken_prefill_matches_cpu_without_stream0_h2d_race() {
    use nc_formats::{NcmWriteTensor, NcmWriter};
    use nc_quant::{quantize_q4_0, quantize_q8_0};

    let gpu = match CudaBackend::new(0, None) {
        Ok(b) => Arc::new(b),
        Err(DeviceError::Unavailable(_)) => return,
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };

    let cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 128,
        d_model: 128,
        n_layers: 4,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 256,
        max_seq_len: 64,
        rope_theta: 50_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    let det_vec = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(997))) % 1009) as f32
                    / 1009.0
                    - 0.5;
                x * scale
            })
            .collect()
    };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let mut tensors: Vec<(String, DType, Vec<usize>, Vec<u8>)> = Vec::new();
    let tok_emb = det_vec(cfg.vocab_size * cfg.d_model, 1, 0.2);
    tensors.push((
        "tok_emb.weight".into(),
        DType::Q8_0,
        vec![cfg.vocab_size, cfg.d_model],
        quantize_q8_0(&tok_emb).unwrap(),
    ));
    let kv_dim = cfg.kv_dim();
    for l in 0..cfg.n_layers {
        let norm = vec![1.0f32; cfg.d_model];
        tensors.push((
            format!("layers.{l}.attn_norm.weight"),
            DType::F32,
            vec![cfg.d_model],
            f32_bytes(&norm),
        ));
        tensors.push((
            format!("layers.{l}.attn.wq.weight"),
            DType::Q4_0,
            vec![cfg.d_model, cfg.d_model],
            quantize_q4_0(&det_vec(cfg.d_model * cfg.d_model, 10 + l * 7, 0.12)).unwrap(),
        ));
        tensors.push((
            format!("layers.{l}.attn.wk.weight"),
            DType::Q4_0,
            vec![kv_dim, cfg.d_model],
            quantize_q4_0(&det_vec(kv_dim * cfg.d_model, 11 + l * 7, 0.12)).unwrap(),
        ));
        tensors.push((
            format!("layers.{l}.attn.wv.weight"),
            DType::Q4_0,
            vec![kv_dim, cfg.d_model],
            quantize_q4_0(&det_vec(kv_dim * cfg.d_model, 12 + l * 7, 0.12)).unwrap(),
        ));
        tensors.push((
            format!("layers.{l}.attn.wo.weight"),
            DType::Q4_0,
            vec![cfg.d_model, cfg.d_model],
            quantize_q4_0(&det_vec(cfg.d_model * cfg.d_model, 13 + l * 7, 0.12)).unwrap(),
        ));
        tensors.push((
            format!("layers.{l}.ffn_norm.weight"),
            DType::F32,
            vec![cfg.d_model],
            f32_bytes(&norm),
        ));
        tensors.push((
            format!("layers.{l}.ffn.w_gate.weight"),
            DType::Q4_0,
            vec![cfg.d_ff, cfg.d_model],
            quantize_q4_0(&det_vec(cfg.d_ff * cfg.d_model, 14 + l * 7, 0.12)).unwrap(),
        ));
        tensors.push((
            format!("layers.{l}.ffn.w_up.weight"),
            DType::Q4_0,
            vec![cfg.d_ff, cfg.d_model],
            quantize_q4_0(&det_vec(cfg.d_ff * cfg.d_model, 15 + l * 7, 0.12)).unwrap(),
        ));
        tensors.push((
            format!("layers.{l}.ffn.w_down.weight"),
            DType::Q4_0,
            vec![cfg.d_model, cfg.d_ff],
            quantize_q4_0(&det_vec(cfg.d_model * cfg.d_ff, 16 + l * 7, 0.12)).unwrap(),
        ));
    }
    tensors.push((
        "final_norm.weight".into(),
        DType::F32,
        vec![cfg.d_model],
        f32_bytes(&vec![1.0f32; cfg.d_model]),
    ));

    let tmp_path = std::env::temp_dir().join(format!(
        "nc_test_quant_prefill_parity_{}.ncm",
        std::process::id()
    ));
    let write_refs: Vec<NcmWriteTensor<'_>> = tensors
        .iter()
        .map(|(name, dtype, shape, data)| NcmWriteTensor {
            name: name.as_str(),
            dtype: *dtype,
            shape: shape.clone(),
            data: data.as_slice(),
        })
        .collect();
    NcmWriter::write_file(&tmp_path, &cfg, &write_refs).unwrap();

    let weights = Arc::new(ModelWeights::load(&tmp_path, false).unwrap());
    let _ = std::fs::remove_file(&tmp_path);

    let cpu_be = Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(2)));
    let cpu_model = TransformerModel::new(Arc::clone(&weights), cpu_be).unwrap();

    // 16-token prompt (long enough to expose any async Stream-0 H2D overwrite race).
    let prompt: Vec<u32> = (1..=16).map(|i| (i * 7) % cfg.vocab_size as u32).collect();
    let mut prof = Profiler::disabled();

    let mut kv_cpu = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_cpu = DecodeScratch::new(&cfg, cfg.max_seq_len);
    for (p, &tid) in prompt.iter().enumerate() {
        cpu_model
            .forward_token(tid, p, &mut kv_cpu, &mut sc_cpu, &mut prof)
            .unwrap();
    }
    let cpu_next = argmax(&sc_cpu.logits);

    let (free, _) = gpu.context().memory_info().unwrap();
    let plan = CudaExecutionPlan::plan_v2(
        BackendKind::Cuda,
        &cfg,
        DType::Q4_0,
        DType::Q8_0,
        DType::F16,
        cfg.max_seq_len,
        free,
        Some(cfg.n_layers),
        None,
    );
    let gw = Arc::new(
        GpuTransformerWeights::upload(Arc::clone(&gpu), &weights, plan, cfg.max_seq_len).unwrap(),
    );
    let mut gs = GpuSessionState::new(gw, &cfg, cfg.max_seq_len).unwrap();
    let mut kv_gpu = KvCache::new(&cfg, cfg.max_seq_len, DType::F16).unwrap();
    let mut sc_gpu = DecodeScratch::new(&cfg, cfg.max_seq_len);
    gs.prefill_tokens(&cpu_model, &prompt, 0, &mut kv_gpu, &mut sc_gpu, &mut prof)
        .unwrap();
    let gpu_next = argmax(&sc_gpu.logits);

    let max_ae: f32 = sc_cpu
        .logits
        .iter()
        .zip(&sc_gpu.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert_eq!(
        cpu_next, gpu_next,
        "quantized multi-token prefill top-1 mismatch (max_ae={max_ae})"
    );
    assert!(
        max_ae < 1e-3,
        "quantized multi-token prefill logit drift max_ae={max_ae} (Stream-0 H2D race?)"
    );

    // Also verify 4 subsequent greedy decode steps match CPU identically.
    let mut cur_tok = cpu_next;
    for step in 0..4 {
        let pos = prompt.len() + step;
        cpu_model
            .forward_token(cur_tok, pos, &mut kv_cpu, &mut sc_cpu, &mut prof)
            .unwrap();
        gs.forward_token(
            &cpu_model,
            cur_tok,
            pos,
            &mut kv_gpu,
            &mut sc_gpu,
            &mut prof,
            true,
        )
        .unwrap();
        let c = argmax(&sc_cpu.logits);
        let g = argmax(&sc_gpu.logits);
        let step_ae: f32 = sc_cpu
            .logits
            .iter()
            .zip(&sc_gpu.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert_eq!(c, g, "decode step {step} mismatch (max_ae={step_ae})");
        assert!(step_ae < 1e-3, "decode step {step} max_ae={step_ae}");
        cur_tok = c;
    }
}

fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
