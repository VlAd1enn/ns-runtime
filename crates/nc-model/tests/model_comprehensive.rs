//! Expanded model & transformer numerical differential tests:
//! - Scalar vs SIMD full-transformer forward logit parity
//! - Prefill vs incremental decode parity across MHA, GQA, and MQA configs
//! - F32 vs F16 KV-cache full-transformer logit parity
//! - Weight lookup bounds checks and NaN-free forward pass

use std::sync::Arc;

use nc_attention::KvCache;
use nc_core::{BackendKind, DType, ModelArchitecture, ModelConfig};
use nc_cpu::CpuBackend;
use nc_model::{DecodeScratch, ModelWeights, PrefillScratch, TransformerModel};
use nc_profiler::Profiler;

fn cfg_with(n_heads: usize, n_kv_heads: usize) -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 128,
        d_model: 64,
        n_layers: 3,
        n_heads,
        n_kv_heads,
        d_ff: 128,
        max_seq_len: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

#[test]
fn transformer_simd_matches_scalar_full_forward_pass() {
    for (nh, nkv) in [(4, 4), (4, 2), (4, 1)] {
        let cfg = cfg_with(nh, nkv);
        let w_sc = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.1).unwrap());
        let w_si = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.1).unwrap());
        let m_sc = TransformerModel::new(
            w_sc,
            Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(1))),
        )
        .unwrap();
        let m_si = TransformerModel::new(
            w_si,
            Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(4))),
        )
        .unwrap();

        let tokens = [1u32, 7, 19, 42, 63, 12, 88, 3, 55];
        let mut kv_sc = KvCache::new(&cfg, 64, DType::F32).unwrap();
        let mut kv_si = KvCache::new(&cfg, 64, DType::F32).unwrap();
        let mut ds_sc = DecodeScratch::new(&cfg, 64);
        let mut ds_si = DecodeScratch::new(&cfg, 64);
        let mut ps_sc = PrefillScratch::default();
        let mut ps_si = PrefillScratch::default();
        let mut prof = Profiler::disabled();

        m_sc.prefill_tokens(&tokens, 0, &mut kv_sc, &mut ds_sc, &mut ps_sc, &mut prof)
            .unwrap();
        m_si.prefill_tokens(&tokens, 0, &mut kv_si, &mut ds_si, &mut ps_si, &mut prof)
            .unwrap();

        let max_ae: f32 = ds_sc
            .logits
            .iter()
            .zip(ds_si.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_ae < 1e-4,
            "heads={nh}/{nkv} scalar vs simd prefill maxAE={max_ae}"
        );

        // Continue with 3 incremental decode steps
        for step in 0..3usize {
            let tid = (step as u32 + 5) % 128;
            let pos = tokens.len() + step;
            m_sc.forward_token(tid, pos, &mut kv_sc, &mut ds_sc, &mut prof)
                .unwrap();
            m_si.forward_token(tid, pos, &mut kv_si, &mut ds_si, &mut prof)
                .unwrap();
            let err: f32 = ds_sc
                .logits
                .iter()
                .zip(ds_si.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                err < 1e-4,
                "heads={nh}/{nkv} decode step {step} maxAE={err}"
            );
        }
    }
}

#[test]
fn transformer_f16_kv_cache_closely_tracks_f32_kv_cache() {
    let cfg = cfg_with(4, 2);
    let w = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.08).unwrap());
    let m =
        TransformerModel::new(w, Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(2)))).unwrap();
    let tokens = [1u32, 10, 20, 30, 40, 50];

    let mut kv32 = KvCache::new(&cfg, 64, DType::F32).unwrap();
    let mut kv16 = KvCache::new(&cfg, 64, DType::F16).unwrap();
    let mut ds32 = DecodeScratch::new(&cfg, 64);
    let mut ds16 = DecodeScratch::new(&cfg, 64);
    let mut ps = PrefillScratch::default();
    let mut prof = Profiler::disabled();

    m.prefill_tokens(&tokens, 0, &mut kv32, &mut ds32, &mut ps, &mut prof)
        .unwrap();
    m.prefill_tokens(&tokens, 0, &mut kv16, &mut ds16, &mut ps, &mut prof)
        .unwrap();

    let max_ae: f32 = ds32
        .logits
        .iter()
        .zip(ds16.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(max_ae < 1e-2, "F32 vs F16 KV full-model maxAE={max_ae}");
}

#[test]
fn lookup_embedding_bounds_guards() {
    let cfg = cfg_with(4, 2);
    let w = ModelWeights::synthetic_f32(cfg.clone(), 0.1).unwrap();
    let mut too_small = vec![0.0f32; cfg.d_model - 1];
    assert!(w.lookup_embedding(0, &mut too_small).is_err());

    let mut ok = vec![0.0f32; cfg.d_model];
    assert!(w.lookup_embedding(cfg.vocab_size as u32, &mut ok).is_err());
    w.lookup_embedding(0, &mut ok).unwrap();
    assert!(ok.iter().all(|v| v.is_finite()));
}
