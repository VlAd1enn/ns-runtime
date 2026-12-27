//! Actual Transformer prefill reuse and numerical parity for pooled worker scratch.
use std::sync::Arc;

use ns_attention::KvCache;
use ns_core::{BackendKind, DType, ModelConfig};
use ns_cpu::CpuBackend;
use ns_model::{DecodeScratch, ModelWeights, PrefillScratch, TransformerModel};
use ns_profiler::Profiler;

#[test]
fn pooled_model_prefill_reuses_worker_bytes_and_matches_incremental_decode() {
    let cfg = ModelConfig {
        vocab_size: 128,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 64,
        ..ModelConfig::default()
    };
    let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.075).unwrap());
    let tokens: Vec<u32> = (0..24).map(|p| (p * 7 + 4) % 128).collect();

    for dtype in [DType::F32, DType::F16] {
        for threads in [1, 2] {
            let backend = Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(threads)));
            let model = TransformerModel::new(weights.clone(), backend).unwrap();
            let mut kv = KvCache::new(&cfg, cfg.max_seq_len, dtype).unwrap();
            let mut scratch = DecodeScratch::new(&cfg, cfg.max_seq_len);
            let mut prefill = PrefillScratch::default();
            let mut profiler = Profiler::disabled();
            assert_eq!(model.prefill_attention_pool_stats().fresh_allocations, 0);
            model
                .prefill_tokens(
                    &tokens,
                    0,
                    &mut kv,
                    &mut scratch,
                    &mut prefill,
                    &mut profiler,
                )
                .unwrap();
            let once = scratch.logits.clone();
            let first = model.prefill_attention_pool_stats();
            assert!(first.fresh_allocations >= 1);
            assert!(first.fresh_allocations <= threads as u64);
            assert!(first.cached_count <= threads);
            let per_worker_bytes = (tokens.len()
                + if dtype == DType::F32 {
                    0
                } else {
                    cfg.head_dim()
                })
                * 4;
            assert_eq!(first.cached_bytes, first.cached_count * per_worker_bytes);
            assert!(first.cached_bytes <= 2 * 1024 * 1024);

            kv.reset();
            model
                .prefill_tokens(
                    &tokens,
                    0,
                    &mut kv,
                    &mut scratch,
                    &mut prefill,
                    &mut profiler,
                )
                .unwrap();
            let twice = scratch.logits.clone();
            let second = model.prefill_attention_pool_stats();
            assert_eq!(once, twice);
            assert!(second.reuses > first.reuses);
            assert!(second.fresh_allocations <= threads as u64);
            // Single-worker case always begins with exactly one warmed buffer.
            // In the parallel case the first pass may have reused a worker's
            // buffer before the other worker started; total remains bounded.
            if threads == 1 {
                assert_eq!(second.fresh_allocations, first.fresh_allocations);
            }
            assert_eq!(second.cached_bytes, second.cached_count * per_worker_bytes);
            assert!(second.cached_bytes <= 2 * 1024 * 1024);
            println!(
                "dtype={dtype} threads={threads}: first fresh={} reuse={} idle={}B; second fresh={} reuse={} idle={}B",
                first.fresh_allocations,
                first.reuses,
                first.cached_bytes,
                second.fresh_allocations,
                second.reuses,
                second.cached_bytes
            );

            let mut incremental_cache = KvCache::new(&cfg, cfg.max_seq_len, dtype).unwrap();
            let mut incremental = DecodeScratch::new(&cfg, cfg.max_seq_len);
            for (p, &id) in tokens.iter().enumerate() {
                model
                    .forward_token(
                        id,
                        p,
                        &mut incremental_cache,
                        &mut incremental,
                        &mut profiler,
                    )
                    .unwrap();
            }
            let error = twice
                .iter()
                .zip(&incremental.logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                error < 1e-4,
                "{dtype} threads={threads} max logit error={error}"
            );
            // Incremental decode used its existing reusable scratch, not this pool.
            assert_eq!(model.prefill_attention_pool_stats(), second);
        }
    }
}
