//! Model-level regression: writing an entire chunk before computing its queries
//! incorrectly evicts the FP32 K/V expected by earlier positions.
use std::sync::Arc;

use ns_attention::KvCache;
use ns_core::{BackendKind, DType, ModelConfig};
use ns_cpu::CpuBackend;
use ns_model::{DecodeScratch, ModelWeights, PrefillScratch, TransformerModel};
use ns_profiler::Profiler;

#[test]
fn mixed_precision_prefill_is_independent_of_chunk_partition() {
    let cfg = ModelConfig {
        vocab_size: 128,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 96,
        ..ModelConfig::default()
    };
    let model = TransformerModel::new(
        Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.15).unwrap()),
        Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(1))),
    )
    .unwrap();
    // Exceeds both the internal 64-token chunk and the three-token exact ring.
    let tokens: Vec<u32> = (0..70).map(|p| (p * 37 + 4) % 128).collect();
    for dtype in [DType::F16, DType::BF16, DType::Q8_0, DType::Q4_0] {
        let new_cache =
            || KvCache::new_with_recent_window(&cfg, cfg.max_seq_len, dtype, 3).unwrap();
        let mut reference_cache = new_cache();
        let mut step = DecodeScratch::new(&cfg, cfg.max_seq_len);
        let mut profiler = Profiler::disabled();
        let mut oracle = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            model
                .forward_token(token, pos, &mut reference_cache, &mut step, &mut profiler)
                .unwrap();
            oracle.push(step.logits.clone());
        }
        // Verify both the internal chunk crossing and nonzero-start external calls.
        for partition in [tokens.len(), 9] {
            let mut kv = new_cache();
            let mut decode = DecodeScratch::new(&cfg, cfg.max_seq_len);
            let mut prefill = PrefillScratch::default();
            let mut max_error = 0.0f32;
            for (i, chunk) in tokens.chunks(partition).enumerate() {
                let start = i * partition;
                model
                    .prefill_tokens(
                        chunk,
                        start,
                        &mut kv,
                        &mut decode,
                        &mut prefill,
                        &mut profiler,
                    )
                    .unwrap();
                let expected = &oracle[start + chunk.len() - 1];
                for (&actual, &want) in decode.logits.iter().zip(expected) {
                    assert!(actual.is_finite() && want.is_finite());
                    max_error = max_error.max((actual - want).abs());
                }
            }
            assert_eq!(kv.seq_len(), tokens.len());
            println!("dtype={dtype} partition={partition} max_scalar_logit_error={max_error}");
            assert!(
                max_error < 2e-5,
                "{dtype} partition={partition} max logit error={max_error}"
            );
        }
    }
}
