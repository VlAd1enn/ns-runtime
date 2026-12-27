//! Last-position decode and last-two-position causal prefill attend to every
//! token in 128..8192, at five cache precisions. This is a kernel fixture, not
//! evidence of a model's effective context length or production throughput.
use std::time::Instant;

use nc_attention::{KvCache, decode_attention_layer, prefill_attention_layer_with_pool};
use nc_core::{BackendKind, DType, ModelConfig};
use nc_cpu::CpuBackend;
use nc_memory::BufferPool;

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 8;
const WIDTH: usize = HD * KV_HEADS;
const QD: usize = HD * HEADS;

fn sample(pos: usize, dim: usize, salt: usize) -> f32 {
    // Includes both a slowly shifting per-component bias and nonperiodic-at-
    // short-context variation. All inputs are bounded and nontrivial.
    let a = ((pos * (19 + salt) + dim * 47 + (pos % 29) * (dim + 1)) % 251) as f32;
    (a - 125.0) / 128.0 + ((dim * 13 + salt * 7) % 17) as f32 / 64.0
}

fn reference(pos: usize, q: &[f32]) -> Vec<f64> {
    // Independent serial f64 attention over the original unquantized inputs.
    let mut out = vec![0.0; QD];
    for head in 0..HEADS {
        let kv_head = head / (HEADS / KV_HEADS);
        let mut scores = Vec::with_capacity(pos + 1);
        for t in 0..=pos {
            let dot: f64 = (0..HD)
                .map(|j| f64::from(q[head * HD + j]) * f64::from(sample(t, kv_head * HD + j, 1)))
                .sum();
            scores.push(dot / (HD as f64).sqrt());
        }
        let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for score in &mut scores {
            *score = (*score - max_score).exp();
        }
        let denominator: f64 = scores.iter().sum();
        for (t, score) in scores.iter().enumerate() {
            for j in 0..HD {
                out[head * HD + j] +=
                    score / denominator * f64::from(sample(t, kv_head * HD + j, 2));
            }
        }
    }
    out
}

#[test]
fn full_context_decode_and_causal_chunk_agree_with_uncompressed_f64_oracle() {
    let backend = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    for ctx in [128, 512, 1024, 2048, 4096, 8192] {
        let cfg = ModelConfig {
            d_model: QD,
            n_heads: HEADS,
            n_kv_heads: KV_HEADS,
            n_layers: 1,
            max_seq_len: ctx,
            d_ff: 64,
            vocab_size: 128,
            ..ModelConfig::default()
        };
        let q: Vec<_> = (0..2 * QD)
            .map(|i| sample(ctx - 2 + i / QD, i % QD, 3))
            .collect();
        let oracle: Vec<_> = (0..2)
            .flat_map(|i| reference(ctx - 2 + i, &q[i * QD..(i + 1) * QD]))
            .collect();
        for (dtype, tolerance) in [
            (DType::F32, 2e-5),
            (DType::F16, 5e-4),
            (DType::BF16, 4e-3),
            (DType::Q8_0, 0.006),
            (DType::Q4_0, 0.09),
        ] {
            let mut kv = KvCache::new(&cfg, ctx, dtype).unwrap();
            for pos in 0..ctx {
                let k: [f32; WIDTH] = std::array::from_fn(|j| sample(pos, j, 1));
                let v: [f32; WIDTH] = std::array::from_fn(|j| sample(pos, j, 2));
                kv.write_token(0, pos, &k, &v).unwrap();
            }
            kv.set_seq_len(ctx).unwrap();
            let pool = BufferPool::with_limits(1, 128 * 1024);
            let mut pref = [0.0f32; QD * 2];
            let mut out = [0.0f32; QD];
            let mut scores = vec![0.0f32; ctx];
            let now = Instant::now();
            prefill_attention_layer_with_pool(
                &backend,
                &cfg,
                &kv,
                0,
                ctx - 2,
                2,
                &q,
                &mut pref,
                &pool,
            )
            .unwrap();
            let chunk_ns = now.elapsed().as_nanos();
            let now = Instant::now();
            decode_attention_layer(
                &backend,
                &cfg,
                &kv,
                0,
                ctx - 1,
                &q[QD..],
                &mut scores,
                &mut out,
            )
            .unwrap();
            let decode_ns = now.elapsed().as_nanos();
            let mut max_err = 0.0f64;
            for (&actual, &want) in pref
                .iter()
                .zip(&oracle)
                .chain(out.iter().zip(&oracle[QD..]))
            {
                assert!(actual.is_finite());
                max_err = max_err.max((f64::from(actual) - want).abs());
            }
            assert!(
                max_err <= tolerance,
                "{dtype} ctx={ctx} max absolute error={max_err}"
            );
            let actual_bytes = kv.memory_bytes();
            assert_eq!(actual_bytes, kv.bytes_per_token() * ctx);
            let workspace = pool.stats().cached_bytes;
            let expected_scores = ctx * size_of::<f32>();
            let expected_extra = if dtype == DType::F32 {
                0
            } else {
                HD * size_of::<f32>()
            };
            assert_eq!(workspace, expected_scores + expected_extra);
            println!(
                "ctx={ctx} dtype={dtype} kv_payload_bytes={actual_bytes} pooled_worker_bytes={workspace} caller_decode_scores_bytes={} chunk2_ns={chunk_ns} decode1_ns={decode_ns} max_abs_f64={max_err:.9}",
                scores.capacity() * size_of::<f32>()
            );
        }
    }
}
