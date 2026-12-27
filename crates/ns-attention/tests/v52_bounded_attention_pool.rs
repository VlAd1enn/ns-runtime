//! Public GQA pool path: exact logical refusal and retry, no KV mutation.
use ns_attention::{KvCache, prefill_attention_layer, prefill_attention_layer_with_pool};
use ns_core::{BackendKind, DType, DeviceError, ModelConfig, RuntimeError};
use ns_cpu::CpuBackend;
use ns_memory::BufferPool;
use std::sync::{Arc, Barrier};

fn cfg() -> ModelConfig {
    ModelConfig {
        d_model: 32,
        n_heads: 4,
        n_kv_heads: 2,
        n_layers: 1,
        max_seq_len: 32,
        d_ff: 64,
        vocab_size: 128,
        ..Default::default()
    }
}
fn cache(cfg: &ModelConfig, dtype: DType) -> KvCache {
    let mut kv = KvCache::new(cfg, 32, dtype).unwrap();
    for pos in 0..6 {
        let k: Vec<f32> = (0..cfg.kv_dim())
            .map(|i| ((i * 3 + pos) % 17) as f32 / 17.)
            .collect();
        let v: Vec<f32> = (0..cfg.kv_dim())
            .map(|i| ((i * 7 + pos * 3) % 23) as f32 / 23.)
            .collect();
        kv.write_token(0, pos, &k, &v).unwrap();
    }
    kv.set_seq_len(6).unwrap();
    kv
}
fn q(cfg: &ModelConfig) -> Vec<f32> {
    (0..2 * cfg.q_dim())
        .map(|i| ((i * 11) % 53) as f32 / 53.)
        .collect()
}
#[test]
fn quota_refusal_zeros_output_preserves_kv_and_retry_matches_unpooled() {
    let cfg = cfg();
    let kv = cache(&cfg, DType::F32);
    let (k, v) = kv.layer_f32(0).unwrap();
    let expected_k = k.to_vec();
    let expected_v = v.to_vec();
    let q = q(&cfg);
    let backend = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let bytes = 6 * 4; // one active span of six F32 scores, no dequant head
    let pool = BufferPool::with_total_limits(1, bytes, bytes);
    let held = pool.acquire_lease(bytes).unwrap();
    let mut out = vec![99.; q.len()];
    let err = prefill_attention_layer_with_pool(&backend, &cfg, &kv, 0, 4, 2, &q, &mut out, &pool)
        .unwrap_err();
    assert!(
        matches!(err,RuntimeError::Device(DeviceError::OutOfMemory{requested_bytes}) if requested_bytes==bytes)
    );
    assert!(out.iter().all(|&x| x == 0.));
    assert_eq!(kv.seq_len(), 6);
    let (k, v) = kv.layer_f32(0).unwrap();
    assert_eq!(k, expected_k);
    assert_eq!(v, expected_v);
    let s = pool.stats();
    assert_eq!(s.active_count, 1);
    assert_eq!(s.active_bytes, bytes);
    assert_eq!(s.pending_bytes, 0);
    assert_eq!(s.quota_refusals, 1);
    drop(held);
    prefill_attention_layer_with_pool(&backend, &cfg, &kv, 0, 4, 2, &q, &mut out, &pool).unwrap();
    let mut expected = vec![0.; q.len()];
    prefill_attention_layer(&backend, &cfg, &kv, 0, 4, 2, &q, &mut expected).unwrap();
    assert_eq!(out, expected);
    let s = pool.stats();
    assert_eq!(s.active_count, 0);
    assert_eq!(s.cached_bytes, bytes);
    assert_eq!(s.peak_accounted_bytes, bytes);
    assert_eq!(s.fresh_allocations, 1);
    assert!(s.reuses >= 1);
}
#[test]
fn two_independent_quantized_gqa_clients_share_bounded_pool() {
    let cfg = cfg();
    let q = q(&cfg);
    let backend = CpuBackend::new(BackendKind::CpuScalar, Some(1));
    let kv = cache(&cfg, DType::F16);
    let mut expected = vec![0.; q.len()];
    prefill_attention_layer(&backend, &cfg, &kv, 0, 4, 2, &q, &mut expected).unwrap();
    let bytes = (6 + cfg.head_dim()) * 4; // plus dequantized head
    let pool = Arc::new(BufferPool::with_total_limits(2, 2 * bytes, 2 * bytes));
    let barrier = Arc::new(Barrier::new(3));
    let mut joins = Vec::new();
    for _ in 0..2 {
        let (cfg, q, pool, barrier) = (
            cfg.clone(),
            q.clone(),
            Arc::clone(&pool),
            Arc::clone(&barrier),
        );
        joins.push(std::thread::spawn(move || {
            let kv = cache(&cfg, DType::F16);
            let backend = CpuBackend::new(BackendKind::CpuScalar, Some(1));
            let mut out = vec![0.; q.len()];
            barrier.wait();
            prefill_attention_layer_with_pool(&backend, &cfg, &kv, 0, 4, 2, &q, &mut out, &pool)
                .unwrap();
            out
        }));
    }
    barrier.wait();
    for j in joins {
        assert_eq!(j.join().unwrap(), expected);
    }
    let s = pool.stats();
    assert_eq!(s.quota_refusals, 0);
    assert_eq!(s.active_count, 0);
    assert_eq!(s.pending_bytes, 0);
    assert!(s.peak_accounted_bytes >= bytes && s.peak_accounted_bytes <= 2 * bytes);
    assert!(s.cached_bytes <= 2 * bytes);
}
