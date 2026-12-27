//! Comprehensive unit & differential tests for `ns-attention`:
//! - RoPE orthogonality, relative position rotation property, and bounds
//! - MHA, GQA, and MQA decode vs batched prefill exact parity
//! - F32 vs F16 KV-cache parity, chunked prefill (`start_pos > 0`), reset, and error paths

use ns_attention::{KvCache, RopeCache, decode_attention_layer, prefill_attention_layer};
use ns_core::{Backend, BackendKind, DType, ModelArchitecture, ModelConfig};
use ns_cpu::CpuBackend;

fn make_cfg(n_heads: usize, n_kv_heads: usize, head_dim: usize) -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 128,
        d_model: n_heads * head_dim,
        n_layers: 2,
        n_heads,
        n_kv_heads,
        d_ff: n_heads * head_dim * 2,
        max_seq_len: 64,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

#[test]
fn rope_identity_at_pos0_norm_preservation_and_relative_invariance() {
    let cfg = make_cfg(4, 2, 16);
    let rope = RopeCache::new(&cfg).unwrap();
    let backend = CpuBackend::new(BackendKind::CpuSimd, Some(1));

    // Position 0 is exact identity
    let (c0, s0) = rope.slice_at(0).unwrap();
    assert!(c0.iter().all(|&v| (v - 1.0).abs() < 1e-7));
    assert!(s0.iter().all(|&v| v.abs() < 1e-7));

    // Relative position property: dot(R(m)q, R(n)k) == dot(R(m-n)q, k) for m >= n
    let q_orig: Vec<f32> = (0..16).map(|i| (i as f32 * 0.31).sin()).collect();
    let k_orig: Vec<f32> = (0..16).map(|i| (i as f32 * 0.47).cos()).collect();

    let (m, n) = (17usize, 5usize);
    let mut q_m = q_orig.clone();
    let mut k_n = k_orig.clone();
    let (cm, sm) = rope.slice_at(m).unwrap();
    let (cn, sn) = rope.slice_at(n).unwrap();
    backend.apply_rope_head(&mut q_m, cm, sm).unwrap();
    backend.apply_rope_head(&mut k_n, cn, sn).unwrap();

    // Norm preservation
    let norm_before: f32 = q_orig.iter().map(|v| v * v).sum();
    let norm_after: f32 = q_m.iter().map(|v| v * v).sum();
    assert!((norm_before - norm_after).abs() < 1e-5);

    let mut q_rel = q_orig;
    let (cd, sd) = rope.slice_at(m - n).unwrap();
    backend.apply_rope_head(&mut q_rel, cd, sd).unwrap();

    let dot_mn = backend.dot_f32(&q_m, &k_n);
    let dot_rel = backend.dot_f32(&q_rel, &k_orig);
    assert!(
        (dot_mn - dot_rel).abs() < 1e-5,
        "dot_mn={dot_mn} dot_rel={dot_rel}"
    );

    // Out of bounds rejected
    assert!(rope.slice_at(cfg.max_seq_len).is_err());
}

#[test]
fn mha_gqa_mqa_prefill_matches_decode_and_f16_kv_cache() {
    let backend = CpuBackend::new(BackendKind::CpuSimd, Some(4));
    for (n_heads, n_kv_heads) in [(4, 4), (8, 2), (8, 1)] {
        let cfg = make_cfg(n_heads, n_kv_heads, 16);
        let d = cfg.d_model;
        let kv_dim = cfg.kv_dim();
        let seq = 11usize;

        let q_all: Vec<f32> = (0..seq * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k_all: Vec<f32> = (0..seq * kv_dim)
            .map(|i| ((i as f32) * 0.21).cos())
            .collect();
        let v_all: Vec<f32> = (0..seq * kv_dim)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();

        // Populate F32 and F16 KV caches identically
        let mut kv_f32 = KvCache::new(&cfg, 64, DType::F32).unwrap();
        let mut kv_f16 = KvCache::new(&cfg, 64, DType::F16).unwrap();
        for t in 0..seq {
            kv_f32
                .write_token(
                    0,
                    t,
                    &k_all[t * kv_dim..(t + 1) * kv_dim],
                    &v_all[t * kv_dim..(t + 1) * kv_dim],
                )
                .unwrap();
            kv_f16
                .write_token(
                    0,
                    t,
                    &k_all[t * kv_dim..(t + 1) * kv_dim],
                    &v_all[t * kv_dim..(t + 1) * kv_dim],
                )
                .unwrap();
        }
        kv_f32.set_seq_len(seq).unwrap();
        kv_f16.set_seq_len(seq).unwrap();

        // Batched prefill
        let mut out_prefill = vec![0.0f32; seq * d];
        prefill_attention_layer(&backend, &cfg, &kv_f32, 0, 0, seq, &q_all, &mut out_prefill)
            .unwrap();

        // Incremental decode for every token position
        let mut scratch = vec![0.0f32; 64];
        let mut out_dec = vec![0.0f32; d];
        let mut out_dec_f16 = vec![0.0f32; d];
        for t in 0..seq {
            decode_attention_layer(
                &backend,
                &cfg,
                &kv_f32,
                0,
                t,
                &q_all[t * d..(t + 1) * d],
                &mut scratch,
                &mut out_dec,
            )
            .unwrap();
            let max_ae: f32 = out_dec
                .iter()
                .zip(&out_prefill[t * d..(t + 1) * d])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                max_ae < 1e-5,
                "heads={n_heads}/{n_kv_heads} pos={t} prefill vs decode maxAE={max_ae}"
            );

            decode_attention_layer(
                &backend,
                &cfg,
                &kv_f16,
                0,
                t,
                &q_all[t * d..(t + 1) * d],
                &mut scratch,
                &mut out_dec_f16,
            )
            .unwrap();
            let max_f16: f32 = out_dec
                .iter()
                .zip(out_dec_f16.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                max_f16 < 3e-3,
                "heads={n_heads}/{n_kv_heads} pos={t} F32 vs F16 KV maxAE={max_f16}"
            );
        }

        // Also test F16 prefill vs F16 decode
        let mut out_prefill_f16 = vec![0.0f32; seq * d];
        prefill_attention_layer(
            &backend,
            &cfg,
            &kv_f16,
            0,
            0,
            seq,
            &q_all,
            &mut out_prefill_f16,
        )
        .unwrap();
        let max_pf16: f32 = out_prefill
            .iter()
            .zip(out_prefill_f16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_pf16 < 3e-3, "F16 prefill maxAE={max_pf16}");
    }
}

#[test]
fn chunked_prefill_with_nonzero_start_pos_matches_full_prefill() {
    let backend = CpuBackend::new(BackendKind::CpuSimd, Some(4));
    let cfg = make_cfg(4, 2, 16);
    let d = cfg.d_model;
    let kv_dim = cfg.kv_dim();
    let seq = 10usize;

    let q_all: Vec<f32> = (0..seq * d).map(|i| ((i as f32) * 0.09).sin()).collect();
    let k_all: Vec<f32> = (0..seq * kv_dim)
        .map(|i| ((i as f32) * 0.11).cos())
        .collect();
    let v_all: Vec<f32> = (0..seq * kv_dim)
        .map(|i| ((i as f32) * 0.15).sin())
        .collect();

    let mut kv = KvCache::new(&cfg, 64, DType::F32).unwrap();
    for t in 0..seq {
        kv.write_token(
            0,
            t,
            &k_all[t * kv_dim..(t + 1) * kv_dim],
            &v_all[t * kv_dim..(t + 1) * kv_dim],
        )
        .unwrap();
    }

    let mut full = vec![0.0f32; seq * d];
    prefill_attention_layer(&backend, &cfg, &kv, 0, 0, seq, &q_all, &mut full).unwrap();

    // Prefill in two chunks: [0..4] then [4..10]
    let mut c1 = vec![0.0f32; 4 * d];
    let mut c2 = vec![0.0f32; 6 * d];
    prefill_attention_layer(&backend, &cfg, &kv, 0, 0, 4, &q_all[..4 * d], &mut c1).unwrap();
    prefill_attention_layer(&backend, &cfg, &kv, 0, 4, 6, &q_all[4 * d..], &mut c2).unwrap();

    let mut combined = c1;
    combined.extend_from_slice(&c2);
    let max_ae: f32 = full
        .iter()
        .zip(combined.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(max_ae < 1e-6);
}

#[test]
fn kv_cache_and_attention_bounds_and_reset_validation() {
    let backend = CpuBackend::new(BackendKind::CpuSimd, Some(2));
    let cfg = make_cfg(4, 2, 16);
    let mut kv = KvCache::new(&cfg, 8, DType::F32).unwrap();

    // Supported compressed KV dtypes & unsupported dtype rejection
    assert!(KvCache::new(&cfg, 8, DType::BF16).is_ok());
    assert!(KvCache::new(&cfg, 8, DType::Q8_0).is_ok());
    assert!(KvCache::new(&cfg, 8, DType::Q4_0).is_ok());
    assert!(KvCache::new(&cfg, 8, DType::I32).is_err());

    // Out-of-range layer & position & short vectors rejected cleanly
    let good_kv = vec![1.0f32; cfg.kv_dim()];
    let short_kv = vec![1.0f32; cfg.kv_dim() - 1];
    assert!(kv.write_token(cfg.n_layers, 0, &good_kv, &good_kv).is_err());
    assert!(kv.write_token(0, 8, &good_kv, &good_kv).is_err());
    assert!(kv.write_token(0, 0, &short_kv, &good_kv).is_err());
    assert!(kv.set_seq_len(9).is_err());

    // Write then reset zeroes backing data
    kv.write_token(0, 0, &good_kv, &good_kv).unwrap();
    kv.set_seq_len(1).unwrap();
    kv.reset();
    assert_eq!(kv.seq_len(), 0);
    assert!(kv.layer_f32(0).unwrap().0.iter().all(|&v| v == 0.0));
    assert!(kv.layer_f32(99).is_none());

    // Attention shape guards
    let mut out = vec![0.0; cfg.d_model];
    let mut scratch = vec![0.0; 1];
    let q = vec![0.0; cfg.d_model];
    assert!(
        decode_attention_layer(&backend, &cfg, &kv, 99, 0, &q, &mut scratch, &mut out).is_err()
    );
    assert!(
        decode_attention_layer(&backend, &cfg, &kv, 0, 10, &q, &mut scratch, &mut out).is_err()
    );
    assert!(
        decode_attention_layer(&backend, &cfg, &kv, 0, 0, &q[..4], &mut scratch, &mut out).is_err()
    );
}

#[test]
fn windowed_chunk_prefill_uses_only_visible_values() {
    let backend = CpuBackend::new(BackendKind::CpuSimd, Some(2));
    let mut cfg = make_cfg(4, 2, 4);
    cfg.sliding_window = Some(3);
    for dtype in [DType::F32, DType::F16] {
        let mut cache = KvCache::new(&cfg, 64, dtype).unwrap();
        let k = vec![0.0; cfg.kv_dim()];
        for pos in 0..60 {
            cache
                .write_token(0, pos, &k, &vec![pos as f32; cfg.kv_dim()])
                .unwrap();
        }
        let q = vec![0.0; 2 * cfg.q_dim()];
        let mut out = vec![0.0; q.len()];
        prefill_attention_layer(&backend, &cfg, &cache, 0, 58, 2, &q, &mut out).unwrap();
        // Uniform logits: positions 58/59 see the means of [56,57,58] and [57,58,59].
        for (row, want) in out.chunks_exact(cfg.q_dim()).zip([57.0, 58.0]) {
            assert!(row.iter().all(|&x| (x - want).abs() < 1e-4));
        }
    }
}

#[test]
fn malformed_range_or_geometry_fails_before_output_changes() {
    let backend = CpuBackend::new(BackendKind::CpuSimd, Some(1));
    let cfg = make_cfg(4, 2, 4);
    let cache = KvCache::new(&cfg, 64, DType::F32).unwrap();
    let q = vec![0.0; cfg.q_dim()];
    let mut out = vec![123.0; q.len()];
    let mut scratch = vec![0.0; 64];
    assert!(
        decode_attention_layer(
            &backend,
            &cfg,
            &cache,
            0,
            usize::MAX,
            &q,
            &mut scratch,
            &mut out
        )
        .is_err()
    );
    assert!(
        prefill_attention_layer(&backend, &cfg, &cache, 0, usize::MAX, 1, &q, &mut out).is_err()
    );
    let mut mismatch = cfg.clone();
    mismatch.n_heads = 0;
    assert!(prefill_attention_layer(&backend, &mismatch, &cache, 0, 0, 1, &q, &mut out).is_err());
    mismatch = make_cfg(4, 1, 4);
    assert!(
        decode_attention_layer(
            &backend,
            &mismatch,
            &cache,
            0,
            0,
            &q,
            &mut scratch,
            &mut out
        )
        .is_err()
    );
    assert!(out.iter().all(|&x| x == 123.0));
}

#[test]
fn malformed_snapshot_rejected_without_discarding_cached_tokens() {
    let cfg = make_cfg(2, 1, 4);
    let mut cache = KvCache::new(&cfg, 4, DType::F32).unwrap();
    for layer in 0..cfg.n_layers {
        cache.write_token(layer, 0, &[1.0; 4], &[2.0; 4]).unwrap();
    }
    cache.set_seq_len(1).unwrap();
    let mut snap = cache.snapshot_prefix(&[7]).unwrap();
    snap.layers_v[1].pop();
    assert!(cache.restore_prefix(&snap).is_err());
    assert_eq!(cache.seq_len(), 1);
    let mut values = [0.0; 4];
    cache.read_v_head(1, 0, 0, &mut values);
    assert_eq!(values, [2.0; 4]);
}
