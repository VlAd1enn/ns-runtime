use ns_attention::KvCache;
use ns_core::{DType, ModelConfig};
use ns_memory::MemoryPlanner;

fn cfg(ctx: usize) -> ModelConfig {
    ModelConfig {
        d_model: 8,
        n_heads: 2,
        n_kv_heads: 1,
        n_layers: 1,
        d_ff: 16,
        vocab_size: 32,
        max_seq_len: ctx,
        ..ModelConfig::default()
    }
}

#[test]
fn rejected_lookahead_cannot_recover_evicted_exact_recent_rows() {
    let cfg = cfg(8);
    let row = [1.0, 0.2, -0.3, 0.4];
    let mut kv = KvCache::new_with_recent_window(&cfg, 8, DType::Q4_0, 2).unwrap();
    let mut compressed = KvCache::new(&cfg, 8, DType::Q4_0).unwrap();
    for pos in 0..2 {
        kv.write_token(0, pos, &row, &row).unwrap();
        compressed.write_token(0, pos, &row, &row).unwrap();
    }
    kv.set_seq_len(2).unwrap();
    compressed.set_seq_len(2).unwrap();

    let mut retained_k = [0.0; 4];
    let mut retained_v = [0.0; 4];
    kv.read_k_head(0, 1, 0, &mut retained_k);
    kv.read_v_head(0, 1, 0, &mut retained_v);
    assert_eq!(retained_k, row);
    assert_eq!(retained_v, row);

    for pos in 2..4 {
        kv.write_token(0, pos, &[0.5; 4], &[0.5; 4]).unwrap();
    }
    kv.set_seq_len(4).unwrap();
    kv.truncate(2);
    assert_eq!(kv.seq_len(), 2);

    // Both discarded positions overwrote ring slots containing the retained
    // prefix. The surviving prefix is now compressed, not exact. This witness
    // explains why the exact speculative decoder must refuse mixed storage
    // until it supports restoring the recent window.
    let mut compressed_k = [0.0; 4];
    let mut compressed_v = [0.0; 4];
    compressed.read_k_head(0, 1, 0, &mut compressed_k);
    compressed.read_v_head(0, 1, 0, &mut compressed_v);
    kv.read_k_head(0, 1, 0, &mut retained_k);
    kv.read_v_head(0, 1, 0, &mut retained_v);
    assert_ne!(retained_k, row);
    assert_ne!(retained_v, row);
    assert_eq!(retained_k, compressed_k);
    assert_eq!(retained_v, compressed_v);
}

#[test]
fn impossible_kv_byte_geometry_is_refused_before_allocation() {
    // These element and head counts fit usize. The aggregate backing
    // payload cannot fit the address space, so no allocation is attempted.
    let ctx = usize::MAX / 8;
    let cfg = cfg(ctx);
    cfg.validate().unwrap();
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::Q8_0,
        DType::Q4_0,
    ] {
        assert!(KvCache::new(&cfg, ctx, dtype).is_err(), "{dtype}");
    }
    // Aggregate overflow can also originate in the additional recent ring.
    // At this smaller context the Q4 base payload fits isize, but its extra
    // FP32 recent storage would push it well beyond that limit.
    let ctx = usize::MAX / 32;
    let small = cfg.clone();
    let small = ModelConfig {
        max_seq_len: ctx,
        ..small
    };
    assert!(KvCache::new_with_recent_window(&small, ctx, DType::Q4_0, ctx).is_err());
}

#[test]
fn ordinary_kv_payload_still_matches_planner_for_every_supported_dtype() {
    const CTX: usize = 17;
    let cfg = cfg(CTX);
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::Q8_0,
        DType::Q4_0,
    ] {
        for recent in [0, 3, CTX + 1] {
            let kv = KvCache::new_with_recent_window(&cfg, CTX, dtype, recent).unwrap();
            let plan = MemoryPlanner::plan_inference(&cfg, CTX, dtype, recent).unwrap();
            assert_eq!(
                kv.memory_bytes(),
                plan.kv_cache_bytes,
                "{dtype} recent={recent}"
            );
        }
    }
}
