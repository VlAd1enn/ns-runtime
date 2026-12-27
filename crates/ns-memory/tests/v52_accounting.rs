//! Checked accounting and real concurrent logical admission; no huge allocations.
use ns_core::ModelConfig;
use ns_memory::{
    MemoryAccountingError, MemoryCategory as C, MemoryPlanner, MemorySnapshot, MemoryTracker,
};
use std::sync::{Arc, Barrier, mpsc};
use std::thread;

fn coherent(s: MemorySnapshot) {
    assert_eq!(
        s.total_live_bytes,
        [
            s.weights_bytes,
            s.workspace_bytes,
            s.kv_cache_bytes,
            s.session_bytes,
            s.cpu_buffer_bytes,
            s.gpu_buffer_bytes
        ]
        .into_iter()
        .sum::<usize>()
    );
    assert!(s.peak_live_bytes >= s.total_live_bytes);
}
#[test]
fn overfree_overflow_and_failed_transaction_keep_categories_coherent() {
    let t = MemoryTracker::new();
    t.record_alloc(C::Weights, 100);
    t.record_alloc(C::Workspace, 10);
    t.record_free(C::Workspace, 50);
    let s = t.snapshot();
    assert_eq!(s.weights_bytes, 100);
    assert_eq!(s.total_live_bytes, 100);
    coherent(s);
    assert!(matches!(
        t.try_record_frees(&[(C::Weights, 50), (C::Workspace, 1)]),
        Err(MemoryAccountingError::ExcessFree { .. })
    ));
    assert_eq!(t.snapshot(), s);
    assert!(matches!(
        t.try_record_allocations(&[(C::Workspace, 10), (C::KvCache, 20)], Some(125)),
        Err(MemoryAccountingError::LimitExceeded {
            requested_bytes: 130,
            limit_bytes: 125
        })
    ));
    assert_eq!(t.snapshot(), s);
    // These are synthetic accounting integers, not physical allocations.
    assert_eq!(
        t.try_record_allocations(&[(C::CpuBuffer, usize::MAX)], None),
        Err(MemoryAccountingError::Overflow)
    );
    assert_eq!(t.snapshot(), s);
    t.record_alloc(C::CpuBuffer, usize::MAX);
    assert_eq!(t.snapshot(), s);
    t.try_record_allocations(&[(C::Workspace, 10), (C::KvCache, 20)], Some(130))
        .unwrap();
    let charged = t.snapshot();
    assert_eq!(charged.total_live_bytes, 130);
    assert_eq!(charged.peak_live_bytes, 130);
    t.try_record_frees(&[(C::KvCache, 20), (C::Workspace, 10)])
        .unwrap();
    coherent(t.snapshot());
    assert_eq!(t.snapshot().total_live_bytes, 100);
}
#[test]
fn concurrent_budget_transactions_and_snapshots() {
    let t = Arc::new(MemoryTracker::new());
    t.record_alloc(C::Weights, 100);
    let barrier = Arc::new(Barrier::new(9));
    let (tx, rx) = mpsc::channel();
    let mut joins = Vec::new();
    let mut release = Vec::new();
    for _ in 0..8 {
        let (t, barrier, tx) = (Arc::clone(&t), Arc::clone(&barrier), tx.clone());
        let (s, r) = mpsc::channel();
        release.push(s);
        joins.push(thread::spawn(move || {
            barrier.wait();
            let admitted = t
                .try_record_allocations(&[(C::Workspace, 10), (C::KvCache, 2)], Some(136))
                .is_ok();
            tx.send(admitted).unwrap();
            let _ = r.recv_timeout(std::time::Duration::from_secs(8));
            if admitted {
                t.try_record_frees(&[(C::Workspace, 10), (C::KvCache, 2)])
                    .unwrap();
            }
        }));
    }
    drop(tx);
    barrier.wait();
    let mut success = 0;
    for _ in 0..8 {
        success += usize::from(rx.recv_timeout(std::time::Duration::from_secs(8)).unwrap());
        coherent(t.snapshot());
    }
    assert_eq!(success, 3);
    assert_eq!(t.snapshot().total_live_bytes, 136);
    for s in release {
        s.send(()).unwrap();
    }
    for j in joins {
        j.join().unwrap();
    }
    assert_eq!(t.snapshot().total_live_bytes, 100);
    assert_eq!(t.snapshot().peak_live_bytes, 136);
    thread::scope(|scope| {
        for _ in 0..5 {
            let t = Arc::clone(&t);
            scope.spawn(move || {
                for _ in 0..1000 {
                    t.try_record_allocations(&[(C::Workspace, 5), (C::KvCache, 7)], None)
                        .unwrap();
                    coherent(t.snapshot());
                    t.try_record_frees(&[(C::Workspace, 5), (C::KvCache, 7)])
                        .unwrap();
                    coherent(t.snapshot());
                }
            });
        }
        for _ in 0..3000 {
            coherent(t.snapshot());
        }
    });
    assert_eq!(t.snapshot().total_live_bytes, 100);
}

#[test]
fn planner_counts_nine_prefill_vectors_and_bounds_chunks() {
    let cfg = ModelConfig {
        vocab_size: 128,
        d_model: 256,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 512,
        max_seq_len: 128,
        ..Default::default()
    };
    assert_eq!(
        MemoryPlanner::plan_prefill_workspace(&cfg, 1, 64)
            .unwrap()
            .batch_workspace_bytes,
        0
    );
    let p = MemoryPlanner::plan_prefill_workspace(&cfg, 100, 64).unwrap();
    assert_eq!(p.capacity_tokens, 64);
    // x, xn, q, k, v, attn_out, proj_out, gate, up.
    assert_eq!(
        p.batch_workspace_bytes,
        64 * 4 * (256 + 256 + 256 + 128 + 128 + 256 + 256 + 512 + 512)
    );
    assert_eq!(
        MemoryPlanner::plan_prefill_workspace(&cfg, 2, 64)
            .unwrap()
            .batch_workspace_bytes,
        2 * p.batch_workspace_bytes / 64
    );
    assert!(MemoryPlanner::plan_prefill_workspace(&cfg, 2, 0).is_err());
    let invalid = ModelConfig { n_heads: 0, ..cfg };
    assert!(MemoryPlanner::plan_prefill_workspace(&invalid, 2, 64).is_err());
}
