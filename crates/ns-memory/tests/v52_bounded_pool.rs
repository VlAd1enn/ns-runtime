//! Bounded logical payload leasing, not physical RAM exhaustion.
use ns_core::{DeviceError, ModelConfig};
use ns_memory::{AlignedBuffer, BufferPool, BufferPoolStats, MemoryPlanner};
use std::sync::{Arc, Barrier, mpsc};
use std::thread;

fn coherent(s: BufferPoolStats) {
    assert_eq!(
        s.total_accounted_bytes,
        s.cached_bytes + s.active_bytes + s.pending_bytes
    );
    assert!(s.peak_accounted_bytes >= s.total_accounted_bytes);
    if let Some(cap) = s.total_limit_bytes {
        assert!(s.total_accounted_bytes <= cap);
        assert!(s.peak_accounted_bytes <= cap);
    }
}
#[test]
fn best_fit_lease_charges_full_capacity_and_retires_excess() {
    let pool = BufferPool::with_total_limits(4, 128, 256);
    assert!(pool.acquire(1).is_err()); // raw ownership cannot bypass quota
    pool.release(AlignedBuffer::alloc_zeroed(8).unwrap());
    assert_eq!(pool.cached_bytes(), 0); // externally supplied raw buffer never enters this pool
    let mut a = pool.acquire_lease(128).unwrap();
    let pointer = a.as_bytes().as_ptr();
    a.as_bytes_mut().fill(0xa5);
    let b = pool.acquire_lease(128).unwrap();
    let s = pool.stats();
    coherent(s);
    assert_eq!(s.active_count, 2);
    assert_eq!(s.active_bytes, 256);
    assert!(matches!(
        pool.acquire_lease(1),
        Err(DeviceError::OutOfMemory { requested_bytes: 1 })
    ));
    drop(a);
    let s = pool.stats();
    assert_eq!(s.cached_bytes, 128);
    assert_eq!(s.active_bytes, 128);
    let a = pool.acquire_lease(64).unwrap();
    assert_eq!(a.len(), 128);
    assert_eq!(a.as_bytes().as_ptr(), pointer);
    assert!(a.as_bytes().iter().all(|&b| b == 0));
    assert_eq!(pool.stats().active_bytes, 256);
    drop(a);
    drop(b);
    let s = pool.stats();
    coherent(s);
    assert_eq!(s.active_count, 0);
    assert_eq!(s.cached_bytes, 128);
    assert_eq!(s.peak_accounted_bytes, 256);
    assert_eq!(s.quota_refusals, 1);
}
#[test]
fn fresh_reservation_evicts_idle_and_rolls_back_invalid_layout() {
    let p = BufferPool::with_total_limits(8, 256, 256);
    drop(p.acquire_lease(128).unwrap());
    assert_eq!(p.cached_bytes(), 128);
    let big = p.acquire_lease(192).unwrap();
    let s = p.stats();
    coherent(s);
    assert_eq!(s.cached_bytes, 0);
    assert_eq!(s.active_bytes, 192);
    drop(big);
    assert_eq!(p.cached_bytes(), 192);
    assert!(p.acquire_lease(257).is_err()); // refusal does not evict when even an empty cache cannot fit
    assert_eq!(p.cached_bytes(), 192);

    // Impossible address-space Layout is rejected by AlignedBuffer before any
    // physical allocation. Verify pending reservation rollback, not OS OOM.
    let p = BufferPool::with_total_limits(0, 0, usize::MAX);
    assert!(p.acquire_lease(usize::MAX).is_err());
    let s = p.stats();
    coherent(s);
    assert_eq!((s.active_bytes, s.pending_bytes, s.cached_bytes), (0, 0, 0));
    assert_eq!(s.pending_count, 0);
    assert_eq!(s.allocation_failures, 1);
    drop(p.acquire_lease(32).unwrap());
    assert_eq!(p.stats().total_accounted_bytes, 0);
}
#[test]
fn concurrent_budget_refusal_drop_and_retry() {
    let pool = Arc::new(BufferPool::with_total_limits(4, 128, 192));
    let start = Arc::new(Barrier::new(9));
    let (tx, rx) = mpsc::channel();
    let mut joins = Vec::new();
    let mut release = Vec::new();
    for _ in 0..8 {
        let (pool, start, tx) = (Arc::clone(&pool), Arc::clone(&start), tx.clone());
        let (s, r) = mpsc::channel();
        release.push(s);
        joins.push(thread::spawn(move || {
            start.wait();
            let lease = pool.acquire_lease(64);
            tx.send(lease.is_ok()).unwrap();
            let _ = r.recv_timeout(std::time::Duration::from_secs(8));
            drop(lease);
        }));
    }
    drop(tx);
    start.wait();
    let mut accepted = 0;
    for _ in 0..8 {
        accepted += usize::from(rx.recv_timeout(std::time::Duration::from_secs(8)).unwrap());
        coherent(pool.stats());
    }
    assert_eq!(accepted, 3);
    let s = pool.stats();
    assert_eq!(s.active_bytes, 192);
    assert_eq!(s.active_count, 3);
    assert_eq!(s.pending_bytes, 0);
    assert_eq!(s.quota_refusals, 5);
    for s in release {
        s.send(()).unwrap();
    }
    for j in joins {
        j.join().unwrap();
    }
    let s = pool.stats();
    coherent(s);
    assert_eq!(
        (s.active_bytes, s.pending_bytes, s.cached_bytes),
        (0, 0, 128)
    );
    drop(pool.acquire_lease(64).unwrap());
    assert_eq!(pool.stats().reuses, s.reuses + 1);
    // Unwinding drops a lease and returns its logical reservation.
    let p = BufferPool::with_total_limits(0, 0, 64);
    assert!(
        std::panic::catch_unwind(|| {
            let _lease = p.acquire_lease(64).unwrap();
            panic!("intentional lease cleanup test");
        })
        .is_err()
    );
    assert_eq!(p.stats().total_accounted_bytes, 0);
}
#[test]
fn planner_bounds_declared_and_sliding_worker_geometry() {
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
    let p = MemoryPlanner::plan_attention_pool(&cfg, 2, 512).unwrap();
    assert_eq!(p.max_worker_bytes, (128 + 64) * 4);
    assert_eq!(p.one_dispatch_bytes, p.max_worker_bytes * 2);
    assert_eq!(p.max_total_bytes, p.one_dispatch_bytes * 2);
    assert_eq!(p.max_cached_count, 2);
    let window = ModelConfig {
        sliding_window: Some(32),
        ..cfg.clone()
    };
    let p = MemoryPlanner::plan_attention_pool(&window, 20, 2048).unwrap();
    assert_eq!(p.max_worker_bytes, (32 + 64) * 4);
    assert_eq!(p.max_cached_count, 4);
    assert!(p.max_total_bytes >= p.one_dispatch_bytes * 2);
    assert!(MemoryPlanner::plan_attention_pool(&cfg, 0, 512).is_err());
    assert!(MemoryPlanner::plan_attention_pool(&cfg, 2, usize::MAX).is_err());
}
