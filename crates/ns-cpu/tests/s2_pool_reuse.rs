use ns_core::BackendKind;
use ns_cpu::{CpuBackend, ThreadPool};
use std::collections::HashSet;
use std::sync::{Barrier, Mutex};
use std::thread::{self, ThreadId};

#[test]
fn sdk_reports_the_effective_pool_and_complete_partition() {
    // Exercise the pathological request on small hosts. On large hosts keep
    // this live test at 12 participants; pure tests cover their admission math.
    let available = thread::available_parallelism().map_or(1, usize::from);
    let request = if available <= 12 { usize::MAX } else { 12 };
    let backend = CpuBackend::new_checked(BackendKind::CpuScalar, Some(request)).unwrap();
    let effective = backend.num_threads();
    assert!((1..=12).contains(&effective));
    let calls = Mutex::new(Vec::new());
    backend
        .pool()
        .parallel_for(24, 1, |s, e| calls.lock().unwrap().push((s, e)));
    let mut ranges = calls.into_inner().unwrap();
    ranges.sort_unstable();
    assert_eq!(ranges.len(), effective);
    assert_eq!(ranges[0].0, 0);
    assert_eq!(ranges.last().unwrap().1, 24);
    assert!(ranges.windows(2).all(|pair| pair[0].1 == pair[1].0));
}

#[test]
fn overlapping_callers_reuse_the_same_workers_across_dispatches() {
    let pool = ThreadPool::new(3);
    let start = Barrier::new(2);
    let collect = || {
        let caller = thread::current().id();
        start.wait();
        let mut observations = Vec::new();
        for _ in 0..8 {
            let ids = Mutex::new(HashSet::<ThreadId>::new());
            pool.parallel_for(24, 1, |_, _| {
                let id = thread::current().id();
                if id != caller {
                    ids.lock().unwrap().insert(id);
                }
            });
            observations.push(ids.into_inner().unwrap());
        }
        observations
    };
    thread::scope(|scope| {
        let a = scope.spawn(collect);
        let b = scope.spawn(collect);
        let observations = [a.join().unwrap(), b.join().unwrap()].concat();
        // These assertions exercise a genuine multiworker pool, not fallback.
        assert_eq!(pool.num_threads(), 3);
        assert_eq!(observations[0].len(), 2);
        assert!(observations.iter().all(|ids| ids == &observations[0]));
    });
}
