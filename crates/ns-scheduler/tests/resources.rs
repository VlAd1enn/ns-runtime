use ns_scheduler::resources::{AdmissionError, Budget, JobKind, ResourceCoordinator};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const CAP: Budget = Budget::new(4, 800, 200);
const SMALL: Budget = Budget::new(1, 200, 50);

fn wait_until_queued(manager: &ResourceCoordinator, count: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while manager.snapshot().waiting != count {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {count} queued jobs"
        );
        thread::yield_now();
    }
}

#[test]
fn reservations_are_atomic_and_accounted_per_dimension() {
    let manager = ResourceCoordinator::new(CAP);
    let permit = manager.acquire(JobKind::General, SMALL).unwrap();
    let before = manager.snapshot();
    assert_eq!(before.active, 1);
    assert_eq!(before.available, Budget::new(3, 600, 150));
    for insufficient in [
        Budget::new(4, 1, 1),
        Budget::new(1, 601, 1),
        Budget::new(1, 1, 151),
    ] {
        assert_eq!(
            manager
                .try_acquire(JobKind::General, insufficient)
                .unwrap_err(),
            AdmissionError::Busy
        );
        assert_eq!(manager.snapshot(), before);
    }
    drop(permit);
    assert_eq!(manager.snapshot().available, CAP);
    assert_eq!(manager.snapshot().active, 0);
}

#[test]
fn oversized_requests_fail_without_queueing() {
    let manager = ResourceCoordinator::new(CAP);
    for too_big in [
        Budget::new(5, 0, 0),
        Budget::new(1, 801, 0),
        Budget::new(1, 0, u64::MAX),
    ] {
        assert_eq!(
            manager.acquire(JobKind::General, too_big).unwrap_err(),
            AdmissionError::ExceedsCapacity
        );
    }
    assert_eq!(
        manager
            .try_acquire(JobKind::General, Budget::default())
            .unwrap_err(),
        AdmissionError::NoCpuSlots
    );
    assert_eq!(manager.snapshot().waiting, 0);
}

#[test]
fn heavy_jobs_share_one_lane_and_benchmarks_run_alone() {
    let manager = ResourceCoordinator::new(CAP);
    for held_kind in [JobKind::Training, JobKind::CargoBuild] {
        let heavy = manager.try_acquire(held_kind, SMALL).unwrap();
        let other = manager.try_acquire(JobKind::General, SMALL).unwrap();
        for kind in [JobKind::Training, JobKind::CargoBuild, JobKind::Benchmark] {
            assert_eq!(
                manager.try_acquire(kind, SMALL).unwrap_err(),
                AdmissionError::Busy
            );
        }
        drop(heavy);
        assert_eq!(
            manager.try_acquire(JobKind::Benchmark, SMALL).unwrap_err(),
            AdmissionError::Busy
        );
        drop(other);
    }
    let bench = manager.try_acquire(JobKind::Benchmark, SMALL).unwrap();
    for kind in [
        JobKind::General,
        JobKind::Training,
        JobKind::CargoBuild,
        JobKind::Benchmark,
    ] {
        assert_eq!(
            manager.try_acquire(kind, SMALL).unwrap_err(),
            AdmissionError::Busy
        );
    }
    drop(bench);
    assert_eq!(manager.snapshot().available, CAP);
}

#[test]
fn later_jobs_cannot_barge_past_an_exclusive_waiter() {
    let manager = ResourceCoordinator::new(CAP);
    let initial = manager.acquire(JobKind::General, SMALL).unwrap();
    let (permit_tx, permit_rx) = mpsc::channel();
    let queued = manager.clone();
    let worker = thread::spawn(move || {
        permit_tx
            .send(queued.acquire(JobKind::Benchmark, SMALL))
            .unwrap();
    });
    wait_until_queued(&manager, 1);
    assert_eq!(
        manager.try_acquire(JobKind::General, SMALL).unwrap_err(),
        AdmissionError::Busy
    );
    drop(initial);
    let bench = permit_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert_eq!(
        manager.try_acquire(JobKind::General, SMALL).unwrap_err(),
        AdmissionError::Busy
    );
    drop(bench);
    worker.join().unwrap();
    assert_eq!(manager.snapshot().active, 0);
}

#[test]
fn closing_wakes_all_waiters_without_revoking_active_permits() {
    let manager = ResourceCoordinator::new(CAP);
    let initial = manager.acquire(JobKind::Benchmark, SMALL).unwrap();
    let (tx, rx) = mpsc::channel();
    let workers: Vec<_> = (0..3)
        .map(|_| {
            let manager = manager.clone();
            let tx = tx.clone();
            thread::spawn(move || {
                tx.send(manager.acquire(JobKind::General, SMALL).unwrap_err())
                    .unwrap()
            })
        })
        .collect();
    wait_until_queued(&manager, 3);
    manager.close();
    for _ in 0..3 {
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            AdmissionError::Closed
        );
    }
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(manager.snapshot().active, 1);
    assert_eq!(manager.snapshot().waiting, 0);
    drop(initial);
    assert_eq!(manager.snapshot().available, CAP);
    assert_eq!(
        manager.acquire(JobKind::General, SMALL).unwrap_err(),
        AdmissionError::Closed
    );
}

#[test]
fn unwinding_a_job_releases_its_entire_permit() {
    let manager = ResourceCoordinator::new(CAP);
    let worker = manager.clone();
    let result = std::panic::catch_unwind(move || {
        let _permit = worker.acquire(JobKind::Benchmark, CAP).unwrap();
        panic!("job failed");
    });
    assert!(result.is_err());
    let _next = manager.try_acquire(JobKind::Benchmark, CAP).unwrap();
}

/// A cancelled benchmark must stop blocking independent fit-sized work even
/// when no active permit changes and the head was not yet eligible.
#[test]
fn cancel_exclusive_head_wakes_only_its_scope_and_preserves_active_work() {
    let manager = ResourceCoordinator::new(CAP);
    let initial = manager.acquire(JobKind::General, SMALL).unwrap();
    let scope = manager.admission_scope();
    let cancelled = scope.clone();
    let (head_tx, head_rx) = mpsc::channel();
    let head = thread::spawn(move || {
        head_tx
            .send(cancelled.acquire(JobKind::Benchmark, CAP))
            .unwrap();
    });
    wait_until_queued(&manager, 1);
    let next_manager = manager.clone();
    let (next_tx, next_rx) = mpsc::channel();
    let next = thread::spawn(move || {
        next_tx
            .send(next_manager.acquire(JobKind::General, SMALL))
            .unwrap();
    });
    wait_until_queued(&manager, 2);
    assert!(scope.cancel());
    assert!(!scope.cancel());
    let timeout = Duration::from_secs(5);
    assert_eq!(
        head_rx.recv_timeout(timeout).unwrap().unwrap_err(),
        AdmissionError::Cancelled
    );
    let second = next_rx.recv_timeout(timeout).unwrap().unwrap();
    assert_eq!(manager.snapshot().active, 2);
    assert_eq!(manager.snapshot().waiting, 0);
    assert_eq!(
        scope.acquire(JobKind::General, SMALL).unwrap_err(),
        AdmissionError::Cancelled
    );
    drop((initial, second));
    head.join().unwrap();
    next.join().unwrap();
    assert_eq!(manager.snapshot().available, CAP);
}

#[test]
fn deadlines_remove_tickets_and_refuse_post_deadline_admission() {
    let manager = ResourceCoordinator::new(CAP);
    let scope = manager.admission_scope();
    let held = scope.acquire(JobKind::Benchmark, CAP).unwrap();
    let deadline = Instant::now() + Duration::from_millis(20);
    assert_eq!(
        scope
            .acquire_until(JobKind::General, SMALL, deadline)
            .unwrap_err(),
        AdmissionError::TimedOut
    );
    assert!(Instant::now() >= deadline);
    assert_eq!(manager.snapshot().waiting, 0);
    assert!(scope.cancel());
    assert_eq!(
        manager.snapshot().active,
        1,
        "cancellation cannot revoke a live permit"
    );
    drop(held);
    assert_eq!(
        manager
            .acquire_until(JobKind::General, SMALL, deadline)
            .unwrap_err(),
        AdmissionError::TimedOut
    );
    let live = manager
        .acquire_until(
            JobKind::Benchmark,
            CAP,
            Instant::now() + Duration::from_secs(5),
        )
        .unwrap();
    drop(live);
    assert_eq!(manager.snapshot().available, CAP);
}
