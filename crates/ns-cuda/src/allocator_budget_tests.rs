use super::PendingCharge;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn pending_charge_rolls_back_on_error_and_preserves_committed_bytes() {
    let bytes = AtomicU64::new(0);
    {
        let _held = PendingCharge::new(&bytes, 8, Some(8)).unwrap();
        assert!(PendingCharge::new(&bytes, 1, Some(8)).is_err());
    }
    assert_eq!(bytes.load(Ordering::Acquire), 0);
    PendingCharge::new(&bytes, 8, Some(8)).unwrap().commit();
    assert_eq!(bytes.load(Ordering::Acquire), 8);
    assert!(PendingCharge::new(&bytes, 1, Some(8)).is_err());
}

#[test]
fn unbounded_admission_rejects_counter_overflow_without_mutation() {
    let bytes = AtomicU64::new(u64::MAX - 2);
    assert!(PendingCharge::new(&bytes, 3, None).is_err());
    assert_eq!(bytes.load(Ordering::Acquire), u64::MAX - 2);
    drop(PendingCharge::new(&bytes, 2, None).unwrap());
    assert_eq!(bytes.load(Ordering::Acquire), u64::MAX - 2);
}

#[test]
fn only_one_contended_claim_is_admitted_until_release() {
    let bytes = AtomicU64::new(0);
    let start = Barrier::new(8);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    PendingCharge::new(&bytes, 4096, Some(4096))
                })
            })
            .collect();
        // All successful reservations stay held until every contender has finished.
        let claims: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(claims.iter().filter(|c| c.is_ok()).count(), 1);
        assert_eq!(bytes.load(Ordering::Acquire), 4096);
    });
    assert_eq!(bytes.load(Ordering::Acquire), 0);
}
