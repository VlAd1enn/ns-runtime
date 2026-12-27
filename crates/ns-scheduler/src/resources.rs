//! Cooperative admission control for jobs in a single manager process.
//!
//! Share one coordinator between workers; separate instances (or processes)
//! do not share limits. Budgets represent declared peak use, not OS-enforced
//! quotas or live memory readings. Reserve a single combined request before
//! launching a job; hold its permit until any child process has exited.
//! Never wait for a second permit while holding one (nested waits can deadlock).
//!
//! A benchmark runs alone; Cargo builds and training experiments share one
//! heavy lane. Other jobs can overlap when all declared resources fit.
//! Blocking callers are admitted FIFO, so a large reservation is not starved
//! by smaller ones (deliberate head-of-line blocking).

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// CPU execution slots and byte budgets for host and GPU allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    pub cpu_slots: u32,
    pub ram_bytes: u64,
    pub vram_bytes: u64,
}

impl Budget {
    #[must_use]
    pub const fn new(cpu_slots: u32, ram_bytes: u64, vram_bytes: u64) -> Self {
        Self {
            cpu_slots,
            ram_bytes,
            vram_bytes,
        }
    }

    fn fits(self, available: Self) -> bool {
        self.cpu_slots <= available.cpu_slots
            && self.ram_bytes <= available.ram_bytes
            && self.vram_bytes <= available.vram_bytes
    }

    fn minus(self, other: Self) -> Self {
        Self::new(
            self.cpu_slots - other.cpu_slots,
            self.ram_bytes - other.ram_bytes,
            self.vram_bytes - other.vram_bytes,
        )
    }

    fn plus(self, other: Self) -> Self {
        Self::new(
            self.cpu_slots + other.cpu_slots,
            self.ram_bytes + other.ram_bytes,
            self.vram_bytes + other.vram_bytes,
        )
    }
}

/// Scheduling class, in addition to the job's resource budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    General,
    CargoBuild,
    Training,
    /// Exclusive across all cooperating jobs to avoid measurement interference.
    Benchmark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// At least one CPU slot is required for every job.
    NoCpuSlots,
    /// Request cannot ever fit this coordinator's total budget.
    ExceedsCapacity,
    /// Nonblocking acquisition would bypass a waiter or exceed available resources.
    Busy,
    /// The caller's admission deadline passed before acquiring a permit.
    TimedOut,
    /// This admission scope was explicitly cancelled.
    Cancelled,
    /// The coordinator no longer admits new jobs.
    Closed,
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoCpuSlots => "jobs must reserve at least one CPU slot",
            Self::ExceedsCapacity => "request exceeds total capacity",
            Self::Busy => "resource reservation would block",
            Self::TimedOut => "resource reservation deadline expired",
            Self::Cancelled => "resource reservation cancelled",
            Self::Closed => "coordinator is closed",
        })
    }
}
impl std::error::Error for AdmissionError {}

/// Atomic view of current resource accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceSnapshot {
    pub capacity: Budget,
    pub available: Budget,
    pub active: u32,
    pub waiting: usize,
    pub closed: bool,
}

#[derive(Debug)]
struct State {
    available: Budget,
    active: u32,
    exclusive: bool,
    heavy: bool,
    waiting: VecDeque<Arc<()>>,
    closed: bool,
}

impl State {
    fn accepts(&self, kind: JobKind, need: Budget) -> bool {
        !self.exclusive
            && need.fits(self.available)
            && match kind {
                JobKind::Benchmark => self.active == 0,
                JobKind::Training | JobKind::CargoBuild => !self.heavy,
                JobKind::General => true,
            }
    }

    fn reserve(&mut self, kind: JobKind, need: Budget) {
        self.available = self.available.minus(need);
        self.active += 1;
        match kind {
            JobKind::Benchmark => self.exclusive = true,
            JobKind::Training | JobKind::CargoBuild => self.heavy = true,
            JobKind::General => {}
        }
    }
}

#[derive(Debug)]
struct Inner {
    capacity: Budget,
    state: Mutex<State>,
    changed: Condvar,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Cloneable, thread-safe handle. Clones refer to the same coordinator.
#[derive(Clone, Debug)]
pub struct ResourceCoordinator(Arc<Inner>);

impl ResourceCoordinator {
    #[must_use]
    pub fn new(capacity: Budget) -> Self {
        Self(Arc::new(Inner {
            capacity,
            state: Mutex::new(State {
                available: capacity,
                active: 0,
                exclusive: false,
                heavy: false,
                waiting: VecDeque::new(),
                closed: false,
            }),
            changed: Condvar::new(),
        }))
    }

    fn validate(&self, state: &State, need: Budget) -> Result<(), AdmissionError> {
        if state.closed {
            Err(AdmissionError::Closed)
        } else if need.cpu_slots == 0 {
            Err(AdmissionError::NoCpuSlots)
        } else if !need.fits(self.0.capacity) {
            Err(AdmissionError::ExceedsCapacity)
        } else {
            Ok(())
        }
    }

    fn reserve(&self, state: &mut State, kind: JobKind, need: Budget) -> ResourcePermit {
        state.reserve(kind, need);
        ResourcePermit {
            inner: self.0.clone(),
            kind,
            need,
        }
    }

    /// Does not wait for resources; fails with Busy while an earlier job is queued.
    pub fn try_acquire(
        &self,
        kind: JobKind,
        need: Budget,
    ) -> Result<ResourcePermit, AdmissionError> {
        let mut state = self.0.lock();
        self.validate(&state, need)?;
        if !state.waiting.is_empty() || !state.accepts(kind, need) {
            return Err(AdmissionError::Busy);
        }
        Ok(self.reserve(&mut state, kind, need))
    }

    /// Blocks on a condition variable until admitted or closed. No polling.
    pub fn acquire(&self, kind: JobKind, need: Budget) -> Result<ResourcePermit, AdmissionError> {
        self.acquire_inner(kind, need, None, None)
    }

    /// Blocks only until this absolute monotonic deadline. An expired deadline
    /// refuses even an immediately available permit. No polling.
    pub fn acquire_until(
        &self,
        kind: JobKind,
        need: Budget,
        deadline: Instant,
    ) -> Result<ResourcePermit, AdmissionError> {
        self.acquire_inner(kind, need, Some(deadline), None)
    }

    /// Creates a cancellation scope for a logical request. Clones affect the same
    /// scope, not unrelated callers or previously granted permits.
    #[must_use]
    pub fn admission_scope(&self) -> AdmissionScope {
        AdmissionScope {
            coordinator: self.clone(),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    fn acquire_inner(
        &self,
        kind: JobKind,
        need: Budget,
        deadline: Option<Instant>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<ResourcePermit, AdmissionError> {
        let mut state = self.0.lock();
        self.validate(&state, need)?;
        let mut ticket = None;
        loop {
            let refused = if state.closed {
                Some(AdmissionError::Closed)
            } else if cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                Some(AdmissionError::Cancelled)
            } else if deadline.is_some_and(|end| Instant::now() >= end) {
                Some(AdmissionError::TimedOut)
            } else {
                None
            };
            if let Some(error) = refused {
                if let Some(ours) = ticket {
                    state.waiting.retain(|entry| !Arc::ptr_eq(entry, &ours));
                    drop(state);
                    // The newly unblocked head may fit while another job is active.
                    self.0.changed.notify_all();
                }
                return Err(error);
            }
            let our_turn = match (&ticket, state.waiting.front()) {
                (None, None) => true,
                (Some(ours), Some(head)) => Arc::ptr_eq(ours, head),
                _ => false,
            };
            if our_turn && state.accepts(kind, need) {
                if ticket.is_some() {
                    state.waiting.pop_front();
                }
                let permit = self.reserve(&mut state, kind, need);
                drop(state);
                if ticket.is_some() {
                    self.0.changed.notify_all();
                }
                return Ok(permit);
            }
            if ticket.is_none() {
                let ours = Arc::new(());
                state.waiting.push_back(Arc::clone(&ours));
                ticket = Some(ours);
            }
            state = if let Some(end) = deadline {
                // Recheck the absolute deadline after every wake; unrelated
                // permits, cancellation and spurious wakes never extend it.
                self.0
                    .changed
                    .wait_timeout(state, end.saturating_duration_since(Instant::now()))
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0
            } else {
                self.0
                    .changed
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            };
        }
    }

    /// Wake queued workers and reject future work. Active permits stay valid.
    pub fn close(&self) {
        let mut state = self.0.lock();
        state.closed = true;
        state.waiting.clear();
        drop(state);
        self.0.changed.notify_all();
    }

    #[must_use]
    pub fn snapshot(&self) -> ResourceSnapshot {
        let state = self.0.lock();
        ResourceSnapshot {
            capacity: self.0.capacity,
            available: state.available,
            active: state.active,
            waiting: state.waiting.len(),
            closed: state.closed,
        }
    }
}

/// Reusable only within one logical request. Cancellation is sticky: it stops
/// all its queued admissions and rejects future ones. It does NOT revoke a
/// granted permit or terminate active computation; the owner must stop it.
#[derive(Clone, Debug)]
pub struct AdmissionScope {
    coordinator: ResourceCoordinator,
    cancelled: Arc<AtomicBool>,
}

impl AdmissionScope {
    /// Wake pending reservations without polling. Cancellation and admission
    /// are ordered under the same mutex, avoiding a missed wake or a grant
    /// after cancellation wins. Returns true only for the first cancel.
    pub fn cancel(&self) -> bool {
        let state = self.coordinator.0.lock();
        let was_cancelled = self.cancelled.swap(true, Ordering::Relaxed);
        drop(state);
        if !was_cancelled {
            self.coordinator.0.changed.notify_all();
        }
        !was_cancelled
    }

    /// Wait for resources, respecting this scope's cancellation.
    pub fn acquire(&self, kind: JobKind, need: Budget) -> Result<ResourcePermit, AdmissionError> {
        self.coordinator
            .acquire_inner(kind, need, None, Some(&self.cancelled))
    }

    /// Wait while this scope is live and the absolute deadline has not expired.
    pub fn acquire_until(
        &self,
        kind: JobKind,
        need: Budget,
        deadline: Instant,
    ) -> Result<ResourcePermit, AdmissionError> {
        self.coordinator
            .acquire_inner(kind, need, Some(deadline), Some(&self.cancelled))
    }
}

/// A non-cloneable reservation; dropping it returns every resource atomically.
#[derive(Debug)]
#[must_use = "dropping the permit immediately releases the resources"]
pub struct ResourcePermit {
    inner: Arc<Inner>,
    kind: JobKind,
    need: Budget,
}

impl Drop for ResourcePermit {
    fn drop(&mut self) {
        let mut state = self.inner.lock();
        state.available = state.available.plus(self.need);
        state.active -= 1;
        match self.kind {
            JobKind::Benchmark => state.exclusive = false,
            JobKind::Training | JobKind::CargoBuild => state.heavy = false,
            JobKind::General => {}
        }
        drop(state);
        self.inner.changed.notify_all();
    }
}
