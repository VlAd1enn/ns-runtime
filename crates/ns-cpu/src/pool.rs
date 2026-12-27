//! Low-latency spin-then-park work-partitioning thread pool for CPU inference.
//!
//! Phase II hardened design:
//! - `Ordering::SeqCst` Dekker store-load barrier closing x86-64 TSO lost-wakeup races
//! - Graceful degradation if OS thread spawn fails (zero `.expect()` / panics in constructor)
//! - Thread-local re-entrancy guard: nested `parallel_for` executes inline instead of deadlocking
//! - Worker panic capture & propagation: panics inside closures are never silently swallowed
//! - Cooperative `AtomicBool` cancellation support (`parallel_for_cancellable`)

use std::cell::{Cell, UnsafeCell};
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const SPIN_ITERS: usize = 4_000;

// Preserve explicit 1..=12-thread configurations (including on constrained CI hosts).
// Larger pools must fit the host's available logical parallelism. This is a per-pool
// admission limit, not a process-wide quota or an optimal thread-count prediction.
const EXPLICIT_THREAD_FLOOR: usize = 12;

fn admitted_threads(requested: usize, available: usize) -> usize {
    requested.clamp(1, available.max(EXPLICIT_THREAD_FLOOR))
}

thread_local! {
    /// Marks threads currently executing inside a `ThreadPool` worker or dispatcher frame
    /// so nested `parallel_for` calls run inline instead of deadlocking on `dispatch_lock`.
    static IN_PARALLEL_REGION: Cell<bool> = const { Cell::new(false) };
}

struct RegionGuard(bool);

impl RegionGuard {
    fn enter() -> Self {
        let prev = IN_PARALLEL_REGION.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        Self(prev)
    }
}

impl Drop for RegionGuard {
    fn drop(&mut self) {
        IN_PARALLEL_REGION.with(|c| c.set(self.0));
    }
}

#[derive(Clone, Copy)]
struct JobDescriptor {
    func: fn(*const (), usize, usize),
    data: *const (),
    total_items: usize,
    total_threads: usize,
}

// SAFETY: `JobDescriptor` only lives during `parallel_for`, where `data` points to a `Sync`
// closure on the caller's stack and the caller blocks until all workers finish before returning.
unsafe impl Send for JobDescriptor {}
unsafe impl Sync for JobDescriptor {}

struct SharedState {
    /// Protected logically by `dispatch_lock` + `generation` release/acquire protocol.
    job: UnsafeCell<Option<JobDescriptor>>,
    /// Monotonically incremented on every new dispatch.
    generation: AtomicUsize,
    /// Number of worker threads that have finished the current generation.
    done_count: AtomicUsize,
    /// Number of workers currently parked on `park_cv`.
    parked_workers: AtomicUsize,
    /// Shutdown flag for clean RAII teardown.
    shutdown: AtomicBool,
    /// Records whether any worker panicked during the current dispatch.
    panicked: AtomicBool,
    /// Stores the first panic payload message for propagation to the caller thread.
    panic_msg: Mutex<Option<String>>,
    /// Serializes concurrent callers to `parallel_for` if a pool is shared.
    dispatch_lock: Mutex<()>,
    /// Used strictly for parking idle workers after spin timeout.
    park_lock: Mutex<usize>,
    park_cv: Condvar,
}

// SAFETY: `job` is written exclusively while holding `dispatch_lock` with zero active workers,
// published via `generation.store(SeqCst)`, read by workers after `generation.load(Acquire)`,
// and never overwritten until `done_count == n_workers` (Acquire).
unsafe impl Sync for SharedState {}

/// Strict-Provenance raw mutable pointer wrapper for writing strictly disjoint memory regions
/// from parallel worker threads without creating overlapping `&mut [T]` slices (zero UB!).
#[derive(Clone, Copy, Debug)]
pub struct SendMutPtr<T>(*mut T);

impl<T> SendMutPtr<T> {
    /// Wraps a raw mutable pointer preserving its original provenance.
    #[inline]
    #[must_use]
    pub const fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    /// Returns the underlying raw mutable pointer.
    #[inline]
    #[must_use]
    pub const fn as_ptr(self) -> *mut T {
        self.0
    }

    /// Offsets the underlying raw mutable pointer by `count` elements preserving provenance.
    ///
    /// # Safety
    /// Same preconditions as `<*mut T>::add`: offset must stay within the same allocated object.
    #[inline]
    pub unsafe fn add(self, count: usize) -> *mut T {
        // SAFETY: Caller guarantees `count` is in bounds of the allocation.
        unsafe { self.0.add(count) }
    }
}

// SAFETY: Transferring a raw pointer across threads is safe; actual dereferencing remains
// `unsafe` and callers must guarantee disjoint element ranges per thread.
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

/// Reusable RAII CPU thread pool with configurable worker count.
pub struct ThreadPool {
    n_threads: usize,
    shared: Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadPool")
            .field("n_threads", &self.n_threads)
            .finish()
    }
}

impl ThreadPool {
    /// Creates a new thread pool with up to `n_threads` participating threads
    /// (1 caller thread + up to `n_threads - 1` background workers).
    ///
    /// Explicit requests are capped at the larger of 12 and available logical CPUs,
    /// before reserving handles or spawning workers. Smaller pools still work if
    /// handle reservation or worker creation fails; use [`Self::num_threads`] for
    /// the actual participating count.
    #[must_use]
    pub fn new(n_threads: usize) -> Self {
        let available = thread::available_parallelism().map_or(1, usize::from);
        let requested_workers = admitted_threads(n_threads, available) - 1;
        let shared = Arc::new(SharedState {
            job: UnsafeCell::new(None),
            generation: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            panic_msg: Mutex::new(None),
            dispatch_lock: Mutex::new(()),
            park_lock: Mutex::new(0),
            park_cv: Condvar::new(),
        });

        let mut handles = Vec::new();
        let max_workers = if handles.try_reserve_exact(requested_workers).is_ok() {
            requested_workers
        } else {
            0
        };
        for wid in 1..=max_workers {
            let st = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("ns-cpu-worker-{wid}"))
                .spawn(move || worker_loop(wid, &st))
            {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let actual_threads = 1 + handles.len();

        Self {
            n_threads: actual_threads,
            shared,
            handles,
        }
    }

    /// Returns actual participating thread count (including caller thread).
    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Executes `f(start, end)` across contiguous subranges partitioning `0..total_items`.
    ///
    /// Runs inline without synchronization overhead when `self.n_threads == 1`,
    /// `total_items <= min_chunk`, or when called re-entrantly from inside an active worker.
    ///
    /// If `f` panics on any worker or caller thread, the pool cleans up the job safely and
    /// propagates the panic to the caller thread (never silently drops errors).
    pub fn parallel_for<F>(&self, total_items: usize, min_chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let min_chunk = min_chunk.max(1);
        let in_region = IN_PARALLEL_REGION.with(Cell::get);
        if self.n_threads <= 1 || total_items <= min_chunk || in_region {
            f(0, total_items);
            return;
        }

        let active_threads = total_items.div_ceil(min_chunk).min(self.n_threads);
        if active_threads <= 1 {
            f(0, total_items);
            return;
        }

        fn trampoline<F: Fn(usize, usize) + Sync>(ptr: *const (), start: usize, end: usize) {
            // SAFETY: `ptr` points to the live stack-allocated `F` on the caller thread,
            // which blocks until every worker finishes before returning.
            let func = unsafe { &*ptr.cast::<F>() };
            func(start, end);
        }

        let _region_guard = RegionGuard::enter();
        let _dispatch_guard = self
            .shared
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let n_workers = self.n_threads - 1;

        self.shared.done_count.store(0, Ordering::Relaxed);
        self.shared.panicked.store(false, Ordering::Relaxed);
        if let Ok(mut pm) = self.shared.panic_msg.lock() {
            *pm = None;
        }

        // SAFETY: Holding `dispatch_lock`, and no workers are executing a prior job.
        unsafe {
            *self.shared.job.get() = Some(JobDescriptor {
                func: trampoline::<F>,
                data: (&raw const f).cast::<()>(),
                total_items,
                total_threads: active_threads,
            });
        }

        let next_gen = self
            .shared
            .generation
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        // SeqCst forms a Dekker store-load barrier with workers' `parked_workers.fetch_add(SeqCst)`
        // + `generation.load(SeqCst)`, preventing x86-64 TSO store-buffer lost wakeups.
        self.shared.generation.store(next_gen, Ordering::SeqCst);

        // Wake parked workers if any worker has entered or is entering the park path.
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let mut g = self
                .shared
                .park_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *g = next_gen;
            self.shared.park_cv.notify_all();
        }

        // Caller thread executes slice 0 concurrently with workers
        let (s0, e0) = partition_range(0, active_threads, total_items);
        let caller_panic = if s0 < e0 {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(s0, e0))).err()
        } else {
            None
        };

        // ALWAYS wait for all workers to finish before clearing `job` or propagating any panic
        // (guarantees stack closure `f` stays valid until every worker exits the job!).
        let mut spins = 0usize;
        while self.shared.done_count.load(Ordering::Acquire) < n_workers {
            spin_loop();
            spins += 1;
            if spins > 50_000 {
                if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
                    let _g = self
                        .shared
                        .park_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    self.shared.park_cv.notify_all();
                }
                thread::yield_now();
                spins = 0;
            }
        }

        // SAFETY: All workers have finished (`done_count == n_workers` with Acquire).
        unsafe {
            *self.shared.job.get() = None;
        }

        if let Some(payload) = caller_panic {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            let msg = self
                .shared
                .panic_msg
                .lock()
                .ok()
                .and_then(|mut g| g.take())
                .unwrap_or_else(|| "ns-cpu worker thread panicked".to_string());
            panic!("ns-cpu ThreadPool worker panic: {msg}");
        }
    }

    /// Cooperative cancellable `parallel_for`: skips remaining work chunks if `cancel` is raised.
    /// Returns `true` if completed, `false` if cancelled.
    pub fn parallel_for_cancellable<F>(
        &self,
        total_items: usize,
        min_chunk: usize,
        cancel: &AtomicBool,
        f: F,
    ) -> bool
    where
        F: Fn(usize, usize) + Sync,
    {
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        self.parallel_for(total_items, min_chunk, |s, e| {
            if !cancel.load(Ordering::Acquire) {
                f(s, e);
            }
        });
        !cancel.load(Ordering::Acquire)
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        let next_gen = self
            .shared
            .generation
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.shared.generation.store(next_gen, Ordering::SeqCst);
        {
            let mut g = self
                .shared
                .park_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *g = next_gen;
            self.shared.park_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
fn partition_range(tid: usize, active_threads: usize, total_items: usize) -> (usize, usize) {
    if tid >= active_threads {
        return (0, 0);
    }
    let base = total_items / active_threads;
    let rem = total_items % active_threads;
    let start = tid * base + tid.min(rem);
    let len = base + usize::from(tid < rem);
    (start, start + len)
}

fn format_panic_payload(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn worker_loop(wid: usize, st: &SharedState) {
    let _worker_region = RegionGuard::enter();
    let mut last_gen = 0usize;
    loop {
        // 1. Short low-latency spin wait for next generation
        let mut cur_gen = st.generation.load(Ordering::Acquire);
        if cur_gen == last_gen {
            for _ in 0..SPIN_ITERS {
                spin_loop();
                cur_gen = st.generation.load(Ordering::Acquire);
                if cur_gen != last_gen || st.shutdown.load(Ordering::Acquire) {
                    break;
                }
            }
        }

        // 2. If still idle, park on condvar so CPU drops to 0% when not generating.
        // SeqCst fetch_add before checking generation under park_lock closes the lost-wakeup race.
        if cur_gen == last_gen && !st.shutdown.load(Ordering::SeqCst) {
            st.parked_workers.fetch_add(1, Ordering::SeqCst);
            let mut g = st.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            while st.generation.load(Ordering::SeqCst) == last_gen
                && !st.shutdown.load(Ordering::SeqCst)
            {
                g = st.park_cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            drop(g);
            st.parked_workers.fetch_sub(1, Ordering::SeqCst);
            cur_gen = st.generation.load(Ordering::Acquire);
        }

        if st.shutdown.load(Ordering::SeqCst) {
            return;
        }
        last_gen = cur_gen;

        // SAFETY: `generation` Acquire synchronizes with caller's SeqCst store after writing `job`.
        let job_opt = unsafe { *st.job.get() };
        if let Some(job) = job_opt {
            let (start, end) = partition_range(wid, job.total_threads, job.total_items);
            if start < end
                && let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    (job.func)(job.data, start, end);
                }))
            {
                if let Ok(mut slot) = st.panic_msg.lock()
                    && slot.is_none()
                {
                    *slot = Some(format_panic_payload(&payload));
                }
                st.panicked.store(true, Ordering::Release);
            }
        }

        st.done_count.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn thread_admission_caps_requests_before_allocating() {
        assert_eq!(admitted_threads(0, 8), 1);
        assert_eq!(admitted_threads(12, 1), 12);
        assert_eq!(admitted_threads(usize::MAX, 1), 12);
        assert_eq!(admitted_threads(usize::MAX, 32), 32);
        assert_eq!(admitted_threads(20, 32), 20);
    }

    #[test]
    fn thread_pool_parallel_for_sums_exact() {
        for n_threads in [1, 2, 4, 6, 8] {
            let pool = ThreadPool::new(n_threads);
            let sum = AtomicU64::new(0);
            pool.parallel_for(10_000, 100, |s, e| {
                let local: u64 = (s..e).map(|x| x as u64).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 9_999 * 10_000 / 2);
        }
    }

    #[test]
    fn thread_pool_spin_to_park_boundary_no_lost_wakeup() {
        let pool = ThreadPool::new(6);
        for iter in 0..500u64 {
            if iter % 20 == 0 {
                std::thread::sleep(std::time::Duration::from_micros(150));
            }
            let sum = AtomicU64::new(0);
            pool.parallel_for(512, 16, |s, e| {
                let local: u64 = (s..e).map(|x| x as u64).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 511 * 512 / 2);
        }
    }

    #[test]
    fn thread_pool_reentrant_call_does_not_deadlock() {
        let pool = ThreadPool::new(4);
        let sum = AtomicU64::new(0);
        pool.parallel_for(64, 8, |s, e| {
            pool.parallel_for(e - s, 2, |is, ie| {
                let local: u64 = (s + is..s + ie).map(|x| x as u64).sum();
                sum.fetch_add(local, Ordering::Relaxed);
            });
        });
        assert_eq!(sum.load(Ordering::Relaxed), 63 * 64 / 2);
    }

    #[test]
    fn thread_pool_propagates_worker_panic_and_remains_healthy() {
        let pool = ThreadPool::new(4);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(64, 8, |s, _e| {
                if s >= 16 {
                    panic!("deliberate worker fault");
                }
            });
        }));
        assert!(res.is_err(), "worker panic must propagate to caller");

        // Pool must remain fully operational for subsequent jobs after a panic!
        let sum = AtomicU64::new(0);
        pool.parallel_for(100, 10, |s, e| {
            sum.fetch_add((s..e).sum::<usize>() as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 99 * 100 / 2);
    }

    #[test]
    fn thread_pool_cancellation_skips_work() {
        let pool = ThreadPool::new(4);
        let cancel = AtomicBool::new(true);
        let touched = AtomicU64::new(0);
        let completed = pool.parallel_for_cancellable(1024, 16, &cancel, |_, _| {
            touched.fetch_add(1, Ordering::Relaxed);
        });
        assert!(!completed);
        assert_eq!(touched.load(Ordering::Relaxed), 0);
    }
}
