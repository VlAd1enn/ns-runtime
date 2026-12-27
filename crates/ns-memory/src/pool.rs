//! Thread-safe best-fit aligned workspace pool. Bounded pools use explicit
//! reservations and exclusive leases; no blocking wait or hidden fallback.
use ns_core::DeviceError;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard};

use crate::aligned::{AlignedBuffer, CACHE_LINE_ALIGN};

#[derive(Debug, Default)]
struct PoolState {
    buffers: Vec<AlignedBuffer>,
    cached_bytes: usize,
    active_bytes: usize,
    active_count: usize,
    pending_bytes: usize,
    pending_count: usize,
    peak_accounted_bytes: usize,
    fresh_allocations: u64,
    reuses: u64,
    quota_refusals: u64,
    allocation_failures: u64,
}
impl PoolState {
    fn total(&self) -> Option<usize> {
        self.cached_bytes
            .checked_add(self.active_bytes)?
            .checked_add(self.pending_bytes)
    }
    fn update_peak(&mut self) {
        self.peak_accounted_bytes = self
            .peak_accounted_bytes
            .max(self.total().unwrap_or(usize::MAX));
    }
    fn best_fit(&self, min_bytes: usize) -> Option<usize> {
        self.buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() >= min_bytes)
            .min_by_key(|(_, b)| b.len())
            .map(|(i, _)| i)
    }
    fn take_cached(&mut self, i: usize) -> AlignedBuffer {
        let buf = self.buffers.swap_remove(i);
        self.cached_bytes -= buf.len();
        buf
    }
}
/// Coherent point-in-time accounting of pool-managed payload. Legacy raw
/// checkouts from idle-only pools are not included in active/pending totals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufferPoolStats {
    pub fresh_allocations: u64,
    pub reuses: u64,
    pub cached_count: usize,
    pub cached_bytes: usize,
    pub active_count: usize,
    pub active_bytes: usize,
    pub pending_count: usize,
    pub pending_bytes: usize,
    pub total_accounted_bytes: usize,
    pub peak_accounted_bytes: usize,
    pub total_limit_bytes: Option<usize>,
    pub quota_refusals: u64,
    pub allocation_failures: u64,
}

/// Best-fit cache of transient aligned workspaces. Idle-only constructors
/// preserve the legacy raw acquire/release API; leased checkouts can also be
/// used there. A bounded-total pool accepts only leases, and its limit covers
/// idle + active lease payload + reservations for in-progress allocations.
/// This is a per-pool logical reservation, not an operating-system RAM cap.
#[derive(Debug, Default)]
pub struct BufferPool {
    state: Mutex<PoolState>,
    max_cached: usize,
    max_cached_bytes: usize,
    max_total_bytes: Option<usize>,
}

impl BufferPool {
    #[must_use]
    pub fn new(max_cached: usize) -> Self {
        Self::with_limits(max_cached, usize::MAX)
    }

    /// Retains no more than these idle limits. Legacy raw checkout remains
    /// available but its active payload is intentionally caller-managed.
    #[must_use]
    pub fn with_limits(max_cached: usize, max_cached_bytes: usize) -> Self {
        Self {
            state: Mutex::new(PoolState::default()),
            max_cached,
            max_cached_bytes,
            max_total_bytes: None,
        }
    }

    /// Bounded total managed payload; idle cap cannot exceed total cap. Raw
    /// acquisition is refused: only exclusive tracked leases may check out
    /// managed buffers.
    #[must_use]
    pub fn with_total_limits(
        max_cached: usize,
        max_cached_bytes: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            state: Mutex::new(PoolState::default()),
            max_cached,
            max_cached_bytes: max_cached_bytes.min(max_total_bytes),
            max_total_bytes: Some(max_total_bytes),
        }
    }

    fn state(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn quota_error(state: &mut PoolState, bytes: usize) -> DeviceError {
        state.quota_refusals = state.quota_refusals.saturating_add(1);
        DeviceError::OutOfMemory {
            requested_bytes: bytes,
        }
    }

    /// Legacy acquisition: zero-filled best-fit buffer or new allocation.
    /// Bounded pools reject this untracked ownership path.
    pub fn acquire(&self, min_bytes: usize) -> Result<AlignedBuffer, DeviceError> {
        if self.max_total_bytes.is_some() {
            return Err(DeviceError::BackendFailure(
                "bounded BufferPool requires acquire_lease".into(),
            ));
        }
        let reused = {
            let mut state = self.state();
            state.best_fit(min_bytes).map(|i| {
                let buf = state.take_cached(i);
                state.reuses = state.reuses.saturating_add(1);
                buf
            })
        };
        if let Some(mut buf) = reused {
            buf.as_bytes_mut().fill(0);
            return Ok(buf);
        }
        let allocated = AlignedBuffer::alloc_zeroed(min_bytes);
        let mut state = self.state();
        if allocated.is_ok() {
            state.fresh_allocations = state.fresh_allocations.saturating_add(1);
        } else {
            state.allocation_failures = state.allocation_failures.saturating_add(1);
        }
        allocated
    }

    fn cache_under_lock(&self, state: &mut PoolState, buf: AlignedBuffer) {
        let size = buf.len();
        if !buf.is_empty()
            && buf.align() >= CACHE_LINE_ALIGN
            && state.buffers.len() < self.max_cached
            && size <= self.max_cached_bytes - state.cached_bytes
            && state
                .total()
                .and_then(|n| n.checked_add(size))
                .is_some_and(|n| self.max_total_bytes.is_none_or(|cap| n <= cap))
            && state.buffers.try_reserve(1).is_ok()
        {
            state.cached_bytes += size;
            state.buffers.push(buf);
            state.update_peak();
        }
        // When rejected, buf is dropped here (still under the same state
        // lock); another lease cannot consume retired bytes before deallocation.
    }

    /// Legacy raw return. A bounded-total pool never accepts external raw
    /// buffers into its managed cache.
    pub fn release(&self, buf: AlignedBuffer) {
        if self.max_total_bytes.is_none() {
            self.cache_under_lock(&mut self.state(), buf);
        }
    }

    /// Exclusive RAII acquisition. Nonblocking refusal when insufficient
    /// total payload remains; no hidden unpooled allocation or wait. Idle
    /// buffers are evicted (largest first) if needed to fit a fresh reservation.
    pub fn acquire_lease(&self, min_bytes: usize) -> Result<BufferLease<'_>, DeviceError> {
        {
            let mut state = self.state();
            if state
                .active_count
                .checked_add(state.pending_count)
                .is_none_or(|n| n == usize::MAX)
            {
                return Err(Self::quota_error(&mut state, min_bytes));
            }
            if let Some(i) = state.best_fit(min_bytes) {
                let size = state.buffers[i].len();
                let Some(active) = state.active_bytes.checked_add(size) else {
                    return Err(Self::quota_error(&mut state, min_bytes));
                };
                let mut buf = state.take_cached(i);
                state.active_bytes = active;
                state.active_count += 1;
                state.reuses = state.reuses.saturating_add(1);
                drop(state);
                // Entire best-fit capacity is accounted before lock release.
                buf.as_bytes_mut().fill(0);
                return Ok(BufferLease {
                    pool: self,
                    buffer: Some(buf),
                });
            }
            let Some(non_idle) = state
                .active_bytes
                .checked_add(state.pending_bytes)
                .and_then(|n| n.checked_add(min_bytes))
            else {
                return Err(Self::quota_error(&mut state, min_bytes));
            };
            let cap = self.max_total_bytes.unwrap_or(usize::MAX);
            if non_idle > cap {
                return Err(Self::quota_error(&mut state, min_bytes));
            }
            // Only evict once we know the new reservation can fit even with
            // all idle payload absent. Drop evicted buffers under metadata
            // lock; no unaccounted reclaim/allocate overlap between callers.
            while state.cached_bytes > cap - non_idle {
                let i = state
                    .buffers
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, buf)| buf.len())
                    .map(|(i, _)| i)
                    .expect("nonzero cached bytes imply a cached buffer");
                drop(state.take_cached(i));
            }
            state.pending_bytes += min_bytes;
            state.pending_count += 1;
            state.update_peak();
        }
        // Reserved before physical allocation; RAII rollback even if the
        // allocation path exits early or unwinds. No pool lock held here.
        let reservation = PendingLease {
            pool: self,
            bytes: min_bytes,
            armed: true,
        };
        match AlignedBuffer::alloc_zeroed(min_bytes) {
            Ok(buf) => Ok(reservation.commit(buf)),
            Err(e) => {
                {
                    let mut state = self.state();
                    state.allocation_failures = state.allocation_failures.saturating_add(1);
                }
                Err(e)
            }
        }
    }

    /// All counters/cached/active/pending bytes sampled under one state lock.
    #[must_use]
    pub fn stats(&self) -> BufferPoolStats {
        let s = self.state();
        BufferPoolStats {
            fresh_allocations: s.fresh_allocations,
            reuses: s.reuses,
            cached_count: s.buffers.len(),
            cached_bytes: s.cached_bytes,
            active_count: s.active_count,
            active_bytes: s.active_bytes,
            pending_count: s.pending_count,
            pending_bytes: s.pending_bytes,
            total_accounted_bytes: s.total().unwrap_or(usize::MAX),
            peak_accounted_bytes: s.peak_accounted_bytes,
            total_limit_bytes: self.max_total_bytes,
            quota_refusals: s.quota_refusals,
            allocation_failures: s.allocation_failures,
        }
    }

    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.state().buffers.len()
    }
    #[must_use]
    pub fn cached_bytes(&self) -> usize {
        self.state().cached_bytes
    }
}

struct PendingLease<'a> {
    pool: &'a BufferPool,
    bytes: usize,
    armed: bool,
}
impl<'a> PendingLease<'a> {
    fn commit(mut self, buffer: AlignedBuffer) -> BufferLease<'a> {
        let mut s = self.pool.state();
        // Allocation contract: AlignedBuffer length is exactly requested.
        debug_assert_eq!(buffer.len(), self.bytes);
        s.pending_bytes -= self.bytes;
        s.pending_count -= 1;
        s.active_bytes += self.bytes;
        s.active_count += 1;
        s.fresh_allocations = s.fresh_allocations.saturating_add(1);
        self.armed = false;
        drop(s);
        BufferLease {
            pool: self.pool,
            buffer: Some(buffer),
        }
    }
}
impl Drop for PendingLease<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut s = self.pool.state();
            s.pending_bytes -= self.bytes;
            s.pending_count -= 1;
        }
    }
}

/// Exclusive tracked checkout. Dropping automatically returns the buffer to
/// the idle cache when limits permit, otherwise destroys it. No detach/raw
/// ownership API is provided, including during cancellation or unwinding.
#[derive(Debug)]
pub struct BufferLease<'a> {
    pool: &'a BufferPool,
    buffer: Option<AlignedBuffer>,
}
impl Deref for BufferLease<'_> {
    type Target = AlignedBuffer;
    fn deref(&self) -> &Self::Target {
        self.buffer.as_ref().expect("live lease")
    }
}
// Expose typed/byte views but NOT DerefMut<AlignedBuffer>: callers could
// replace the owned buffer with a differently sized allocation and corrupt
// quota accounting. The methods below expose only its initialized payload.
impl BufferLease<'_> {
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.buffer.as_mut().expect("live lease").as_bytes_mut()
    }
    pub fn as_f32_slice_mut(&mut self) -> Result<&mut [f32], DeviceError> {
        self.buffer.as_mut().expect("live lease").as_f32_slice_mut()
    }
}
impl Drop for BufferLease<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            let mut s = self.pool.state();
            s.active_count -= 1;
            s.active_bytes -= buf.len();
            self.pool.cache_under_lock(&mut s, buf);
        }
    }
}
