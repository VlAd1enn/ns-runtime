//! Memory usage accounting and OS-level process RAM/peak RSS reporting.

use std::sync::{Mutex, MutexGuard};

/// Logical memory allocation category tracked by the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryCategory {
    Weights,
    Workspace,
    KvCache,
    Session,
    CpuBuffer,
    GpuBuffer,
}

/// Snapshot of runtime-tracked memory bytes across categories.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub weights_bytes: usize,
    pub workspace_bytes: usize,
    pub kv_cache_bytes: usize,
    pub session_bytes: usize,
    pub cpu_buffer_bytes: usize,
    pub gpu_buffer_bytes: usize,
    pub total_live_bytes: usize,
    pub peak_live_bytes: usize,
}

/// Refused checked accounting transaction. No category, total, or peak changes
/// on failure; this accounts logical payload only, not process RSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryAccountingError {
    Overflow,
    LimitExceeded {
        requested_bytes: usize,
        limit_bytes: usize,
    },
    ExcessFree {
        category: MemoryCategory,
        live_bytes: usize,
        requested_bytes: usize,
    },
}

impl std::fmt::Display for MemoryAccountingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow => write!(f, "memory accounting arithmetic overflow"),
            Self::LimitExceeded {
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "logical memory request {requested_bytes} exceeds {limit_bytes} byte limit"
            ),
            Self::ExcessFree {
                category,
                live_bytes,
                requested_bytes,
            } => write!(
                f,
                "cannot free {requested_bytes} bytes from {category:?} containing {live_bytes}"
            ),
        }
    }
}
impl std::error::Error for MemoryAccountingError {}
impl From<MemoryAccountingError> for nc_core::RuntimeError {
    fn from(error: MemoryAccountingError) -> Self {
        match error {
            MemoryAccountingError::Overflow => nc_core::TensorError::SizeOverflow.into(),
            MemoryAccountingError::LimitExceeded {
                requested_bytes,
                limit_bytes,
            } => Self::MemoryLimitExceeded {
                requested_bytes,
                limit_bytes,
            },
            MemoryAccountingError::ExcessFree { .. } => Self::InvalidConfig(error.to_string()),
        }
    }
}

/// Thread-safe coherent logical memory accounting. A single short state lock
/// makes category, total and peak updates atomic as a transaction. This is
/// lifecycle/accounting metadata, not a lock around compute or allocation.
#[derive(Debug, Default)]
pub struct MemoryTracker {
    state: Mutex<MemorySnapshot>,
}
impl MemoryTracker {
    /// Creates an empty tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(MemorySnapshot {
                weights_bytes: 0,
                workspace_bytes: 0,
                kv_cache_bytes: 0,
                session_bytes: 0,
                cpu_buffer_bytes: 0,
                gpu_buffer_bytes: 0,
                total_live_bytes: 0,
                peak_live_bytes: 0,
            }),
        }
    }

    fn state(&self) -> MutexGuard<'_, MemorySnapshot> {
        // All checked mutations stage a copy before publication. Recovering a
        // poisoned mutex retains its last coherent state.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn slot(snapshot: &mut MemorySnapshot, category: MemoryCategory) -> &mut usize {
        match category {
            MemoryCategory::Weights => &mut snapshot.weights_bytes,
            MemoryCategory::Workspace => &mut snapshot.workspace_bytes,
            MemoryCategory::KvCache => &mut snapshot.kv_cache_bytes,
            MemoryCategory::Session => &mut snapshot.session_bytes,
            MemoryCategory::CpuBuffer => &mut snapshot.cpu_buffer_bytes,
            MemoryCategory::GpuBuffer => &mut snapshot.gpu_buffer_bytes,
        }
    }
    /// Atomically checks and records an allocation batch. Optional limit is
    /// applied to all tracked categories together; no OS reservation is implied.
    pub fn try_record_allocations(
        &self,
        allocations: &[(MemoryCategory, usize)],
        limit: Option<usize>,
    ) -> Result<(), MemoryAccountingError> {
        let mut state = self.state();
        let mut next = *state;
        for &(category, bytes) in allocations {
            let total = next
                .total_live_bytes
                .checked_add(bytes)
                .ok_or(MemoryAccountingError::Overflow)?;
            if let Some(limit_bytes) = limit
                && total > limit_bytes
            {
                return Err(MemoryAccountingError::LimitExceeded {
                    requested_bytes: total,
                    limit_bytes,
                });
            }
            let slot = Self::slot(&mut next, category);
            *slot = slot
                .checked_add(bytes)
                .ok_or(MemoryAccountingError::Overflow)?;
            next.total_live_bytes = total;
        }
        next.peak_live_bytes = next.peak_live_bytes.max(next.total_live_bytes);
        *state = next;
        Ok(())
    }
    /// Atomically checks a free batch. Duplicate categories are processed in
    /// order, and any excess free rejects the entire batch.
    pub fn try_record_frees(
        &self,
        frees: &[(MemoryCategory, usize)],
    ) -> Result<(), MemoryAccountingError> {
        let mut state = self.state();
        let mut next = *state;
        for &(category, bytes) in frees {
            let slot = Self::slot(&mut next, category);
            *slot = slot
                .checked_sub(bytes)
                .ok_or(MemoryAccountingError::ExcessFree {
                    category,
                    live_bytes: *slot,
                    requested_bytes: bytes,
                })?;
            next.total_live_bytes = next
                .total_live_bytes
                .checked_sub(bytes)
                .ok_or(MemoryAccountingError::Overflow)?;
        }
        *state = next;
        Ok(())
    }
    /// Compatibility no-result allocation adapter. Impossible arithmetic
    /// overflow refuses the update; new callers should propagate the explicit
    /// error from try_record_allocations instead.
    pub fn record_alloc(&self, category: MemoryCategory, bytes: usize) {
        let _ = self.try_record_allocations(&[(category, bytes)], None);
    }
    /// Compatibility clamped free: subtract only the existing category amount.
    /// Over-free can never subtract bytes belonging to other categories.
    pub fn record_free(&self, category: MemoryCategory, bytes: usize) {
        self.record_frees(&[(category, bytes)]);
    }
    /// Non-fallible grouped teardown using the same category-local clamping.
    /// Strict callers can use try_record_frees to detect bookkeeping errors.
    pub fn record_frees(&self, frees: &[(MemoryCategory, usize)]) {
        let mut state = self.state();
        let mut next = *state;
        for &(category, bytes) in frees {
            let slot = Self::slot(&mut next, category);
            let actual = bytes.min(*slot);
            *slot -= actual;
            next.total_live_bytes -= actual;
        }
        *state = next;
    }
    /// Consistent snapshot: total equals sum of six categories and peak never
    /// falls below total. Snapshot does not measure allocator or OS RSS.
    #[must_use]
    pub fn snapshot(&self) -> MemorySnapshot {
        *self.state()
    }
}

/// Process-wide OS memory metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessMemoryInfo {
    /// Current resident working set in bytes.
    pub current_rss_bytes: u64,
    /// Peak resident working set in bytes over the process lifetime.
    pub peak_rss_bytes: u64,
}

/// Queries live OS resident and peak RAM usage for the current process.
#[must_use]
pub fn process_memory_info() -> ProcessMemoryInfo {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }

        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }

        let mut counters = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        // SAFETY: `counters` is properly sized with `cb = size_of::<ProcessMemoryCounters>()`
        // and `GetCurrentProcess()` returns the valid pseudo-handle of the current process.
        let ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        if ok != 0 {
            ProcessMemoryInfo {
                current_rss_bytes: counters.working_set_size as u64,
                peak_rss_bytes: counters.peak_working_set_size as u64,
            }
        } else {
            ProcessMemoryInfo::default()
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut info = ProcessMemoryInfo::default();
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        info.current_rss_bytes = kb * 1024;
                    }
                } else if let Some(rest) = line.strip_prefix("VmHWM:")
                    && let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                {
                    info.peak_rss_bytes = kb * 1024;
                }
            }
        }
        info
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        ProcessMemoryInfo::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_tracker_and_process_info() {
        let tracker = MemoryTracker::new();
        tracker.record_alloc(MemoryCategory::Weights, 1024);
        tracker.record_alloc(MemoryCategory::KvCache, 512);
        tracker.record_free(MemoryCategory::KvCache, 256);
        let snap = tracker.snapshot();
        assert_eq!(snap.weights_bytes, 1024);
        assert_eq!(snap.kv_cache_bytes, 256);
        assert_eq!(snap.total_live_bytes, 1280);
        assert_eq!(snap.peak_live_bytes, 1536);

        let proc_mem = process_memory_info();
        assert!(proc_mem.peak_rss_bytes > 0);
    }
}
