//! Hardware-accurate GPU profiling using CUDA Event pairs (`cuEventElapsedTime`).

use std::collections::BTreeMap;

use ns_core::DeviceError;

use crate::context::{CudaContext, CudaEvent, CudaStream};

/// Aggregated hardware timing statistics for a single GPU kernel category.
#[derive(Debug, Clone, Default)]
pub struct CudaOpStat {
    pub calls: u64,
    pub total_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

/// GPU hardware profiler backed by [`CudaEvent`] timestamps (zero overhead when disabled).
#[derive(Debug)]
pub struct CudaProfiler {
    ctx: CudaContext,
    enabled: bool,
    pending: Vec<(String, CudaEvent, CudaEvent)>,
    stats: BTreeMap<String, CudaOpStat>,
}

impl CudaProfiler {
    /// Creates a new CUDA profiler (`enabled = false` incurs zero event recording overhead).
    #[must_use]
    pub fn new(ctx: CudaContext, enabled: bool) -> Self {
        Self {
            ctx,
            enabled,
            pending: Vec::new(),
            stats: BTreeMap::new(),
        }
    }

    /// Enables or disables GPU event recording.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Records a start event if profiling is enabled.
    pub fn begin(&self, stream: &CudaStream) -> Result<Option<CudaEvent>, DeviceError> {
        if !self.enabled {
            return Ok(None);
        }
        let ev = CudaEvent::new(self.ctx.clone(), true)?;
        ev.record(stream)?;
        Ok(Some(ev))
    }

    /// Records an end event and queues the pair for lazy resolution upon [`Self::flush`].
    pub fn end(
        &mut self,
        label: &str,
        start: Option<CudaEvent>,
        stream: &CudaStream,
    ) -> Result<(), DeviceError> {
        if let Some(s_ev) = start {
            let e_ev = CudaEvent::new(self.ctx.clone(), true)?;
            e_ev.record(stream)?;
            self.pending.push((label.to_string(), s_ev, e_ev));
        }
        Ok(())
    }

    /// Synchronizes pending events and accumulates hardware-measured durations.
    pub fn flush(&mut self) -> Result<(), DeviceError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        if let Some((_, _, last_end)) = self.pending.last() {
            last_end.synchronize()?;
        }
        for (label, s_ev, e_ev) in self.pending.drain(..) {
            let ms = f64::from(CudaEvent::elapsed_ms(&s_ev, &e_ev)?);
            let entry = self.stats.entry(label).or_insert(CudaOpStat {
                calls: 0,
                total_ms: 0.0,
                min_ms: f64::INFINITY,
                max_ms: 0.0,
            });
            entry.calls += 1;
            entry.total_ms += ms;
            if ms < entry.min_ms {
                entry.min_ms = ms;
            }
            if ms > entry.max_ms {
                entry.max_ms = ms;
            }
        }
        Ok(())
    }

    /// Returns accumulated per-op GPU timing table.
    #[must_use]
    pub const fn stats(&self) -> &BTreeMap<String, CudaOpStat> {
        &self.stats
    }

    /// Clears recorded statistics.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.stats.clear();
    }

    /// Renders a human-readable GPU kernel profile summary.
    #[must_use]
    pub fn render_report(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("=== Neural Systems CUDA GPU Profiler ===\n");
        let total: f64 = self.stats.values().map(|s| s.total_ms).sum();
        let _ = writeln!(
            out,
            "{:<24} {:>8} {:>10} {:>10} {:>8}",
            "Kernel", "Calls", "Total(ms)", "Avg(us)", "Share%"
        );
        for (name, st) in &self.stats {
            let avg_us = if st.calls > 0 {
                (st.total_ms * 1000.0) / (st.calls as f64)
            } else {
                0.0
            };
            let pct = if total > 0.0 {
                100.0 * st.total_ms / total
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "{:<24} {:>8} {:>10.3} {:>10.1} {:>7.1}%",
                name, st.calls, st.total_ms, avg_us, pct
            );
        }
        let _ = writeln!(out, "Total GPU Kernel Time: {total:.3} ms");
        out
    }
}
