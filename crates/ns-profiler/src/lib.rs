//! Built-in execution profiler for Neural Systems Runtime (`ns-profiler`).
//!
//! Designed for near-zero overhead when disabled (`Profiler::disabled()`) and detailed
//! per-operation, per-layer, bandwidth, and Chrome Trace instrumentation when enabled.

pub mod autotune;
pub use autotune::{AutoTuneCandidate, AutoTuneObjective, AutoTuneProfile};

use std::fmt::Write as _;
use std::time::Instant;

/// Categorized runtime operation kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum OpKind {
    ModelLoad = 0,
    Tokenize = 1,
    Embedding = 2,
    RmsNorm = 3,
    QkvProj = 4,
    Rope = 5,
    KvCacheWrite = 6,
    Attention = 7,
    AttnOutProj = 8,
    FfnGateUp = 9,
    SwiGlu = 10,
    FfnDown = 11,
    LmHead = 12,
    Sampling = 13,
    ResidualAdd = 14,
    Other = 15,
}

impl OpKind {
    pub const COUNT: usize = 16;

    /// Canonical name for reports and trace exports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ModelLoad => "model_load",
            Self::Tokenize => "tokenize",
            Self::Embedding => "embedding",
            Self::RmsNorm => "rmsnorm",
            Self::QkvProj => "qkv_proj",
            Self::Rope => "rope",
            Self::KvCacheWrite => "kv_cache_write",
            Self::Attention => "attention",
            Self::AttnOutProj => "attn_out_proj",
            Self::FfnGateUp => "ffn_gate_up",
            Self::SwiGlu => "swiglu",
            Self::FfnDown => "ffn_down",
            Self::LmHead => "lm_head",
            Self::Sampling => "sampling",
            Self::ResidualAdd => "residual_add",
            Self::Other => "other",
        }
    }

    /// All operation kinds in canonical order.
    #[must_use]
    pub const fn all() -> [Self; Self::COUNT] {
        [
            Self::ModelLoad,
            Self::Tokenize,
            Self::Embedding,
            Self::RmsNorm,
            Self::QkvProj,
            Self::Rope,
            Self::KvCacheWrite,
            Self::Attention,
            Self::AttnOutProj,
            Self::FfnGateUp,
            Self::SwiGlu,
            Self::FfnDown,
            Self::LmHead,
            Self::Sampling,
            Self::ResidualAdd,
            Self::Other,
        ]
    }
}

/// Aggregated statistics for a single operation category.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpStats {
    pub calls: u64,
    pub total_ns: u64,
    pub bytes_processed: u64,
}

impl OpStats {
    /// Total elapsed milliseconds.
    #[must_use]
    pub fn total_ms(self) -> f64 {
        (self.total_ns as f64) / 1_000_000.0
    }

    /// Effective memory bandwidth in GB/s (base-10^9 bytes/sec), if bytes were recorded.
    #[must_use]
    pub fn bandwidth_gb_s(self) -> f64 {
        if self.total_ns == 0 || self.bytes_processed == 0 {
            return 0.0;
        }
        (self.bytes_processed as f64) / (self.total_ns as f64)
    }
}

/// Single Chrome Trace duration event.
#[derive(Debug, Clone)]
pub struct TraceEvent {
    pub name: &'static str,
    pub category: &'static str,
    pub start_us: f64,
    pub dur_us: f64,
    pub layer: Option<usize>,
}

/// Runtime profiler collecting per-operation, per-layer, and optional timeline trace data.
#[derive(Debug, Clone)]
pub struct Profiler {
    enabled: bool,
    record_trace: bool,
    origin: Instant,
    ops: [OpStats; OpKind::COUNT],
    layer_ns: Vec<u64>,
    events: Vec<TraceEvent>,
}

impl Profiler {
    /// Creates a disabled profiler (branches away with negligible cost).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            record_trace: false,
            origin: Instant::now(),
            ops: [OpStats::default(); OpKind::COUNT],
            layer_ns: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Creates an enabled profiler prepared for `n_layers` Transformer blocks.
    #[must_use]
    pub fn enabled(n_layers: usize, record_trace: bool) -> Self {
        Self {
            enabled: true,
            record_trace,
            origin: Instant::now(),
            ops: [OpStats::default(); OpKind::COUNT],
            layer_ns: vec![0u64; n_layers],
            events: Vec::new(),
        }
    }

    /// Returns whether profiling is active.
    #[must_use]
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Resets accumulated counters without changing enabled state.
    pub fn reset(&mut self) {
        self.origin = Instant::now();
        self.ops = [OpStats::default(); OpKind::COUNT];
        self.layer_ns.fill(0);
        self.events.clear();
    }

    /// Starts timing an operation when enabled.
    #[inline]
    #[must_use]
    pub fn start(&self) -> Option<Instant> {
        if self.enabled {
            Some(Instant::now())
        } else {
            None
        }
    }

    /// Records a completed operation duration and optional bytes moved.
    #[inline]
    pub fn stop(
        &mut self,
        start: Option<Instant>,
        kind: OpKind,
        layer: Option<usize>,
        bytes_processed: u64,
    ) {
        let Some(t0) = start else {
            return;
        };
        let dur = t0.elapsed();
        let ns = dur.as_nanos().min(u64::MAX as u128) as u64;
        let slot = &mut self.ops[kind as usize];
        slot.calls += 1;
        slot.total_ns = slot.total_ns.saturating_add(ns);
        slot.bytes_processed = slot.bytes_processed.saturating_add(bytes_processed);

        if let Some(li) = layer {
            if li >= self.layer_ns.len() {
                self.layer_ns.resize(li + 1, 0);
            }
            self.layer_ns[li] = self.layer_ns[li].saturating_add(ns);
        }

        if self.record_trace {
            let start_us = t0.saturating_duration_since(self.origin).as_secs_f64() * 1_000_000.0;
            let dur_us = (ns as f64) / 1_000.0;
            self.events.push(TraceEvent {
                name: kind.name(),
                category: "ns_runtime",
                start_us,
                dur_us,
                layer,
            });
        }
    }

    /// Returns stats for `kind`.
    #[must_use]
    pub fn op_stats(&self, kind: OpKind) -> OpStats {
        self.ops[kind as usize]
    }

    /// Returns per-layer total nanoseconds.
    #[must_use]
    pub fn layer_timings_ns(&self) -> &[u64] {
        &self.layer_ns
    }

    /// Returns total recorded time across all ops in nanoseconds.
    #[must_use]
    pub fn total_op_ns(&self) -> u64 {
        self.ops.iter().map(|s| s.total_ns).sum()
    }

    /// Formats a clean human-readable breakdown table.
    #[must_use]
    pub fn render_human_report(&self) -> String {
        let total_ns = self.total_op_ns().max(1);
        let mut out = String::new();
        let _ = writeln!(out, "=== NS Profiler Report ===");
        let _ = writeln!(
            out,
            "{:<16} {:>8} {:>11} {:>8} {:>10}",
            "Operation", "Calls", "Time (ms)", "Share", "BW (GB/s)"
        );
        let _ = writeln!(out, "{}", "-".repeat(58));
        for kind in OpKind::all() {
            let s = self.ops[kind as usize];
            if s.calls == 0 {
                continue;
            }
            let pct = (s.total_ns as f64) * 100.0 / (total_ns as f64);
            let _ = writeln!(
                out,
                "{:<16} {:>8} {:>11.3} {:>7.2}% {:>10.2}",
                kind.name(),
                s.calls,
                s.total_ms(),
                pct,
                s.bandwidth_gb_s()
            );
        }
        if !self.layer_ns.is_empty() && self.layer_ns.iter().any(|&v| v > 0) {
            let _ = writeln!(out, "\nLayer timings (ms):");
            for (li, &ns) in self.layer_ns.iter().enumerate() {
                let _ = write!(out, "  L{li:02}: {:>6.2}", (ns as f64) / 1_000_000.0);
                if (li + 1).is_multiple_of(4) {
                    let _ = writeln!(out);
                }
            }
            if !self.layer_ns.len().is_multiple_of(4) {
                let _ = writeln!(out);
            }
        }
        out
    }

    /// Serializes profiling metrics to JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n  \"ops\": [\n");
        let mut first = true;
        for kind in OpKind::all() {
            let s = self.ops[kind as usize];
            if s.calls == 0 {
                continue;
            }
            if !first {
                out.push_str(",\n");
            }
            first = false;
            let _ = write!(
                out,
                "    {{\"name\": \"{}\", \"calls\": {}, \"total_ms\": {:.4}, \"bytes\": {}, \"bandwidth_gb_s\": {:.3}}}",
                kind.name(),
                s.calls,
                s.total_ms(),
                s.bytes_processed,
                s.bandwidth_gb_s()
            );
        }
        out.push_str("\n  ],\n  \"layers_ms\": [");
        for (i, &ns) in self.layer_ns.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{:.4}", (ns as f64) / 1_000_000.0);
        }
        out.push_str("]\n}\n");
        out
    }

    /// Serializes per-op metrics to CSV.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out = String::from("operation,calls,total_ms,bytes_processed,bandwidth_gb_s\n");
        for kind in OpKind::all() {
            let s = self.ops[kind as usize];
            if s.calls == 0 {
                continue;
            }
            let _ = writeln!(
                out,
                "{},{},{:.4},{},{:.3}",
                kind.name(),
                s.calls,
                s.total_ms(),
                s.bytes_processed,
                s.bandwidth_gb_s()
            );
        }
        out
    }

    /// Exports captured events in Chrome Trace Event JSON format (`chrome://tracing` / Perfetto).
    #[must_use]
    pub fn to_chrome_trace_json(&self) -> String {
        let mut out = String::from("{\"traceEvents\":[\n");
        for (i, ev) in self.events.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            let layer_str = match ev.layer {
                Some(l) => format!(",\"args\":{{\"layer\":{l}}}"),
                None => String::new(),
            };
            let _ = write!(
                out,
                "  {{\"name\":\"{}\",\"cat\":\"{}\",\"ph\":\"X\",\"ts\":{:.2},\"dur\":{:.2},\"pid\":1,\"tid\":1{}}}",
                ev.name, ev.category, ev.start_us, ev.dur_us, layer_str
            );
        }
        out.push_str("\n]}\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiler_records_and_exports() {
        let mut p = Profiler::enabled(2, true);
        let t = p.start();
        std::thread::sleep(std::time::Duration::from_millis(1));
        p.stop(t, OpKind::QkvProj, Some(0), 1_000_000);
        assert_eq!(p.op_stats(OpKind::QkvProj).calls, 1);
        assert!(p.render_human_report().contains("qkv_proj"));
        assert!(p.to_json().contains("\"qkv_proj\""));
        assert!(p.to_csv().contains("qkv_proj,1,"));
        assert!(p.to_chrome_trace_json().contains("\"traceEvents\""));
    }
}
