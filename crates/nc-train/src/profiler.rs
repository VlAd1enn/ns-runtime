//! Training Profiler v2 & Structured RFC-8259 JSONL/CSV Metrics Logger (`nc-train::profiler`).

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Actual CUDA graph dispatch observations (not merely the requested setting).
/// Counters are process-local and include warm-up unless a snapshot delta is used.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaGraphExecutionStats {
    pub capture_attempts: u64,
    pub capture_successes: u64,
    pub capture_failures: u64,
    pub replayed_microbatches: u64,
    pub eager_microbatches: u64,
}

impl CudaGraphExecutionStats {
    #[must_use]
    pub fn since(self, before: Self) -> Self {
        Self {
            capture_attempts: self
                .capture_attempts
                .saturating_sub(before.capture_attempts),
            capture_successes: self
                .capture_successes
                .saturating_sub(before.capture_successes),
            capture_failures: self
                .capture_failures
                .saturating_sub(before.capture_failures),
            replayed_microbatches: self
                .replayed_microbatches
                .saturating_sub(before.replayed_microbatches),
            eager_microbatches: self
                .eager_microbatches
                .saturating_sub(before.eager_microbatches),
        }
    }
}

/// Detailed validation diagnostics report (Spec §4.5 — zero silent batch dropping!).
#[derive(Debug, Clone, Default)]
pub struct EvalReport {
    pub val_loss: f64,
    pub perplexity: f64,
    pub expected_batches: usize,
    pub processed_batches: usize,
    pub split_sub_batches: usize,
    pub skipped_zero_sup_batches: usize,
    pub total_samples: usize,
    pub all_tokens: usize,
    pub non_pad_tokens: usize,
    pub supervised_tokens: usize,
    pub eval_ms: f64,
}

/// Detailed timing, throughput, numerical, and memory record for a single training step.
#[derive(Debug, Clone, Default)]
pub struct StepReport {
    pub epoch: u64,
    /// Monotonic successful optimizer step count (backward-compatible primary step field).
    pub step: u64,
    /// Monotonic attempted step counter (increments even on overflow skips).
    pub attempted_step: u64,
    /// Cumulative skipped optimizer steps due to non-finite gradients.
    pub skipped_steps_total: u64,
    pub loss: f64,
    pub val_loss: Option<f64>,
    pub grad_norm: f32,
    pub lr: f64,
    pub loss_scale: f32,
    pub skipped_overflow: bool,
    pub samples: usize,
    pub all_tokens: usize,
    pub non_pad_tokens: usize,
    pub supervised_tokens: usize,
    pub data_ms: f64,
    pub h2d_ms: f64,
    pub fwd_ms: f64,
    pub bwd_ms: f64,
    pub opt_ms: f64,
    pub step_ms: f64,
    pub vram_alloc_mb: f64,
    pub vram_peak_mb: f64,
}

impl StepReport {
    #[must_use]
    pub fn all_tok_per_sec(&self) -> f64 {
        if self.step_ms > 0.0 {
            (self.all_tokens as f64) / (self.step_ms / 1000.0)
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn non_pad_tok_per_sec(&self) -> f64 {
        if self.step_ms > 0.0 {
            (self.non_pad_tokens as f64) / (self.step_ms / 1000.0)
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn sup_tok_per_sec(&self) -> f64 {
        if self.step_ms > 0.0 {
            (self.supervised_tokens as f64) / (self.step_ms / 1000.0)
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn bottleneck(&self) -> &'static str {
        let max_t = self
            .data_ms
            .max(self.h2d_ms)
            .max(self.fwd_ms)
            .max(self.bwd_ms)
            .max(self.opt_ms);
        if max_t <= 0.0 {
            "unknown"
        } else if (self.bwd_ms - max_t).abs() < 1e-9 {
            "backward_compute"
        } else if (self.fwd_ms - max_t).abs() < 1e-9 {
            "forward_compute"
        } else if (self.opt_ms - max_t).abs() < 1e-9 {
            "optimizer_bandwidth"
        } else if (self.h2d_ms - max_t).abs() < 1e-9 {
            "h2d_transfer"
        } else {
            "data_pipeline"
        }
    }
}

/// Formats `f64` strictly per RFC-8259 JSON (`null` for `NaN`/`±Inf`, finite fixed precision otherwise).
#[must_use]
pub fn json_f64(v: f64, decimals: usize) -> String {
    if v.is_finite() {
        format!("{v:.decimals$}")
    } else {
        "null".into()
    }
}

/// Formats `f32` strictly per RFC-8259 JSON (`null` for `NaN`/`±Inf`).
#[must_use]
pub fn json_f32(v: f32, decimals: usize) -> String {
    json_f64(f64::from(v), decimals)
}

/// Formats `f64` for CSV (`""` for non-finite values so CSV parsers remain clean).
#[must_use]
fn csv_f64(v: f64, decimals: usize) -> String {
    if v.is_finite() {
        format!("{v:.decimals$}")
    } else {
        String::new()
    }
}

/// Writes structured per-step metrics simultaneously to RFC-8259 `metrics.jsonl` and `metrics.csv`.
#[derive(Debug)]
pub struct MetricsLogger {
    jsonl: BufWriter<File>,
    csv: BufWriter<File>,
}

impl MetricsLogger {
    pub fn create<P: AsRef<Path>>(out_dir: P) -> Result<Self, std::io::Error> {
        let dir = out_dir.as_ref();
        fs::create_dir_all(dir)?;
        let jsonl_path = dir.join("metrics.jsonl");
        let csv_path = dir.join("metrics.csv");
        let csv_exists = csv_path.exists() && fs::metadata(&csv_path).map_or(0, |m| m.len()) > 0;

        let jsonl = BufWriter::new(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(jsonl_path)?,
        );
        let mut csv = BufWriter::new(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(csv_path)?,
        );
        if !csv_exists {
            writeln!(
                csv,
                "epoch,step,attempted_step,loss,val_loss,grad_norm,lr,loss_scale,skipped,samples,all_tokens,non_pad_tokens,sup_tokens,data_ms,h2d_ms,fwd_ms,bwd_ms,opt_ms,step_ms,all_tok_s,sup_tok_s,vram_alloc_mb,vram_peak_mb,bottleneck"
            )?;
            csv.flush()?;
        }
        Ok(Self { jsonl, csv })
    }

    pub fn log(&mut self, r: &StepReport) -> Result<(), std::io::Error> {
        let val_json = match r.val_loss {
            Some(v) => json_f64(v, 6),
            None => "null".into(),
        };
        let val_csv = match r.val_loss {
            Some(v) => csv_f64(v, 6),
            None => String::new(),
        };
        writeln!(
            self.jsonl,
            "{{\"epoch\":{},\"step\":{},\"attempted_step\":{},\"loss\":{},\"val_loss\":{},\"grad_norm\":{},\"lr\":{},\"loss_scale\":{},\"skipped\":{},\"samples\":{},\"all_tokens\":{},\"non_pad_tokens\":{},\"sup_tokens\":{},\"data_ms\":{},\"h2d_ms\":{},\"fwd_ms\":{},\"bwd_ms\":{},\"opt_ms\":{},\"step_ms\":{},\"all_tok_s\":{},\"sup_tok_s\":{},\"vram_alloc_mb\":{},\"vram_peak_mb\":{},\"bottleneck\":\"{}\"}}",
            r.epoch,
            r.step,
            r.attempted_step,
            json_f64(r.loss, 6),
            val_json,
            json_f32(r.grad_norm, 5),
            json_f64(r.lr, 8),
            json_f32(r.loss_scale, 1),
            r.skipped_overflow,
            r.samples,
            r.all_tokens,
            r.non_pad_tokens,
            r.supervised_tokens,
            json_f64(r.data_ms, 3),
            json_f64(r.h2d_ms, 3),
            json_f64(r.fwd_ms, 3),
            json_f64(r.bwd_ms, 3),
            json_f64(r.opt_ms, 3),
            json_f64(r.step_ms, 3),
            json_f64(r.all_tok_per_sec(), 2),
            json_f64(r.sup_tok_per_sec(), 2),
            json_f64(r.vram_alloc_mb, 2),
            json_f64(r.vram_peak_mb, 2),
            r.bottleneck(),
        )?;
        writeln!(
            self.csv,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            r.epoch,
            r.step,
            r.attempted_step,
            csv_f64(r.loss, 6),
            val_csv,
            csv_f64(f64::from(r.grad_norm), 5),
            csv_f64(r.lr, 8),
            csv_f64(f64::from(r.loss_scale), 1),
            r.skipped_overflow,
            r.samples,
            r.all_tokens,
            r.non_pad_tokens,
            r.supervised_tokens,
            csv_f64(r.data_ms, 3),
            csv_f64(r.h2d_ms, 3),
            csv_f64(r.fwd_ms, 3),
            csv_f64(r.bwd_ms, 3),
            csv_f64(r.opt_ms, 3),
            csv_f64(r.step_ms, 3),
            csv_f64(r.all_tok_per_sec(), 2),
            csv_f64(r.sup_tok_per_sec(), 2),
            csv_f64(r.vram_alloc_mb, 2),
            csv_f64(r.vram_peak_mb, 2),
            r.bottleneck(),
        )?;
        self.jsonl.flush()?;
        self.csv.flush()?;
        Ok(())
    }
}
