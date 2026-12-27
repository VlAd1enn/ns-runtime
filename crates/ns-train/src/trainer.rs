//! Unified high-level [`Trainer`] orchestrator (`ns-train::trainer`) supporting CPU & CUDA,
//! CPT & SFT datasets, exact accumulation-window handling (`chunks(ga)`), ratio-based throughput
//! accounting, decomposed timing, validation baseline preservation, strict checkpointing, and graceful stop.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ns_checkpoint::{TrainingCheckpoint, prune_step_checkpoints};
use ns_data::{
    BinaryTokenDataset, DataLoaderCursor, SftJsonlDataset, TokenBatch, token_batches_fingerprint,
};
#[cfg(any(feature = "cuda", test))]
use ns_graph::estimate_transformer_training_vram_v3;
use ns_memory::{AllocationPlan, MemoryBudget, MemoryPlanner, TransformerMemorySpec};
use ns_nn::CausalLanguageModel;

use crate::config::{RestoreMode, TrainBackend, TrainError, TrainingConfig};
use crate::cpu_trainer::CpuTransformerTrainer;
#[cfg(feature = "cuda")]
use crate::cuda_trainer::CudaTransformerTrainer;
use crate::profiler::{CudaGraphExecutionStats, EvalReport, MetricsLogger, StepReport};

/// Strict resume may not translate optimizer state between different update algorithms.
/// Weights-only restore intentionally ignores this metadata and initializes fresh moments.
pub(crate) fn validate_optimizer_identity(
    optimizer_type: &str,
    expects_8bit: bool,
) -> Result<(), TrainError> {
    let expected = if expects_8bit { "adamw8" } else { "adamw" };
    if optimizer_type != expected {
        return Err(TrainError::Config(format!(
            "strict restore optimizer mismatch: expected {expected}, checkpoint has {optimizer_type:?}; use weights-only restore to start a new optimizer"
        )));
    }
    Ok(())
}

/// CPU AdamW/AdamW8 allocate moments on their first update. NSK1 represents this
/// pristine state with no parameter records, including after skipped attempts.
/// A partially populated or post-update checkpoint must still be rejected.
pub(crate) fn has_lazy_initial_moments(ckpt: &TrainingCheckpoint) -> bool {
    ckpt.optimizer_state.params.is_empty()
        && ckpt.optimizer_state.global_step == 0
        && ckpt.progress.global_step == 0
        && ckpt.progress.successful_optimizer_steps == 0
        && ckpt.progress.scheduler_step == 0
}

/// Reject exhausted persisted counters and ensure the next accumulation window can
/// update telemetry without wrapping. This is separate from loss values (NaN is
/// the intentional initial last-train-loss sentinel).
pub(crate) fn validate_progress_headroom(
    progress: &ns_checkpoint::TrainingProgress,
    non_pad: usize,
    supervised: usize,
) -> Result<(), TrainError> {
    let count = |n: usize| {
        u64::try_from(n).map_err(|_| TrainError::Config("training token count overflow".into()))
    };
    if [
        progress.epoch,
        progress.global_step,
        progress.attempted_steps,
        progress.successful_optimizer_steps,
        progress.skipped_steps,
        progress.scheduler_step,
        progress.tokens_seen,
        progress.supervised_tokens_seen,
    ]
    .contains(&u64::MAX)
        || progress.tokens_seen.checked_add(count(non_pad)?).is_none()
        || progress
            .supervised_tokens_seen
            .checked_add(count(supervised)?)
            .is_none()
        || !progress.current_lr.is_finite()
        || progress.current_lr < 0.0
    {
        return Err(TrainError::Config(
            "invalid or exhausted training progress".into(),
        ));
    }
    Ok(())
}

/// Active execution backend inside [`Trainer`].
#[derive(Debug)]
pub enum TrainerEngine {
    Cpu(Box<CpuTransformerTrainer>),
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaTransformerTrainer>),
}

/// Complete, mathematically rigorous training run summary (Spec §4.2).
/// All throughput metrics are computed strictly as `sum(tokens) / sum(seconds)` — never arithmetic means of rates.
#[derive(Debug, Clone)]
pub struct TrainingSummary {
    pub backend_used: String,
    pub total_steps: u64,
    pub attempted_steps: u64,
    pub skipped_steps: u64,
    pub epochs_completed: u64,
    pub samples_seen: u64,
    pub all_tokens_seen: u64,
    pub tokens_seen: u64,
    pub supervised_tokens_seen: u64,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub initial_val_loss: Option<f64>,
    pub best_val_loss: f64,
    pub best_trained_val_loss: f64,
    /// Compute-only ratio: `sum(all_tokens) / sum(compute_step_secs)`.
    pub avg_all_tok_s: f64,
    /// Compute-only ratio: `sum(non_pad_tokens) / sum(compute_step_secs)`.
    pub compute_non_pad_tok_s: f64,
    /// Compute-only ratio: `sum(supervised_tokens) / sum(compute_step_secs)`.
    pub avg_sup_tok_s: f64,
    /// Steady-state compute ratio (excluding step 1 JIT/warmup).
    pub steady_state_all_tok_s: f64,
    /// End-to-end wall-clock ratio: `sum(all_tokens) / elapsed_secs` (includes data, eval, ckpt, log).
    pub e2e_all_tok_s: f64,
    /// End-to-end wall-clock ratio: `sum(supervised_tokens) / elapsed_secs`.
    pub e2e_sup_tok_s: f64,
    pub opt_updates_per_sec: f64,
    pub samples_per_sec: f64,
    pub peak_vram_mb: f64,
    pub elapsed_secs: f64,
    // Decomposed wall-clock timing breakdown (seconds)
    pub compute_secs: f64,
    pub data_secs: f64,
    pub h2d_secs: f64,
    pub fwd_secs: f64,
    pub bwd_secs: f64,
    pub opt_secs: f64,
    pub eval_secs: f64,
    pub ckpt_secs: f64,
    pub log_secs: f64,
    pub last_checkpoint: Option<PathBuf>,
    pub best_checkpoint: Option<PathBuf>,
    pub best_trained_checkpoint: Option<PathBuf>,
}

/// Unified high-level Neural Systems ML Trainer.
#[derive(Debug)]
pub struct Trainer {
    pub engine: TrainerEngine,
    pub cfg: TrainingConfig,
    pub stop_flag: Arc<AtomicBool>,
    schedule_horizon: u64,
    exact_data: Option<ExactDataBinding>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactDataKind {
    Sft,
    Cpt,
}

impl ExactDataKind {
    fn domain(self) -> &'static str {
        match self {
            Self::Sft => "ns-exact-sft-cpu-v1",
            Self::Cpt => "ns-exact-cpt-cpu-v1",
        }
    }
}

#[derive(Debug)]
struct ExactDataBinding {
    kind: ExactDataKind,
    contract: String,
    train_digest: [u8; 32],
    dataset_fingerprint: u64,
    batches_per_epoch: usize,
    validation_batches: usize,
    validation_batch_digest: [u8; 32],
}

impl Trainer {
    /// Computes an NS Memory v3 [`AllocationPlan`] for `mcfg` and `cfg`.
    #[must_use]
    pub fn plan_memory(
        mcfg: &ns_core::ModelConfig,
        cfg: &TrainingConfig,
        allow_auto_opt_8bit: bool,
    ) -> AllocationPlan {
        let spec = TransformerMemorySpec {
            vocab_size: mcfg.vocab_size,
            d_model: mcfg.d_model,
            n_layers: mcfg.n_layers,
            n_heads: mcfg.n_heads,
            n_kv_heads: mcfg.n_kv_heads,
            head_dim: mcfg.head_dim(),
            d_ff: mcfg.d_ff,
            tie_embeddings: mcfg.tie_embeddings,
        };
        let native_half = cfg.precision != ns_amp::Precision::Fp32;
        let tiled = matches!(
            cfg.attention_backend,
            crate::config::AttentionBackend::Auto | crate::config::AttentionBackend::TiledSram
        );
        let (ckpt_every, ckpt_n) = match cfg.grad_checkpointing {
            ns_graph::GradientCheckpointing::Disabled => (false, 0),
            ns_graph::GradientCheckpointing::EveryBlock => (true, 1),
            ns_graph::GradientCheckpointing::EveryNBlocks(n) => (false, n),
        };
        let budget = MemoryBudget {
            vram_budget_bytes: cfg.vram_budget_bytes,
            ram_budget_bytes: cfg.ram_budget_bytes,
            reserve_vram_bytes: 512 * 1024 * 1024,
            strict_enforcement: true,
        };
        MemoryPlanner::plan_training(
            &spec,
            native_half,
            tiled,
            cfg.optimizer_8bit,
            allow_auto_opt_8bit,
            cfg.micro_batch_size,
            cfg.grad_accum_steps,
            cfg.seq_len,
            ckpt_every,
            ckpt_n,
            cfg.ce_chunk_size,
            budget,
        )
    }

    /// Validate both estimators before constructing any CUDA trainer buffers. With no
    /// explicit budget, preserve the historical 8-GiB diagnostic, not an implicit hard cap.
    #[cfg(any(feature = "cuda", test))]
    fn preflight_cuda_training(
        mcfg: &ns_core::ModelConfig,
        cfg: &mut TrainingConfig,
    ) -> Result<(), TrainError> {
        let effective = cfg
            .micro_batch_size
            .checked_mul(cfg.grad_accum_steps)
            .ok_or_else(|| TrainError::Config("effective batch size overflows usize".into()))?;
        let adapt = cfg.auto_memory_plan && cfg.vram_budget_bytes.is_some();
        let plan = Self::plan_memory(mcfg, cfg, adapt);
        if !plan.fits_budget || (!adapt && !plan.adjustments.is_empty()) {
            return Err(TrainError::Config(format!(
                "CUDA training refused before device allocation: requested configuration does not fit the VRAM budget ({} bytes); planner estimate {} bytes, adjustments: {:?}",
                plan.budget_bytes, plan.estimated_vram_bytes, plan.adjustments
            )));
        }
        if plan.micro_batch_size.checked_mul(plan.grad_accum_steps) != Some(effective) {
            return Err(TrainError::Config(
                "CUDA memory plan changed the effective batch size".into(),
            ));
        }
        let ckpt = if plan.adjustments.is_empty() {
            cfg.grad_checkpointing
        } else if plan.grad_ckpt_every_block {
            ns_graph::GradientCheckpointing::EveryBlock
        } else if plan.grad_ckpt_every_n > 1 {
            ns_graph::GradientCheckpointing::EveryNBlocks(plan.grad_ckpt_every_n)
        } else {
            ns_graph::GradientCheckpointing::Disabled
        };
        let budget = cfg.vram_budget_bytes.unwrap_or(8 * 1024 * 1024 * 1024);
        let est = estimate_transformer_training_vram_v3(
            mcfg,
            cfg.precision,
            plan.micro_batch_size,
            cfg.seq_len,
            ckpt,
            cfg.ce_chunk_size,
            plan.optimizer_8bit,
            budget,
        );
        if !est.fits_budget {
            let msg = format!(
                "training estimate {} bytes exceeds VRAM budget {} bytes ({})",
                est.total_estimated_bytes, budget, est.recommendation
            );
            if cfg.vram_budget_bytes.is_some() {
                return Err(TrainError::Config(format!(
                    "CUDA training refused before device allocation: {msg}"
                )));
            }
            eprintln!("[ns-train] advisory: {msg}");
        }
        for adj in &plan.adjustments {
            eprintln!("[ns-memory-v3] {adj}");
        }
        cfg.micro_batch_size = plan.micro_batch_size;
        cfg.grad_accum_steps = plan.grad_accum_steps;
        cfg.optimizer_8bit = plan.optimizer_8bit;
        cfg.grad_checkpointing = ckpt;
        Ok(())
    }

    /// Resolve the actual backend and enforce constraints that do not require
    /// loading the model, training data or checkpoint. Call this first when
    /// preparing a full-transformer run. This is not a host-memory estimator
    /// or an OS-level memory limit, and does not replace full config validation
    /// once the actual model metadata is available.
    pub fn preflight_configuration(cfg: &TrainingConfig) -> Result<TrainBackend, TrainError> {
        cfg.require_supported_host_admission()?;
        if cfg.exact_resume && cfg.backend == TrainBackend::Auto {
            return Err(TrainError::Config(
                "exact_resume requires explicit CPU backend".into(),
            ));
        }
        let backend = match cfg.backend {
            TrainBackend::Cpu => TrainBackend::Cpu,
            TrainBackend::Cuda => TrainBackend::Cuda,
            TrainBackend::Auto => {
                #[cfg(feature = "cuda")]
                {
                    if !ns_cuda::discover_cuda_devices()
                        .unwrap_or_default()
                        .is_empty()
                    {
                        TrainBackend::Cuda
                    } else {
                        TrainBackend::Cpu
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    TrainBackend::Cpu
                }
            }
        };
        cfg.require_supported_backend(backend)?;
        #[cfg(not(feature = "cuda"))]
        if backend == TrainBackend::Cuda {
            return Err(TrainError::Config(
                "CUDA backend requested but ns-train was compiled without feature 'cuda'".into(),
            ));
        }
        Ok(backend)
    }

    /// Constructs a [`Trainer`] from a [`CausalLanguageModel`] and [`TrainingConfig`],
    /// validating all hyperparameters upfront, optionally applying NS Memory v3 auto-planning,
    /// and resolving `TrainBackend::Auto`.
    pub fn new(
        model: CausalLanguageModel,
        cfg: TrainingConfig,
        total_steps: u64,
    ) -> Result<Self, TrainError> {
        cfg.validate()?;
        if cfg.exact_resume && cfg.max_steps != Some(total_steps) {
            return Err(TrainError::Config(
                "exact-resume scheduler horizon must equal explicit max_steps".into(),
            ));
        }
        let use_cuda = Self::preflight_configuration(&cfg)? == TrainBackend::Cuda;
        #[cfg(feature = "cuda")]
        let mut cfg = cfg;
        let engine = if use_cuda {
            #[cfg(feature = "cuda")]
            {
                Self::preflight_cuda_training(&model.config, &mut cfg)?;
                TrainerEngine::Cuda(Box::new(CudaTransformerTrainer::from_model(
                    &model,
                    cfg.clone(),
                    total_steps,
                )?))
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(TrainError::Config(
                    "CUDA backend requested but ns-train was compiled without feature 'cuda'"
                        .into(),
                ));
            }
        } else {
            TrainerEngine::Cpu(Box::new(CpuTransformerTrainer::new(
                model,
                cfg.clone(),
                total_steps,
            )?))
        };

        Ok(Self {
            engine,
            cfg,
            stop_flag: Arc::new(AtomicBool::new(false)),
            schedule_horizon: total_steps,
            exact_data: None,
        })
    }

    /// Bind the actual loaded SFT data and resolved training configuration
    /// before the first update or strict checkpoint restore. Exact mode
    /// currently covers the native deterministic CPU FP32 AdamW path only.
    pub fn bind_exact_sft_resume(
        &mut self,
        train: &SftJsonlDataset,
        val_digest: Option<&str>,
        val_batches: &[TokenBatch],
    ) -> Result<(), TrainError> {
        let batches_per_epoch = train.len().div_ceil(self.cfg.micro_batch_size.max(1));
        self.bind_exact_data_resume(
            ExactDataKind::Sft,
            train.content_fingerprint(),
            batches_per_epoch,
            val_digest,
            val_batches,
        )
    }

    /// Validate the bounded, immutable CPT snapshot before collation, then
    /// return the exact number of complete batches for this epoch or validation.
    /// These are data-buffer admission bounds, not a whole-model RAM estimate.
    pub fn exact_cpt_batches(
        cfg: &TrainingConfig,
        dataset: &BinaryTokenDataset,
        validation: bool,
    ) -> Result<usize, TrainError> {
        const BUFFER_CAP: usize = 128 * 1024 * 1024;
        if dataset.content_fingerprint().is_none()
            || dataset.seq_len() != cfg.seq_len
            || dataset.vocab_size() != cfg.model_config.vocab_size
            || cfg.micro_batch_size == 0
            || cfg.grad_accum_steps == 0
        {
            return Err(TrainError::Config(
                "exact CPT requires an immutable snapshot with matching sequence length and vocabulary".into(),
            ));
        }
        // The deterministic shuffle retains an index for each complete chunk;
        // refuse oversized index arrays before the iterator allocates them.
        if dataset.num_chunks() > BUFFER_CAP / std::mem::size_of::<usize>() {
            return Err(TrainError::Config(
                "exact CPT shuffled index exceeds 128 MiB".into(),
            ));
        }
        let full = dataset.num_chunks() / cfg.micro_batch_size;
        let batches = if validation && cfg.eval_max_batches > 0 {
            full.min(cfg.eval_max_batches)
        } else {
            full
        };
        if batches == 0 {
            return Err(TrainError::Config(
                "exact CPT requires at least one complete microbatch".into(),
            ));
        }
        let retained = if validation {
            batches
        } else {
            batches.min(cfg.grad_accum_steps)
        };
        let bytes = retained
            .checked_mul(cfg.micro_batch_size)
            .and_then(|n| n.checked_mul(cfg.seq_len))
            .and_then(|n| n.checked_mul(std::mem::size_of::<u32>() + std::mem::size_of::<i32>()));
        if bytes.is_none_or(|n| n > BUFFER_CAP) {
            return Err(TrainError::Config(
                "exact CPT retained token batch payload exceeds 128 MiB".into(),
            ));
        }
        Ok(batches)
    }

    /// Bind an immutable CPT token snapshot with the same scheduler/cursor
    /// contract as exact SFT, but in a distinct format domain. Legacy mmap
    /// datasets are not accepted as exact. Validation batches must actually
    /// match the bound immutable validation dataset and configured collation.
    pub fn bind_exact_cpt_resume(
        &mut self,
        train: &BinaryTokenDataset,
        val: Option<&BinaryTokenDataset>,
        val_batches: &[TokenBatch],
    ) -> Result<(), TrainError> {
        let batches_per_epoch = Self::exact_cpt_batches(&self.cfg, train, false)?;
        let train_digest = train
            .content_fingerprint()
            .ok_or_else(|| TrainError::Config("exact CPT requires an immutable snapshot".into()))?;
        let val_digest = if let Some(val) = val {
            let count = Self::exact_cpt_batches(&self.cfg, val, true)?;
            let expected = val.iter_epoch_batches(
                self.cfg.micro_batch_size,
                DataLoaderCursor {
                    epoch: 0,
                    batch_idx: 0,
                    seed: self.cfg.seed,
                },
                Some(count),
            );
            if expected.len() != val_batches.len()
                || !expected
                    .zip(val_batches)
                    .all(|(expected, supplied)| &expected == supplied)
            {
                return Err(TrainError::Config(
                    "exact CPT validation batches differ from immutable snapshot".into(),
                ));
            }
            Some(val.content_fingerprint_hex().ok_or_else(|| {
                TrainError::Config("exact CPT requires an immutable validation snapshot".into())
            })?)
        } else {
            None
        };
        self.bind_exact_data_resume(
            ExactDataKind::Cpt,
            train_digest,
            batches_per_epoch,
            val_digest.as_deref(),
            val_batches,
        )
    }

    fn bind_exact_data_resume(
        &mut self,
        kind: ExactDataKind,
        train_digest: [u8; 32],
        batches_per_epoch: usize,
        val_digest: Option<&str>,
        val_batches: &[TokenBatch],
    ) -> Result<(), TrainError> {
        if !self.cfg.exact_resume
            || self.cfg.is_sft != (kind == ExactDataKind::Sft)
            || self.global_step() != 0
            || self.exact_data.is_some()
            || !matches!(&self.engine, TrainerEngine::Cpu(_))
            || self.cfg.model_config.architecture != ns_core::ModelArchitecture::RustAi
            || self.cfg.model_config.sliding_window.is_some()
        {
            return Err(TrainError::Config(
                "exact data binding requires a fresh matching native supported RustAI CPU trainer"
                    .into(),
            ));
        }
        let valid_digest = |digest: &str| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        if self.cfg.val_data_path.is_some() != val_digest.is_some()
            || val_digest.is_some_and(|digest| !valid_digest(digest))
            || val_digest.is_some() == val_batches.is_empty()
        {
            return Err(TrainError::Config(
                "exact-resume validation dataset identity/batches missing or inconsistent".into(),
            ));
        }
        let c = &self.cfg;
        let windows = batches_per_epoch.div_ceil(c.grad_accum_steps);
        let possible_updates = (windows as u64)
            .checked_mul(c.epochs)
            .ok_or_else(|| TrainError::Config("exact-resume epoch window count overflow".into()))?;
        if windows == 0 || self.schedule_horizon > possible_updates {
            return Err(TrainError::Config(
                "exact-resume max_steps exceeds available dataset optimizer windows".into(),
            ));
        }
        let hex = b"0123456789abcdef";
        let digest_hex: String = train_digest
            .iter()
            .flat_map(|&b| {
                [
                    hex[(b >> 4) as usize] as char,
                    hex[(b & 15) as usize] as char,
                ]
            })
            .collect();
        let dataset_fingerprint = u64::from_le_bytes(train_digest[..8].try_into().unwrap());
        if c.dataset_fingerprint != 0 && c.dataset_fingerprint != dataset_fingerprint {
            return Err(TrainError::Config(
                "configured dataset fingerprint conflicts with actual loaded data".into(),
            ));
        }
        // Avoid path names and unstable Debug representations of containers.
        // All numeric hyperparameters are exact IEEE bit representations or
        // integers. The model metadata itself is independently persisted in
        // NSK1. Including its deterministic value also rejects model drift.
        let contract = [
            kind.domain().to_owned(),
            format!("runtime_version={}", env!("CARGO_PKG_VERSION")),
            format!("train_sha256={digest_hex}"),
            format!("val_sha256={}", val_digest.unwrap_or("none")),
            format!("model={:?}", c.model_config),
            format!("backend={:?};precision={};optimizer=adamw", c.backend, c.precision),
            format!("seed={};horizon={};epochs={}", c.seed, self.schedule_horizon, c.epochs),
            format!("micro_batch={};grad_accum={};seq_len={};pad_multiple={}", c.micro_batch_size, c.grad_accum_steps, c.seq_len, c.pad_multiple),
            format!("batches_per_epoch={batches_per_epoch};validation_batches={}", val_batches.len()),
            format!("schedule={};warmup={};lr_max={:016x};lr_min={:016x}", c.lr_schedule, c.warmup_steps, c.max_lr.to_bits(), c.min_lr.to_bits()),
            format!("beta1={:016x};beta2={:016x};eps={:016x};weight_decay={:016x};clip={:08x};dropout={:08x}", c.beta1.to_bits(), c.beta2.to_bits(), c.eps.to_bits(), c.weight_decay.to_bits(), c.grad_clip.to_bits(), c.dropout.to_bits()),
            format!("global_token_norm={};ce_chunk={};grad_ckpt={:?}", c.global_token_norm, c.ce_chunk_size, c.grad_checkpointing),
            format!("attention={:?};tf32={};graphs={};recompute_swiglu={}", c.attention_backend, c.allow_tf32, c.cuda_graphs, c.recompute_swiglu_output),
            format!("eval_every={};eval_max_batches={}", c.eval_every_steps, c.eval_max_batches),
        ].join("\n");
        self.exact_data = Some(ExactDataBinding {
            kind,
            contract,
            train_digest,
            dataset_fingerprint,
            batches_per_epoch,
            validation_batches: val_batches.len(),
            validation_batch_digest: token_batches_fingerprint(val_batches),
        });
        self.apply_exact_data_binding();
        Ok(())
    }

    fn apply_exact_data_binding(&mut self) {
        if let Some(binding) = &self.exact_data {
            self.cfg.dataset_fingerprint = binding.dataset_fingerprint;
            match &mut self.engine {
                TrainerEngine::Cpu(cpu) => {
                    cpu.cfg.dataset_fingerprint = binding.dataset_fingerprint;
                    cpu.progress.dataset_fingerprint = binding.dataset_fingerprint;
                    cpu.progress.resume_contract = Some(binding.contract.clone());
                    cpu.progress.cursor.seed = self.cfg.seed;
                }
                #[cfg(feature = "cuda")]
                TrainerEngine::Cuda(_) => unreachable!("exact data is bound only on CPU"),
            }
        }
    }

    fn validate_exact_resume_progress(&self, ckpt: &TrainingCheckpoint) -> Result<(), TrainError> {
        let binding = self.exact_data.as_ref().ok_or_else(|| {
            TrainError::Config(
                "exact-resume checkpoint requires --exact-resume and matching loaded data contract"
                    .into(),
            )
        })?;
        let p = &ckpt.progress;
        if p.resume_contract.as_deref() != Some(binding.contract.as_str()) {
            return Err(TrainError::Config("exact-resume training/data/scheduler contract mismatch (or legacy checkpoint has no contract)".into()));
        }
        let c = &self.cfg;
        let valid_cursor = p.cursor.epoch <= c.epochs
            && if p.cursor.epoch == c.epochs {
                p.cursor.batch_idx == 0
            } else {
                p.cursor.batch_idx < binding.batches_per_epoch
                    && p.cursor.batch_idx.is_multiple_of(c.grad_accum_steps)
            };
        let windows_per_epoch = binding.batches_per_epoch.div_ceil(c.grad_accum_steps) as u64;
        let consumed_windows = p
            .cursor
            .epoch
            .checked_mul(windows_per_epoch)
            .and_then(|n| n.checked_add((p.cursor.batch_idx / c.grad_accum_steps) as u64));
        let expected_epoch = if p.cursor.batch_idx == 0 && p.cursor.epoch > 0 {
            p.cursor.epoch - 1
        } else {
            p.cursor.epoch
        };
        let consistent = valid_cursor
            && consumed_windows == Some(p.attempted_steps)
            && p.epoch == expected_epoch
            && p.rng_seed == c.seed
            && p.cursor.seed == c.seed
            && p.dataset_fingerprint == binding.dataset_fingerprint
            && p.global_step == p.successful_optimizer_steps
            && p.global_step == p.scheduler_step
            && p.global_step == ckpt.optimizer_state.global_step
            && p.successful_optimizer_steps.checked_add(p.skipped_steps) == Some(p.attempted_steps)
            && p.global_step <= self.schedule_horizon
            && !ckpt.grad_scaler.enabled;
        if !consistent {
            return Err(TrainError::Config(
                "inconsistent exact-resume cursor, seed, optimizer or scheduler progress".into(),
            ));
        }
        if p.attempted_steps > 0 {
            // current_lr records the most recently attempted update. A
            // skipped last attempt could be at the next successful index.
            use ns_scheduler::{AnyScheduler, LrScheduler};
            let scheduler = AnyScheduler::from_name(
                &c.lr_schedule,
                c.max_lr,
                c.min_lr,
                c.warmup_steps,
                self.schedule_horizon,
            );
            let prior = p
                .global_step
                .checked_sub(1)
                .map(|step| scheduler.lr_at(step).to_bits());
            let next_matches = p.skipped_steps > 0
                && scheduler.lr_at(p.global_step).to_bits() == p.current_lr.to_bits();
            if !p.current_lr.is_finite()
                || ckpt.optimizer_state.lr.to_bits() != p.current_lr.to_bits()
                || (prior != Some(p.current_lr.to_bits()) && !next_matches)
            {
                return Err(TrainError::Config(
                    "exact-resume checkpoint learning rate is inconsistent with scheduler".into(),
                ));
            }
        }
        let stop = c.stop_at_step.unwrap_or(self.schedule_horizon);
        if p.global_step >= stop {
            return Err(TrainError::Config(
                "exact-resume target is not beyond checkpoint successful step".into(),
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn backend_label(&self) -> String {
        let opt = if self.cfg.optimizer_8bit {
            "adamw8"
        } else {
            "adamw"
        };
        match &self.engine {
            TrainerEngine::Cpu(_) => format!("CPU (FP32 Autograd, opt={opt})"),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => format!(
                "CUDA ({}, {}, opt={}, attn={}, graphs={}, cuBLAS={})",
                c.gpu_device_name(),
                c.cfg.precision,
                opt,
                c.attention_backend().as_str(),
                c.cfg.cuda_graphs,
                c.has_cublas()
            ),
        }
    }

    /// Actual CUDA graph dispatch observations; None is a CPU execution.
    #[must_use]
    pub fn cuda_graph_execution_stats(&self) -> Option<CudaGraphExecutionStats> {
        match &self.engine {
            TrainerEngine::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => Some(c.graph_execution_stats()),
        }
    }

    /// Logical payload avoided by the explicit CUDA activation policy.
    /// This is distinct from allocator or externally observed VRAM usage.
    #[must_use]
    pub fn swiglu_output_saved_bytes(&self) -> usize {
        match &self.engine {
            TrainerEngine::Cpu(_) => 0,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.swiglu_output_saved_bytes(),
        }
    }

    /// Total unique trainable parameters in O(1) without transferring GPU buffers.
    #[must_use]
    pub fn param_count(&self) -> usize {
        match &self.engine {
            TrainerEngine::Cpu(c) => c.param_count(),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.param_count(),
        }
    }

    /// Current GPU allocator footprint in bytes (0 on CPU backend).
    #[must_use]
    pub fn vram_used_bytes(&self) -> u64 {
        match &self.engine {
            TrainerEngine::Cpu(_) => 0,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.vram_used_bytes(),
        }
    }

    /// Executes a single optimizer step over `microbatches`.
    pub fn train_step(
        &mut self,
        microbatches: &[TokenBatch],
        data_ms: f64,
    ) -> Result<StepReport, TrainError> {
        match &mut self.engine {
            TrainerEngine::Cpu(c) => c.train_step(microbatches, data_ms),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.train_step(microbatches, data_ms),
        }
    }

    /// Runs validation loss evaluation over `batches` returning full diagnostics (Spec §4.5).
    pub fn evaluate_detailed(&mut self, batches: &[TokenBatch]) -> Result<EvalReport, TrainError> {
        match &mut self.engine {
            TrainerEngine::Cpu(c) => c.evaluate_detailed(batches),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.evaluate_detailed(batches),
        }
    }

    /// Runs validation loss evaluation over `batches`.
    pub fn evaluate(&mut self, batches: &[TokenBatch]) -> Result<f64, TrainError> {
        Ok(self.evaluate_detailed(batches)?.val_loss)
    }

    /// Snapshots complete training state into an `NSK1` [`TrainingCheckpoint`].
    pub fn snapshot_checkpoint(&self) -> Result<TrainingCheckpoint, TrainError> {
        match &self.engine {
            TrainerEngine::Cpu(c) => Ok(c.snapshot_checkpoint()),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.snapshot_checkpoint(),
        }
    }

    /// Restores full weights, optimizer states, GradScaler, scheduler, and progress strictly (Spec §4.4).
    pub fn restore_checkpoint(&mut self, ckpt: &TrainingCheckpoint) -> Result<(), TrainError> {
        self.restore_checkpoint_with_mode(ckpt, RestoreMode::Strict)
    }

    /// Restores checkpoint using explicit [`RestoreMode`] (`Strict` or `WeightsOnly`).
    pub fn restore_checkpoint_with_mode(
        &mut self,
        ckpt: &TrainingCheckpoint,
        mode: RestoreMode,
    ) -> Result<(), TrainError> {
        if mode == RestoreMode::Strict
            && (self.cfg.exact_resume || ckpt.progress.resume_contract.is_some())
        {
            self.validate_exact_resume_progress(ckpt)?;
        }
        if self.cfg.exact_resume && self.exact_data.is_none() {
            return Err(TrainError::Config(
                "bind exact training data before restoring weights".into(),
            ));
        }
        match &mut self.engine {
            TrainerEngine::Cpu(c) => c.restore_checkpoint_with_mode(ckpt, mode),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.restore_checkpoint_with_mode(ckpt, mode),
        }?;
        if mode == RestoreMode::WeightsOnly && self.cfg.exact_resume {
            self.apply_exact_data_binding();
        }
        Ok(())
    }

    pub fn set_epoch_and_cursor(&mut self, epoch: u64, cursor: DataLoaderCursor) {
        match &mut self.engine {
            TrainerEngine::Cpu(c) => {
                c.progress.epoch = epoch;
                c.progress.cursor = cursor;
            }
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => {
                c.progress.epoch = epoch;
                c.progress.cursor = cursor;
            }
        }
    }

    pub fn set_best_val_loss(&mut self, val_loss: f64) {
        match &mut self.engine {
            TrainerEngine::Cpu(c) => c.progress.best_val_loss = val_loss,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.progress.best_val_loss = val_loss,
        }
    }

    #[must_use]
    pub fn global_step(&self) -> u64 {
        match &self.engine {
            TrainerEngine::Cpu(c) => c.progress.global_step,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.progress.global_step,
        }
    }

    #[must_use]
    pub fn progress_cursor(&self) -> DataLoaderCursor {
        match &self.engine {
            TrainerEngine::Cpu(c) => c.progress.cursor,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.progress.cursor,
        }
    }

    /// Runs a full CPT or SFT training loop over pre-built epoch batch generators with:
    /// - Complete `chunks(ga)` processing (zero dropped dialogs or trailing accumulation windows!)
    /// - True ratio-based throughput (`sum(tokens) / sum(seconds)`) + full timing breakdown
    /// - Baseline validation candidate preservation (never overwrites `best.nsk` with worse loss!)
    /// - Atomic per-epoch, best, best_trained, step, and final checkpoint saving.
    pub fn fit_datasets(
        &mut self,
        cpt_train: Option<&BinaryTokenDataset>,
        sft_train: Option<&SftJsonlDataset>,
        val_batches: &[TokenBatch],
        verbose: bool,
    ) -> Result<TrainingSummary, TrainError> {
        let out_dir = self.cfg.output_dir.clone();
        if self.cfg.exact_resume {
            let binding = self.exact_data.as_ref().ok_or_else(|| {
                TrainError::Config("bind exact training data before fitting".into())
            })?;
            let matched = match (binding.kind, cpt_train, sft_train) {
                (ExactDataKind::Sft, None, Some(ds)) => {
                    self.cfg.is_sft && ds.content_fingerprint() == binding.train_digest
                }
                (ExactDataKind::Cpt, Some(ds), None) => {
                    !self.cfg.is_sft
                        && ds.content_fingerprint() == Some(binding.train_digest)
                        && Self::exact_cpt_batches(&self.cfg, ds, false)?
                            == binding.batches_per_epoch
                }
                _ => false,
            };
            if !matched
                || val_batches.len() != binding.validation_batches
                || token_batches_fingerprint(val_batches) != binding.validation_batch_digest
            {
                return Err(TrainError::Config(
                    "fit dataset differs from bound exact-resume data".into(),
                ));
            }
            // Exact CLI invocations never append to or replace an existing
            // run, including the directory containing the source checkpoint.
            if let Some(parent) = out_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            fs::create_dir(&out_dir).map_err(|e| {
                TrainError::Config(format!(
                    "exact-resume requires a fresh output directory (create failed: {e})"
                ))
            })?;
        } else {
            fs::create_dir_all(&out_dir)?;
        }
        let ckpt_dir = out_dir.join("checkpoints");
        fs::create_dir_all(&ckpt_dir)?;
        let mut logger = MetricsLogger::create(&out_dir)?;

        let t_total = Instant::now();
        let mut initial_loss = f64::NAN;
        let mut final_loss = f64::NAN;
        let mut best_val = match &self.engine {
            TrainerEngine::Cpu(c) => c.progress.best_val_loss,
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => c.progress.best_val_loss,
        };
        let mut best_trained_val = f64::INFINITY;
        let mut initial_val_loss: Option<f64> = None;

        // Ratio-based accumulators (Spec §4.2 — NEVER arithmetic mean of per-step rates!)
        let mut run_samples = 0u64;
        let mut run_all_tokens = 0u64;
        let mut run_non_pad_tokens = 0u64;
        let mut run_sup_tokens = 0u64;
        let mut run_success_opt_steps = 0u64;
        let mut compute_secs = 0.0f64;
        let mut steady_all_tokens = 0u64;
        let mut steady_compute_secs = 0.0f64;
        let mut data_secs = 0.0f64;
        let mut h2d_secs = 0.0f64;
        let mut fwd_secs = 0.0f64;
        let mut bwd_secs = 0.0f64;
        let mut opt_secs = 0.0f64;
        let mut eval_secs = 0.0f64;
        let mut ckpt_secs = 0.0f64;
        let mut log_secs = 0.0f64;
        let mut steps_in_this_call = 0u64;

        let mut peak_vram_mb = 0.0f64;
        let mut best_ckpt: Option<PathBuf> = None;
        let mut best_trained_ckpt: Option<PathBuf> = None;

        // Baseline preservation before step 1 (Spec §4.5)
        if self.global_step() == 0 {
            if !val_batches.is_empty() {
                let ev0 = self.evaluate_detailed(val_batches)?;
                eval_secs += ev0.eval_ms / 1000.0;
                if ev0.val_loss.is_finite() {
                    initial_val_loss = Some(ev0.val_loss);
                    if ev0.val_loss < best_val {
                        best_val = ev0.val_loss;
                        self.set_best_val_loss(best_val);
                    }
                    if verbose {
                        println!(
                            "[step     0] initial val_loss = {:.5} (ppl = {:.2}) | batches={}/{} (split={}) | samples={} | sup_tok={} | {:.2}s",
                            ev0.val_loss,
                            ev0.perplexity,
                            ev0.processed_batches,
                            ev0.expected_batches,
                            ev0.split_sub_batches,
                            ev0.total_samples,
                            ev0.supervised_tokens,
                            ev0.eval_ms / 1000.0
                        );
                    }
                }
            }
            if self.cfg.save_initial_checkpoint {
                let tc = Instant::now();
                let ip = ckpt_dir.join("initial.nsk");
                self.snapshot_checkpoint()?.save_atomic(&ip)?;
                ckpt_secs += tc.elapsed().as_secs_f64();
                if best_ckpt.is_none() {
                    best_ckpt = Some(ip);
                }
            }
        }

        let start_cursor = self.progress_cursor();
        let ga = self.cfg.grad_accum_steps.max(1);
        let max_steps = self.cfg.max_steps;
        let stop_steps = self.cfg.stop_at_step.or(max_steps);
        let mut epochs_completed_count = start_cursor.epoch;

        for epoch in start_cursor.epoch..self.cfg.epochs {
            let batch_offset = if epoch == start_cursor.epoch {
                start_cursor.batch_idx
            } else {
                0
            };
            let cursor = DataLoaderCursor {
                epoch,
                batch_idx: batch_offset,
                seed: self.cfg.seed,
            };
            let t_data = Instant::now();
            // SFT uses `drop_last = false` so 0 dialogs are dropped (matching RustAI's 13,176 -> 3,294 microbatches)!
            let mut epoch_batches: Box<dyn ExactSizeIterator<Item = TokenBatch> + '_> =
                if let Some(sft) = sft_train {
                    Box::new(sft.iter_epoch_batches(
                        self.cfg.micro_batch_size,
                        cursor,
                        false,
                        self.cfg.pad_multiple,
                    ))
                } else if let Some(cpt) = cpt_train {
                    // A cap is not the true epoch boundary. Lazy collation lets
                    // us stop without prebuilding or mislabelling a partial epoch.
                    Box::new(cpt.iter_epoch_batches(self.cfg.micro_batch_size, cursor, None))
                } else {
                    return Err(TrainError::Config("no training dataset provided".into()));
                };
            let data_prep_ms = t_data.elapsed().as_secs_f64() * 1000.0;
            data_secs += data_prep_ms / 1000.0;

            // Consume only one owned accumulation window at a time,
            // including the actual trailing partial epoch window.
            let total_chunks = epoch_batches.len().div_ceil(ga);
            let mut finished_epoch = true;
            let mut consumed_batches = 0usize;

            for chunk_idx in 0..total_chunks {
                if self.stop_flag.load(Ordering::Acquire) {
                    finished_epoch = false;
                    break;
                }
                if let Some(ms) = stop_steps
                    && self.global_step() >= ms
                {
                    finished_epoch = false;
                    break;
                }

                let t_batch = Instant::now();
                let mb_slice = epoch_batches.by_ref().take(ga).collect::<Vec<_>>();
                let batch_data_ms = t_batch.elapsed().as_secs_f64() * 1000.0;
                data_secs += batch_data_ms / 1000.0;
                if mb_slice.is_empty() {
                    return Err(TrainError::Config(
                        "epoch batch iterator ended before its declared length".into(),
                    ));
                }
                let current_batch = batch_offset
                    .checked_add(consumed_batches)
                    .ok_or_else(|| TrainError::Config("training cursor overflow".into()))?;
                consumed_batches = consumed_batches
                    .checked_add(mb_slice.len())
                    .ok_or_else(|| TrainError::Config("training cursor overflow".into()))?;
                let is_last_chunk_of_epoch = chunk_idx + 1 == total_chunks;
                let next_cursor = if is_last_chunk_of_epoch {
                    DataLoaderCursor {
                        epoch: epoch + 1,
                        batch_idx: 0,
                        seed: self.cfg.seed,
                    }
                } else {
                    DataLoaderCursor {
                        epoch,
                        batch_idx: batch_offset
                            .checked_add(consumed_batches)
                            .ok_or_else(|| TrainError::Config("training cursor overflow".into()))?,
                        seed: self.cfg.seed,
                    }
                };
                self.set_epoch_and_cursor(
                    epoch,
                    DataLoaderCursor {
                        epoch,
                        batch_idx: current_batch,
                        seed: self.cfg.seed,
                    },
                );

                let per_step_data_ms =
                    batch_data_ms + if chunk_idx == 0 { data_prep_ms } else { 0.0 };
                let previous_step = self.global_step();
                let mut rep = self.train_step(&mb_slice, per_step_data_ms)?;
                // Persist only consumed windows after a completed attempt
                // (including legitimate no-signal or overflow skips).
                self.set_epoch_and_cursor(epoch, next_cursor);
                let applied_update = rep.step > previous_step;

                if initial_loss.is_nan() && rep.loss.is_finite() {
                    initial_loss = rep.loss;
                }
                if rep.loss.is_finite() {
                    final_loss = rep.loss;
                }

                let step_s = rep.step_ms / 1000.0;
                run_samples += rep.samples as u64;
                run_all_tokens += rep.all_tokens as u64;
                run_non_pad_tokens += rep.non_pad_tokens as u64;
                run_sup_tokens += rep.supervised_tokens as u64;
                if applied_update {
                    run_success_opt_steps += 1;
                }
                compute_secs += step_s;
                h2d_secs += rep.h2d_ms / 1000.0;
                fwd_secs += rep.fwd_ms / 1000.0;
                bwd_secs += rep.bwd_ms / 1000.0;
                opt_secs += rep.opt_ms / 1000.0;
                steps_in_this_call += 1;
                if steps_in_this_call > 1 {
                    steady_all_tokens += rep.all_tokens as u64;
                    steady_compute_secs += step_s;
                }
                if rep.vram_peak_mb > peak_vram_mb {
                    peak_vram_mb = rep.vram_peak_mb;
                }

                let gs = rep.step;
                let hit_max_steps = max_steps.is_some_and(|ms| gs >= ms);
                let hit_stop_steps = stop_steps.is_some_and(|ms| gs >= ms);
                let is_final_step_overall =
                    hit_max_steps || (epoch + 1 == self.cfg.epochs && is_last_chunk_of_epoch);

                let should_eval = !val_batches.is_empty()
                    && ((self.cfg.eval_every_steps > 0
                        && gs > 0
                        && applied_update
                        && gs.is_multiple_of(self.cfg.eval_every_steps))
                        || is_last_chunk_of_epoch
                        || is_final_step_overall);

                if should_eval {
                    let ev = self.evaluate_detailed(val_batches)?;
                    eval_secs += ev.eval_ms / 1000.0;
                    rep.val_loss = Some(ev.val_loss);
                    if ev.val_loss.is_finite() {
                        if ev.val_loss < best_val {
                            best_val = ev.val_loss;
                            self.set_best_val_loss(best_val);
                            let tc = Instant::now();
                            let bp = ckpt_dir.join("best.nsk");
                            self.snapshot_checkpoint()?.save_atomic(&bp)?;
                            ckpt_secs += tc.elapsed().as_secs_f64();
                            best_ckpt = Some(bp);
                        }
                        if ev.val_loss < best_trained_val {
                            best_trained_val = ev.val_loss;
                            let tc = Instant::now();
                            let btp = ckpt_dir.join("best_trained.nsk");
                            self.snapshot_checkpoint()?.save_atomic(&btp)?;
                            ckpt_secs += tc.elapsed().as_secs_f64();
                            best_trained_ckpt = Some(btp);
                        }
                    }
                }

                let tl = Instant::now();
                logger.log(&rep)?;
                log_secs += tl.elapsed().as_secs_f64();

                if verbose
                    && (gs == 1
                        || (self.cfg.log_every_steps > 0
                            && gs.is_multiple_of(self.cfg.log_every_steps))
                        || rep.val_loss.is_some()
                        || is_final_step_overall)
                {
                    let val_str = rep
                        .val_loss
                        .map_or_else(String::new, |v| format!(" | val={v:.5}"));
                    println!(
                        "[step {:>5}] ep={} loss={:.4}{} | gn={:.3} | lr={:.2e} | {:.0} tok/s (sup {:.0}) | {:.1}ms (f={:.1} b={:.1} o={:.1}) | VRAM={:.0}MB",
                        gs,
                        epoch,
                        rep.loss,
                        val_str,
                        rep.grad_norm,
                        rep.lr,
                        rep.all_tok_per_sec(),
                        rep.sup_tok_per_sec(),
                        rep.step_ms,
                        rep.fwd_ms,
                        rep.bwd_ms,
                        rep.opt_ms,
                        rep.vram_peak_mb,
                    );
                }

                if self.cfg.save_every_steps > 0
                    && gs > 0
                    && applied_update
                    && gs.is_multiple_of(self.cfg.save_every_steps)
                {
                    let tc = Instant::now();
                    let sp = ckpt_dir.join(format!("step_{gs:06}.nsk"));
                    self.snapshot_checkpoint()?.save_atomic(&sp)?;
                    let _ = prune_step_checkpoints(&ckpt_dir, self.cfg.keep_last_checkpoints);
                    ckpt_secs += tc.elapsed().as_secs_f64();
                }

                if hit_stop_steps {
                    finished_epoch = is_last_chunk_of_epoch;
                    break;
                }
            }

            if finished_epoch {
                epochs_completed_count = epoch + 1;
                if self.cfg.save_epoch_checkpoints {
                    let tc = Instant::now();
                    let ep_path = ckpt_dir.join(format!("epoch_{:02}.nsk", epoch + 1));
                    self.snapshot_checkpoint()?.save_atomic(&ep_path)?;
                    ckpt_secs += tc.elapsed().as_secs_f64();
                }
            }

            if self.stop_flag.load(Ordering::Acquire)
                || stop_steps.is_some_and(|ms| self.global_step() >= ms)
            {
                break;
            }
        }

        // Always save final checkpoint atomically!
        let tc = Instant::now();
        let final_p = ckpt_dir.join("latest.nsk");
        self.snapshot_checkpoint()?.save_atomic(&final_p)?;
        if self.cfg.exact_resume
            && !self.stop_flag.load(Ordering::Acquire)
            && stop_steps.is_some_and(|ms| self.global_step() < ms)
        {
            return Err(TrainError::Config("exact run exhausted its dataset before the requested successful-update cutoff; latest checkpoint contains the actual progress".into()));
        }
        ckpt_secs += tc.elapsed().as_secs_f64();
        let last_ckpt = Some(final_p);

        let (attempted_steps, skipped_steps, tokens_seen, sup_seen) = match &self.engine {
            TrainerEngine::Cpu(c) => (
                c.progress.attempted_steps,
                c.progress.skipped_steps,
                c.progress.tokens_seen,
                c.progress.supervised_tokens_seen,
            ),
            #[cfg(feature = "cuda")]
            TrainerEngine::Cuda(c) => (
                c.progress.attempted_steps,
                c.progress.skipped_steps,
                c.progress.tokens_seen,
                c.progress.supervised_tokens_seen,
            ),
        };

        let elapsed_secs = t_total.elapsed().as_secs_f64();
        let ratio = |num: u64, den: f64| if den > 0.0 { num as f64 / den } else { 0.0 };

        Ok(TrainingSummary {
            backend_used: self.backend_label(),
            total_steps: self.global_step(),
            attempted_steps,
            skipped_steps,
            epochs_completed: epochs_completed_count,
            samples_seen: run_samples,
            all_tokens_seen: run_all_tokens,
            tokens_seen,
            supervised_tokens_seen: sup_seen,
            initial_loss,
            final_loss,
            initial_val_loss,
            best_val_loss: best_val,
            best_trained_val_loss: best_trained_val,
            avg_all_tok_s: ratio(run_all_tokens, compute_secs),
            compute_non_pad_tok_s: ratio(run_non_pad_tokens, compute_secs),
            avg_sup_tok_s: ratio(run_sup_tokens, compute_secs),
            steady_state_all_tok_s: if steady_compute_secs > 0.0 {
                ratio(steady_all_tokens, steady_compute_secs)
            } else {
                ratio(run_all_tokens, compute_secs)
            },
            e2e_all_tok_s: ratio(run_all_tokens, elapsed_secs),
            e2e_sup_tok_s: ratio(run_sup_tokens, elapsed_secs),
            opt_updates_per_sec: ratio(run_success_opt_steps, compute_secs),
            samples_per_sec: ratio(run_samples, compute_secs),
            peak_vram_mb,
            elapsed_secs,
            compute_secs,
            data_secs,
            h2d_secs,
            fwd_secs,
            bwd_secs,
            opt_secs,
            eval_secs,
            ckpt_secs,
            log_secs,
            last_checkpoint: last_ckpt,
            best_checkpoint: best_ckpt,
            best_trained_checkpoint: best_trained_ckpt,
        })
    }
}

#[cfg(test)]
mod cuda_preflight_tests {
    use super::*;
    use ns_core::ModelConfig;

    fn small() -> ModelConfig {
        ModelConfig {
            vocab_size: 128,
            n_layers: 2,
            d_model: 32,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            ..ModelConfig::default()
        }
    }

    #[test]
    fn hard_limits_refuse_both_auto_and_fixed_configs_without_a_device() {
        let model = small();
        for auto in [false, true] {
            let mut cfg = TrainingConfig {
                micro_batch_size: 5,
                grad_accum_steps: 3,
                seq_len: 32,
                auto_memory_plan: auto,
                vram_budget_bytes: Some(1),
                ..TrainingConfig::default()
            };
            let err = Trainer::preflight_cuda_training(&model, &mut cfg).unwrap_err();
            assert!(err.to_string().contains("before device allocation"));
            assert_eq!((cfg.micro_batch_size, cfg.grad_accum_steps), (5, 3));
            assert!(!cfg.optimizer_8bit);
        }
    }

    #[test]
    fn second_estimate_can_veto_the_first_and_no_explicit_cap_remains_advisory() {
        let model = small();
        let mut cfg = TrainingConfig {
            micro_batch_size: 1,
            grad_accum_steps: 3,
            seq_len: 32,
            vram_budget_bytes: None,
            ..TrainingConfig::default()
        };
        let first = Trainer::plan_memory(&model, &cfg, false);
        cfg.vram_budget_bytes = Some(first.estimated_vram_bytes);
        let err = Trainer::preflight_cuda_training(&model, &mut cfg).unwrap_err();
        assert!(err.to_string().contains("training estimate"));
        cfg.vram_budget_bytes = None;
        Trainer::preflight_cuda_training(&model, &mut cfg).unwrap();
        assert_eq!((cfg.micro_batch_size, cfg.grad_accum_steps), (1, 3));
        cfg.micro_batch_size = usize::MAX;
        assert!(
            Trainer::preflight_cuda_training(&model, &mut cfg)
                .unwrap_err()
                .to_string()
                .contains("overflows")
        );
    }

    #[test]
    fn cuda_preflight_adapts_an_odd_batch_exactly_without_allocating_a_model() {
        let model = ModelConfig::default();
        let mut cfg = TrainingConfig {
            micro_batch_size: 15,
            grad_accum_steps: 3,
            seq_len: 1024,
            auto_memory_plan: true,
            vram_budget_bytes: Some(2 * 1024 * 1024 * 1024),
            grad_checkpointing: ns_graph::GradientCheckpointing::Disabled,
            ..TrainingConfig::default()
        };
        Trainer::preflight_cuda_training(&model, &mut cfg).unwrap();
        assert!(cfg.micro_batch_size < 15);
        assert_eq!(cfg.micro_batch_size * cfg.grad_accum_steps, 45);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn explicit_cuda_budget_is_rejected_by_real_constructor_before_device_initialization() {
        let cfg = TrainingConfig {
            backend: TrainBackend::Cuda,
            model_config: small(),
            seq_len: 8,
            vram_budget_bytes: Some(1),
            ..TrainingConfig::default()
        };
        let model = CausalLanguageModel::new(cfg.model_config.clone(), 0.0, 42).unwrap();
        let err = Trainer::new(model, cfg, 1).unwrap_err();
        assert!(err.to_string().contains("before device allocation"));
    }
}
