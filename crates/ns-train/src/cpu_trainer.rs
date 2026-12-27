//! Pure-Rust CPU Reference Transformer Training Engine (`ns-train::cpu_trainer`).
//!
//! Operates with ZERO CUDA / ZERO Python dependencies using `ns-autograd`, `ns-nn`, `ns-loss`,
//! `ns-optim`, `ns-amp`, and `ns-scheduler`.

use std::time::Instant;

use ns_amp::GradScaler;
use ns_autograd::{Graph, ParameterStore};
use ns_checkpoint::{TrainingCheckpoint, TrainingProgress};
use ns_data::TokenBatch;
use ns_loss::{CrossEntropyLoss, Reduction};
use ns_nn::{CausalLanguageModel, Module};
use ns_optim::{AdamW, AdamW8, AdamW8Config, AdamWConfig, Optimizer};
use ns_scheduler::{AnyScheduler, LrScheduler};

use crate::config::{RestoreMode, TrainError, TrainingConfig};
use crate::profiler::{EvalReport, StepReport};

/// CPU optimizer backend supporting both exact FP32 [`AdamW`] and block-wise 8-bit [`AdamW8`].
#[derive(Debug)]
pub enum CpuOptimizer {
    AdamW(AdamW),
    AdamW8(AdamW8),
}

impl Optimizer for CpuOptimizer {
    fn step(&mut self, store: &ParameterStore) {
        match self {
            Self::AdamW(o) => o.step(store),
            Self::AdamW8(o) => o.step(store),
        }
    }
    fn lr(&self) -> f64 {
        match self {
            Self::AdamW(o) => o.lr(),
            Self::AdamW8(o) => o.lr(),
        }
    }
    fn set_lr(&mut self, lr: f64) {
        match self {
            Self::AdamW(o) => o.set_lr(lr),
            Self::AdamW8(o) => o.set_lr(lr),
        }
    }
    fn global_step(&self) -> u64 {
        match self {
            Self::AdamW(o) => o.global_step(),
            Self::AdamW8(o) => o.global_step(),
        }
    }
    fn state_dict(&self, store: &ParameterStore) -> ns_optim::OptimizerStateDict {
        match self {
            Self::AdamW(o) => o.state_dict(store),
            Self::AdamW8(o) => o.state_dict(store),
        }
    }
    fn load_state_dict(&mut self, state: &ns_optim::OptimizerStateDict, store: &ParameterStore) {
        match self {
            Self::AdamW(o) => o.load_state_dict(state, store),
            Self::AdamW8(o) => o.load_state_dict(state, store),
        }
    }
}

/// Standalone CPU Transformer trainer backed by reverse-mode `ns-autograd`.
#[derive(Debug)]
pub struct CpuTransformerTrainer {
    pub model: CausalLanguageModel,
    pub store: ParameterStore,
    pub optimizer: CpuOptimizer,
    pub scheduler: AnyScheduler,
    pub scaler: GradScaler,
    pub cfg: TrainingConfig,
    pub progress: TrainingProgress,
}

impl CpuTransformerTrainer {
    fn build_optimizer(cfg: &TrainingConfig) -> CpuOptimizer {
        if cfg.optimizer_8bit {
            CpuOptimizer::AdamW8(AdamW8::new(AdamW8Config {
                lr: cfg.max_lr,
                beta1: cfg.beta1,
                beta2: cfg.beta2,
                eps: cfg.eps,
                weight_decay: cfg.weight_decay,
                block_size: 256,
                min_8bit_numel: 256,
            }))
        } else {
            CpuOptimizer::AdamW(AdamW::new(AdamWConfig {
                lr: cfg.max_lr,
                beta1: cfg.beta1,
                beta2: cfg.beta2,
                eps: cfg.eps,
                weight_decay: cfg.weight_decay,
                decoupled_weight_decay: true,
            }))
        }
    }

    /// Construct a CPU trainer. Returns a configuration error before building
    /// training state if a host-memory budget was requested, since this path
    /// does not yet support bounded host-memory admission.
    pub fn new(
        model: CausalLanguageModel,
        cfg: TrainingConfig,
        total_steps: u64,
    ) -> Result<Self, TrainError> {
        cfg.require_supported_host_admission()?;
        let store = model.param_store();
        let optimizer = Self::build_optimizer(&cfg);
        let scheduler = AnyScheduler::from_name(
            &cfg.lr_schedule,
            cfg.max_lr,
            cfg.min_lr,
            cfg.warmup_steps,
            total_steps.max(1),
        );
        let scaler = GradScaler::new(cfg.precision.requires_loss_scaling());
        let progress = TrainingProgress {
            rng_seed: cfg.seed,
            dataset_fingerprint: cfg.dataset_fingerprint,
            ..TrainingProgress::default()
        };
        Ok(Self {
            model,
            store,
            optimizer,
            scheduler,
            scaler,
            cfg,
            progress,
        })
    }

    /// Total unique trainable parameters in O(1) without cloning weights.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.store.trainable_param_count()
    }

    /// Executes one full gradient-accumulated optimizer step over `microbatches`.
    /// Normalizes strictly by total supervised tokens across the accumulation window when `global_token_norm == true`.
    /// On gradient overflow, skips optimizer & scheduler advancement cleanly (Spec §4.3).
    pub fn train_step(
        &mut self,
        microbatches: &[TokenBatch],
        data_ms: f64,
    ) -> Result<StepReport, TrainError> {
        let window = crate::accumulation::Window::inspect(
            microbatches,
            self.model.config.vocab_size,
            self.model.config.max_seq_len,
        )?;
        crate::trainer::validate_progress_headroom(
            &self.progress,
            window.non_pad,
            window.supervised,
        )?;
        if self.optimizer.global_step() == u64::MAX {
            return Err(TrainError::Config("optimizer step exhausted".into()));
        }
        self.model.train();
        let t_step = Instant::now();
        // Schedule strictly by `scheduler_step` (never advances on skipped overflow updates!)
        let lr = self.scheduler.lr_at(self.progress.scheduler_step);
        self.optimizer.set_lr(lr);
        self.optimizer.zero_grad(&self.store);

        let (total_samples, total_all, total_non_pad, total_sup) = (
            window.samples,
            window.tokens,
            window.non_pad,
            window.supervised,
        );

        let ce_sum = CrossEntropyLoss::new(-100, 0.0, Reduction::Sum);
        let loss_scale = self.scaler.scale();

        let mut fwd_ms = 0.0f64;
        let mut bwd_ms = 0.0f64;
        let mut sum_loss = 0.0f64;
        let mut valid_micros = 0usize;

        for mb in microbatches {
            if mb.supervised_tokens == 0 {
                continue;
            }
            valid_micros += 1;
            let ids_usize: Vec<usize> = mb.input_ids.iter().map(|&x| x as usize).collect();
            let targets_i64: Vec<i64> = mb.targets.iter().map(|&t| i64::from(t)).collect();

            let tf = Instant::now();
            let g = Graph::new();
            let logits = self.model.forward(&g, &ids_usize, mb.bsz, mb.seq_len)?;
            let (loss_t, valid) = ce_sum.forward(&logits, &targets_i64)?;
            let mb_sum = f64::from(loss_t.item()?);
            fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
            sum_loss += mb_sum;

            let grad_mult = window.gradient_scale(loss_scale, valid, self.cfg.global_token_norm);

            let tb = Instant::now();
            let grads = g.backward_with_grad(&loss_t, &[grad_mult], false)?;
            self.store.accumulate_from(&grads, 1.0);
            bwd_ms += tb.elapsed().as_secs_f64() * 1000.0;
        }

        let to = Instant::now();
        let step_ok = self.scaler.unscale_and_check(&self.store);
        let did_step = step_ok && valid_micros > 0;
        let grad_norm = if did_step {
            let gn = self.store.clip_grad_norm(self.cfg.grad_clip);
            self.optimizer.step(&self.store);
            self.scheduler.step();
            gn
        } else {
            f32::NAN
        };
        // A window with no training signal is neither an AMP success nor an overflow.
        if valid_micros > 0 {
            self.scaler.update(step_ok);
        }
        self.optimizer.zero_grad(&self.store);
        let opt_ms = to.elapsed().as_secs_f64() * 1000.0;

        let mean_loss = if total_sup > 0 {
            sum_loss / (total_sup as f64)
        } else {
            0.0
        };

        self.progress.attempted_steps += 1;
        if did_step {
            self.progress.global_step += 1;
            self.progress.successful_optimizer_steps += 1;
        } else {
            self.progress.skipped_steps += 1;
        }
        self.progress.scheduler_step = self.scheduler.current_step();
        self.progress.current_lr = lr;
        self.progress.tokens_seen += total_non_pad as u64;
        self.progress.supervised_tokens_seen += total_sup as u64;
        self.progress.last_train_loss = mean_loss;

        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        Ok(StepReport {
            epoch: self.progress.epoch,
            step: self.progress.global_step,
            attempted_step: self.progress.attempted_steps,
            skipped_steps_total: self.progress.skipped_steps,
            loss: mean_loss,
            val_loss: None,
            grad_norm,
            lr,
            loss_scale,
            skipped_overflow: !step_ok,
            samples: total_samples,
            all_tokens: total_all,
            non_pad_tokens: total_non_pad,
            supervised_tokens: total_sup,
            data_ms,
            h2d_ms: 0.0,
            fwd_ms,
            bwd_ms,
            opt_ms,
            step_ms,
            vram_alloc_mb: 0.0,
            vram_peak_mb: 0.0,
        })
    }

    /// Evaluates validation loss (`eval()` + `inference_mode()`) with complete token/batch diagnostics.
    pub fn evaluate_detailed(&mut self, batches: &[TokenBatch]) -> Result<EvalReport, TrainError> {
        crate::accumulation::Window::inspect(
            batches,
            self.model.config.vocab_size,
            self.model.config.max_seq_len,
        )?;
        let t0 = Instant::now();
        self.model.eval();
        let ce_sum = CrossEntropyLoss::new(-100, 0.0, Reduction::Sum);
        let mut total_loss = 0.0f64;
        let mut processed_batches = 0usize;
        let mut skipped_zero_sup_batches = 0usize;
        let mut total_samples = 0usize;
        let mut all_tokens = 0usize;
        let mut non_pad_tokens = 0usize;
        let mut total_sup = 0usize;

        for mb in batches {
            if mb.supervised_tokens == 0 {
                skipped_zero_sup_batches += 1;
                continue;
            }
            let ids: Vec<usize> = mb.input_ids.iter().map(|&x| x as usize).collect();
            let tgts: Vec<i64> = mb.targets.iter().map(|&t| i64::from(t)).collect();
            let g = Graph::inference_mode();
            let logits = self.model.forward(&g, &ids, mb.bsz, mb.seq_len)?;
            let (loss_t, valid) = ce_sum.forward(&logits, &tgts)?;
            total_loss += f64::from(loss_t.item()?);
            total_sup += valid;
            processed_batches += 1;
            total_samples += mb.bsz;
            all_tokens += mb.all_tokens;
            non_pad_tokens += mb.non_pad_tokens;
        }
        self.model.train();
        let val_loss = if total_sup > 0 {
            total_loss / (total_sup as f64)
        } else {
            f64::NAN
        };
        Ok(EvalReport {
            val_loss,
            perplexity: if val_loss.is_finite() {
                val_loss.min(20.0).exp()
            } else {
                f64::NAN
            },
            expected_batches: batches.len(),
            processed_batches,
            split_sub_batches: 0,
            skipped_zero_sup_batches,
            total_samples,
            all_tokens,
            non_pad_tokens,
            supervised_tokens: total_sup,
            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Evaluates scalar validation loss (`eval()` + `inference_mode()`).
    pub fn evaluate(&mut self, batches: &[TokenBatch]) -> Result<f64, TrainError> {
        Ok(self.evaluate_detailed(batches)?.val_loss)
    }

    #[must_use]
    pub fn snapshot_checkpoint(&self) -> TrainingCheckpoint {
        TrainingCheckpoint {
            config: self.model.config.clone(),
            progress: self.progress.clone(),
            grad_scaler: self.scaler.state(),
            model_state: self.model.state_dict(),
            optimizer_state: self.optimizer.state_dict(&self.store),
        }
    }

    /// Pre-validates checkpoint compatibility before mutating any weight or optimizer state (Spec §4.4).
    pub fn validate_checkpoint(
        &self,
        ckpt: &TrainingCheckpoint,
        mode: RestoreMode,
    ) -> Result<(), TrainError> {
        if mode == RestoreMode::Strict
            && (self.cfg.exact_resume || ckpt.progress.resume_contract.is_some())
            && (self.progress.resume_contract.is_none()
                || self.progress.resume_contract != ckpt.progress.resume_contract)
        {
            return Err(TrainError::Config(
                "strict CPU checkpoint requires the matching bound exact-resume contract".into(),
            ));
        }
        let mc = &self.model.config;
        let cc = &ckpt.config;
        if mc.architecture != cc.architecture
            || mc.vocab_size != cc.vocab_size
            || mc.d_model != cc.d_model
            || mc.n_layers != cc.n_layers
            || mc.n_heads != cc.n_heads
            || mc.n_kv_heads != cc.n_kv_heads
            || mc.d_ff != cc.d_ff
            || mc.tie_embeddings != cc.tie_embeddings
            || mc.head_dim_override != cc.head_dim_override
        {
            return Err(TrainError::Config(format!(
                "checkpoint model architecture mismatch: expected {:?} (V={} d={} L={} H={}/{} ff={}), got {:?} (V={} d={} L={} H={}/{} ff={})",
                mc.architecture,
                mc.vocab_size,
                mc.d_model,
                mc.n_layers,
                mc.n_heads,
                mc.n_kv_heads,
                mc.d_ff,
                cc.architecture,
                cc.vocab_size,
                cc.d_model,
                cc.n_layers,
                cc.n_heads,
                cc.n_kv_heads,
                cc.d_ff,
            )));
        }

        for p in self.store.params() {
            let (shape, data) = ckpt.model_state.get(&p.name).ok_or_else(|| {
                TrainError::Config(format!("checkpoint missing required weight '{}'", p.name))
            })?;
            if *shape != p.shape() || data.len() != p.numel() {
                return Err(TrainError::Config(format!(
                    "checkpoint weight '{}' shape/size mismatch: expected {:?} ({}), got {:?} ({})",
                    p.name,
                    p.shape(),
                    p.numel(),
                    shape,
                    data.len()
                )));
            }
            if data.iter().any(|v| !v.is_finite()) {
                return Err(TrainError::Config(format!(
                    "checkpoint weight '{}' contains non-finite value",
                    p.name
                )));
            }
        }

        if mode == RestoreMode::Strict {
            crate::trainer::validate_optimizer_identity(
                &ckpt.optimizer_state.optimizer_type,
                matches!(self.optimizer, CpuOptimizer::AdamW8(_)),
            )?;
            if self.cfg.dataset_fingerprint != 0
                && ckpt.progress.dataset_fingerprint != 0
                && self.cfg.dataset_fingerprint != ckpt.progress.dataset_fingerprint
            {
                return Err(TrainError::Config(format!(
                    "checkpoint dataset fingerprint mismatch: current=0x{:016X} checkpoint=0x{:016X}",
                    self.cfg.dataset_fingerprint, ckpt.progress.dataset_fingerprint
                )));
            }
            crate::trainer::validate_progress_headroom(&ckpt.progress, 0, 0)?;
            ckpt.grad_scaler
                .validate_for_precision(self.cfg.precision)
                .map_err(|why| {
                    TrainError::Config(format!("strict restore: invalid GradScaler state: {why}"))
                })?;
            ckpt.optimizer_state
                .validate_adam_resume(
                    self.store
                        .params()
                        .iter()
                        .map(|p| (p.name.as_str(), p.numel())),
                    crate::trainer::has_lazy_initial_moments(ckpt),
                )
                .map_err(|why| {
                    TrainError::Config(format!("strict restore: invalid optimizer state: {why}"))
                })?;
        }
        Ok(())
    }

    /// Restores full state strictly (validates ALL tensors & optimizer moments before mutating).
    pub fn restore_checkpoint(&mut self, ckpt: &TrainingCheckpoint) -> Result<(), TrainError> {
        self.restore_checkpoint_with_mode(ckpt, RestoreMode::Strict)
    }

    /// Restores checkpoint using explicit [`RestoreMode`] (`Strict` or `WeightsOnly`).
    pub fn restore_checkpoint_with_mode(
        &mut self,
        ckpt: &TrainingCheckpoint,
        mode: RestoreMode,
    ) -> Result<(), TrainError> {
        self.validate_checkpoint(ckpt, mode)?;
        self.model.load_state_dict(&ckpt.model_state)?;
        match mode {
            RestoreMode::Strict => {
                self.optimizer
                    .load_state_dict(&ckpt.optimizer_state, &self.store);
                self.scaler.load_state(ckpt.grad_scaler);
                self.scheduler.set_step(ckpt.progress.scheduler_step);
                self.progress = ckpt.progress.clone();
            }
            RestoreMode::WeightsOnly => {
                self.optimizer = Self::build_optimizer(&self.cfg);
                self.optimizer.zero_grad(&self.store);
                self.scaler = GradScaler::new(self.cfg.precision.requires_loss_scaling());
                self.scheduler.set_step(0);
                self.progress = TrainingProgress {
                    rng_seed: self.cfg.seed,
                    dataset_fingerprint: self.cfg.dataset_fingerprint,
                    ..TrainingProgress::default()
                };
            }
        }
        Ok(())
    }
}
