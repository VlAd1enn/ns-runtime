//! Training configuration and strict zero-dependency TOML parser (`ns-train::config`).

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use ns_amp::Precision;
use ns_core::ModelConfig;
use ns_graph::GradientCheckpointing;

/// Execution backend selection for training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrainBackend {
    #[default]
    Auto,
    Cpu,
    Cuda,
}

impl TrainBackend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "cuda" | "gpu" => Some(Self::Cuda),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

/// Attention kernel backend selection (Spec §07 — preserves all paths for diff testing & auto selection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttentionBackend {
    /// Automatically selects Ampere MMA SRAM-Tiled (`BF16`/`FP16` `hd ∈ {32,64,128}`),
    /// FP32 SRAM-Tiled for long contexts (`seq >= 1024`), or cuBLAS strided-batched fallback.
    #[default]
    Auto,
    /// Memory-efficient O(S) SRAM-Tiled Online-Softmax Attention (Ampere MMA for BF16/FP16, sm_70 tiled for FP32).
    TiledSram,
    /// Legacy cuBLAS strided-batched materialized `[B, H, S, S]` attention (reference & short FP32).
    CublasStrided,
    /// Legacy O(1)-extra-memory scalar-tiled FP32 PTX Flash attention (`ptx_train.rs`).
    FlashO1,
}

impl AttentionBackend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "tiled" | "tiled_sram" | "tiled-sram" | "sram" => Some(Self::TiledSram),
            "cublas" | "cublas_strided" | "cublas-strided" => Some(Self::CublasStrided),
            "flash_o1" | "flash-o1" | "flasho1" => Some(Self::FlashO1),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::TiledSram => "tiled_sram",
            Self::CublasStrided => "cublas_strided",
            Self::FlashO1 => "flash_o1",
        }
    }
}

/// Checkpoint restoration policy (Spec §4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestoreMode {
    /// Validates architecture, tensor names/shapes/sizes, optimizer states, moments,
    /// scheduler, GradScaler, cursor, and dataset fingerprint BEFORE mutating state.
    #[default]
    Strict,
    /// Explicitly imports only verified model weights; resets optimizer, scheduler, scaler, and cursor.
    WeightsOnly,
}

/// Parses human-friendly byte size strings (`6GiB`, `4096MiB`, `512MB`, or raw integer bytes).
pub fn parse_byte_budget(s: &str) -> Result<u64, TrainError> {
    let t = s.trim();
    if t.is_empty() {
        return Err(TrainError::Config("empty byte budget".into()));
    }
    let lower = t.to_ascii_lowercase();
    let (num_str, mult): (&str, f64) = if let Some(n) = lower.strip_suffix("gib") {
        (n, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(n) = lower.strip_suffix("gb") {
        (n, 1_000_000_000.0)
    } else if let Some(n) = lower.strip_suffix('g') {
        (n, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(n) = lower.strip_suffix("mib") {
        (n, 1024.0 * 1024.0)
    } else if let Some(n) = lower.strip_suffix("mb") {
        (n, 1_000_000.0)
    } else if let Some(n) = lower.strip_suffix('m') {
        (n, 1024.0 * 1024.0)
    } else if let Some(n) = lower.strip_suffix("kib") {
        (n, 1024.0)
    } else if let Some(n) = lower.strip_suffix("kb") {
        (n, 1_000.0)
    } else if let Some(n) = lower.strip_suffix('k') {
        (n, 1024.0)
    } else if let Some(n) = lower.strip_suffix('b') {
        (n, 1.0)
    } else {
        return t
            .parse::<u64>()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| TrainError::Config(format!("invalid byte budget '{s}'")));
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|_| TrainError::Config(format!("invalid byte budget '{s}'")))?;
    let bytes = val * mult;
    if !(1.0..u64::MAX as f64).contains(&bytes) {
        return Err(TrainError::Config(format!(
            "byte budget must fit in positive u64 bytes, got '{s}'"
        )));
    }
    Ok(bytes as u64)
}

fn parse_bool_strict(val: &str, key: &str, line_no: usize) -> Result<bool, TrainError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(TrainError::Config(format!(
            "line {}: invalid boolean for '{key}': '{val}' (expected true/false)",
            line_no + 1
        ))),
    }
}

/// Complete declarative configuration for a training run (TOML & Rust API).
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub run_name: String,
    pub output_dir: PathBuf,
    pub backend: TrainBackend,
    pub attention_backend: AttentionBackend,
    pub precision: Precision,
    pub allow_tf32: bool,
    /// Capture & replay fixed-shape forward/backward CUDA Graphs on GPU (auto-fallback for varying shapes).
    pub cuda_graphs: bool,
    /// Opt in to recomputing the native half SwiGLU output from retained
    /// gate/up activations instead of retaining one output per saved layer.
    /// The CUDA memory preflight remains conservative.
    pub recompute_swiglu_output: bool,
    /// Experimental block-wise 8-bit AdamW8 optimizer (-74% optimizer VRAM; FP32 fallback for 1D/small params).
    pub optimizer_8bit: bool,
    /// Enable NS Memory v3 pre-flight adaptive planning (auto-enables grad_ckpt / scales micro_batch to fit vram_budget).
    pub auto_memory_plan: bool,
    pub model_config: ModelConfig,
    pub init_weights_path: Option<PathBuf>,
    pub resume_checkpoint_path: Option<PathBuf>,
    pub train_data_path: Option<PathBuf>,
    pub val_data_path: Option<PathBuf>,
    pub is_sft: bool,
    pub seed: u64,
    pub epochs: u64,
    pub max_steps: Option<u64>,
    /// Opt in to the bounded deterministic SFT or immutable CPT resume contract.
    pub exact_resume: bool,
    /// Optional absolute successful-update cutoff for this invocation;
    /// does not alter max_steps or the learning-rate schedule horizon.
    pub stop_at_step: Option<u64>,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub seq_len: usize,
    pub pad_multiple: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: u64,
    pub lr_schedule: String,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub grad_clip: f32,
    pub dropout: f32,
    pub grad_checkpointing: GradientCheckpointing,
    pub ce_chunk_size: usize,
    pub vram_budget_bytes: Option<u64>,
    /// Host budget consumed by nst before CPU FP32 AdamW binary CPT loads.
    /// Direct constructors reject Some because they cannot admit already-loaded
    /// datasets or checkpoints. This does not control policy training.
    pub ram_budget_bytes: Option<u64>,
    pub log_every_steps: u64,
    pub eval_every_steps: u64,
    /// `0` evaluates the entire validation dataset; `> 0` caps at `eval_max_batches`.
    pub eval_max_batches: usize,
    pub save_every_steps: u64,
    pub keep_last_checkpoints: usize,
    /// Save `checkpoints/initial.nsk` before step 1 and preserve initial `val_loss` as baseline candidate.
    pub save_initial_checkpoint: bool,
    /// Save `checkpoints/epoch_XX.nsk` at the end of every completed epoch.
    pub save_epoch_checkpoints: bool,
    /// When true (default), normalizes accumulated gradients strictly by total supervised tokens
    /// across the entire gradient accumulation window (Spec §13).
    /// When false, averages the mean losses of nonempty supervised microbatches.
    pub global_token_norm: bool,
    /// Optional dataset fingerprint persisted into checkpoints for strict resume validation.
    pub dataset_fingerprint: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            run_name: "neural_systems_run".into(),
            output_dir: PathBuf::from("training_runs/default"),
            backend: TrainBackend::Auto,
            attention_backend: AttentionBackend::Auto,
            precision: Precision::Bf16,
            allow_tf32: true,
            cuda_graphs: true,
            recompute_swiglu_output: false,
            optimizer_8bit: false,
            auto_memory_plan: false,
            model_config: ModelConfig::default(),
            init_weights_path: None,
            resume_checkpoint_path: None,
            train_data_path: None,
            val_data_path: None,
            is_sft: false,
            seed: 3150,
            epochs: 3,
            max_steps: None,
            exact_resume: false,
            stop_at_step: None,
            micro_batch_size: 4,
            grad_accum_steps: 8,
            seq_len: 1024,
            pad_multiple: 8,
            max_lr: 4e-5,
            min_lr: 3e-6,
            warmup_steps: 61,
            lr_schedule: "cosine_with_warmup".into(),
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            grad_clip: 1.0,
            dropout: 0.0,
            grad_checkpointing: GradientCheckpointing::EveryBlock,
            ce_chunk_size: 256,
            vram_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            ram_budget_bytes: None,
            log_every_steps: 10,
            eval_every_steps: 100,
            eval_max_batches: 0,
            save_every_steps: 200,
            keep_last_checkpoints: 3,
            save_initial_checkpoint: false,
            save_epoch_checkpoints: true,
            global_token_norm: true,
            dataset_fingerprint: 0,
        }
    }
}

/// Typed error returned by training engine operations.
#[derive(Debug)]
pub enum TrainError {
    Config(String),
    Io(std::io::Error),
    Autograd(ns_autograd::AutogradError),
    Data(ns_data::DataError),
    Checkpoint(ns_checkpoint::CheckpointError),
    Device(ns_core::DeviceError),
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(m) => write!(f, "training config error: {m}"),
            Self::Io(e) => write!(f, "training I/O error: {e}"),
            Self::Autograd(e) => write!(f, "{e}"),
            Self::Data(e) => write!(f, "{e}"),
            Self::Checkpoint(e) => write!(f, "{e}"),
            Self::Device(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for TrainError {}

impl From<std::io::Error> for TrainError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<ns_autograd::AutogradError> for TrainError {
    fn from(e: ns_autograd::AutogradError) -> Self {
        Self::Autograd(e)
    }
}
impl From<ns_data::DataError> for TrainError {
    fn from(e: ns_data::DataError) -> Self {
        Self::Data(e)
    }
}
impl From<ns_checkpoint::CheckpointError> for TrainError {
    fn from(e: ns_checkpoint::CheckpointError) -> Self {
        Self::Checkpoint(e)
    }
}
impl From<ns_core::DeviceError> for TrainError {
    fn from(e: ns_core::DeviceError) -> Self {
        Self::Device(e)
    }
}

impl TrainingConfig {
    /// Refuse budgets outside the explicit nst binary CPT admission path.
    pub(crate) fn require_supported_host_admission(&self) -> Result<(), TrainError> {
        if let Some(bytes) = self.ram_budget_bytes {
            return Err(TrainError::Config(format!(
                "RAM budget ({bytes} bytes) is unsupported here. Use nst CPU FP32 AdamW binary CPT for pre-load admission"
            )));
        }
        Ok(())
    }

    /// Check capabilities of the actual execution backend, not just the
    /// requested one. The native CUDA training graph does not implement dropout.
    pub(crate) fn require_supported_backend(
        &self,
        backend: TrainBackend,
    ) -> Result<(), TrainError> {
        if backend == TrainBackend::Cuda && self.dropout != 0.0 {
            return Err(TrainError::Config(
                "CUDA training does not support nonzero dropout; select CPU or set dropout to 0"
                    .into(),
            ));
        }
        if self.recompute_swiglu_output && backend == TrainBackend::Cpu {
            return Err(TrainError::Config(
                "recompute_swiglu_output requires a native CUDA backend, not CPU fallback".into(),
            ));
        }
        Ok(())
    }

    /// Validates every hyperparameter and invariant before initializing trainers (Spec §4.6).
    pub fn validate(&self) -> Result<(), TrainError> {
        self.model_config
            .validate()
            .map_err(|e| TrainError::Config(format!("invalid model_config: {e}")))?;
        if self.stop_at_step.is_some() && !self.exact_resume {
            return Err(TrainError::Config(
                "stop_at_step requires exact_resume".into(),
            ));
        }
        if self.exact_resume {
            if self.backend != TrainBackend::Cpu
                || self.precision != Precision::Fp32
                || self.optimizer_8bit
                || self.dropout != 0.0
                || self.auto_memory_plan
                || self.recompute_swiglu_output
            {
                return Err(TrainError::Config(
                    "exact_resume currently requires explicit CPU FP32 AdamW, zero dropout, and no adaptive/backend-changing options".into(),
                ));
            }
            let horizon = self.max_steps.filter(|&n| n > 0).ok_or_else(|| {
                TrainError::Config(
                    "exact_resume requires positive --max-steps schedule horizon".into(),
                )
            })?;
            if self.epochs == 0
                || self
                    .stop_at_step
                    .is_some_and(|stop| stop == 0 || stop > horizon)
            {
                return Err(TrainError::Config(
                    "exact_resume requires positive epochs and 1 <= stop_at_step <= max_steps"
                        .into(),
                ));
            }
            if !matches!(
                self.lr_schedule.as_str(),
                "constant"
                    | "linear"
                    | "linear_warmup"
                    | "warmup"
                    | "cosine_decay"
                    | "exponential"
                    | "exp"
                    | "polynomial"
                    | "poly"
                    | "cosine_with_warmup"
            ) {
                return Err(TrainError::Config(
                    "unknown or noncanonical exact-resume scheduler".into(),
                ));
            }
        }
        if self.recompute_swiglu_output
            && (self.backend == TrainBackend::Cpu || self.precision == Precision::Fp32)
        {
            return Err(TrainError::Config(
                "recompute_swiglu_output requires native CUDA BF16 or FP16".into(),
            ));
        }
        if self.micro_batch_size == 0 {
            return Err(TrainError::Config("micro_batch_size must be >= 1".into()));
        }
        if self.grad_accum_steps == 0 {
            return Err(TrainError::Config("grad_accum_steps must be >= 1".into()));
        }
        if self.seq_len == 0 || self.seq_len > self.model_config.max_seq_len {
            return Err(TrainError::Config(format!(
                "seq_len {} out of range [1, {}]",
                self.seq_len, self.model_config.max_seq_len
            )));
        }
        if self.ce_chunk_size == 0 {
            return Err(TrainError::Config("ce_chunk_size must be >= 1".into()));
        }
        if !self.max_lr.is_finite() || self.max_lr < 0.0 {
            return Err(TrainError::Config(format!(
                "invalid max_lr {}",
                self.max_lr
            )));
        }
        if !self.min_lr.is_finite() || self.min_lr < 0.0 {
            return Err(TrainError::Config(format!(
                "invalid min_lr {}",
                self.min_lr
            )));
        }
        if !(0.0..1.0).contains(&self.beta1) {
            return Err(TrainError::Config(format!(
                "beta1 must be in [0, 1), got {}",
                self.beta1
            )));
        }
        if !(0.0..1.0).contains(&self.beta2) {
            return Err(TrainError::Config(format!(
                "beta2 must be in [0, 1), got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(TrainError::Config(format!(
                "eps must be > 0, got {}",
                self.eps
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(TrainError::Config(format!(
                "weight_decay must be >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.grad_clip.is_finite() || self.grad_clip < 0.0 {
            return Err(TrainError::Config(format!(
                "grad_clip must be >= 0, got {}",
                self.grad_clip
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(TrainError::Config(format!(
                "dropout must be in [0, 1), got {}",
                self.dropout
            )));
        }
        Ok(())
    }

    /// Parses a TOML configuration file (`key = value` lines, `#` comments) with strict key checking.
    pub fn from_toml_file<P: AsRef<Path>>(path: P) -> Result<Self, TrainError> {
        let text = fs::read_to_string(path.as_ref())?;
        Self::from_toml_str(&text)
    }

    /// Parses a TOML configuration string into [`TrainingConfig`], rejecting unknown keys strictly (Spec §4.6).
    pub fn from_toml_str(text: &str) -> Result<Self, TrainError> {
        let mut cfg = Self::default();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(TrainError::Config(format!(
                    "line {}: expected key = value",
                    line_no + 1
                )));
            };
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            match key {
                "run_name" => cfg.run_name = val.into(),
                "output_dir" => cfg.output_dir = PathBuf::from(val),
                "backend" => {
                    cfg.backend = TrainBackend::parse(val)
                        .ok_or_else(|| TrainError::Config(format!("unknown backend '{val}'")))?;
                }
                "precision" => {
                    cfg.precision = Precision::parse(val)
                        .ok_or_else(|| TrainError::Config(format!("unknown precision '{val}'")))?;
                }
                "allow_tf32" => cfg.allow_tf32 = parse_bool_strict(val, key, line_no)?,
                "preset" => {
                    cfg.model_config = match val {
                        "rustai-5m" | "5m" => ns_nn::presets::rustai_5m(),
                        "rustai-25m" | "25m" => ns_nn::presets::rustai_25m(),
                        "rustai-100m" | "100m" => ns_nn::presets::rustai_100m(),
                        other => {
                            return Err(TrainError::Config(format!("unknown preset '{other}'")));
                        }
                    };
                    cfg.seq_len = cfg.seq_len.min(cfg.model_config.max_seq_len);
                }
                "init_weights" | "init_weights_path" => {
                    cfg.init_weights_path = Some(PathBuf::from(val))
                }
                "resume" | "resume_checkpoint_path" => {
                    cfg.resume_checkpoint_path = Some(PathBuf::from(val))
                }
                "train_data" | "train_data_path" => cfg.train_data_path = Some(PathBuf::from(val)),
                "val_data" | "val_data_path" => cfg.val_data_path = Some(PathBuf::from(val)),
                "is_sft" => cfg.is_sft = parse_bool_strict(val, key, line_no)?,
                "seed" => {
                    cfg.seed = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad seed '{val}'")))?
                }
                "epochs" => {
                    cfg.epochs = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad epochs '{val}'")))?
                }
                "max_steps" => {
                    cfg.max_steps = Some(
                        val.parse()
                            .map_err(|_| TrainError::Config(format!("bad max_steps '{val}'")))?,
                    )
                }
                "exact_resume" => {
                    cfg.exact_resume = parse_bool_strict(val, key, line_no)?;
                }
                "stop_at_step" => {
                    cfg.stop_at_step =
                        Some(val.parse().map_err(|_| {
                            TrainError::Config(format!("bad stop_at_step '{val}'"))
                        })?);
                }
                "micro_batch_size" | "micro_batch" => {
                    cfg.micro_batch_size = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad micro_batch_size '{val}'")))?
                }
                "grad_accum_steps" | "gradient_accumulation" | "grad_accum" => {
                    cfg.grad_accum_steps = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad grad_accum_steps '{val}'")))?
                }
                "seq_len" => {
                    cfg.seq_len = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad seq_len '{val}'")))?
                }
                "pad_multiple" => {
                    cfg.pad_multiple = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad pad_multiple '{val}'")))?
                }
                "max_lr" | "lr" => {
                    cfg.max_lr = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad lr '{val}'")))?
                }
                "min_lr" => {
                    cfg.min_lr = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad min_lr '{val}'")))?
                }
                "warmup_steps" => {
                    cfg.warmup_steps = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad warmup_steps '{val}'")))?
                }
                "lr_schedule" | "scheduler" => cfg.lr_schedule = val.into(),
                "beta1" => {
                    cfg.beta1 = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad beta1 '{val}'")))?
                }
                "beta2" => {
                    cfg.beta2 = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad beta2 '{val}'")))?
                }
                "eps" => {
                    cfg.eps = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad eps '{val}'")))?
                }
                "weight_decay" => {
                    cfg.weight_decay = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad weight_decay '{val}'")))?
                }
                "grad_clip" => {
                    cfg.grad_clip = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad grad_clip '{val}'")))?
                }
                "dropout" => {
                    cfg.dropout = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad dropout '{val}'")))?
                }
                "ce_chunk_size" => {
                    cfg.ce_chunk_size = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad ce_chunk_size '{val}'")))?
                }
                "vram_budget_bytes" | "vram_budget" => {
                    cfg.vram_budget_bytes = Some(parse_byte_budget(val)?);
                }
                "ram_budget_bytes" | "ram_budget" => {
                    cfg.ram_budget_bytes = Some(parse_byte_budget(val)?);
                }
                "grad_checkpointing" => {
                    cfg.grad_checkpointing = match val.to_ascii_lowercase().as_str() {
                        "false" | "off" | "disabled" => GradientCheckpointing::Disabled,
                        "true" | "on" | "every" | "every_block" => {
                            GradientCheckpointing::EveryBlock
                        }
                        other => {
                            if let Ok(n) = other.parse::<usize>() {
                                GradientCheckpointing::EveryNBlocks(n.max(1))
                            } else {
                                return Err(TrainError::Config(format!(
                                    "bad grad_checkpointing '{val}'"
                                )));
                            }
                        }
                    };
                }
                "log_every_steps" => {
                    cfg.log_every_steps = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad log_every_steps '{val}'")))?
                }
                "eval_every_steps" => {
                    cfg.eval_every_steps = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad eval_every_steps '{val}'")))?
                }
                "eval_max_batches" => {
                    cfg.eval_max_batches = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad eval_max_batches '{val}'")))?
                }
                "save_every_steps" => {
                    cfg.save_every_steps = val
                        .parse()
                        .map_err(|_| TrainError::Config(format!("bad save_every_steps '{val}'")))?
                }
                "keep_last_checkpoints" => {
                    cfg.keep_last_checkpoints = val.parse().map_err(|_| {
                        TrainError::Config(format!("bad keep_last_checkpoints '{val}'"))
                    })?
                }
                "save_initial_checkpoint" => {
                    cfg.save_initial_checkpoint = parse_bool_strict(val, key, line_no)?
                }
                "save_epoch_checkpoints" => {
                    cfg.save_epoch_checkpoints = parse_bool_strict(val, key, line_no)?
                }
                "global_token_norm" => {
                    cfg.global_token_norm = parse_bool_strict(val, key, line_no)?
                }
                "dataset_fingerprint" => {
                    cfg.dataset_fingerprint = val.parse().map_err(|_| {
                        TrainError::Config(format!("bad dataset_fingerprint '{val}'"))
                    })?
                }
                "attention_backend" => {
                    cfg.attention_backend = AttentionBackend::parse(val).ok_or_else(|| {
                        TrainError::Config(format!("bad attention_backend '{val}'"))
                    })?;
                }
                "cuda_graphs" => {
                    cfg.cuda_graphs = parse_bool_strict(val, key, line_no)?;
                }
                "recompute_swiglu_output" => {
                    cfg.recompute_swiglu_output = parse_bool_strict(val, key, line_no)?;
                }
                "optimizer_8bit" => {
                    cfg.optimizer_8bit = parse_bool_strict(val, key, line_no)?;
                }
                "optimizer" => {
                    cfg.optimizer_8bit = match val.trim().to_ascii_lowercase().as_str() {
                        "adamw" | "adamw32" | "fp32" => false,
                        "adamw8" | "8bit" | "adamw_8bit" => true,
                        _ => {
                            return Err(TrainError::Config(format!(
                                "line {}: bad optimizer '{val}' (expected adamw or adamw8)",
                                line_no + 1
                            )));
                        }
                    };
                }
                "auto_memory_plan" => {
                    cfg.auto_memory_plan = parse_bool_strict(val, key, line_no)?;
                }
                unknown => {
                    return Err(TrainError::Config(format!(
                        "line {}: unknown TrainingConfig key '{unknown}'",
                        line_no + 1
                    )));
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
}
