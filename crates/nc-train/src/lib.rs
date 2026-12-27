//! NeuroCore ML Training Engine (`nc-train`) & Ergonomic Rust Training API (`prelude`).

mod accumulation;
pub mod config;
pub mod cpu_trainer;
#[cfg(feature = "cuda")]
pub mod cuda_trainer;
pub mod lora_choice_policy;
pub mod lora_policy;
pub mod policy_trainer;
pub mod profiler;
pub mod trainer;

pub use config::{
    AttentionBackend, RestoreMode, TrainBackend, TrainError, TrainingConfig, parse_byte_budget,
};
pub use cpu_trainer::CpuTransformerTrainer;
#[cfg(feature = "cuda")]
pub use cuda_trainer::CudaTransformerTrainer;
pub use profiler::{EvalReport, MetricsLogger, StepReport, json_f32, json_f64};
pub use trainer::{Trainer, TrainerEngine, TrainingSummary};

/// Ergonomic Rust-first training prelude matching Spec Ã‚Â§21 (`use nc_train::prelude::*;`).
pub mod prelude {
    pub use nc_amp::{AmpPolicy, GradScaler, Precision};
    pub use nc_autograd::{GradTensor, Graph, Parameter, ParameterStore, check_gradients};
    pub use nc_checkpoint::{
        TrainingCheckpoint, TrainingProgress, export_ncm1, export_r5m1, export_safetensors,
    };
    pub use nc_core::{DType, ModelArchitecture, ModelConfig};
    pub use nc_data::{
        BinaryTokenDataset, DataLoaderCursor, PrefetchBatchIter, SftJsonlDataset, TokenBatch,
    };
    pub use nc_graph::{
        ComputeGraph, GradientCheckpointing, TrainingMemoryEstimate,
        estimate_transformer_training_vram, estimate_transformer_training_vram_v3,
    };
    pub use nc_loss::{
        AssistantSftLoss, BceWithLogitsLoss, CrossEntropyLoss, FusedChunkedLinearCrossEntropy,
        MseLoss, NllLoss, Reduction,
    };
    pub use nc_memory::{
        AllocationPlan, MemoryBudget, MemoryPlanner, MemoryTelemetry, TransformerMemorySpec,
    };
    pub use nc_nn::{
        Activation, CausalLanguageModel, Dropout, Embedding, InitScheme, LayerNorm, Linear, Module,
        ModuleList, ModuleT, RmsNorm, Rng, Sequential, Transformer, presets,
    };
    pub use nc_optim::{
        Adam, AdamW, AdamW8, AdamW8Config, AdamWConfig, Optimizer, RmsProp, Sgd, SgdConfig,
    };
    pub use nc_scheduler::{
        AnyScheduler, ConstantLr, CosineDecay, CosineWithWarmup, ExponentialDecay, LinearLr,
        LinearWarmup, LrScheduler, PolynomialDecay, ReduceOnPlateau, TokenBasedSchedule,
    };

    pub use crate::config::{
        AttentionBackend, RestoreMode, TrainBackend, TrainError, TrainingConfig, parse_byte_budget,
    };
    pub use crate::cpu_trainer::CpuTransformerTrainer;
    #[cfg(feature = "cuda")]
    pub use crate::cuda_trainer::CudaTransformerTrainer;
    pub use crate::profiler::{EvalReport, MetricsLogger, StepReport};
    pub use crate::trainer::{Trainer, TrainerEngine, TrainingSummary};
}
