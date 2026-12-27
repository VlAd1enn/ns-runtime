//! Neural Systems ML Training Engine (`ns-train`) & Ergonomic Rust Training API (`prelude`).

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

/// Ergonomic Rust-first training prelude matching Spec Ã‚Â§21 (`use ns_train::prelude::*;`).
pub mod prelude {
    pub use ns_amp::{AmpPolicy, GradScaler, Precision};
    pub use ns_autograd::{GradTensor, Graph, Parameter, ParameterStore, check_gradients};
    pub use ns_checkpoint::{
        TrainingCheckpoint, TrainingProgress, export_nsm1, export_r5m1, export_safetensors,
    };
    pub use ns_core::{DType, ModelArchitecture, ModelConfig};
    pub use ns_data::{
        BinaryTokenDataset, DataLoaderCursor, PrefetchBatchIter, SftJsonlDataset, TokenBatch,
    };
    pub use ns_graph::{
        ComputeGraph, GradientCheckpointing, TrainingMemoryEstimate,
        estimate_transformer_training_vram, estimate_transformer_training_vram_v3,
    };
    pub use ns_loss::{
        AssistantSftLoss, BceWithLogitsLoss, CrossEntropyLoss, FusedChunkedLinearCrossEntropy,
        MseLoss, NllLoss, Reduction,
    };
    pub use ns_memory::{
        AllocationPlan, MemoryBudget, MemoryPlanner, MemoryTelemetry, TransformerMemorySpec,
    };
    pub use ns_nn::{
        Activation, CausalLanguageModel, Dropout, Embedding, InitScheme, LayerNorm, Linear, Module,
        ModuleList, ModuleT, RmsNorm, Rng, Sequential, Transformer, presets,
    };
    pub use ns_optim::{
        Adam, AdamW, AdamW8, AdamW8Config, AdamWConfig, Optimizer, RmsProp, Sgd, SgdConfig,
    };
    pub use ns_scheduler::{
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
