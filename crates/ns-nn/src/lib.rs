//! Neural network modules (`ns-nn`) for Neural Systems ML.

pub mod init;
pub mod lora;
pub mod modules;
pub mod transformer;

pub use init::{InitScheme, Rng, initialize_weights};
pub use lora::{
    LoraConfig, LoraLinear, LoraMemoryReport, LoraProjection, LoraTransformer, QLoraLinear,
    load_lora_adapters, save_lora_adapters,
};
pub use modules::{
    Activation, Dropout, Embedding, LayerNorm, Linear, Module, ModuleList, ModuleT, RmsNorm,
    Sequential, StateDict,
};
pub use transformer::{
    Attention, CausalLanguageModel, FeedForward, RopeCache, Transformer, TransformerBlock, presets,
};
