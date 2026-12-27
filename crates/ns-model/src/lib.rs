//! Transformer model weights, batched prefill, incremental decode, differential layer dumps,
//! optional CUDA GPU / Hybrid CPU+GPU execution, and `.nsm` quantization conversion (`ns-model`).

pub mod convert;
#[cfg(feature = "cuda")]
pub mod cuda_exec;
mod prefill_quant;
pub mod transformer;
pub mod weights;

pub use convert::{
    AutoQuantSummary, QuantizationOptions, QuantizationSummary, quantize_auto_to_nsm,
    quantize_to_nsm,
};
#[cfg(feature = "cuda")]
pub use cuda_exec::{GpuSessionState, GpuTransformerWeights};
pub use transformer::{DecodeScratch, PrefillScratch, TransformerModel};
pub use weights::{LayerWeightRefs, ModelWeights};
