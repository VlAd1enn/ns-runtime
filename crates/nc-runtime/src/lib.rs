//! Public high-level inference runtime API for NeuroCore Runtime (`nc-runtime`).
//!
//! # Quick Start
//! ```no_run
//! use nc_runtime::{GenerationConfig, Model, RuntimeConfig, Session};
//!
//! fn main() -> Result<(), nc_runtime::Error> {
//!     let runtime = RuntimeConfig::default();
//!     let model = Model::load("rust_ai_100m_v32.bin", runtime)?;
//!     let mut session = Session::new(&model)?;
//!     let result = session.generate("Explain ownership in Rust", &GenerationConfig::default())?;
//!     println!("{}", result.text);
//!     Ok(())
//! }
//! ```

pub mod agent;
pub mod backends;
pub mod model;
pub mod permissions;
pub mod registry;
pub mod retrieval;
pub mod sandbox;
pub mod session;
pub mod speculative;
pub mod verification;
pub mod workflow;

pub use model::{Model, ModelInfo};
pub use nc_core::{
    ArchitectureRegistry, BackendKind, DType, Device, DeviceCapabilities, ExecutionContext,
    GenerationConfig, ModelArchitecture, ModelConfig, RuntimeConfig, RuntimeError as Error,
};
pub use nc_model::{
    AutoQuantSummary, QuantizationOptions, QuantizationSummary, quantize_auto_to_ncm,
    quantize_to_ncm,
};
pub use nc_tokenizer::PromptMode;
pub use registry::{ModelRegistry, RegisteredModel, ResourceEstimate};
pub use session::{CancellationToken, GenerationResult, GenerationStats, Session};
pub use speculative::{SpeculativeConfig, SpeculativeDecoder, SpeculativeResult, SpeculativeStats};
