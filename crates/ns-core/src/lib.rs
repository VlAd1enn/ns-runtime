//! Core types, tensor layout metadata, configurations, backend traits, and typed errors
//! for Neural Systems Runtime (`ns-core`).
//!
//! Designed to be platform-independent and `no_std + alloc` compatible so low-level
//! Neural Systems components can be reused in embedded, mobile, and OS-level targets.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod backend;
pub mod config;
pub mod device;
pub mod dtype;
pub mod error;
pub mod json;
pub mod layout;
pub mod loader;

pub use backend::{Backend, BackendKind};
pub use config::{
    ExecutionContext, GenerationConfig, ModelArchitecture, ModelConfig, RopeStyle, RuntimeConfig,
};
pub use device::{CpuFeatures, Device, DeviceCapabilities};
pub use dtype::DType;
pub use error::{DeviceError, FormatError, ModelError, RuntimeError, TensorError, TokenizerError};
pub use json::{JsonError, JsonValue, json_escape};
pub use layout::{Layout, Shape, Strides};
pub use loader::{
    ArchitectureRegistry, ArchitectureSpec, ChatTemplate, ChatTemplateKind, GgufWeightMapper,
    HfWeightMapper, ModelCapabilities, ModelDescriptor, ModelFormat, ModelLoader, ModelMetadata,
    RawTensorInfo, TensorProvider, TokenizerProvider, WeightMapper, WeightRole,
};
