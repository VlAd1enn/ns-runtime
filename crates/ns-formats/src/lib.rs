//! Model format loaders, writers, and security-hardened binary inspectors (`ns-formats`).
//!
//! Supported formats:
//! - RustAI `R5M1` v1 (`.bin`) — zero-copy memory-mapped and owned aligned loading
//! - Neural Systems Model Format `NSM1` v1 (`.nsm`) — 64-byte aligned, CRC32-verified, quantized container
//! - SafeTensors (`.safetensors`) — validated header & tensor offset inspector/reader
//! - GGUF v2/v3 (`.gguf`) — validated header & metadata/tensor count inspector

pub mod crc32;
pub mod gguf;
pub mod nsm;
pub mod r5m1;
pub mod safetensors;

pub use crc32::crc32_ieee;
pub use gguf::{
    GgufFile, GgufHeaderInfo, GgufTensorInfo, GgufTokenizerMeta, GgufValue, ggml_type_name,
    ggml_type_to_dtype, inspect_gguf,
};
pub use nsm::{NsmFile, NsmTensorDesc, NsmWriteTensor, NsmWriter};
pub use r5m1::{R5m1File, R5m1TensorLayout};
pub use safetensors::{
    HfGenerationDefaults, SafeTensorEntry, SafeTensorsBundle, SafeTensorsFile,
    parse_hf_config_json, parse_hf_config_json_with_registry,
};
