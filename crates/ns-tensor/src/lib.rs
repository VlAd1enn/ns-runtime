//! Neural Systems Tensor Engine (`ns-tensor`).
//!
//! Provides owned and zero-copy memory-mapped tensors, non-contiguous strided views,
//! broadcasting, structural transforms, scalar reference elementwise/reduction/matrix ops,
//! and neural network primitives (RMSNorm, LayerNorm, Softmax, LogSoftmax, SiLU, GELU, ReLU,
//! SwiGLU, RoPE).

pub mod ops;
pub mod storage;
pub mod tensor;

pub use storage::TensorStorage;
pub use tensor::{Tensor, TensorView};
