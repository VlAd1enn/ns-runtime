//! Typed error hierarchy for Neural Systems Runtime.

use alloc::string::String;
use core::fmt;

use crate::dtype::DType;

/// Errors arising during tensor construction, indexing, layout manipulation, or computation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// Dimension or element count arithmetic overflowed `usize`.
    SizeOverflow,
    /// Shapes are incompatible for the requested operation.
    ShapeMismatch { expected: String, actual: String },
    /// Data types are incompatible or unsupported for the requested operation.
    DTypeMismatch { expected: DType, actual: DType },
    /// Operation is not implemented for the given data type.
    UnsupportedDType(DType),
    /// Axis index is out of bounds for the tensor rank.
    InvalidAxis { axis: usize, rank: usize },
    /// Element index is out of bounds for a dimension.
    IndexOutOfBounds {
        axis: usize,
        index: usize,
        dim: usize,
    },
    /// Slice range is invalid (`start > end` or `end > dim`).
    InvalidSlice {
        axis: usize,
        start: usize,
        end: usize,
        dim: usize,
    },
    /// Permutation is not a valid bijection of `0..rank`.
    InvalidPermutation { rank: usize },
    /// Buffer length does not match expected byte size.
    BufferSizeMismatch { expected: usize, actual: usize },
    /// Quantized element count is not aligned to the quantization block size.
    InvalidQuantBlockAlignment {
        dtype: DType,
        numel: usize,
        block_size: usize,
    },
    /// Operation requires a contiguous tensor layout.
    NonContiguous,
    /// Operation cannot proceed on an empty tensor.
    EmptyTensor,
    /// Two shapes cannot be broadcast together.
    BroadcastError { lhs: String, rhs: String },
    /// Operation requires exclusive mutable access to shared tensor storage.
    SharedStorage,
    /// Numerical error such as NaN or Inf encountered where forbidden.
    NumericalError(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow => write!(f, "tensor dimension or byte size overflow"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected}, got {actual}")
            }
            Self::DTypeMismatch { expected, actual } => {
                write!(f, "dtype mismatch: expected {expected}, got {actual}")
            }
            Self::UnsupportedDType(dt) => write!(f, "unsupported dtype for operation: {dt}"),
            Self::InvalidAxis { axis, rank } => {
                write!(f, "axis {axis} out of bounds for rank {rank}")
            }
            Self::IndexOutOfBounds { axis, index, dim } => {
                write!(f, "index {index} out of bounds on axis {axis} (size {dim})")
            }
            Self::InvalidSlice {
                axis,
                start,
                end,
                dim,
            } => write!(
                f,
                "invalid slice [{start}..{end}] on axis {axis} (size {dim})"
            ),
            Self::InvalidPermutation { rank } => {
                write!(f, "invalid dimension permutation for rank {rank}")
            }
            Self::BufferSizeMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer size mismatch: expected {expected} bytes, got {actual} bytes"
                )
            }
            Self::InvalidQuantBlockAlignment {
                dtype,
                numel,
                block_size,
            } => write!(
                f,
                "dtype {dtype} requires element count divisible by {block_size}, got {numel}"
            ),
            Self::NonContiguous => write!(f, "operation requires a contiguous tensor"),
            Self::EmptyTensor => write!(f, "operation does not allow an empty tensor"),
            Self::BroadcastError { lhs, rhs } => {
                write!(f, "cannot broadcast shapes {lhs} and {rhs}")
            }
            Self::SharedStorage => {
                write!(f, "cannot mutate tensor with shared underlying storage")
            }
            Self::NumericalError(msg) => write!(f, "numerical error: {msg}"),
        }
    }
}

/// Errors arising from compute device discovery, memory allocation, or backend execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceError {
    /// Requested device or backend is unavailable on this host.
    Unavailable(String),
    /// Host or device memory allocation failed.
    OutOfMemory { requested_bytes: usize },
    /// Requested alignment is invalid (must be non-zero power of two).
    InvalidAlignment(usize),
    /// Device or OS-level failure.
    BackendFailure(String),
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(msg) => write!(f, "device unavailable: {msg}"),
            Self::OutOfMemory { requested_bytes } => {
                write!(f, "out of memory requesting {requested_bytes} bytes")
            }
            Self::InvalidAlignment(align) => write!(f, "invalid alignment: {align}"),
            Self::BackendFailure(msg) => write!(f, "backend failure: {msg}"),
        }
    }
}

/// Errors arising from parsing or validating model weight files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    /// File magic bytes did not match expected format signature.
    InvalidMagic { expected: String, actual: String },
    /// File format version is unsupported.
    UnsupportedVersion(u32),
    /// File is truncated or ends unexpectedly.
    UnexpectedEof { context: String },
    /// Offset or size exceeds file bounds or overflows integer arithmetic.
    InvalidOffset {
        offset: u64,
        len: u64,
        file_len: u64,
    },
    /// Integrity checksum mismatch.
    ChecksumMismatch { expected: u32, actual: u32 },
    /// Invalid header or metadata payload.
    InvalidHeader(String),
    /// I/O error message.
    Io(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic { expected, actual } => {
                write!(f, "invalid file magic: expected {expected}, got {actual}")
            }
            Self::UnsupportedVersion(v) => write!(f, "unsupported format version: {v}"),
            Self::UnexpectedEof { context } => write!(f, "unexpected end of file: {context}"),
            Self::InvalidOffset {
                offset,
                len,
                file_len,
            } => write!(
                f,
                "tensor range [{offset}..+{len}] exceeds file size {file_len}"
            ),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::InvalidHeader(msg) => write!(f, "invalid file header: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

/// Errors arising from tokenizer loading or encoding/decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    /// Binary or JSON tokenizer format error.
    Format(FormatError),
    /// Vocabulary metadata or token IDs are invalid.
    InvalidVocab(String),
    /// Token ID is out of vocabulary bounds.
    InvalidTokenId { id: u32, vocab_size: usize },
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => write!(f, "tokenizer format error: {e}"),
            Self::InvalidVocab(msg) => write!(f, "invalid vocabulary: {msg}"),
            Self::InvalidTokenId { id, vocab_size } => {
                write!(f, "token id {id} out of range for vocab_size {vocab_size}")
            }
        }
    }
}

impl From<FormatError> for TokenizerError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

/// Errors arising from model configuration, weight validation, or forward pass invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// Model hyperparameters violate architectural invariants.
    InvalidConfig(String),
    /// Required weight tensor is missing or has wrong shape/dtype.
    InvalidWeight { name: String, reason: String },
    /// Sequence position exceeds model context window.
    ContextLengthExceeded { pos: usize, max_seq_len: usize },
    /// Input token ID exceeds vocabulary size.
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    /// Unsupported model architecture.
    UnsupportedArchitecture(String),
    /// Underlying format error.
    Format(FormatError),
    /// Underlying tensor error.
    Tensor(TensorError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid model configuration: {msg}"),
            Self::InvalidWeight { name, reason } => {
                write!(f, "invalid model weight '{name}': {reason}")
            }
            Self::ContextLengthExceeded { pos, max_seq_len } => {
                write!(
                    f,
                    "sequence position {pos} exceeds max_seq_len {max_seq_len}"
                )
            }
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => write!(
                f,
                "token id {token_id} out of range for vocab_size {vocab_size}"
            ),
            Self::UnsupportedArchitecture(arch) => {
                write!(f, "unsupported model architecture: {arch}")
            }
            Self::Format(e) => write!(f, "model format error: {e}"),
            Self::Tensor(e) => write!(f, "model tensor error: {e}"),
        }
    }
}

impl From<FormatError> for ModelError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl From<TensorError> for ModelError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

/// Top-level error type for Neural Systems Runtime operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    /// Device or backend error.
    Device(DeviceError),
    /// Tensor computation or layout error.
    Tensor(TensorError),
    /// Model loading or execution error.
    Model(ModelError),
    /// Serialization or weight file format error.
    Format(FormatError),
    /// Tokenizer error.
    Tokenizer(TokenizerError),
    /// Invalid runtime or generation configuration.
    InvalidConfig(String),
    /// Generation or request was cancelled by caller.
    Cancelled,
    /// Host memory budget limit was exceeded.
    MemoryLimitExceeded {
        requested_bytes: usize,
        limit_bytes: usize,
    },
    /// I/O error message.
    Io(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(e) => write!(f, "device error: {e}"),
            Self::Tensor(e) => write!(f, "tensor error: {e}"),
            Self::Model(e) => write!(f, "model error: {e}"),
            Self::Format(e) => write!(f, "format error: {e}"),
            Self::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid runtime config: {msg}"),
            Self::Cancelled => write!(f, "operation cancelled"),
            Self::MemoryLimitExceeded {
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "memory limit exceeded: requested {requested_bytes} bytes, limit {limit_bytes} bytes"
            ),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl From<DeviceError> for RuntimeError {
    fn from(value: DeviceError) -> Self {
        Self::Device(value)
    }
}

impl From<TensorError> for RuntimeError {
    fn from(value: TensorError) -> Self {
        Self::Tensor(value)
    }
}

impl From<ModelError> for RuntimeError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}

impl From<FormatError> for RuntimeError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl From<TokenizerError> for RuntimeError {
    fn from(value: TokenizerError) -> Self {
        Self::Tokenizer(value)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for TensorError {}
#[cfg(feature = "std")]
impl std::error::Error for DeviceError {}
#[cfg(feature = "std")]
impl std::error::Error for FormatError {}
#[cfg(feature = "std")]
impl std::error::Error for TokenizerError {}
#[cfg(feature = "std")]
impl std::error::Error for ModelError {}
#[cfg(feature = "std")]
impl std::error::Error for RuntimeError {}

#[cfg(feature = "std")]
impl From<std::io::Error> for FormatError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

#[cfg(feature = "std")]
impl From<std::io::Error> for RuntimeError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}
