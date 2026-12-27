//! Backing tensor memory storage (64-byte aligned heap or zero-copy read-only mmap).

use std::sync::Arc;

use ns_core::{DType, TensorError};
use ns_memory::{AlignedBuffer, MmapFile};

/// Backing byte storage for a `Tensor`.
#[derive(Debug)]
pub enum TensorStorage {
    /// Owned 64-byte aligned heap buffer.
    Owned(AlignedBuffer),
    /// Zero-copy read-only window into a memory-mapped weight file.
    Mmap {
        mmap: Arc<MmapFile>,
        byte_offset: usize,
        byte_len: usize,
    },
}

impl TensorStorage {
    /// Returns raw immutable bytes of this storage.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(buf) => buf.as_bytes(),
            Self::Mmap {
                mmap,
                byte_offset,
                byte_len,
            } => &mmap.as_bytes()[*byte_offset..*byte_offset + *byte_len],
        }
    }

    /// Returns total length in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Owned(buf) => buf.len(),
            Self::Mmap { byte_len, .. } => *byte_len,
        }
    }

    /// Returns true if backed by zero-copy memory mapping.
    #[must_use]
    pub const fn is_mmap(&self) -> bool {
        matches!(self, Self::Mmap { .. })
    }

    /// Views storage as `&[f32]` if properly aligned and on little-endian host.
    pub fn as_f32_slice(&self) -> Result<&[f32], TensorError> {
        match self {
            Self::Owned(buf) => buf.as_f32_slice().map_err(|_| TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: DType::U8,
            }),
            Self::Mmap {
                mmap,
                byte_offset,
                byte_len,
            } => {
                if !byte_len.is_multiple_of(4) {
                    return Err(TensorError::BufferSizeMismatch {
                        expected: byte_len - (byte_len % 4),
                        actual: *byte_len,
                    });
                }
                mmap.f32_slice_if_aligned(*byte_offset, *byte_len / 4)
                    .ok_or(TensorError::NonContiguous)
            }
        }
    }

    /// Mutable `&mut [f32]` view when backed by owned storage.
    pub fn as_f32_slice_mut(&mut self) -> Result<&mut [f32], TensorError> {
        match self {
            Self::Owned(buf) => buf
                .as_f32_slice_mut()
                .map_err(|_| TensorError::DTypeMismatch {
                    expected: DType::F32,
                    actual: DType::U8,
                }),
            Self::Mmap { .. } => Err(TensorError::SharedStorage),
        }
    }
}
