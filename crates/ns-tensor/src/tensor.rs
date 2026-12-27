//! Core `Tensor` and `TensorView` types supporting contiguous and strided non-contiguous layouts.

use std::sync::Arc;

use ns_core::{DType, Device, Layout, Shape, TensorError};
use ns_memory::{AlignedBuffer, MmapFile};

use crate::storage::TensorStorage;

/// Multi-dimensional tensor with reference-counted storage and arbitrary strided layout.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Arc<TensorStorage>,
    layout: Layout,
    dtype: DType,
    device: Device,
}

/// Borrowed non-owning immutable view over contiguous or strided `f32` memory.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    data: &'a [f32],
    layout: &'a Layout,
}

impl<'a> TensorView<'a> {
    /// Creates a view over `data` with validated bounds.
    pub fn new(data: &'a [f32], layout: &'a Layout) -> Result<Self, TensorError> {
        let req = layout.required_storage_elements()?;
        if req > data.len() {
            return Err(TensorError::BufferSizeMismatch {
                expected: req * 4,
                actual: data.len() * 4,
            });
        }
        Ok(Self { data, layout })
    }

    /// Returns layout metadata.
    #[must_use]
    pub const fn layout(&self) -> &'a Layout {
        self.layout
    }

    /// Returns shape.
    #[must_use]
    pub fn shape(&self) -> &'a Shape {
        self.layout.shape()
    }

    /// Reads one element at multi-dimensional `indices`.
    pub fn get(&self, indices: &[usize]) -> Result<f32, TensorError> {
        let idx = self.layout.linear_offset(indices)?;
        Ok(self.data[idx])
    }

    /// Returns flat contiguous slice if layout is contiguous.
    pub fn as_contiguous_slice(&self) -> Result<&'a [f32], TensorError> {
        if !self.layout.is_contiguous() {
            return Err(TensorError::NonContiguous);
        }
        let n = self.layout.numel()?;
        let off = self.layout.offset();
        Ok(&self.data[off..off + n])
    }
}

impl Tensor {
    /// Creates a zero-initialized contiguous `F32` tensor on CPU.
    pub fn zeros(shape: impl Into<Shape>, dtype: DType) -> Result<Self, TensorError> {
        let layout = Layout::contiguous(shape)?;
        let numel = layout.numel()?;
        let bytes = dtype.storage_bytes(numel)?;
        let buf = AlignedBuffer::alloc_zeroed(bytes).map_err(|_| TensorError::SizeOverflow)?;
        Ok(Self {
            storage: Arc::new(TensorStorage::Owned(buf)),
            layout,
            dtype,
            device: Device::Cpu,
        })
    }

    /// Creates a contiguous `F32` tensor filled with `value`.
    pub fn full_f32(shape: impl Into<Shape>, value: f32) -> Result<Self, TensorError> {
        let layout = Layout::contiguous(shape)?;
        let numel = layout.numel()?;
        let byte_len = numel.checked_mul(4).ok_or(TensorError::SizeOverflow)?;
        let mut buf =
            AlignedBuffer::alloc_zeroed(byte_len).map_err(|_| TensorError::SizeOverflow)?;
        if numel > 0 {
            buf.as_f32_slice_mut()
                .map_err(|_| TensorError::SizeOverflow)?
                .fill(value);
        }
        Ok(Self {
            storage: Arc::new(TensorStorage::Owned(buf)),
            layout,
            dtype: DType::F32,
            device: Device::Cpu,
        })
    }

    /// Creates a contiguous `F32` tensor filled with `1.0`.
    pub fn ones_f32(shape: impl Into<Shape>) -> Result<Self, TensorError> {
        Self::full_f32(shape, 1.0)
    }

    /// Creates a contiguous `F32` tensor from a slice of values.
    pub fn from_f32(data: &[f32], shape: impl Into<Shape>) -> Result<Self, TensorError> {
        let layout = Layout::contiguous(shape)?;
        let numel = layout.numel()?;
        if data.len() != numel {
            return Err(TensorError::BufferSizeMismatch {
                expected: numel * 4,
                actual: data.len() * 4,
            });
        }
        let buf = AlignedBuffer::from_f32_slice(data).map_err(|_| TensorError::SizeOverflow)?;
        Ok(Self {
            storage: Arc::new(TensorStorage::Owned(buf)),
            layout,
            dtype: DType::F32,
            device: Device::Cpu,
        })
    }

    /// Creates a tensor from raw pre-encoded bytes (e.g., `F16`, `BF16`, `Q8_0`, `Q4_0`).
    pub fn from_raw_bytes(
        bytes: &[u8],
        shape: impl Into<Shape>,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let layout = Layout::contiguous(shape)?;
        let numel = layout.numel()?;
        let expected = dtype.storage_bytes(numel)?;
        if bytes.len() != expected {
            return Err(TensorError::BufferSizeMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        let buf = AlignedBuffer::from_bytes(bytes).map_err(|_| TensorError::SizeOverflow)?;
        Ok(Self {
            storage: Arc::new(TensorStorage::Owned(buf)),
            layout,
            dtype,
            device: Device::Cpu,
        })
    }

    /// Creates a zero-copy tensor backed directly by a read-only `MmapFile` slice.
    pub fn from_mmap(
        mmap: Arc<MmapFile>,
        byte_offset: usize,
        shape: impl Into<Shape>,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let layout = Layout::contiguous(shape)?;
        let numel = layout.numel()?;
        let byte_len = dtype.storage_bytes(numel)?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(TensorError::SizeOverflow)?;
        if end > mmap.len() {
            return Err(TensorError::BufferSizeMismatch {
                expected: end,
                actual: mmap.len(),
            });
        }
        Ok(Self {
            storage: Arc::new(TensorStorage::Mmap {
                mmap,
                byte_offset,
                byte_len,
            }),
            layout,
            dtype,
            device: Device::Cpu,
        })
    }

    /// Returns tensor shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Returns tensor layout.
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Returns tensor rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.layout.shape().rank()
    }

    /// Returns logical element count.
    pub fn numel(&self) -> Result<usize, TensorError> {
        self.layout.numel()
    }

    /// Returns tensor dtype.
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns tensor device.
    #[must_use]
    pub const fn device(&self) -> Device {
        self.device
    }

    /// Returns whether this tensor has contiguous row-major layout.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Returns raw backing storage reference.
    #[must_use]
    pub fn storage(&self) -> &TensorStorage {
        &self.storage
    }

    /// Borrows the encoded bytes of a contiguous view without copying. For block-
    /// quantized tensors the start and length must both be whole blocks.
    pub fn as_raw_bytes(&self) -> Result<&[u8], TensorError> {
        if !self.is_contiguous() {
            return Err(TensorError::NonContiguous);
        }
        let bytes = self.dtype.storage_bytes(self.numel()?)?;
        if bytes == 0 {
            return Ok(&[]);
        }
        let start = self.dtype.storage_bytes(self.layout.offset())?;
        let end = start.checked_add(bytes).ok_or(TensorError::SizeOverflow)?;
        let raw = self.storage.as_bytes();
        raw.get(start..end).ok_or(TensorError::BufferSizeMismatch {
            expected: end,
            actual: raw.len(),
        })
    }

    /// Returns a contiguous `&[f32]` slice for `F32` tensors.
    pub fn as_f32_slice(&self) -> Result<&[f32], TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        if !self.is_contiguous() {
            return Err(TensorError::NonContiguous);
        }
        let full = self.storage.as_f32_slice()?;
        let n = self.numel()?;
        let off = self.layout.offset();
        let end = off.checked_add(n).ok_or(TensorError::SizeOverflow)?;
        if end > full.len() {
            return Err(TensorError::BufferSizeMismatch {
                expected: end * 4,
                actual: full.len() * 4,
            });
        }
        Ok(&full[off..end])
    }

    /// Returns a mutable `&mut [f32]` slice if uniquely owned and contiguous.
    pub fn as_f32_slice_mut(&mut self) -> Result<&mut [f32], TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        if !self.is_contiguous() {
            return Err(TensorError::NonContiguous);
        }
        let n = self.numel()?;
        let off = self.layout.offset();
        let end = off.checked_add(n).ok_or(TensorError::SizeOverflow)?;
        let storage = Arc::get_mut(&mut self.storage).ok_or(TensorError::SharedStorage)?;
        let full = storage.as_f32_slice_mut()?;
        if end > full.len() {
            return Err(TensorError::BufferSizeMismatch {
                expected: end * 4,
                actual: full.len() * 4,
            });
        }
        Ok(&mut full[off..end])
    }

    /// Creates a borrowed `TensorView` for an `F32` tensor.
    pub fn view_f32(&self) -> Result<TensorView<'_>, TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        let full = self.storage.as_f32_slice()?;
        TensorView::new(full, &self.layout)
    }

    /// Reads one `f32` value at arbitrary multi-dimensional `indices` (supports non-contiguous views).
    pub fn get_f32(&self, indices: &[usize]) -> Result<f32, TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype,
            });
        }
        let idx = self.layout.linear_offset(indices)?;
        let full = self.storage.as_f32_slice()?;
        full.get(idx).copied().ok_or(TensorError::SizeOverflow)
    }

    /// Zero-copy reshape (requires contiguous layout).
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self, TensorError> {
        let layout = self.layout.reshape(new_shape)?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Zero-copy transpose swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self, TensorError> {
        let layout = self.layout.transpose(dim0, dim1)?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Zero-copy axis permutation.
    pub fn permute(&self, order: &[usize]) -> Result<Self, TensorError> {
        let layout = self.layout.permute(order)?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Zero-copy slice `[start..end)` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize) -> Result<Self, TensorError> {
        let layout = self.layout.slice(axis, start, end)?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Zero-copy narrow `[start..start + len)` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self, TensorError> {
        let end = start.checked_add(len).ok_or(TensorError::SizeOverflow)?;
        self.slice(axis, start, end)
    }

    /// Zero-copy broadcast view to `target` shape.
    pub fn broadcast_to(&self, target: impl Into<Shape>) -> Result<Self, TensorError> {
        let target = target.into();
        let layout = self.layout.broadcast_to(&target)?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Materializes row-major storage without interpreting element bytes. Dense
    /// integer, half, and floating-point views retain their exact bit patterns.
    /// Packed formats can be copied only as complete contiguous blocks.
    pub fn contiguous(&self) -> Result<Self, TensorError> {
        if self.is_contiguous() {
            let bytes = self.as_raw_bytes()?;
            if self.layout.offset() == 0 {
                return Ok(self.clone());
            }
            return Self::from_raw_bytes(bytes, self.shape().clone(), self.dtype);
        }

        let width = self
            .dtype
            .element_bytes()
            .ok_or(TensorError::UnsupportedDType(self.dtype))?;
        let byte_count = self.dtype.storage_bytes(self.numel()?)?;
        let source = self.storage.as_bytes();
        // Preflight the complete span once, so every stride product and slice
        // below is in bounds. No host alignment or endian conversion required.
        let required = self
            .dtype
            .storage_bytes(self.layout.required_storage_elements()?)?;
        if required > source.len() {
            return Err(TensorError::BufferSizeMismatch {
                expected: required,
                actual: source.len(),
            });
        }
        let mut buf =
            AlignedBuffer::alloc_zeroed(byte_count).map_err(|_| TensorError::SizeOverflow)?;
        let dims = self.shape().dims();
        let strides = self.layout.strides().as_slice();
        let mut coords = vec![0usize; dims.len()];
        for slot in buf.as_bytes_mut().chunks_exact_mut(width) {
            let element = coords
                .iter()
                .zip(strides)
                .fold(self.layout.offset(), |off, (&c, &stride)| off + c * stride);
            let start = element * width;
            slot.copy_from_slice(&source[start..start + width]);
            for d in (0..dims.len()).rev() {
                coords[d] += 1;
                if coords[d] < dims[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(Self {
            storage: Arc::new(TensorStorage::Owned(buf)),
            layout: Layout::contiguous(self.shape().clone())?,
            dtype: self.dtype,
            device: self.device,
        })
    }

    /// Copies tensor values to a flat `Vec<f32>` in logical row-major order.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>, TensorError> {
        if self.is_contiguous() {
            Ok(self.as_f32_slice()?.to_vec())
        } else {
            Ok(self.contiguous()?.as_f32_slice()?.to_vec())
        }
    }

    /// Checks whether an `F32` tensor contains any `NaN` or `Inf` values.
    pub fn has_non_finite(&self) -> Result<bool, TensorError> {
        let vals = self.to_vec_f32()?;
        Ok(vals.iter().any(|v| !v.is_finite()))
    }
}
