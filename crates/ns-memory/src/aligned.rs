//! 64-byte cache-line aligned heap buffers with explicit Out-Of-Memory error handling.

use std::alloc::{self, Layout};
use std::ptr::NonNull;
use std::slice;

use ns_core::DeviceError;

/// Default alignment matching modern x86-64 and ARM64 cache lines (and AVX-512 vectors).
pub const CACHE_LINE_ALIGN: usize = 64;

/// Owned, cache-line aligned raw byte buffer.
///
/// Never panics on allocation failure; returns `Err(DeviceError::OutOfMemory)` instead.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: AlignedBuffer uniquely owns its heap allocation with no thread-local affinity.
unsafe impl Send for AlignedBuffer {}
// SAFETY: Shared references only allow immutable reading of owned memory.
unsafe impl Sync for AlignedBuffer {}

impl std::fmt::Debug for AlignedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedBuffer")
            .field("len", &self.len)
            .field("align", &self.align)
            .finish()
    }
}

impl AlignedBuffer {
    /// Allocates a zero-initialized buffer of `len` bytes aligned to `CACHE_LINE_ALIGN` (64 bytes).
    pub fn alloc_zeroed(len: usize) -> Result<Self, DeviceError> {
        Self::alloc_zeroed_aligned(len, CACHE_LINE_ALIGN)
    }

    /// Allocates a zero-initialized buffer of `len` bytes with explicit power-of-two alignment.
    pub fn alloc_zeroed_aligned(len: usize, align: usize) -> Result<Self, DeviceError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(DeviceError::InvalidAlignment(align));
        }
        if len == 0 {
            return Ok(Self {
                // Even an empty slice may be cast to a more strictly aligned element
                // type. No allocation is dereferenced or freed for this sentinel.
                ptr: NonNull::new(std::ptr::without_provenance_mut(align))
                    .expect("validated nonzero alignment"),
                len: 0,
                align,
            });
        }
        let layout = Layout::from_size_align(len, align).map_err(|_| DeviceError::OutOfMemory {
            requested_bytes: len,
        })?;
        // SAFETY: `layout.size() > 0` and alignment is a valid power of two checked above.
        let raw = unsafe { alloc::alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(DeviceError::OutOfMemory {
                requested_bytes: len,
            });
        };
        Ok(Self { ptr, len, align })
    }

    /// Allocates a 64-byte aligned buffer initialized from an `f32` slice.
    pub fn from_f32_slice(data: &[f32]) -> Result<Self, DeviceError> {
        let byte_len = std::mem::size_of_val(data);
        let mut buf = Self::alloc_zeroed(byte_len)?;
        if !data.is_empty() {
            buf.as_f32_slice_mut()?.copy_from_slice(data);
        }
        Ok(buf)
    }

    /// Allocates a 64-byte aligned buffer initialized from raw bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self, DeviceError> {
        let mut buf = Self::alloc_zeroed(data.len())?;
        if !data.is_empty() {
            buf.as_bytes_mut().copy_from_slice(data);
        }
        Ok(buf)
    }

    /// Returns buffer size in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns true if the buffer has zero bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns alignment in bytes.
    #[must_use]
    pub const fn align(&self) -> usize {
        self.align
    }

    /// Returns raw immutable byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized bytes for the lifetime of `&self`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns raw mutable byte slice.
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is uniquely owned and valid for `self.len` initialized bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Views the buffer as `&[f32]`, checking alignment and byte length divisibility.
    pub fn as_f32_slice(&self) -> Result<&[f32], DeviceError> {
        if self.len == 0 {
            return Ok(&[]);
        }
        if !self.len.is_multiple_of(std::mem::size_of::<f32>())
            || !(self.ptr.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
        {
            return Err(DeviceError::InvalidAlignment(self.align));
        }
        let count = self.len / std::mem::size_of::<f32>();
        // SAFETY: Pointer is properly aligned for `f32`, initialized (zeroed or copied bytes are
        // valid bit patterns for `f32`), and within the owned allocation of `self.len` bytes.
        Ok(unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast::<f32>(), count) })
    }

    /// Views the buffer as `&mut [f32]`, checking alignment and byte length divisibility.
    pub fn as_f32_slice_mut(&mut self) -> Result<&mut [f32], DeviceError> {
        if self.len == 0 {
            return Ok(&mut []);
        }
        if !self.len.is_multiple_of(std::mem::size_of::<f32>())
            || !(self.ptr.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
        {
            return Err(DeviceError::InvalidAlignment(self.align));
        }
        let count = self.len / std::mem::size_of::<f32>();
        // SAFETY: Exclusively owned allocation, properly aligned and sized for `count` `f32` values.
        Ok(unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<f32>(), count) })
    }

    /// Attempts to clone the buffer, returning `Err(DeviceError::OutOfMemory)` on allocation failure.
    pub fn try_clone(&self) -> Result<Self, DeviceError> {
        let mut copy = Self::alloc_zeroed_aligned(self.len, self.align)?;
        copy.as_bytes_mut().copy_from_slice(self.as_bytes());
        Ok(copy)
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if self.len > 0
            && let Ok(layout) = Layout::from_size_align(self.len, self.align)
        {
            // SAFETY: `self.ptr` was allocated with this exact `layout` via `std::alloc`.
            unsafe {
                alloc::dealloc(self.ptr.as_ptr(), layout);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buffer_alignment_and_roundtrip() {
        let data = [1.0f32, -2.5, 3.25, 42.0];
        let buf = AlignedBuffer::from_f32_slice(&data).unwrap();
        assert_eq!(buf.len(), 16);
        assert_eq!((buf.as_bytes().as_ptr() as usize) % CACHE_LINE_ALIGN, 0);
        assert_eq!(buf.as_f32_slice().unwrap(), &data);

        let cloned = buf.try_clone().unwrap();
        assert_eq!(cloned.as_f32_slice().unwrap(), &data);
    }

    #[test]
    fn aligned_buffer_rejects_bad_alignment() {
        assert!(AlignedBuffer::alloc_zeroed_aligned(64, 3).is_err());
        assert!(AlignedBuffer::alloc_zeroed_aligned(64, 0).is_err());
    }
}
