//! Preallocated bump scratch arena for zero-heap-allocation temporary compute buffers.

use nc_core::DeviceError;

use crate::aligned::{AlignedBuffer, CACHE_LINE_ALIGN};

/// Reusable bump allocator backed by a single 64-byte aligned buffer.
#[derive(Debug)]
pub struct ScratchArena {
    buf: AlignedBuffer,
    cursor: usize,
    high_water_mark: usize,
}

impl ScratchArena {
    /// Creates a new scratch arena with fixed byte capacity.
    pub fn with_capacity(capacity_bytes: usize) -> Result<Self, DeviceError> {
        let buf = AlignedBuffer::alloc_zeroed(capacity_bytes)?;
        Ok(Self {
            buf,
            cursor: 0,
            high_water_mark: 0,
        })
    }

    /// Resets the arena cursor to zero without deallocating backing memory.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Returns total capacity in bytes.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Returns currently allocated bytes since last `reset()`.
    #[must_use]
    pub const fn used(&self) -> usize {
        self.cursor
    }

    /// Returns peak bytes ever used across resets.
    #[must_use]
    pub const fn high_water_mark(&self) -> usize {
        self.high_water_mark
    }

    /// Allocates an aligned mutable byte slice from the arena without heap allocation.
    pub fn alloc_bytes(&mut self, len: usize, align: usize) -> Result<&mut [u8], DeviceError> {
        if align == 0 || !align.is_power_of_two() || align > CACHE_LINE_ALIGN {
            return Err(DeviceError::InvalidAlignment(align));
        }
        let mask = align - 1;
        let aligned_start =
            self.cursor
                .checked_add(mask)
                .map(|v| v & !mask)
                .ok_or(DeviceError::OutOfMemory {
                    requested_bytes: len,
                })?;
        let end = aligned_start
            .checked_add(len)
            .ok_or(DeviceError::OutOfMemory {
                requested_bytes: len,
            })?;
        if end > self.buf.len() {
            return Err(DeviceError::OutOfMemory {
                requested_bytes: len,
            });
        }
        self.cursor = end;
        if end > self.high_water_mark {
            self.high_water_mark = end;
        }
        Ok(&mut self.buf.as_bytes_mut()[aligned_start..end])
    }

    /// Allocates a 64-byte aligned mutable `f32` slice of length `count` from the arena.
    pub fn alloc_f32(&mut self, count: usize) -> Result<&mut [f32], DeviceError> {
        let byte_len = count.checked_mul(4).ok_or(DeviceError::OutOfMemory {
            requested_bytes: usize::MAX,
        })?;
        let slice = self.alloc_bytes(byte_len, CACHE_LINE_ALIGN)?;
        // SAFETY: `self.buf` base is 64-byte aligned and `aligned_start` is a multiple of 64,
        // so `slice.as_mut_ptr()` is 64-byte aligned (>= 4-byte `f32` alignment) and holds
        // `count * 4` initialized bytes.
        let floats =
            unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), count) };
        Ok(floats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_arena_reuses_without_reallocation() {
        let mut arena = ScratchArena::with_capacity(1024).unwrap();
        {
            let a = arena.alloc_f32(16).unwrap();
            a.fill(1.0);
        }
        let used_first = arena.used();
        assert_eq!(used_first, 64);
        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.high_water_mark(), 64);
        let b = arena.alloc_f32(32).unwrap();
        assert_eq!(b.len(), 32);
        assert_eq!(arena.high_water_mark(), 128);
    }
}
