//! GPU memory management: RAII [`CudaBuffer`], [`CudaAllocator`] with VRAM budget accounting,
//! and reusable [`CudaMemoryPool`].

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ns_core::DeviceError;

use crate::context::{CudaContext, CudaStream};
use crate::driver::{CuDevicePtr, CudaDriver, check_cu};

#[cfg(test)]
#[path = "allocator_budget_tests.rs"]
mod allocator_budget_tests;

/// Allocator-local payload bytes, not total process or driver VRAM (contexts, libraries, etc.).
/// Failed/unconfirmed frees stay charged conservatively.
#[derive(Debug, Clone, Copy, Default)]
pub struct CudaMemoryStats {
    pub allocated_bytes: u64,
    pub peak_bytes: u64,
    pub pooled_bytes: u64,
    pub budget_bytes: Option<u64>,
}

/// GPU memory allocator tracking live/peak VRAM usage and enforcing optional VRAM budgets.
#[derive(Debug)]
pub struct CudaAllocator {
    ctx: CudaContext,
    // Live allocations and in-flight requests; pending or failed allocations never inflate
    // allocated_bytes or peak_bytes.
    charged_bytes: AtomicU64,
    allocated_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    budget_bytes: Option<u64>,
}

/// Roll back admission unless a successful driver allocation takes over the charge.
struct PendingCharge<'a> {
    charged: &'a AtomicU64,
    bytes: u64,
}

impl<'a> PendingCharge<'a> {
    fn new(charged: &'a AtomicU64, bytes: usize, cap: Option<u64>) -> Result<Self, DeviceError> {
        let requested = bytes as u64;
        let limit = cap.unwrap_or(u64::MAX);
        // A CAS loop works on the project's Rust 1.89 MSRV and avoids the
        // deprecated fetch_update alias in newer compilers.
        let mut current = charged.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(requested)
                .filter(|&value| value <= limit)
                .ok_or(DeviceError::OutOfMemory {
                    requested_bytes: bytes,
                })?;
            match charged.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        Ok(Self {
            charged,
            bytes: requested,
        })
    }

    fn commit(mut self) {
        self.bytes = 0;
    }
}

impl Drop for PendingCharge<'_> {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.charged.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

impl CudaAllocator {
    /// Bounds the requested payload of this allocator, not other allocators or driver overhead.
    #[must_use]
    pub fn new(ctx: CudaContext, budget_bytes: Option<u64>) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            charged_bytes: AtomicU64::new(0),
            allocated_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            budget_bytes,
        })
    }

    /// Allocates an uninitialized GPU device buffer of `byte_len` bytes (aligned to 256B by CUDA).
    pub fn alloc(self: &Arc<Self>, byte_len: usize) -> Result<CudaBuffer, DeviceError> {
        if byte_len == 0 {
            return Ok(CudaBuffer {
                allocator: Arc::clone(self),
                ptr: 0,
                byte_len: 0,
            });
        }
        let req = byte_len as u64;
        let charge = PendingCharge::new(&self.charged_bytes, byte_len, self.budget_bytes)?;

        self.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: Context is current; `ptr` receives the allocated GPU virtual address.
        let rc = unsafe { (drv.cuMemAlloc_v2)(&mut ptr, byte_len) };
        if rc != crate::driver::CUDA_SUCCESS {
            return Err(if rc == crate::driver::CUDA_ERROR_OUT_OF_MEMORY {
                DeviceError::OutOfMemory {
                    requested_bytes: byte_len,
                }
            } else {
                check_cu(rc, "cuMemAlloc_v2").unwrap_err()
            });
        }

        let new_cur = self.allocated_bytes.fetch_add(req, Ordering::AcqRel) + req;
        self.peak_bytes.fetch_max(new_cur, Ordering::AcqRel);
        charge.commit();

        Ok(CudaBuffer {
            allocator: Arc::clone(self),
            ptr,
            byte_len,
        })
    }

    /// Allocates a zero-initialized GPU buffer of `byte_len` bytes.
    pub fn alloc_zeroed(self: &Arc<Self>, byte_len: usize) -> Result<CudaBuffer, DeviceError> {
        let mut buf = self.alloc(byte_len)?;
        buf.zero_sync()?;
        Ok(buf)
    }

    /// Allocates a GPU buffer and uploads `bytes` synchronously from host memory.
    pub fn upload_bytes(self: &Arc<Self>, bytes: &[u8]) -> Result<CudaBuffer, DeviceError> {
        let mut buf = self.alloc(bytes.len())?;
        buf.copy_from_host_bytes(bytes)?;
        Ok(buf)
    }

    /// Allocates a GPU buffer and uploads `f32` slice synchronously from host memory.
    pub fn upload_f32(self: &Arc<Self>, vals: &[f32]) -> Result<CudaBuffer, DeviceError> {
        let byte_len = vals.len() * 4;
        let mut buf = self.alloc(byte_len)?;
        buf.copy_from_host_f32(vals)?;
        Ok(buf)
    }

    /// Allocates a GPU buffer and uploads `u32` slice synchronously from host memory.
    pub fn upload_u32(self: &Arc<Self>, vals: &[u32]) -> Result<CudaBuffer, DeviceError> {
        let byte_len = vals.len() * 4;
        let mut buf = self.alloc(byte_len)?;
        buf.copy_from_host_u32(vals)?;
        Ok(buf)
    }

    /// Returns current VRAM statistics tracked by this allocator.
    #[must_use]
    pub fn stats(&self) -> CudaMemoryStats {
        CudaMemoryStats {
            allocated_bytes: self.allocated_bytes.load(Ordering::Acquire),
            peak_bytes: self.peak_bytes.load(Ordering::Acquire),
            pooled_bytes: 0,
            budget_bytes: self.budget_bytes,
        }
    }

    /// Returns associated CUDA context.
    #[must_use]
    pub const fn context(&self) -> &CudaContext {
        &self.ctx
    }

    fn record_free(&self, byte_len: usize) {
        // Preserve allocated_bytes <= charged_bytes even during concurrent operations.
        self.allocated_bytes
            .fetch_sub(byte_len as u64, Ordering::AcqRel);
        self.charged_bytes
            .fetch_sub(byte_len as u64, Ordering::AcqRel);
    }
}

/// RAII owned GPU device memory allocation (automatically freed via `cuMemFree_v2` on Drop).
#[derive(Debug)]
pub struct CudaBuffer {
    allocator: Arc<CudaAllocator>,
    ptr: CuDevicePtr,
    byte_len: usize,
}

// SAFETY: `CUdeviceptr` is a GPU address valid from any host thread with the context bound.
unsafe impl Send for CudaBuffer {}
// SAFETY: Concurrent mutation requires `&mut CudaBuffer`; immutable reads are safe.
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    /// Returns raw 64-bit CUDA device pointer (`0` for empty buffers).
    #[must_use]
    pub const fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Returns buffer size in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns number of `f32` elements (`byte_len / 4`).
    #[must_use]
    pub const fn f32_len(&self) -> usize {
        self.byte_len / 4
    }

    /// Zeroes the entire buffer synchronously.
    pub fn zero_sync(&mut self) -> Result<(), DeviceError> {
        if self.byte_len == 0 {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `self.ptr` owns `self.byte_len` bytes on device.
        check_cu(
            unsafe { (drv.cuMemsetD8_v2)(self.ptr, 0, self.byte_len) },
            "cuMemsetD8_v2",
        )?;
        // SAFETY: Ensure Legacy Stream 0 memset completes before non-blocking streams read `self.ptr`.
        check_cu(
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(legacy0)",
        )
    }

    /// Zeroes the buffer asynchronously on `stream`.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), DeviceError> {
        if self.byte_len == 0 {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `self.ptr` owns `self.byte_len` bytes on device; stream is live.
        check_cu(
            unsafe { (drv.cuMemsetD8Async)(self.ptr, 0, self.byte_len, stream.raw()) },
            "cuMemsetD8Async",
        )
    }

    /// Copies `u32` slice synchronously from host to device.
    pub fn copy_from_host_u32(&mut self, src: &[u32]) -> Result<(), DeviceError> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `u32` has no padding bytes and aligns cleanly to a `u8` byte slice.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
        };
        self.copy_from_host_bytes(bytes)
    }

    /// Copies `u32` slice asynchronously from host to device on `stream`.
    pub fn copy_from_host_u32_async(
        &mut self,
        src: &[u32],
        stream: &CudaStream,
    ) -> Result<(), DeviceError> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `u32` has no padding bytes and aligns cleanly to a `u8` byte slice.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
        };
        self.copy_from_host_bytes_async(bytes, stream)
    }

    /// Copies `byte_len` bytes asynchronously from a page-locked [`PinnedHostBuffer`] to device on `stream`.
    pub fn copy_from_pinned_async(
        &mut self,
        src: &PinnedHostBuffer,
        byte_len: usize,
        stream: &CudaStream,
    ) -> Result<(), DeviceError> {
        if byte_len > self.byte_len || byte_len > src.byte_len() {
            return Err(DeviceError::BackendFailure(format!(
                "pinned async H2D overflow: copy {} B, src {} B, dst {} B",
                byte_len,
                src.byte_len(),
                self.byte_len
            )));
        }
        if byte_len == 0 {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `src.as_ptr()` is valid page-locked/host memory for `byte_len` bytes,
        // `self.ptr` owns at least `byte_len` bytes, and `stream` is live.
        check_cu(
            unsafe {
                (drv.cuMemcpyHtoDAsync_v2)(
                    self.ptr,
                    src.as_ptr().cast::<c_void>(),
                    byte_len,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2(pinned)",
        )
    }

    /// Copies `src` bytes synchronously from host to device (`src.len() <= self.byte_len`),
    /// ensuring the DMA write is globally visible to non-blocking streams before returning.
    pub fn copy_from_host_bytes(&mut self, src: &[u8]) -> Result<(), DeviceError> {
        if src.len() > self.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "H2D copy overflow: src {} bytes > dst {} bytes",
                src.len(),
                self.byte_len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `src` is valid for `src.len()` bytes and `self.ptr` has at least `src.len()` bytes.
        check_cu(
            unsafe { (drv.cuMemcpyHtoD_v2)(self.ptr, src.as_ptr().cast::<c_void>(), src.len()) },
            "cuMemcpyHtoD_v2",
        )?;
        // Synchronize Legacy Stream 0 so pageable H2D staging DMA finishes before any
        // `CU_STREAM_NON_BLOCKING` stream reads `self.ptr`.
        // SAFETY: Context is current; null stream refers to Legacy Stream 0.
        check_cu(
            unsafe { (drv.cuStreamSynchronize)(std::ptr::null_mut()) },
            "cuStreamSynchronize(legacy0)",
        )
    }

    /// Copies `src` bytes asynchronously from host to device on `stream`.
    pub fn copy_from_host_bytes_async(
        &mut self,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), DeviceError> {
        if src.len() > self.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "async H2D copy overflow: src {} bytes > dst {} bytes",
                src.len(),
                self.byte_len
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `src` and `self.ptr` bounds verified above.
        check_cu(
            unsafe {
                (drv.cuMemcpyHtoDAsync_v2)(
                    self.ptr,
                    src.as_ptr().cast::<c_void>(),
                    src.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    /// Copies `src` f32 slice synchronously from host to device.
    pub fn copy_from_host_f32(&mut self, src: &[f32]) -> Result<(), DeviceError> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `f32` has no padding bytes and aligns cleanly to a `u8` slice.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
        };
        self.copy_from_host_bytes(bytes)
    }

    /// Copies `dst.len() * 4` bytes synchronously from device to host `dst`.
    pub fn copy_to_host_f32(&self, dst: &mut [f32]) -> Result<(), DeviceError> {
        let nbytes = dst.len() * 4;
        if nbytes > self.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "D2H f32 overflow: dst {nbytes} bytes > src {} bytes",
                self.byte_len
            )));
        }
        if nbytes == 0 {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `dst` is writable for `nbytes` bytes; `self.ptr` has at least `nbytes` bytes.
        check_cu(
            unsafe { (drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast::<c_void>(), self.ptr, nbytes) },
            "cuMemcpyDtoH_v2(f32)",
        )
    }

    /// Copies `dst.len()` bytes synchronously from device to host.
    pub fn copy_to_host_bytes(&self, dst: &mut [u8]) -> Result<(), DeviceError> {
        if dst.len() > self.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "D2H overflow: dst {} bytes > src {} bytes",
                dst.len(),
                self.byte_len
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: Bounds validated above.
        check_cu(
            unsafe {
                (drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast::<c_void>(), self.ptr, dst.len())
            },
            "cuMemcpyDtoH_v2",
        )
    }

    /// Copies `nbytes` synchronously from another GPU buffer `src` into `self`.
    pub fn copy_from_device(&mut self, src: &Self, nbytes: usize) -> Result<(), DeviceError> {
        if nbytes > self.byte_len || nbytes > src.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "D2D copy overflow: requested {nbytes}, src={}, dst={}",
                src.byte_len, self.byte_len
            )));
        }
        if nbytes == 0 {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: Both device pointers are valid for at least `nbytes`.
        check_cu(
            unsafe { (drv.cuMemcpyDtoD_v2)(self.ptr, src.ptr, nbytes) },
            "cuMemcpyDtoD_v2",
        )
    }

    /// Copies `nbytes` asynchronously on `stream` from `src` into `self`.
    pub fn copy_from_device_async(
        &mut self,
        src: &Self,
        nbytes: usize,
        stream: &CudaStream,
    ) -> Result<(), DeviceError> {
        if nbytes > self.byte_len || nbytes > src.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "async D2D copy overflow: requested {nbytes}, src={}, dst={}",
                src.byte_len, self.byte_len
            )));
        }
        if nbytes == 0 {
            return Ok(());
        }
        self.allocator.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: Both device pointers are valid for at least `nbytes` on the same context.
        check_cu(
            unsafe { (drv.cuMemcpyDtoDAsync_v2)(self.ptr, src.ptr, nbytes, stream.raw()) },
            "cuMemcpyDtoDAsync_v2",
        )
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if self.allocator.ctx.make_current().is_ok()
                && let Ok(drv) = CudaDriver::load()
            {
                // SAFETY: `self.ptr` was returned by `cuMemAlloc_v2` and is freed exactly once on Drop.
                let rc = unsafe { (drv.cuMemFree_v2)(self.ptr) };
                // A failed/unconfirmed free must not re-open the budget to other threads.
                if rc == crate::driver::CUDA_SUCCESS {
                    self.allocator.record_free(self.byte_len);
                }
            }
            self.ptr = 0;
        }
    }
}

/// Reusable GPU VRAM buffer pool avoiding repeated `cuMemAlloc_v2` / `cuMemFree_v2` driver calls.
#[derive(Debug)]
pub struct CudaMemoryPool {
    allocator: Arc<CudaAllocator>,
    cache: Mutex<PoolCache>,
    max_pooled_bytes: usize,
}

#[derive(Debug, Default)]
struct PoolCache {
    buckets: BTreeMap<usize, Vec<CudaBuffer>>,
    bytes: usize,
}

impl CudaMemoryPool {
    /// Creates a VRAM pool backed by `allocator` caching up to `max_pooled_bytes`.
    #[must_use]
    pub fn new(allocator: Arc<CudaAllocator>, max_pooled_bytes: usize) -> Self {
        Self {
            allocator,
            cache: Mutex::new(PoolCache::default()),
            max_pooled_bytes,
        }
    }

    /// Acquires a buffer of at least `min_bytes` (reusing a cached allocation if available).
    pub fn acquire(&self, min_bytes: usize) -> Result<CudaBuffer, DeviceError> {
        let bucket_size =
            min_bytes
                .max(256)
                .checked_next_power_of_two()
                .ok_or(DeviceError::OutOfMemory {
                    requested_bytes: min_bytes,
                })?;
        if let Ok(mut cache) = self.cache.lock()
            && let Some(list) = cache.buckets.get_mut(&bucket_size)
            && let Some(buf) = list.pop()
        {
            cache.bytes -= buf.byte_len();
            return Ok(buf);
        }
        self.allocator.alloc(bucket_size)
    }

    /// Caches reusable same-allocator buffers within the cache cap. Without stream provenance,
    /// wait for previous device uses before offering the buffer to another caller.
    /// Synchronization failures drop rather than cache the buffer.
    pub fn release(&self, buf: CudaBuffer) {
        let sz = buf.byte_len();
        if sz >= 256
            && sz.is_power_of_two()
            && sz <= self.max_pooled_bytes
            && Arc::ptr_eq(&buf.allocator, &self.allocator)
            && self.allocator.ctx.synchronize().is_ok()
            && let Ok(mut cache) = self.cache.lock()
            && cache.bytes <= self.max_pooled_bytes - sz
        {
            cache.buckets.entry(sz).or_default().push(buf);
            cache.bytes += sz;
        }
    }

    /// Frees all cached buffers back to the CUDA driver.
    pub fn clear(&self) {
        let detached = self
            .cache
            .lock()
            .ok()
            .map(|mut cache| std::mem::take(&mut *cache));
        // Driver frees may block; no pool mutex is held here.
        drop(detached);
    }

    /// Returns combined allocator + pool statistics.
    #[must_use]
    pub fn stats(&self) -> CudaMemoryStats {
        let cache = self.cache.lock().ok();
        CudaMemoryStats {
            pooled_bytes: cache.as_ref().map_or(0, |cache| cache.bytes as u64),
            ..self.allocator.stats()
        }
    }
}

/// RAII Page-Locked (Pinned) Host Memory Buffer (`cuMemHostAlloc` / `cuMemFreeHost`),
/// enabling true non-blocking PCIe DMA transfers via `cuMemcpyHtoDAsync_v2`.
/// Falls back cleanly to heap-backed host memory if `cuMemHostAlloc` is unavailable.
#[derive(Debug)]
pub struct PinnedHostBuffer {
    ctx: CudaContext,
    ptr: *mut u8,
    byte_len: usize,
    is_cuda_pinned: bool,
    fallback_vec: Option<Vec<u8>>,
}

// SAFETY: Page-locked host memory allocated by CUDA is globally addressable from any CPU thread.
unsafe impl Send for PinnedHostBuffer {}
// SAFETY: Shared read access is safe; mutation requires `&mut PinnedHostBuffer`.
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Allocates `byte_len` bytes of page-locked host memory bound to `ctx`.
    pub fn new(ctx: CudaContext, byte_len: usize) -> Result<Self, DeviceError> {
        let alloc_len = byte_len.max(4);
        ctx.make_current()?;
        let drv = CudaDriver::load()?;
        if let Some(alloc_fn) = drv.cuMemHostAlloc {
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: `raw` is a valid out-pointer; flags = 0 (portable default page-locked memory).
            let rc = unsafe { alloc_fn(&mut raw, alloc_len, 0) };
            if rc == crate::driver::CUDA_SUCCESS && !raw.is_null() {
                // SAFETY: `raw` was just allocated for `alloc_len` writable bytes.
                unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, alloc_len) };
                return Ok(Self {
                    ctx,
                    ptr: raw.cast::<u8>(),
                    byte_len: alloc_len,
                    is_cuda_pinned: true,
                    fallback_vec: None,
                });
            }
        }
        let mut fallback = vec![0u8; alloc_len];
        let ptr = fallback.as_mut_ptr();
        Ok(Self {
            ctx,
            ptr,
            byte_len: alloc_len,
            is_cuda_pinned: false,
            fallback_vec: Some(fallback),
        })
    }

    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        self.is_cuda_pinned
    }

    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` owns `self.byte_len` initialized bytes for lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.byte_len) }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` guarantees unique access to `self.byte_len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.byte_len) }
    }

    /// Copies a `u32` slice into the beginning of this pinned host buffer.
    pub fn write_u32(&mut self, src: &[u32]) -> Result<usize, DeviceError> {
        let n_bytes = std::mem::size_of_val(src);
        if n_bytes > self.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "PinnedHostBuffer::write_u32 overflow: {n_bytes} > {}",
                self.byte_len
            )));
        }
        if n_bytes > 0 {
            // SAFETY: `u32` has no padding bytes and `n_bytes <= self.byte_len`.
            let src_b = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), n_bytes) };
            self.as_mut_slice()[..n_bytes].copy_from_slice(src_b);
        }
        Ok(n_bytes)
    }

    /// Copies an `i32` slice into the beginning of this pinned host buffer.
    pub fn write_i32(&mut self, src: &[i32]) -> Result<usize, DeviceError> {
        let n_bytes = std::mem::size_of_val(src);
        if n_bytes > self.byte_len {
            return Err(DeviceError::BackendFailure(format!(
                "PinnedHostBuffer::write_i32 overflow: {n_bytes} > {}",
                self.byte_len
            )));
        }
        if n_bytes > 0 {
            // SAFETY: `i32` has no padding bytes and `n_bytes <= self.byte_len`.
            let src_b = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), n_bytes) };
            self.as_mut_slice()[..n_bytes].copy_from_slice(src_b);
        }
        Ok(n_bytes)
    }

    /// Writes a single `f32` scalar at offset 0 of this pinned host buffer.
    pub fn write_f32_scalar(&mut self, val: f32) -> Result<(), DeviceError> {
        if self.byte_len < 4 {
            return Err(DeviceError::BackendFailure(
                "PinnedHostBuffer too small for f32".into(),
            ));
        }
        self.as_mut_slice()[..4].copy_from_slice(&val.to_ne_bytes());
        Ok(())
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if self.is_cuda_pinned
            && !self.ptr.is_null()
            && self.ctx.make_current().is_ok()
            && let Ok(drv) = CudaDriver::load()
            && let Some(free_fn) = drv.cuMemFreeHost
        {
            // SAFETY: Matches `cuMemHostAlloc` in `PinnedHostBuffer::new`.
            let _ = unsafe { free_fn(self.ptr.cast::<c_void>()) };
        }
        let _ = self.fallback_vec.take();
    }
}
