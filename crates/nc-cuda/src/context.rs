//! RAII CUDA context, asynchronous stream, and hardware timing event wrappers.

use std::ptr;
use std::sync::Arc;

use nc_core::DeviceError;

use crate::device::CudaDevice;
use crate::driver::{
    CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CuContext, CuEvent, CuStream, CudaDriver, check_cu,
};

#[derive(Debug)]
struct CudaContextInner {
    device: CudaDevice,
    raw_ctx: CuContext,
}

// SAFETY: CUDA primary contexts are thread-safe when bound via `cuCtxSetCurrent` before driver calls.
unsafe impl Send for CudaContextInner {}
// SAFETY: Primary context lifetime is managed by `Arc` and released only when the last reference drops.
unsafe impl Sync for CudaContextInner {}

impl Drop for CudaContextInner {
    fn drop(&mut self) {
        if let Ok(drv) = CudaDriver::load() {
            // SAFETY: Matches `cuDevicePrimaryCtxRetain` called during `CudaContext::new`.
            let _ = unsafe { (drv.cuDevicePrimaryCtxRelease_v2)(self.device.raw_handle) };
        }
    }
}

/// Reference-counted RAII CUDA context retaining the device's primary context.
#[derive(Debug, Clone)]
pub struct CudaContext {
    inner: Arc<CudaContextInner>,
}

impl CudaContext {
    /// Retains and binds the primary CUDA context for `device`.
    pub fn new(device: CudaDevice) -> Result<Self, DeviceError> {
        let drv = CudaDriver::load()?;
        let mut raw_ctx: CuContext = ptr::null_mut();
        // SAFETY: `raw_ctx` is writable and `device.raw_handle` is a valid CUdevice.
        check_cu(
            unsafe { (drv.cuDevicePrimaryCtxRetain)(&mut raw_ctx, device.raw_handle) },
            "cuDevicePrimaryCtxRetain",
        )?;
        // SAFETY: `raw_ctx` was just retained by the CUDA driver.
        check_cu(unsafe { (drv.cuCtxSetCurrent)(raw_ctx) }, "cuCtxSetCurrent")?;
        Ok(Self {
            inner: Arc::new(CudaContextInner { device, raw_ctx }),
        })
    }

    /// Binds this CUDA context to the calling OS thread (must be called before thread-local driver ops).
    pub fn make_current(&self) -> Result<(), DeviceError> {
        let drv = CudaDriver::load()?;
        // SAFETY: `self.inner.raw_ctx` remains alive while `self` is borrowed.
        check_cu(
            unsafe { (drv.cuCtxSetCurrent)(self.inner.raw_ctx) },
            "cuCtxSetCurrent",
        )
    }

    /// Blocks until all work submitted to this context completes.
    pub fn synchronize(&self) -> Result<(), DeviceError> {
        self.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: Context is current on this thread.
        check_cu(unsafe { (drv.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }

    /// Queries live `(free_vram_bytes, total_vram_bytes)` on this device.
    pub fn memory_info(&self) -> Result<(u64, u64), DeviceError> {
        self.make_current()?;
        let drv = CudaDriver::load()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        // SAFETY: Context is current and pointers are valid stack locals.
        check_cu(
            unsafe { (drv.cuMemGetInfo_v2)(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free as u64, total as u64))
    }

    /// Returns device metadata associated with this context.
    #[must_use]
    pub fn device(&self) -> &CudaDevice {
        &self.inner.device
    }
}

/// RAII non-blocking CUDA execution stream.
#[derive(Debug)]
pub struct CudaStream {
    ctx: CudaContext,
    raw: CuStream,
}

// SAFETY: CUDA stream handles may be used across threads once the associated context is current.
unsafe impl Send for CudaStream {}
// SAFETY: Stream submission is serialized by the CUDA driver runtime.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Creates a new non-blocking CUDA stream bound to `ctx` (compatible with CUDA Graph capture).
    pub fn new(ctx: CudaContext) -> Result<Self, DeviceError> {
        ctx.make_current()?;
        let drv = CudaDriver::load()?;
        let mut raw: CuStream = ptr::null_mut();
        // CU_STREAM_NON_BLOCKING (1) is required so CUDA Graph capture on this stream never
        // implicitly synchronizes with Legacy Stream 0 (which causes CUDA_ERROR_STREAM_CAPTURE_IMPLICIT).
        // SAFETY: Context is current and `raw` is writable.
        check_cu(
            unsafe { (drv.cuStreamCreate)(&mut raw, crate::driver::CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(Self { ctx, raw })
    }

    /// Returns raw CUDA stream handle.
    #[must_use]
    pub const fn raw(&self) -> CuStream {
        self.raw
    }

    /// Returns associated context.
    #[must_use]
    pub const fn context(&self) -> &CudaContext {
        &self.ctx
    }

    /// Waits for all operations queued on this stream to complete.
    pub fn synchronize(&self) -> Result<(), DeviceError> {
        self.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `self.raw` is a live CUstream owned by `self`.
        check_cu(
            unsafe { (drv.cuStreamSynchronize)(self.raw) },
            "cuStreamSynchronize",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok()
            && let Ok(drv) = CudaDriver::load()
        {
            // SAFETY: Matches `cuStreamCreate` in `CudaStream::new`.
            let _ = unsafe { (drv.cuStreamDestroy_v2)(self.raw) };
        }
    }
}

/// RAII CUDA event for GPU synchronization and hardware-accurate kernel timing.
#[derive(Debug)]
pub struct CudaEvent {
    ctx: CudaContext,
    raw: CuEvent,
    timing_enabled: bool,
}

// SAFETY: CUDA event handles are opaque driver objects valid across threads with context current.
unsafe impl Send for CudaEvent {}
// SAFETY: Event queries are thread-safe in the CUDA driver.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Creates a new CUDA event (with hardware timing enabled when `enable_timing == true`).
    pub fn new(ctx: CudaContext, enable_timing: bool) -> Result<Self, DeviceError> {
        ctx.make_current()?;
        let drv = CudaDriver::load()?;
        let mut raw: CuEvent = ptr::null_mut();
        let flags = if enable_timing {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        // SAFETY: Context is current and `raw` is writable.
        check_cu(
            unsafe { (drv.cuEventCreate)(&mut raw, flags) },
            "cuEventCreate",
        )?;
        Ok(Self {
            ctx,
            raw,
            timing_enabled: enable_timing,
        })
    }

    /// Records this event into `stream`.
    pub fn record(&self, stream: &CudaStream) -> Result<(), DeviceError> {
        self.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: Both event and stream are live handles belonging to the same context.
        check_cu(
            unsafe { (drv.cuEventRecord)(self.raw, stream.raw()) },
            "cuEventRecord",
        )
    }

    /// Blocks the calling thread until this event completes.
    pub fn synchronize(&self) -> Result<(), DeviceError> {
        self.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: `self.raw` is a live CUevent.
        check_cu(
            unsafe { (drv.cuEventSynchronize)(self.raw) },
            "cuEventSynchronize",
        )
    }

    /// Computes hardware-measured elapsed time in milliseconds between `start` and `end`.
    pub fn elapsed_ms(start: &Self, end: &Self) -> Result<f32, DeviceError> {
        if !start.timing_enabled || !end.timing_enabled {
            return Err(DeviceError::BackendFailure(
                "CudaEvent::elapsed_ms requires events created with enable_timing=true".into(),
            ));
        }
        start.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        let mut ms: f32 = 0.0;
        // SAFETY: Both events are live and recorded with timing enabled.
        check_cu(
            unsafe { (drv.cuEventElapsedTime)(&mut ms, start.raw, end.raw) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok()
            && let Ok(drv) = CudaDriver::load()
        {
            // SAFETY: Matches `cuEventCreate` in `CudaEvent::new`.
            let _ = unsafe { (drv.cuEventDestroy_v2)(self.raw) };
        }
    }
}
