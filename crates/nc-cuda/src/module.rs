//! RAII CUDA PTX module JIT loader (`cuModuleLoadDataEx`) and typed kernel launch wrapper.

use std::ffi::{c_uint, c_void};
use std::ptr;
use std::sync::Arc;

use nc_core::DeviceError;

use crate::context::{CudaContext, CudaStream};
use crate::driver::{
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CuFunction, CuModule, CudaDriver, check_cu,
};

#[derive(Debug)]
struct CudaModuleInner {
    ctx: CudaContext,
    raw: CuModule,
}

// SAFETY: CUDA modules are immutable compiled kernel collections bound to a context.
unsafe impl Send for CudaModuleInner {}
// SAFETY: Concurrent kernel lookups and launches from a loaded module are thread-safe.
unsafe impl Sync for CudaModuleInner {}

impl Drop for CudaModuleInner {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok()
            && let Ok(drv) = CudaDriver::load()
        {
            // SAFETY: Matches `cuModuleLoadDataEx` in `CudaModule::from_ptx`.
            let _ = unsafe { (drv.cuModuleUnload)(self.raw) };
        }
    }
}

/// Reference-counted RAII CUDA module compiled at runtime by the NVIDIA driver PTX JIT.
#[derive(Debug, Clone)]
pub struct CudaModule {
    inner: Arc<CudaModuleInner>,
}

impl CudaModule {
    /// Compiles and loads null-terminated PTX source directly through `nvcuda.dll` / `libcuda.so.1`
    /// without needing `nvcc` or the CUDA Toolkit!
    pub fn from_ptx(ctx: CudaContext, ptx_source: &str) -> Result<Self, DeviceError> {
        ctx.make_current()?;
        let drv = CudaDriver::load()?;
        let ptx_c = CudaDriver::to_cstring(ptx_source)?;

        let mut info_log = vec![0u8; 4096];
        let mut err_log = vec![0u8; 8192];
        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut option_vals: [*mut c_void; 4] = [
            info_log.as_mut_ptr().cast::<c_void>(),
            info_log.len() as *mut c_void,
            err_log.as_mut_ptr().cast::<c_void>(),
            err_log.len() as *mut c_void,
        ];

        let mut raw: CuModule = ptr::null_mut();
        // SAFETY: `ptx_c` is null-terminated PTX text; log buffers remain valid for the duration of the call.
        let rc = unsafe {
            (drv.cuModuleLoadDataEx)(
                &mut raw,
                ptx_c.as_ptr().cast::<c_void>(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                option_vals.as_mut_ptr(),
            )
        };
        if rc != crate::driver::CUDA_SUCCESS {
            let err_msg = CudaDriver::c_buf_to_string(&err_log);
            return Err(DeviceError::BackendFailure(format!(
                "cuModuleLoadDataEx failed (code {rc}): {}",
                err_msg.trim()
            )));
        }
        Ok(Self {
            inner: Arc::new(CudaModuleInner { ctx, raw }),
        })
    }

    /// Resolves a kernel entry point by exact symbol name.
    pub fn function(&self, name: &str) -> Result<CudaKernel, DeviceError> {
        self.inner.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        let c_name = CudaDriver::to_cstring(name)?;
        let mut func: CuFunction = ptr::null_mut();
        // SAFETY: `self.inner.raw` is a live CUmodule and `c_name` is null-terminated.
        check_cu(
            unsafe { (drv.cuModuleGetFunction)(&mut func, self.inner.raw, c_name.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(CudaKernel {
            _module: self.clone(),
            ctx: self.inner.ctx.clone(),
            func,
        })
    }
}

/// Handle to a compiled GPU kernel entry point keeping its owning [`CudaModule`] alive.
#[derive(Debug, Clone)]
pub struct CudaKernel {
    _module: CudaModule,
    ctx: CudaContext,
    func: CuFunction,
}

// SAFETY: `CUfunction` is immutable and kept alive by `_module: CudaModule`.
unsafe impl Send for CudaKernel {}
// SAFETY: Launching the same kernel from multiple threads on streams is thread-safe in CUDA.
unsafe impl Sync for CudaKernel {}

/// 3D CUDA grid/block launch dimensions.
#[derive(Debug, Clone, Copy)]
pub struct LaunchConfig {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    #[must_use]
    pub const fn linear_1d(grid_x: u32, block_x: u32) -> Self {
        Self {
            grid: (grid_x, 1, 1),
            block: (block_x, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

impl CudaKernel {
    /// Launches this kernel on `stream` with raw parameter pointer array `params`.
    ///
    /// # Safety
    /// Every element of `params` must point to a value whose type, size, and alignment exactly
    /// match the corresponding `.param` declaration in the PTX kernel signature, and all device
    /// pointers passed as parameters must remain valid until `stream` completes execution.
    pub unsafe fn launch(
        &self,
        cfg: LaunchConfig,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), DeviceError> {
        if cfg.grid.0 == 0 || cfg.grid.1 == 0 || cfg.grid.2 == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        let drv = CudaDriver::load()?;
        // SAFETY: Caller upholds parameter ABI and buffer lifetime invariants; `self.func` is live.
        check_cu(
            unsafe {
                (drv.cuLaunchKernel)(
                    self.func,
                    cfg.grid.0,
                    cfg.grid.1,
                    cfg.grid.2,
                    cfg.block.0,
                    cfg.block.1,
                    cfg.block.2,
                    cfg.shared_mem_bytes,
                    stream.raw(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }
}
