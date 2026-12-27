//! Dynamic CUDA Driver API loader (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux).
//!
//! Zero static CUDA Toolkit or `nvcc` dependency: if no NVIDIA driver is installed on the host,
//! [`CudaDriver::load`] cleanly returns [`DeviceError::Unavailable`] so NS Runtime falls back to CPU.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use ns_core::DeviceError;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;

// CUstreamCaptureMode constants
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_OUT_OF_MEMORY: CuResult = 2;

// CUdevice_attribute constants from CUDA Driver API
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

// CUjit_option constants for cuModuleLoadDataEx
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

// CUstream_flags
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;

// CUevent_flags
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

/// Maps a CUDA Driver API error code to a descriptive [`DeviceError`].
pub fn check_cu(code: CuResult, op: &str) -> Result<(), DeviceError> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    if code == CUDA_ERROR_OUT_OF_MEMORY {
        return Err(DeviceError::OutOfMemory { requested_bytes: 0 });
    }
    let desc = match code {
        1 => "CUDA_ERROR_INVALID_VALUE",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        4 => "CUDA_ERROR_DEINITIALIZED",
        100 => "CUDA_ERROR_NO_DEVICE",
        101 => "CUDA_ERROR_INVALID_DEVICE",
        200 => "CUDA_ERROR_INVALID_IMAGE",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        209 => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        218 => "CUDA_ERROR_INVALID_PTX",
        222 => "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
        300 => "CUDA_ERROR_INVALID_SOURCE",
        400 => "CUDA_ERROR_INVALID_HANDLE",
        500 => "CUDA_ERROR_NOT_FOUND",
        700 => "CUDA_ERROR_ILLEGAL_ADDRESS",
        701 => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        702 => "CUDA_ERROR_LAUNCH_TIMEOUT",
        719 => "CUDA_ERROR_LAUNCH_FAILED",
        _ => "CUDA_ERROR_UNKNOWN",
    };
    Err(DeviceError::BackendFailure(format!(
        "{op} failed with {desc} (code {code})"
    )))
}

#[cfg(windows)]
mod os_dl {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open_cuda_library() -> Option<*mut c_void> {
        let name = b"nvcuda.dll\0";
        // SAFETY: `name` is null-terminated ASCII; LoadLibraryA returns NULL on failure.
        let handle = unsafe { LoadLibraryA(name.as_ptr().cast::<c_char>()) };
        if handle.is_null() { None } else { Some(handle) }
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: &[u8]) -> Option<*mut c_void> {
        // SAFETY: `handle` is a valid HMODULE from LoadLibraryA and `name` is null-terminated.
        let sym = unsafe { GetProcAddress(handle, name.as_ptr().cast::<c_char>()) };
        if sym.is_null() { None } else { Some(sym) }
    }
}

#[cfg(unix)]
mod os_dl {
    use std::ffi::{c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open_cuda_library() -> Option<*mut c_void> {
        for cand in [b"libcuda.so.1\0".as_slice(), b"libcuda.so\0".as_slice()] {
            // SAFETY: `cand` is null-terminated; dlopen returns NULL if library is unavailable.
            let h = unsafe { dlopen(cand.as_ptr().cast::<c_char>(), RTLD_NOW) };
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: &[u8]) -> Option<*mut c_void> {
        // SAFETY: `handle` is a valid dlopen handle and `name` is null-terminated.
        let sym = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if sym.is_null() { None } else { Some(sym) }
    }
}

#[cfg(not(any(windows, unix)))]
mod os_dl {
    use std::ffi::c_void;
    pub unsafe fn open_cuda_library() -> Option<*mut c_void> {
        None
    }
    pub unsafe fn get_symbol(_handle: *mut c_void, _name: &[u8]) -> Option<*mut c_void> {
        None
    }
}

/// Dynamically resolved CUDA Driver API function table (loaded once per process).
#[allow(non_snake_case, missing_debug_implementations)]
pub struct CudaDriver {
    pub cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    pub cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    pub cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(CuDevice) -> CuResult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    pub cuMemGetInfo_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cuMemFree_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub cuMemcpyDtoD_v2: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    pub cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cuMemcpyDtoDAsync_v2:
        unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cuMemsetD8_v2: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    pub cuMemsetD8Async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    pub cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult,
    pub cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    // Optional CUDA Graph API (CUDA 10+ / 11.4+ drivers)
    pub cuStreamBeginCapture_v2: Option<unsafe extern "C" fn(CuStream, c_int) -> CuResult>,
    pub cuStreamEndCapture: Option<unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult>,
    pub cuGraphInstantiateWithFlags:
        Option<unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult>,
    pub cuGraphLaunch: Option<unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult>,
    pub cuGraphDestroy: Option<unsafe extern "C" fn(CuGraph) -> CuResult>,
    pub cuGraphExecDestroy: Option<unsafe extern "C" fn(CuGraphExec) -> CuResult>,
    // Optional Pinned Host Memory API (true async DMA H2D/D2H)
    pub cuMemHostAlloc: Option<unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult>,
    pub cuMemFreeHost: Option<unsafe extern "C" fn(*mut c_void) -> CuResult>,
}

// SAFETY: CUDA Driver API function pointers are process-global immutable code addresses valid across threads.
unsafe impl Send for CudaDriver {}
// SAFETY: Function pointers have no interior mutable state; thread-safety of CUDA calls is enforced by context guards.
unsafe impl Sync for CudaDriver {}

static DRIVER_CELL: OnceLock<Result<CudaDriver, String>> = OnceLock::new();

macro_rules! load_sym {
    ($handle:expr, $name:literal, $ty:ty) => {{
        let bytes = concat!($name, "\0").as_bytes();
        // SAFETY: `handle` is a valid dynamic library handle and `bytes` is null-terminated.
        let ptr = unsafe { os_dl::get_symbol($handle, bytes) }
            .ok_or_else(|| format!("missing CUDA Driver API symbol '{}'", $name))?;
        // SAFETY: CUDA Driver API ABI guarantees the symbol matches the documented C signature `$ty`.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
    }};
}

macro_rules! load_opt_sym {
    ($handle:expr, $name:literal, $ty:ty) => {{
        let bytes = concat!($name, "\0").as_bytes();
        // SAFETY: `handle` is a valid dynamic library handle and `bytes` is null-terminated.
        unsafe { os_dl::get_symbol($handle, bytes) }.map(|ptr| {
            // SAFETY: CUDA Driver API ABI guarantees the symbol matches the documented C signature `$ty`.
            unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
        })
    }};
}

impl CudaDriver {
    /// Dynamically loads the host CUDA Driver (`nvcuda.dll` / `libcuda.so.1`) and calls `cuInit(0)`.
    pub fn load() -> Result<&'static Self, DeviceError> {
        let res = DRIVER_CELL.get_or_init(|| {
            // SAFETY: Dynamic OS library loader call with static null-terminated library name.
            let handle = unsafe { os_dl::open_cuda_library() }.ok_or_else(|| {
                "NVIDIA CUDA driver library (nvcuda.dll / libcuda.so.1) not found on host"
                    .to_string()
            })?;

            let drv = Self {
                cuInit: load_sym!(handle, "cuInit", unsafe extern "C" fn(c_uint) -> CuResult),
                cuDriverGetVersion: load_sym!(
                    handle,
                    "cuDriverGetVersion",
                    unsafe extern "C" fn(*mut c_int) -> CuResult
                ),
                cuDeviceGetCount: load_sym!(
                    handle,
                    "cuDeviceGetCount",
                    unsafe extern "C" fn(*mut c_int) -> CuResult
                ),
                cuDeviceGet: load_sym!(
                    handle,
                    "cuDeviceGet",
                    unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult
                ),
                cuDeviceGetName: load_sym!(
                    handle,
                    "cuDeviceGetName",
                    unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult
                ),
                cuDeviceTotalMem_v2: load_sym!(
                    handle,
                    "cuDeviceTotalMem_v2",
                    unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult
                ),
                cuDeviceGetAttribute: load_sym!(
                    handle,
                    "cuDeviceGetAttribute",
                    unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult
                ),
                cuDevicePrimaryCtxRetain: load_sym!(
                    handle,
                    "cuDevicePrimaryCtxRetain",
                    unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult
                ),
                cuDevicePrimaryCtxRelease_v2: load_sym!(
                    handle,
                    "cuDevicePrimaryCtxRelease_v2",
                    unsafe extern "C" fn(CuDevice) -> CuResult
                ),
                cuCtxSetCurrent: load_sym!(
                    handle,
                    "cuCtxSetCurrent",
                    unsafe extern "C" fn(CuContext) -> CuResult
                ),
                cuCtxSynchronize: load_sym!(
                    handle,
                    "cuCtxSynchronize",
                    unsafe extern "C" fn() -> CuResult
                ),
                cuMemGetInfo_v2: load_sym!(
                    handle,
                    "cuMemGetInfo_v2",
                    unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult
                ),
                cuMemAlloc_v2: load_sym!(
                    handle,
                    "cuMemAlloc_v2",
                    unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult
                ),
                cuMemFree_v2: load_sym!(
                    handle,
                    "cuMemFree_v2",
                    unsafe extern "C" fn(CuDevicePtr) -> CuResult
                ),
                cuMemcpyHtoD_v2: load_sym!(
                    handle,
                    "cuMemcpyHtoD_v2",
                    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult
                ),
                cuMemcpyDtoH_v2: load_sym!(
                    handle,
                    "cuMemcpyDtoH_v2",
                    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult
                ),
                cuMemcpyDtoD_v2: load_sym!(
                    handle,
                    "cuMemcpyDtoD_v2",
                    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult
                ),
                cuMemcpyHtoDAsync_v2: load_sym!(
                    handle,
                    "cuMemcpyHtoDAsync_v2",
                    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult
                ),
                cuMemcpyDtoHAsync_v2: load_sym!(
                    handle,
                    "cuMemcpyDtoHAsync_v2",
                    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult
                ),
                cuMemcpyDtoDAsync_v2: load_sym!(
                    handle,
                    "cuMemcpyDtoDAsync_v2",
                    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult
                ),
                cuMemsetD8_v2: load_sym!(
                    handle,
                    "cuMemsetD8_v2",
                    unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult
                ),
                cuMemsetD8Async: load_sym!(
                    handle,
                    "cuMemsetD8Async",
                    unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult
                ),
                cuStreamCreate: load_sym!(
                    handle,
                    "cuStreamCreate",
                    unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult
                ),
                cuStreamDestroy_v2: load_sym!(
                    handle,
                    "cuStreamDestroy_v2",
                    unsafe extern "C" fn(CuStream) -> CuResult
                ),
                cuStreamSynchronize: load_sym!(
                    handle,
                    "cuStreamSynchronize",
                    unsafe extern "C" fn(CuStream) -> CuResult
                ),
                cuEventCreate: load_sym!(
                    handle,
                    "cuEventCreate",
                    unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult
                ),
                cuEventDestroy_v2: load_sym!(
                    handle,
                    "cuEventDestroy_v2",
                    unsafe extern "C" fn(CuEvent) -> CuResult
                ),
                cuEventRecord: load_sym!(
                    handle,
                    "cuEventRecord",
                    unsafe extern "C" fn(CuEvent, CuStream) -> CuResult
                ),
                cuEventSynchronize: load_sym!(
                    handle,
                    "cuEventSynchronize",
                    unsafe extern "C" fn(CuEvent) -> CuResult
                ),
                cuEventElapsedTime: load_sym!(
                    handle,
                    "cuEventElapsedTime",
                    unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult
                ),
                cuModuleLoadDataEx: load_sym!(
                    handle,
                    "cuModuleLoadDataEx",
                    unsafe extern "C" fn(
                        *mut CuModule,
                        *const c_void,
                        c_uint,
                        *mut c_int,
                        *mut *mut c_void,
                    ) -> CuResult
                ),
                cuModuleUnload: load_sym!(
                    handle,
                    "cuModuleUnload",
                    unsafe extern "C" fn(CuModule) -> CuResult
                ),
                cuModuleGetFunction: load_sym!(
                    handle,
                    "cuModuleGetFunction",
                    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult
                ),
                cuLaunchKernel: load_sym!(
                    handle,
                    "cuLaunchKernel",
                    unsafe extern "C" fn(
                        CuFunction,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        CuStream,
                        *mut *mut c_void,
                        *mut *mut c_void,
                    ) -> CuResult
                ),
                cuStreamBeginCapture_v2: load_opt_sym!(
                    handle,
                    "cuStreamBeginCapture_v2",
                    unsafe extern "C" fn(CuStream, c_int) -> CuResult
                ),
                cuStreamEndCapture: load_opt_sym!(
                    handle,
                    "cuStreamEndCapture",
                    unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult
                ),
                cuGraphInstantiateWithFlags: load_opt_sym!(
                    handle,
                    "cuGraphInstantiateWithFlags",
                    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult
                ),
                cuGraphLaunch: load_opt_sym!(
                    handle,
                    "cuGraphLaunch",
                    unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult
                ),
                cuGraphDestroy: load_opt_sym!(
                    handle,
                    "cuGraphDestroy",
                    unsafe extern "C" fn(CuGraph) -> CuResult
                ),
                cuGraphExecDestroy: load_opt_sym!(
                    handle,
                    "cuGraphExecDestroy",
                    unsafe extern "C" fn(CuGraphExec) -> CuResult
                ),
                cuMemHostAlloc: load_opt_sym!(
                    handle,
                    "cuMemHostAlloc",
                    unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult
                ),
                cuMemFreeHost: load_opt_sym!(
                    handle,
                    "cuMemFreeHost",
                    unsafe extern "C" fn(*mut c_void) -> CuResult
                ),
            };

            // SAFETY: `cuInit(0)` is safe to invoke once after resolving CUDA Driver API symbols.
            let init_rc = unsafe { (drv.cuInit)(0) };
            if init_rc != CUDA_SUCCESS {
                return Err(format!("cuInit(0) failed with error code {init_rc}"));
            }
            Ok(drv)
        });

        res.as_ref()
            .map_err(|msg| DeviceError::Unavailable(msg.clone()))
    }

    /// Helper to convert a Rust string into a `CString` for CUDA API calls.
    pub fn to_cstring(s: &str) -> Result<CString, DeviceError> {
        CString::new(s)
            .map_err(|_| DeviceError::BackendFailure("interior NUL in CUDA identifier".into()))
    }

    /// Helper to read a null-terminated ASCII buffer into a Rust `String`.
    #[must_use]
    pub fn c_buf_to_string(buf: &[u8]) -> String {
        let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        CStr::from_bytes_with_nul(&buf[..=nul_pos.min(buf.len().saturating_sub(1))])
            .ok()
            .and_then(|c| c.to_str().ok())
            .map_or_else(
                || String::from_utf8_lossy(&buf[..nul_pos]).into_owned(),
                String::from,
            )
    }
}
