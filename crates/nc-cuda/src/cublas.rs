//! Dynamic cuBLAS Tensor-Core GEMM wrapper (`cublas64_12.dll` / `cublas64_11.dll` / `libcublas.so`).
//!
//! Provides high-throughput Tensor Core FP16, BF16, TF32, and exact FP32 matrix multiplication
//! (including all 4 transpose combinations `NN/NT/TN/TT` and strided batched GEMM) with zero
//! compile-time CUDA Toolkit dependency and graceful fallback to built-in PTX GEMM when unavailable.

use std::env;
use std::ffi::{CString, c_char, c_int, c_void};
#[cfg(target_os = "windows")]
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

use nc_core::DeviceError;

use crate::context::{CudaContext, CudaStream};
use crate::driver::{CuDevicePtr, CuStream};

pub type CublasStatus = c_int;
pub type CublasHandleRaw = *mut c_void;

pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

// cublasOperation_t
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

// cudaDataType_t
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_16BF: c_int = 14;

// cublasComputeType_t
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;

// cublasGemmAlgo_t
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

// cublasMath_t
pub const CUBLAS_DEFAULT_MATH: c_int = 0;
pub const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;

/// Matrix transpose flag for row-major GEMM `C = alpha * op(A) * op(B) + beta * C`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmOp {
    NoTrans,
    Trans,
}

impl GemmOp {
    #[must_use]
    const fn to_cublas(self) -> c_int {
        match self {
            Self::NoTrans => CUBLAS_OP_N,
            Self::Trans => CUBLAS_OP_T,
        }
    }
}

/// Element precision for `cublasGemmEx` operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmDataType {
    F32,
    F16,
    BF16,
}

impl GemmDataType {
    #[must_use]
    const fn to_cuda_dtype(self) -> c_int {
        match self {
            Self::F32 => CUDA_R_32F,
            Self::F16 => CUDA_R_16F,
            Self::BF16 => CUDA_R_16BF,
        }
    }
}

// The loaded GEMM ABI is the 32-bit variant, even on a 64-bit host.
// Reject a dimension which would otherwise wrap at the FFI boundary.
fn gemm_int(value: usize, name: &str) -> Result<c_int, DeviceError> {
    c_int::try_from(value).map_err(|_| {
        DeviceError::BackendFailure(format!("cuBLAS GEMM {name}={value} exceeds i32::MAX"))
    })
}

fn check_cublas(code: CublasStatus, op: &str) -> Result<(), DeviceError> {
    if code == CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    let desc = match code {
        1 => "CUBLAS_STATUS_NOT_INITIALIZED",
        3 => "CUBLAS_STATUS_ALLOC_FAILED",
        7 => "CUBLAS_STATUS_INVALID_VALUE",
        8 => "CUBLAS_STATUS_ARCH_MISMATCH",
        11 => "CUBLAS_STATUS_MAPPING_ERROR",
        13 => "CUBLAS_STATUS_EXECUTION_FAILED",
        14 => "CUBLAS_STATUS_INTERNAL_ERROR",
        15 => "CUBLAS_STATUS_NOT_SUPPORTED",
        _ => "CUBLAS_STATUS_UNKNOWN",
    };
    Err(DeviceError::BackendFailure(format!(
        "{op} failed with {desc} (code {code})"
    )))
}

#[cfg(windows)]
mod os_cublas {
    use super::*;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn LoadLibraryExA(
            lp_lib_file_name: *const c_char,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    fn candidate_paths() -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Ok(p) = env::var("NC_CUBLAS_PATH")
            && !p.trim().is_empty()
        {
            out.push(PathBuf::from(p));
        }
        for name in ["cublas64_12.dll", "cublas64_11.dll"] {
            out.push(PathBuf::from(name));
        }
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            for name in ["cublas64_12.dll", "cublas64_11.dll"] {
                out.push(Path::new(&cuda_path).join("bin").join(name));
            }
        }
        // Scan standard NVIDIA CUDA Toolkit installations if present
        let toolkit_root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(rd) = std::fs::read_dir(toolkit_root) {
            for e in rd.flatten() {
                let b = e.path().join("bin");
                for name in ["cublas64_12.dll", "cublas64_11.dll"] {
                    let cand = b.join(name);
                    if cand.is_file() {
                        out.push(cand);
                    }
                }
            }
        }
        // Check local adjacent CUDA runtime DLLs (standalone NVIDIA cublas64_12.dll) walking up ancestors
        if let Ok(cwd) = env::current_dir() {
            for anc in cwd.ancestors().take(4) {
                for rel in [
                    "lib/cublas64_12.dll",
                    "rust-ai-5m/.venv/Lib/site-packages/torch/lib/cublas64_12.dll",
                    ".venv/Lib/site-packages/torch/lib/cublas64_12.dll",
                ] {
                    let p = anc.join(rel);
                    if p.is_file() {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    pub unsafe fn open_cublas_library() -> Option<(*mut c_void, String)> {
        for cand in candidate_paths() {
            let s = cand.to_string_lossy().replace('/', "\\");
            let Ok(cs) = CString::new(s.as_str()) else {
                continue;
            };
            // SAFETY: `cs` is null-terminated with Win32 backslashes; LOAD_WITH_ALTERED_SEARCH_PATH
            // lets `cublas64_12.dll` resolve sibling `cublasLt64_12.dll` in the same directory.
            let h = if cand.is_absolute() || s.contains('\\') {
                unsafe {
                    LoadLibraryExA(cs.as_ptr(), ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH)
                }
            } else {
                unsafe { LoadLibraryA(cs.as_ptr()) }
            };
            if !h.is_null() {
                return Some((h, s));
            }
        }
        None
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: &[u8]) -> Option<*mut c_void> {
        // SAFETY: `handle` is valid HMODULE and `name` is null-terminated.
        let sym = unsafe { GetProcAddress(handle, name.as_ptr().cast::<c_char>()) };
        if sym.is_null() { None } else { Some(sym) }
    }
}

#[cfg(unix)]
mod os_cublas {
    use super::*;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open_cublas_library() -> Option<(*mut c_void, String)> {
        let mut cands = Vec::new();
        if let Ok(p) = env::var("NC_CUBLAS_PATH")
            && !p.trim().is_empty()
        {
            cands.push(p);
        }
        cands.push("libcublas.so.12".into());
        cands.push("libcublas.so.11".into());
        cands.push("libcublas.so".into());
        for s in cands {
            let Ok(cs) = CString::new(s.as_str()) else {
                continue;
            };
            // SAFETY: `cs` is null-terminated.
            let h = unsafe { dlopen(cs.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                return Some((h, s));
            }
        }
        None
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: &[u8]) -> Option<*mut c_void> {
        // SAFETY: `handle` is valid dlopen handle and `name` is null-terminated.
        let sym = unsafe { dlsym(handle, name.as_ptr().cast::<c_char>()) };
        if sym.is_null() { None } else { Some(sym) }
    }
}

#[cfg(not(any(windows, unix)))]
mod os_cublas {
    use super::*;
    pub unsafe fn open_cublas_library() -> Option<(*mut c_void, String)> {
        None
    }
    pub unsafe fn get_symbol(_handle: *mut c_void, _name: &[u8]) -> Option<*mut c_void> {
        None
    }
}

#[allow(non_snake_case, missing_debug_implementations)]
struct CublasApi {
    library_path: String,
    cublasCreate_v2: unsafe extern "C" fn(*mut CublasHandleRaw) -> CublasStatus,
    cublasDestroy_v2: unsafe extern "C" fn(CublasHandleRaw) -> CublasStatus,
    cublasSetStream_v2: unsafe extern "C" fn(CublasHandleRaw, CuStream) -> CublasStatus,
    cublasSetMathMode: unsafe extern "C" fn(CublasHandleRaw, c_int) -> CublasStatus,
    cublasGetVersion_v2: unsafe extern "C" fn(CublasHandleRaw, *mut c_int) -> CublasStatus,
    cublasGemmEx: unsafe extern "C" fn(
        CublasHandleRaw,
        c_int,         // transa
        c_int,         // transb
        c_int,         // m
        c_int,         // n
        c_int,         // k
        *const c_void, // alpha
        *const c_void, // A
        c_int,         // Atype
        c_int,         // lda
        *const c_void, // B
        c_int,         // Btype
        c_int,         // ldb
        *const c_void, // beta
        *mut c_void,   // C
        c_int,         // Ctype
        c_int,         // ldc
        c_int,         // computeType
        c_int,         // algo
    ) -> CublasStatus,
    cublasGemmStridedBatchedEx: unsafe extern "C" fn(
        CublasHandleRaw,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        i64, // strideA
        *const c_void,
        c_int,
        c_int,
        i64, // strideB
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        i64,   // strideC
        c_int, // batchCount
        c_int, // computeType
        c_int, // algo
    ) -> CublasStatus,
}

// SAFETY: cuBLAS function pointers are immutable process-global code addresses.
unsafe impl Send for CublasApi {}
// SAFETY: No mutable state inside `CublasApi`.
unsafe impl Sync for CublasApi {}

static CUBLAS_CELL: OnceLock<Result<CublasApi, String>> = OnceLock::new();

macro_rules! load_cb_sym {
    ($handle:expr, $name:literal, $ty:ty) => {{
        let bytes = concat!($name, "\0").as_bytes();
        // SAFETY: `handle` is valid library handle and `bytes` is null-terminated.
        let ptr = unsafe { os_cublas::get_symbol($handle, bytes) }
            .ok_or_else(|| format!("missing cuBLAS symbol '{}'", $name))?;
        // SAFETY: cuBLAS C ABI matches signature `$ty`.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
    }};
}

impl CublasApi {
    fn load() -> Result<&'static Self, DeviceError> {
        let res = CUBLAS_CELL.get_or_init(|| {
            // SAFETY: Dynamic OS library loader call.
            let (handle, path) = unsafe { os_cublas::open_cublas_library() }.ok_or_else(|| {
                "cuBLAS library (cublas64_12.dll / libcublas.so) not found".to_string()
            })?;
            Ok(Self {
                library_path: path,
                cublasCreate_v2: load_cb_sym!(
                    handle,
                    "cublasCreate_v2",
                    unsafe extern "C" fn(*mut CublasHandleRaw) -> CublasStatus
                ),
                cublasDestroy_v2: load_cb_sym!(
                    handle,
                    "cublasDestroy_v2",
                    unsafe extern "C" fn(CublasHandleRaw) -> CublasStatus
                ),
                cublasSetStream_v2: load_cb_sym!(
                    handle,
                    "cublasSetStream_v2",
                    unsafe extern "C" fn(CublasHandleRaw, CuStream) -> CublasStatus
                ),
                cublasSetMathMode: load_cb_sym!(
                    handle,
                    "cublasSetMathMode",
                    unsafe extern "C" fn(CublasHandleRaw, c_int) -> CublasStatus
                ),
                cublasGetVersion_v2: load_cb_sym!(
                    handle,
                    "cublasGetVersion_v2",
                    unsafe extern "C" fn(CublasHandleRaw, *mut c_int) -> CublasStatus
                ),
                cublasGemmEx: load_cb_sym!(
                    handle,
                    "cublasGemmEx",
                    unsafe extern "C" fn(
                        CublasHandleRaw,
                        c_int,
                        c_int,
                        c_int,
                        c_int,
                        c_int,
                        *const c_void,
                        *const c_void,
                        c_int,
                        c_int,
                        *const c_void,
                        c_int,
                        c_int,
                        *const c_void,
                        *mut c_void,
                        c_int,
                        c_int,
                        c_int,
                        c_int,
                    ) -> CublasStatus
                ),
                cublasGemmStridedBatchedEx: load_cb_sym!(
                    handle,
                    "cublasGemmStridedBatchedEx",
                    unsafe extern "C" fn(
                        CublasHandleRaw,
                        c_int,
                        c_int,
                        c_int,
                        c_int,
                        c_int,
                        *const c_void,
                        *const c_void,
                        c_int,
                        c_int,
                        i64,
                        *const c_void,
                        c_int,
                        c_int,
                        i64,
                        *const c_void,
                        *mut c_void,
                        c_int,
                        c_int,
                        i64,
                        c_int,
                        c_int,
                        c_int,
                    ) -> CublasStatus
                ),
            })
        });
        res.as_ref()
            .map_err(|msg| DeviceError::Unavailable(msg.clone()))
    }
}

/// RAII cuBLAS handle bound to a [`CudaContext`] and [`CudaStream`] for Tensor-Core GEMM.
#[derive(Debug)]
pub struct CublasHandle {
    ctx: CudaContext,
    raw: CublasHandleRaw,
    version: i32,
    library_path: String,
    allow_tf32: bool,
}

// SAFETY: cuBLAS handle is bound to a single CUDA context and serialized via stream submission.
unsafe impl Send for CublasHandle {}
// SAFETY: Calls ensure context is current before invoking cuBLAS routines.
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    /// Dynamically loads cuBLAS and creates a handle bound to `stream`.
    pub fn new(
        ctx: CudaContext,
        stream: &CudaStream,
        allow_tf32: bool,
    ) -> Result<Self, DeviceError> {
        let api = CublasApi::load()?;
        ctx.make_current()?;
        let mut raw: CublasHandleRaw = ptr::null_mut();
        // SAFETY: Context is current and `raw` is writable.
        check_cublas(
            unsafe { (api.cublasCreate_v2)(&mut raw) },
            "cublasCreate_v2",
        )?;
        // SAFETY: `raw` was created above and `stream.raw()` is a live stream on `ctx`.
        check_cublas(
            unsafe { (api.cublasSetStream_v2)(raw, stream.raw()) },
            "cublasSetStream_v2",
        )?;
        // Keep handle math mode at CUBLAS_DEFAULT_MATH so `CUBLAS_COMPUTE_32F` preserves strict
        // IEEE FP32 precision (~1e-5 parity), while callers explicitly opt into Tensor Cores via
        // `CUBLAS_COMPUTE_32F_FAST_TF32` or FP16/BF16 operand types per `cublasGemmEx` call.
        // SAFETY: `raw` is a valid cuBLAS handle.
        let _ = unsafe { (api.cublasSetMathMode)(raw, CUBLAS_DEFAULT_MATH) };
        let mut version: c_int = 0;
        // SAFETY: `raw` is valid and `version` is writable.
        let _ = unsafe { (api.cublasGetVersion_v2)(raw, &mut version) };
        Ok(Self {
            ctx,
            raw,
            version,
            library_path: api.library_path.clone(),
            allow_tf32,
        })
    }

    #[must_use]
    pub const fn version(&self) -> i32 {
        self.version
    }

    #[must_use]
    pub fn library_path(&self) -> &str {
        &self.library_path
    }

    #[must_use]
    pub const fn allow_tf32(&self) -> bool {
        self.allow_tf32
    }

    /// Rebinds this cuBLAS handle to `stream` (useful when capturing into a dedicated stream).
    pub fn set_stream(&self, stream: &CudaStream) -> Result<(), DeviceError> {
        let api = CublasApi::load()?;
        self.ctx.make_current()?;
        // SAFETY: `self.raw` and `stream.raw()` are valid handles on `self.ctx`.
        check_cublas(
            unsafe { (api.cublasSetStream_v2)(self.raw, stream.raw()) },
            "cublasSetStream_v2",
        )
    }

    /// Row-major GEMM: `C[m, n] = alpha * op_a(A) * op_b(B) + beta * C[m, n]`
    /// with FP32 accumulation (and Tensor Core acceleration for FP16/BF16/TF32).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major(
        &self,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: CuDevicePtr,
        a_type: GemmDataType,
        b_ptr: CuDevicePtr,
        b_type: GemmDataType,
        beta: f32,
        c_ptr: CuDevicePtr,
        c_type: GemmDataType,
        use_tf32: bool,
    ) -> Result<(), DeviceError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let m = gemm_int(m, "m")?;
        let n = gemm_int(n, "n")?;
        let k = gemm_int(k, "k")?;
        let api = CublasApi::load()?;
        self.ctx.make_current()?;

        // Row-major A[M,K] (or [K,M] if Trans) and B[K,N] (or [N,K] if Trans) -> C[M,N]:
        // Col-major equivalent: C^T[N, M] = op_b(B)^T * op_a(A)^T.
        let lda_row = match op_a {
            GemmOp::NoTrans => k,
            GemmOp::Trans => m,
        };
        let ldb_row = match op_b {
            GemmOp::NoTrans => n,
            GemmOp::Trans => k,
        };
        let ldc_row = n;

        let compute_type = if a_type == GemmDataType::F32
            && b_type == GemmDataType::F32
            && use_tf32
            && self.allow_tf32
        {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };
        let algo = if a_type != GemmDataType::F32 || compute_type == CUBLAS_COMPUTE_32F_FAST_TF32 {
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        } else {
            CUBLAS_GEMM_DEFAULT
        };

        // SAFETY: Device pointers, types, and leading dimensions satisfy row-major -> col-major GEMM contract.
        check_cublas(
            unsafe {
                (api.cublasGemmEx)(
                    self.raw,
                    op_b.to_cublas(),
                    op_a.to_cublas(),
                    n,
                    m,
                    k,
                    (&raw const alpha).cast(),
                    b_ptr as *const c_void,
                    b_type.to_cuda_dtype(),
                    ldb_row,
                    a_ptr as *const c_void,
                    a_type.to_cuda_dtype(),
                    lda_row,
                    (&raw const beta).cast(),
                    c_ptr as *mut c_void,
                    c_type.to_cuda_dtype(),
                    ldc_row,
                    compute_type,
                    algo,
                )
            },
            "cublasGemmEx",
        )
    }

    /// Strided batched row-major GEMM across `batch_count` independent matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_row_major(
        &self,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: CuDevicePtr,
        a_type: GemmDataType,
        stride_a: i64,
        b_ptr: CuDevicePtr,
        b_type: GemmDataType,
        stride_b: i64,
        beta: f32,
        c_ptr: CuDevicePtr,
        c_type: GemmDataType,
        stride_c: i64,
        batch_count: usize,
        use_tf32: bool,
    ) -> Result<(), DeviceError> {
        if m == 0 || n == 0 || k == 0 || batch_count == 0 {
            return Ok(());
        }
        let m = gemm_int(m, "m")?;
        let n = gemm_int(n, "n")?;
        let k = gemm_int(k, "k")?;
        let batch_count = gemm_int(batch_count, "batch_count")?;
        let api = CublasApi::load()?;
        self.ctx.make_current()?;

        let lda_row = match op_a {
            GemmOp::NoTrans => k,
            GemmOp::Trans => m,
        };
        let ldb_row = match op_b {
            GemmOp::NoTrans => n,
            GemmOp::Trans => k,
        };
        let ldc_row = n;
        let compute_type = if a_type == GemmDataType::F32
            && b_type == GemmDataType::F32
            && use_tf32
            && self.allow_tf32
        {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };
        let algo = if a_type != GemmDataType::F32 || compute_type == CUBLAS_COMPUTE_32F_FAST_TF32 {
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        } else {
            CUBLAS_GEMM_DEFAULT
        };

        // SAFETY: All device pointers, strides, and dimensions are validated by caller.
        check_cublas(
            unsafe {
                (api.cublasGemmStridedBatchedEx)(
                    self.raw,
                    op_b.to_cublas(),
                    op_a.to_cublas(),
                    n,
                    m,
                    k,
                    (&raw const alpha).cast(),
                    b_ptr as *const c_void,
                    b_type.to_cuda_dtype(),
                    ldb_row,
                    stride_b,
                    a_ptr as *const c_void,
                    a_type.to_cuda_dtype(),
                    lda_row,
                    stride_a,
                    (&raw const beta).cast(),
                    c_ptr as *mut c_void,
                    c_type.to_cuda_dtype(),
                    ldc_row,
                    stride_c,
                    batch_count,
                    compute_type,
                    algo,
                )
            },
            "cublasGemmStridedBatchedEx",
        )
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok()
            && let Ok(api) = CublasApi::load()
        {
            // SAFETY: Matches `cublasCreate_v2` in `CublasHandle::new`.
            let _ = unsafe { (api.cublasDestroy_v2)(self.raw) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_abi_dimension_boundary_does_not_wrap() {
        assert_eq!(gemm_int(0, "k").unwrap(), 0);
        assert_eq!(gemm_int(c_int::MAX as usize, "n").unwrap(), c_int::MAX);
        assert!(gemm_int(c_int::MAX as usize + 1, "batch_count").is_err());
    }
}
