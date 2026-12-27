//! Neural Systems CPU Compute Backend (`ns-cpu`).
//!
//! Features:
//! - Safe portable scalar fallback kernels (deterministic reference)
//! - Runtime CPU feature detection (`SSE4.2`, `AVX2`, `FMA`, `F16C`, `AVX-512F`, `NEON`)
//! - Explicit `std::arch` SIMD micro-kernels with 4-row register blocking and tiled GEMM prefill
//! - Fused quantized GEMV/GEMM kernels for `FP16`, `BF16`, `Q8_0`, and `Q4_0`
//! - Low-latency spin-then-park work-partitioning thread pool

pub mod backend;
pub mod detect;
pub mod pool;
pub mod scalar;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod simd_x86;

pub use backend::{CpuBackend, CpuKernelLevel, WeightMatrixRef};
pub use detect::{detect_cpu_capabilities, detect_cpu_features, recommended_thread_count};
pub use pool::{SendMutPtr, ThreadPool};
