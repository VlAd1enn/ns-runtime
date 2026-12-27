//! Compute backend selection and core execution trait.

use core::fmt;

use crate::device::{Device, DeviceCapabilities};
use crate::error::RuntimeError;

/// Selectable compute backend policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BackendKind {
    /// Automatically pick the fastest available backend (SIMD CPU, or GPU when enabled).
    #[default]
    Auto,
    /// Portable scalar CPU reference backend (deterministic baseline).
    CpuScalar,
    /// SIMD-accelerated CPU backend (AVX2+FMA / AVX-512 / NEON with runtime dispatch).
    CpuSimd,
    /// NVIDIA CUDA GPU backend.
    Cuda,
    /// Cross-platform wgpu compute shader backend.
    Wgpu,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::CpuScalar => write!(f, "cpu-scalar"),
            Self::CpuSimd => write!(f, "cpu-simd"),
            Self::Cuda => write!(f, "cuda"),
            Self::Wgpu => write!(f, "wgpu"),
        }
    }
}

/// Core compute backend interface for dense Transformer inference primitives.
///
/// Hot loops prefer direct static dispatch onto concrete CPU/GPU backend structs;
/// this trait provides a uniform extensibility boundary across device targets.
pub trait Backend: Send + Sync {
    /// Canonical backend name (e.g., `"cpu-scalar"`, `"cpu-avx2-fma"`, `"cpu-avx512"`).
    fn name(&self) -> &'static str;

    /// Target execution device.
    fn device(&self) -> Device;

    /// Hardware capabilities detected for this backend.
    fn capabilities(&self) -> &DeviceCapabilities;

    /// Root Mean Square Layer Normalization: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
    fn rmsnorm(
        &self,
        out: &mut [f32],
        x: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<(), RuntimeError>;

    /// Matrix-vector product: `out[r] = dot(w[r, :], x[:])` where `w` is `[rows, cols]` row-major.
    fn matvec_f32(
        &self,
        out: &mut [f32],
        w: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), RuntimeError>;

    /// Matrix-matrix product with transposed B: `out[t, r] = dot(x[t, :], w[r, :])`,
    /// where `x` is `[m, k]`, `w` is `[n, k]`, and `out` is `[m, n]` row-major.
    fn matmul_nt_f32(
        &self,
        out: &mut [f32],
        x: &[f32],
        w: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), RuntimeError>;

    /// In-place numerically stable softmax over `vals`.
    fn softmax_inplace(&self, vals: &mut [f32]) -> Result<(), RuntimeError>;

    /// Half-split Rotary Positional Embedding applied in-place to a single head vector.
    fn apply_rope_head(
        &self,
        head: &mut [f32],
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), RuntimeError>;

    /// SwiGLU elementwise gate activation: `gate[i] = silu(gate[i]) * up[i]`.
    fn swiglu_inplace(&self, gate: &mut [f32], up: &[f32]) -> Result<(), RuntimeError>;

    /// Elementwise residual addition: `dst[i] += src[i]`.
    fn add_inplace(&self, dst: &mut [f32], src: &[f32]) -> Result<(), RuntimeError>;
}
