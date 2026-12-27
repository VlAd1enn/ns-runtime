//! Concrete `CpuBackend` uniting runtime SIMD dispatch, quantized matrix kernels,
//! batched prefill GEMM, fused multi-projection dispatch, and the spin-then-park `ThreadPool`.

use nc_core::{
    Backend, BackendKind, CpuFeatures, DType, Device, DeviceCapabilities, DeviceError, RopeStyle,
    RuntimeError, TensorError,
};
use nc_quant::{Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QUANT_BLOCK_SIZE};

use crate::detect::{detect_cpu_capabilities, recommended_thread_count};
use crate::pool::{SendMutPtr, ThreadPool};
use crate::scalar;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::simd_x86;

/// Active CPU SIMD kernel dispatch level selected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuKernelLevel {
    Scalar,
    Avx2Fma,
    Avx512,
}

impl CpuKernelLevel {
    /// Select the actual compiled CPU implementation without executing any
    /// optional instructions. Hardware feature detection and dispatch use the
    /// same selector. Non-x86 builds retain the portable scalar implementation
    /// until a native SIMD kernel implementation is supplied.
    #[must_use]
    pub const fn for_features(kind: BackendKind, features: CpuFeatures) -> Self {
        if matches!(kind, BackendKind::CpuScalar)
            || !cfg!(any(target_arch = "x86", target_arch = "x86_64"))
        {
            Self::Scalar
        } else if features.avx512f && features.avx2 && features.fma {
            Self::Avx512
        } else if features.avx2 && features.fma {
            Self::Avx2Fma
        } else {
            Self::Scalar
        }
    }

    /// Human-readable kernel tier name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "cpu-scalar",
            Self::Avx2Fma => "cpu-avx2-fma",
            Self::Avx512 => "cpu-avx512",
        }
    }
}

/// Borrowed view of a weight matrix `[rows, cols]` in FP32, FP16, BF16, NCM Q8_0/Q4_0, or any GGUF quant format.
#[derive(Debug, Clone, Copy)]
pub enum WeightMatrixRef<'a> {
    F32(&'a [f32]),
    F16(&'a [u8]),
    BF16(&'a [u8]),
    Q8_0(&'a [u8]),
    Q4_0(&'a [u8]),
    /// GGUF block formats and native Q2_0/Q3_0/Q5_0/Q6_0. Use the typed
    /// variants above for dense weights and native Q4_0/Q8_0.
    Gguf {
        dtype: DType,
        data: &'a [u8],
    },
}

impl<'a> WeightMatrixRef<'a> {
    /// Returns the storage `DType`.
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::Q8_0(_) => DType::Q8_0,
            Self::Q4_0(_) => DType::Q4_0,
            Self::Gguf { dtype, .. } => *dtype,
        }
    }

    /// Returns total byte size of this weight matrix slice.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(s) => std::mem::size_of_val(*s),
            Self::F16(b) | Self::BF16(b) | Self::Q8_0(b) | Self::Q4_0(b) => b.len(),
            Self::Gguf { data, .. } => data.len(),
        }
    }
}

/// Validate the storage tag separately from its byte count: an adequately sized
/// byte slice is not proof that the corresponding packed kernel exists.
fn validate_weight_representation(w: WeightMatrixRef<'_>) -> Result<(), RuntimeError> {
    if let WeightMatrixRef::Gguf { dtype, .. } = w
        && scalar::packed_row_dot(dtype).is_none()
    {
        return Err(TensorError::UnsupportedDType(dtype).into());
    }
    Ok(())
}

/// Validates that weight matrix `w` holds at least `rows * cols` elements (with block alignment for quantized types).
fn validate_weight_matrix(
    w: WeightMatrixRef<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), RuntimeError> {
    validate_weight_representation(w)?;
    let dtype = w.dtype();
    let bs = dtype.block_size();
    if dtype.is_quantized() && !cols.is_multiple_of(bs) {
        return Err(TensorError::InvalidQuantBlockAlignment {
            dtype,
            numel: cols,
            block_size: bs,
        }
        .into());
    }
    let numel = rows.checked_mul(cols).ok_or(TensorError::SizeOverflow)?;
    let required_bytes = dtype.storage_bytes(numel)?;
    if w.byte_len() < required_bytes {
        return Err(TensorError::ShapeMismatch {
            expected: format!(
                "{} weight matrix [{rows}, {cols}] ({required_bytes} bytes)",
                dtype.name()
            ),
            actual: format!("{} bytes", w.byte_len()),
        }
        .into());
    }
    Ok(())
}

/// CPU compute backend managing SIMD dispatch and multi-threaded execution.
#[derive(Debug)]
pub struct CpuBackend {
    kernel_level: CpuKernelLevel,
    has_f16c: bool,
    q4k_pair_prefill: bool,
    q4k_pair_rows: bool,
    ncm_q6_simd: bool,
    gguf_wide_experimental: bool,
    capabilities: DeviceCapabilities,
    pool: ThreadPool,
}

impl CpuBackend {
    /// Builds a `CpuBackend` honoring `kind` (`CpuScalar`, `CpuSimd`, or `Auto`) and thread count.
    #[must_use]
    pub fn new(kind: BackendKind, num_threads: Option<usize>) -> Self {
        let capabilities = detect_cpu_capabilities();
        let f = capabilities.cpu_features;
        let kernel_level = CpuKernelLevel::for_features(kind, f);
        let threads = num_threads.unwrap_or_else(recommended_thread_count).max(1);
        let pool = ThreadPool::new(threads);
        Self {
            kernel_level,
            has_f16c: f.f16c && f.avx2 && f.fma,
            q4k_pair_prefill: std::env::var_os("NC_EXPERIMENTAL_Q4K_PAIRED_PREFILL")
                .is_some_and(|v| v == "1"),
            q4k_pair_rows: std::env::var_os("NC_EXPERIMENTAL_Q4K_PAIRED_ROWS")
                .is_some_and(|v| v == "1"),
            ncm_q6_simd: std::env::var_os("NC_EXPERIMENTAL_NCM_Q6_SIMD").is_none_or(|v| v == "1"),
            gguf_wide_experimental: std::env::var_os("NC_EXPERIMENTAL_GGUF_AVX512")
                .is_some_and(|v| v == "1"),
            capabilities,
            pool,
        }
    }

    /// Override the experimental Q4_K two-token prefill path for this instance.
    /// Off by default unless `NC_EXPERIMENTAL_Q4K_PAIRED_PREFILL=1` was set at
    /// construction. Does not change scalar, decode or non-Q4_K dispatch.
    pub fn set_q4k_paired_prefill(&mut self, enabled: bool) {
        self.q4k_pair_prefill = enabled;
    }

    /// Override experimental Q4_K GEMV row pairing for this instance.
    /// Off by default unless NC_EXPERIMENTAL_Q4K_PAIRED_ROWS=1 was set at
    /// construction. Does not modify scalar or non-Q4_K dispatch.
    pub fn set_q4k_paired_rows(&mut self, enabled: bool) {
        self.q4k_pair_rows = enabled;
    }

    /// Override native NCM Q6_0 direct SIMD GEMV.
    /// Defaults on with existing ISA validation after real matched 25M/100M
    /// tests; NC_EXPERIMENTAL_NCM_Q6_SIMD=0 selects the reference path.
    /// Not the distinct GGUF Q6_K format.
    pub fn set_ncm_q6_simd(&mut self, enabled: bool) {
        self.ncm_q6_simd = enabled;
    }

    /// Experimental wide GGUF Q5_0/Q8_0 dot products. The flag never
    /// overrides scalar mode or ISA feature checks.
    pub fn set_gguf_wide_simd(&mut self, enabled: bool) {
        self.gguf_wide_experimental = enabled;
    }

    /// Whether this backend can actually dispatch the enabled wide kernels.
    #[must_use]
    pub fn gguf_wide_simd_active(&self) -> bool {
        self.gguf_wide_experimental
            && self.kernel_level == CpuKernelLevel::Avx512
            && self.capabilities.cpu_features.avx512f
            && self.capabilities.cpu_features.avx512bw
            && self.capabilities.cpu_features.fma
    }

    /// Returns the active SIMD dispatch tier.
    #[must_use]
    pub const fn kernel_level(&self) -> CpuKernelLevel {
        self.kernel_level
    }

    /// Strict portable CPU factory. Explicit accelerator requests do not
    /// silently turn into CPU work. Auto selects the best implemented CPU tier;
    /// the high-level model runtime separately owns accelerator policy.
    pub fn new_checked(
        kind: BackendKind,
        num_threads: Option<usize>,
    ) -> Result<Self, RuntimeError> {
        match kind {
            BackendKind::Auto | BackendKind::CpuScalar | BackendKind::CpuSimd => {
                Ok(Self::new(kind, num_threads))
            }
            _ => Err(
                DeviceError::Unavailable(format!("{kind} is not a CPU primitive backend")).into(),
            ),
        }
    }

    /// Returns active worker thread count (including caller thread).
    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    /// Exposes the owned thread pool for head-parallel attention and custom kernels.
    #[must_use]
    pub const fn pool(&self) -> &ThreadPool {
        &self.pool
    }

    /// Vectorized dot product `dot(a, b)` over `min(a.len(), b.len())` elements.
    #[inline]
    #[must_use]
    pub fn dot_f32(&self, a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let a = &a[..n];
        let b = &b[..n];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if matches!(
            self.kernel_level,
            CpuKernelLevel::Avx2Fma | CpuKernelLevel::Avx512
        ) {
            // SAFETY: `kernel_level` is only `Avx2Fma` or `Avx512` when runtime CPUID detected AVX2+FMA,
            // and both slices were clamped to identical length `n`.
            return unsafe { simd_x86::dot_f32_avx2_fma(a, b) };
        }
        scalar::dot_f32_scalar(a, b)
    }

    /// Vectorized AXPY `dst[i] += alpha * src[i]` over `min(dst.len(), src.len())` elements.
    #[inline]
    pub fn axpy_f32(&self, dst: &mut [f32], alpha: f32, src: &[f32]) {
        let n = dst.len().min(src.len());
        let dst = &mut dst[..n];
        let src = &src[..n];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if matches!(
            self.kernel_level,
            CpuKernelLevel::Avx2Fma | CpuKernelLevel::Avx512
        ) {
            // SAFETY: Runtime CPUID confirmed AVX2+FMA and both slices have identical length `n`.
            unsafe {
                simd_x86::axpy_f32_avx2_fma(dst, alpha, src);
            }
            return;
        }
        scalar::axpy_f32_scalar(dst, alpha, src);
    }

    /// Executes one contiguous row range of a `WeightMatrixRef` GEMV on the current thread.
    fn matvec_weight_range(
        &self,
        out: &mut [f32],
        w: WeightMatrixRef<'_>,
        row_start: usize,
        x: &[f32],
        cols: usize,
    ) {
        let rows = out.len();
        match w {
            WeightMatrixRef::F32(wf) => {
                let w_slice = &wf[row_start * cols..(row_start + rows) * cols];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                match self.kernel_level {
                    CpuKernelLevel::Avx512 => {
                        // SAFETY: Runtime CPUID verified AVX-512F and slice bounds match `rows * cols`.
                        unsafe {
                            simd_x86::matvec_f32_avx512(out, w_slice, x, cols);
                        }
                        return;
                    }
                    CpuKernelLevel::Avx2Fma => {
                        // SAFETY: Runtime CPUID verified AVX2+FMA and slice bounds match `rows * cols`.
                        unsafe {
                            simd_x86::matvec_f32_avx2_fma(out, w_slice, x, cols);
                        }
                        return;
                    }
                    CpuKernelLevel::Scalar => {}
                }
                scalar::matvec_f32_scalar(out, w_slice, x, cols);
            }
            WeightMatrixRef::F16(wb) => {
                let row_bytes = cols * 2;
                let w_slice = &wb[row_start * row_bytes..(row_start + rows) * row_bytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if self.kernel_level != CpuKernelLevel::Scalar && self.has_f16c {
                    // SAFETY: Runtime CPUID verified AVX2+FMA+F16C.
                    unsafe {
                        simd_x86::matvec_f16_avx2_f16c(out, w_slice, x, cols);
                    }
                    return;
                }
                scalar::matvec_f16_scalar(out, w_slice, x, cols);
            }
            WeightMatrixRef::BF16(wb) => {
                let row_bytes = cols * 2;
                let w_slice = &wb[row_start * row_bytes..(row_start + rows) * row_bytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if self.kernel_level != CpuKernelLevel::Scalar {
                    // SAFETY: Runtime CPUID verified AVX2+FMA.
                    unsafe {
                        simd_x86::matvec_bf16_avx2_fma(out, w_slice, x, cols);
                    }
                    return;
                }
                scalar::matvec_bf16_scalar(out, w_slice, x, cols);
            }
            WeightMatrixRef::Q8_0(wb) => {
                let row_bytes = (cols / QUANT_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
                let w_slice = &wb[row_start * row_bytes..(row_start + rows) * row_bytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if self.kernel_level != CpuKernelLevel::Scalar {
                    // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 32 == 0`.
                    unsafe {
                        simd_x86::matvec_q8_0_avx2_fma(out, w_slice, x, cols);
                    }
                    return;
                }
                scalar::matvec_q8_0_scalar(out, w_slice, x, cols);
            }
            WeightMatrixRef::Q4_0(wb) => {
                let row_bytes = (cols / QUANT_BLOCK_SIZE) * Q4_0_BLOCK_BYTES;
                let w_slice = &wb[row_start * row_bytes..(row_start + rows) * row_bytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if self.kernel_level != CpuKernelLevel::Scalar {
                    // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 32 == 0`.
                    unsafe {
                        simd_x86::matvec_q4_0_avx2_fma(out, w_slice, x, cols);
                    }
                    return;
                }
                scalar::matvec_q4_0_scalar(out, w_slice, x, cols);
            }
            WeightMatrixRef::Gguf { dtype, data } => {
                let row_bytes = (cols / dtype.block_size()) * dtype.block_bytes();
                let w_slice = &data[row_start * row_bytes..(row_start + rows) * row_bytes];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if self.kernel_level != CpuKernelLevel::Scalar {
                    match dtype {
                        DType::GgufQ5_0 if self.gguf_wide_simd_active() => {
                            // SAFETY: active() verifies AVX512F/BW and FMA; row and activation bounds
                            // and 32-column block alignment were validated before dispatch.
                            unsafe {
                                simd_x86::matvec_gguf_q5_0_avx512_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        DType::GgufQ8_0 if self.gguf_wide_simd_active() => {
                            // SAFETY: active() verifies AVX512F/BW and FMA; validated complete rows.
                            unsafe {
                                simd_x86::matvec_gguf_q8_0_avx512_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        DType::Q6_0 if self.ncm_q6_simd => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA, validated native
                            // Q6_0 rows have complete 28-byte/32-element blocks.
                            unsafe {
                                simd_x86::matvec_ncm_q6_0_avx2_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        DType::GgufQ8_0 => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 32 == 0`.
                            unsafe {
                                simd_x86::matvec_gguf_q8_0_avx2_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        DType::GgufQ4_0 => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 32 == 0`.
                            unsafe {
                                simd_x86::matvec_gguf_q4_0_avx2_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        DType::GgufQ5_0 => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 32 == 0`.
                            unsafe {
                                simd_x86::matvec_gguf_q5_0_avx2_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        DType::GgufQ4K => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 256 == 0`.
                            unsafe {
                                if self.q4k_pair_rows {
                                    simd_x86::matvec_gguf_q4_k_paired_rows_avx2_fma(
                                        out, w_slice, x, cols,
                                    );
                                } else {
                                    simd_x86::matvec_gguf_q4_k_avx2_fma(out, w_slice, x, cols);
                                }
                            }
                            return;
                        }
                        DType::GgufQ6K => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA and `cols % 256 == 0`.
                            unsafe {
                                simd_x86::matvec_gguf_q6_k_avx2_fma(out, w_slice, x, cols);
                            }
                            return;
                        }
                        _ => {}
                    }
                }
                scalar::matvec_gguf_scalar(out, dtype, w_slice, x, cols);
            }
        }
    }

    /// Applies RoPE to a single head vector using either `HalfSplit` (NEOX/HF/Qwen/RustAI)
    /// or `Interleaved` (GGUF Llama) pairing layout.
    #[inline]
    pub fn apply_rope_head_styled(
        &self,
        head: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        style: RopeStyle,
    ) -> Result<(), RuntimeError> {
        let half = head.len() / 2;
        if !head.len().is_multiple_of(2) || cos.len() < half || sin.len() < half {
            return Err(TensorError::ShapeMismatch {
                expected: format!("even head_dim with cos/sin >= {half}"),
                actual: format!("head:{}, cos:{}, sin:{}", head.len(), cos.len(), sin.len()),
            }
            .into());
        }
        match style {
            RopeStyle::HalfSplit => scalar::apply_rope_head_scalar(head, cos, sin),
            RopeStyle::Interleaved => scalar::apply_rope_head_interleaved_scalar(head, cos, sin),
        }
        Ok(())
    }

    /// Parallelized GEMV supporting FP32, FP16, BF16, Q8_0, and Q4_0 weights.
    pub fn matvec_weight(
        &self,
        out: &mut [f32],
        w: WeightMatrixRef<'_>,
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), RuntimeError> {
        if out.len() < rows || x.len() < cols {
            return Err(TensorError::ShapeMismatch {
                expected: format!("out[{rows}], x[{cols}]"),
                actual: format!("out[{}], x[{}]", out.len(), x.len()),
            }
            .into());
        }
        validate_weight_matrix(w, rows, cols)?;
        if rows == 0 {
            return Ok(());
        }
        let work = rows.saturating_mul(cols);
        if self.pool.num_threads() <= 1 || work < 120_000 {
            self.matvec_weight_range(&mut out[..rows], w, 0, &x[..cols], cols);
            return Ok(());
        }

        let out_ptr = SendMutPtr::new(out.as_mut_ptr());
        let min_rows = (16_384 / cols.max(1)).max(4);
        self.pool.parallel_for(rows, min_rows, |r0, r1| {
            let len = r1 - r0;
            // SAFETY: Each thread receives a strictly disjoint subslice `[r0..r1]` of `out[..rows]`,
            // preserving original pointer provenance, and `parallel_for` joins all workers before returning.
            let out_chunk = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r0), len) };
            self.matvec_weight_range(out_chunk, w, r0, &x[..cols], cols);
        });
        Ok(())
    }

    /// Fused 2-matrix parallel GEMV (`out_a = w_a * x`, `out_b = w_b * x`) in a SINGLE barrier!
    /// Ideal for SwiGLU `w_gate` + `w_up`.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_weight_pair(
        &self,
        out_a: &mut [f32],
        w_a: WeightMatrixRef<'_>,
        rows_a: usize,
        out_b: &mut [f32],
        w_b: WeightMatrixRef<'_>,
        rows_b: usize,
        x: &[f32],
        cols: usize,
    ) -> Result<(), RuntimeError> {
        if out_a.len() < rows_a || out_b.len() < rows_b || x.len() < cols {
            return Err(TensorError::ShapeMismatch {
                expected: format!("out_a[{rows_a}], out_b[{rows_b}], x[{cols}]"),
                actual: format!(
                    "out_a[{}], out_b[{}], x[{}]",
                    out_a.len(),
                    out_b.len(),
                    x.len()
                ),
            }
            .into());
        }
        validate_weight_matrix(w_a, rows_a, cols)?;
        validate_weight_matrix(w_b, rows_b, cols)?;
        let total_rows = rows_a
            .checked_add(rows_b)
            .ok_or(TensorError::SizeOverflow)?;
        let work = total_rows.saturating_mul(cols);
        if self.pool.num_threads() <= 1 || work < 120_000 {
            self.matvec_weight_range(&mut out_a[..rows_a], w_a, 0, &x[..cols], cols);
            self.matvec_weight_range(&mut out_b[..rows_b], w_b, 0, &x[..cols], cols);
            return Ok(());
        }

        let a_ptr = SendMutPtr::new(out_a.as_mut_ptr());
        let b_ptr = SendMutPtr::new(out_b.as_mut_ptr());
        let min_rows = (16_384 / cols.max(1)).max(4);
        self.pool.parallel_for(total_rows, min_rows, |s, e| {
            if s < rows_a {
                let e_a = e.min(rows_a);
                let len = e_a - s;
                // SAFETY: Disjoint subslice `[s..e_a]` of `out_a` preserving provenance.
                let slice_a = unsafe { std::slice::from_raw_parts_mut(a_ptr.add(s), len) };
                self.matvec_weight_range(slice_a, w_a, s, &x[..cols], cols);
            }
            if e > rows_a {
                let s_b = s.saturating_sub(rows_a);
                let e_b = e - rows_a;
                let len = e_b - s_b;
                // SAFETY: Disjoint subslice `[s_b..e_b]` of `out_b` preserving provenance.
                let slice_b = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(s_b), len) };
                self.matvec_weight_range(slice_b, w_b, s_b, &x[..cols], cols);
            }
        });
        Ok(())
    }

    /// Fused 3-matrix parallel GEMV (`Q`, `K`, `V` projections) in a SINGLE thread-pool barrier!
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_weight_triple(
        &self,
        out_a: &mut [f32],
        w_a: WeightMatrixRef<'_>,
        rows_a: usize,
        out_b: &mut [f32],
        w_b: WeightMatrixRef<'_>,
        rows_b: usize,
        out_c: &mut [f32],
        w_c: WeightMatrixRef<'_>,
        rows_c: usize,
        x: &[f32],
        cols: usize,
    ) -> Result<(), RuntimeError> {
        if out_a.len() < rows_a || out_b.len() < rows_b || out_c.len() < rows_c || x.len() < cols {
            return Err(TensorError::ShapeMismatch {
                expected: format!("out_a[{rows_a}], out_b[{rows_b}], out_c[{rows_c}], x[{cols}]"),
                actual: format!(
                    "out_a[{}], out_b[{}], out_c[{}], x[{}]",
                    out_a.len(),
                    out_b.len(),
                    out_c.len(),
                    x.len()
                ),
            }
            .into());
        }
        validate_weight_matrix(w_a, rows_a, cols)?;
        validate_weight_matrix(w_b, rows_b, cols)?;
        validate_weight_matrix(w_c, rows_c, cols)?;
        let ab = rows_a
            .checked_add(rows_b)
            .ok_or(TensorError::SizeOverflow)?;
        let total_rows = ab.checked_add(rows_c).ok_or(TensorError::SizeOverflow)?;
        let work = total_rows.saturating_mul(cols);
        if self.pool.num_threads() <= 1 || work < 120_000 {
            self.matvec_weight_range(&mut out_a[..rows_a], w_a, 0, &x[..cols], cols);
            self.matvec_weight_range(&mut out_b[..rows_b], w_b, 0, &x[..cols], cols);
            self.matvec_weight_range(&mut out_c[..rows_c], w_c, 0, &x[..cols], cols);
            return Ok(());
        }

        let a_ptr = SendMutPtr::new(out_a.as_mut_ptr());
        let b_ptr = SendMutPtr::new(out_b.as_mut_ptr());
        let c_ptr = SendMutPtr::new(out_c.as_mut_ptr());
        let min_rows = (16_384 / cols.max(1)).max(4);
        self.pool.parallel_for(total_rows, min_rows, |s, e| {
            if s < rows_a {
                let e_a = e.min(rows_a);
                let len = e_a - s;
                // SAFETY: Disjoint subslice `[s..e_a]` of `out_a` preserving provenance.
                let slice_a = unsafe { std::slice::from_raw_parts_mut(a_ptr.add(s), len) };
                self.matvec_weight_range(slice_a, w_a, s, &x[..cols], cols);
            }
            if e > rows_a && s < ab {
                let s_b = s.saturating_sub(rows_a);
                let e_b = e.min(ab) - rows_a;
                let len = e_b - s_b;
                // SAFETY: Disjoint subslice `[s_b..e_b]` of `out_b` preserving provenance.
                let slice_b = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(s_b), len) };
                self.matvec_weight_range(slice_b, w_b, s_b, &x[..cols], cols);
            }
            if e > ab {
                let s_c = s.saturating_sub(ab);
                let e_c = e - ab;
                let len = e_c - s_c;
                // SAFETY: Disjoint subslice `[s_c..e_c]` of `out_c` preserving provenance.
                let slice_c = unsafe { std::slice::from_raw_parts_mut(c_ptr.add(s_c), len) };
                self.matvec_weight_range(slice_c, w_c, s_c, &x[..cols], cols);
            }
        });
        Ok(())
    }

    /// Batched matrix-matrix multiply for prefill: `out[m, n] = x[m, k] * w[n, k]^T`.
    ///
    /// For FP32 weights, dispatches to register-tiled AVX-512 (4x4) or AVX2 (4x2) GEMM.
    /// For quantized weights (`F16`, `BF16`, `Q8_0`, `Q4_0`), partitions across tokens/rows
    /// using fused SIMD quantized kernels without full FP32 weight expansion.
    pub fn matmul_nt_weight(
        &self,
        out: &mut [f32],
        x: &[f32],
        w: WeightMatrixRef<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), RuntimeError> {
        if m == 0 || n == 0 {
            return validate_weight_representation(w);
        }
        if m == 1 {
            return self.matvec_weight(out, w, x, n, k);
        }
        let mn = m.checked_mul(n).ok_or(TensorError::SizeOverflow)?;
        let mk = m.checked_mul(k).ok_or(TensorError::SizeOverflow)?;
        if out.len() < mn || x.len() < mk {
            return Err(TensorError::ShapeMismatch {
                expected: format!("out[{m}*{n}], x[{m}*{k}]"),
                actual: format!("out[{}], x[{}]", out.len(), x.len()),
            }
            .into());
        }
        validate_weight_matrix(w, n, k)?;

        match w {
            WeightMatrixRef::F32(wf) => {
                let out_ptr = SendMutPtr::new(out.as_mut_ptr());
                let kernel = self.kernel_level;
                // Partition across output columns `r in 0..n` so each thread reads a disjoint
                // contiguous block of weight matrix `W` (excellent L2/L3 cache locality for W!)
                // and writes strictly disjoint columns `[r0..r1]` of every row `t in 0..m`
                // directly through `out_ptr` (zero overlapping `&mut [f32]` aliasing!).
                let min_cols = 32usize;
                self.pool.parallel_for(n, min_cols, |r0, r1| {
                    let n_chunk = r1 - r0;
                    let w_chunk = &wf[r0 * k..r1 * k];
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    match kernel {
                        CpuKernelLevel::Avx512 => {
                            // SAFETY: Runtime CPUID verified AVX-512F; `x`, `w_chunk`, and `out_ptr`
                            // bounds were validated upfront; columns `[r0..r1]` are disjoint per worker.
                            unsafe {
                                simd_x86::matmul_nt_f32_avx512(
                                    out_ptr.as_ptr(),
                                    n,
                                    r0,
                                    x,
                                    w_chunk,
                                    m,
                                    n_chunk,
                                    k,
                                );
                            }
                            return;
                        }
                        CpuKernelLevel::Avx2Fma => {
                            // SAFETY: Runtime CPUID verified AVX2+FMA; `x`, `w_chunk`, and `out_ptr`
                            // bounds were validated upfront; columns `[r0..r1]` are disjoint per worker.
                            unsafe {
                                simd_x86::matmul_nt_f32_avx2_fma(
                                    out_ptr.as_ptr(),
                                    n,
                                    r0,
                                    x,
                                    w_chunk,
                                    m,
                                    n_chunk,
                                    k,
                                );
                            }
                            return;
                        }
                        CpuKernelLevel::Scalar => {}
                    }
                    // SAFETY: `x`, `w_chunk`, and `out_ptr` bounds were validated upfront;
                    // columns `[r0..r1]` are strictly disjoint across workers.
                    unsafe {
                        scalar::matmul_nt_f32_scalar_ptr(
                            out_ptr.as_ptr(),
                            n,
                            r0,
                            x,
                            w_chunk,
                            m,
                            n_chunk,
                            k,
                        );
                    }
                });
                Ok(())
            }
            _ => {
                // Quantized/BF16/F16 prefill: parallelize across output rows `r in 0..n`, and tile
                // into 8-row L1/L2 cache panels so each weight panel stays cache-resident across all `m` tokens!
                let out_ptr = SendMutPtr::new(out.as_mut_ptr());
                self.pool.parallel_for(n, 16, |r0, r1| {
                    const ROW_TILE: usize = 8;

                    let mut sub = r0;
                    while sub < r1 {
                        let tile_len = (r1 - sub).min(ROW_TILE);
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        let paired = if self.q4k_pair_prefill
                            && self.kernel_level != CpuKernelLevel::Scalar
                            && let WeightMatrixRef::Gguf {
                                dtype: DType::GgufQ4K,
                                data,
                            } = w
                        {
                            let stride = (k / nc_quant::GGUF_QK256) * nc_quant::GGUF_Q4_K_BYTES;
                            let weights = &data[sub * stride..(sub + tile_len) * stride];
                            let paired = m - m % 2;
                            for t in (0..paired).step_by(2) {
                                let x0 = &x[t * k..(t + 1) * k];
                                let x1 = &x[(t + 1) * k..(t + 2) * k];
                                // SAFETY: this worker owns only its column tile; the two
                                // output rows are distinct and in bounds. Whole Q4_K rows
                                // and x lengths were validated, CPUID verified AVX2+FMA.
                                unsafe {
                                    let o0 = std::slice::from_raw_parts_mut(
                                        out_ptr.add(t * n + sub),
                                        tile_len,
                                    );
                                    let o1 = std::slice::from_raw_parts_mut(
                                        out_ptr.add((t + 1) * n + sub),
                                        tile_len,
                                    );
                                    simd_x86::matvec_gguf_q4_k_pair_avx2_fma(
                                        [o0, o1],
                                        weights,
                                        [x0, x1],
                                        k,
                                    );
                                }
                            }
                            paired
                        } else {
                            0
                        };
                        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                        let paired = 0;
                        for t in paired..m {
                            let x_row = &x[t * k..(t + 1) * k];

                            // SAFETY: Only this worker owns columns `[sub..sub+tile_len]` of row `t`.
                            let dst_row = unsafe {
                                std::slice::from_raw_parts_mut(out_ptr.add(t * n + sub), tile_len)
                            };
                            self.matvec_weight_range(dst_row, w, sub, x_row, k);
                        }
                        sub += tile_len;
                    }
                });
                Ok(())
            }
        }
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        self.kernel_level.name()
    }

    fn device(&self) -> Device {
        Device::Cpu
    }

    fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    fn rmsnorm(
        &self,
        out: &mut [f32],
        x: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<(), RuntimeError> {
        if out.len() != x.len() || weight.len() != x.len() || x.is_empty() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("matching non-empty slices of len {}", x.len()),
                actual: format!("out:{}, w:{}", out.len(), weight.len()),
            }
            .into());
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if matches!(
            self.kernel_level,
            CpuKernelLevel::Avx2Fma | CpuKernelLevel::Avx512
        ) {
            // SAFETY: Runtime CPUID verified AVX2+FMA and slice lengths match.
            unsafe {
                simd_x86::rmsnorm_avx2_fma(out, x, weight, eps);
            }
            return Ok(());
        }
        scalar::rmsnorm_scalar(out, x, weight, eps);
        Ok(())
    }

    fn matvec_f32(
        &self,
        out: &mut [f32],
        w: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(), RuntimeError> {
        self.matvec_weight(out, WeightMatrixRef::F32(w), x, rows, cols)
    }

    fn matmul_nt_f32(
        &self,
        out: &mut [f32],
        x: &[f32],
        w: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), RuntimeError> {
        self.matmul_nt_weight(out, x, WeightMatrixRef::F32(w), m, n, k)
    }

    fn softmax_inplace(&self, vals: &mut [f32]) -> Result<(), RuntimeError> {
        if vals.is_empty() {
            return Err(TensorError::EmptyTensor.into());
        }
        scalar::softmax_inplace_scalar(vals);
        Ok(())
    }

    fn apply_rope_head(
        &self,
        head: &mut [f32],
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(), RuntimeError> {
        let half = head.len() / 2;
        if !head.len().is_multiple_of(2) || cos.len() < half || sin.len() < half {
            return Err(TensorError::ShapeMismatch {
                expected: format!("even head_dim with cos/sin >= {half}"),
                actual: format!("head:{}, cos:{}, sin:{}", head.len(), cos.len(), sin.len()),
            }
            .into());
        }
        scalar::apply_rope_head_scalar(head, cos, sin);
        Ok(())
    }

    fn swiglu_inplace(&self, gate: &mut [f32], up: &[f32]) -> Result<(), RuntimeError> {
        if gate.len() != up.len() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("len {}", gate.len()),
                actual: format!("len {}", up.len()),
            }
            .into());
        }
        scalar::swiglu_inplace_scalar(gate, up);
        Ok(())
    }

    fn add_inplace(&self, dst: &mut [f32], src: &[f32]) -> Result<(), RuntimeError> {
        if dst.len() != src.len() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("len {}", dst.len()),
                actual: format!("len {}", src.len()),
            }
            .into());
        }
        scalar::add_inplace_scalar(dst, src);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_quant::{quantize_f16, quantize_q4_0, quantize_q8_0};

    #[test]
    fn simd_matches_scalar_for_gemv_gemm_rmsnorm_and_quant() {
        let scalar_be = CpuBackend::new(BackendKind::CpuScalar, Some(1));
        let simd_be = CpuBackend::new(BackendKind::CpuSimd, Some(4));

        let rows = 131;
        let cols = 128; // multiple of 32 for Q8/Q4
        let m = 9;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let x: Vec<f32> = (0..m * cols)
            .map(|i| (((i * 19) % 83) as f32 - 41.0) * 0.02)
            .collect();

        // 1. FP32 GEMV parity
        let mut y_sc = vec![0.0f32; rows];
        let mut y_si = vec![0.0f32; rows];
        scalar_be
            .matvec_f32(&mut y_sc, &w, &x[..cols], rows, cols)
            .unwrap();
        simd_be
            .matvec_f32(&mut y_si, &w, &x[..cols], rows, cols)
            .unwrap();
        let max_ae: f32 = y_sc
            .iter()
            .zip(y_si.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_ae < 1e-4, "GEMV SIMD vs Scalar maxAE={max_ae}");

        // 2. FP32 GEMM parity
        let mut c_sc = vec![0.0f32; m * rows];
        let mut c_si = vec![0.0f32; m * rows];
        scalar_be
            .matmul_nt_f32(&mut c_sc, &x, &w, m, rows, cols)
            .unwrap();
        simd_be
            .matmul_nt_f32(&mut c_si, &x, &w, m, rows, cols)
            .unwrap();
        let max_gemm: f32 = c_sc
            .iter()
            .zip(c_si.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_gemm < 1e-4, "GEMM SIMD vs Scalar maxAE={max_gemm}");

        // 3. RMSNorm parity
        let mut rn_sc = vec![0.0f32; cols];
        let mut rn_si = vec![0.0f32; cols];
        scalar_be
            .rmsnorm(&mut rn_sc, &x[..cols], &w[..cols], 1e-6)
            .unwrap();
        simd_be
            .rmsnorm(&mut rn_si, &x[..cols], &w[..cols], 1e-6)
            .unwrap();
        let max_rn: f32 = rn_sc
            .iter()
            .zip(rn_si.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_rn < 1e-5, "RMSNorm SIMD vs Scalar maxAE={max_rn}");

        // 4. F16, Q8_0, Q4_0 SIMD vs Scalar exact kernel parity
        let wf16 = quantize_f16(&w);
        let mut f16_sc = vec![0.0f32; rows];
        let mut f16_si = vec![0.0f32; rows];
        scalar_be
            .matvec_weight(
                &mut f16_sc,
                WeightMatrixRef::F16(&wf16),
                &x[..cols],
                rows,
                cols,
            )
            .unwrap();
        simd_be
            .matvec_weight(
                &mut f16_si,
                WeightMatrixRef::F16(&wf16),
                &x[..cols],
                rows,
                cols,
            )
            .unwrap();
        let max_f16: f32 = f16_sc
            .iter()
            .zip(f16_si.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_f16 < 1e-4, "F16 SIMD vs Scalar maxAE={max_f16}");

        let wq8 = quantize_q8_0(&w).unwrap();
        let mut q8_sc = vec![0.0f32; rows];
        let mut q8_si = vec![0.0f32; rows];
        scalar_be
            .matvec_weight(
                &mut q8_sc,
                WeightMatrixRef::Q8_0(&wq8),
                &x[..cols],
                rows,
                cols,
            )
            .unwrap();
        simd_be
            .matvec_weight(
                &mut q8_si,
                WeightMatrixRef::Q8_0(&wq8),
                &x[..cols],
                rows,
                cols,
            )
            .unwrap();
        let max_q8: f32 = q8_sc
            .iter()
            .zip(q8_si.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_q8 < 1e-4, "Q8_0 SIMD vs Scalar maxAE={max_q8}");

        let wq4 = quantize_q4_0(&w).unwrap();
        let mut q4_sc = vec![0.0f32; rows];
        let mut q4_si = vec![0.0f32; rows];
        scalar_be
            .matvec_weight(
                &mut q4_sc,
                WeightMatrixRef::Q4_0(&wq4),
                &x[..cols],
                rows,
                cols,
            )
            .unwrap();
        simd_be
            .matvec_weight(
                &mut q4_si,
                WeightMatrixRef::Q4_0(&wq4),
                &x[..cols],
                rows,
                cols,
            )
            .unwrap();
        let max_q4: f32 = q4_sc
            .iter()
            .zip(q4_si.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_q4 < 1e-4, "Q4_0 SIMD vs Scalar maxAE={max_q4}");
    }
}
