//! Neural Systems CUDA GPU Compute Backend (`ns-cuda`).
//!
//! Dynamically loads the host NVIDIA CUDA Driver (`nvcuda.dll` / `libcuda.so.1`) and JIT-compiles
//! pure-Rust PTX compute kernels via `cuModuleLoadDataEx` with zero `nvcc` or CUDA Toolkit
//! dependency. Supports full GPU execution and hybrid CPU/GPU layer offloading with VRAM budgeting.

pub mod context;
pub mod cublas;
pub mod device;
pub mod driver;
mod gemv;
pub mod graph;
pub mod memory;
pub mod module;
pub mod plan;
pub mod profiler;
pub mod ptx_flash_v2;
pub mod ptx_fusion_v3;
pub mod ptx_kernels;
pub mod ptx_kv_v2;
pub mod ptx_native_gemm;
pub mod ptx_train;
pub mod ptx_train_v3;
pub mod ptx_v2;

use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard};

use ns_core::{DType, DeviceError, RopeStyle};

pub use context::{CudaContext, CudaEvent, CudaStream};
pub use cublas::{CublasHandle, GemmDataType, GemmOp};
pub use device::{CudaDevice, discover_cuda_devices};
pub use driver::CudaDriver;
pub use graph::{CudaGraph, CudaGraphExec};
pub use memory::{CudaAllocator, CudaBuffer, CudaMemoryPool, CudaMemoryStats, PinnedHostBuffer};
pub use module::{CudaKernel, CudaModule, LaunchConfig};
pub use plan::{CudaExecutionPlan, ExecutionMode, HybridCostEstimate};
pub use profiler::{CudaOpStat, CudaProfiler};
pub use ptx_fusion_v3::{
    ADAMW8_GPU_BLOCK_SIZE, AdamW8BlockDescGpu, ChunkDescGpu, MULTI_TENSOR_CHUNK_ELEMS,
    ParamMeta8Gpu, ParamMetaGpu, build_adamw8_blocks, build_multi_tensor_chunks,
};
use ptx_kv_v2::{TypedKvLayout, typed_kv_batch};
pub use ptx_kv_v2::{
    checked_typed_kv_cache_bytes, kv_dtype_mode, kv_head_bytes, kv_token_stride_bytes,
};
pub use ptx_native_gemm::GemmBackend;

/// Ampere `sm_80+` Tensor-Core MMA SRAM-Tiled Attention kernels (`hd ∈ {32, 64, 128}`, BF16/FP16).
#[derive(Debug)]
struct FlashV2MmaKernels {
    _module: CudaModule,
    fwd_bf16: [CudaKernel; 3],
    fwd_f16: [CudaKernel; 3],
    bwd_bf16: [CudaKernel; 3],
    bwd_f16: [CudaKernel; 3],
}

/// EXPERIMENTAL Ampere `sm_80+` Pure-Rust Tensor Core MMA GEMM kernels (`BF16`/`FP16` NT).
#[derive(Debug)]
struct NativeGemmMmaKernels {
    _module: CudaModule,
    nt_bf16: CudaKernel,
    nt_f16: CudaKernel,
}

#[derive(Debug, Clone, Copy)]
enum NativeMmaTile {
    Square32,
    WideN64,
}

impl NativeMmaTile {
    const fn n(self) -> u32 {
        match self {
            Self::Square32 => 32,
            Self::WideN64 => 64,
        }
    }
}

/// Explicitly loaded experimental shared-to-register LDMATRIX GEMM kernels.
/// Borrows a backend's existing stream; keep this handle alive until queued
/// work completes. Drop synchronizes before unloading its separate module.
#[derive(Debug)]
pub struct ExperimentalLdmatrixGemm<'a> {
    kernels: NativeGemmMmaKernels,
    stream: &'a CudaStream,
    tile: NativeMmaTile,
}

impl ExperimentalLdmatrixGemm<'_> {
    /// Same raw NT shape, alignment and address-arithmetic checks as legacy
    /// Native MMA. The caller still owns live device allocations, lengths,
    /// non-overlap, and lifetime through stream completion.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_raw(
        &self,
        c_ptr: u64,
        a_ptr: u64,
        b_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        half_type: GemmDataType,
    ) -> Result<(), DeviceError> {
        launch_native_mma_nt(
            &self.kernels,
            self.stream,
            self.tile,
            c_ptr,
            a_ptr,
            b_ptr,
            m,
            n,
            k,
            alpha,
            beta,
            half_type,
        )
    }
}

impl Drop for ExperimentalLdmatrixGemm<'_> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_native_mma_nt(
    kernels: &NativeGemmMmaKernels,
    stream: &CudaStream,
    tile: NativeMmaTile,
    c_ptr: u64,
    a_ptr: u64,
    b_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
    half_type: GemmDataType,
) -> Result<(), DeviceError> {
    let kernel = match half_type {
        GemmDataType::BF16 => &kernels.nt_bf16,
        GemmDataType::F16 => &kernels.nt_f16,
        other => {
            return Err(DeviceError::BackendFailure(format!(
                "NsNativeGemm MMA supports BF16/F16 only, got {other:?}"
            )));
        }
    };
    let [mut m32, mut n32, mut k32] =
        ptx_native_gemm::native_dimensions([m, n, k], [a_ptr, b_ptr, c_ptr], 32, 2)?;
    if m32 == 0 || n32 == 0 {
        return Ok(());
    }
    let mut p_c = c_ptr;
    let mut p_a = a_ptr;
    let mut p_b = b_ptr;
    let mut al = alpha;
    let mut be = beta;
    let mut args: [*mut c_void; 8] = [
        (&raw mut p_c).cast(),
        (&raw mut p_a).cast(),
        (&raw mut p_b).cast(),
        (&raw mut m32).cast(),
        (&raw mut n32).cast(),
        (&raw mut k32).cast(),
        (&raw mut al).cast(),
        (&raw mut be).cast(),
    ];
    let cols = tile.n();
    let cfg = LaunchConfig {
        grid: (n32.div_ceil(cols), m32.div_ceil(32), 1),
        block: (cols * 4, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: Native variants share the validated PTX argument ABI; their
    // selected geometry matches the compiled entry (32x32 or 32x64 CTA).
    unsafe { kernel.launch(cfg, stream, &mut args) }
}

/// Compiled GPU kernel table bound to a live [`CudaContext`].
#[derive(Debug)]
pub struct CudaBackend {
    ctx: CudaContext,
    allocator: Arc<CudaAllocator>,
    pool: CudaMemoryPool,
    stream: CudaStream,
    model_submission: Mutex<()>,
    cublas: Option<CublasHandle>,
    _module: CudaModule,
    _module_v2: CudaModule,
    _module_train: CudaModule,
    _module_train_v3: CudaModule,
    _module_flash_v2: CudaModule,
    _module_fusion_v3: CudaModule,
    _module_kv_v2: CudaModule,
    flash_v2_mma: Option<FlashV2MmaKernels>,
    native_gemm_mma: Option<NativeGemmMmaKernels>,
    // Stage A
    k_add: CudaKernel,
    k_add_inplace: CudaKernel,
    k_mul: CudaKernel,
    k_scale: CudaKernel,
    k_copy: CudaKernel,
    k_silu_mul_inplace: CudaKernel,
    k_rmsnorm: CudaKernel,
    k_qk_rmsnorm: CudaKernel,
    k_softmax: CudaKernel,
    k_emb_f32: CudaKernel,
    k_emb_f16: CudaKernel,
    k_emb_bf16: CudaKernel,
    k_rope_half: CudaKernel,
    k_rope_interleaved: CudaKernel,
    // Stage B
    k_gemv_f32: CudaKernel,
    k_gemv_f16: CudaKernel,
    k_gemv_bf16: CudaKernel,
    k_gemm_nt_f32: CudaKernel,
    // Stage C
    k_kv_write: CudaKernel,
    k_gqa_decode_attn: CudaKernel,
    // Stage D
    k_gemv_ns_q8_0: CudaKernel,
    k_gemv_ns_q4_0: CudaKernel,
    k_gemv_gguf_q8_0: CudaKernel,
    k_gemv_gguf_q4_0: CudaKernel,
    k_gemv_gguf_q5_0: CudaKernel,
    k_gemv_gguf_q4_k: CudaKernel,
    k_gemv_gguf_q6_k: CudaKernel,
    // NS CUDA v2 (Batched Prefill, Casts, Tiled GEMM, Graph-Indirect Decode)
    k_cast_f32_to_bf16: CudaKernel,
    k_cast_bf16_to_f32: CudaKernel,
    k_cast_f32_to_f16: CudaKernel,
    k_cast_f16_to_f32: CudaKernel,
    k_emb_batched_f32: CudaKernel,
    k_emb_batched_f16: CudaKernel,
    k_emb_batched_bf16: CudaKernel,
    k_rmsnorm_batched: CudaKernel,
    k_add_bias_batched: CudaKernel,
    k_qk_rmsnorm_batched: CudaKernel,
    k_rope_batched_half: CudaKernel,
    k_rope_batched_interleaved: CudaKernel,
    k_kv_write_batched: CudaKernel,
    k_gqa_prefill_attn: CudaKernel,
    k_gemm_f32_tiled: CudaKernel,
    k_emb_ind_f32: CudaKernel,
    k_emb_ind_f16: CudaKernel,
    k_emb_ind_bf16: CudaKernel,
    k_rope_ind_half: CudaKernel,
    k_rope_ind_interleaved: CudaKernel,
    k_kv_write_ind: CudaKernel,
    k_gqa_decode_attn_ind: CudaKernel,
    // Phase III Training Kernels
    k_emb_bwd_scatter: CudaKernel,
    k_rmsnorm_fwd_train: CudaKernel,
    k_rmsnorm_bwd: CudaKernel,
    k_rope_fwd_batch_half: CudaKernel,
    k_rope_bwd_batch_half: CudaKernel,
    k_swiglu_fwd_train: CudaKernel,
    k_swiglu_bwd: CudaKernel,
    k_flash_gqa_fwd: CudaKernel,
    k_flash_attn_bwd_dq: CudaKernel,
    k_flash_attn_bwd_dkv: CudaKernel,
    k_ce_fwd_bwd: CudaKernel,
    k_grad_norm_sq: CudaKernel,
    k_scale_inplace: CudaKernel,
    k_fused_adamw: CudaKernel,
    // Tensor-Core Batched Attention helpers (PTX kernels 15..20)
    k_bshd_to_bhsd_expand: CudaKernel,
    k_bhsd_to_bshd_reduce: CudaKernel,
    k_causal_softmax_lse: CudaKernel,
    k_attn_row_d_bhsd: CudaKernel,
    k_attn_recompute_p: CudaKernel,
    k_attn_bwd_ds: CudaKernel,
    // NS CUDA v3 Native Mixed-Precision (BF16/FP16) Training Kernels (13 kernels)
    k_rmsnorm_fwd_half: CudaKernel,
    k_res_rmsnorm_fwd_half: CudaKernel,
    k_add_f32_half: CudaKernel,
    k_rmsnorm_bwd_half_add: CudaKernel,
    k_rope_batched_u16: CudaKernel,
    k_swiglu_fwd_u16: CudaKernel,
    k_swiglu_bwd_u16: CudaKernel,
    k_bshd_to_bhsd_expand_u16: CudaKernel,
    k_bhsd_to_bshd_reduce_u16: CudaKernel,
    k_causal_softmax_lse_u16: CudaKernel,
    k_attn_row_d_bhsd_u16: CudaKernel,
    k_attn_recompute_p_u16: CudaKernel,
    k_attn_bwd_ds_u16: CudaKernel,
    // NS Flash v2 Universal sm_70 SRAM-Tiled Attention (8 kernels)
    k_attn_row_d_bshd_u16: CudaKernel,
    k_attn_row_d_bshd_f32: CudaKernel,
    k_tiled_fwd_f32: [CudaKernel; 3],
    k_tiled_bwd_f32: [CudaKernel; 3],
    // NS Fusion v3: Multi-Tensor Optimizer, Fused Bwd+Cast, Graph-Indirect CE & Vectorized GEMV (11 kernels)
    k_mt_grad_norm_sq: CudaKernel,
    k_mt_adamw: CudaKernel,
    k_mt_adamw8: CudaKernel,
    k_mt_zero_grad: CudaKernel,
    k_rmsnorm_bwd_half_add_cast: CudaKernel,
    k_cast_3buf_half: CudaKernel,
    k_ce_fwd_bwd_ind: CudaKernel,
    k_gemv_bf16_vec8: CudaKernel,
    k_gemv_f16_vec8: CudaKernel,
    k_gemv_bf16_vec2: CudaKernel,
    k_gemv_f16_vec2: CudaKernel,
    k_gemv_f32_vec4: CudaKernel,
    k_gemv_ns_q8_0_vec4: CudaKernel,
    k_gemv_gguf_q8_0_vec4: CudaKernel,
    // NS Quant v2 & Compressed Warp-Parallel KV-Cache (8 kernels)
    k_gemv_ns_q6_0: CudaKernel,
    k_gemv_ns_q5_0: CudaKernel,
    k_gemv_ns_q3_0: CudaKernel,
    k_gemv_ns_q2_0: CudaKernel,
    k_kv_write_ind_typed: CudaKernel,
    k_kv_write_batch_typed: CudaKernel,
    k_gqa_decode_attn_warp_typed: CudaKernel,
    k_prefill_gqa_attn_typed: CudaKernel,
}

impl CudaBackend {
    /// Initializes CUDA device `ordinal`, retains primary context, loads optional cuBLAS, and JIT-compiles all PTX kernels.
    pub fn new(ordinal: usize, vram_budget_bytes: Option<u64>) -> Result<Self, DeviceError> {
        let device = CudaDevice::new(ordinal)?;
        let ctx = CudaContext::new(device)?;
        let allocator = CudaAllocator::new(ctx.clone(), vram_budget_bytes);
        let pool = CudaMemoryPool::new(Arc::clone(&allocator), 256 * 1024 * 1024);
        let stream = CudaStream::new(ctx.clone())?;
        let cublas = CublasHandle::new(ctx.clone(), &stream, true).ok();
        let module = CudaModule::from_ptx(ctx.clone(), ptx_kernels::NS_CUDA_PTX_MODULE)?;
        let module_v2 = CudaModule::from_ptx(ctx.clone(), ptx_v2::NS_CUDA_PTX_V2_MODULE)?;
        let module_train = CudaModule::from_ptx(ctx.clone(), ptx_train::NS_CUDA_PTX_TRAIN_MODULE)?;
        let module_train_v3 =
            CudaModule::from_ptx(ctx.clone(), ptx_train_v3::NS_CUDA_PTX_TRAIN_V3_MODULE)?;
        let flash_v2_sm70_src = ptx_flash_v2::build_sm70_flash_v2_ptx();
        let module_flash_v2 = CudaModule::from_ptx(ctx.clone(), &flash_v2_sm70_src)?;
        let module_fusion_v3 =
            CudaModule::from_ptx(ctx.clone(), ptx_fusion_v3::NS_CUDA_PTX_FUSION_V3_MODULE)?;
        let kv_v2_src = ptx_kv_v2::build_ptx_kv_v2_module();
        let module_kv_v2 = CudaModule::from_ptx(ctx.clone(), &kv_v2_src)?;
        let flash_v2_mma = if ctx.device().compute_major >= 8 {
            let sm80_src = ptx_flash_v2::build_sm80_mma_flash_v2_ptx();
            let m = CudaModule::from_ptx(ctx.clone(), &sm80_src)?;
            Some(FlashV2MmaKernels {
                fwd_bf16: [
                    m.function("ns_tiled_attn_fwd_mma_bf16_hd32")?,
                    m.function("ns_tiled_attn_fwd_mma_bf16_hd64")?,
                    m.function("ns_tiled_attn_fwd_mma_bf16_hd128")?,
                ],
                fwd_f16: [
                    m.function("ns_tiled_attn_fwd_mma_f16_hd32")?,
                    m.function("ns_tiled_attn_fwd_mma_f16_hd64")?,
                    m.function("ns_tiled_attn_fwd_mma_f16_hd128")?,
                ],
                bwd_bf16: [
                    m.function("ns_tiled_attn_bwd_mma_bf16_hd32")?,
                    m.function("ns_tiled_attn_bwd_mma_bf16_hd64")?,
                    m.function("ns_tiled_attn_bwd_mma_bf16_hd128")?,
                ],
                bwd_f16: [
                    m.function("ns_tiled_attn_bwd_mma_f16_hd32")?,
                    m.function("ns_tiled_attn_bwd_mma_f16_hd64")?,
                    m.function("ns_tiled_attn_bwd_mma_f16_hd128")?,
                ],
                _module: m,
            })
        } else {
            None
        };
        let native_gemm_mma = if ctx.device().compute_major >= 8 {
            let ng_src = ptx_native_gemm::build_sm80_native_gemm_ptx();
            let m = CudaModule::from_ptx(ctx.clone(), &ng_src)?;
            Some(NativeGemmMmaKernels {
                nt_bf16: m.function("ns_native_gemm_nt_bf16_mma")?,
                nt_f16: m.function("ns_native_gemm_nt_f16_mma")?,
                _module: m,
            })
        } else {
            None
        };

        Ok(Self {
            k_add: module.function("ns_add_f32")?,
            k_add_inplace: module.function("ns_add_inplace_f32")?,
            k_mul: module.function("ns_mul_f32")?,
            k_scale: module.function("ns_scale_f32")?,
            k_copy: module.function("ns_copy_f32")?,
            k_silu_mul_inplace: module.function("ns_silu_mul_inplace_f32")?,
            k_rmsnorm: module.function("ns_rmsnorm_f32")?,
            k_qk_rmsnorm: module.function("ns_qk_rmsnorm_f32")?,
            k_softmax: module.function("ns_softmax_f32")?,
            k_emb_f32: module.function("ns_embedding_f32")?,
            k_emb_f16: module.function("ns_embedding_f16")?,
            k_emb_bf16: module.function("ns_embedding_bf16")?,
            k_rope_half: module.function("ns_rope_half_split_f32")?,
            k_rope_interleaved: module.function("ns_rope_interleaved_f32")?,
            k_gemv_f32: module.function("ns_gemv_f32")?,
            k_gemv_f16: module.function("ns_gemv_f16")?,
            k_gemv_bf16: module.function("ns_gemv_bf16")?,
            k_gemm_nt_f32: module.function("ns_gemm_nt_f32")?,
            k_kv_write: module.function("ns_kv_write_f32")?,
            k_gqa_decode_attn: module.function("ns_gqa_decode_attn_f32")?,
            k_gemv_ns_q8_0: module.function("ns_gemv_ns_q8_0")?,
            k_gemv_ns_q4_0: module.function("ns_gemv_ns_q4_0")?,
            k_gemv_gguf_q8_0: module.function("ns_gemv_gguf_q8_0")?,
            k_gemv_gguf_q4_0: module.function("ns_gemv_gguf_q4_0")?,
            k_gemv_gguf_q5_0: module.function("ns_gemv_gguf_q5_0")?,
            k_gemv_gguf_q4_k: module.function("ns_gemv_gguf_q4_k")?,
            k_gemv_gguf_q6_k: module.function("ns_gemv_gguf_q6_k")?,
            k_cast_f32_to_bf16: module_v2.function("ns_cast_f32_to_bf16")?,
            k_cast_bf16_to_f32: module_v2.function("ns_cast_bf16_to_f32")?,
            k_cast_f32_to_f16: module_v2.function("ns_cast_f32_to_f16")?,
            k_cast_f16_to_f32: module_v2.function("ns_cast_f16_to_f32")?,
            k_emb_batched_f32: module_v2.function("ns_embedding_batched_f32")?,
            k_emb_batched_f16: module_v2.function("ns_embedding_batched_f16")?,
            k_emb_batched_bf16: module_v2.function("ns_embedding_batched_bf16")?,
            k_rmsnorm_batched: module_v2.function("ns_rmsnorm_batched_f32")?,
            k_add_bias_batched: module_v2.function("ns_add_bias_batched_f32")?,
            k_qk_rmsnorm_batched: module_v2.function("ns_qk_rmsnorm_batched_f32")?,
            k_rope_batched_half: module_v2.function("ns_rope_batched_half_f32")?,
            k_rope_batched_interleaved: module_v2.function("ns_rope_batched_interleaved_f32")?,
            k_kv_write_batched: module_v2.function("ns_kv_write_batched_f32")?,
            k_gqa_prefill_attn: module_v2.function("ns_gqa_prefill_attn_f32")?,
            k_gemm_f32_tiled: module_v2.function("ns_gemm_f32_tiled")?,
            k_emb_ind_f32: module_v2.function("ns_embedding_indirect_f32")?,
            k_emb_ind_f16: module_v2.function("ns_embedding_indirect_f16")?,
            k_emb_ind_bf16: module_v2.function("ns_embedding_indirect_bf16")?,
            k_rope_ind_half: module_v2.function("ns_rope_indirect_half_f32")?,
            k_rope_ind_interleaved: module_v2.function("ns_rope_indirect_interleaved_f32")?,
            k_kv_write_ind: module_v2.function("ns_kv_write_indirect_f32")?,
            k_gqa_decode_attn_ind: module_v2.function("ns_gqa_decode_attn_indirect_f32")?,
            k_emb_bwd_scatter: module_train.function("ns_emb_bwd_scatter_add_f32")?,
            k_rmsnorm_fwd_train: module_train.function("ns_rmsnorm_fwd_train_f32")?,
            k_rmsnorm_bwd: module_train.function("ns_rmsnorm_bwd_f32")?,
            k_rope_fwd_batch_half: module_train.function("ns_rope_fwd_batched_half_f32")?,
            k_rope_bwd_batch_half: module_train.function("ns_rope_bwd_batched_half_f32")?,
            k_swiglu_fwd_train: module_train.function("ns_swiglu_fwd_train_f32")?,
            k_swiglu_bwd: module_train.function("ns_swiglu_bwd_f32")?,
            k_flash_gqa_fwd: module_train.function("ns_flash_causal_gqa_fwd_f32")?,
            k_flash_attn_bwd_dq: module_train.function("ns_flash_attn_bwd_d_and_dq_f32")?,
            k_flash_attn_bwd_dkv: module_train.function("ns_flash_attn_bwd_dkv_f32")?,
            k_ce_fwd_bwd: module_train.function("ns_cross_entropy_fwd_bwd_f32")?,
            k_grad_norm_sq: module_train.function("ns_grad_norm_sq_f32")?,
            k_scale_inplace: module_train.function("ns_scale_inplace_f32")?,
            k_fused_adamw: module_train.function("ns_fused_adamw_step_f32")?,
            k_bshd_to_bhsd_expand: module_train.function("ns_bshd_to_bhsd_expand_f32")?,
            k_bhsd_to_bshd_reduce: module_train.function("ns_bhsd_to_bshd_reduce_f32")?,
            k_causal_softmax_lse: module_train.function("ns_causal_softmax_lse_f32")?,
            k_attn_row_d_bhsd: module_train.function("ns_attn_row_d_bhsd_f32")?,
            k_attn_recompute_p: module_train.function("ns_attn_recompute_p_f32")?,
            k_attn_bwd_ds: module_train.function("ns_attn_bwd_ds_f32")?,
            k_rmsnorm_fwd_half: module_train_v3.function("ns_rmsnorm_fwd_f32_to_half")?,
            k_res_rmsnorm_fwd_half: module_train_v3
                .function("ns_residual_add_rmsnorm_fwd_f32_half")?,
            k_add_f32_half: module_train_v3.function("ns_add_f32_half_out_f32")?,
            k_rmsnorm_bwd_half_add: module_train_v3.function("ns_rmsnorm_bwd_half_add_dx_f32")?,
            k_rope_batched_u16: module_train_v3.function("ns_rope_batched_half_u16")?,
            k_swiglu_fwd_u16: module_train_v3.function("ns_swiglu_fwd_train_u16")?,
            k_swiglu_bwd_u16: module_train_v3.function("ns_swiglu_bwd_u16")?,
            k_bshd_to_bhsd_expand_u16: module_train_v3.function("ns_bshd_to_bhsd_expand_u16")?,
            k_bhsd_to_bshd_reduce_u16: module_train_v3.function("ns_bhsd_to_bshd_reduce_u16")?,
            k_causal_softmax_lse_u16: module_train_v3.function("ns_causal_softmax_lse_u16")?,
            k_attn_row_d_bhsd_u16: module_train_v3.function("ns_attn_row_d_bhsd_u16")?,
            k_attn_recompute_p_u16: module_train_v3.function("ns_attn_recompute_p_u16")?,
            k_attn_bwd_ds_u16: module_train_v3.function("ns_attn_bwd_ds_u16")?,
            k_attn_row_d_bshd_u16: module_flash_v2.function("ns_attn_row_d_bshd_u16")?,
            k_attn_row_d_bshd_f32: module_flash_v2.function("ns_attn_row_d_bshd_f32")?,
            k_tiled_fwd_f32: [
                module_flash_v2.function("ns_tiled_attn_fwd_f32_hd32")?,
                module_flash_v2.function("ns_tiled_attn_fwd_f32_hd64")?,
                module_flash_v2.function("ns_tiled_attn_fwd_f32_hd128")?,
            ],
            k_tiled_bwd_f32: [
                module_flash_v2.function("ns_tiled_attn_bwd_f32_hd32")?,
                module_flash_v2.function("ns_tiled_attn_bwd_f32_hd64")?,
                module_flash_v2.function("ns_tiled_attn_bwd_f32_hd128")?,
            ],
            k_mt_grad_norm_sq: module_fusion_v3.function("ns_multi_tensor_grad_norm_sq_f32")?,
            k_mt_adamw: module_fusion_v3.function("ns_multi_tensor_adamw_f32")?,
            k_mt_adamw8: module_fusion_v3.function("ns_multi_tensor_adamw8_f32")?,
            k_mt_zero_grad: module_fusion_v3.function("ns_multi_tensor_zero_grad_f32")?,
            k_rmsnorm_bwd_half_add_cast: module_fusion_v3
                .function("ns_rmsnorm_bwd_half_add_dx_and_cast_f32")?,
            k_cast_3buf_half: module_fusion_v3.function("ns_cast_3buf_f32_to_half")?,
            k_ce_fwd_bwd_ind: module_fusion_v3.function("ns_cross_entropy_fwd_bwd_indirect_f32")?,
            k_gemv_bf16_vec8: module_fusion_v3.function("ns_gemv_bf16_vec8")?,
            k_gemv_f16_vec8: module_fusion_v3.function("ns_gemv_f16_vec8")?,
            k_gemv_bf16_vec2: module_fusion_v3.function("ns_gemv_bf16_vec2")?,
            k_gemv_f16_vec2: module_fusion_v3.function("ns_gemv_f16_vec2")?,
            k_gemv_f32_vec4: module_fusion_v3.function("ns_gemv_f32_vec4")?,
            k_gemv_ns_q8_0_vec4: module_fusion_v3.function("ns_gemv_ns_q8_0_vec4")?,
            k_gemv_gguf_q8_0_vec4: module_fusion_v3.function("ns_gemv_gguf_q8_0_vec4")?,
            k_gemv_ns_q6_0: module_kv_v2.function("ns_gemv_ns_q6_0")?,
            k_gemv_ns_q5_0: module_kv_v2.function("ns_gemv_ns_q5_0")?,
            k_gemv_ns_q3_0: module_kv_v2.function("ns_gemv_ns_q3_0")?,
            k_gemv_ns_q2_0: module_kv_v2.function("ns_gemv_ns_q2_0")?,
            k_kv_write_ind_typed: module_kv_v2.function("ns_kv_write_indirect_typed")?,
            k_kv_write_batch_typed: module_kv_v2.function("ns_kv_write_batch_typed")?,
            k_gqa_decode_attn_warp_typed: module_kv_v2.function("ns_gqa_decode_attn_warp_typed")?,
            k_prefill_gqa_attn_typed: module_kv_v2.function("ns_prefill_gqa_attn_typed")?,
            ctx,
            allocator,
            pool,
            stream,
            model_submission: Mutex::new(()),
            cublas,
            _module: module,
            _module_v2: module_v2,
            _module_train: module_train,
            _module_train_v3: module_train_v3,
            _module_flash_v2: module_flash_v2,
            _module_fusion_v3: module_fusion_v3,
            _module_kv_v2: module_kv_v2,
            flash_v2_mma,
            native_gemm_mma,
        })
    }

    /// Returns whether EXPERIMENTAL pure-PTX Ampere `sm_80+` MMA Native GEMM kernels are compiled.
    #[must_use]
    pub const fn has_native_mma_gemm(&self) -> bool {
        self.native_gemm_mma.is_some()
    }

    /// EXPERIMENTAL pure-Rust Ampere `sm_80+` Tensor Core MMA GEMM:
    /// `C[m, n] = alpha * A[m, k] * B[n, k]^T + beta * C[m, n]` (`BF16`/`FP16` inputs -> `FP32` output).
    #[allow(clippy::too_many_arguments)]
    pub fn native_mma_gemm_nt_raw(
        &self,
        c_ptr: u64,
        a_ptr: u64,
        b_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        half_type: GemmDataType,
    ) -> Result<(), DeviceError> {
        let Some(ref ng) = self.native_gemm_mma else {
            return Err(DeviceError::Unavailable(
                "NsNativeGemm MMA requires Ampere sm_80+ GPU".into(),
            ));
        };
        launch_native_mma_nt(
            ng,
            &self.stream,
            NativeMmaTile::Square32,
            c_ptr,
            a_ptr,
            b_ptr,
            m,
            n,
            k,
            alpha,
            beta,
            half_type,
        )
    }

    /// Explicitly JIT and load the experimental LDMATRIX Native MMA variant.
    /// No default backend or Auto/Cublas policy change; loading only occurs
    /// on this explicit path, on Ampere sm_80+.
    pub fn load_experimental_ldmatrix_gemm(
        &self,
    ) -> Result<ExperimentalLdmatrixGemm<'_>, DeviceError> {
        if self.ctx.device().compute_major < 8 {
            return Err(DeviceError::Unavailable(
                "LDMATRIX Native GEMM requires Ampere sm_80+ GPU".into(),
            ));
        }
        let src = ptx_native_gemm::build_sm80_native_gemm_ldmatrix_ptx();
        let module = CudaModule::from_ptx(self.ctx.clone(), &src)?;
        let kernels = NativeGemmMmaKernels {
            nt_bf16: module.function("ns_native_gemm_nt_bf16_ldmatrix")?,
            nt_f16: module.function("ns_native_gemm_nt_f16_ldmatrix")?,
            _module: module,
        };
        Ok(ExperimentalLdmatrixGemm {
            kernels,
            stream: &self.stream,
            tile: NativeMmaTile::Square32,
        })
    }

    /// Explicitly load the experimental 32x64x16 CTA LDMATRIX variant.
    /// No implicit routing or legacy/default changes, only Ampere sm_80+.
    pub fn load_experimental_wide_n_gemm(
        &self,
    ) -> Result<ExperimentalLdmatrixGemm<'_>, DeviceError> {
        if self.ctx.device().compute_major < 8 {
            return Err(DeviceError::Unavailable(
                "Wide-N Native GEMM requires Ampere sm_80+ GPU".into(),
            ));
        }
        let src = ptx_native_gemm::build_sm80_native_gemm_wide_n_ptx();
        let module = CudaModule::from_ptx(self.ctx.clone(), &src)?;
        let kernels = NativeGemmMmaKernels {
            nt_bf16: module.function("ns_native_gemm_nt_bf16_wide_n")?,
            nt_f16: module.function("ns_native_gemm_nt_f16_wide_n")?,
            _module: module,
        };
        Ok(ExperimentalLdmatrixGemm {
            kernels,
            stream: &self.stream,
            tile: NativeMmaTile::WideN64,
        })
    }

    /// Returns whether Ampere `sm_80+` Tensor-Core MMA SRAM-Tiled Attention kernels are compiled.
    #[must_use]
    pub const fn has_tiled_mma_attention(&self) -> bool {
        self.flash_v2_mma.is_some()
    }

    /// Returns whether `head_dim` has a specialized SRAM-Tiled Attention kernel (`32 | 64 | 128`).
    #[must_use]
    pub const fn supports_tiled_attention_hd(hd: usize) -> bool {
        matches!(hd, 32 | 64 | 128)
    }

    /// Returns whether dynamic cuBLAS Tensor-Core GEMM is active on this backend.
    #[must_use]
    pub const fn has_cublas(&self) -> bool {
        self.cublas.is_some()
    }

    /// Returns optional reference to the active [`CublasHandle`].
    #[must_use]
    pub const fn cublas(&self) -> Option<&CublasHandle> {
        self.cublas.as_ref()
    }

    #[must_use]
    pub const fn context(&self) -> &CudaContext {
        &self.ctx
    }

    #[must_use]
    pub fn device(&self) -> &CudaDevice {
        self.ctx.device()
    }

    #[must_use]
    pub const fn allocator(&self) -> &Arc<CudaAllocator> {
        &self.allocator
    }

    #[must_use]
    pub const fn pool(&self) -> &CudaMemoryPool {
        &self.pool
    }

    #[must_use]
    pub const fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Reserves the backend's shared primary stream for one model inference submission.
    ///
    /// Hold this across graph capture, replay, copies and fallback kernels, not per
    /// launch: a second submitter on the same stream could join an active capture.
    /// Low-level callers sharing a model's backend must participate in this gate.
    /// Non-reentrant; nested operations must use the caller's existing reservation.
    pub fn lock_model_submission(&self) -> Result<MutexGuard<'_, ()>, DeviceError> {
        self.model_submission
            .lock()
            .map_err(|_| DeviceError::BackendFailure("CUDA model submission lock poisoned".into()))
    }

    /// Waits for all queued GPU operations on the primary execution stream to finish.
    pub fn synchronize(&self) -> Result<(), DeviceError> {
        self.stream.synchronize()
    }

    /// Returns tracked VRAM allocation and peak statistics.
    #[must_use]
    pub fn memory_stats(&self) -> CudaMemoryStats {
        self.pool.stats()
    }

    /// Returns whether `dtype` has a direct native GPU GEMV kernel (without FP16 upload conversion).
    #[must_use]
    pub const fn has_native_gemv_kernel(dtype: DType) -> bool {
        gemv::is_supported(dtype)
    }

    // ---- Stage A Launches ----

    /// Validate the requested extent before encoding the PTX u32 ABI.
    /// Callers pass the smallest complete-f32 capacity; partial trailing bytes are not elements.
    fn elementwise_len(n: usize, capacity: usize) -> Result<u32, DeviceError> {
        let len = u32::try_from(n).map_err(|_| {
            DeviceError::BackendFailure(format!(
                "CUDA elementwise length {n} exceeds PTX u32 range"
            ))
        })?;
        if n > capacity {
            return Err(DeviceError::BackendFailure(format!(
                "CUDA elementwise length {n} exceeds operand capacity {capacity}"
            )));
        }
        Ok(len)
    }

    pub fn add_f32(
        &self,
        dst: &mut CudaBuffer,
        a: &CudaBuffer,
        b: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst.device_ptr();
        let mut p_a = a.device_ptr();
        let mut p_b = b.device_ptr();
        let mut n32 = Self::elementwise_len(n, dst.f32_len().min(a.f32_len()).min(b.f32_len()))?;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_a).cast(),
            (&raw mut p_b).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_add_f32(u64, u64, u64, u32)` exactly.
        unsafe { self.k_add.launch(cfg, &self.stream, &mut args) }
    }

    pub fn add_inplace_f32(
        &self,
        dst: &mut CudaBuffer,
        src: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst.device_ptr();
        let mut p_src = src.device_ptr();
        let mut n32 = Self::elementwise_len(n, dst.f32_len().min(src.f32_len()))?;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_add_inplace_f32(u64, u64, u32)` exactly.
        unsafe { self.k_add_inplace.launch(cfg, &self.stream, &mut args) }
    }

    pub fn mul_f32(
        &self,
        dst: &mut CudaBuffer,
        a: &CudaBuffer,
        b: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst.device_ptr();
        let mut p_a = a.device_ptr();
        let mut p_b = b.device_ptr();
        let mut n32 = Self::elementwise_len(n, dst.f32_len().min(a.f32_len()).min(b.f32_len()))?;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_a).cast(),
            (&raw mut p_b).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_mul_f32(u64, u64, u64, u32)` exactly.
        unsafe { self.k_mul.launch(cfg, &self.stream, &mut args) }
    }

    pub fn scale_f32(
        &self,
        dst: &mut CudaBuffer,
        a: &CudaBuffer,
        alpha: f32,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst.device_ptr();
        let mut p_a = a.device_ptr();
        let mut alpha_v = alpha;
        let mut n32 = Self::elementwise_len(n, dst.f32_len().min(a.f32_len()))?;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_a).cast(),
            (&raw mut alpha_v).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_scale_f32(u64, u64, f32, u32)` exactly.
        unsafe { self.k_scale.launch(cfg, &self.stream, &mut args) }
    }

    pub fn copy_f32(
        &self,
        dst: &mut CudaBuffer,
        src: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst.device_ptr();
        let mut p_src = src.device_ptr();
        let mut n32 = Self::elementwise_len(n, dst.f32_len().min(src.f32_len()))?;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_copy_f32(u64, u64, u32)` exactly.
        unsafe { self.k_copy.launch(cfg, &self.stream, &mut args) }
    }

    pub fn silu_mul_inplace_f32(
        &self,
        gate: &mut CudaBuffer,
        up: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_gate = gate.device_ptr();
        let mut p_up = up.device_ptr();
        let mut n32 = Self::elementwise_len(n, gate.f32_len().min(up.f32_len()))?;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_gate).cast(),
            (&raw mut p_up).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_silu_mul_inplace_f32(u64, u64, u32)` exactly.
        unsafe { self.k_silu_mul_inplace.launch(cfg, &self.stream, &mut args) }
    }

    pub fn rmsnorm_f32(
        &self,
        out: &mut CudaBuffer,
        x: &CudaBuffer,
        w: &CudaBuffer,
        n: usize,
        eps: f32,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = w.device_ptr();
        let mut n32 = n as u32;
        let mut eps_v = eps;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_out).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut n32).cast(),
            (&raw mut eps_v).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(1, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_f32(u64, u64, u64, u32, f32)` exactly.
        unsafe { self.k_rmsnorm.launch(cfg, &self.stream, &mut args) }
    }

    pub fn qk_rmsnorm_inplace_f32(
        &self,
        vec: &mut CudaBuffer,
        w: &CudaBuffer,
        n_heads: usize,
        hd: usize,
        eps: f32,
    ) -> Result<(), DeviceError> {
        let mut p_vec = vec.device_ptr();
        let mut p_w = w.device_ptr();
        let mut hd32 = hd as u32;
        let mut eps_v = eps;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_vec).cast(),
            (&raw mut p_w).cast(),
            (&raw mut hd32).cast(),
            (&raw mut eps_v).cast(),
        ];
        let block = (hd as u32).next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig::linear_1d(n_heads as u32, block);
        // SAFETY: Parameter pointers match `ns_qk_rmsnorm_f32(u64, u64, u32, f32)` exactly.
        unsafe { self.k_qk_rmsnorm.launch(cfg, &self.stream, &mut args) }
    }

    /// Normalize the first `n` values, leaving any trailing capacity untouched.
    /// As in the CPU backend: NaNs propagate, an all-masked row becomes zeros,
    /// and a positive-infinity maximum (without NaNs) yields a uniform row.
    pub fn softmax_inplace_f32(&self, x: &mut CudaBuffer, n: usize) -> Result<(), DeviceError> {
        if n == 0 {
            return Ok(());
        }
        // Each thread adds 256 to its u32 index after processing an element.
        if n > x.f32_len() || n > (u32::MAX - 255) as usize {
            return Err(DeviceError::BackendFailure(format!(
                "CUDA softmax length {n} exceeds buffer capacity {} or kernel index range",
                x.f32_len()
            )));
        }
        let mut p_x = x.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 2] = [(&raw mut p_x).cast(), (&raw mut n32).cast()];
        let cfg = LaunchConfig::linear_1d(1, 256);
        // SAFETY: Parameter pointers match `ns_softmax_f32(u64, u32)` exactly.
        unsafe { self.k_softmax.launch(cfg, &self.stream, &mut args) }
    }

    pub fn embedding_lookup(
        &self,
        out: &mut CudaBuffer,
        table: &CudaBuffer,
        dtype: DType,
        token_id: u32,
        d: usize,
    ) -> Result<(), DeviceError> {
        let kernel = match dtype {
            DType::F32 => &self.k_emb_f32,
            DType::F16 => &self.k_emb_f16,
            DType::BF16 => &self.k_emb_bf16,
            other => {
                return Err(DeviceError::BackendFailure(format!(
                    "no direct GPU embedding kernel for {other}"
                )));
            }
        };
        let mut p_out = out.device_ptr();
        let mut p_tab = table.device_ptr();
        let mut tid = token_id;
        let mut d32 = d as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_out).cast(),
            (&raw mut p_tab).cast(),
            (&raw mut tid).cast(),
            (&raw mut d32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(d32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_embedding_*(u64, u64, u32, u32)` exactly.
        unsafe { kernel.launch(cfg, &self.stream, &mut args) }
    }

    pub fn apply_rope_inplace(
        &self,
        vec: &mut CudaBuffer,
        cos_ptr: u64,
        sin_ptr: u64,
        n_heads: usize,
        hd: usize,
        style: RopeStyle,
    ) -> Result<(), DeviceError> {
        let kernel = match style {
            RopeStyle::HalfSplit => &self.k_rope_half,
            RopeStyle::Interleaved => &self.k_rope_interleaved,
        };
        let mut p_vec = vec.device_ptr();
        let mut p_cos = cos_ptr;
        let mut p_sin = sin_ptr;
        let mut hd32 = hd as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_vec).cast(),
            (&raw mut p_cos).cast(),
            (&raw mut p_sin).cast(),
            (&raw mut hd32).cast(),
        ];
        let half = (hd / 2).max(1) as u32;
        let cfg = LaunchConfig::linear_1d(n_heads as u32, half);
        // SAFETY: Parameter pointers match `ns_rope_*_f32(u64, u64, u64, u32)` exactly.
        unsafe { kernel.launch(cfg, &self.stream, &mut args) }
    }

    // ---- Stage B & D GEMV / GEMM Launches ----

    pub fn gemv_weight(
        &self,
        out: &mut CudaBuffer,
        w: &CudaBuffer,
        dtype: DType,
        x: &CudaBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), DeviceError> {
        let plan = gemv::plan(
            dtype,
            rows,
            cols,
            out.byte_len(),
            w.byte_len(),
            x.byte_len(),
        )?;
        if plan.rows == 0 {
            return Ok(());
        }
        let kernel = match dtype {
            DType::F32 if cols.is_multiple_of(4) => &self.k_gemv_f32_vec4,
            DType::F32 => &self.k_gemv_f32,
            DType::F16 if plan.half_width == 8 => &self.k_gemv_f16_vec8,
            DType::F16 if plan.half_width == 2 => &self.k_gemv_f16_vec2,
            DType::F16 => &self.k_gemv_f16,
            DType::BF16 if plan.half_width == 8 => &self.k_gemv_bf16_vec8,
            DType::BF16 if plan.half_width == 2 => &self.k_gemv_bf16_vec2,
            DType::BF16 => &self.k_gemv_bf16,
            DType::Q8_0 if cols.is_multiple_of(32) => &self.k_gemv_ns_q8_0_vec4,
            DType::Q8_0 => &self.k_gemv_ns_q8_0,
            DType::Q6_0 => &self.k_gemv_ns_q6_0,
            DType::Q5_0 => &self.k_gemv_ns_q5_0,
            DType::Q4_0 => &self.k_gemv_ns_q4_0,
            DType::Q3_0 => &self.k_gemv_ns_q3_0,
            DType::Q2_0 => &self.k_gemv_ns_q2_0,
            DType::GgufQ8_0 if cols.is_multiple_of(32) => &self.k_gemv_gguf_q8_0_vec4,
            DType::GgufQ8_0 => &self.k_gemv_gguf_q8_0,
            DType::GgufQ4_0 => &self.k_gemv_gguf_q4_0,
            DType::GgufQ5_0 => &self.k_gemv_gguf_q5_0,
            DType::GgufQ4K => &self.k_gemv_gguf_q4_k,
            DType::GgufQ6K => &self.k_gemv_gguf_q6_k,
            other => {
                return Err(DeviceError::BackendFailure(format!(
                    "unsupported GPU GEMV dtype {other}"
                )));
            }
        };
        let mut p_out = out.device_ptr();
        let mut p_w = w.device_ptr();
        let mut p_x = x.device_ptr();
        let mut r32 = plan.rows;
        let mut c32 = plan.cols;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_out).cast(),
            (&raw mut p_w).cast(),
            (&raw mut p_x).cast(),
            (&raw mut r32).cast(),
            (&raw mut c32).cast(),
        ];
        // 4 warps = 128 threads per CTA, 1 warp per output row
        let cfg = LaunchConfig::linear_1d(r32.div_ceil(4), 128);
        // SAFETY: plan validated all tensor extents, packed row geometry and PTX indices.
        // Parameter pointers match `ns_gemv_*(u64, u64, u64, u32, u32)` exactly.
        unsafe { kernel.launch(cfg, &self.stream, &mut args) }
    }

    pub fn gemm_nt_f32(
        &self,
        out: &mut CudaBuffer,
        x: &CudaBuffer,
        w: &CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = w.device_ptr();
        let mut m32 = m as u32;
        let mut n32 = n as u32;
        let mut k32 = k as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_out).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut m32).cast(),
            (&raw mut n32).cast(),
            (&raw mut k32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (n32.div_ceil(4), m32, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_gemm_nt_f32(u64, u64, u64, u32, u32, u32)` exactly.
        unsafe { self.k_gemm_nt_f32.launch(cfg, &self.stream, &mut args) }
    }

    // ---- Stage C KV-Cache & Resident Attention Launches ----

    pub fn kv_write_f32(
        &self,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        pos: usize,
        kv_dim: usize,
    ) -> Result<(), DeviceError> {
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut pos32 = pos as u32;
        let mut kvd32 = kv_dim as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut pos32).cast(),
            (&raw mut kvd32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(kvd32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_kv_write_f32(u64, u64, u64, u64, u32, u32)` exactly.
        unsafe { self.k_kv_write.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attention_f32(
        &self,
        out: &mut CudaBuffer,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        t_start: usize,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut ts32 = t_start as u32;
        let mut pos32 = pos as u32;
        let mut groups32 = (n_heads / n_kv_heads) as u32;
        let mut kvd32 = (n_kv_heads * hd) as u32;
        let mut hd32 = hd as u32;
        let mut scale = 1.0f32 / (hd as f32).sqrt();
        let mut args: [*mut c_void; 10] = [
            (&raw mut p_out).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut ts32).cast(),
            (&raw mut pos32).cast(),
            (&raw mut groups32).cast(),
            (&raw mut kvd32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut scale).cast(),
        ];
        // Block size must be a power-of-two multiple of 32 covering `hd` (64, 128, 256)
        let block = (hd as u32).next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig::linear_1d(n_heads as u32, block);
        // SAFETY: Parameter pointers match `ns_gqa_decode_attn_f32` signature exactly.
        unsafe { self.k_gqa_decode_attn.launch(cfg, &self.stream, &mut args) }
    }

    // ---- NS CUDA v2: Tensor-Core GEMM, Casts, Batched Prefill & Graph-Indirect Decode ----

    /// Row-major GEMM: default to cuBLAS when loaded. Without cuBLAS, use
    /// native F32 tiled GEMM or compatible sm_80+ NT half-input/FP32-output MMA.
    /// The caller owns all addressed buffers and their lifetimes.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major_raw(
        &self,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: u64,
        a_type: GemmDataType,
        b_ptr: u64,
        b_type: GemmDataType,
        beta: f32,
        c_ptr: u64,
        c_type: GemmDataType,
        use_tf32: bool,
    ) -> Result<(), DeviceError> {
        self.gemm_row_major_with_backend_raw(
            GemmBackend::Auto,
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a_ptr,
            a_type,
            b_ptr,
            b_type,
            beta,
            c_ptr,
            c_type,
            use_tf32,
        )
    }

    /// Explicit backend selection. An unavailable or incompatible explicit
    /// backend is an error, not a silent fallback. Native F32 always performs
    /// FP32 arithmetic; `use_tf32` applies only to the cuBLAS path.
    /// Raw pointers must describe correctly typed, live, non-overlapping spans.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major_with_backend_raw(
        &self,
        backend: GemmBackend,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: u64,
        a_type: GemmDataType,
        b_ptr: u64,
        b_type: GemmDataType,
        beta: f32,
        c_ptr: u64,
        c_type: GemmDataType,
        use_tf32: bool,
    ) -> Result<(), DeviceError> {
        // Preserve the established raw GEMM empty-work policy.
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        use ptx_native_gemm::GemmRoute;
        match backend.resolve(
            self.has_cublas(),
            self.has_native_mma_gemm(),
            [op_a, op_b],
            [a_type, b_type, c_type],
        )? {
            GemmRoute::Cublas => self
                .cublas
                .as_ref()
                .ok_or_else(|| DeviceError::Unavailable("cuBLAS GEMM is not loaded".into()))?
                .gemm_row_major(
                    op_a, op_b, m, n, k, alpha, a_ptr, a_type, b_ptr, b_type, beta, c_ptr, c_type,
                    use_tf32,
                ),
            GemmRoute::NativeF32 => {
                self.gemm_f32_tiled_raw(c_ptr, a_ptr, b_ptr, m, n, k, op_a, op_b, alpha, beta)
            }
            GemmRoute::NativeMma => {
                self.native_mma_gemm_nt_raw(c_ptr, a_ptr, b_ptr, m, n, k, alpha, beta, a_type)
            }
        }
    }

    /// Built-in pure-PTX 16x16 shared-memory tiled FP32 GEMM (`NN/NT/TN/TT`, alpha/beta).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_tiled_raw(
        &self,
        c_ptr: u64,
        a_ptr: u64,
        b_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        op_a: GemmOp,
        op_b: GemmOp,
        alpha: f32,
        beta: f32,
    ) -> Result<(), DeviceError> {
        let [mut m32, mut n32, mut k32] =
            ptx_native_gemm::native_dimensions([m, n, k], [a_ptr, b_ptr, c_ptr], 16, 4)?;
        if m32 == 0 || n32 == 0 {
            return Ok(());
        }
        let mut p_c = c_ptr;
        let mut p_a = a_ptr;
        let mut p_b = b_ptr;
        let mut ta = u32::from(op_a == GemmOp::Trans);
        let mut tb = u32::from(op_b == GemmOp::Trans);
        let mut al = alpha;
        let mut be = beta;
        let mut args: [*mut c_void; 10] = [
            (&raw mut p_c).cast(),
            (&raw mut p_a).cast(),
            (&raw mut p_b).cast(),
            (&raw mut m32).cast(),
            (&raw mut n32).cast(),
            (&raw mut k32).cast(),
            (&raw mut ta).cast(),
            (&raw mut tb).cast(),
            (&raw mut al).cast(),
            (&raw mut be).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (n32.div_ceil(16), m32.div_ceil(16), 1),
            block: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_gemm_f32_tiled` signature exactly.
        unsafe { self.k_gemm_f32_tiled.launch(cfg, &self.stream, &mut args) }
    }

    pub fn cast_f32_to_bf16(
        &self,
        dst_bf16: &mut CudaBuffer,
        src_f32: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst_bf16.device_ptr();
        let mut p_src = src_f32.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_f32_to_bf16(u64, u64, u32)`.
        unsafe { self.k_cast_f32_to_bf16.launch(cfg, &self.stream, &mut args) }
    }

    pub fn cast_bf16_to_f32(
        &self,
        dst_f32: &mut CudaBuffer,
        src_bf16: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst_f32.device_ptr();
        let mut p_src = src_bf16.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_bf16_to_f32(u64, u64, u32)`.
        unsafe { self.k_cast_bf16_to_f32.launch(cfg, &self.stream, &mut args) }
    }

    pub fn cast_f32_to_f16(
        &self,
        dst_f16: &mut CudaBuffer,
        src_f32: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst_f16.device_ptr();
        let mut p_src = src_f32.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_f32_to_f16(u64, u64, u32)`.
        unsafe { self.k_cast_f32_to_f16.launch(cfg, &self.stream, &mut args) }
    }

    pub fn cast_f16_to_f32(
        &self,
        dst_f32: &mut CudaBuffer,
        src_f16: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst_f32.device_ptr();
        let mut p_src = src_f16.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_f16_to_f32(u64, u64, u32)`.
        unsafe { self.k_cast_f16_to_f32.launch(cfg, &self.stream, &mut args) }
    }

    pub fn embedding_batched(
        &self,
        out: &mut CudaBuffer,
        table: &CudaBuffer,
        dtype: DType,
        token_ids_dev: &CudaBuffer,
        seq_len: usize,
        d: usize,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_tab = table.device_ptr();
        let mut p_ids = token_ids_dev.device_ptr();
        let mut d32 = d as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_out).cast(),
            (&raw mut p_tab).cast(),
            (&raw mut p_ids).cast(),
            (&raw mut d32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (d32.div_ceil(256), seq_len as u32, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let k = match dtype {
            DType::F32 => &self.k_emb_batched_f32,
            DType::F16 => &self.k_emb_batched_f16,
            DType::BF16 => &self.k_emb_batched_bf16,
            other => {
                return Err(DeviceError::BackendFailure(format!(
                    "batched GPU embedding unsupported for {other}"
                )));
            }
        };
        // SAFETY: Parameter pointers match `ns_embedding_batched_*(u64, u64, u64, u32)`.
        unsafe { k.launch(cfg, &self.stream, &mut args) }
    }

    pub fn rmsnorm_batched_f32(
        &self,
        out: &mut CudaBuffer,
        x: &CudaBuffer,
        w: &CudaBuffer,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = w.device_ptr();
        let mut d32 = d as u32;
        let mut eps_v = eps;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_out).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut d32).cast(),
            (&raw mut eps_v).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_batched_f32`.
        unsafe { self.k_rmsnorm_batched.launch(cfg, &self.stream, &mut args) }
    }

    pub fn add_bias_batched_f32(
        &self,
        dst: &mut CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst.device_ptr();
        let mut p_b = bias.device_ptr();
        let mut c32 = cols as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_b).cast(),
            (&raw mut c32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (c32.div_ceil(256), rows as u32, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_add_bias_batched_f32`.
        unsafe { self.k_add_bias_batched.launch(cfg, &self.stream, &mut args) }
    }

    pub fn qk_rmsnorm_batched_inplace_f32(
        &self,
        vec: &mut CudaBuffer,
        w: &CudaBuffer,
        seq_len: usize,
        n_heads: usize,
        hd: usize,
        eps: f32,
    ) -> Result<(), DeviceError> {
        let mut p_v = vec.device_ptr();
        let mut p_w = w.device_ptr();
        let mut hd32 = hd as u32;
        let mut eps_v = eps;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_v).cast(),
            (&raw mut p_w).cast(),
            (&raw mut hd32).cast(),
            (&raw mut eps_v).cast(),
        ];
        let block = (hd as u32).next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig::linear_1d((seq_len * n_heads) as u32, block);
        // SAFETY: Parameter pointers match `ns_qk_rmsnorm_batched_f32`.
        unsafe {
            self.k_qk_rmsnorm_batched
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope_batched_inplace(
        &self,
        vec: &mut CudaBuffer,
        cos_table: &CudaBuffer,
        sin_table: &CudaBuffer,
        seq_len: usize,
        n_heads: usize,
        hd: usize,
        start_pos: usize,
        style: RopeStyle,
    ) -> Result<(), DeviceError> {
        let mut p_v = vec.device_ptr();
        let mut p_cos = cos_table.device_ptr();
        let mut p_sin = sin_table.device_ptr();
        let mut nh32 = n_heads as u32;
        let mut hd32 = hd as u32;
        let mut sp32 = start_pos as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_v).cast(),
            (&raw mut p_cos).cast(),
            (&raw mut p_sin).cast(),
            (&raw mut nh32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut sp32).cast(),
        ];
        let half = (hd / 2) as u32;
        let cfg = LaunchConfig {
            grid: (n_heads as u32, seq_len as u32, 1),
            block: (half.next_power_of_two().clamp(32, 256), 1, 1),
            shared_mem_bytes: 0,
        };
        let k = match style {
            RopeStyle::HalfSplit => &self.k_rope_batched_half,
            RopeStyle::Interleaved => &self.k_rope_batched_interleaved,
        };
        // SAFETY: Parameter pointers match `ns_rope_batched_*_f32`.
        unsafe { k.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_batched_f32(
        &self,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        start_pos: usize,
        seq_len: usize,
        kv_dim: usize,
    ) -> Result<(), DeviceError> {
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut sp32 = start_pos as u32;
        let mut kvd32 = kv_dim as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut sp32).cast(),
            (&raw mut kvd32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (kvd32.div_ceil(256), seq_len as u32, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_kv_write_batched_f32`.
        unsafe { self.k_kv_write_batched.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_prefill_attention_f32(
        &self,
        out: &mut CudaBuffer,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        start_pos: usize,
        seq_len: usize,
        sliding_window: Option<usize>,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut sp32 = start_pos as u32;
        let mut win32 = sliding_window.unwrap_or(0) as u32;
        let mut nh32 = n_heads as u32;
        let mut groups32 = (n_heads / n_kv_heads) as u32;
        let mut kvd32 = (n_kv_heads * hd) as u32;
        let mut hd32 = hd as u32;
        let mut scale = 1.0f32 / (hd as f32).sqrt();
        let mut args: [*mut c_void; 11] = [
            (&raw mut p_out).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut sp32).cast(),
            (&raw mut win32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut groups32).cast(),
            (&raw mut kvd32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut scale).cast(),
        ];
        let block = (hd as u32).next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig {
            grid: (n_heads as u32, seq_len as u32, 1),
            block: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_gqa_prefill_attn_f32`.
        unsafe { self.k_gqa_prefill_attn.launch(cfg, &self.stream, &mut args) }
    }

    // ---- Device-Indirect Single-Token Decode (For CUDA Graph Replay) ----

    pub fn embedding_indirect(
        &self,
        out: &mut CudaBuffer,
        table: &CudaBuffer,
        dtype: DType,
        meta_dev: &CudaBuffer,
        d: usize,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_tab = table.device_ptr();
        let mut p_meta = meta_dev.device_ptr();
        let mut d32 = d as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_out).cast(),
            (&raw mut p_tab).cast(),
            (&raw mut p_meta).cast(),
            (&raw mut d32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(d32.div_ceil(256), 256);
        let k = match dtype {
            DType::F32 => &self.k_emb_ind_f32,
            DType::F16 => &self.k_emb_ind_f16,
            DType::BF16 => &self.k_emb_ind_bf16,
            other => {
                return Err(DeviceError::BackendFailure(format!(
                    "indirect GPU embedding unsupported for {other}"
                )));
            }
        };
        // SAFETY: Parameter pointers match `ns_embedding_indirect_*`.
        unsafe { k.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope_indirect_inplace(
        &self,
        vec: &mut CudaBuffer,
        cos_table: &CudaBuffer,
        sin_table: &CudaBuffer,
        meta_dev: &CudaBuffer,
        n_heads: usize,
        hd: usize,
        style: RopeStyle,
    ) -> Result<(), DeviceError> {
        let mut p_v = vec.device_ptr();
        let mut p_cos = cos_table.device_ptr();
        let mut p_sin = sin_table.device_ptr();
        let mut p_meta = meta_dev.device_ptr();
        let mut hd32 = hd as u32;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_v).cast(),
            (&raw mut p_cos).cast(),
            (&raw mut p_sin).cast(),
            (&raw mut p_meta).cast(),
            (&raw mut hd32).cast(),
        ];
        let half = (hd / 2) as u32;
        let cfg = LaunchConfig::linear_1d(n_heads as u32, half.next_power_of_two().clamp(32, 256));
        let k = match style {
            RopeStyle::HalfSplit => &self.k_rope_ind_half,
            RopeStyle::Interleaved => &self.k_rope_ind_interleaved,
        };
        // SAFETY: Parameter pointers match `ns_rope_indirect_*_f32`.
        unsafe { k.launch(cfg, &self.stream, &mut args) }
    }

    pub fn kv_write_indirect_f32(
        &self,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        meta_dev: &CudaBuffer,
        kv_dim: usize,
    ) -> Result<(), DeviceError> {
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_meta = meta_dev.device_ptr();
        let mut kvd32 = kv_dim as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_meta).cast(),
            (&raw mut kvd32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(kvd32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_kv_write_indirect_f32`.
        unsafe { self.k_kv_write_ind.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attention_indirect_f32(
        &self,
        out: &mut CudaBuffer,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        meta_dev: &CudaBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_meta = meta_dev.device_ptr();
        let mut groups32 = (n_heads / n_kv_heads) as u32;
        let mut kvd32 = (n_kv_heads * hd) as u32;
        let mut hd32 = hd as u32;
        let mut scale = 1.0f32 / (hd as f32).sqrt();
        let mut args: [*mut c_void; 9] = [
            (&raw mut p_out).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_meta).cast(),
            (&raw mut groups32).cast(),
            (&raw mut kvd32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut scale).cast(),
        ];
        let block = (hd as u32).next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig::linear_1d(n_heads as u32, block);
        // SAFETY: Parameter pointers match `ns_gqa_decode_attn_indirect_f32`.
        unsafe {
            self.k_gqa_decode_attn_ind
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// Captures all launches recorded on `self.stream` during `f` into an instantiated [`CudaGraphExec`].
    pub fn capture_graph<F>(&self, f: F) -> Result<CudaGraphExec, DeviceError>
    where
        F: FnOnce() -> Result<(), DeviceError>,
    {
        let graph = CudaGraph::capture(&self.stream, f)?;
        graph.instantiate()
    }

    // =========================================================================
    // Phase III GPU Training Kernel Launchers
    // =========================================================================

    /// Raw-pointer FP32->BF16 cast (supports chunked offsets).
    pub fn cast_f32_to_bf16_raw(
        &self,
        dst_ptr: driver::CuDevicePtr,
        src_ptr: driver::CuDevicePtr,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst_ptr;
        let mut p_src = src_ptr;
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_f32_to_bf16`.
        unsafe { self.k_cast_f32_to_bf16.launch(cfg, &self.stream, &mut args) }
    }

    /// Raw-pointer FP32->FP16 cast (supports chunked offsets).
    pub fn cast_f32_to_f16_raw(
        &self,
        dst_ptr: driver::CuDevicePtr,
        src_ptr: driver::CuDevicePtr,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dst = dst_ptr;
        let mut p_src = src_ptr;
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_dst).cast(),
            (&raw mut p_src).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_f32_to_f16`.
        unsafe { self.k_cast_f32_to_f16.launch(cfg, &self.stream, &mut args) }
    }

    /// Embedding backward atomic scatter-add (`d_emb[ids[t]] += d_out[t]`).
    pub fn embedding_backward_f32(
        &self,
        d_emb: &mut CudaBuffer,
        d_out: &CudaBuffer,
        token_ids_dev: &CudaBuffer,
        n_tokens: usize,
        d_model: usize,
    ) -> Result<(), DeviceError> {
        let mut p_de = d_emb.device_ptr();
        let mut p_do = d_out.device_ptr();
        let mut p_ids = token_ids_dev.device_ptr();
        let mut d32 = d_model as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_de).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_ids).cast(),
            (&raw mut d32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n_tokens as u32, (d_model as u32).clamp(32, 256));
        // SAFETY: Parameter pointers match `ns_emb_bwd_scatter_add_f32`.
        unsafe { self.k_emb_bwd_scatter.launch(cfg, &self.stream, &mut args) }
    }

    /// Training RMSNorm forward saving per-row `rstd[rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd_train_f32(
        &self,
        out: &mut CudaBuffer,
        rstd: &mut CudaBuffer,
        x: &CudaBuffer,
        w: &CudaBuffer,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), DeviceError> {
        let mut p_o = out.device_ptr();
        let mut p_r = rstd.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = w.device_ptr();
        let mut d32 = d as u32;
        let mut e = eps;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_o).cast(),
            (&raw mut p_r).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut d32).cast(),
            (&raw mut e).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_fwd_train_f32`.
        unsafe {
            self.k_rmsnorm_fwd_train
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// Training RMSNorm backward (`dx` overwrite + atomic `dw` accumulation).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_f32(
        &self,
        dx: &mut CudaBuffer,
        dw: &mut CudaBuffer,
        dy: &CudaBuffer,
        x: &CudaBuffer,
        w: &CudaBuffer,
        rstd: &CudaBuffer,
        rows: usize,
        d: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dx = dx.device_ptr();
        let mut p_dw = dw.device_ptr();
        let mut p_dy = dy.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = w.device_ptr();
        let mut p_r = rstd.device_ptr();
        let mut d32 = d as u32;
        let mut args: [*mut c_void; 7] = [
            (&raw mut p_dx).cast(),
            (&raw mut p_dw).cast(),
            (&raw mut p_dy).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut p_r).cast(),
            (&raw mut d32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_bwd_f32`.
        unsafe { self.k_rmsnorm_bwd.launch(cfg, &self.stream, &mut args) }
    }

    /// Multi-batch `[B, S, H, Hd]` half-split RoPE forward or backward (in-place).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batched_train_inplace_f32(
        &self,
        vec: &mut CudaBuffer,
        cos: &CudaBuffer,
        sin: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
        n_heads: usize,
        hd: usize,
        backward: bool,
    ) -> Result<(), DeviceError> {
        let mut p_v = vec.device_ptr();
        let mut p_c = cos.device_ptr();
        let mut p_s = sin.device_ptr();
        let mut seq32 = seq_len as u32;
        let mut nh32 = n_heads as u32;
        let mut hd32 = hd as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_v).cast(),
            (&raw mut p_c).cast(),
            (&raw mut p_s).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut hd32).cast(),
        ];
        let half = (hd / 2) as u32;
        let cfg = LaunchConfig::linear_1d(
            (bsz * seq_len * n_heads) as u32,
            half.next_power_of_two().clamp(32, 128),
        );
        let k = if backward {
            &self.k_rope_bwd_batch_half
        } else {
            &self.k_rope_fwd_batch_half
        };
        // SAFETY: Parameter pointers match `ns_rope_*_batched_half_f32`.
        unsafe { k.launch(cfg, &self.stream, &mut args) }
    }

    /// Non-destructive SwiGLU forward (`out = silu(gate) * up`).
    pub fn swiglu_fwd_train_f32(
        &self,
        out: &mut CudaBuffer,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_o = out.device_ptr();
        let mut p_g = gate.device_ptr();
        let mut p_u = up.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_o).cast(),
            (&raw mut p_g).cast(),
            (&raw mut p_u).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_swiglu_fwd_train_f32`.
        unsafe { self.k_swiglu_fwd_train.launch(cfg, &self.stream, &mut args) }
    }

    /// Fused SwiGLU backward producing `(d_gate, d_up)`.
    pub fn swiglu_bwd_f32(
        &self,
        d_gate: &mut CudaBuffer,
        d_up: &mut CudaBuffer,
        d_out: &CudaBuffer,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dg = d_gate.device_ptr();
        let mut p_du = d_up.device_ptr();
        let mut p_do = d_out.device_ptr();
        let mut p_g = gate.device_ptr();
        let mut p_u = up.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_dg).cast(),
            (&raw mut p_du).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_g).cast(),
            (&raw mut p_u).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_swiglu_bwd_f32`.
        unsafe { self.k_swiglu_bwd.launch(cfg, &self.stream, &mut args) }
    }

    /// Online-softmax causal GQA forward (`[B, S, H, Hd]`), saving `[B, H, S]` `lse`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_causal_gqa_fwd_f32(
        &self,
        out: &mut CudaBuffer,
        lse: &mut CudaBuffer,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_o = out.device_ptr();
        let mut p_lse = lse.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut seq32 = seq_len as u32;
        let mut nh32 = n_heads as u32;
        let mut nkv32 = n_kv_heads as u32;
        let mut hd32 = hd as u32;
        let mut scale = 1.0f32 / (hd as f32).sqrt();
        let mut args: [*mut c_void; 10] = [
            (&raw mut p_o).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut scale).cast(),
        ];
        let block = (hd as u32).next_power_of_two().clamp(32, 128);
        let cfg = LaunchConfig::linear_1d((bsz * seq_len * n_heads) as u32, block);
        // SAFETY: Parameter pointers match `ns_flash_causal_gqa_fwd_f32`.
        unsafe { self.k_flash_gqa_fwd.launch(cfg, &self.stream, &mut args) }
    }

    /// Recomputed causal GQA backward (`dq, dk, dv`, zero atomics!).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_causal_gqa_bwd_f32(
        &self,
        dq: &mut CudaBuffer,
        dk: &mut CudaBuffer,
        dv: &mut CudaBuffer,
        d_vec: &mut CudaBuffer,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        out: &CudaBuffer,
        dout: &CudaBuffer,
        lse: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dq = dq.device_ptr();
        let mut p_dk = dk.device_ptr();
        let mut p_dv = dv.device_ptr();
        let mut p_dvec = d_vec.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_o = out.device_ptr();
        let mut p_do = dout.device_ptr();
        let mut p_lse = lse.device_ptr();
        let mut seq32 = seq_len as u32;
        let mut nh32 = n_heads as u32;
        let mut nkv32 = n_kv_heads as u32;
        let mut hd32 = hd as u32;
        let mut scale = 1.0f32 / (hd as f32).sqrt();
        let block = (hd as u32).next_power_of_two().clamp(32, 128);

        let mut args1: [*mut c_void; 13] = [
            (&raw mut p_dq).cast(),
            (&raw mut p_dvec).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_o).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut scale).cast(),
        ];
        let cfg1 = LaunchConfig::linear_1d((bsz * seq_len * n_heads) as u32, block);
        // SAFETY: Parameter pointers match `ns_flash_attn_bwd_d_and_dq_f32`.
        unsafe {
            self.k_flash_attn_bwd_dq
                .launch(cfg1, &self.stream, &mut args1)?;
        }

        let mut args2: [*mut c_void; 13] = [
            (&raw mut p_dk).cast(),
            (&raw mut p_dv).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut p_dvec).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut scale).cast(),
        ];
        let cfg2 = LaunchConfig::linear_1d((bsz * seq_len * n_kv_heads) as u32, block);
        // SAFETY: Parameter pointers match `ns_flash_attn_bwd_dkv_f32`.
        unsafe {
            self.k_flash_attn_bwd_dkv
                .launch(cfg2, &self.stream, &mut args2)
        }
    }

    /// Fused Cross-Entropy forward + backward (in-place `dlogits_ptr == logits_ptr` safe!).
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_fwd_bwd_raw(
        &self,
        loss_sum_ptr: driver::CuDevicePtr,
        dlogits_ptr: driver::CuDevicePtr,
        logits_ptr: driver::CuDevicePtr,
        targets_i32_ptr: driver::CuDevicePtr,
        rows: usize,
        vocab: usize,
        inv_divisor: f32,
        ignore_index: i32,
    ) -> Result<(), DeviceError> {
        let mut p_ls = loss_sum_ptr;
        let mut p_dl = dlogits_ptr;
        let mut p_l = logits_ptr;
        let mut p_t = targets_i32_ptr;
        let mut v32 = vocab as u32;
        let mut inv = inv_divisor;
        let mut ign = ignore_index;
        let mut args: [*mut c_void; 7] = [
            (&raw mut p_ls).cast(),
            (&raw mut p_dl).cast(),
            (&raw mut p_l).cast(),
            (&raw mut p_t).cast(),
            (&raw mut v32).cast(),
            (&raw mut inv).cast(),
            (&raw mut ign).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_cross_entropy_fwd_bwd_f32`.
        unsafe { self.k_ce_fwd_bwd.launch(cfg, &self.stream, &mut args) }
    }

    /// Accumulates `sum(x^2)` into scalar device buffer `out_sum_sq[0]`.
    pub fn grad_norm_sq_f32(
        &self,
        out_sum_sq: &mut CudaBuffer,
        x: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_o = out_sum_sq.device_ptr();
        let mut p_x = x.device_ptr();
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_o).cast(),
            (&raw mut p_x).cast(),
            (&raw mut n32).cast(),
        ];
        let grid = n32.div_ceil(256).clamp(1, 1024);
        let cfg = LaunchConfig::linear_1d(grid, 256);
        // SAFETY: Parameter pointers match `ns_grad_norm_sq_f32`.
        unsafe { self.k_grad_norm_sq.launch(cfg, &self.stream, &mut args) }
    }

    /// Scales a GPU `f32` buffer in-place (`x *= alpha`).
    pub fn scale_inplace_f32(
        &self,
        x: &mut CudaBuffer,
        alpha: f32,
        n: usize,
    ) -> Result<(), DeviceError> {
        let mut p_x = x.device_ptr();
        let mut al = alpha;
        let mut n32 = n as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_x).cast(),
            (&raw mut al).cast(),
            (&raw mut n32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_scale_inplace_f32`.
        unsafe { self.k_scale_inplace.launch(cfg, &self.stream, &mut args) }
    }

    /// Single-pass Fused GPU AdamW update (`cast_mode`: `0=none, 1=BF16, 2=FP16`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adamw_step_f32(
        &self,
        w: &mut CudaBuffer,
        w_half_ptr: driver::CuDevicePtr,
        m: &mut CudaBuffer,
        v: &mut CudaBuffer,
        g: &mut CudaBuffer,
        n: usize,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        weight_decay: f64,
        step: u64,
        grad_scale: f32,
        cast_mode: u32,
        zero_grad: bool,
    ) -> Result<(), DeviceError> {
        let t = step.max(1) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        let mut p_w = w.device_ptr();
        let mut p_wh = w_half_ptr;
        let mut p_m = m.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_g = g.device_ptr();
        let mut n32 = n as u32;
        let mut decay_mult = (1.0 - lr * weight_decay) as f32;
        let mut b1 = beta1 as f32;
        let mut omb1 = (1.0 - beta1) as f32;
        let mut b2 = beta2 as f32;
        let mut omb2 = (1.0 - beta2) as f32;
        let mut step_size = (lr / bc1) as f32;
        let mut inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
        let mut eps32 = eps as f32;
        let mut gs = grad_scale;
        let mut cm = cast_mode;
        let mut zg = u32::from(zero_grad);
        let mut args: [*mut c_void; 17] = [
            (&raw mut p_w).cast(),
            (&raw mut p_wh).cast(),
            (&raw mut p_m).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_g).cast(),
            (&raw mut n32).cast(),
            (&raw mut decay_mult).cast(),
            (&raw mut b1).cast(),
            (&raw mut omb1).cast(),
            (&raw mut b2).cast(),
            (&raw mut omb2).cast(),
            (&raw mut step_size).cast(),
            (&raw mut inv_sqrt_bc2).cast(),
            (&raw mut eps32).cast(),
            (&raw mut gs).cast(),
            (&raw mut cm).cast(),
            (&raw mut zg).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_fused_adamw_step_f32`.
        unsafe { self.k_fused_adamw.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bshd_to_bhsd_expand_f32(
        &self,
        dst: &mut CudaBuffer,
        src: &CudaBuffer,
        b_start: usize,
        b_count: usize,
        seq: usize,
        h_src: usize,
        groups: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_d = dst.device_ptr();
        let mut p_s = src.device_ptr();
        let mut bs32 = b_start as u32;
        let mut bc32 = b_count as u32;
        let mut seq32 = seq as u32;
        let mut hs32 = h_src as u32;
        let mut g32 = groups as u32;
        let mut hd32 = hd as u32;
        let total = (b_count * h_src * groups * seq * hd) as u32;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_d).cast(),
            (&raw mut p_s).cast(),
            (&raw mut bs32).cast(),
            (&raw mut bc32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut hs32).cast(),
            (&raw mut g32).cast(),
            (&raw mut hd32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(total.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_bshd_to_bhsd_expand_f32`.
        unsafe {
            self.k_bshd_to_bhsd_expand
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bhsd_to_bshd_reduce_f32(
        &self,
        dst: &mut CudaBuffer,
        src: &CudaBuffer,
        b_start: usize,
        b_count: usize,
        seq: usize,
        h_dst: usize,
        groups: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_d = dst.device_ptr();
        let mut p_s = src.device_ptr();
        let mut bs32 = b_start as u32;
        let mut bc32 = b_count as u32;
        let mut seq32 = seq as u32;
        let mut hd32_cnt = h_dst as u32;
        let mut g32 = groups as u32;
        let mut hd32 = hd as u32;
        let total = (b_count * seq * h_dst * hd) as u32;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_d).cast(),
            (&raw mut p_s).cast(),
            (&raw mut bs32).cast(),
            (&raw mut bc32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut hd32_cnt).cast(),
            (&raw mut g32).cast(),
            (&raw mut hd32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(total.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_bhsd_to_bshd_reduce_f32`.
        unsafe {
            self.k_bhsd_to_bshd_reduce
                .launch(cfg, &self.stream, &mut args)
        }
    }

    pub fn causal_softmax_lse_f32(
        &self,
        mat: &mut CudaBuffer,
        lse: &mut CudaBuffer,
        lse_row_offset: usize,
        bh_count: usize,
        seq: usize,
    ) -> Result<(), DeviceError> {
        let mut p_m = mat.device_ptr();
        let mut p_l = lse.device_ptr();
        let mut lo32 = lse_row_offset as u32;
        let mut seq32 = seq as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_m).cast(),
            (&raw mut p_l).cast(),
            (&raw mut lo32).cast(),
            (&raw mut seq32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d((bh_count * seq) as u32, 256);
        // SAFETY: Parameter pointers match `ns_causal_softmax_lse_f32`.
        unsafe {
            self.k_causal_softmax_lse
                .launch(cfg, &self.stream, &mut args)
        }
    }

    pub fn attn_row_d_bhsd_f32(
        &self,
        d_vec: &mut CudaBuffer,
        out_bhsd: &CudaBuffer,
        dout_bhsd: &CudaBuffer,
        bh_count: usize,
        seq: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_dv = d_vec.device_ptr();
        let mut p_o = out_bhsd.device_ptr();
        let mut p_do = dout_bhsd.device_ptr();
        let mut hd32 = hd as u32;
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_dv).cast(),
            (&raw mut p_o).cast(),
            (&raw mut p_do).cast(),
            (&raw mut hd32).cast(),
        ];
        let block = (hd as u32).next_power_of_two().clamp(32, 128);
        let cfg = LaunchConfig::linear_1d((bh_count * seq) as u32, block);
        // SAFETY: Parameter pointers match `ns_attn_row_d_bhsd_f32`.
        unsafe { self.k_attn_row_d_bhsd.launch(cfg, &self.stream, &mut args) }
    }

    pub fn attn_recompute_p_f32(
        &self,
        mat: &mut CudaBuffer,
        lse: &CudaBuffer,
        lse_row_offset: usize,
        bh_count: usize,
        seq: usize,
    ) -> Result<(), DeviceError> {
        let mut p_m = mat.device_ptr();
        let mut p_l = lse.device_ptr();
        let mut lo32 = lse_row_offset as u32;
        let mut tot32 = (bh_count * seq * seq) as u32;
        let mut seq32 = seq as u32;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_m).cast(),
            (&raw mut p_l).cast(),
            (&raw mut lo32).cast(),
            (&raw mut tot32).cast(),
            (&raw mut seq32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(tot32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_attn_recompute_p_f32`.
        unsafe { self.k_attn_recompute_p.launch(cfg, &self.stream, &mut args) }
    }

    pub fn attn_bwd_ds_f32(
        &self,
        dp_to_ds: &mut CudaBuffer,
        p_mat: &CudaBuffer,
        d_vec: &CudaBuffer,
        bh_count: usize,
        seq: usize,
        scale: f32,
    ) -> Result<(), DeviceError> {
        let mut p_dp = dp_to_ds.device_ptr();
        let mut p_p = p_mat.device_ptr();
        let mut p_dv = d_vec.device_ptr();
        let mut tot32 = (bh_count * seq * seq) as u32;
        let mut seq32 = seq as u32;
        let mut sc = scale;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_dp).cast(),
            (&raw mut p_p).cast(),
            (&raw mut p_dv).cast(),
            (&raw mut tot32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut sc).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(tot32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_attn_bwd_ds_f32`.
        unsafe { self.k_attn_bwd_ds.launch(cfg, &self.stream, &mut args) }
    }

    /// Strided batched row-major GEMM via cuBLAS Tensor Cores (returns Err if cuBLAS unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_raw(
        &self,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: driver::CuDevicePtr,
        a_type: GemmDataType,
        stride_a: i64,
        b_ptr: driver::CuDevicePtr,
        b_type: GemmDataType,
        stride_b: i64,
        beta: f32,
        c_ptr: driver::CuDevicePtr,
        c_type: GemmDataType,
        stride_c: i64,
        batch_count: usize,
        use_tf32: bool,
    ) -> Result<(), DeviceError> {
        let cb = self.cublas.as_ref().ok_or_else(|| {
            DeviceError::BackendFailure("strided batched GEMM requires cuBLAS".into())
        })?;
        cb.gemm_strided_batched_row_major(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a_ptr,
            a_type,
            stride_a,
            b_ptr,
            b_type,
            stride_b,
            beta,
            c_ptr,
            c_type,
            stride_c,
            batch_count,
            use_tf32,
        )
    }

    // =========================================================================
    // NS CUDA v3 Native Mixed-Precision (BF16/FP16) Training Kernel Launchers
    // `mode`: 1 = BF16, 2 = FP16
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd_f32_to_half(
        &self,
        y_u16: &mut CudaBuffer,
        rstd_f32: &mut CudaBuffer,
        x_f32: &CudaBuffer,
        w_f32: &CudaBuffer,
        rows: usize,
        d: usize,
        eps: f32,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_y = y_u16.device_ptr();
        let mut p_rs = rstd_f32.device_ptr();
        let mut p_x = x_f32.device_ptr();
        let mut p_w = w_f32.device_ptr();
        let mut d32 = d as u32;
        let mut eps_v = eps;
        let mut m32 = mode;
        let mut args: [*mut c_void; 7] = [
            (&raw mut p_y).cast(),
            (&raw mut p_rs).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut d32).cast(),
            (&raw mut eps_v).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_fwd_f32_to_half`.
        unsafe { self.k_rmsnorm_fwd_half.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rmsnorm_fwd_f32_half(
        &self,
        h_out_f32: &mut CudaBuffer,
        y_u16: &mut CudaBuffer,
        rstd_f32: &mut CudaBuffer,
        x_res_f32: &CudaBuffer,
        sub_u16: &CudaBuffer,
        w_f32: &CudaBuffer,
        rows: usize,
        d: usize,
        eps: f32,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_h = h_out_f32.device_ptr();
        let mut p_y = y_u16.device_ptr();
        let mut p_rs = rstd_f32.device_ptr();
        let mut p_x = x_res_f32.device_ptr();
        let mut p_sub = sub_u16.device_ptr();
        let mut p_w = w_f32.device_ptr();
        let mut d32 = d as u32;
        let mut eps_v = eps;
        let mut m32 = mode;
        let mut args: [*mut c_void; 9] = [
            (&raw mut p_h).cast(),
            (&raw mut p_y).cast(),
            (&raw mut p_rs).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_sub).cast(),
            (&raw mut p_w).cast(),
            (&raw mut d32).cast(),
            (&raw mut eps_v).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_residual_add_rmsnorm_fwd_f32_half`.
        unsafe {
            self.k_res_rmsnorm_fwd_half
                .launch(cfg, &self.stream, &mut args)
        }
    }

    pub fn add_f32_half_out_f32(
        &self,
        out_f32: &mut CudaBuffer,
        a_f32: &CudaBuffer,
        b_u16: &CudaBuffer,
        n: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_out = out_f32.device_ptr();
        let mut p_a = a_f32.device_ptr();
        let mut p_b = b_u16.device_ptr();
        let mut n32 = n as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_out).cast(),
            (&raw mut p_a).cast(),
            (&raw mut p_b).cast(),
            (&raw mut n32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_add_f32_half_out_f32`.
        unsafe { self.k_add_f32_half.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_half_add_dx_f32(
        &self,
        dx_f32: &mut CudaBuffer,
        dw_f32: &mut CudaBuffer,
        dy_u16: &CudaBuffer,
        x_f32: &CudaBuffer,
        w_f32: &CudaBuffer,
        rstd_f32: &CudaBuffer,
        rows: usize,
        d: usize,
        mode: u32,
        accumulate_dx: bool,
    ) -> Result<(), DeviceError> {
        let mut p_dx = dx_f32.device_ptr();
        let mut p_dw = dw_f32.device_ptr();
        let mut p_dy = dy_u16.device_ptr();
        let mut p_x = x_f32.device_ptr();
        let mut p_w = w_f32.device_ptr();
        let mut p_rs = rstd_f32.device_ptr();
        let mut d32 = d as u32;
        let mut m32 = mode;
        let mut acc32 = u32::from(accumulate_dx);
        let mut args: [*mut c_void; 9] = [
            (&raw mut p_dx).cast(),
            (&raw mut p_dw).cast(),
            (&raw mut p_dy).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut p_rs).cast(),
            (&raw mut d32).cast(),
            (&raw mut m32).cast(),
            (&raw mut acc32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows as u32, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_bwd_half_add_dx_f32`.
        unsafe {
            self.k_rmsnorm_bwd_half_add
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_batched_train_inplace_u16(
        &self,
        vec_u16: &mut CudaBuffer,
        cos_f32: &CudaBuffer,
        sin_f32: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
        n_heads: usize,
        hd: usize,
        is_bwd: bool,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_v = vec_u16.device_ptr();
        let mut p_c = cos_f32.device_ptr();
        let mut p_s = sin_f32.device_ptr();
        let mut seq32 = seq_len as u32;
        let mut nh32 = n_heads as u32;
        let mut hd32 = hd as u32;
        let mut bwd32 = u32::from(is_bwd);
        let mut m32 = mode;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_v).cast(),
            (&raw mut p_c).cast(),
            (&raw mut p_s).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut bwd32).cast(),
            (&raw mut m32).cast(),
        ];
        let half = (hd / 2) as u32;
        let cfg = LaunchConfig {
            grid: (n_heads as u32, (bsz * seq_len) as u32, 1),
            block: (half.next_power_of_two().clamp(32, 256), 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_rope_batched_half_u16`.
        unsafe { self.k_rope_batched_u16.launch(cfg, &self.stream, &mut args) }
    }

    pub fn swiglu_fwd_train_u16(
        &self,
        out_u16: &mut CudaBuffer,
        gate_u16: &CudaBuffer,
        up_u16: &CudaBuffer,
        n: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_o = out_u16.device_ptr();
        let mut p_g = gate_u16.device_ptr();
        let mut p_u = up_u16.device_ptr();
        let mut n32 = n as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_o).cast(),
            (&raw mut p_g).cast(),
            (&raw mut p_u).cast(),
            (&raw mut n32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_swiglu_fwd_train_u16`.
        unsafe { self.k_swiglu_fwd_u16.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bwd_u16(
        &self,
        d_gate_u16: &mut CudaBuffer,
        d_up_u16: &mut CudaBuffer,
        d_out_u16: &CudaBuffer,
        gate_u16: &CudaBuffer,
        up_u16: &CudaBuffer,
        n: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_dg = d_gate_u16.device_ptr();
        let mut p_du = d_up_u16.device_ptr();
        let mut p_do = d_out_u16.device_ptr();
        let mut p_g = gate_u16.device_ptr();
        let mut p_u = up_u16.device_ptr();
        let mut n32 = n as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 7] = [
            (&raw mut p_dg).cast(),
            (&raw mut p_du).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_g).cast(),
            (&raw mut p_u).cast(),
            (&raw mut n32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(n32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_swiglu_bwd_u16`.
        unsafe { self.k_swiglu_bwd_u16.launch(cfg, &self.stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bshd_to_bhsd_expand_u16(
        &self,
        dst_u16: &mut CudaBuffer,
        src_u16: &CudaBuffer,
        b0: usize,
        bc: usize,
        seq: usize,
        n_src_h: usize,
        groups: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_d = dst_u16.device_ptr();
        let mut p_s = src_u16.device_ptr();
        let mut b0_32 = b0 as u32;
        let mut bc32 = bc as u32;
        let mut seq32 = seq as u32;
        let mut ns32 = n_src_h as u32;
        let mut g32 = groups as u32;
        let mut hd32 = hd as u32;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_d).cast(),
            (&raw mut p_s).cast(),
            (&raw mut b0_32).cast(),
            (&raw mut bc32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut ns32).cast(),
            (&raw mut g32).cast(),
            (&raw mut hd32).cast(),
        ];
        let tot = (bc * n_src_h * groups * seq * hd) as u32;
        let cfg = LaunchConfig::linear_1d(tot.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_bshd_to_bhsd_expand_u16`.
        unsafe {
            self.k_bshd_to_bhsd_expand_u16
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bhsd_to_bshd_reduce_u16(
        &self,
        dst_u16: &mut CudaBuffer,
        src_u16: &CudaBuffer,
        b0: usize,
        bc: usize,
        seq: usize,
        n_dst_h: usize,
        groups: usize,
        hd: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_d = dst_u16.device_ptr();
        let mut p_s = src_u16.device_ptr();
        let mut b0_32 = b0 as u32;
        let mut bc32 = bc as u32;
        let mut seq32 = seq as u32;
        let mut nd32 = n_dst_h as u32;
        let mut g32 = groups as u32;
        let mut hd32 = hd as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 9] = [
            (&raw mut p_d).cast(),
            (&raw mut p_s).cast(),
            (&raw mut b0_32).cast(),
            (&raw mut bc32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nd32).cast(),
            (&raw mut g32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut m32).cast(),
        ];
        let tot = (bc * seq * n_dst_h * hd) as u32;
        let cfg = LaunchConfig::linear_1d(tot.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_bhsd_to_bshd_reduce_u16`.
        unsafe {
            self.k_bhsd_to_bshd_reduce_u16
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_softmax_lse_u16(
        &self,
        mat_u16: &mut CudaBuffer,
        lse_f32: &mut CudaBuffer,
        lse_row_offset: usize,
        bh_count: usize,
        seq: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_m = mat_u16.device_ptr();
        let mut p_l = lse_f32.device_ptr();
        let mut lo32 = lse_row_offset as u32;
        let mut seq32 = seq as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 5] = [
            (&raw mut p_m).cast(),
            (&raw mut p_l).cast(),
            (&raw mut lo32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d((bh_count * seq) as u32, 256);
        // SAFETY: Parameter pointers match `ns_causal_softmax_lse_u16`.
        unsafe {
            self.k_causal_softmax_lse_u16
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_row_d_bhsd_u16(
        &self,
        d_vec_f32: &mut CudaBuffer,
        o_u16: &CudaBuffer,
        do_u16: &CudaBuffer,
        bh_count: usize,
        seq: usize,
        hd: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_dv = d_vec_f32.device_ptr();
        let mut p_o = o_u16.device_ptr();
        let mut p_do = do_u16.device_ptr();
        let mut rows32 = (bh_count * seq) as u32;
        let mut hd32 = hd as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_dv).cast(),
            (&raw mut p_o).cast(),
            (&raw mut p_do).cast(),
            (&raw mut rows32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(rows32.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_attn_row_d_bhsd_u16`.
        unsafe {
            self.k_attn_row_d_bhsd_u16
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_recompute_p_u16(
        &self,
        mat_u16: &mut CudaBuffer,
        lse_f32: &CudaBuffer,
        lse_row_offset: usize,
        bh_count: usize,
        seq: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_m = mat_u16.device_ptr();
        let mut p_l = lse_f32.device_ptr();
        let mut lo32 = lse_row_offset as u32;
        let mut bh32 = bh_count as u32;
        let mut seq32 = seq as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_m).cast(),
            (&raw mut p_l).cast(),
            (&raw mut lo32).cast(),
            (&raw mut bh32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut m32).cast(),
        ];
        let tot = (bh_count * seq * seq) as u32;
        let cfg = LaunchConfig::linear_1d(tot.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_attn_recompute_p_u16`.
        unsafe {
            self.k_attn_recompute_p_u16
                .launch(cfg, &self.stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_bwd_ds_u16(
        &self,
        ds_u16: &mut CudaBuffer,
        p_u16: &CudaBuffer,
        d_vec_f32: &CudaBuffer,
        bh_count: usize,
        seq: usize,
        scale: f32,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_ds = ds_u16.device_ptr();
        let mut p_p = p_u16.device_ptr();
        let mut p_dv = d_vec_f32.device_ptr();
        let mut bh32 = bh_count as u32;
        let mut seq32 = seq as u32;
        let mut sc = scale;
        let mut m32 = mode;
        let mut args: [*mut c_void; 7] = [
            (&raw mut p_ds).cast(),
            (&raw mut p_p).cast(),
            (&raw mut p_dv).cast(),
            (&raw mut bh32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut sc).cast(),
            (&raw mut m32).cast(),
        ];
        let tot = (bh_count * seq * seq) as u32;
        let cfg = LaunchConfig::linear_1d(tot.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_attn_bwd_ds_u16`.
        unsafe { self.k_attn_bwd_ds_u16.launch(cfg, &self.stream, &mut args) }
    }

    // ---- NS Flash v2 Memory-Efficient SRAM-Tiled Online-Softmax Attention (v0.15.0) ----

    fn tiled_hd_index(hd: usize) -> Result<usize, DeviceError> {
        match hd {
            32 => Ok(0),
            64 => Ok(1),
            128 => Ok(2),
            _ => Err(DeviceError::BackendFailure(format!(
                "SRAM-tiled attention supports head_dim in {{32, 64, 128}}, got {hd}"
            ))),
        }
    }

    /// Computes `D[b, h, s] = sum_d O[b, s, h, d] * dO[b, s, h, d]` directly from BSHD half tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_row_d_bshd_u16(
        &self,
        d_vec_f32: &mut CudaBuffer,
        o_u16: &CudaBuffer,
        do_u16: &CudaBuffer,
        bsz: usize,
        seq: usize,
        nh: usize,
        hd: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_d = d_vec_f32.device_ptr();
        let mut p_o = o_u16.device_ptr();
        let mut p_do = do_u16.device_ptr();
        let mut seq32 = seq as u32;
        let mut nh32 = nh as u32;
        let mut hd32 = hd as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 7] = [
            (&raw mut p_d).cast(),
            (&raw mut p_o).cast(),
            (&raw mut p_do).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut hd32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (seq as u32, (bsz * nh) as u32, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_attn_row_d_bshd_u16`.
        unsafe {
            self.k_attn_row_d_bshd_u16
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// Computes `D[b, h, s] = sum_d O[b, s, h, d] * dO[b, s, h, d]` directly from BSHD FP32 tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_row_d_bshd_f32(
        &self,
        d_vec_f32: &mut CudaBuffer,
        o_f32: &CudaBuffer,
        do_f32: &CudaBuffer,
        bsz: usize,
        seq: usize,
        nh: usize,
        hd: usize,
    ) -> Result<(), DeviceError> {
        let mut p_d = d_vec_f32.device_ptr();
        let mut p_o = o_f32.device_ptr();
        let mut p_do = do_f32.device_ptr();
        let mut seq32 = seq as u32;
        let mut nh32 = nh as u32;
        let mut hd32 = hd as u32;
        let mut args: [*mut c_void; 6] = [
            (&raw mut p_d).cast(),
            (&raw mut p_o).cast(),
            (&raw mut p_do).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut hd32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (seq as u32, (bsz * nh) as u32, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_attn_row_d_bshd_f32`.
        unsafe {
            self.k_attn_row_d_bshd_f32
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// Universal `sm_70` FP32 SRAM-Tiled Online-Softmax Attention Forward (`O(S)` extra memory).
    #[allow(clippy::too_many_arguments)]
    pub fn tiled_attn_fwd_f32(
        &self,
        o_f32: &mut CudaBuffer,
        lse_f32: &mut CudaBuffer,
        q_f32: &CudaBuffer,
        k_f32: &CudaBuffer,
        v_f32: &CudaBuffer,
        kv_lens_u32: Option<&CudaBuffer>,
        bsz: usize,
        seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        causal: bool,
    ) -> Result<(), DeviceError> {
        let idx = Self::tiled_hd_index(hd)?;
        let mut p_o = o_f32.device_ptr();
        let mut p_lse = lse_f32.device_ptr();
        let mut p_q = q_f32.device_ptr();
        let mut p_k = k_f32.device_ptr();
        let mut p_v = v_f32.device_ptr();
        let mut p_lens = kv_lens_u32.map_or(0u64, CudaBuffer::device_ptr);
        let mut b32 = bsz as u32;
        let mut seq32 = seq as u32;
        let mut nh32 = nh as u32;
        let mut nkv32 = nkv as u32;
        let mut sc = scale;
        let mut c32 = u32::from(causal);
        let mut args: [*mut c_void; 12] = [
            (&raw mut p_o).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_lens).cast(),
            (&raw mut b32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut sc).cast(),
            (&raw mut c32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: ((seq as u32).div_ceil(32), (bsz * nh) as u32, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_tiled_attn_fwd_f32_hd{32,64,128}`.
        unsafe { self.k_tiled_fwd_f32[idx].launch(cfg, &self.stream, &mut args) }
    }

    /// Universal `sm_70` FP32 SRAM-Tiled Online-Softmax Attention Backward (`O(S)` extra memory).
    /// Caller must zero `dq_f32`, `dk_f32`, `dv_f32` beforehand (atomic accumulation).
    #[allow(clippy::too_many_arguments)]
    pub fn tiled_attn_bwd_f32(
        &self,
        dq_f32: &mut CudaBuffer,
        dk_f32: &mut CudaBuffer,
        dv_f32: &mut CudaBuffer,
        q_f32: &CudaBuffer,
        k_f32: &CudaBuffer,
        v_f32: &CudaBuffer,
        do_f32: &CudaBuffer,
        lse_f32: &CudaBuffer,
        d_vec_f32: &CudaBuffer,
        kv_lens_u32: Option<&CudaBuffer>,
        bsz: usize,
        seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        causal: bool,
    ) -> Result<(), DeviceError> {
        let idx = Self::tiled_hd_index(hd)?;
        let mut p_dq = dq_f32.device_ptr();
        let mut p_dk = dk_f32.device_ptr();
        let mut p_dv = dv_f32.device_ptr();
        let mut p_q = q_f32.device_ptr();
        let mut p_k = k_f32.device_ptr();
        let mut p_v = v_f32.device_ptr();
        let mut p_do = do_f32.device_ptr();
        let mut p_lse = lse_f32.device_ptr();
        let mut p_d = d_vec_f32.device_ptr();
        let mut p_lens = kv_lens_u32.map_or(0u64, CudaBuffer::device_ptr);
        let mut b32 = bsz as u32;
        let mut seq32 = seq as u32;
        let mut nh32 = nh as u32;
        let mut nkv32 = nkv as u32;
        let mut sc = scale;
        let mut c32 = u32::from(causal);
        let mut args: [*mut c_void; 16] = [
            (&raw mut p_dq).cast(),
            (&raw mut p_dk).cast(),
            (&raw mut p_dv).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut p_d).cast(),
            (&raw mut p_lens).cast(),
            (&raw mut b32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut sc).cast(),
            (&raw mut c32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: ((seq as u32).div_ceil(32), (bsz * nh) as u32, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_tiled_attn_bwd_f32_hd{32,64,128}`.
        unsafe { self.k_tiled_bwd_f32[idx].launch(cfg, &self.stream, &mut args) }
    }

    /// Ampere `sm_80+` Tensor-Core MMA SRAM-Tiled Attention Forward (`mode`: 1=BF16, 2=FP16).
    /// Operates directly on BSHD half tensors with ZERO `[B, H, S, S]` global memory!
    #[allow(clippy::too_many_arguments)]
    pub fn tiled_attn_fwd_mma_u16(
        &self,
        o_u16: &mut CudaBuffer,
        lse_f32: &mut CudaBuffer,
        q_u16: &CudaBuffer,
        k_u16: &CudaBuffer,
        v_u16: &CudaBuffer,
        kv_lens_u32: Option<&CudaBuffer>,
        bsz: usize,
        seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        causal: bool,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mma = self.flash_v2_mma.as_ref().ok_or_else(|| {
            DeviceError::BackendFailure(
                "Ampere sm_80+ MMA attention unavailable on this GPU".into(),
            )
        })?;
        let idx = Self::tiled_hd_index(hd)?;
        let kernel = if mode == 1 {
            &mma.fwd_bf16[idx]
        } else {
            &mma.fwd_f16[idx]
        };
        let mut p_o = o_u16.device_ptr();
        let mut p_lse = lse_f32.device_ptr();
        let mut p_q = q_u16.device_ptr();
        let mut p_k = k_u16.device_ptr();
        let mut p_v = v_u16.device_ptr();
        let mut p_lens = kv_lens_u32.map_or(0u64, CudaBuffer::device_ptr);
        let mut b32 = bsz as u32;
        let mut seq32 = seq as u32;
        let mut nh32 = nh as u32;
        let mut nkv32 = nkv as u32;
        let mut sc = scale;
        let mut c32 = u32::from(causal);
        let mut args: [*mut c_void; 12] = [
            (&raw mut p_o).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_lens).cast(),
            (&raw mut b32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut sc).cast(),
            (&raw mut c32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: ((seq as u32).div_ceil(64), (bsz * nh) as u32, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_tiled_attn_fwd_mma_{bf16,f16}_hd{32,64,128}`.
        unsafe { kernel.launch(cfg, &self.stream, &mut args) }
    }

    /// Ampere `sm_80+` Tensor-Core MMA SRAM-Tiled Attention Backward (`mode`: 1=BF16, 2=FP16).
    /// Accumulates `dQ`, `dK`, `dV` in FP32 directly from BSHD half tensors (caller zeroes buffers first).
    #[allow(clippy::too_many_arguments)]
    pub fn tiled_attn_bwd_mma_u16(
        &self,
        dq_f32: &mut CudaBuffer,
        dk_f32: &mut CudaBuffer,
        dv_f32: &mut CudaBuffer,
        q_u16: &CudaBuffer,
        k_u16: &CudaBuffer,
        v_u16: &CudaBuffer,
        do_u16: &CudaBuffer,
        lse_f32: &CudaBuffer,
        d_vec_f32: &CudaBuffer,
        kv_lens_u32: Option<&CudaBuffer>,
        bsz: usize,
        seq: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        causal: bool,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mma = self.flash_v2_mma.as_ref().ok_or_else(|| {
            DeviceError::BackendFailure(
                "Ampere sm_80+ MMA attention unavailable on this GPU".into(),
            )
        })?;
        let idx = Self::tiled_hd_index(hd)?;
        let kernel = if mode == 1 {
            &mma.bwd_bf16[idx]
        } else {
            &mma.bwd_f16[idx]
        };
        let mut p_dq = dq_f32.device_ptr();
        let mut p_dk = dk_f32.device_ptr();
        let mut p_dv = dv_f32.device_ptr();
        let mut p_q = q_u16.device_ptr();
        let mut p_k = k_u16.device_ptr();
        let mut p_v = v_u16.device_ptr();
        let mut p_do = do_u16.device_ptr();
        let mut p_lse = lse_f32.device_ptr();
        let mut p_d = d_vec_f32.device_ptr();
        let mut p_lens = kv_lens_u32.map_or(0u64, CudaBuffer::device_ptr);
        let mut b32 = bsz as u32;
        let mut seq32 = seq as u32;
        let mut nh32 = nh as u32;
        let mut nkv32 = nkv as u32;
        let mut sc = scale;
        let mut c32 = u32::from(causal);
        let mut args: [*mut c_void; 16] = [
            (&raw mut p_dq).cast(),
            (&raw mut p_dk).cast(),
            (&raw mut p_dv).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_k).cast(),
            (&raw mut p_v).cast(),
            (&raw mut p_do).cast(),
            (&raw mut p_lse).cast(),
            (&raw mut p_d).cast(),
            (&raw mut p_lens).cast(),
            (&raw mut b32).cast(),
            (&raw mut seq32).cast(),
            (&raw mut nh32).cast(),
            (&raw mut nkv32).cast(),
            (&raw mut sc).cast(),
            (&raw mut c32).cast(),
        ];
        let cfg = LaunchConfig {
            grid: ((seq as u32).div_ceil(32), (bsz * nh) as u32, 1),
            block: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_tiled_attn_bwd_mma_{bf16,f16}_hd{32,64,128}`.
        unsafe { kernel.launch(cfg, &self.stream, &mut args) }
    }

    // ---- NS Fusion v3 Launchers (Multi-Tensor Optimizer, Fused Bwd+Cast, Graph-Indirect CE) ----

    /// Single-launch global L2 squared gradient norm across ALL parameters described by `(d_metas, d_chunks)`.
    pub fn multi_tensor_grad_norm_sq_f32(
        &self,
        d_metas: &CudaBuffer,
        d_chunks: &CudaBuffer,
        n_chunks: usize,
        out_sq: &mut CudaBuffer,
    ) -> Result<(), DeviceError> {
        let mut p_m = d_metas.device_ptr();
        let mut p_c = d_chunks.device_ptr();
        let mut nc32 = n_chunks as u32;
        let mut p_o = out_sq.device_ptr();
        let mut args: [*mut c_void; 4] = [
            (&raw mut p_m).cast(),
            (&raw mut p_c).cast(),
            (&raw mut nc32).cast(),
            (&raw mut p_o).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(nc32, 256);
        // SAFETY: Parameter pointers match `ns_multi_tensor_grad_norm_sq_f32`.
        unsafe { self.k_mt_grad_norm_sq.launch(cfg, &self.stream, &mut args) }
    }

    /// Single-launch fused AdamW + optional BF16/FP16 shadow weight cast + zero_grad across ALL parameters!
    #[allow(clippy::too_many_arguments)]
    pub fn multi_tensor_adamw_f32(
        &self,
        d_metas: &CudaBuffer,
        d_chunks: &CudaBuffer,
        n_chunks: usize,
        decay_mult: f32,
        b1: f32,
        one_m_b1: f32,
        b2: f32,
        one_m_b2: f32,
        step_size: f32,
        inv_sqrt_bc2: f32,
        eps: f32,
        grad_scale: f32,
        cast_mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_m = d_metas.device_ptr();
        let mut p_c = d_chunks.device_ptr();
        let mut nc32 = n_chunks as u32;
        let mut dm = decay_mult;
        let mut v_b1 = b1;
        let mut v_omb1 = one_m_b1;
        let mut v_b2 = b2;
        let mut v_omb2 = one_m_b2;
        let mut ss = step_size;
        let mut isbc2 = inv_sqrt_bc2;
        let mut v_eps = eps;
        let mut gs = grad_scale;
        let mut cm = cast_mode;
        let mut args: [*mut c_void; 13] = [
            (&raw mut p_m).cast(),
            (&raw mut p_c).cast(),
            (&raw mut nc32).cast(),
            (&raw mut dm).cast(),
            (&raw mut v_b1).cast(),
            (&raw mut v_omb1).cast(),
            (&raw mut v_b2).cast(),
            (&raw mut v_omb2).cast(),
            (&raw mut ss).cast(),
            (&raw mut isbc2).cast(),
            (&raw mut v_eps).cast(),
            (&raw mut gs).cast(),
            (&raw mut cm).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(nc32, 256);
        // SAFETY: Parameter pointers match `ns_multi_tensor_adamw_f32`.
        unsafe { self.k_mt_adamw.launch(cfg, &self.stream, &mut args) }
    }

    /// Single-launch block-wise 8-bit `AdamW8` across all parameters (`is_8bit==0` runs exact FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn multi_tensor_adamw8_f32(
        &self,
        d_metas8: &CudaBuffer,
        d_blocks8: &CudaBuffer,
        n_blocks: usize,
        decay_mult: f32,
        b1: f32,
        one_m_b1: f32,
        b2: f32,
        one_m_b2: f32,
        step_size: f32,
        inv_sqrt_bc2: f32,
        eps: f32,
        grad_scale: f32,
        cast_mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_m = d_metas8.device_ptr();
        let mut p_b = d_blocks8.device_ptr();
        let mut nb32 = n_blocks as u32;
        let mut dm = decay_mult;
        let mut v_b1 = b1;
        let mut v_omb1 = one_m_b1;
        let mut v_b2 = b2;
        let mut v_omb2 = one_m_b2;
        let mut ss = step_size;
        let mut isbc2 = inv_sqrt_bc2;
        let mut v_eps = eps;
        let mut gs = grad_scale;
        let mut cm = cast_mode;
        let mut args: [*mut c_void; 13] = [
            (&raw mut p_m).cast(),
            (&raw mut p_b).cast(),
            (&raw mut nb32).cast(),
            (&raw mut dm).cast(),
            (&raw mut v_b1).cast(),
            (&raw mut v_omb1).cast(),
            (&raw mut v_b2).cast(),
            (&raw mut v_omb2).cast(),
            (&raw mut ss).cast(),
            (&raw mut isbc2).cast(),
            (&raw mut v_eps).cast(),
            (&raw mut gs).cast(),
            (&raw mut cm).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(nb32, 256);
        // SAFETY: Parameter pointers match `ns_multi_tensor_adamw8_f32`.
        unsafe { self.k_mt_adamw8.launch(cfg, &self.stream, &mut args) }
    }

    /// Single-launch zeroing of ALL parameter gradient buffers (used on overflow skip).
    pub fn multi_tensor_zero_grad_f32(
        &self,
        d_metas: &CudaBuffer,
        d_chunks: &CudaBuffer,
        n_chunks: usize,
    ) -> Result<(), DeviceError> {
        let mut p_m = d_metas.device_ptr();
        let mut p_c = d_chunks.device_ptr();
        let mut nc32 = n_chunks as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut p_m).cast(),
            (&raw mut p_c).cast(),
            (&raw mut nc32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(nc32, 256);
        // SAFETY: Parameter pointers match `ns_multi_tensor_zero_grad_f32`.
        unsafe { self.k_mt_zero_grad.launch(cfg, &self.stream, &mut args) }
    }

    /// Fused FFN RMSNorm backward: accumulates `dx_acc += dx` in FP32 AND writes `sub_out_u16 = half(dx_acc)` in one pass!
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_half_add_dx_and_cast_f32(
        &self,
        dx_acc_f32: &mut CudaBuffer,
        sub_out_u16: &mut CudaBuffer,
        dw_f32: &mut CudaBuffer,
        dy_u16: &CudaBuffer,
        x_f32: &CudaBuffer,
        w_f32: &CudaBuffer,
        rstd_f32: &CudaBuffer,
        rows: usize,
        d: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut p_dx = dx_acc_f32.device_ptr();
        let mut p_sub = sub_out_u16.device_ptr();
        let mut p_dw = dw_f32.device_ptr();
        let mut p_dy = dy_u16.device_ptr();
        let mut p_x = x_f32.device_ptr();
        let mut p_w = w_f32.device_ptr();
        let mut p_rs = rstd_f32.device_ptr();
        let mut r32 = rows as u32;
        let mut d32 = d as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 10] = [
            (&raw mut p_dx).cast(),
            (&raw mut p_sub).cast(),
            (&raw mut p_dw).cast(),
            (&raw mut p_dy).cast(),
            (&raw mut p_x).cast(),
            (&raw mut p_w).cast(),
            (&raw mut p_rs).cast(),
            (&raw mut r32).cast(),
            (&raw mut d32).cast(),
            (&raw mut m32).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(r32, 256);
        // SAFETY: Parameter pointers match `ns_rmsnorm_bwd_half_add_dx_and_cast_f32`.
        unsafe {
            self.k_rmsnorm_bwd_half_add_cast
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// Fused 3-buffer FP32 -> BF16/FP16 cast (`dQ, dK, dV` in 1 kernel launch instead of 3!).
    #[allow(clippy::too_many_arguments)]
    pub fn cast_3buf_f32_to_half(
        &self,
        d1: &mut CudaBuffer,
        s1: &CudaBuffer,
        n1: usize,
        d2: &mut CudaBuffer,
        s2: &CudaBuffer,
        n2: usize,
        d3: &mut CudaBuffer,
        s3: &CudaBuffer,
        n3: usize,
        mode: u32,
    ) -> Result<(), DeviceError> {
        let mut pd1 = d1.device_ptr();
        let mut ps1 = s1.device_ptr();
        let mut vn1 = n1 as u32;
        let mut pd2 = d2.device_ptr();
        let mut ps2 = s2.device_ptr();
        let mut vn2 = n2 as u32;
        let mut pd3 = d3.device_ptr();
        let mut ps3 = s3.device_ptr();
        let mut vn3 = n3 as u32;
        let mut m32 = mode;
        let mut args: [*mut c_void; 10] = [
            (&raw mut pd1).cast(),
            (&raw mut ps1).cast(),
            (&raw mut vn1).cast(),
            (&raw mut pd2).cast(),
            (&raw mut ps2).cast(),
            (&raw mut vn2).cast(),
            (&raw mut pd3).cast(),
            (&raw mut ps3).cast(),
            (&raw mut vn3).cast(),
            (&raw mut m32).cast(),
        ];
        let tot = (n1 + n2 + n3) as u32;
        let cfg = LaunchConfig::linear_1d(tot.div_ceil(256), 256);
        // SAFETY: Parameter pointers match `ns_cast_3buf_f32_to_half`.
        unsafe { self.k_cast_3buf_half.launch(cfg, &self.stream, &mut args) }
    }

    /// Graph-indirect fused Cross-Entropy forward + backward (reads `grad_mult` from device ptr).
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_fwd_bwd_indirect_raw(
        &self,
        loss_sum_ptr: u64,
        dlogits_ptr: u64,
        logits_ptr: u64,
        targets_ptr: u64,
        grad_mult_ptr: u64,
        n_rows: usize,
        vocab: usize,
        ignore_idx: i32,
    ) -> Result<(), DeviceError> {
        let mut p_ls = loss_sum_ptr;
        let mut p_dl = dlogits_ptr;
        let mut p_l = logits_ptr;
        let mut p_t = targets_ptr;
        let mut p_gm = grad_mult_ptr;
        let mut nr = n_rows as u32;
        let mut v = vocab as u32;
        let mut ign = ignore_idx;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_ls).cast(),
            (&raw mut p_dl).cast(),
            (&raw mut p_l).cast(),
            (&raw mut p_t).cast(),
            (&raw mut p_gm).cast(),
            (&raw mut nr).cast(),
            (&raw mut v).cast(),
            (&raw mut ign).cast(),
        ];
        let cfg = LaunchConfig::linear_1d(nr, 256);
        // SAFETY: Parameter pointers match `ns_cross_entropy_fwd_bwd_indirect_f32`.
        unsafe { self.k_ce_fwd_bwd_ind.launch(cfg, &self.stream, &mut args) }
    }

    // ---- NS Quant v2 & Compressed Warp-Parallel KV-Cache Launches ----

    /// Writes single-token `(K, V)` into a typed GPU KV-cache (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`)
    /// using device-resident `meta[1]` (`pos`) for single-submission CUDA Graph compatibility.
    /// The caller must keep `pos` within the allocated cache capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_indirect_typed(
        &self,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        k_src: &CudaBuffer,
        v_src: &CudaBuffer,
        meta: &CudaBuffer,
        n_kv_heads: usize,
        hd: usize,
        kv_dtype: DType,
    ) -> Result<(), DeviceError> {
        let layout = TypedKvLayout::new(kv_dtype, n_kv_heads, hd)?;
        let mut mode = layout.mode;
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_ks = k_src.device_ptr();
        let mut p_vs = v_src.device_ptr();
        let mut p_m = meta.device_ptr();
        let mut kvh = layout.heads;
        let mut hd32 = layout.dim;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_ks).cast(),
            (&raw mut p_vs).cast(),
            (&raw mut p_m).cast(),
            (&raw mut kvh).cast(),
            (&raw mut hd32).cast(),
            (&raw mut mode).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (kvh, 1, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_kv_write_indirect_typed`.
        unsafe {
            self.k_kv_write_ind_typed
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// Writes `batch_len` tokens `(K, V)` into a typed GPU KV-cache (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_write_batch_typed(
        &self,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        k_src: &CudaBuffer,
        v_src: &CudaBuffer,
        start_pos: usize,
        batch_len: usize,
        n_kv_heads: usize,
        hd: usize,
        kv_dtype: DType,
    ) -> Result<(), DeviceError> {
        let layout = TypedKvLayout::new(kv_dtype, n_kv_heads, hd)?;
        let (mut sp, batch) = typed_kv_batch(start_pos, batch_len, layout.heads)?;
        let mut mode = layout.mode;
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_ks = k_src.device_ptr();
        let mut p_vs = v_src.device_ptr();
        let mut kvh = layout.heads;
        let mut hd32 = layout.dim;
        let mut args: [*mut c_void; 8] = [
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_ks).cast(),
            (&raw mut p_vs).cast(),
            (&raw mut sp).cast(),
            (&raw mut kvh).cast(),
            (&raw mut hd32).cast(),
            (&raw mut mode).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (kvh, batch, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_kv_write_batch_typed`.
        unsafe {
            self.k_kv_write_batch_typed
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// 8-warp Flash-Decoding online-softmax GQA decode attention over typed KV-cache
    /// (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`, `hd <= 256`, CUDA Graph indirect `pos`/`t_start`).
    /// The caller must keep device-side `t_start <= pos` inside the validated cache capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attention_warp_typed(
        &self,
        out: &mut CudaBuffer,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        meta: &CudaBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
        kv_dtype: DType,
    ) -> Result<(), DeviceError> {
        let layout = TypedKvLayout::new(kv_dtype, n_kv_heads, hd)?;
        let mut nh = layout.attention_heads(n_heads)?;
        let mut mode = layout.mode;
        let mut p_o = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_m = meta.device_ptr();
        let mut kvh = layout.heads;
        let mut hd32 = layout.dim;
        let mut args: [*mut c_void; 9] = [
            (&raw mut p_o).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut p_m).cast(),
            (&raw mut nh).cast(),
            (&raw mut kvh).cast(),
            (&raw mut hd32).cast(),
            (&raw mut mode).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (nh, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_gqa_decode_attn_warp_typed`.
        unsafe {
            self.k_gqa_decode_attn_warp_typed
                .launch(cfg, &self.stream, &mut args)
        }
    }

    /// 8-warp batched causal GQA prefill attention over typed KV-cache (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_gqa_attention_typed(
        &self,
        out: &mut CudaBuffer,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        start_pos: usize,
        batch_len: usize,
        sliding_window: Option<usize>,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
        kv_dtype: DType,
    ) -> Result<(), DeviceError> {
        let layout = TypedKvLayout::new(kv_dtype, n_kv_heads, hd)?;
        let mut nh = layout.attention_heads(n_heads)?;
        let (mut sp, batch) = typed_kv_batch(start_pos, batch_len, nh)?;
        let mut win = u32::try_from(sliding_window.unwrap_or(0)).map_err(|_| {
            DeviceError::BackendFailure("CUDA GQA sliding window exceeds PTX u32 range".into())
        })?;
        let mut mode = layout.mode;
        let mut p_o = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut kvh = layout.heads;
        let mut hd32 = layout.dim;
        let mut args: [*mut c_void; 10] = [
            (&raw mut p_o).cast(),
            (&raw mut p_q).cast(),
            (&raw mut p_kc).cast(),
            (&raw mut p_vc).cast(),
            (&raw mut sp).cast(),
            (&raw mut win).cast(),
            (&raw mut nh).cast(),
            (&raw mut kvh).cast(),
            (&raw mut hd32).cast(),
            (&raw mut mode).cast(),
        ];
        let cfg = LaunchConfig {
            grid: (nh, batch, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Parameter pointers match `ns_prefill_gqa_attn_typed`.
        unsafe {
            self.k_prefill_gqa_attn_typed
                .launch(cfg, &self.stream, &mut args)
        }
    }
}
