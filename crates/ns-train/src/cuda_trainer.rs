//! High-Performance CUDA Tensor-Core Transformer Training Engine (`ns-train::cuda_trainer`).
//!
//! Combines dynamic cuBLAS Tensor-Core GEMM (`BF16`/`FP16`/`TF32`/`FP32`), 14 hand-written
//! PTX 7.0 training kernels, Flash-style O(1)-workspace Causal GQA forward/backward,
//! GPU Fused Chunked Linear Cross-Entropy (never materializes `[B, S, V]`!),
//! configurable Gradient Checkpointing (fits `RustAI-100M` easily in 8 GB RTX 3070M VRAM),
//! and single-pass Fused GPU AdamW with simultaneous shadow-weight casting and gradient zeroing!

use std::collections::BTreeMap;
use std::time::Instant;

use ns_amp::{GradScaler, Precision};
use ns_checkpoint::{TrainingCheckpoint, TrainingProgress};
use ns_core::{DType, DeviceError, ModelConfig};
use ns_cuda::{
    ADAMW8_GPU_BLOCK_SIZE, CudaBackend, CudaBuffer, CudaEvent, CudaGraph, CudaGraphExec,
    GemmDataType, GemmOp, ParamMeta8Gpu, ParamMetaGpu, PinnedHostBuffer, build_adamw8_blocks,
    build_multi_tensor_chunks,
};
use ns_data::TokenBatch;
use ns_graph::GradientCheckpointing;
use ns_nn::{CausalLanguageModel, Module, StateDict};
use ns_optim::{OptimizerStateDict, ParamOptimState};
use ns_scheduler::{AnyScheduler, LrScheduler};

use crate::config::{AttentionBackend, RestoreMode, TrainBackend, TrainError, TrainingConfig};
use crate::profiler::{CudaGraphExecutionStats, EvalReport, StepReport};

#[derive(Debug)]
struct GpuParam {
    name: String,
    shape: Vec<usize>,
    numel: usize,
    decay_group: bool,
    is_8bit: bool,
    w_f32: CudaBuffer,
    w_half: Option<CudaBuffer>,
    g_f32: CudaBuffer,
    /// FP32 1st moment when `!is_8bit`, or signed `i8` quantized 1st moment when `is_8bit`.
    m_f32: CudaBuffer,
    /// FP32 2nd moment when `!is_8bit`, or unsigned `u8` quantized `sqrt(v)` when `is_8bit`.
    v_f32: CudaBuffer,
    m_scales: Option<CudaBuffer>,
    s_scales: Option<CudaBuffer>,
}

impl GpuParam {
    fn from_host(
        gpu: &CudaBackend,
        name: String,
        shape: Vec<usize>,
        data: &[f32],
        precision: Precision,
        needs_half: bool,
        optimizer_8bit: bool,
    ) -> Result<Self, DeviceError> {
        let alloc = gpu.allocator();
        let numel = data.len();
        let decay_group = shape.len() >= 2;
        let is_8bit = optimizer_8bit && decay_group && numel >= ADAMW8_GPU_BLOCK_SIZE;
        let w_f32 = alloc.upload_f32(data)?;
        let w_half = if needs_half && precision != Precision::Fp32 {
            let mut buf = alloc.alloc(numel * 2)?;
            match precision {
                Precision::Bf16 => gpu.cast_f32_to_bf16(&mut buf, &w_f32, numel)?,
                Precision::Fp16 => gpu.cast_f32_to_f16(&mut buf, &w_f32, numel)?,
                Precision::Fp32 => {}
            }
            Some(buf)
        } else {
            None
        };
        let g_f32 = alloc.alloc_zeroed(numel * 4)?;
        let (m_f32, v_f32, m_scales, s_scales) = if is_8bit {
            let n_blocks = numel.div_ceil(ADAMW8_GPU_BLOCK_SIZE).max(1);
            (
                alloc.alloc_zeroed(numel)?,
                alloc.alloc_zeroed(numel)?,
                Some(alloc.alloc_zeroed(n_blocks * 4)?),
                Some(alloc.alloc_zeroed(n_blocks * 4)?),
            )
        } else {
            (
                alloc.alloc_zeroed(numel * 4)?,
                alloc.alloc_zeroed(numel * 4)?,
                None,
                None,
            )
        };
        Ok(Self {
            name,
            shape,
            numel,
            decay_group,
            is_8bit,
            w_f32,
            w_half,
            g_f32,
            m_f32,
            v_f32,
            m_scales,
            s_scales,
        })
    }

    fn sync_half_from_f32(
        &mut self,
        gpu: &CudaBackend,
        precision: Precision,
    ) -> Result<(), DeviceError> {
        if let Some(ref mut wh) = self.w_half {
            match precision {
                Precision::Bf16 => gpu.cast_f32_to_bf16(wh, &self.w_f32, self.numel)?,
                Precision::Fp16 => gpu.cast_f32_to_f16(wh, &self.w_f32, self.numel)?,
                Precision::Fp32 => {}
            }
        }
        Ok(())
    }

    fn zero_grad_async(&mut self, gpu: &CudaBackend) -> Result<(), DeviceError> {
        gpu.scale_inplace_f32(&mut self.g_f32, 0.0, self.numel)
    }
}

#[derive(Debug)]
struct GpuLayerParams {
    attn_norm: GpuParam,
    wq: GpuParam,
    wk: GpuParam,
    wv: GpuParam,
    wo: GpuParam,
    ffn_norm: GpuParam,
    w_gate: GpuParam,
    w_up: GpuParam,
    w_down: GpuParam,
}

#[derive(Debug)]
struct LayerActSlot {
    x_norm: CudaBuffer,
    rstd1: CudaBuffer,
    q: CudaBuffer,
    k: CudaBuffer,
    v: CudaBuffer,
    attn_out: CudaBuffer,
    lse: CudaBuffer,
    h1: CudaBuffer,
    ffn_norm: CudaBuffer,
    rstd2: CudaBuffer,
    gate: CudaBuffer,
    up: CudaBuffer,
    swiglu_out: Option<CudaBuffer>,
}

impl LayerActSlot {
    fn alloc(
        gpu: &CudaBackend,
        cfg: &ModelConfig,
        max_tokens: usize,
        act_bytes: usize,
        store_swiglu: bool,
    ) -> Result<Self, DeviceError> {
        let alloc = gpu.allocator();
        let d = cfg.d_model;
        let qd = cfg.n_heads * cfg.head_dim();
        let kvd = cfg.n_kv_heads * cfg.head_dim();
        let ff = cfg.d_ff;
        Ok(Self {
            // Native BF16/FP16 (2B) when native mixed-precision active; FP32 (4B) otherwise!
            x_norm: alloc.alloc(max_tokens * d * act_bytes)?,
            rstd1: alloc.alloc(max_tokens * 4)?,
            q: alloc.alloc(max_tokens * qd * act_bytes)?,
            k: alloc.alloc(max_tokens * kvd * act_bytes)?,
            v: alloc.alloc(max_tokens * kvd * act_bytes)?,
            attn_out: alloc.alloc(max_tokens * qd * act_bytes)?,
            lse: alloc.alloc(max_tokens * cfg.n_heads * 4)?,
            h1: alloc.alloc(max_tokens * d * 4)?,
            ffn_norm: alloc.alloc(max_tokens * d * act_bytes)?,
            rstd2: alloc.alloc(max_tokens * 4)?,
            gate: alloc.alloc(max_tokens * ff * act_bytes)?,
            up: alloc.alloc(max_tokens * ff * act_bytes)?,
            swiglu_out: if store_swiglu {
                Some(alloc.alloc(max_tokens * ff * act_bytes)?)
            } else {
                None
            },
        })
    }
}

#[derive(Debug)]
struct AttnScratch {
    max_b_chunk: usize,
    q_bh: CudaBuffer,
    k_bh: CudaBuffer,
    v_bh: CudaBuffer,
    o_bh: CudaBuffer,
    do_bh: CudaBuffer,
    p_mat: CudaBuffer,
    dp_mat: CudaBuffer,
    h_a: CudaBuffer,
    h_q: CudaBuffer,
    h_k: CudaBuffer,
    h_v: CudaBuffer,
    h_do: CudaBuffer,
}

impl AttnScratch {
    fn alloc(
        gpu: &CudaBackend,
        cfg: &ModelConfig,
        max_bsz: usize,
        max_seq: usize,
        prec: Precision,
        native_half: bool,
    ) -> Result<Self, DeviceError> {
        let alloc = gpu.allocator();
        let hd = cfg.head_dim();
        let max_b_chunk = if max_seq <= 512 {
            max_bsz.max(1)
        } else {
            max_bsz.clamp(1, 2)
        };
        let bh = max_b_chunk * cfg.n_heads;
        let qkv_elems = (bh * max_seq * hd).max(1);
        let ss_elems = (bh * max_seq * max_seq).max(1);
        let eb = if native_half { 2 } else { 4 };
        // When `native_half` is active, q_bh/k_bh/v_bh/o_bh/do_bh/p_mat/dp_mat ARE native BF16/FP16
        // so separate cast buffers `h_*` are completely eliminated (4B dummy)!
        let ha_bytes = if prec == Precision::Fp32 || native_half {
            4
        } else {
            ss_elems.max(qkv_elems) * 2
        };
        let hb_bytes = if prec == Precision::Fp32 || native_half {
            4
        } else {
            qkv_elems * 2
        };
        Ok(Self {
            max_b_chunk,
            q_bh: alloc.alloc(qkv_elems * eb)?,
            k_bh: alloc.alloc(qkv_elems * eb)?,
            v_bh: alloc.alloc(qkv_elems * eb)?,
            o_bh: alloc.alloc(qkv_elems * eb)?,
            do_bh: alloc.alloc(qkv_elems * eb)?,
            p_mat: alloc.alloc(ss_elems * eb)?,
            dp_mat: alloc.alloc(ss_elems * eb)?,
            h_a: alloc.alloc(ha_bytes)?,
            h_q: alloc.alloc(hb_bytes)?,
            h_k: alloc.alloc(hb_bytes)?,
            h_v: alloc.alloc(hb_bytes)?,
            h_do: alloc.alloc(hb_bytes)?,
        })
    }
}

/// Host staging and profiling events belonging to one microbatch. A slot enters
/// the ring only after all fallible allocations have succeeded.
#[derive(Debug)]
struct StagedMicrobatch {
    ids: PinnedHostBuffer,
    targets: PinnedHostBuffer,
    grad_mult: PinnedHostBuffer,
    fwd_start: CudaEvent,
    fwd_end: CudaEvent,
    bwd_end: CudaEvent,
}

impl StagedMicrobatch {
    fn new(gpu: &CudaBackend, token_bytes: usize) -> Result<Self, DeviceError> {
        Ok(Self {
            ids: PinnedHostBuffer::new(gpu.context().clone(), token_bytes)?,
            targets: PinnedHostBuffer::new(gpu.context().clone(), token_bytes)?,
            grad_mult: PinnedHostBuffer::new(gpu.context().clone(), 4)?,
            fwd_start: CudaEvent::new(gpu.context().clone(), true)?,
            fwd_end: CudaEvent::new(gpu.context().clone(), true)?,
            bwd_end: CudaEvent::new(gpu.context().clone(), true)?,
        })
    }
}

/// Preserve a valid ring of complete slots even if allocation fails partway
/// through growth. Previously separate vectors could acquire differing lengths.
fn grow_staging_slots<T>(
    slots: &mut Vec<T>,
    minimum: usize,
    mut allocate_slot: impl FnMut() -> Result<T, DeviceError>,
) -> Result<(), DeviceError> {
    slots
        .try_reserve(minimum.saturating_sub(slots.len()))
        .map_err(|e| DeviceError::BackendFailure(format!("host staging metadata: {e}")))?;
    while slots.len() < minimum {
        slots.push(allocate_slot()?);
    }
    Ok(())
}

#[derive(Debug)]
struct TrainScratch {
    max_tokens: usize,
    ce_chunk_size: usize,
    native_half: bool,
    // Per-layer FP32 residual stream snapshots x_in[0..=n_layers]
    layer_x_in: Vec<CudaBuffer>,
    // Full saved slots for non-checkpointed layers (None if checkpointed)
    saved_slots: Vec<Option<LayerActSlot>>,
    // Shared recomputation slot used when any layer is gradient-checkpointed
    recomp_slot: Option<LayerActSlot>,
    // Reusable Tensor-Core Batched Causal Attention scratch (ONLY allocated for CublasStrided!)
    attn_ws: Option<AttnScratch>,
    // O(S) FP32 accumulation buffers for native-half SRAM-Tiled Attention Backward (0 bytes for CublasStrided/FP32!)
    tiled_dq_f32: Option<CudaBuffer>,
    tiled_dk_f32: Option<CudaBuffer>,
    tiled_dv_f32: Option<CudaBuffer>,
    // Final norm saved tensors (`final_norm_out` is native half when native_half == true)
    final_norm_out: CudaBuffer,
    final_rstd: CudaBuffer,
    // Backward gradient scratch (reused across every layer — ZERO allocations per step!)
    d_x: CudaBuffer,
    d_x_sub: CudaBuffer,
    sub_out: CudaBuffer,
    d_q: CudaBuffer,
    d_k: CudaBuffer,
    d_v: CudaBuffer,
    d_attn_out: CudaBuffer,
    d_vec: CudaBuffer,
    d_gate: CudaBuffer,
    d_up: CudaBuffer,
    d_swiglu: CudaBuffer,
    // Half-precision staging buffers (only [ce_chunk, vocab] in native_half mode!)
    half_a: CudaBuffer,
    half_b: CudaBuffer,
    // Chunked Linear Cross-Entropy logits buffer [ce_chunk_size, vocab_size] (strict FP32)
    chunk_logits: CudaBuffer,
    // One fixed-address pair: H2D, forward and backward share the compute
    // stream, and both captured graphs reference these same device allocations.
    d_input_ids: CudaBuffer,
    d_targets: CudaBuffer,
    d_grad_mult: CudaBuffer,
    d_loss_sum: CudaBuffer,
    d_grad_sq: CudaBuffer,
    // Precomputed RoPE tables on GPU
    d_cos: CudaBuffer,
    d_sin: CudaBuffer,
}

/// Complete high-performance NVIDIA CUDA Transformer Trainer (NS CUDA v3.5: Native Mixed Precision,
/// O(S) Ampere MMA SRAM-Tiled Attention, Multi-Tensor GPU Optimizer & Training CUDA Graphs).
#[derive(Debug)]
pub struct CudaTransformerTrainer {
    gpu: CudaBackend,
    pub model_config: ModelConfig,
    pub cfg: TrainingConfig,
    resolved_attn: AttentionBackend,
    tok_emb: GpuParam,
    layers: Vec<GpuLayerParams>,
    final_norm: GpuParam,
    lm_head: Option<GpuParam>, // None when tie_embeddings == true!
    // Device-resident descriptor tables for 1-launch Multi-Tensor GradNorm / AdamW / ZeroGrad!
    d_param_metas: CudaBuffer,
    d_param_chunks: CudaBuffer,
    n_param_chunks: usize,
    // Optional 8-bit block-wise AdamW8 descriptor tables (1 launch over 256-elem blocks)
    d_param_metas8: Option<CudaBuffer>,
    d_param_blocks8: Option<CudaBuffer>,
    n_param_blocks8: usize,
    // Cached fixed-shape Training CUDA Graphs: ((bsz, seq_len), fwd_graph, bwd_graph)
    graph_warmup_done: bool,
    cached_train_graphs: Option<((usize, usize), CudaGraphExec, CudaGraphExec)>,
    graph_execution: CudaGraphExecutionStats,
    scratch: TrainScratch,
    pub scheduler: AnyScheduler,
    pub scaler: GradScaler,
    pub progress: TrainingProgress,
    opt_step: u64,
    // Distinct pinned host buffers/events per in-flight microbatch; their
    // lifetime extends through the final optimizer event synchronization.
    staging: Vec<StagedMicrobatch>,
    ev_opt_start: CudaEvent,
    ev_opt_end: CudaEvent,
}

impl CudaTransformerTrainer {
    /// Initializes GPU training buffers, uploads model weights from `model`, and pre-allocates
    /// all activation & scratch VRAM upfront for `(max_bsz, max_seq_len)`.
    pub fn from_model(
        model: &CausalLanguageModel,
        cfg: TrainingConfig,
        total_steps: u64,
    ) -> Result<Self, TrainError> {
        cfg.require_supported_host_admission()?;
        cfg.require_supported_backend(TrainBackend::Cuda)?;
        // A direct Rust caller can construct a model with dropout different
        // from cfg.dropout. The custom CUDA graph cannot execute those masks.
        if model.emb_drop.p != 0.0
            || model
                .layers
                .items
                .iter()
                .any(|layer| layer.attn.resid_drop.p != 0.0 || layer.ffn.drop.p != 0.0)
        {
            return Err(TrainError::Config(
                "CUDA training does not support nonzero dropout in the supplied model".into(),
            ));
        }
        let max_tokens = cfg
            .micro_batch_size
            .max(1)
            .checked_mul(cfg.seq_len.max(1))
            .ok_or_else(|| TrainError::Config("CUDA training token capacity overflow".into()))?;
        let token_bytes = max_tokens
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| TrainError::Config("CUDA training token buffer size overflow".into()))?;
        let gpu = CudaBackend::new(0, cfg.vram_budget_bytes)?;
        let mcfg = model.config.clone();
        let prec = cfg.precision;
        let native_half = prec != Precision::Fp32 && gpu.has_cublas();
        if cfg.recompute_swiglu_output && !native_half {
            return Err(TrainError::Config(
                "recompute_swiglu_output requires native CUDA BF16/FP16 with cuBLAS".into(),
            ));
        }
        let sd = model.state_dict();

        let get_w = |name: &str| -> Result<(Vec<usize>, Vec<f32>), TrainError> {
            sd.get(name)
                .cloned()
                .ok_or_else(|| TrainError::Config(format!("missing model weight '{name}'")))
        };

        let opt_8bit = cfg.optimizer_8bit;
        let (s, d) = get_w("tok_emb.weight")?;
        let tok_emb =
            GpuParam::from_host(&gpu, "tok_emb.weight".into(), s, &d, prec, true, opt_8bit)?;

        let mut layers = Vec::with_capacity(mcfg.n_layers);
        for i in 0..mcfg.n_layers {
            let load_p = |name: String, needs_half: bool| -> Result<GpuParam, TrainError> {
                let (sh, dat) = get_w(&name)?;
                Ok(GpuParam::from_host(
                    &gpu, name, sh, &dat, prec, needs_half, opt_8bit,
                )?)
            };
            layers.push(GpuLayerParams {
                attn_norm: load_p(format!("layers.{i}.attn_norm.weight"), false)?,
                wq: load_p(format!("layers.{i}.attn.wq.weight"), true)?,
                wk: load_p(format!("layers.{i}.attn.wk.weight"), true)?,
                wv: load_p(format!("layers.{i}.attn.wv.weight"), true)?,
                wo: load_p(format!("layers.{i}.attn.wo.weight"), true)?,
                ffn_norm: load_p(format!("layers.{i}.ffn_norm.weight"), false)?,
                w_gate: load_p(format!("layers.{i}.ffn.w_gate.weight"), true)?,
                w_up: load_p(format!("layers.{i}.ffn.w_up.weight"), true)?,
                w_down: load_p(format!("layers.{i}.ffn.w_down.weight"), true)?,
            });
        }

        let (s, d) = get_w("final_norm.weight")?;
        let final_norm = GpuParam::from_host(
            &gpu,
            "final_norm.weight".into(),
            s,
            &d,
            prec,
            false,
            opt_8bit,
        )?;

        let lm_head = if mcfg.tie_embeddings {
            None
        } else {
            let (s, d) = get_w("lm_head.weight")?;
            Some(GpuParam::from_host(
                &gpu,
                "lm_head.weight".into(),
                s,
                &d,
                prec,
                true,
                opt_8bit,
            )?)
        };

        let ce_chunk_size = cfg.ce_chunk_size.max(1).min(max_tokens);
        let act_bytes = if native_half { 2 } else { 4 };
        let alloc = gpu.allocator();
        let dm = mcfg.d_model;
        let qd = mcfg.n_heads * mcfg.head_dim();
        let kvd = mcfg.n_kv_heads * mcfg.head_dim();
        let ff = mcfg.d_ff;

        let mut layer_x_in = Vec::with_capacity(mcfg.n_layers + 1);
        for _ in 0..=mcfg.n_layers {
            layer_x_in.push(alloc.alloc(max_tokens * dm * 4)?);
        }

        let mut saved_slots = Vec::with_capacity(mcfg.n_layers);
        let mut any_ckpt = false;
        for i in 0..mcfg.n_layers {
            let is_ckpt = match cfg.grad_checkpointing {
                GradientCheckpointing::Disabled => false,
                GradientCheckpointing::EveryBlock => true,
                GradientCheckpointing::EveryNBlocks(n) => {
                    let n = n.max(1);
                    !i.is_multiple_of(n)
                }
            };
            if is_ckpt {
                any_ckpt = true;
                saved_slots.push(None);
            } else {
                saved_slots.push(Some(LayerActSlot::alloc(
                    &gpu,
                    &mcfg,
                    max_tokens,
                    act_bytes,
                    !cfg.recompute_swiglu_output,
                )?));
            }
        }
        let recomp_slot = if any_ckpt {
            Some(LayerActSlot::alloc(
                &gpu,
                &mcfg,
                max_tokens,
                act_bytes,
                !cfg.recompute_swiglu_output,
            )?)
        } else {
            None
        };

        let half_a_bytes = if prec == Precision::Fp32 {
            4
        } else if native_half {
            (ce_chunk_size * mcfg.vocab_size).max(1) * 2
        } else {
            (max_tokens * dm.max(qd).max(ff))
                .max(ce_chunk_size * mcfg.vocab_size)
                .max(1)
                * 2
        };
        let half_b_bytes = if prec == Precision::Fp32 || native_half {
            4
        } else {
            half_a_bytes
        };

        let hd = mcfg.head_dim();
        let resolved_attn = match cfg.attention_backend {
            AttentionBackend::Auto => {
                let use_tiled = CudaBackend::supports_tiled_attention_hd(hd)
                    && ((native_half && gpu.has_tiled_mma_attention())
                        || (!native_half && (!gpu.has_cublas() || cfg.seq_len >= 1024)));
                if use_tiled {
                    AttentionBackend::TiledSram
                } else if gpu.has_cublas() {
                    AttentionBackend::CublasStrided
                } else {
                    AttentionBackend::FlashO1
                }
            }
            AttentionBackend::TiledSram => {
                if !CudaBackend::supports_tiled_attention_hd(hd) {
                    return Err(TrainError::Config(format!(
                        "attention_backend=tiled_sram requires head_dim in {{32, 64, 128}}, got {hd}"
                    )));
                }
                if native_half && !gpu.has_tiled_mma_attention() {
                    return Err(TrainError::Config(
                        "attention_backend=tiled_sram in BF16/FP16 requires Ampere sm_80+ GPU"
                            .into(),
                    ));
                }
                AttentionBackend::TiledSram
            }
            AttentionBackend::CublasStrided => {
                if !gpu.has_cublas() {
                    return Err(TrainError::Config(
                        "attention_backend=cublas_strided requires cuBLAS".into(),
                    ));
                }
                AttentionBackend::CublasStrided
            }
            AttentionBackend::FlashO1 => {
                if native_half {
                    return Err(TrainError::Config(
                        "attention_backend=flash_o1 is FP32-only; use tiled_sram or cublas_strided for BF16/FP16".into(),
                    ));
                }
                AttentionBackend::FlashO1
            }
        };

        let attn_ws = if resolved_attn == AttentionBackend::CublasStrided {
            Some(AttnScratch::alloc(
                &gpu,
                &mcfg,
                cfg.micro_batch_size.max(1),
                cfg.seq_len.max(1),
                prec,
                native_half,
            )?)
        } else {
            None
        };
        let (tiled_dq_f32, tiled_dk_f32, tiled_dv_f32) =
            if resolved_attn == AttentionBackend::TiledSram && native_half {
                (
                    Some(alloc.alloc(max_tokens * qd * 4)?),
                    Some(alloc.alloc(max_tokens * kvd * 4)?),
                    Some(alloc.alloc(max_tokens * kvd * 4)?),
                )
            } else {
                (None, None, None)
            };

        let ring_len = cfg.grad_accum_steps.max(1);
        let d_input_ids = alloc.alloc(token_bytes)?;
        let d_targets = alloc.alloc(token_bytes)?;
        let mut staging = Vec::new();
        grow_staging_slots(&mut staging, ring_len, || {
            StagedMicrobatch::new(&gpu, token_bytes)
        })?;

        // Build Multi-Tensor GPU Optimizer & GradNorm descriptor tables (uploaded ONCE!)
        let mut param_metas: Vec<ParamMetaGpu> = Vec::with_capacity(2 + layers.len() * 9 + 1);
        let push_meta = |v: &mut Vec<ParamMetaGpu>, p: &GpuParam| {
            v.push(ParamMetaGpu {
                w_f32: p.w_f32.device_ptr(),
                w_half: p.w_half.as_ref().map_or(0, CudaBuffer::device_ptr),
                g_f32: p.g_f32.device_ptr(),
                m_f32: p.m_f32.device_ptr(),
                v_f32: p.v_f32.device_ptr(),
                numel: p.numel as u32,
                decay: u32::from(p.decay_group),
            });
        };
        push_meta(&mut param_metas, &tok_emb);
        for l in &layers {
            push_meta(&mut param_metas, &l.attn_norm);
            push_meta(&mut param_metas, &l.wq);
            push_meta(&mut param_metas, &l.wk);
            push_meta(&mut param_metas, &l.wv);
            push_meta(&mut param_metas, &l.wo);
            push_meta(&mut param_metas, &l.ffn_norm);
            push_meta(&mut param_metas, &l.w_gate);
            push_meta(&mut param_metas, &l.w_up);
            push_meta(&mut param_metas, &l.w_down);
        }
        push_meta(&mut param_metas, &final_norm);
        if let Some(ref lm) = lm_head {
            push_meta(&mut param_metas, lm);
        }
        let param_chunks = build_multi_tensor_chunks(&param_metas);
        let n_param_chunks = param_chunks.len();
        // SAFETY: `ParamMetaGpu` and `ChunkDescGpu` are `#[repr(C)]` plain old data with no padding holes read.
        let meta_bytes = unsafe {
            std::slice::from_raw_parts(
                param_metas.as_ptr().cast::<u8>(),
                std::mem::size_of_val(param_metas.as_slice()),
            )
        };
        // SAFETY: `ChunkDescGpu` is `#[repr(C)]` four u32s (16 bytes, zero padding).
        let chunk_bytes = unsafe {
            std::slice::from_raw_parts(
                param_chunks.as_ptr().cast::<u8>(),
                std::mem::size_of_val(param_chunks.as_slice()),
            )
        };
        let d_param_metas = alloc.upload_bytes(meta_bytes)?;
        let d_param_chunks = alloc.upload_bytes(chunk_bytes)?;

        // Optional 8-bit block-wise AdamW8 descriptor tables (1 launch over 256-elem blocks)
        let (d_param_metas8, d_param_blocks8, n_param_blocks8) = if opt_8bit {
            let mut metas8: Vec<ParamMeta8Gpu> = Vec::with_capacity(param_metas.len());
            let push_m8 = |v: &mut Vec<ParamMeta8Gpu>, p: &GpuParam| {
                v.push(ParamMeta8Gpu {
                    w_f32: p.w_f32.device_ptr(),
                    w_half: p.w_half.as_ref().map_or(0, CudaBuffer::device_ptr),
                    g_f32: p.g_f32.device_ptr(),
                    m_buf: p.m_f32.device_ptr(),
                    s_buf: p.v_f32.device_ptr(),
                    m_scales: p.m_scales.as_ref().map_or(0, CudaBuffer::device_ptr),
                    s_scales: p.s_scales.as_ref().map_or(0, CudaBuffer::device_ptr),
                    numel: p.numel as u32,
                    decay: u32::from(p.decay_group),
                    is_8bit: u32::from(p.is_8bit),
                    _pad: 0,
                });
            };
            push_m8(&mut metas8, &tok_emb);
            for l in &layers {
                push_m8(&mut metas8, &l.attn_norm);
                push_m8(&mut metas8, &l.wq);
                push_m8(&mut metas8, &l.wk);
                push_m8(&mut metas8, &l.wv);
                push_m8(&mut metas8, &l.wo);
                push_m8(&mut metas8, &l.ffn_norm);
                push_m8(&mut metas8, &l.w_gate);
                push_m8(&mut metas8, &l.w_up);
                push_m8(&mut metas8, &l.w_down);
            }
            push_m8(&mut metas8, &final_norm);
            if let Some(ref lm) = lm_head {
                push_m8(&mut metas8, lm);
            }
            let blocks8 = build_adamw8_blocks(&metas8);
            let n_b8 = blocks8.len();
            // SAFETY: `ParamMeta8Gpu` and `AdamW8BlockDescGpu` are `#[repr(C)]` plain old data with explicit `_pad: 0`.
            let m8_bytes = unsafe {
                std::slice::from_raw_parts(
                    metas8.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(metas8.as_slice()),
                )
            };
            let b8_bytes = unsafe {
                std::slice::from_raw_parts(
                    blocks8.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(blocks8.as_slice()),
                )
            };
            (
                Some(alloc.upload_bytes(m8_bytes)?),
                Some(alloc.upload_bytes(b8_bytes)?),
                n_b8,
            )
        } else {
            (None, None, 0)
        };

        let scratch = TrainScratch {
            max_tokens,
            ce_chunk_size,
            native_half,
            layer_x_in,
            saved_slots,
            recomp_slot,
            attn_ws,
            tiled_dq_f32,
            tiled_dk_f32,
            tiled_dv_f32,
            final_norm_out: alloc.alloc(max_tokens * dm * act_bytes)?,
            final_rstd: alloc.alloc(max_tokens * 4)?,
            d_x: alloc.alloc(max_tokens * dm * 4)?,
            d_x_sub: alloc.alloc(max_tokens * dm * act_bytes)?,
            sub_out: alloc.alloc(max_tokens * dm * act_bytes)?,
            d_q: alloc.alloc(max_tokens * qd * act_bytes)?,
            d_k: alloc.alloc(max_tokens * kvd * act_bytes)?,
            d_v: alloc.alloc(max_tokens * kvd * act_bytes)?,
            d_attn_out: alloc.alloc(max_tokens * qd * act_bytes)?,
            d_vec: alloc.alloc(max_tokens * mcfg.n_heads * 4)?,
            d_gate: alloc.alloc(max_tokens * ff * act_bytes)?,
            d_up: alloc.alloc(max_tokens * ff * act_bytes)?,
            d_swiglu: alloc.alloc(max_tokens * ff * act_bytes)?,
            half_a: alloc.alloc(half_a_bytes)?,
            half_b: alloc.alloc(half_b_bytes)?,
            chunk_logits: alloc.alloc(ce_chunk_size * mcfg.vocab_size * 4)?,
            d_input_ids,
            d_targets,
            d_grad_mult: alloc.alloc_zeroed(4)?,
            d_loss_sum: alloc.alloc_zeroed(4)?,
            d_grad_sq: alloc.alloc_zeroed(4)?,
            d_cos: alloc.upload_f32(&model.rope.cos)?,
            d_sin: alloc.upload_f32(&model.rope.sin)?,
        };

        let ev_opt_start = CudaEvent::new(gpu.context().clone(), true)?;
        let ev_opt_end = CudaEvent::new(gpu.context().clone(), true)?;

        gpu.synchronize()?;

        let scheduler = AnyScheduler::from_name(
            &cfg.lr_schedule,
            cfg.max_lr,
            cfg.min_lr,
            cfg.warmup_steps,
            total_steps.max(1),
        );
        let scaler = GradScaler::new(cfg.precision.requires_loss_scaling());
        let progress = TrainingProgress {
            rng_seed: cfg.seed,
            dataset_fingerprint: cfg.dataset_fingerprint,
            ..TrainingProgress::default()
        };

        Ok(Self {
            gpu,
            model_config: mcfg,
            cfg,
            resolved_attn,
            tok_emb,
            layers,
            final_norm,
            lm_head,
            d_param_metas,
            d_param_chunks,
            n_param_chunks,
            d_param_metas8,
            d_param_blocks8,
            n_param_blocks8,
            graph_warmup_done: false,
            cached_train_graphs: None,
            graph_execution: CudaGraphExecutionStats::default(),
            scratch,
            scheduler,
            scaler,
            progress,
            opt_step: 0,
            staging,
            ev_opt_start,
            ev_opt_end,
        })
    }

    #[must_use]
    pub fn gpu_device_name(&self) -> String {
        self.gpu.device().name.clone()
    }

    #[must_use]
    pub fn has_cublas(&self) -> bool {
        self.gpu.has_cublas()
    }

    #[must_use]
    pub const fn attention_backend(&self) -> AttentionBackend {
        self.resolved_attn
    }

    #[must_use]
    pub fn vram_stats_mb(&self) -> (f64, f64) {
        let st = self.gpu.allocator().stats();
        let mb = 1024.0 * 1024.0;
        (st.allocated_bytes as f64 / mb, st.peak_bytes as f64 / mb)
    }

    #[must_use]
    pub fn vram_used_bytes(&self) -> u64 {
        self.gpu.allocator().stats().allocated_bytes
    }

    #[inline]
    fn half_mode_and_gdt(prec: Precision) -> (u32, GemmDataType) {
        match prec {
            Precision::Bf16 => (1, GemmDataType::BF16),
            Precision::Fp16 => (2, GemmDataType::F16),
            Precision::Fp32 => (0, GemmDataType::F32),
        }
    }

    /// Native BF16/FP16 linear forward: `Y_half = X_half @ W_half^T` (FP32 Tensor Core accumulation, 0 casts!).
    #[allow(clippy::too_many_arguments)]
    fn linear_fwd_native_half_raw(
        gpu: &CudaBackend,
        gdt: GemmDataType,
        y_half_ptr: u64,
        x_half_ptr: u64,
        w: &GpuParam,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        let wh = w.w_half.as_ref().expect("half weight shadow").device_ptr();
        gpu.gemm_row_major_raw(
            GemmOp::NoTrans,
            GemmOp::Trans,
            m,
            n,
            k,
            1.0,
            x_half_ptr,
            gdt,
            wh,
            gdt,
            0.0,
            y_half_ptr,
            gdt,
            false,
        )
    }

    /// Native BF16/FP16 linear backward:
    /// - `dX_half = dY_half @ W_half + beta_dx * dX_half` (native half output, 0 casts!)
    /// - `dW_f32 += dY_half^T @ X_half` (direct FP32 gradient accumulation, 0 casts!)
    #[allow(clippy::too_many_arguments)]
    fn linear_bwd_native_half_raw(
        gpu: &CudaBackend,
        gdt: GemmDataType,
        dx_half_ptr: u64,
        beta_dx: f32,
        w: &GpuParam,
        dy_half_ptr: u64,
        x_half_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        let wh = w.w_half.as_ref().expect("half weight shadow").device_ptr();
        gpu.gemm_row_major_raw(
            GemmOp::NoTrans,
            GemmOp::NoTrans,
            m,
            k,
            n,
            1.0,
            dy_half_ptr,
            gdt,
            wh,
            gdt,
            beta_dx,
            dx_half_ptr,
            gdt,
            false,
        )?;
        gpu.gemm_row_major_raw(
            GemmOp::Trans,
            GemmOp::NoTrans,
            n,
            k,
            m,
            1.0,
            dy_half_ptr,
            gdt,
            x_half_ptr,
            gdt,
            1.0,
            w.g_f32.device_ptr(),
            GemmDataType::F32,
            false,
        )
    }

    /// Native BF16/FP16 strided batched GEMM (all 3 operands native half, FP32 Tensor Core accum!).
    #[allow(clippy::too_many_arguments)]
    fn batched_gemm_native_half(
        gpu: &CudaBackend,
        gdt: GemmDataType,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        batch_count: usize,
    ) -> Result<(), DeviceError> {
        let sa = (m * k) as i64;
        let sb = (k * n) as i64;
        let sc = (m * n) as i64;
        gpu.gemm_strided_batched_raw(
            op_a,
            op_b,
            m,
            n,
            k,
            alpha,
            a.device_ptr(),
            gdt,
            sa,
            b.device_ptr(),
            gdt,
            sb,
            0.0,
            c.device_ptr(),
            gdt,
            sc,
            batch_count,
            false,
        )
    }

    /// Native BF16/FP16 Tensor-Core Causal GQA Attention Forward — ZERO FP32↔BF16 casts, 2x less DRAM!
    #[allow(clippy::too_many_arguments)]
    fn attention_fwd_tc_native_half(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        ws: &mut AttnScratch,
        out_u16: &mut CudaBuffer,
        lse_f32: &mut CudaBuffer,
        q_u16: &CudaBuffer,
        k_u16: &CudaBuffer,
        v_u16: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        let (mode, gdt) = Self::half_mode_and_gdt(prec);
        let nh = mcfg.n_heads;
        let nkv = mcfg.n_kv_heads;
        let groups = nh / nkv;
        let hd = mcfg.head_dim();
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut b0 = 0usize;
        while b0 < bsz {
            let bc = ws.max_b_chunk.min(bsz - b0);
            let bh = bc * nh;

            gpu.bshd_to_bhsd_expand_u16(&mut ws.q_bh, q_u16, b0, bc, seq_len, nh, 1, hd)?;
            gpu.bshd_to_bhsd_expand_u16(&mut ws.k_bh, k_u16, b0, bc, seq_len, nkv, groups, hd)?;
            gpu.bshd_to_bhsd_expand_u16(&mut ws.v_bh, v_u16, b0, bc, seq_len, nkv, groups, hd)?;

            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                seq_len,
                hd,
                scale,
                &ws.q_bh,
                &ws.k_bh,
                &mut ws.p_mat,
                bh,
            )?;
            gpu.causal_softmax_lse_u16(
                &mut ws.p_mat,
                lse_f32,
                b0 * nh * seq_len,
                bh,
                seq_len,
                mode,
            )?;
            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::NoTrans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.p_mat,
                &ws.v_bh,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_u16(out_u16, &ws.o_bh, b0, bc, seq_len, nh, 1, hd, mode)?;
            b0 += bc;
        }
        Ok(())
    }

    /// Native BF16/FP16 Tensor-Core Causal GQA Attention Backward — ZERO FP32↔BF16 casts, 2x less DRAM!
    #[allow(clippy::too_many_arguments)]
    fn attention_bwd_tc_native_half(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        ws: &mut AttnScratch,
        dq_u16: &mut CudaBuffer,
        dk_u16: &mut CudaBuffer,
        dv_u16: &mut CudaBuffer,
        d_vec_f32: &mut CudaBuffer,
        q_u16: &CudaBuffer,
        k_u16: &CudaBuffer,
        v_u16: &CudaBuffer,
        out_u16: &CudaBuffer,
        dout_u16: &CudaBuffer,
        lse_f32: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        let (mode, gdt) = Self::half_mode_and_gdt(prec);
        let nh = mcfg.n_heads;
        let nkv = mcfg.n_kv_heads;
        let groups = nh / nkv;
        let hd = mcfg.head_dim();
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut b0 = 0usize;
        while b0 < bsz {
            let bc = ws.max_b_chunk.min(bsz - b0);
            let bh = bc * nh;

            gpu.bshd_to_bhsd_expand_u16(&mut ws.q_bh, q_u16, b0, bc, seq_len, nh, 1, hd)?;
            gpu.bshd_to_bhsd_expand_u16(&mut ws.k_bh, k_u16, b0, bc, seq_len, nkv, groups, hd)?;
            gpu.bshd_to_bhsd_expand_u16(&mut ws.v_bh, v_u16, b0, bc, seq_len, nkv, groups, hd)?;
            gpu.bshd_to_bhsd_expand_u16(&mut ws.o_bh, out_u16, b0, bc, seq_len, nh, 1, hd)?;
            gpu.bshd_to_bhsd_expand_u16(&mut ws.do_bh, dout_u16, b0, bc, seq_len, nh, 1, hd)?;

            gpu.attn_row_d_bhsd_u16(d_vec_f32, &ws.o_bh, &ws.do_bh, bh, seq_len, hd, mode)?;

            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                seq_len,
                hd,
                scale,
                &ws.q_bh,
                &ws.k_bh,
                &mut ws.p_mat,
                bh,
            )?;
            gpu.attn_recompute_p_u16(&mut ws.p_mat, lse_f32, b0 * nh * seq_len, bh, seq_len, mode)?;

            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::Trans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.p_mat,
                &ws.do_bh,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_u16(dv_u16, &ws.o_bh, b0, bc, seq_len, nkv, groups, hd, mode)?;

            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                seq_len,
                hd,
                1.0,
                &ws.do_bh,
                &ws.v_bh,
                &mut ws.dp_mat,
                bh,
            )?;
            gpu.attn_bwd_ds_u16(
                &mut ws.dp_mat,
                &ws.p_mat,
                d_vec_f32,
                bh,
                seq_len,
                scale,
                mode,
            )?;

            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::NoTrans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.dp_mat,
                &ws.k_bh,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_u16(dq_u16, &ws.o_bh, b0, bc, seq_len, nh, 1, hd, mode)?;

            Self::batched_gemm_native_half(
                gpu,
                gdt,
                GemmOp::Trans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.dp_mat,
                &ws.q_bh,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_u16(dk_u16, &ws.o_bh, b0, bc, seq_len, nkv, groups, hd, mode)?;

            b0 += bc;
        }
        Ok(())
    }

    // ---- Linear GEMM Helpers (FP32 / TF32 / Legacy Staging) ----

    fn cast_if_half(
        gpu: &CudaBackend,
        prec: Precision,
        dst_half: &CudaBuffer,
        src_f32_ptr: u64,
        n: usize,
    ) -> Result<(), DeviceError> {
        match prec {
            Precision::Fp32 => Ok(()),
            Precision::Bf16 => gpu.cast_f32_to_bf16_raw(dst_half.device_ptr(), src_f32_ptr, n),
            Precision::Fp16 => gpu.cast_f32_to_f16_raw(dst_half.device_ptr(), src_f32_ptr, n),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_fwd_precast_raw(
        gpu: &CudaBackend,
        prec: Precision,
        allow_tf32: bool,
        x_half: &CudaBuffer,
        y_ptr: u64,
        x_f32_ptr: u64,
        w: &GpuParam,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        match prec {
            Precision::Fp32 => gpu.gemm_row_major_raw(
                GemmOp::NoTrans,
                GemmOp::Trans,
                m,
                n,
                k,
                1.0,
                x_f32_ptr,
                GemmDataType::F32,
                w.w_f32.device_ptr(),
                GemmDataType::F32,
                0.0,
                y_ptr,
                GemmDataType::F32,
                allow_tf32,
            ),
            Precision::Bf16 | Precision::Fp16 => {
                let gdt = if prec == Precision::Bf16 {
                    GemmDataType::BF16
                } else {
                    GemmDataType::F16
                };
                let wh = w.w_half.as_ref().expect("half weight shadow").device_ptr();
                gpu.gemm_row_major_raw(
                    GemmOp::NoTrans,
                    GemmOp::Trans,
                    m,
                    n,
                    k,
                    1.0,
                    x_half.device_ptr(),
                    gdt,
                    wh,
                    gdt,
                    0.0,
                    y_ptr,
                    GemmDataType::F32,
                    false,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_fwd_raw(
        gpu: &CudaBackend,
        prec: Precision,
        allow_tf32: bool,
        half_a: &CudaBuffer,
        y_ptr: u64,
        x_ptr: u64,
        w: &GpuParam,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        Self::cast_if_half(gpu, prec, half_a, x_ptr, m * k)?;
        Self::linear_fwd_precast_raw(gpu, prec, allow_tf32, half_a, y_ptr, x_ptr, w, m, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bwd_precast_x_raw(
        gpu: &CudaBackend,
        prec: Precision,
        allow_tf32: bool,
        half_a: &CudaBuffer,
        x_half: &CudaBuffer,
        dx_ptr: u64,
        beta_dx: f32,
        w: &GpuParam,
        dy_ptr: u64,
        x_f32_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        match prec {
            Precision::Fp32 => {
                gpu.gemm_row_major_raw(
                    GemmOp::NoTrans,
                    GemmOp::NoTrans,
                    m,
                    k,
                    n,
                    1.0,
                    dy_ptr,
                    GemmDataType::F32,
                    w.w_f32.device_ptr(),
                    GemmDataType::F32,
                    beta_dx,
                    dx_ptr,
                    GemmDataType::F32,
                    allow_tf32,
                )?;
                gpu.gemm_row_major_raw(
                    GemmOp::Trans,
                    GemmOp::NoTrans,
                    n,
                    k,
                    m,
                    1.0,
                    dy_ptr,
                    GemmDataType::F32,
                    x_f32_ptr,
                    GemmDataType::F32,
                    1.0,
                    w.g_f32.device_ptr(),
                    GemmDataType::F32,
                    allow_tf32,
                )
            }
            Precision::Bf16 | Precision::Fp16 => {
                let gdt = if prec == Precision::Bf16 {
                    GemmDataType::BF16
                } else {
                    GemmDataType::F16
                };
                Self::cast_if_half(gpu, prec, half_a, dy_ptr, m * n)?;
                let wh = w.w_half.as_ref().expect("half weight shadow").device_ptr();
                gpu.gemm_row_major_raw(
                    GemmOp::NoTrans,
                    GemmOp::NoTrans,
                    m,
                    k,
                    n,
                    1.0,
                    half_a.device_ptr(),
                    gdt,
                    wh,
                    gdt,
                    beta_dx,
                    dx_ptr,
                    GemmDataType::F32,
                    false,
                )?;
                gpu.gemm_row_major_raw(
                    GemmOp::Trans,
                    GemmOp::NoTrans,
                    n,
                    k,
                    m,
                    1.0,
                    half_a.device_ptr(),
                    gdt,
                    x_half.device_ptr(),
                    gdt,
                    1.0,
                    w.g_f32.device_ptr(),
                    GemmDataType::F32,
                    false,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bwd_raw(
        gpu: &CudaBackend,
        prec: Precision,
        allow_tf32: bool,
        half_a: &CudaBuffer,
        half_b: &CudaBuffer,
        dx_ptr: u64,
        beta_dx: f32,
        w: &GpuParam,
        dy_ptr: u64,
        x_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), DeviceError> {
        Self::cast_if_half(gpu, prec, half_b, x_ptr, m * k)?;
        Self::linear_bwd_precast_x_raw(
            gpu, prec, allow_tf32, half_a, half_b, dx_ptr, beta_dx, w, dy_ptr, x_ptr, m, n, k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_gemm_precast(
        gpu: &CudaBackend,
        prec: Precision,
        allow_tf32: bool,
        op_a: GemmOp,
        op_b: GemmOp,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_f32: &CudaBuffer,
        a_half: &CudaBuffer,
        b_f32: &CudaBuffer,
        b_half: &CudaBuffer,
        c: &mut CudaBuffer,
        batch_count: usize,
    ) -> Result<(), DeviceError> {
        let sa = (m * k) as i64;
        let sb = (k * n) as i64;
        let sc = (m * n) as i64;
        match prec {
            Precision::Fp32 => gpu.gemm_strided_batched_raw(
                op_a,
                op_b,
                m,
                n,
                k,
                alpha,
                a_f32.device_ptr(),
                GemmDataType::F32,
                sa,
                b_f32.device_ptr(),
                GemmDataType::F32,
                sb,
                0.0,
                c.device_ptr(),
                GemmDataType::F32,
                sc,
                batch_count,
                allow_tf32,
            ),
            Precision::Bf16 | Precision::Fp16 => {
                let gdt = if prec == Precision::Bf16 {
                    GemmDataType::BF16
                } else {
                    GemmDataType::F16
                };
                gpu.gemm_strided_batched_raw(
                    op_a,
                    op_b,
                    m,
                    n,
                    k,
                    alpha,
                    a_half.device_ptr(),
                    gdt,
                    sa,
                    b_half.device_ptr(),
                    gdt,
                    sb,
                    0.0,
                    c.device_ptr(),
                    GemmDataType::F32,
                    sc,
                    batch_count,
                    false,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_fwd_tc(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        allow_tf32: bool,
        ws: &mut AttnScratch,
        out: &mut CudaBuffer,
        lse: &mut CudaBuffer,
        q: &CudaBuffer,
        k: &CudaBuffer,
        v: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        let nh = mcfg.n_heads;
        let nkv = mcfg.n_kv_heads;
        let groups = nh / nkv;
        let hd = mcfg.head_dim();
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut b0 = 0usize;
        while b0 < bsz {
            let bc = ws.max_b_chunk.min(bsz - b0);
            let bh = bc * nh;
            let qkv_n = bh * seq_len * hd;
            let ss_n = bh * seq_len * seq_len;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.q_bh, q, b0, bc, seq_len, nh, 1, hd)?;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.k_bh, k, b0, bc, seq_len, nkv, groups, hd)?;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.v_bh, v, b0, bc, seq_len, nkv, groups, hd)?;

            Self::cast_if_half(gpu, prec, &ws.h_q, ws.q_bh.device_ptr(), qkv_n)?;
            Self::cast_if_half(gpu, prec, &ws.h_k, ws.k_bh.device_ptr(), qkv_n)?;
            Self::cast_if_half(gpu, prec, &ws.h_v, ws.v_bh.device_ptr(), qkv_n)?;

            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                seq_len,
                hd,
                scale,
                &ws.q_bh,
                &ws.h_q,
                &ws.k_bh,
                &ws.h_k,
                &mut ws.p_mat,
                bh,
            )?;
            gpu.causal_softmax_lse_f32(&mut ws.p_mat, lse, b0 * nh * seq_len, bh, seq_len)?;
            Self::cast_if_half(gpu, prec, &ws.h_a, ws.p_mat.device_ptr(), ss_n)?;
            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::NoTrans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.p_mat,
                &ws.h_a,
                &ws.v_bh,
                &ws.h_v,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_f32(out, &ws.o_bh, b0, bc, seq_len, nh, 1, hd)?;
            b0 += bc;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_bwd_tc(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        allow_tf32: bool,
        ws: &mut AttnScratch,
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
    ) -> Result<(), DeviceError> {
        let nh = mcfg.n_heads;
        let nkv = mcfg.n_kv_heads;
        let groups = nh / nkv;
        let hd = mcfg.head_dim();
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut b0 = 0usize;
        while b0 < bsz {
            let bc = ws.max_b_chunk.min(bsz - b0);
            let bh = bc * nh;
            let qkv_n = bh * seq_len * hd;
            let ss_n = bh * seq_len * seq_len;

            gpu.bshd_to_bhsd_expand_f32(&mut ws.q_bh, q, b0, bc, seq_len, nh, 1, hd)?;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.k_bh, k, b0, bc, seq_len, nkv, groups, hd)?;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.v_bh, v, b0, bc, seq_len, nkv, groups, hd)?;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.o_bh, out, b0, bc, seq_len, nh, 1, hd)?;
            gpu.bshd_to_bhsd_expand_f32(&mut ws.do_bh, dout, b0, bc, seq_len, nh, 1, hd)?;

            gpu.attn_row_d_bhsd_f32(d_vec, &ws.o_bh, &ws.do_bh, bh, seq_len, hd)?;

            Self::cast_if_half(gpu, prec, &ws.h_q, ws.q_bh.device_ptr(), qkv_n)?;
            Self::cast_if_half(gpu, prec, &ws.h_k, ws.k_bh.device_ptr(), qkv_n)?;
            Self::cast_if_half(gpu, prec, &ws.h_v, ws.v_bh.device_ptr(), qkv_n)?;
            Self::cast_if_half(gpu, prec, &ws.h_do, ws.do_bh.device_ptr(), qkv_n)?;

            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                seq_len,
                hd,
                scale,
                &ws.q_bh,
                &ws.h_q,
                &ws.k_bh,
                &ws.h_k,
                &mut ws.p_mat,
                bh,
            )?;
            gpu.attn_recompute_p_f32(&mut ws.p_mat, lse, b0 * nh * seq_len, bh, seq_len)?;

            Self::cast_if_half(gpu, prec, &ws.h_a, ws.p_mat.device_ptr(), ss_n)?;
            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::Trans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.p_mat,
                &ws.h_a,
                &ws.do_bh,
                &ws.h_do,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_f32(dv, &ws.o_bh, b0, bc, seq_len, nkv, groups, hd)?;

            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                seq_len,
                hd,
                1.0,
                &ws.do_bh,
                &ws.h_do,
                &ws.v_bh,
                &ws.h_v,
                &mut ws.dp_mat,
                bh,
            )?;
            gpu.attn_bwd_ds_f32(&mut ws.dp_mat, &ws.p_mat, d_vec, bh, seq_len, scale)?;

            Self::cast_if_half(gpu, prec, &ws.h_a, ws.dp_mat.device_ptr(), ss_n)?;
            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::NoTrans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.dp_mat,
                &ws.h_a,
                &ws.k_bh,
                &ws.h_k,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_f32(dq, &ws.o_bh, b0, bc, seq_len, nh, 1, hd)?;

            Self::batched_gemm_precast(
                gpu,
                prec,
                allow_tf32,
                GemmOp::Trans,
                GemmOp::NoTrans,
                seq_len,
                hd,
                seq_len,
                1.0,
                &ws.dp_mat,
                &ws.h_a,
                &ws.q_bh,
                &ws.h_q,
                &mut ws.o_bh,
                bh,
            )?;
            gpu.bhsd_to_bshd_reduce_f32(dk, &ws.o_bh, b0, bc, seq_len, nkv, groups, hd)?;

            b0 += bc;
        }
        Ok(())
    }

    /// Runs a single TransformerBlock forward from `x_in` into `x_out`, saving intermediate tensors in `slot`.
    /// When `native_half == true` (BF16/FP16 + cuBLAS), runs the NS CUDA v3 zero-cast fused pipeline!
    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        native_half: bool,
        resolved_attn: AttentionBackend,
        allow_tf32: bool,
        layer: &GpuLayerParams,
        x_in: &CudaBuffer,
        x_out: &mut CudaBuffer,
        slot: &mut LayerActSlot,
        attn_ws: Option<&mut AttnScratch>,
        sub_out: &mut CudaBuffer,
        half_a: &CudaBuffer,
        shared_swiglu: &mut CudaBuffer,
        d_cos: &CudaBuffer,
        d_sin: &CudaBuffer,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        let n_tok = bsz * seq_len;
        let d = mcfg.d_model;
        let hd = mcfg.head_dim();
        let qd = mcfg.n_heads * hd;
        let kvd = mcfg.n_kv_heads * hd;
        let ff = mcfg.d_ff;

        if native_half {
            let (mode, gdt) = Self::half_mode_and_gdt(prec);
            // 1. Attn RMSNorm: FP32 x_in -> native BF16/FP16 x_norm + FP32 rstd1 (0 casts!)
            gpu.rmsnorm_fwd_f32_to_half(
                &mut slot.x_norm,
                &mut slot.rstd1,
                x_in,
                &layer.attn_norm.w_f32,
                n_tok,
                d,
                mcfg.rms_norm_eps,
                mode,
            )?;
            // 2. Native half Q, K, V projections (0 casts!)
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                slot.q.device_ptr(),
                slot.x_norm.device_ptr(),
                &layer.wq,
                n_tok,
                qd,
                d,
            )?;
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                slot.k.device_ptr(),
                slot.x_norm.device_ptr(),
                &layer.wk,
                n_tok,
                kvd,
                d,
            )?;
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                slot.v.device_ptr(),
                slot.x_norm.device_ptr(),
                &layer.wv,
                n_tok,
                kvd,
                d,
            )?;
            // 3. In-place native half RoPE on Q & K
            gpu.rope_batched_train_inplace_u16(
                &mut slot.q,
                d_cos,
                d_sin,
                bsz,
                seq_len,
                mcfg.n_heads,
                hd,
                false,
                mode,
            )?;
            gpu.rope_batched_train_inplace_u16(
                &mut slot.k,
                d_cos,
                d_sin,
                bsz,
                seq_len,
                mcfg.n_kv_heads,
                hd,
                false,
                mode,
            )?;
            // 4. Causal GQA Attention: O(S) Ampere MMA SRAM-Tiled OR legacy cuBLAS Strided-Batched
            if resolved_attn == AttentionBackend::TiledSram {
                let scale = 1.0f32 / (hd as f32).sqrt();
                gpu.tiled_attn_fwd_mma_u16(
                    &mut slot.attn_out,
                    &mut slot.lse,
                    &slot.q,
                    &slot.k,
                    &slot.v,
                    None,
                    bsz,
                    seq_len,
                    mcfg.n_heads,
                    mcfg.n_kv_heads,
                    hd,
                    scale,
                    true,
                    mode,
                )?;
            } else {
                let ws = attn_ws.expect("cublas_strided requires attn_ws");
                Self::attention_fwd_tc_native_half(
                    gpu,
                    mcfg,
                    prec,
                    ws,
                    &mut slot.attn_out,
                    &mut slot.lse,
                    &slot.q,
                    &slot.k,
                    &slot.v,
                    bsz,
                    seq_len,
                )?;
            }
            // 5. Native half wo projection -> sub_out + FUSED residual_add + FFN RMSNorm!
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                sub_out.device_ptr(),
                slot.attn_out.device_ptr(),
                &layer.wo,
                n_tok,
                d,
                qd,
            )?;
            gpu.residual_add_rmsnorm_fwd_f32_half(
                &mut slot.h1,
                &mut slot.ffn_norm,
                &mut slot.rstd2,
                x_in,
                sub_out,
                &layer.ffn_norm.w_f32,
                n_tok,
                d,
                mcfg.rms_norm_eps,
                mode,
            )?;
            // 6. Native half Gate & Up projections + SwiGLU + Down projection + residual add
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                slot.gate.device_ptr(),
                slot.ffn_norm.device_ptr(),
                &layer.w_gate,
                n_tok,
                ff,
                d,
            )?;
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                slot.up.device_ptr(),
                slot.ffn_norm.device_ptr(),
                &layer.w_up,
                n_tok,
                ff,
                d,
            )?;
            // The optional output is needed immediately by the down projection.
            // In recompute mode d_gate is an otherwise idle, equally sized
            // scratch buffer. Only same-stream operations consume it.
            let swiglu_out = slot.swiglu_out.as_mut().unwrap_or(shared_swiglu);
            gpu.swiglu_fwd_train_u16(swiglu_out, &slot.gate, &slot.up, n_tok * ff, mode)?;
            Self::linear_fwd_native_half_raw(
                gpu,
                gdt,
                sub_out.device_ptr(),
                swiglu_out.device_ptr(),
                &layer.w_down,
                n_tok,
                d,
                ff,
            )?;
            gpu.add_f32_half_out_f32(x_out, &slot.h1, sub_out, n_tok * d, mode)?;
            return Ok(());
        }

        // ---- FP32 / cuBLAS-free fallback path ----

        // 1. Attn RMSNorm
        gpu.rmsnorm_fwd_train_f32(
            &mut slot.x_norm,
            &mut slot.rstd1,
            x_in,
            &layer.attn_norm.w_f32,
            n_tok,
            d,
            mcfg.rms_norm_eps,
        )?;
        // 2. Q, K, V projections (cast x_norm ONCE and share across all 3 projections!)
        Self::cast_if_half(gpu, prec, half_a, slot.x_norm.device_ptr(), n_tok * d)?;
        Self::linear_fwd_precast_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            slot.q.device_ptr(),
            slot.x_norm.device_ptr(),
            &layer.wq,
            n_tok,
            qd,
            d,
        )?;
        Self::linear_fwd_precast_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            slot.k.device_ptr(),
            slot.x_norm.device_ptr(),
            &layer.wk,
            n_tok,
            kvd,
            d,
        )?;
        Self::linear_fwd_precast_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            slot.v.device_ptr(),
            slot.x_norm.device_ptr(),
            &layer.wv,
            n_tok,
            kvd,
            d,
        )?;
        // 3. In-place RoPE on Q & K
        gpu.rope_batched_train_inplace_f32(
            &mut slot.q,
            d_cos,
            d_sin,
            bsz,
            seq_len,
            mcfg.n_heads,
            hd,
            false,
        )?;
        gpu.rope_batched_train_inplace_f32(
            &mut slot.k,
            d_cos,
            d_sin,
            bsz,
            seq_len,
            mcfg.n_kv_heads,
            hd,
            false,
        )?;
        // 4. Causal GQA Attention (SRAM-Tiled O(S) / cuBLAS Strided / Legacy FlashO1)
        if resolved_attn == AttentionBackend::TiledSram {
            let scale = 1.0f32 / (hd as f32).sqrt();
            gpu.tiled_attn_fwd_f32(
                &mut slot.attn_out,
                &mut slot.lse,
                &slot.q,
                &slot.k,
                &slot.v,
                None,
                bsz,
                seq_len,
                mcfg.n_heads,
                mcfg.n_kv_heads,
                hd,
                scale,
                true,
            )?;
        } else if let Some(ws) = attn_ws {
            Self::attention_fwd_tc(
                gpu,
                mcfg,
                prec,
                allow_tf32,
                ws,
                &mut slot.attn_out,
                &mut slot.lse,
                &slot.q,
                &slot.k,
                &slot.v,
                bsz,
                seq_len,
            )?;
        } else {
            gpu.flash_causal_gqa_fwd_f32(
                &mut slot.attn_out,
                &mut slot.lse,
                &slot.q,
                &slot.k,
                &slot.v,
                bsz,
                seq_len,
                mcfg.n_heads,
                mcfg.n_kv_heads,
                hd,
            )?;
        }
        // 5. Output projection + Residual -> slot.h1
        Self::linear_fwd_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            slot.h1.device_ptr(),
            slot.attn_out.device_ptr(),
            &layer.wo,
            n_tok,
            d,
            qd,
        )?;
        gpu.add_inplace_f32(&mut slot.h1, x_in, n_tok * d)?;

        // 6. FFN RMSNorm
        gpu.rmsnorm_fwd_train_f32(
            &mut slot.ffn_norm,
            &mut slot.rstd2,
            &slot.h1,
            &layer.ffn_norm.w_f32,
            n_tok,
            d,
            mcfg.rms_norm_eps,
        )?;
        // 7. Gate & Up projections (cast ffn_norm ONCE!) + SwiGLU + Down projection + Residual
        Self::cast_if_half(gpu, prec, half_a, slot.ffn_norm.device_ptr(), n_tok * d)?;
        Self::linear_fwd_precast_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            slot.gate.device_ptr(),
            slot.ffn_norm.device_ptr(),
            &layer.w_gate,
            n_tok,
            ff,
            d,
        )?;
        Self::linear_fwd_precast_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            slot.up.device_ptr(),
            slot.ffn_norm.device_ptr(),
            &layer.w_up,
            n_tok,
            ff,
            d,
        )?;
        let swiglu_out = slot.swiglu_out.as_mut().expect("FP32 saved SwiGLU output");
        gpu.swiglu_fwd_train_f32(swiglu_out, &slot.gate, &slot.up, n_tok * ff)?;
        Self::linear_fwd_raw(
            gpu,
            prec,
            allow_tf32,
            half_a,
            x_out.device_ptr(),
            swiglu_out.device_ptr(),
            &layer.w_down,
            n_tok,
            d,
            ff,
        )?;
        gpu.add_inplace_f32(x_out, &slot.h1, n_tok * d)?;
        Ok(())
    }

    /// Records the complete forward pass for shape `(bsz, seq_len)` reading strictly from
    /// static GPU buffer `scratch.d_input_ids` (100% CUDA Graph capture-safe!).
    #[allow(clippy::too_many_arguments)]
    fn record_forward_microbatch(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        native_half: bool,
        resolved_attn: AttentionBackend,
        allow_tf32: bool,
        tok_emb: &GpuParam,
        layers: &[GpuLayerParams],
        final_norm: &GpuParam,
        scratch: &mut TrainScratch,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        let n_tok = bsz * seq_len;
        let d = mcfg.d_model;
        let n_layers = mcfg.n_layers;
        let (half_mode, _) = Self::half_mode_and_gdt(prec);

        gpu.embedding_batched(
            &mut scratch.layer_x_in[0],
            &tok_emb.w_f32,
            DType::F32,
            &scratch.d_input_ids,
            n_tok,
            d,
        )?;

        for l in 0..n_layers {
            let (left, right) = scratch.layer_x_in.split_at_mut(l + 1);
            let x_in = &left[l];
            let x_out = &mut right[0];
            let slot = scratch.saved_slots[l]
                .as_mut()
                .or(scratch.recomp_slot.as_mut())
                .expect("activation slot");
            Self::forward_layer(
                gpu,
                mcfg,
                prec,
                native_half,
                resolved_attn,
                allow_tf32,
                &layers[l],
                x_in,
                x_out,
                slot,
                scratch.attn_ws.as_mut(),
                &mut scratch.sub_out,
                &scratch.half_a,
                &mut scratch.d_gate,
                &scratch.d_cos,
                &scratch.d_sin,
                bsz,
                seq_len,
            )?;
        }

        if native_half {
            gpu.rmsnorm_fwd_f32_to_half(
                &mut scratch.final_norm_out,
                &mut scratch.final_rstd,
                &scratch.layer_x_in[n_layers],
                &final_norm.w_f32,
                n_tok,
                d,
                mcfg.rms_norm_eps,
                half_mode,
            )?;
        } else {
            gpu.rmsnorm_fwd_train_f32(
                &mut scratch.final_norm_out,
                &mut scratch.final_rstd,
                &scratch.layer_x_in[n_layers],
                &final_norm.w_f32,
                n_tok,
                d,
                mcfg.rms_norm_eps,
            )?;
        }
        Ok(())
    }

    /// Records the complete chunked-CE + backward pass for shape `(bsz, seq_len)` reading strictly
    /// from static GPU buffers `d_input_ids`, `d_targets`, and `d_grad_mult`
    /// (100% CUDA Graph capture-safe even when supervised token count changes every step!).
    #[allow(clippy::too_many_arguments)]
    fn record_backward_microbatch(
        gpu: &CudaBackend,
        mcfg: &ModelConfig,
        prec: Precision,
        native_half: bool,
        resolved_attn: AttentionBackend,
        allow_tf32: bool,
        tok_emb: &mut GpuParam,
        layers: &mut [GpuLayerParams],
        final_norm: &mut GpuParam,
        lm_head: Option<&mut GpuParam>,
        scratch: &mut TrainScratch,
        bsz: usize,
        seq_len: usize,
    ) -> Result<(), DeviceError> {
        let n_tok = bsz * seq_len;
        let d = mcfg.d_model;
        let hd = mcfg.head_dim();
        let qd = mcfg.n_heads * hd;
        let kvd = mcfg.n_kv_heads * hd;
        let ff = mcfg.d_ff;
        let vocab = mcfg.vocab_size;
        let n_layers = mcfg.n_layers;
        let (half_mode, half_gdt) = Self::half_mode_and_gdt(prec);

        // ---- FUSED CHUNKED LINEAR CROSS-ENTROPY (GRAPH-INDIRECT grad_mult!) ----
        {
            let lm_w: &GpuParam = match lm_head.as_deref() {
                Some(lm) => lm,
                None => tok_emb,
            };
            let act_elem_bytes = if native_half { 2 } else { 4 };
            let mut start = 0usize;
            while start < n_tok {
                let c_len = scratch.ce_chunk_size.min(n_tok - start);
                let h_ptr =
                    scratch.final_norm_out.device_ptr() + (start * d * act_elem_bytes) as u64;
                let dh_ptr = scratch.d_x_sub.device_ptr() + (start * d * act_elem_bytes) as u64;
                let t_ptr = scratch.d_targets.device_ptr() + (start * 4) as u64;

                if native_half {
                    let wh = lm_w.w_half.as_ref().expect("lm half shadow").device_ptr();
                    gpu.gemm_row_major_raw(
                        GemmOp::NoTrans,
                        GemmOp::Trans,
                        c_len,
                        vocab,
                        d,
                        1.0,
                        h_ptr,
                        half_gdt,
                        wh,
                        half_gdt,
                        0.0,
                        scratch.chunk_logits.device_ptr(),
                        GemmDataType::F32,
                        false,
                    )?;
                    gpu.cross_entropy_fwd_bwd_indirect_raw(
                        scratch.d_loss_sum.device_ptr(),
                        scratch.chunk_logits.device_ptr(),
                        scratch.chunk_logits.device_ptr(),
                        t_ptr,
                        scratch.d_grad_mult.device_ptr(),
                        c_len,
                        vocab,
                        -100,
                    )?;
                    Self::cast_if_half(
                        gpu,
                        prec,
                        &scratch.half_a,
                        scratch.chunk_logits.device_ptr(),
                        c_len * vocab,
                    )?;
                    Self::linear_bwd_native_half_raw(
                        gpu,
                        half_gdt,
                        dh_ptr,
                        0.0,
                        lm_w,
                        scratch.half_a.device_ptr(),
                        h_ptr,
                        c_len,
                        vocab,
                        d,
                    )?;
                } else {
                    Self::linear_fwd_raw(
                        gpu,
                        prec,
                        allow_tf32,
                        &scratch.half_a,
                        scratch.chunk_logits.device_ptr(),
                        h_ptr,
                        lm_w,
                        c_len,
                        vocab,
                        d,
                    )?;
                    gpu.cross_entropy_fwd_bwd_indirect_raw(
                        scratch.d_loss_sum.device_ptr(),
                        scratch.chunk_logits.device_ptr(),
                        scratch.chunk_logits.device_ptr(),
                        t_ptr,
                        scratch.d_grad_mult.device_ptr(),
                        c_len,
                        vocab,
                        -100,
                    )?;
                    Self::linear_bwd_raw(
                        gpu,
                        prec,
                        allow_tf32,
                        &scratch.half_a,
                        &scratch.half_b,
                        dh_ptr,
                        0.0,
                        lm_w,
                        scratch.chunk_logits.device_ptr(),
                        h_ptr,
                        c_len,
                        vocab,
                        d,
                    )?;
                }
                start += c_len;
            }
        }

        // ---- BACKWARD FINAL RMSNORM ----
        if native_half {
            gpu.rmsnorm_bwd_half_add_dx_f32(
                &mut scratch.d_x,
                &mut final_norm.g_f32,
                &scratch.d_x_sub,
                &scratch.layer_x_in[n_layers],
                &final_norm.w_f32,
                &scratch.final_rstd,
                n_tok,
                d,
                half_mode,
                false,
            )?;
        } else {
            gpu.rmsnorm_bwd_f32(
                &mut scratch.d_x,
                &mut final_norm.g_f32,
                &scratch.d_x_sub,
                &scratch.layer_x_in[n_layers],
                &final_norm.w_f32,
                &scratch.final_rstd,
                n_tok,
                d,
            )?;
        }

        // ---- BACKWARD THROUGH TRANSFORMER BLOCKS (n_layers - 1 ..= 0) ----
        for l in (0..n_layers).rev() {
            let was_recomputed = scratch.saved_slots[l].is_none();
            if was_recomputed {
                let (left, right) = scratch.layer_x_in.split_at_mut(l + 1);
                let x_in = &left[l];
                let x_out = &mut right[0];
                let slot = scratch.recomp_slot.as_mut().expect("recomp slot");
                Self::forward_layer(
                    gpu,
                    mcfg,
                    prec,
                    native_half,
                    resolved_attn,
                    allow_tf32,
                    &layers[l],
                    x_in,
                    x_out,
                    slot,
                    scratch.attn_ws.as_mut(),
                    &mut scratch.sub_out,
                    &scratch.half_a,
                    &mut scratch.d_gate,
                    &scratch.d_cos,
                    &scratch.d_sin,
                    bsz,
                    seq_len,
                )?;
            }

            let slot = scratch.saved_slots[l]
                .as_ref()
                .or(scratch.recomp_slot.as_ref())
                .expect("slot");
            let layer = &mut layers[l];

            if native_half {
                // 1. Cast FP32 d_x -> half sub_out ONLY at top layer or if recompute overwrote sub_out!
                //    For non-checkpointed interior layers, the previous layer's fused attn_norm backward
                //    ALREADY left `sub_out = half(d_x)` ready in registers!
                if l == n_layers - 1 || was_recomputed {
                    Self::cast_if_half(
                        gpu,
                        prec,
                        &scratch.sub_out,
                        scratch.d_x.device_ptr(),
                        n_tok * d,
                    )?;
                }
                let swiglu_ptr = if let Some(stored) = &slot.swiglu_out {
                    stored.device_ptr()
                } else {
                    // A checkpointed layer's immediately preceding forward
                    // recomputation already wrote d_gate. Otherwise recreate
                    // exactly the same half activation from retained gate/up.
                    // w_down's input-gradient and weight-gradient GEMMs both
                    // finish on this stream before SwiGLU backward overwrites
                    // d_gate with its actual gradient.
                    if !was_recomputed {
                        gpu.swiglu_fwd_train_u16(
                            &mut scratch.d_gate,
                            &slot.gate,
                            &slot.up,
                            n_tok * ff,
                            half_mode,
                        )?;
                    }
                    scratch.d_gate.device_ptr()
                };
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_swiglu.device_ptr(),
                    0.0,
                    &layer.w_down,
                    scratch.sub_out.device_ptr(),
                    swiglu_ptr,
                    n_tok,
                    d,
                    ff,
                )?;
                gpu.swiglu_bwd_u16(
                    &mut scratch.d_gate,
                    &mut scratch.d_up,
                    &scratch.d_swiglu,
                    &slot.gate,
                    &slot.up,
                    n_tok * ff,
                    half_mode,
                )?;
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_x_sub.device_ptr(),
                    0.0,
                    &layer.w_gate,
                    scratch.d_gate.device_ptr(),
                    slot.ffn_norm.device_ptr(),
                    n_tok,
                    ff,
                    d,
                )?;
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_x_sub.device_ptr(),
                    1.0,
                    &layer.w_up,
                    scratch.d_up.device_ptr(),
                    slot.ffn_norm.device_ptr(),
                    n_tok,
                    ff,
                    d,
                )?;
                // 4. FUSED FFN RMSNorm bwd + d_x += dx + sub_out = half(d_x) in ONE pass!
                gpu.rmsnorm_bwd_half_add_dx_and_cast_f32(
                    &mut scratch.d_x,
                    &mut scratch.sub_out,
                    &mut layer.ffn_norm.g_f32,
                    &scratch.d_x_sub,
                    &slot.h1,
                    &layer.ffn_norm.w_f32,
                    &slot.rstd2,
                    n_tok,
                    d,
                    half_mode,
                )?;
                // 5. wo backward reads sub_out directly (ZERO separate cast launch!)
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_attn_out.device_ptr(),
                    0.0,
                    &layer.wo,
                    scratch.sub_out.device_ptr(),
                    slot.attn_out.device_ptr(),
                    n_tok,
                    d,
                    qd,
                )?;
                // 6. Attention backward (O(S) Ampere MMA SRAM-Tiled or cuBLAS Strided)
                if resolved_attn == AttentionBackend::TiledSram {
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let dq_f32 = scratch.tiled_dq_f32.as_mut().expect("tiled_dq_f32");
                    let dk_f32 = scratch.tiled_dk_f32.as_mut().expect("tiled_dk_f32");
                    let dv_f32 = scratch.tiled_dv_f32.as_mut().expect("tiled_dv_f32");
                    let stream = gpu.stream();
                    dq_f32.zero_async(stream)?;
                    dk_f32.zero_async(stream)?;
                    dv_f32.zero_async(stream)?;
                    gpu.attn_row_d_bshd_u16(
                        &mut scratch.d_vec,
                        &slot.attn_out,
                        &scratch.d_attn_out,
                        bsz,
                        seq_len,
                        mcfg.n_heads,
                        hd,
                        half_mode,
                    )?;
                    gpu.tiled_attn_bwd_mma_u16(
                        dq_f32,
                        dk_f32,
                        dv_f32,
                        &slot.q,
                        &slot.k,
                        &slot.v,
                        &scratch.d_attn_out,
                        &slot.lse,
                        &scratch.d_vec,
                        None,
                        bsz,
                        seq_len,
                        mcfg.n_heads,
                        mcfg.n_kv_heads,
                        hd,
                        scale,
                        true,
                        half_mode,
                    )?;
                    // FUSED 3-buffer cast (dQ, dK, dV) in 1 launch instead of 3!
                    gpu.cast_3buf_f32_to_half(
                        &mut scratch.d_q,
                        dq_f32,
                        n_tok * qd,
                        &mut scratch.d_k,
                        dk_f32,
                        n_tok * kvd,
                        &mut scratch.d_v,
                        dv_f32,
                        n_tok * kvd,
                        half_mode,
                    )?;
                } else {
                    let ws = scratch.attn_ws.as_mut().expect("attn_ws");
                    Self::attention_bwd_tc_native_half(
                        gpu,
                        mcfg,
                        prec,
                        ws,
                        &mut scratch.d_q,
                        &mut scratch.d_k,
                        &mut scratch.d_v,
                        &mut scratch.d_vec,
                        &slot.q,
                        &slot.k,
                        &slot.v,
                        &slot.attn_out,
                        &scratch.d_attn_out,
                        &slot.lse,
                        bsz,
                        seq_len,
                    )?;
                }
                gpu.rope_batched_train_inplace_u16(
                    &mut scratch.d_q,
                    &scratch.d_cos,
                    &scratch.d_sin,
                    bsz,
                    seq_len,
                    mcfg.n_heads,
                    hd,
                    true,
                    half_mode,
                )?;
                gpu.rope_batched_train_inplace_u16(
                    &mut scratch.d_k,
                    &scratch.d_cos,
                    &scratch.d_sin,
                    bsz,
                    seq_len,
                    mcfg.n_kv_heads,
                    hd,
                    true,
                    half_mode,
                )?;
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_x_sub.device_ptr(),
                    0.0,
                    &layer.wq,
                    scratch.d_q.device_ptr(),
                    slot.x_norm.device_ptr(),
                    n_tok,
                    qd,
                    d,
                )?;
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_x_sub.device_ptr(),
                    1.0,
                    &layer.wk,
                    scratch.d_k.device_ptr(),
                    slot.x_norm.device_ptr(),
                    n_tok,
                    kvd,
                    d,
                )?;
                Self::linear_bwd_native_half_raw(
                    gpu,
                    half_gdt,
                    scratch.d_x_sub.device_ptr(),
                    1.0,
                    &layer.wv,
                    scratch.d_v.device_ptr(),
                    slot.x_norm.device_ptr(),
                    n_tok,
                    kvd,
                    d,
                )?;
                // 9. FUSED Attn RMSNorm bwd: if next layer (l-1) is non-checkpointed, ALSO cast sub_out!
                if l > 0 && scratch.saved_slots[l - 1].is_some() {
                    gpu.rmsnorm_bwd_half_add_dx_and_cast_f32(
                        &mut scratch.d_x,
                        &mut scratch.sub_out,
                        &mut layer.attn_norm.g_f32,
                        &scratch.d_x_sub,
                        &scratch.layer_x_in[l],
                        &layer.attn_norm.w_f32,
                        &slot.rstd1,
                        n_tok,
                        d,
                        half_mode,
                    )?;
                } else {
                    gpu.rmsnorm_bwd_half_add_dx_f32(
                        &mut scratch.d_x,
                        &mut layer.attn_norm.g_f32,
                        &scratch.d_x_sub,
                        &scratch.layer_x_in[l],
                        &layer.attn_norm.w_f32,
                        &slot.rstd1,
                        n_tok,
                        d,
                        half_mode,
                        true,
                    )?;
                }
            } else {
                // --- FP32 / cuBLAS-free reference backward ---
                Self::linear_bwd_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_swiglu.device_ptr(),
                    0.0,
                    &layer.w_down,
                    scratch.d_x.device_ptr(),
                    slot.swiglu_out
                        .as_ref()
                        .expect("FP32 saved SwiGLU output")
                        .device_ptr(),
                    n_tok,
                    d,
                    ff,
                )?;
                gpu.swiglu_bwd_f32(
                    &mut scratch.d_gate,
                    &mut scratch.d_up,
                    &scratch.d_swiglu,
                    &slot.gate,
                    &slot.up,
                    n_tok * ff,
                )?;
                Self::cast_if_half(
                    gpu,
                    prec,
                    &scratch.half_b,
                    slot.ffn_norm.device_ptr(),
                    n_tok * d,
                )?;
                Self::linear_bwd_precast_x_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_x_sub.device_ptr(),
                    0.0,
                    &layer.w_gate,
                    scratch.d_gate.device_ptr(),
                    slot.ffn_norm.device_ptr(),
                    n_tok,
                    ff,
                    d,
                )?;
                Self::linear_bwd_precast_x_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_x_sub.device_ptr(),
                    1.0,
                    &layer.w_up,
                    scratch.d_up.device_ptr(),
                    slot.ffn_norm.device_ptr(),
                    n_tok,
                    ff,
                    d,
                )?;
                let tmp_dx = if ff >= d {
                    &mut scratch.d_swiglu
                } else {
                    &mut scratch.d_attn_out
                };
                gpu.rmsnorm_bwd_f32(
                    tmp_dx,
                    &mut layer.ffn_norm.g_f32,
                    &scratch.d_x_sub,
                    &slot.h1,
                    &layer.ffn_norm.w_f32,
                    &slot.rstd2,
                    n_tok,
                    d,
                )?;
                gpu.add_inplace_f32(&mut scratch.d_x, tmp_dx, n_tok * d)?;

                Self::linear_bwd_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_attn_out.device_ptr(),
                    0.0,
                    &layer.wo,
                    scratch.d_x.device_ptr(),
                    slot.attn_out.device_ptr(),
                    n_tok,
                    d,
                    qd,
                )?;
                if resolved_attn == AttentionBackend::TiledSram {
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let stream = gpu.stream();
                    scratch.d_q.zero_async(stream)?;
                    scratch.d_k.zero_async(stream)?;
                    scratch.d_v.zero_async(stream)?;
                    gpu.attn_row_d_bshd_f32(
                        &mut scratch.d_vec,
                        &slot.attn_out,
                        &scratch.d_attn_out,
                        bsz,
                        seq_len,
                        mcfg.n_heads,
                        hd,
                    )?;
                    gpu.tiled_attn_bwd_f32(
                        &mut scratch.d_q,
                        &mut scratch.d_k,
                        &mut scratch.d_v,
                        &slot.q,
                        &slot.k,
                        &slot.v,
                        &scratch.d_attn_out,
                        &slot.lse,
                        &scratch.d_vec,
                        None,
                        bsz,
                        seq_len,
                        mcfg.n_heads,
                        mcfg.n_kv_heads,
                        hd,
                        scale,
                        true,
                    )?;
                } else if let Some(ref mut ws) = scratch.attn_ws {
                    Self::attention_bwd_tc(
                        gpu,
                        mcfg,
                        prec,
                        allow_tf32,
                        ws,
                        &mut scratch.d_q,
                        &mut scratch.d_k,
                        &mut scratch.d_v,
                        &mut scratch.d_vec,
                        &slot.q,
                        &slot.k,
                        &slot.v,
                        &slot.attn_out,
                        &scratch.d_attn_out,
                        &slot.lse,
                        bsz,
                        seq_len,
                    )?;
                } else {
                    gpu.flash_causal_gqa_bwd_f32(
                        &mut scratch.d_q,
                        &mut scratch.d_k,
                        &mut scratch.d_v,
                        &mut scratch.d_vec,
                        &slot.q,
                        &slot.k,
                        &slot.v,
                        &slot.attn_out,
                        &scratch.d_attn_out,
                        &slot.lse,
                        bsz,
                        seq_len,
                        mcfg.n_heads,
                        mcfg.n_kv_heads,
                        hd,
                    )?;
                }
                gpu.rope_batched_train_inplace_f32(
                    &mut scratch.d_q,
                    &scratch.d_cos,
                    &scratch.d_sin,
                    bsz,
                    seq_len,
                    mcfg.n_heads,
                    hd,
                    true,
                )?;
                gpu.rope_batched_train_inplace_f32(
                    &mut scratch.d_k,
                    &scratch.d_cos,
                    &scratch.d_sin,
                    bsz,
                    seq_len,
                    mcfg.n_kv_heads,
                    hd,
                    true,
                )?;
                Self::cast_if_half(
                    gpu,
                    prec,
                    &scratch.half_b,
                    slot.x_norm.device_ptr(),
                    n_tok * d,
                )?;
                Self::linear_bwd_precast_x_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_x_sub.device_ptr(),
                    0.0,
                    &layer.wq,
                    scratch.d_q.device_ptr(),
                    slot.x_norm.device_ptr(),
                    n_tok,
                    qd,
                    d,
                )?;
                Self::linear_bwd_precast_x_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_x_sub.device_ptr(),
                    1.0,
                    &layer.wk,
                    scratch.d_k.device_ptr(),
                    slot.x_norm.device_ptr(),
                    n_tok,
                    kvd,
                    d,
                )?;
                Self::linear_bwd_precast_x_raw(
                    gpu,
                    prec,
                    allow_tf32,
                    &scratch.half_a,
                    &scratch.half_b,
                    scratch.d_x_sub.device_ptr(),
                    1.0,
                    &layer.wv,
                    scratch.d_v.device_ptr(),
                    slot.x_norm.device_ptr(),
                    n_tok,
                    kvd,
                    d,
                )?;
                let tmp_dx2 = if ff >= d {
                    &mut scratch.d_swiglu
                } else {
                    &mut scratch.d_attn_out
                };
                gpu.rmsnorm_bwd_f32(
                    tmp_dx2,
                    &mut layer.attn_norm.g_f32,
                    &scratch.d_x_sub,
                    &scratch.layer_x_in[l],
                    &layer.attn_norm.w_f32,
                    &slot.rstd1,
                    n_tok,
                    d,
                )?;
                gpu.add_inplace_f32(&mut scratch.d_x, tmp_dx2, n_tok * d)?;
            }
        }

        // ---- EMBEDDING BACKWARD SCATTER-ADD ----
        gpu.embedding_backward_f32(
            &mut tok_emb.g_f32,
            &scratch.d_x,
            &scratch.d_input_ids,
            n_tok,
            d,
        )?;
        Ok(())
    }

    /// Executes one full gradient-accumulated optimizer step on GPU over `microbatches`.
    /// Uses Pinned Host async DMA, cached Training CUDA Graphs (for fixed shapes),
    /// and 1-launch Multi-Tensor GradNorm & AdamW!
    pub fn train_step(
        &mut self,
        microbatches: &[TokenBatch],
        data_ms: f64,
    ) -> Result<StepReport, TrainError> {
        let t_wall = Instant::now();
        let lr = self.scheduler.lr_at(self.progress.scheduler_step);
        let loss_scale = self.scaler.scale();
        let prec = self.cfg.precision;
        let native_half = self.scratch.native_half;
        let allow_tf32 = self.cfg.allow_tf32 && prec == Precision::Fp32;

        let window = crate::accumulation::Window::inspect(
            microbatches,
            self.model_config.vocab_size,
            self.cfg.seq_len,
        )?;
        let (total_samples, total_all, total_non_pad, total_sup) = (
            window.samples,
            window.tokens,
            window.non_pad,
            window.supervised,
        );

        crate::trainer::validate_progress_headroom(
            &self.progress,
            window.non_pad,
            window.supervised,
        )?;
        if self.opt_step == u64::MAX {
            return Err(TrainError::Config("optimizer step exhausted".into()));
        }

        // Grow only the host/event ring before submitting GPU work. Construct
        // each complete slot first, so an allocation failure leaves a valid ring.
        let token_bytes = self.scratch.d_input_ids.byte_len();
        grow_staging_slots(&mut self.staging, microbatches.len(), || {
            StagedMicrobatch::new(&self.gpu, token_bytes)
        })?;

        // Zero loss accumulator asynchronously on compute stream (ZERO sync stall!)
        self.scratch.d_loss_sum.zero_async(self.gpu.stream())?;

        // Stage all microbatch inputs + per-microbatch grad_mult into page-locked host memory
        let t_h2d = Instant::now();
        let mut active_indices: Vec<usize> = Vec::with_capacity(microbatches.len());
        for (mi, mb) in microbatches.iter().enumerate() {
            if mb.supervised_tokens == 0 {
                continue;
            }
            let n_tok = mb.bsz * mb.seq_len;
            if n_tok > self.scratch.max_tokens {
                return Err(TrainError::Config(format!(
                    "batch tokens {n_tok} exceeds pre-allocated capacity {}",
                    self.scratch.max_tokens
                )));
            }
            let grad_mult =
                window.gradient_scale(loss_scale, mb.supervised_tokens, self.cfg.global_token_norm);
            self.staging[mi].ids.write_u32(&mb.input_ids)?;
            self.staging[mi].targets.write_i32(&mb.targets)?;
            self.staging[mi].grad_mult.write_f32_scalar(grad_mult)?;
            active_indices.push(mi);
        }
        let h2d_ms_acc = t_h2d.elapsed().as_secs_f64() * 1000.0;
        let valid_micros = active_indices.len();

        for &mi in &active_indices {
            let mb = &microbatches[mi];
            let n_tok = mb.bsz * mb.seq_len;
            let shape = (mb.bsz, mb.seq_len);

            // FIFO compute-stream DMA into the fixed input/target buffers; each
            // previous microbatch's graph/eager kernels complete before overwrite.
            let stream = self.gpu.stream();
            self.scratch.d_input_ids.copy_from_pinned_async(
                &self.staging[mi].ids,
                n_tok * 4,
                stream,
            )?;
            self.scratch.d_targets.copy_from_pinned_async(
                &self.staging[mi].targets,
                n_tok * 4,
                stream,
            )?;
            self.scratch.d_grad_mult.copy_from_pinned_async(
                &self.staging[mi].grad_mult,
                4,
                stream,
            )?;

            // Lazily capture Training CUDA Graphs (fwd + bwd) once after warmup step 0!
            if self.cfg.cuda_graphs && self.graph_warmup_done && self.cached_train_graphs.is_none()
            {
                self.graph_execution.capture_attempts =
                    self.graph_execution.capture_attempts.saturating_add(1);
                let gpu = &self.gpu;
                let mcfg = &self.model_config;
                let resolved_attn = self.resolved_attn;
                let tok_emb = &mut self.tok_emb;
                let layers = &mut self.layers;
                let final_norm = &mut self.final_norm;
                let lm_head = self.lm_head.as_mut();
                let scratch = &mut self.scratch;

                let fwd_cap = CudaGraph::capture(gpu.stream(), || {
                    Self::record_forward_microbatch(
                        gpu,
                        mcfg,
                        prec,
                        native_half,
                        resolved_attn,
                        allow_tf32,
                        tok_emb,
                        layers,
                        final_norm,
                        scratch,
                        mb.bsz,
                        mb.seq_len,
                    )
                })
                .and_then(|g| g.instantiate());

                let bwd_cap = if fwd_cap.is_ok() {
                    CudaGraph::capture(gpu.stream(), || {
                        Self::record_backward_microbatch(
                            gpu,
                            mcfg,
                            prec,
                            native_half,
                            resolved_attn,
                            allow_tf32,
                            tok_emb,
                            layers,
                            final_norm,
                            lm_head,
                            scratch,
                            mb.bsz,
                            mb.seq_len,
                        )
                    })
                    .and_then(|g| g.instantiate())
                } else {
                    Err(DeviceError::BackendFailure("fwd capture skipped".into()))
                };

                if let (Ok(fg), Ok(bg)) = (fwd_cap, bwd_cap) {
                    self.cached_train_graphs = Some((shape, fg, bg));
                    self.graph_execution.capture_successes =
                        self.graph_execution.capture_successes.saturating_add(1);
                } else {
                    self.graph_execution.capture_failures =
                        self.graph_execution.capture_failures.saturating_add(1);
                }
            }

            let stream = self.gpu.stream();
            self.staging[mi].fwd_start.record(stream)?;

            if let Some((cached_shape, ref fg, ref bg)) = self.cached_train_graphs
                && cached_shape == shape
            {
                // Single-submission CUDA Graph replay (bypasses WDDM per-kernel launch ceiling!)
                fg.launch(stream)?;
                self.staging[mi].fwd_end.record(stream)?;
                bg.launch(stream)?;
                self.staging[mi].bwd_end.record(stream)?;
                self.graph_execution.replayed_microbatches =
                    self.graph_execution.replayed_microbatches.saturating_add(1);
            } else {
                // Eager stream execution (warmup step 0, --no-cuda-graphs, or odd tail shape)
                Self::record_forward_microbatch(
                    &self.gpu,
                    &self.model_config,
                    prec,
                    native_half,
                    self.resolved_attn,
                    allow_tf32,
                    &self.tok_emb,
                    &self.layers,
                    &self.final_norm,
                    &mut self.scratch,
                    mb.bsz,
                    mb.seq_len,
                )?;
                self.staging[mi].fwd_end.record(self.gpu.stream())?;
                Self::record_backward_microbatch(
                    &self.gpu,
                    &self.model_config,
                    prec,
                    native_half,
                    self.resolved_attn,
                    allow_tf32,
                    &mut self.tok_emb,
                    &mut self.layers,
                    &mut self.final_norm,
                    self.lm_head.as_mut(),
                    &mut self.scratch,
                    mb.bsz,
                    mb.seq_len,
                )?;
                self.staging[mi].bwd_end.record(self.gpu.stream())?;
                self.graph_execution.eager_microbatches =
                    self.graph_execution.eager_microbatches.saturating_add(1);
            }
        }
        if valid_micros > 0 {
            self.graph_warmup_done = true;
        }

        // ---- OPTIMIZER STEP (1-Launch Multi-Tensor GradNorm + 1-Launch Multi-Tensor AdamW!) ----
        let inv_loss_scale = if self.scaler.is_enabled() {
            1.0 / loss_scale
        } else {
            1.0
        };
        self.scratch.d_grad_sq.zero_async(self.gpu.stream())?;
        self.ev_opt_start.record(self.gpu.stream())?;

        self.gpu.multi_tensor_grad_norm_sq_f32(
            &self.d_param_metas,
            &self.d_param_chunks,
            self.n_param_chunks,
            &mut self.scratch.d_grad_sq,
        )?;
        self.gpu.synchronize()?;

        let mut sq_host = [0.0f32];
        self.scratch.d_grad_sq.copy_to_host_f32(&mut sq_host)?;
        let raw_norm = sq_host[0].sqrt();
        let unscaled_norm = raw_norm * inv_loss_scale;
        let step_ok = self.scaler.check_finite_scalar(unscaled_norm);

        let cast_mode: u32 = match prec {
            Precision::Fp32 => 0,
            Precision::Bf16 => 1,
            Precision::Fp16 => 2,
        };

        let did_step = step_ok && valid_micros > 0;
        if did_step {
            let clip_coef = if self.cfg.grad_clip > 0.0 && unscaled_norm > self.cfg.grad_clip {
                self.cfg.grad_clip / (unscaled_norm + 1e-6)
            } else {
                1.0
            };
            let eff_grad_scale = inv_loss_scale * clip_coef;
            self.opt_step += 1;
            let bc1 = ns_optim::adam_bias_correction(self.cfg.beta1, self.opt_step);
            let bc2 = ns_optim::adam_bias_correction(self.cfg.beta2, self.opt_step);
            let decay_mult = (1.0 - lr * self.cfg.weight_decay) as f32;
            let b1 = self.cfg.beta1 as f32;
            let omb1 = (1.0 - self.cfg.beta1) as f32;
            let b2 = self.cfg.beta2 as f32;
            let omb2 = (1.0 - self.cfg.beta2) as f32;
            let step_size = (lr / bc1) as f32;
            let inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
            let eps32 = self.cfg.eps as f32;

            if let (Some(m8), Some(b8)) = (&self.d_param_metas8, &self.d_param_blocks8) {
                self.gpu.multi_tensor_adamw8_f32(
                    m8,
                    b8,
                    self.n_param_blocks8,
                    decay_mult,
                    b1,
                    omb1,
                    b2,
                    omb2,
                    step_size,
                    inv_sqrt_bc2,
                    eps32,
                    eff_grad_scale,
                    cast_mode,
                )?;
            } else {
                self.gpu.multi_tensor_adamw_f32(
                    &self.d_param_metas,
                    &self.d_param_chunks,
                    self.n_param_chunks,
                    decay_mult,
                    b1,
                    omb1,
                    b2,
                    omb2,
                    step_size,
                    inv_sqrt_bc2,
                    eps32,
                    eff_grad_scale,
                    cast_mode,
                )?;
            }
            self.scheduler.step();
        } else {
            // Overflow: skip update and zero all gradients in 1 single kernel launch!
            self.gpu.multi_tensor_zero_grad_f32(
                &self.d_param_metas,
                &self.d_param_chunks,
                self.n_param_chunks,
            )?;
        }
        // A window with no training signal is neither an AMP success nor an overflow.
        if valid_micros > 0 {
            self.scaler.update(step_ok);
        }

        self.ev_opt_end.record(self.gpu.stream())?;
        self.ev_opt_end.synchronize()?;
        let opt_ms = CudaEvent::elapsed_ms(&self.ev_opt_start, &self.ev_opt_end)? as f64;
        let mut fwd_ms_acc = 0.0f64;
        let mut bwd_ms_acc = 0.0f64;
        for &mi in &active_indices {
            fwd_ms_acc +=
                CudaEvent::elapsed_ms(&self.staging[mi].fwd_start, &self.staging[mi].fwd_end)?
                    as f64;
            bwd_ms_acc +=
                CudaEvent::elapsed_ms(&self.staging[mi].fwd_end, &self.staging[mi].bwd_end)? as f64;
        }

        let mut loss_sum_host = [0.0f32];
        self.scratch
            .d_loss_sum
            .copy_to_host_f32(&mut loss_sum_host)?;
        let mean_loss = if total_sup > 0 {
            f64::from(loss_sum_host[0]) / (total_sup as f64)
        } else {
            0.0
        };

        self.progress.attempted_steps += 1;
        if did_step {
            self.progress.global_step += 1;
            self.progress.successful_optimizer_steps += 1;
        } else {
            self.progress.skipped_steps += 1;
        }
        self.progress.scheduler_step = self.scheduler.current_step();
        self.progress.current_lr = lr;
        self.progress.tokens_seen += total_non_pad as u64;
        self.progress.supervised_tokens_seen += total_sup as u64;
        self.progress.last_train_loss = mean_loss;

        let (vram_alloc_mb, vram_peak_mb) = self.vram_stats_mb();
        let step_ms = t_wall.elapsed().as_secs_f64() * 1000.0;

        Ok(StepReport {
            epoch: self.progress.epoch,
            step: self.progress.global_step,
            attempted_step: self.progress.attempted_steps,
            skipped_steps_total: self.progress.skipped_steps,
            loss: mean_loss,
            val_loss: None,
            grad_norm: unscaled_norm,
            lr,
            loss_scale,
            skipped_overflow: !step_ok,
            samples: total_samples,
            all_tokens: total_all,
            non_pad_tokens: total_non_pad,
            supervised_tokens: total_sup,
            data_ms,
            h2d_ms: h2d_ms_acc,
            fwd_ms: fwd_ms_acc,
            bwd_ms: bwd_ms_acc,
            opt_ms,
            step_ms,
            vram_alloc_mb,
            vram_peak_mb,
        })
    }

    /// Total unique trainable parameters in O(1) without transferring VRAM to host.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.all_params().iter().map(|p| p.numel).sum()
    }

    #[must_use]
    pub const fn graph_execution_stats(&self) -> CudaGraphExecutionStats {
        self.graph_execution
    }

    /// Logical activation payload omitted by the opt-in policy, not the
    /// allocator peak or total process VRAM measurement.
    #[must_use]
    pub fn swiglu_output_saved_bytes(&self) -> usize {
        let omitted = self
            .scratch
            .saved_slots
            .iter()
            .flatten()
            .filter(|slot| slot.swiglu_out.is_none())
            .count()
            + usize::from(
                self.scratch
                    .recomp_slot
                    .as_ref()
                    .is_some_and(|slot| slot.swiglu_out.is_none()),
            );
        omitted * self.scratch.max_tokens * self.model_config.d_ff * 2
    }

    /// Evaluates validation loss directly on GPU with ZERO silent batch dropping (Spec §4.5):
    /// oversized batches (`bsz * seq_len > max_tokens`) are automatically split along the batch axis.
    pub fn evaluate_detailed(&mut self, batches: &[TokenBatch]) -> Result<EvalReport, TrainError> {
        crate::accumulation::Window::inspect(
            batches,
            self.model_config.vocab_size,
            self.cfg.seq_len,
        )?;
        let t0 = Instant::now();
        let d = self.model_config.d_model;
        let vocab = self.model_config.vocab_size;
        let n_layers = self.model_config.n_layers;
        let prec = self.cfg.precision;
        let native_half = self.scratch.native_half;
        let (half_mode, half_gdt) = Self::half_mode_and_gdt(prec);
        let allow_tf32 = self.cfg.allow_tf32 && prec == Precision::Fp32;
        let act_elem_bytes = if native_half { 2 } else { 4 };

        self.scratch.d_loss_sum.zero_sync()?;
        let mut processed_batches = 0usize;
        let mut split_sub_batches = 0usize;
        let mut skipped_zero_sup_batches = 0usize;
        let mut total_samples = 0usize;
        let mut all_tokens = 0usize;
        let mut non_pad_tokens = 0usize;
        let mut total_sup = 0usize;

        for mb in batches {
            if mb.supervised_tokens == 0 {
                skipped_zero_sup_batches += 1;
                continue;
            }
            if mb.seq_len == 0 || mb.seq_len > self.scratch.max_tokens {
                return Err(TrainError::Config(format!(
                    "validation batch seq_len {} exceeds pre-allocated GPU token capacity {} (increase --seq-len or --micro-batch)",
                    mb.seq_len, self.scratch.max_tokens
                )));
            }
            let max_sub_bsz = (self.scratch.max_tokens / mb.seq_len).max(1);
            if mb.bsz > max_sub_bsz {
                split_sub_batches += mb.bsz.div_ceil(max_sub_bsz);
            }

            let mut row0 = 0usize;
            while row0 < mb.bsz {
                let sub_bsz = max_sub_bsz.min(mb.bsz - row0);
                let n_tok = sub_bsz * mb.seq_len;
                let elem_start = row0 * mb.seq_len;
                let elem_end = elem_start + n_tok;
                let ids_slice = &mb.input_ids[elem_start..elem_end];
                let tgt_slice = &mb.targets[elem_start..elem_end];

                self.scratch
                    .d_input_ids
                    .copy_from_host_bytes(&bytemuck_u32(ids_slice))?;
                self.scratch
                    .d_targets
                    .copy_from_host_bytes(&bytemuck_i32(tgt_slice))?;

                self.gpu.embedding_batched(
                    &mut self.scratch.layer_x_in[0],
                    &self.tok_emb.w_f32,
                    DType::F32,
                    &self.scratch.d_input_ids,
                    n_tok,
                    d,
                )?;
                for l in 0..n_layers {
                    let (left, right) = self.scratch.layer_x_in.split_at_mut(l + 1);
                    let slot = self.scratch.saved_slots[l]
                        .as_mut()
                        .or(self.scratch.recomp_slot.as_mut())
                        .expect("slot");
                    Self::forward_layer(
                        &self.gpu,
                        &self.model_config,
                        prec,
                        native_half,
                        self.resolved_attn,
                        allow_tf32,
                        &self.layers[l],
                        &left[l],
                        &mut right[0],
                        slot,
                        self.scratch.attn_ws.as_mut(),
                        &mut self.scratch.sub_out,
                        &self.scratch.half_a,
                        &mut self.scratch.d_gate,
                        &self.scratch.d_cos,
                        &self.scratch.d_sin,
                        sub_bsz,
                        mb.seq_len,
                    )?;
                }
                if native_half {
                    self.gpu.rmsnorm_fwd_f32_to_half(
                        &mut self.scratch.final_norm_out,
                        &mut self.scratch.final_rstd,
                        &self.scratch.layer_x_in[n_layers],
                        &self.final_norm.w_f32,
                        n_tok,
                        d,
                        self.model_config.rms_norm_eps,
                        half_mode,
                    )?;
                } else {
                    self.gpu.rmsnorm_fwd_train_f32(
                        &mut self.scratch.final_norm_out,
                        &mut self.scratch.final_rstd,
                        &self.scratch.layer_x_in[n_layers],
                        &self.final_norm.w_f32,
                        n_tok,
                        d,
                        self.model_config.rms_norm_eps,
                    )?;
                }

                let lm_w = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
                let mut start = 0usize;
                while start < n_tok {
                    let c_len = self.scratch.ce_chunk_size.min(n_tok - start);
                    let h_ptr = self.scratch.final_norm_out.device_ptr()
                        + (start * d * act_elem_bytes) as u64;
                    let t_ptr = self.scratch.d_targets.device_ptr() + (start * 4) as u64;
                    if native_half {
                        let wh = lm_w.w_half.as_ref().expect("lm half shadow").device_ptr();
                        self.gpu.gemm_row_major_raw(
                            GemmOp::NoTrans,
                            GemmOp::Trans,
                            c_len,
                            vocab,
                            d,
                            1.0,
                            h_ptr,
                            half_gdt,
                            wh,
                            half_gdt,
                            0.0,
                            self.scratch.chunk_logits.device_ptr(),
                            GemmDataType::F32,
                            false,
                        )?;
                    } else {
                        Self::linear_fwd_raw(
                            &self.gpu,
                            prec,
                            allow_tf32,
                            &self.scratch.half_a,
                            self.scratch.chunk_logits.device_ptr(),
                            h_ptr,
                            lm_w,
                            c_len,
                            vocab,
                            d,
                        )?;
                    }
                    self.gpu.cross_entropy_fwd_bwd_raw(
                        self.scratch.d_loss_sum.device_ptr(),
                        self.scratch.chunk_logits.device_ptr(),
                        self.scratch.chunk_logits.device_ptr(),
                        t_ptr,
                        c_len,
                        vocab,
                        0.0,
                        -100,
                    )?;
                    start += c_len;
                }
                // Synchronize non-blocking compute stream before the next sub-batch overwrites
                // `d_input_ids` / `d_targets` via Legacy Stream 0 H2D DMA!
                self.gpu.synchronize()?;
                row0 += sub_bsz;
            }
            processed_batches += 1;
            total_samples += mb.bsz;
            all_tokens += mb.all_tokens;
            non_pad_tokens += mb.non_pad_tokens;
            total_sup += mb.supervised_tokens;
        }
        let mut ls = [0.0f32];
        self.scratch.d_loss_sum.copy_to_host_f32(&mut ls)?;
        let val_loss = if total_sup > 0 {
            f64::from(ls[0]) / (total_sup as f64)
        } else {
            f64::NAN
        };
        Ok(EvalReport {
            val_loss,
            perplexity: if val_loss.is_finite() {
                val_loss.min(20.0).exp()
            } else {
                f64::NAN
            },
            expected_batches: batches.len(),
            processed_batches,
            split_sub_batches,
            skipped_zero_sup_batches,
            total_samples,
            all_tokens,
            non_pad_tokens,
            supervised_tokens: total_sup,
            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Evaluates scalar validation loss directly on GPU.
    pub fn evaluate(&mut self, batches: &[TokenBatch]) -> Result<f64, TrainError> {
        Ok(self.evaluate_detailed(batches)?.val_loss)
    }

    fn all_params(&self) -> Vec<&GpuParam> {
        let mut v = Vec::with_capacity(2 + self.layers.len() * 9 + 1);
        v.push(&self.tok_emb);
        for l in &self.layers {
            v.push(&l.attn_norm);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.ffn_norm);
            v.push(&l.w_gate);
            v.push(&l.w_up);
            v.push(&l.w_down);
        }
        v.push(&self.final_norm);
        if let Some(ref lm) = self.lm_head {
            v.push(lm);
        }
        v
    }

    /// Downloads current FP32 master weights from GPU into a [`StateDict`].
    pub fn download_state_dict(&self) -> Result<StateDict, TrainError> {
        self.gpu.synchronize()?;
        let mut map = BTreeMap::new();
        for p in self.all_params() {
            let mut host = vec![0.0f32; p.numel];
            p.w_f32.copy_to_host_f32(&mut host)?;
            map.insert(p.name.clone(), (p.shape.clone(), host));
        }
        Ok(map)
    }

    /// Downloads current FP32 master weights + AdamW / AdamW8 moments into a complete [`TrainingCheckpoint`].
    pub fn snapshot_checkpoint(&self) -> Result<TrainingCheckpoint, TrainError> {
        self.gpu.synchronize()?;
        let mut model_state = BTreeMap::new();
        let mut opt_params = Vec::new();
        for p in self.all_params() {
            let mut w = vec![0.0f32; p.numel];
            let mut m = vec![0.0f32; p.numel];
            let mut v = vec![0.0f32; p.numel];
            p.w_f32.copy_to_host_f32(&mut w)?;
            if p.is_8bit {
                let mut mq_bytes = vec![0u8; p.numel];
                let mut sq_bytes = vec![0u8; p.numel];
                let n_blocks = p.numel.div_ceil(ADAMW8_GPU_BLOCK_SIZE).max(1);
                let mut ms = vec![0.0f32; n_blocks];
                let mut ss = vec![0.0f32; n_blocks];
                p.m_f32.copy_to_host_bytes(&mut mq_bytes)?;
                p.v_f32.copy_to_host_bytes(&mut sq_bytes)?;
                p.m_scales
                    .as_ref()
                    .expect("m_scales")
                    .copy_to_host_f32(&mut ms)?;
                p.s_scales
                    .as_ref()
                    .expect("s_scales")
                    .copy_to_host_f32(&mut ss)?;
                for i in 0..p.numel {
                    let b = i / ADAMW8_GPU_BLOCK_SIZE;
                    m[i] = f32::from(mq_bytes[i] as i8) * ms[b];
                    let sv = f32::from(sq_bytes[i]) * ss[b];
                    v[i] = sv * sv;
                }
            } else {
                p.m_f32.copy_to_host_f32(&mut m)?;
                p.v_f32.copy_to_host_f32(&mut v)?;
            }
            model_state.insert(p.name.clone(), (p.shape.clone(), w));
            opt_params.push(ParamOptimState {
                name: p.name.clone(),
                step: self.opt_step,
                exp_avg: m,
                exp_avg_sq: v,
            });
        }
        Ok(TrainingCheckpoint {
            config: self.model_config.clone(),
            progress: self.progress.clone(),
            grad_scaler: self.scaler.state(),
            model_state,
            optimizer_state: OptimizerStateDict {
                optimizer_type: if self.cfg.optimizer_8bit {
                    "adamw8".into()
                } else {
                    "adamw".into()
                },
                global_step: self.opt_step,
                lr: self.progress.current_lr,
                params: opt_params,
            },
        })
    }

    /// Pre-validates checkpoint compatibility before mutating any GPU weight or optimizer buffer (Spec §4.4).
    pub fn validate_checkpoint(
        &self,
        ckpt: &TrainingCheckpoint,
        mode: RestoreMode,
    ) -> Result<(), TrainError> {
        if mode == RestoreMode::Strict && ckpt.progress.resume_contract.is_some() {
            return Err(TrainError::Config(
                "exact CPU-resume checkpoints cannot claim strict CUDA resume; use weights-only"
                    .into(),
            ));
        }
        let mc = &self.model_config;
        let cc = &ckpt.config;
        if mc.architecture != cc.architecture
            || mc.vocab_size != cc.vocab_size
            || mc.d_model != cc.d_model
            || mc.n_layers != cc.n_layers
            || mc.n_heads != cc.n_heads
            || mc.n_kv_heads != cc.n_kv_heads
            || mc.d_ff != cc.d_ff
            || mc.tie_embeddings != cc.tie_embeddings
            || mc.head_dim_override != cc.head_dim_override
        {
            return Err(TrainError::Config(format!(
                "checkpoint model architecture mismatch: expected {:?} (V={} d={} L={} H={}/{} ff={}), got {:?} (V={} d={} L={} H={}/{} ff={})",
                mc.architecture,
                mc.vocab_size,
                mc.d_model,
                mc.n_layers,
                mc.n_heads,
                mc.n_kv_heads,
                mc.d_ff,
                cc.architecture,
                cc.vocab_size,
                cc.d_model,
                cc.n_layers,
                cc.n_heads,
                cc.n_kv_heads,
                cc.d_ff,
            )));
        }

        let params = self.all_params();
        for p in &params {
            let (shape, w) = ckpt.model_state.get(&p.name).ok_or_else(|| {
                TrainError::Config(format!(
                    "checkpoint missing required parameter '{}'",
                    p.name
                ))
            })?;
            if *shape != p.shape || w.len() != p.numel {
                return Err(TrainError::Config(format!(
                    "checkpoint parameter '{}' shape/size mismatch: expected {:?} ({}), got {:?} ({})",
                    p.name,
                    p.shape,
                    p.numel,
                    shape,
                    w.len()
                )));
            }
            if w.iter().any(|v| !v.is_finite()) {
                return Err(TrainError::Config(format!(
                    "checkpoint parameter '{}' contains non-finite value",
                    p.name
                )));
            }
        }

        if mode == RestoreMode::Strict {
            crate::trainer::validate_optimizer_identity(
                &ckpt.optimizer_state.optimizer_type,
                self.cfg.optimizer_8bit,
            )?;
            if self.cfg.dataset_fingerprint != 0
                && ckpt.progress.dataset_fingerprint != 0
                && self.cfg.dataset_fingerprint != ckpt.progress.dataset_fingerprint
            {
                return Err(TrainError::Config(format!(
                    "checkpoint dataset fingerprint mismatch: current=0x{:016X} checkpoint=0x{:016X}",
                    self.cfg.dataset_fingerprint, ckpt.progress.dataset_fingerprint
                )));
            }
            crate::trainer::validate_progress_headroom(&ckpt.progress, 0, 0)?;
            ckpt.grad_scaler
                .validate_for_precision(self.cfg.precision)
                .map_err(|why| {
                    TrainError::Config(format!("strict restore: invalid GradScaler state: {why}"))
                })?;
            ckpt.optimizer_state
                .validate_adam_resume(
                    params.iter().map(|p| (p.name.as_str(), p.numel)),
                    crate::trainer::has_lazy_initial_moments(ckpt),
                )
                .map_err(|why| {
                    TrainError::Config(format!("strict restore: invalid optimizer state: {why}"))
                })?;
            if ckpt
                .optimizer_state
                .params
                .iter()
                .any(|p| p.step != ckpt.optimizer_state.global_step)
            {
                return Err(TrainError::Config(
                    "strict CUDA restore: per-parameter step must match global optimizer step"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Restores full FP32 weights, half-precision shadows, AdamW moments, GradScaler, and cursor strictly.
    pub fn restore_checkpoint(&mut self, ckpt: &TrainingCheckpoint) -> Result<(), TrainError> {
        self.restore_checkpoint_with_mode(ckpt, RestoreMode::Strict)
    }

    /// Restores checkpoint using explicit [`RestoreMode`] (`Strict` or `WeightsOnly`).
    pub fn restore_checkpoint_with_mode(
        &mut self,
        ckpt: &TrainingCheckpoint,
        mode: RestoreMode,
    ) -> Result<(), TrainError> {
        self.validate_checkpoint(ckpt, mode)?;
        let opt_map: BTreeMap<&str, &ParamOptimState> = ckpt
            .optimizer_state
            .params
            .iter()
            .map(|ps| (ps.name.as_str(), ps))
            .collect();
        let prec = self.cfg.precision;
        let gpu = &self.gpu;
        let lazy_initial = crate::trainer::has_lazy_initial_moments(ckpt);
        let restore_p = |p: &mut GpuParam| -> Result<(), TrainError> {
            let (_, w) = ckpt.model_state.get(&p.name).ok_or_else(|| {
                TrainError::Config(format!("checkpoint missing parameter '{}'", p.name))
            })?;
            p.w_f32.copy_from_host_f32(w)?;
            p.sync_half_from_f32(gpu, prec)?;
            match mode {
                RestoreMode::Strict if !lazy_initial => {
                    let ps = opt_map.get(p.name.as_str()).ok_or_else(|| {
                        TrainError::Config(format!(
                            "strict restore missing optimizer state for '{}'",
                            p.name
                        ))
                    })?;
                    if p.is_8bit {
                        let n_blocks = p.numel.div_ceil(ADAMW8_GPU_BLOCK_SIZE).max(1);
                        let mut mq_bytes = vec![0u8; p.numel];
                        let mut sq_bytes = vec![0u8; p.numel];
                        let mut ms = vec![0.0f32; n_blocks];
                        let mut ss = vec![0.0f32; n_blocks];
                        for b in 0..n_blocks {
                            let s0 = b * ADAMW8_GPU_BLOCK_SIZE;
                            let s1 = (s0 + ADAMW8_GPU_BLOCK_SIZE).min(p.numel);
                            let mut max_m = 0.0f32;
                            let mut max_s = 0.0f32;
                            for i in s0..s1 {
                                max_m = max_m.max(ps.exp_avg[i].abs());
                                max_s = max_s.max(ps.exp_avg_sq[i].max(0.0).sqrt());
                            }
                            let m_sc = max_m / 127.0;
                            let s_sc = max_s / 255.0;
                            ms[b] = m_sc;
                            ss[b] = s_sc;
                            let inv_m = if m_sc > 0.0 { 1.0 / m_sc } else { 0.0 };
                            let inv_s = if s_sc > 0.0 { 1.0 / s_sc } else { 0.0 };
                            for i in s0..s1 {
                                let mq = (ps.exp_avg[i] * inv_m).round().clamp(-127.0, 127.0) as i8;
                                let sq = (ps.exp_avg_sq[i].max(0.0).sqrt() * inv_s)
                                    .round()
                                    .clamp(0.0, 255.0)
                                    as u8;
                                mq_bytes[i] = mq as u8;
                                sq_bytes[i] = sq;
                            }
                        }
                        p.m_f32.copy_from_host_bytes(&mq_bytes)?;
                        p.v_f32.copy_from_host_bytes(&sq_bytes)?;
                        p.m_scales
                            .as_mut()
                            .expect("m_scales")
                            .copy_from_host_f32(&ms)?;
                        p.s_scales
                            .as_mut()
                            .expect("s_scales")
                            .copy_from_host_f32(&ss)?;
                    } else {
                        p.m_f32.copy_from_host_f32(&ps.exp_avg)?;
                        p.v_f32.copy_from_host_f32(&ps.exp_avg_sq)?;
                    }
                }
                // GPU moments are eager. An empty initial CPU checkpoint must
                // zero them even when restoring into an already trained engine.
                RestoreMode::WeightsOnly | RestoreMode::Strict => {
                    p.m_f32.zero_sync()?;
                    p.v_f32.zero_sync()?;
                    if let Some(ref mut ms) = p.m_scales {
                        ms.zero_sync()?;
                    }
                    if let Some(ref mut ss) = p.s_scales {
                        ss.zero_sync()?;
                    }
                }
            }
            p.zero_grad_async(gpu)?;
            Ok(())
        };

        restore_p(&mut self.tok_emb)?;
        for l in &mut self.layers {
            restore_p(&mut l.attn_norm)?;
            restore_p(&mut l.wq)?;
            restore_p(&mut l.wk)?;
            restore_p(&mut l.wv)?;
            restore_p(&mut l.wo)?;
            restore_p(&mut l.ffn_norm)?;
            restore_p(&mut l.w_gate)?;
            restore_p(&mut l.w_up)?;
            restore_p(&mut l.w_down)?;
        }
        restore_p(&mut self.final_norm)?;
        if let Some(ref mut lm) = self.lm_head {
            restore_p(lm)?;
        }
        self.gpu.synchronize()?;
        match mode {
            RestoreMode::Strict => {
                self.opt_step = ckpt.optimizer_state.global_step;
                self.scaler.load_state(ckpt.grad_scaler);
                self.scheduler.set_step(ckpt.progress.scheduler_step);
                self.progress = ckpt.progress.clone();
            }
            RestoreMode::WeightsOnly => {
                self.opt_step = 0;
                self.scaler = GradScaler::new(self.cfg.precision.requires_loss_scaling());
                self.scheduler.set_step(0);
                self.progress = TrainingProgress {
                    rng_seed: self.cfg.seed,
                    dataset_fingerprint: self.cfg.dataset_fingerprint,
                    ..TrainingProgress::default()
                };
            }
        }
        Ok(())
    }

    /// Synchronizes current GPU FP32 master weights back into a CPU [`CausalLanguageModel`].
    pub fn sync_to_model(&self, model: &CausalLanguageModel) -> Result<(), TrainError> {
        let sd = self.download_state_dict()?;
        model.load_state_dict(&sd)?;
        Ok(())
    }
}

fn bytemuck_u32(slice: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn bytemuck_i32(slice: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[cfg(test)]
mod s2_staging_tests {
    use super::grow_staging_slots;
    use ns_core::DeviceError;

    #[test]
    fn complete_staging_slots_survive_allocation_failure_and_retry() {
        let mut slots = vec![0];
        let mut calls = 0;
        // First growth succeeds for a full slot, then the allocator fails.
        // Production StagedMicrobatch::new handles partially constructed slots
        // by RAII; grow_staging_slots publishes only successful results.
        let err = grow_staging_slots(&mut slots, 4, || {
            calls += 1;
            if calls == 2 {
                return Err(DeviceError::BackendFailure("injected slot failure".into()));
            }
            Ok(calls)
        });
        assert!(err.is_err());
        assert_eq!(calls, 2);
        assert_eq!(slots, [0, 1]);

        let mut next = 2;
        grow_staging_slots(&mut slots, 4, || {
            let item = next;
            next += 1;
            Ok(item)
        })
        .unwrap();
        assert_eq!(slots, [0, 1, 2, 3]);
        grow_staging_slots(&mut slots, 1, || panic!("existing ring must not shrink")).unwrap();
    }
}
