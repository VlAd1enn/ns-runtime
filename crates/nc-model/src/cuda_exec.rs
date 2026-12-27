//! Resident-VRAM CUDA GPU & Hybrid CPU/GPU Transformer execution (`v0.7.0`).
//!
//! Features:
//! - Permanent VRAM residency for offloaded weights (`0..gpu_layers`) and per-session KV-cache
//! - Full Batched Tensor-Core GPU Prefill (`cuBLAS` BF16/FP16/FP32 GEMM + batched PTX kernels + chunking)
//! - Static-address CUDA Graph capture & single-submission replay for single-token decode (bypasses WDDM launch ceiling!)
//! - Seamless layer-split Hybrid CPU/GPU offloading with exact numerical parity

use std::sync::Arc;

use nc_attention::KvCache;
use nc_core::{DType, DeviceError, ModelConfig, ModelError, RuntimeError};
use nc_cpu::WeightMatrixRef;
use nc_cuda::{
    CudaBackend, CudaBuffer, CudaExecutionPlan, CudaGraphExec, CudaMemoryStats, ExecutionMode,
    GemmDataType, GemmOp, checked_typed_kv_cache_bytes,
};
use nc_profiler::{OpKind, Profiler};
use nc_quant::{dequantize_row_to_f32, quantize_f16};

use crate::transformer::{DecodeScratch, TransformerModel};
use crate::weights::ModelWeights;

#[derive(Debug)]
struct GpuWeightMatrix {
    buf: CudaBuffer,
    dtype: DType,
}

#[derive(Debug)]
struct GpuLayerWeights {
    attn_norm: CudaBuffer,
    wq: GpuWeightMatrix,
    wk: GpuWeightMatrix,
    wv: GpuWeightMatrix,
    wo: GpuWeightMatrix,
    bq: Option<CudaBuffer>,
    bk: Option<CudaBuffer>,
    bv: Option<CudaBuffer>,
    q_norm: Option<CudaBuffer>,
    k_norm: Option<CudaBuffer>,
    ffn_norm: CudaBuffer,
    w_gate: GpuWeightMatrix,
    w_up: GpuWeightMatrix,
    w_down: GpuWeightMatrix,
}

fn upload_weight_matrix(
    gpu: &CudaBackend,
    w: WeightMatrixRef<'_>,
    rows: usize,
    cols: usize,
) -> Result<GpuWeightMatrix, DeviceError> {
    match w {
        WeightMatrixRef::F32(s) => Ok(GpuWeightMatrix {
            buf: gpu.allocator().upload_f32(s)?,
            dtype: DType::F32,
        }),
        WeightMatrixRef::F16(b) => Ok(GpuWeightMatrix {
            buf: gpu.allocator().upload_bytes(b)?,
            dtype: DType::F16,
        }),
        WeightMatrixRef::BF16(b) => Ok(GpuWeightMatrix {
            buf: gpu.allocator().upload_bytes(b)?,
            dtype: DType::BF16,
        }),
        WeightMatrixRef::Q8_0(b) => Ok(GpuWeightMatrix {
            buf: gpu.allocator().upload_bytes(b)?,
            dtype: DType::Q8_0,
        }),
        WeightMatrixRef::Q4_0(b) => Ok(GpuWeightMatrix {
            buf: gpu.allocator().upload_bytes(b)?,
            dtype: DType::Q4_0,
        }),
        WeightMatrixRef::Gguf { dtype, data } if CudaBackend::has_native_gemv_kernel(dtype) => {
            Ok(GpuWeightMatrix {
                buf: gpu.allocator().upload_bytes(data)?,
                dtype,
            })
        }
        WeightMatrixRef::Gguf { dtype, data } => {
            let row_bytes = (cols / dtype.block_size()) * dtype.block_bytes();
            let mut f32_row = vec![0.0f32; cols];
            let mut f16_bytes = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                dequantize_row_to_f32(
                    dtype,
                    &data[r * row_bytes..(r + 1) * row_bytes],
                    &mut f32_row,
                )
                .map_err(|e| DeviceError::BackendFailure(e.to_string()))?;
                f16_bytes.extend_from_slice(&quantize_f16(&f32_row));
            }
            Ok(GpuWeightMatrix {
                buf: gpu.allocator().upload_bytes(&f16_bytes)?,
                dtype: DType::F16,
            })
        }
    }
}

/// Shared, immutable Transformer weights resident in CUDA VRAM (`FullGpu` or `Hybrid`).
#[derive(Debug)]
pub struct GpuTransformerWeights {
    gpu: Arc<CudaBackend>,
    plan: CudaExecutionPlan,
    layers: Vec<GpuLayerWeights>,
    tok_emb: Option<GpuWeightMatrix>,
    lm_head: Option<GpuWeightMatrix>,
    final_norm: Option<CudaBuffer>,
    rope_cos: CudaBuffer,
    rope_sin: CudaBuffer,
    rope_max_seq: usize,
    rope_half_dim: usize,
    all_layers_dense_gemm: bool,
    weight_vram_bytes: u64,
}

impl GpuTransformerWeights {
    /// Uploads layers `0..plan.gpu_layers` (and optionally embeddings/LM head) into GPU VRAM once.
    pub fn upload(
        gpu: Arc<CudaBackend>,
        weights: &ModelWeights,
        plan: CudaExecutionPlan,
        max_ctx: usize,
    ) -> Result<Self, DeviceError> {
        let submission = gpu.lock_model_submission()?;
        let cfg = weights.config();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        let hd = cfg.head_dim();
        let half = hd / 2;

        let before_vram = gpu.memory_stats().allocated_bytes;

        let rope_len = max_ctx.min(cfg.max_seq_len);
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / (hd as f32)))
            .collect();
        let mut cos_host = vec![0.0f32; rope_len * half];
        let mut sin_host = vec![0.0f32; rope_len * half];
        for pos in 0..rope_len {
            let scaled = (pos as f32) / cfg.rope_scaling_factor;
            for i in 0..half {
                let ang = scaled * inv_freq[i];
                cos_host[pos * half + i] = ang.cos();
                sin_host[pos * half + i] = ang.sin();
            }
        }
        let rope_cos = gpu.allocator().upload_f32(&cos_host)?;
        let rope_sin = gpu.allocator().upload_f32(&sin_host)?;

        let mut layers = Vec::with_capacity(plan.gpu_layers);
        let mut all_layers_dense_gemm = plan.gpu_layers > 0;
        let is_dense = |dt: DType, has_cb: bool| match dt {
            DType::F32 => true,
            DType::F16 | DType::BF16 => has_cb,
            _ => false,
        };
        let has_cb = gpu.has_cublas();

        for l in 0..plan.gpu_layers {
            let lr = weights.layer(l);
            let wq = upload_weight_matrix(&gpu, lr.wq, qd, d)?;
            let wk = upload_weight_matrix(&gpu, lr.wk, kv, d)?;
            let wv = upload_weight_matrix(&gpu, lr.wv, kv, d)?;
            let wo = upload_weight_matrix(&gpu, lr.wo, d, qd)?;
            let w_gate = upload_weight_matrix(&gpu, lr.w_gate, ff, d)?;
            let w_up = upload_weight_matrix(&gpu, lr.w_up, ff, d)?;
            let w_down = upload_weight_matrix(&gpu, lr.w_down, d, ff)?;
            for dt in [
                wq.dtype,
                wk.dtype,
                wv.dtype,
                wo.dtype,
                w_gate.dtype,
                w_up.dtype,
                w_down.dtype,
            ] {
                if !is_dense(dt, has_cb) {
                    all_layers_dense_gemm = false;
                }
            }
            layers.push(GpuLayerWeights {
                attn_norm: gpu.allocator().upload_f32(lr.attn_norm)?,
                wq,
                wk,
                wv,
                wo,
                bq: match lr.bq {
                    Some(v) => Some(gpu.allocator().upload_f32(v)?),
                    None => None,
                },
                bk: match lr.bk {
                    Some(v) => Some(gpu.allocator().upload_f32(v)?),
                    None => None,
                },
                bv: match lr.bv {
                    Some(v) => Some(gpu.allocator().upload_f32(v)?),
                    None => None,
                },
                q_norm: match lr.q_norm {
                    Some(v) => Some(gpu.allocator().upload_f32(v)?),
                    None => None,
                },
                k_norm: match lr.k_norm {
                    Some(v) => Some(gpu.allocator().upload_f32(v)?),
                    None => None,
                },
                ffn_norm: gpu.allocator().upload_f32(lr.ffn_norm)?,
                w_gate,
                w_up,
                w_down,
            });
        }

        let (tok_emb, lm_head, final_norm) = if plan.offload_lm_head {
            let emb_ref = weights.tok_emb_matrix();
            let emb_gpu = upload_weight_matrix(&gpu, emb_ref, cfg.vocab_size, d)?;
            let lm_gpu = if cfg.tie_embeddings {
                None
            } else {
                Some(upload_weight_matrix(
                    &gpu,
                    weights.lm_head_matrix(),
                    cfg.vocab_size,
                    d,
                )?)
            };
            let fn_gpu = gpu.allocator().upload_f32(weights.final_norm())?;
            (Some(emb_gpu), lm_gpu, Some(fn_gpu))
        } else {
            (None, None, None)
        };

        let after_vram = gpu.memory_stats().allocated_bytes;
        drop(submission);
        Ok(Self {
            gpu,
            plan,
            layers,
            tok_emb,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            rope_max_seq: rope_len,
            rope_half_dim: half,
            all_layers_dense_gemm,
            weight_vram_bytes: after_vram.saturating_sub(before_vram),
        })
    }

    #[must_use]
    pub const fn gpu(&self) -> &Arc<CudaBackend> {
        &self.gpu
    }

    #[must_use]
    pub const fn plan(&self) -> &CudaExecutionPlan {
        &self.plan
    }

    #[must_use]
    pub const fn weight_vram_bytes(&self) -> u64 {
        self.weight_vram_bytes
    }

    #[must_use]
    pub fn memory_stats(&self) -> CudaMemoryStats {
        self.gpu.memory_stats()
    }

    /// Returns human-readable backend label (`"cuda-full"` or `"cuda-hybrid"`).
    #[must_use]
    pub const fn mode_label(&self) -> &'static str {
        match self.plan.mode {
            ExecutionMode::FullGpu => "cuda-full",
            ExecutionMode::Hybrid { .. } => "cuda-hybrid",
            ExecutionMode::CpuOnly => "cpu",
        }
    }
}

/// Reusable batched GPU prefill workspace (allocated once per session on first prefill, grown only if needed).
#[derive(Debug)]
struct GpuPrefillWorkspace {
    cap_tokens: usize,
    d_ids: CudaBuffer,
    d_x: CudaBuffer,
    d_xb: CudaBuffer,
    d_xb2: CudaBuffer,
    d_q: CudaBuffer,
    d_k: CudaBuffer,
    d_v: CudaBuffer,
    d_hb: CudaBuffer,
    d_hb2: CudaBuffer,
    /// Temporary 16-bit cast buffer for BF16/FP16 Tensor-Core GEMM inputs (`cap_tokens * max(d, qd, ff) * 2` bytes).
    d_cast16: CudaBuffer,
}

impl GpuPrefillWorkspace {
    fn allocate(
        gpu: &CudaBackend,
        cfg: &ModelConfig,
        cap_tokens: usize,
    ) -> Result<Self, DeviceError> {
        let alloc = gpu.allocator();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.d_ff;
        let max_in = d.max(qd).max(ff);
        Ok(Self {
            cap_tokens,
            d_ids: alloc.alloc_zeroed(cap_tokens * 4)?,
            d_x: alloc.alloc_zeroed(cap_tokens * d * 4)?,
            d_xb: alloc.alloc_zeroed(cap_tokens * d.max(qd) * 4)?,
            d_xb2: alloc.alloc_zeroed(cap_tokens * d * 4)?,
            d_q: alloc.alloc_zeroed(cap_tokens * qd * 4)?,
            d_k: alloc.alloc_zeroed(cap_tokens * kv_dim * 4)?,
            d_v: alloc.alloc_zeroed(cap_tokens * kv_dim * 4)?,
            d_hb: alloc.alloc_zeroed(cap_tokens * ff * 4)?,
            d_hb2: alloc.alloc_zeroed(cap_tokens * ff * 4)?,
            d_cast16: alloc.alloc_zeroed(cap_tokens * max_in * 2)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn batched_linear_gemm(
    gpu: &CudaBackend,
    y_out: &mut CudaBuffer,
    x_in: &CudaBuffer,
    w: &GpuWeightMatrix,
    cast16: &mut CudaBuffer,
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<(), DeviceError> {
    match w.dtype {
        DType::F32 => gpu.gemm_row_major_raw(
            GemmOp::NoTrans,
            GemmOp::Trans,
            seq_len,
            out_dim,
            in_dim,
            1.0,
            x_in.device_ptr(),
            GemmDataType::F32,
            w.buf.device_ptr(),
            GemmDataType::F32,
            0.0,
            y_out.device_ptr(),
            GemmDataType::F32,
            false,
        ),
        DType::BF16 => {
            gpu.cast_f32_to_bf16(cast16, x_in, seq_len * in_dim)?;
            gpu.gemm_row_major_raw(
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                out_dim,
                in_dim,
                1.0,
                cast16.device_ptr(),
                GemmDataType::BF16,
                w.buf.device_ptr(),
                GemmDataType::BF16,
                0.0,
                y_out.device_ptr(),
                GemmDataType::F32,
                false,
            )
        }
        DType::F16 => {
            gpu.cast_f32_to_f16(cast16, x_in, seq_len * in_dim)?;
            gpu.gemm_row_major_raw(
                GemmOp::NoTrans,
                GemmOp::Trans,
                seq_len,
                out_dim,
                in_dim,
                1.0,
                cast16.device_ptr(),
                GemmDataType::F16,
                w.buf.device_ptr(),
                GemmDataType::F16,
                0.0,
                y_out.device_ptr(),
                GemmDataType::F32,
                false,
            )
        }
        other => Err(DeviceError::BackendFailure(format!(
            "batched dense GEMM unsupported for {other}"
        ))),
    }
}

/// Per-session isolated GPU KV-cache + preallocated decode workspace + optional CUDA Graph cache!
#[derive(Debug)]
pub struct GpuSessionState {
    weights: Arc<GpuTransformerWeights>,
    k_caches: Vec<CudaBuffer>,
    v_caches: Vec<CudaBuffer>,
    kv_dtype: DType,
    max_seq_len: usize,
    // Preallocated activation scratch buffers in VRAM (stable addresses for CUDA Graph replay!)
    d_decode_meta: CudaBuffer,
    d_x: CudaBuffer,
    d_xb: CudaBuffer,
    d_xb2: CudaBuffer,
    d_q: CudaBuffer,
    d_k: CudaBuffer,
    d_v: CudaBuffer,
    d_hb: CudaBuffer,
    d_hb2: CudaBuffer,
    d_logits: Option<CudaBuffer>,
    // Captured single-token decode CUDA Graph (collapses ~290 kernel launches into 1 submission!)
    decode_graph: Option<CudaGraphExec>,
    decode_graph_includes_emb: bool,
    decode_graph_attempted: bool,
    cuda_graphs_enabled: bool,
    // Lazily allocated batched prefill scratchpad
    prefill_ws: Option<GpuPrefillWorkspace>,
    kv_vram_bytes: usize,
}

impl GpuSessionState {
    /// Allocates isolated GPU KV-cache (`F32`) and activation workspace for a single inference session.
    pub fn new(
        gpu_weights: Arc<GpuTransformerWeights>,
        cfg: &ModelConfig,
        max_seq_len: usize,
    ) -> Result<Self, DeviceError> {
        Self::new_with_kv_dtype(gpu_weights, cfg, max_seq_len, DType::F32)
    }

    /// Allocates isolated GPU KV-cache with explicit storage compression (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`)!
    pub fn new_with_kv_dtype(
        gpu_weights: Arc<GpuTransformerWeights>,
        cfg: &ModelConfig,
        max_seq_len: usize,
        kv_dtype: DType,
    ) -> Result<Self, DeviceError> {
        // The typed GQA PTX kernels have fixed head-vector and u32 stride bounds.
        // Refuse geometries they cannot represent before allocating the first cache.
        if cfg.n_heads == 0 {
            return Err(DeviceError::BackendFailure(
                "missing CUDA query heads".into(),
            ));
        }
        let kv_buf_bytes = checked_typed_kv_cache_bytes(
            kv_dtype,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim(),
            max_seq_len,
        )?;
        let gpu = gpu_weights.gpu();
        let submission = gpu.lock_model_submission()?;
        let alloc = gpu.allocator();
        let n_gpu = gpu_weights.layers.len();
        let kv_dim = cfg.kv_dim();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let ff = cfg.d_ff;

        let mut k_caches = Vec::with_capacity(n_gpu);
        let mut v_caches = Vec::with_capacity(n_gpu);
        for _ in 0..n_gpu {
            k_caches.push(alloc.alloc_zeroed(kv_buf_bytes)?);
            v_caches.push(alloc.alloc_zeroed(kv_buf_bytes)?);
        }

        let d_decode_meta = alloc.alloc_zeroed(16)?; // [token_id, pos, t_start, 0]
        let d_x = alloc.alloc_zeroed(d * 4)?;
        let d_xb = alloc.alloc_zeroed(d.max(qd) * 4)?;
        let d_xb2 = alloc.alloc_zeroed(d * 4)?;
        let d_q = alloc.alloc_zeroed(qd * 4)?;
        let d_k = alloc.alloc_zeroed(kv_dim * 4)?;
        let d_v = alloc.alloc_zeroed(kv_dim * 4)?;
        let d_hb = alloc.alloc_zeroed(ff * 4)?;
        let d_hb2 = alloc.alloc_zeroed(ff * 4)?;
        let d_logits = if gpu_weights.plan.offload_lm_head {
            Some(alloc.alloc_zeroed(cfg.vocab_size * 4)?)
        } else {
            None
        };

        let cuda_graphs_enabled = std::env::var("NC_DISABLE_CUDA_GRAPHS")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);

        drop(submission);
        Ok(Self {
            weights: gpu_weights,
            k_caches,
            v_caches,
            kv_dtype,
            max_seq_len,
            d_decode_meta,
            d_x,
            d_xb,
            d_xb2,
            d_q,
            d_k,
            d_v,
            d_hb,
            d_hb2,
            d_logits,
            decode_graph: None,
            decode_graph_includes_emb: false,
            decode_graph_attempted: false,
            cuda_graphs_enabled,
            prefill_ws: None,
            kv_vram_bytes: n_gpu * 2 * kv_buf_bytes,
        })
    }

    #[must_use]
    pub const fn kv_vram_bytes(&self) -> usize {
        self.kv_vram_bytes
    }

    #[must_use]
    pub const fn kv_dtype(&self) -> DType {
        self.kv_dtype
    }

    /// Returns whether CUDA Graph decode replay has been captured and is active on this session.
    #[must_use]
    pub const fn is_cuda_graph_active(&self) -> bool {
        self.decode_graph.is_some()
    }

    /// Captures the full single-token GPU decode step into a static [`CudaGraphExec`].
    fn ensure_decode_graph(&mut self, cfg: &ModelConfig) -> bool {
        if self.decode_graph.is_some() {
            return true;
        }
        if self.decode_graph_attempted || !self.cuda_graphs_enabled {
            return false;
        }
        self.decode_graph_attempted = true;

        let n_gpu_layers = self.weights.layers.len();
        if n_gpu_layers != cfg.n_layers || !self.weights.plan.offload_lm_head {
            return false;
        }
        let Some(ref fn_buf) = self.weights.final_norm else {
            return false;
        };
        let Some(lm_mat) = self
            .weights
            .lm_head
            .as_ref()
            .or(self.weights.tok_emb.as_ref())
        else {
            return false;
        };
        let Some(ref mut d_logits) = self.d_logits else {
            return false;
        };

        let gpu = self.weights.gpu();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim();
        let ff = cfg.d_ff;

        let gpu_emb_info = self
            .weights
            .tok_emb
            .as_ref()
            .filter(|e| matches!(e.dtype, DType::F32 | DType::F16 | DType::BF16));
        let includes_emb = gpu_emb_info.is_some();

        let captured = gpu.capture_graph(|| {
            if let Some(emb) = gpu_emb_info {
                gpu.embedding_indirect(&mut self.d_x, &emb.buf, emb.dtype, &self.d_decode_meta, d)?;
            }

            for l in 0..n_gpu_layers {
                let layer = &self.weights.layers[l];

                gpu.rmsnorm_f32(
                    &mut self.d_xb,
                    &self.d_x,
                    &layer.attn_norm,
                    d,
                    cfg.rms_norm_eps,
                )?;

                gpu.gemv_weight(
                    &mut self.d_q,
                    &layer.wq.buf,
                    layer.wq.dtype,
                    &self.d_xb,
                    qd,
                    d,
                )?;
                gpu.gemv_weight(
                    &mut self.d_k,
                    &layer.wk.buf,
                    layer.wk.dtype,
                    &self.d_xb,
                    kv_dim,
                    d,
                )?;
                gpu.gemv_weight(
                    &mut self.d_v,
                    &layer.wv.buf,
                    layer.wv.dtype,
                    &self.d_xb,
                    kv_dim,
                    d,
                )?;

                if let Some(ref bq) = layer.bq {
                    gpu.add_inplace_f32(&mut self.d_q, bq, qd)?;
                }
                if let Some(ref bk) = layer.bk {
                    gpu.add_inplace_f32(&mut self.d_k, bk, kv_dim)?;
                }
                if let Some(ref bv) = layer.bv {
                    gpu.add_inplace_f32(&mut self.d_v, bv, kv_dim)?;
                }
                if let Some(ref qn) = layer.q_norm {
                    gpu.qk_rmsnorm_inplace_f32(
                        &mut self.d_q,
                        qn,
                        cfg.n_heads,
                        hd,
                        cfg.rms_norm_eps,
                    )?;
                }
                if let Some(ref kn) = layer.k_norm {
                    gpu.qk_rmsnorm_inplace_f32(
                        &mut self.d_k,
                        kn,
                        cfg.n_kv_heads,
                        hd,
                        cfg.rms_norm_eps,
                    )?;
                }

                gpu.apply_rope_indirect_inplace(
                    &mut self.d_q,
                    &self.weights.rope_cos,
                    &self.weights.rope_sin,
                    &self.d_decode_meta,
                    cfg.n_heads,
                    hd,
                    cfg.rope_style,
                )?;
                gpu.apply_rope_indirect_inplace(
                    &mut self.d_k,
                    &self.weights.rope_cos,
                    &self.weights.rope_sin,
                    &self.d_decode_meta,
                    cfg.n_kv_heads,
                    hd,
                    cfg.rope_style,
                )?;

                gpu.kv_write_indirect_typed(
                    &mut self.k_caches[l],
                    &mut self.v_caches[l],
                    &self.d_k,
                    &self.d_v,
                    &self.d_decode_meta,
                    cfg.n_kv_heads,
                    hd,
                    self.kv_dtype,
                )?;

                gpu.gqa_decode_attention_warp_typed(
                    &mut self.d_xb,
                    &self.d_q,
                    &self.k_caches[l],
                    &self.v_caches[l],
                    &self.d_decode_meta,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    self.kv_dtype,
                )?;

                gpu.gemv_weight(
                    &mut self.d_xb2,
                    &layer.wo.buf,
                    layer.wo.dtype,
                    &self.d_xb,
                    d,
                    qd,
                )?;
                gpu.add_inplace_f32(&mut self.d_x, &self.d_xb2, d)?;

                gpu.rmsnorm_f32(
                    &mut self.d_xb,
                    &self.d_x,
                    &layer.ffn_norm,
                    d,
                    cfg.rms_norm_eps,
                )?;
                gpu.gemv_weight(
                    &mut self.d_hb,
                    &layer.w_gate.buf,
                    layer.w_gate.dtype,
                    &self.d_xb,
                    ff,
                    d,
                )?;
                gpu.gemv_weight(
                    &mut self.d_hb2,
                    &layer.w_up.buf,
                    layer.w_up.dtype,
                    &self.d_xb,
                    ff,
                    d,
                )?;
                gpu.silu_mul_inplace_f32(&mut self.d_hb, &self.d_hb2, ff)?;
                gpu.gemv_weight(
                    &mut self.d_xb2,
                    &layer.w_down.buf,
                    layer.w_down.dtype,
                    &self.d_hb,
                    d,
                    ff,
                )?;
                gpu.add_inplace_f32(&mut self.d_x, &self.d_xb2, d)?;
            }

            gpu.rmsnorm_f32(&mut self.d_xb, &self.d_x, fn_buf, d, cfg.rms_norm_eps)?;
            gpu.gemv_weight(
                d_logits,
                &lm_mat.buf,
                lm_mat.dtype,
                &self.d_xb,
                cfg.vocab_size,
                d,
            )?;
            Ok(())
        });

        match captured {
            Ok(exec) => {
                self.decode_graph = Some(exec);
                self.decode_graph_includes_emb = includes_emb;
                true
            }
            Err(_) => false,
        }
    }

    /// Runs a single token forward pass on Full GPU (via CUDA Graph replay!) or Hybrid CPU/GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token(
        &mut self,
        cpu_model: &TransformerModel,
        token_id: u32,
        pos: usize,
        cpu_kv_cache: &mut KvCache,
        scratch: &mut DecodeScratch,
        profiler: &mut Profiler,
        compute_logits: bool,
    ) -> Result<(), RuntimeError> {
        let gpu = Arc::clone(self.weights.gpu());
        let _submission = gpu.lock_model_submission()?;
        self.forward_token_locked(
            cpu_model,
            token_id,
            pos,
            cpu_kv_cache,
            scratch,
            profiler,
            compute_logits,
        )
    }

    /// Caller holds this backend's shared-stream reservation.
    #[allow(clippy::too_many_arguments)]
    fn forward_token_locked(
        &mut self,
        cpu_model: &TransformerModel,
        token_id: u32,
        pos: usize,
        cpu_kv_cache: &mut KvCache,
        scratch: &mut DecodeScratch,
        profiler: &mut Profiler,
        compute_logits: bool,
    ) -> Result<(), RuntimeError> {
        let cfg = cpu_model.config();
        if pos >= self.max_seq_len || pos >= self.weights.rope_max_seq {
            return Err(ModelError::ContextLengthExceeded {
                pos,
                max_seq_len: self.max_seq_len.min(self.weights.rope_max_seq),
            }
            .into());
        }

        let t_start = cfg
            .sliding_window
            .map_or(0, |w| (pos + 1).saturating_sub(w));

        // Fast path: Full GPU single-token decode via captured CUDA Graph (1 driver launch instead of ~290!)
        if compute_logits && self.ensure_decode_graph(cfg) {
            let gpu = self.weights.gpu();
            if !self.decode_graph_includes_emb {
                cpu_model
                    .weights()
                    .lookup_embedding(token_id, &mut scratch.x)?;
                // Order Stream-0 H2D strictly after any prior non-blocking stream work on `d_x`!
                gpu.synchronize()?;
                self.d_x.copy_from_host_f32(&scratch.x)?;
            }
            let meta = [token_id, pos as u32, t_start as u32, 0u32];
            self.d_decode_meta
                .copy_from_host_u32_async(&meta, gpu.stream())?;
            if let Some(ref graph_exec) = self.decode_graph {
                graph_exec.launch(gpu.stream())?;
            }
            gpu.synchronize()?;
            if let Some(ref d_logits) = self.d_logits {
                d_logits.copy_to_host_f32(&mut scratch.logits)?;
            }
            cpu_kv_cache.set_seq_len(pos + 1)?;
            return Ok(());
        }

        let gpu = self.weights.gpu();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim();
        let ff = cfg.d_ff;

        let t_emb = profiler.start();
        let mut did_gpu_emb = false;
        if let Some(ref emb) = self.weights.tok_emb
            && matches!(emb.dtype, DType::F32 | DType::F16 | DType::BF16)
        {
            gpu.embedding_lookup(&mut self.d_x, &emb.buf, emb.dtype, token_id, d)?;
            did_gpu_emb = true;
        }
        if !did_gpu_emb {
            cpu_model
                .weights()
                .lookup_embedding(token_id, &mut scratch.x)?;
            // Order Stream-0 H2D strictly after any prior non-blocking stream work on `d_x`!
            gpu.synchronize()?;
            self.d_x.copy_from_host_f32(&scratch.x)?;
        }
        profiler.stop(t_emb, OpKind::Embedding, None, (d * 4) as u64);

        let rope_byte_off = (pos * self.weights.rope_half_dim * 4) as u64;
        let cos_ptr = self.weights.rope_cos.device_ptr() + rope_byte_off;
        let sin_ptr = self.weights.rope_sin.device_ptr() + rope_byte_off;

        let n_gpu_layers = self.weights.layers.len();
        for l in 0..n_gpu_layers {
            let layer = &self.weights.layers[l];

            gpu.rmsnorm_f32(
                &mut self.d_xb,
                &self.d_x,
                &layer.attn_norm,
                d,
                cfg.rms_norm_eps,
            )?;

            gpu.gemv_weight(
                &mut self.d_q,
                &layer.wq.buf,
                layer.wq.dtype,
                &self.d_xb,
                qd,
                d,
            )?;
            gpu.gemv_weight(
                &mut self.d_k,
                &layer.wk.buf,
                layer.wk.dtype,
                &self.d_xb,
                kv_dim,
                d,
            )?;
            gpu.gemv_weight(
                &mut self.d_v,
                &layer.wv.buf,
                layer.wv.dtype,
                &self.d_xb,
                kv_dim,
                d,
            )?;

            if let Some(ref bq) = layer.bq {
                gpu.add_inplace_f32(&mut self.d_q, bq, qd)?;
            }
            if let Some(ref bk) = layer.bk {
                gpu.add_inplace_f32(&mut self.d_k, bk, kv_dim)?;
            }
            if let Some(ref bv) = layer.bv {
                gpu.add_inplace_f32(&mut self.d_v, bv, kv_dim)?;
            }

            if let Some(ref qn) = layer.q_norm {
                gpu.qk_rmsnorm_inplace_f32(&mut self.d_q, qn, cfg.n_heads, hd, cfg.rms_norm_eps)?;
            }
            if let Some(ref kn) = layer.k_norm {
                gpu.qk_rmsnorm_inplace_f32(
                    &mut self.d_k,
                    kn,
                    cfg.n_kv_heads,
                    hd,
                    cfg.rms_norm_eps,
                )?;
            }

            gpu.apply_rope_inplace(
                &mut self.d_q,
                cos_ptr,
                sin_ptr,
                cfg.n_heads,
                hd,
                cfg.rope_style,
            )?;
            gpu.apply_rope_inplace(
                &mut self.d_k,
                cos_ptr,
                sin_ptr,
                cfg.n_kv_heads,
                hd,
                cfg.rope_style,
            )?;

            gpu.kv_write_batch_typed(
                &mut self.k_caches[l],
                &mut self.v_caches[l],
                &self.d_k,
                &self.d_v,
                pos,
                1,
                cfg.n_kv_heads,
                hd,
                self.kv_dtype,
            )?;

            let win_opt = if t_start > 0 {
                Some(pos + 1 - t_start)
            } else {
                cfg.sliding_window
            };
            gpu.prefill_gqa_attention_typed(
                &mut self.d_xb,
                &self.d_q,
                &self.k_caches[l],
                &self.v_caches[l],
                pos,
                1,
                win_opt,
                cfg.n_heads,
                cfg.n_kv_heads,
                hd,
                self.kv_dtype,
            )?;

            gpu.gemv_weight(
                &mut self.d_xb2,
                &layer.wo.buf,
                layer.wo.dtype,
                &self.d_xb,
                d,
                qd,
            )?;
            gpu.add_inplace_f32(&mut self.d_x, &self.d_xb2, d)?;

            gpu.rmsnorm_f32(
                &mut self.d_xb,
                &self.d_x,
                &layer.ffn_norm,
                d,
                cfg.rms_norm_eps,
            )?;

            gpu.gemv_weight(
                &mut self.d_hb,
                &layer.w_gate.buf,
                layer.w_gate.dtype,
                &self.d_xb,
                ff,
                d,
            )?;
            gpu.gemv_weight(
                &mut self.d_hb2,
                &layer.w_up.buf,
                layer.w_up.dtype,
                &self.d_xb,
                ff,
                d,
            )?;
            gpu.silu_mul_inplace_f32(&mut self.d_hb, &self.d_hb2, ff)?;

            gpu.gemv_weight(
                &mut self.d_xb2,
                &layer.w_down.buf,
                layer.w_down.dtype,
                &self.d_hb,
                d,
                ff,
            )?;
            gpu.add_inplace_f32(&mut self.d_x, &self.d_xb2, d)?;
        }

        if n_gpu_layers == cfg.n_layers && self.weights.plan.offload_lm_head {
            if compute_logits {
                let fn_buf =
                    self.weights.final_norm.as_ref().ok_or_else(|| {
                        DeviceError::BackendFailure("missing GPU final_norm".into())
                    })?;
                let lm_mat = self
                    .weights
                    .lm_head
                    .as_ref()
                    .or(self.weights.tok_emb.as_ref())
                    .ok_or_else(|| DeviceError::BackendFailure("missing GPU lm_head".into()))?;
                let d_logits = self
                    .d_logits
                    .as_mut()
                    .ok_or_else(|| DeviceError::BackendFailure("missing GPU logits buf".into()))?;

                gpu.rmsnorm_f32(&mut self.d_xb, &self.d_x, fn_buf, d, cfg.rms_norm_eps)?;
                gpu.gemv_weight(
                    d_logits,
                    &lm_mat.buf,
                    lm_mat.dtype,
                    &self.d_xb,
                    cfg.vocab_size,
                    d,
                )?;
                gpu.synchronize()?;
                d_logits.copy_to_host_f32(&mut scratch.logits)?;
            }
            cpu_kv_cache.set_seq_len(pos + 1)?;
            Ok(())
        } else {
            gpu.synchronize()?;
            self.d_x.copy_to_host_f32(&mut scratch.x)?;
            cpu_model.forward_remaining_layers_cpu(
                n_gpu_layers,
                pos,
                cpu_kv_cache,
                scratch,
                profiler,
                compute_logits,
            )
        }
    }

    /// Prefills a sequence of prompt tokens on Full GPU using chunked Tensor-Core batched GEMM
    /// when dense weights (`F32`/`F16`/`BF16`) are resident, or sequential GEMV fallback otherwise.
    pub fn prefill_tokens(
        &mut self,
        cpu_model: &TransformerModel,
        token_ids: &[u32],
        start_pos: usize,
        cpu_kv_cache: &mut KvCache,
        scratch: &mut DecodeScratch,
        profiler: &mut Profiler,
    ) -> Result<(), RuntimeError> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let submission_gpu = Arc::clone(self.weights.gpu());
        let _submission = submission_gpu.lock_model_submission()?;
        let cfg = cpu_model.config();
        let end_pos = start_pos + token_ids.len();
        if end_pos > self.max_seq_len || end_pos > self.weights.rope_max_seq {
            return Err(ModelError::ContextLengthExceeded {
                pos: end_pos - 1,
                max_seq_len: self.max_seq_len.min(self.weights.rope_max_seq),
            }
            .into());
        }

        let can_batched_gpu = token_ids.len() >= 2
            && self.weights.layers.len() == cfg.n_layers
            && self.weights.plan.offload_lm_head
            && self.weights.all_layers_dense_gemm;

        if !can_batched_gpu {
            let last_idx = token_ids.len() - 1;
            for (i, &tid) in token_ids.iter().enumerate() {
                self.forward_token_locked(
                    cpu_model,
                    tid,
                    start_pos + i,
                    cpu_kv_cache,
                    scratch,
                    profiler,
                    i == last_idx,
                )?;
            }
            return Ok(());
        }

        // Chunked Batched Tensor-Core GPU Prefill (bounds VRAM workspace while hitting cuBLAS Tensor Cores!)
        const MAX_CHUNK: usize = 256;
        let gpu = self.weights.gpu();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim();
        let ff = cfg.d_ff;

        let need_cap = token_ids.len().min(MAX_CHUNK);
        let realloc = self
            .prefill_ws
            .as_ref()
            .is_none_or(|ws| ws.cap_tokens < need_cap);
        if realloc {
            self.prefill_ws = Some(GpuPrefillWorkspace::allocate(gpu, cfg, need_cap)?);
        }

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let chunk = &token_ids[offset..token_ids.len().min(offset + MAX_CHUNK)];
            let s = chunk.len();
            let cur_start = start_pos + offset;
            let is_last_chunk = offset + s == token_ids.len();

            let ws = self.prefill_ws.as_mut().expect("prefill_ws allocated");

            // 0. Batched Embedding (order Stream-0 H2D after previous chunk on non-blocking stream)
            if offset > 0 {
                gpu.synchronize()?;
            }
            let mut did_gpu_emb = false;
            if let Some(ref emb) = self.weights.tok_emb
                && matches!(emb.dtype, DType::F32 | DType::F16 | DType::BF16)
            {
                ws.d_ids.copy_from_host_u32(chunk)?;
                gpu.embedding_batched(&mut ws.d_x, &emb.buf, emb.dtype, &ws.d_ids, s, d)?;
                did_gpu_emb = true;
            }
            if !did_gpu_emb {
                let mut host_emb = vec![0.0f32; s * d];
                for (t, &tid) in chunk.iter().enumerate() {
                    cpu_model
                        .weights()
                        .lookup_embedding(tid, &mut host_emb[t * d..(t + 1) * d])?;
                }
                ws.d_x.copy_from_host_f32(&host_emb)?;
            }

            // 1. All Transformer layers via Batched cuBLAS Tensor-Core GEMM + Batched PTX Kernels
            for l in 0..self.weights.layers.len() {
                let layer = &self.weights.layers[l];

                gpu.rmsnorm_batched_f32(
                    &mut ws.d_xb,
                    &ws.d_x,
                    &layer.attn_norm,
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;

                batched_linear_gemm(
                    gpu,
                    &mut ws.d_q,
                    &ws.d_xb,
                    &layer.wq,
                    &mut ws.d_cast16,
                    s,
                    qd,
                    d,
                )?;
                batched_linear_gemm(
                    gpu,
                    &mut ws.d_k,
                    &ws.d_xb,
                    &layer.wk,
                    &mut ws.d_cast16,
                    s,
                    kv_dim,
                    d,
                )?;
                batched_linear_gemm(
                    gpu,
                    &mut ws.d_v,
                    &ws.d_xb,
                    &layer.wv,
                    &mut ws.d_cast16,
                    s,
                    kv_dim,
                    d,
                )?;

                if let Some(ref bq) = layer.bq {
                    gpu.add_bias_batched_f32(&mut ws.d_q, bq, s, qd)?;
                }
                if let Some(ref bk) = layer.bk {
                    gpu.add_bias_batched_f32(&mut ws.d_k, bk, s, kv_dim)?;
                }
                if let Some(ref bv) = layer.bv {
                    gpu.add_bias_batched_f32(&mut ws.d_v, bv, s, kv_dim)?;
                }

                if let Some(ref qn) = layer.q_norm {
                    gpu.qk_rmsnorm_batched_inplace_f32(
                        &mut ws.d_q,
                        qn,
                        s,
                        cfg.n_heads,
                        hd,
                        cfg.rms_norm_eps,
                    )?;
                }
                if let Some(ref kn) = layer.k_norm {
                    gpu.qk_rmsnorm_batched_inplace_f32(
                        &mut ws.d_k,
                        kn,
                        s,
                        cfg.n_kv_heads,
                        hd,
                        cfg.rms_norm_eps,
                    )?;
                }

                gpu.apply_rope_batched_inplace(
                    &mut ws.d_q,
                    &self.weights.rope_cos,
                    &self.weights.rope_sin,
                    s,
                    cfg.n_heads,
                    hd,
                    cur_start,
                    cfg.rope_style,
                )?;
                gpu.apply_rope_batched_inplace(
                    &mut ws.d_k,
                    &self.weights.rope_cos,
                    &self.weights.rope_sin,
                    s,
                    cfg.n_kv_heads,
                    hd,
                    cur_start,
                    cfg.rope_style,
                )?;

                gpu.kv_write_batch_typed(
                    &mut self.k_caches[l],
                    &mut self.v_caches[l],
                    &ws.d_k,
                    &ws.d_v,
                    cur_start,
                    s,
                    cfg.n_kv_heads,
                    hd,
                    self.kv_dtype,
                )?;

                gpu.prefill_gqa_attention_typed(
                    &mut ws.d_xb,
                    &ws.d_q,
                    &self.k_caches[l],
                    &self.v_caches[l],
                    cur_start,
                    s,
                    cfg.sliding_window,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    self.kv_dtype,
                )?;

                batched_linear_gemm(
                    gpu,
                    &mut ws.d_xb2,
                    &ws.d_xb,
                    &layer.wo,
                    &mut ws.d_cast16,
                    s,
                    d,
                    qd,
                )?;
                gpu.add_inplace_f32(&mut ws.d_x, &ws.d_xb2, s * d)?;

                gpu.rmsnorm_batched_f32(
                    &mut ws.d_xb,
                    &ws.d_x,
                    &layer.ffn_norm,
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;

                batched_linear_gemm(
                    gpu,
                    &mut ws.d_hb,
                    &ws.d_xb,
                    &layer.w_gate,
                    &mut ws.d_cast16,
                    s,
                    ff,
                    d,
                )?;
                batched_linear_gemm(
                    gpu,
                    &mut ws.d_hb2,
                    &ws.d_xb,
                    &layer.w_up,
                    &mut ws.d_cast16,
                    s,
                    ff,
                    d,
                )?;
                gpu.silu_mul_inplace_f32(&mut ws.d_hb, &ws.d_hb2, s * ff)?;
                batched_linear_gemm(
                    gpu,
                    &mut ws.d_xb2,
                    &ws.d_hb,
                    &layer.w_down,
                    &mut ws.d_cast16,
                    s,
                    d,
                    ff,
                )?;
                gpu.add_inplace_f32(&mut ws.d_x, &ws.d_xb2, s * d)?;
            }

            // 2. Final chunk: compute final RMSNorm + LM head ONLY on the last prompt token!
            if is_last_chunk {
                let fn_buf =
                    self.weights.final_norm.as_ref().ok_or_else(|| {
                        DeviceError::BackendFailure("missing GPU final_norm".into())
                    })?;
                let lm_mat = self
                    .weights
                    .lm_head
                    .as_ref()
                    .or(self.weights.tok_emb.as_ref())
                    .ok_or_else(|| DeviceError::BackendFailure("missing GPU lm_head".into()))?;
                let d_logits = self
                    .d_logits
                    .as_mut()
                    .ok_or_else(|| DeviceError::BackendFailure("missing GPU logits buf".into()))?;

                // Copy only the last token's hidden state [d] from ws.d_x[(s-1)*d..] into self.d_x
                let last_row_ptr = ws.d_x.device_ptr() + ((s - 1) * d * 4) as u64;
                let drv = nc_cuda::CudaDriver::load()?;
                gpu.context().make_current()?;
                // SAFETY: Both device pointers are live; byte length `d * 4` is within bounds.
                nc_cuda::driver::check_cu(
                    unsafe {
                        (drv.cuMemcpyDtoDAsync_v2)(
                            self.d_x.device_ptr(),
                            last_row_ptr,
                            d * 4,
                            gpu.stream().raw(),
                        )
                    },
                    "cuMemcpyDtoDAsync_v2(last_token)",
                )?;

                gpu.rmsnorm_f32(&mut self.d_xb, &self.d_x, fn_buf, d, cfg.rms_norm_eps)?;
                gpu.gemv_weight(
                    d_logits,
                    &lm_mat.buf,
                    lm_mat.dtype,
                    &self.d_xb,
                    cfg.vocab_size,
                    d,
                )?;
                gpu.synchronize()?;
                d_logits.copy_to_host_f32(&mut scratch.logits)?;
            }

            offset += s;
        }

        cpu_kv_cache.set_seq_len(end_pos)?;
        Ok(())
    }
}
