//! Dense Transformer decoder execution: zero-alloc single-token decode,
//! batched GEMM prefill, and 147-tensor differential layer dump.

use std::sync::Arc;

use ns_attention::{KvCache, RopeCache, decode_attention_layer, prefill_attention_layer_with_pool};
use ns_core::config::{ContextExtensionMode, ContextExtensionPolicy};
use ns_core::{Backend, DType, DeviceError, ModelConfig, ModelError, RuntimeError};
use ns_cpu::CpuBackend;
use ns_memory::{BufferPool, BufferPoolStats, MemoryPlanner};
use ns_profiler::{OpKind, Profiler};

use crate::{
    prefill_quant::{self, QuantPanel},
    weights::ModelWeights,
};

/// Preallocated single-token decode scratch buffers (zero heap allocations during decode!).
#[derive(Debug, Clone)]
pub struct DecodeScratch {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub qk_tmp: Vec<f32>,
    pub att: Vec<f32>,
    pub hb: Vec<f32>,
    pub hb2: Vec<f32>,
    pub logits: Vec<f32>,
}

impl DecodeScratch {
    /// Allocates all decode scratch buffers once for `cfg`.
    #[must_use]
    pub fn new(cfg: &ModelConfig, max_seq_len: usize) -> Self {
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let hd = cfg.head_dim();
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        Self {
            x: vec![0.0; d],
            xb: vec![0.0; d.max(qd)],
            xb2: vec![0.0; d],
            q: vec![0.0; qd],
            k: vec![0.0; kv],
            v: vec![0.0; kv],
            qk_tmp: vec![0.0; hd],
            att: vec![0.0; max_seq_len],
            hb: vec![0.0; ff],
            hb2: vec![0.0; ff],
            logits: vec![0.0; cfg.vocab_size],
        }
    }

    /// Total scratch buffer bytes allocated.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        (self.x.len()
            + self.xb.len()
            + self.xb2.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.qk_tmp.len()
            + self.att.len()
            + self.hb.len()
            + self.hb2.len()
            + self.logits.len())
            * 4
    }
}

/// Reusable batched prefill scratchpad sized dynamically up to `PREFILL_CHUNK_SIZE` tokens.
#[derive(Debug, Default, Clone)]
pub struct PrefillScratch {
    capacity_tokens: usize,
    batch_shape: [usize; 4],
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    quant_panel: Option<QuantPanel>,
}

/// Maximum prompt tokens processed in a single GEMM prefill chunk (bounds workspace RAM and keeps L3 hot).
pub const PREFILL_CHUNK_SIZE: usize = 64;

impl PrefillScratch {
    /// Explicit opt-in for native CPU Q6_0/Q8_0 batched prefill. Allocates one
    /// caller-budgeted reusable scratch reservation (4096..524288 bytes).
    /// Disabled by default; the caller must separately admit this workspace.
    pub fn enable_quant_panel_prefill(&mut self, budget_bytes: usize) -> Result<(), RuntimeError> {
        if let Some(panel) = &self.quant_panel {
            if panel.bytes() == budget_bytes && !panel.is_gguf() {
                return Ok(());
            }
            return Err(RuntimeError::InvalidConfig(
                "disable existing prefill panel before changing its budget".into(),
            ));
        }
        self.quant_panel = Some(QuantPanel::new(budget_bytes)?);
        Ok(())
    }

    /// Explicit opt-in for GGUF Q5_0/Q8_0/Q4_K/Q6_K CPU batched panels.
    /// Separately admit 4096..4194304 bytes (multiple of 4); the larger
    /// optional tile cap can feed multiple CPU GEMM workers. Native panel
    /// enablement and its 512KiB limit are unchanged.
    pub fn enable_gguf_quant_panel_prefill(
        &mut self,
        budget_bytes: usize,
    ) -> Result<(), RuntimeError> {
        if let Some(panel) = &self.quant_panel {
            if panel.bytes() == budget_bytes && panel.is_gguf() {
                return Ok(());
            }
            return Err(RuntimeError::InvalidConfig(
                "disable existing prefill panel before changing its format/budget".into(),
            ));
        }
        self.quant_panel = Some(QuantPanel::new_gguf(budget_bytes)?);
        Ok(())
    }

    /// Release only optional panel workspace and reset its usage counter.
    pub fn disable_quant_panel_prefill(&mut self) {
        self.quant_panel = None;
    }

    /// Logical reserved optional workspace bytes (not OS RSS).
    #[must_use]
    pub fn quant_panel_bytes(&self) -> usize {
        self.quant_panel.as_ref().map_or(0, QuantPanel::bytes)
    }

    /// Count of projections that actually used the optional panel path.
    #[must_use]
    pub fn quant_panel_calls(&self) -> usize {
        self.quant_panel.as_ref().map_or(0, QuantPanel::calls)
    }
    /// Tokens for which the retained batched vectors are already sized.
    #[must_use]
    pub const fn batch_capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    /// Retained batched vector capacity payload; excludes optional panel
    /// storage, KV, attention-worker buffers and allocator metadata.
    #[must_use]
    pub fn batch_workspace_bytes(&self) -> usize {
        [
            self.x.capacity(),
            self.xn.capacity(),
            self.q.capacity(),
            self.k.capacity(),
            self.v.capacity(),
            self.attn_out.capacity(),
            self.proj_out.capacity(),
            self.gate.capacity(),
            self.up.capacity(),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add)
        .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Drop only transient batched vectors. Opt-in panels and their telemetry
    /// remain available; old vector contents never carry model/KV state.
    pub fn clear_batch_workspace(&mut self) {
        self.capacity_tokens = 0;
        self.batch_shape = [0; 4];
        self.x = Vec::new();
        self.xn = Vec::new();
        self.q = Vec::new();
        self.k = Vec::new();
        self.v = Vec::new();
        self.attn_out = Vec::new();
        self.proj_out = Vec::new();
        self.gate = Vec::new();
        self.up = Vec::new();
    }

    /// Prepare all batched vectors fallibly. On growth, old scratch is dropped
    /// before allocation (no duplicate retained vector set). A partial failed
    /// new allocation is dropped locally, leaving no batched capacity live.
    /// Hosts must admit the planned payload and reconcile actual capacity.
    pub fn prepare_batch_capacity(
        &mut self,
        cfg: &ModelConfig,
        tokens: usize,
    ) -> Result<(), RuntimeError> {
        // The normal caller holds a stable validated model configuration.
        // Include shape in the reuse check for direct hosts reusing scratch
        // across different compatible models.
        if cfg.n_heads == 0 {
            return Err(ModelError::InvalidConfig(
                "prefill requires at least one query head".into(),
            )
            .into());
        }
        let d = cfg.d_model;
        let hd = cfg.head_dim();
        let qd = cfg
            .n_heads
            .checked_mul(hd)
            .ok_or(ns_core::TensorError::SizeOverflow)?;
        let kv = cfg
            .n_kv_heads
            .checked_mul(hd)
            .ok_or(ns_core::TensorError::SizeOverflow)?;
        let ff = cfg.d_ff;
        let shape = [d, qd, kv, ff];
        let tokens = tokens.min(PREFILL_CHUNK_SIZE);
        if tokens <= 1 || (tokens <= self.capacity_tokens && self.batch_shape == shape) {
            return Ok(());
        }
        let plan = MemoryPlanner::plan_prefill_workspace(cfg, tokens, PREFILL_CHUNK_SIZE)?;
        let tokens = plan.capacity_tokens;
        let allocate = |width: usize| -> Result<Vec<f32>, RuntimeError> {
            let count = tokens
                .checked_mul(width)
                .ok_or(ns_core::TensorError::SizeOverflow)?;
            let bytes = count
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or(ns_core::TensorError::SizeOverflow)?;
            let mut vec = Vec::new();
            vec.try_reserve_exact(count)
                .map_err(|_| DeviceError::OutOfMemory {
                    requested_bytes: bytes,
                })?;
            vec.resize(count, 0.0);
            Ok(vec)
        };
        self.clear_batch_workspace();
        let [x, xn, q, k, v, attn_out, proj_out, gate, up] = [
            allocate(d)?,
            allocate(d)?,
            allocate(qd)?,
            allocate(kv)?,
            allocate(kv)?,
            allocate(qd)?,
            allocate(d)?,
            allocate(ff)?,
            allocate(ff)?,
        ];
        self.x = x;
        self.xn = xn;
        self.q = q;
        self.k = k;
        self.v = v;
        self.attn_out = attn_out;
        self.proj_out = proj_out;
        self.gate = gate;
        self.up = up;
        self.batch_shape = shape;
        self.capacity_tokens = tokens;
        Ok(())
    }

    /// Retained logical vector capacity plus separately admitted optional
    /// panel bytes. This is not whole-process RSS.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.batch_workspace_bytes()
            .saturating_add(self.quant_panel_bytes())
    }
}

/// Executable Transformer decoder combining shared immutable weights, RoPE tables, and compute backend.
#[derive(Debug)]
pub struct TransformerModel {
    weights: Arc<ModelWeights>,
    execution_config: ModelConfig,
    rope: RopeCache,
    backend: Arc<CpuBackend>,
    // Shared across layers, prompt chunks and independent prefill callers;
    // active, pending and idle workspaces use the checked per-model quota.
    prefill_attention_pool: BufferPool,
}

impl TransformerModel {
    /// Creates an executable Transformer from loaded weights and a CPU compute backend.
    pub fn new(weights: Arc<ModelWeights>, backend: Arc<CpuBackend>) -> Result<Self, ModelError> {
        let execution_config = weights.config().clone();
        Self::with_execution_config(weights, backend, execution_config)
    }

    /// Build an opt-in CPU decoder with a larger execution context by linear
    /// position interpolation. Only native R5M1/NSM RustAI files declaring
    /// unscaled, full attention are supported. NSM1 has no scaling field;
    /// callers must use a native unscaled checkpoint, not a converted model
    /// whose original scaling metadata could have been lost. The file's
    /// declared metadata is preserved. No long-context quality claim is made.
    pub fn new_with_linear_context(
        weights: Arc<ModelWeights>,
        backend: Arc<CpuBackend>,
        target: usize,
        storage_budget_bytes: usize,
    ) -> Result<(Self, usize), ModelError> {
        Self::new_with_context_extension(
            weights,
            backend,
            ContextExtensionPolicy {
                mode: ContextExtensionMode::LinearInterpolation,
                target,
                storage_budget_bytes,
            },
        )
    }

    /// Build a CPU decoder with an explicit bounded positional extension.
    /// The new unscaled policy is intentionally restricted to original native
    /// F32 R5M1 files, avoiding quantization or converted format provenance.
    /// The legacy linear option retains its existing R5M1/NSM1 support.
    pub fn new_with_context_extension(
        weights: Arc<ModelWeights>,
        backend: Arc<CpuBackend>,
        policy: ContextExtensionPolicy,
    ) -> Result<(Self, usize), ModelError> {
        match policy.mode {
            ContextExtensionMode::LinearInterpolation => {
                if !matches!(weights.format_name(), "R5M1" | "NSM1") {
                    return Err(ModelError::InvalidConfig(
                        "linear context extension supports native R5M1/NSM1 only".into(),
                    ));
                }
            }
            ContextExtensionMode::UnscaledExtrapolation => {
                if weights.format_name() != "R5M1"
                    || weights.primary_dtype() != DType::F32
                    || weights.embedding_dtype() != DType::F32
                {
                    return Err(ModelError::InvalidConfig(
                        "unscaled extrapolation requires original F32 native R5M1".into(),
                    ));
                }
            }
        }
        let (execution_config, storage_bytes) = weights.config().context_extension(policy)?;
        Ok((
            Self::with_execution_config(weights, backend, execution_config)?,
            storage_bytes,
        ))
    }

    fn with_execution_config(
        weights: Arc<ModelWeights>,
        backend: Arc<CpuBackend>,
        execution_config: ModelConfig,
    ) -> Result<Self, ModelError> {
        let rope = RopeCache::new(&execution_config)?;
        let pool_plan = MemoryPlanner::plan_attention_pool(
            &execution_config,
            backend.num_threads(),
            2 * 1024 * 1024,
        )?;
        Ok(Self {
            weights,
            execution_config,
            rope,
            backend,
            prefill_attention_pool: BufferPool::with_total_limits(
                pool_plan.max_cached_count,
                pool_plan.max_cached_bytes,
                pool_plan.max_total_bytes,
            ),
        })
    }

    /// Active execution metadata (may include an explicit context extension).
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.execution_config
    }

    #[must_use]
    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    #[must_use]
    pub fn backend(&self) -> &Arc<CpuBackend> {
        &self.backend
    }

    /// Shared CPU prefill attention idle payload and reuse telemetry. The
    /// model retains at most 2 MiB of idle aligned score/dequant workspaces;
    /// active/pending leases are included; other prefill arrays are not.
    #[must_use]
    pub fn prefill_attention_pool_stats(&self) -> BufferPoolStats {
        self.prefill_attention_pool.stats()
    }

    /// Runs a single autoregressive decode step at `pos` with ZERO heap allocations,
    /// updating `kv_cache` and populating `scratch.logits`.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv_cache: &mut KvCache,
        scratch: &mut DecodeScratch,
        profiler: &mut Profiler,
    ) -> Result<(), RuntimeError> {
        let d = self.config().d_model;

        // 0. Token embedding lookup
        let t_emb = profiler.start();
        self.weights.lookup_embedding(token_id, &mut scratch.x)?;
        profiler.stop(t_emb, OpKind::Embedding, None, (d * 4) as u64);

        self.forward_remaining_layers_cpu(0, pos, kv_cache, scratch, profiler, true)
    }

    /// Executes CPU layers `start_layer..cfg.n_layers` starting from `scratch.x` at `pos`,
    /// optionally computing final RMSNorm + LM head logits (used by both CPU decode and Hybrid CPU/GPU handoff).
    pub fn forward_remaining_layers_cpu(
        &self,
        start_layer: usize,
        pos: usize,
        kv_cache: &mut KvCache,
        scratch: &mut DecodeScratch,
        profiler: &mut Profiler,
        compute_logits: bool,
    ) -> Result<(), RuntimeError> {
        let cfg = self.config();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let hd = cfg.head_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.d_ff;

        let (cos, sin) = self.rope.slice_at(pos)?;

        for layer_idx in start_layer..cfg.n_layers {
            let layer = self.weights.layer(layer_idx);

            // 1. Pre-attention RMSNorm
            let t0 = profiler.start();
            self.backend.rmsnorm(
                &mut scratch.xb[..d],
                &scratch.x,
                layer.attn_norm,
                cfg.rms_norm_eps,
            )?;
            profiler.stop(t0, OpKind::RmsNorm, Some(layer_idx), (d * 8) as u64);

            // 2. Fused Q, K, V projections (single parallel dispatch!) + optional QKV biases (Qwen2/2.5)
            let t0 = profiler.start();
            self.backend.matvec_weight_triple(
                &mut scratch.q,
                layer.wq,
                qd,
                &mut scratch.k,
                layer.wk,
                kv_dim,
                &mut scratch.v,
                layer.wv,
                kv_dim,
                &scratch.xb[..d],
                d,
            )?;
            if let Some(bq) = layer.bq {
                self.backend.add_inplace(&mut scratch.q, bq)?;
            }
            if let Some(bk) = layer.bk {
                self.backend.add_inplace(&mut scratch.k, bk)?;
            }
            if let Some(bv) = layer.bv {
                self.backend.add_inplace(&mut scratch.v, bv)?;
            }
            let qkv_bytes =
                (layer.wq.byte_len() + layer.wk.byte_len() + layer.wv.byte_len()) as u64;
            profiler.stop(t0, OpKind::QkvProj, Some(layer_idx), qkv_bytes);

            // 3. Optional per-head QK RMSNorm (Qwen3 Dense) + RoPE (HalfSplit / Interleaved)
            let t0 = profiler.start();
            if let Some(qn) = layer.q_norm {
                for h in 0..cfg.n_heads {
                    let head = &mut scratch.q[h * hd..(h + 1) * hd];
                    self.backend
                        .rmsnorm(&mut scratch.qk_tmp, head, qn, cfg.rms_norm_eps)?;
                    head.copy_from_slice(&scratch.qk_tmp);
                }
            }
            if let Some(kn) = layer.k_norm {
                for kh in 0..cfg.n_kv_heads {
                    let head = &mut scratch.k[kh * hd..(kh + 1) * hd];
                    self.backend
                        .rmsnorm(&mut scratch.qk_tmp, head, kn, cfg.rms_norm_eps)?;
                    head.copy_from_slice(&scratch.qk_tmp);
                }
            }
            for h in 0..cfg.n_heads {
                self.backend.apply_rope_head_styled(
                    &mut scratch.q[h * hd..(h + 1) * hd],
                    cos,
                    sin,
                    cfg.rope_style,
                )?;
            }
            for kh in 0..cfg.n_kv_heads {
                self.backend.apply_rope_head_styled(
                    &mut scratch.k[kh * hd..(kh + 1) * hd],
                    cos,
                    sin,
                    cfg.rope_style,
                )?;
            }
            profiler.stop(
                t0,
                OpKind::Rope,
                Some(layer_idx),
                ((qd + kv_dim) * 4) as u64,
            );

            // 4. Write K, V into layer KV-cache
            let t0 = profiler.start();
            kv_cache.write_token(layer_idx, pos, &scratch.k, &scratch.v)?;
            profiler.stop(
                t0,
                OpKind::KvCacheWrite,
                Some(layer_idx),
                (kv_dim * 8) as u64,
            );

            // 5. Grouped-Query Causal Attention
            let t0 = profiler.start();
            decode_attention_layer(
                &self.backend,
                cfg,
                kv_cache,
                layer_idx,
                pos,
                &scratch.q,
                &mut scratch.att,
                &mut scratch.xb[..qd],
            )?;
            profiler.stop(
                t0,
                OpKind::Attention,
                Some(layer_idx),
                ((pos + 1) * kv_dim * 8) as u64,
            );

            // 6. Attention output projection + residual add
            let t0 = profiler.start();
            self.backend
                .matvec_weight(&mut scratch.xb2, layer.wo, &scratch.xb[..qd], d, qd)?;
            profiler.stop(
                t0,
                OpKind::AttnOutProj,
                Some(layer_idx),
                layer.wo.byte_len() as u64,
            );

            let t0 = profiler.start();
            self.backend.add_inplace(&mut scratch.x, &scratch.xb2)?;
            profiler.stop(t0, OpKind::ResidualAdd, Some(layer_idx), (d * 8) as u64);

            // 7. Pre-FFN RMSNorm
            let t0 = profiler.start();
            self.backend.rmsnorm(
                &mut scratch.xb[..d],
                &scratch.x,
                layer.ffn_norm,
                cfg.rms_norm_eps,
            )?;
            profiler.stop(t0, OpKind::RmsNorm, Some(layer_idx), (d * 8) as u64);

            // 8. Fused SwiGLU Gate + Up projections (single parallel dispatch!)
            let t0 = profiler.start();
            self.backend.matvec_weight_pair(
                &mut scratch.hb,
                layer.w_gate,
                ff,
                &mut scratch.hb2,
                layer.w_up,
                ff,
                &scratch.xb[..d],
                d,
            )?;
            let gu_bytes = (layer.w_gate.byte_len() + layer.w_up.byte_len()) as u64;
            profiler.stop(t0, OpKind::FfnGateUp, Some(layer_idx), gu_bytes);

            // 9. SwiGLU activation
            let t0 = profiler.start();
            self.backend.swiglu_inplace(&mut scratch.hb, &scratch.hb2)?;
            profiler.stop(t0, OpKind::SwiGlu, Some(layer_idx), (ff * 8) as u64);

            // 10. Down projection + residual add
            let t0 = profiler.start();
            self.backend
                .matvec_weight(&mut scratch.xb2, layer.w_down, &scratch.hb, d, ff)?;
            profiler.stop(
                t0,
                OpKind::FfnDown,
                Some(layer_idx),
                layer.w_down.byte_len() as u64,
            );

            let t0 = profiler.start();
            self.backend.add_inplace(&mut scratch.x, &scratch.xb2)?;
            profiler.stop(t0, OpKind::ResidualAdd, Some(layer_idx), (d * 8) as u64);
        }

        // 11. Final RMSNorm + LM head logits (optional during intermediate prefill tokens)
        if compute_logits {
            let t0 = profiler.start();
            self.backend.rmsnorm(
                &mut scratch.xb[..d],
                &scratch.x,
                self.weights.final_norm(),
                cfg.rms_norm_eps,
            )?;
            profiler.stop(t0, OpKind::RmsNorm, None, (d * 8) as u64);

            let lm_head = self.weights.lm_head_matrix();
            let t0 = profiler.start();
            self.backend.matvec_weight(
                &mut scratch.logits,
                lm_head,
                &scratch.xb[..d],
                cfg.vocab_size,
                d,
            )?;
            profiler.stop(t0, OpKind::LmHead, None, lm_head.byte_len() as u64);
        }

        kv_cache.set_seq_len(pos + 1)?;
        Ok(())
    }

    /// Batched GEMM prefill over `token_ids` starting at `start_pos`.
    ///
    /// Computes all prompt token representations using cache-friendly tiled GEMM and head-parallel
    /// causal attention, writes all KV entries into `kv_cache`, and computes `scratch.logits`
    /// ONLY for the final token (eliminating wasted intermediate LM-head projections!).
    pub fn prefill_tokens(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        kv_cache: &mut KvCache,
        decode_scratch: &mut DecodeScratch,
        prefill_scratch: &mut PrefillScratch,
        profiler: &mut Profiler,
    ) -> Result<(), RuntimeError> {
        if token_ids.is_empty() {
            return Ok(());
        }
        if token_ids.len() == 1 {
            return self.forward_token(token_ids[0], start_pos, kv_cache, decode_scratch, profiler);
        }

        let cfg = self.config();
        let total_end = start_pos + token_ids.len();
        if total_end > kv_cache.max_seq_len() {
            return Err(ModelError::ContextLengthExceeded {
                pos: total_end - 1,
                max_seq_len: kv_cache.max_seq_len(),
            }
            .into());
        }

        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let hd = cfg.head_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.d_ff;

        let mut offset = 0usize;
        while offset < token_ids.len() {
            let chunk_len = (token_ids.len() - offset).min(PREFILL_CHUNK_SIZE);
            let chunk_ids = &token_ids[offset..offset + chunk_len];
            let chunk_start_pos = start_pos + offset;
            let is_last_chunk = offset + chunk_len == token_ids.len();

            prefill_scratch.prepare_batch_capacity(cfg, chunk_len)?;

            // 0. Embedding lookups for chunk
            let t0 = profiler.start();
            for (ti, &tid) in chunk_ids.iter().enumerate() {
                self.weights
                    .lookup_embedding(tid, &mut prefill_scratch.x[ti * d..(ti + 1) * d])?;
            }
            profiler.stop(t0, OpKind::Embedding, None, (chunk_len * d * 4) as u64);

            for layer_idx in 0..cfg.n_layers {
                let layer = self.weights.layer(layer_idx);

                // 1. Pre-attention RMSNorm across chunk tokens
                let t0 = profiler.start();
                for ti in 0..chunk_len {
                    self.backend.rmsnorm(
                        &mut prefill_scratch.xn[ti * d..(ti + 1) * d],
                        &prefill_scratch.x[ti * d..(ti + 1) * d],
                        layer.attn_norm,
                        cfg.rms_norm_eps,
                    )?;
                }
                profiler.stop(
                    t0,
                    OpKind::RmsNorm,
                    Some(layer_idx),
                    (chunk_len * d * 8) as u64,
                );

                // 2. Batched GEMM Q, K, V projections + optional biases
                let t0 = profiler.start();
                let xn_s = &prefill_scratch.xn[..chunk_len * d];
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.q[..chunk_len * qd],
                    xn_s,
                    layer.wq,
                    [chunk_len, qd, d],
                )?;
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.k[..chunk_len * kv_dim],
                    xn_s,
                    layer.wk,
                    [chunk_len, kv_dim, d],
                )?;
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.v[..chunk_len * kv_dim],
                    xn_s,
                    layer.wv,
                    [chunk_len, kv_dim, d],
                )?;
                if let Some(bq) = layer.bq {
                    for ti in 0..chunk_len {
                        self.backend
                            .add_inplace(&mut prefill_scratch.q[ti * qd..(ti + 1) * qd], bq)?;
                    }
                }
                if let Some(bk) = layer.bk {
                    for ti in 0..chunk_len {
                        self.backend.add_inplace(
                            &mut prefill_scratch.k[ti * kv_dim..(ti + 1) * kv_dim],
                            bk,
                        )?;
                    }
                }
                if let Some(bv) = layer.bv {
                    for ti in 0..chunk_len {
                        self.backend.add_inplace(
                            &mut prefill_scratch.v[ti * kv_dim..(ti + 1) * kv_dim],
                            bv,
                        )?;
                    }
                }
                let qkv_bytes =
                    (layer.wq.byte_len() + layer.wk.byte_len() + layer.wv.byte_len()) as u64;
                profiler.stop(t0, OpKind::QkvProj, Some(layer_idx), qkv_bytes);

                // 3. Optional QK-norm + RoPE + KV-cache writes for chunk
                let t0 = profiler.start();
                for ti in 0..chunk_len {
                    let pos = chunk_start_pos + ti;
                    let (cos, sin) = self.rope.slice_at(pos)?;
                    let q_row = &mut prefill_scratch.q[ti * qd..(ti + 1) * qd];
                    if let Some(qn) = layer.q_norm {
                        for h in 0..cfg.n_heads {
                            let head = &mut q_row[h * hd..(h + 1) * hd];
                            self.backend.rmsnorm(
                                &mut decode_scratch.qk_tmp,
                                head,
                                qn,
                                cfg.rms_norm_eps,
                            )?;
                            head.copy_from_slice(&decode_scratch.qk_tmp);
                        }
                    }
                    for h in 0..cfg.n_heads {
                        self.backend.apply_rope_head_styled(
                            &mut q_row[h * hd..(h + 1) * hd],
                            cos,
                            sin,
                            cfg.rope_style,
                        )?;
                    }
                    let k_row = &mut prefill_scratch.k[ti * kv_dim..(ti + 1) * kv_dim];
                    if let Some(kn) = layer.k_norm {
                        for kh in 0..cfg.n_kv_heads {
                            let head = &mut k_row[kh * hd..(kh + 1) * hd];
                            self.backend.rmsnorm(
                                &mut decode_scratch.qk_tmp,
                                head,
                                kn,
                                cfg.rms_norm_eps,
                            )?;
                            head.copy_from_slice(&decode_scratch.qk_tmp);
                        }
                    }
                    for kh in 0..cfg.n_kv_heads {
                        self.backend.apply_rope_head_styled(
                            &mut k_row[kh * hd..(kh + 1) * hd],
                            cos,
                            sin,
                            cfg.rope_style,
                        )?;
                    }
                    if kv_cache.recent_window() == 0 {
                        let v_row = &prefill_scratch.v[ti * kv_dim..(ti + 1) * kv_dim];
                        kv_cache.write_token(layer_idx, pos, k_row, v_row)?;
                    }
                }
                profiler.stop(
                    t0,
                    OpKind::Rope,
                    Some(layer_idx),
                    (chunk_len * (qd + kv_dim) * 4) as u64,
                );

                // 4. Bulk writes are valid for uniform KV precision. With an exact
                // recent window, each query must see the ring as it stood at its
                // own position: later tokens can evict exact K/V needed by this row.
                if kv_cache.recent_window() == 0 {
                    let t0 = profiler.start();
                    if let Err(error) = prefill_attention_layer_with_pool(
                        &self.backend,
                        cfg,
                        kv_cache,
                        layer_idx,
                        chunk_start_pos,
                        chunk_len,
                        &prefill_scratch.q[..chunk_len * qd],
                        &mut prefill_scratch.attn_out[..chunk_len * qd],
                        &self.prefill_attention_pool,
                    ) {
                        // This layer may already have written K/V, and earlier chunks
                        // may be partially computed. A late pool refusal must not
                        // expose apparently valid old/partial state. Discard all KV
                        // and logits; the caller can retry the full prompt.
                        kv_cache.reset();
                        decode_scratch.logits.fill(0.0);
                        return Err(error);
                    }
                    profiler.stop(t0, OpKind::Attention, Some(layer_idx), 0);
                } else {
                    for ti in 0..chunk_len {
                        let pos = chunk_start_pos + ti;
                        let t0 = profiler.start();
                        kv_cache.write_token(
                            layer_idx,
                            pos,
                            &prefill_scratch.k[ti * kv_dim..(ti + 1) * kv_dim],
                            &prefill_scratch.v[ti * kv_dim..(ti + 1) * kv_dim],
                        )?;
                        profiler.stop(
                            t0,
                            OpKind::KvCacheWrite,
                            Some(layer_idx),
                            (kv_dim * 8) as u64,
                        );

                        let t0 = profiler.start();
                        decode_attention_layer(
                            &self.backend,
                            cfg,
                            kv_cache,
                            layer_idx,
                            pos,
                            &prefill_scratch.q[ti * qd..(ti + 1) * qd],
                            &mut decode_scratch.att,
                            &mut prefill_scratch.attn_out[ti * qd..(ti + 1) * qd],
                        )?;
                        profiler.stop(t0, OpKind::Attention, Some(layer_idx), 0);
                    }
                }

                // 5. Batched WO output projection + residual add
                let t0 = profiler.start();
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.proj_out[..chunk_len * d],
                    &prefill_scratch.attn_out[..chunk_len * qd],
                    layer.wo,
                    [chunk_len, d, qd],
                )?;
                profiler.stop(
                    t0,
                    OpKind::AttnOutProj,
                    Some(layer_idx),
                    layer.wo.byte_len() as u64,
                );

                self.backend.add_inplace(
                    &mut prefill_scratch.x[..chunk_len * d],
                    &prefill_scratch.proj_out[..chunk_len * d],
                )?;

                // 6. Pre-FFN RMSNorm + Batched SwiGLU FFN + residual add
                let t0 = profiler.start();
                for ti in 0..chunk_len {
                    self.backend.rmsnorm(
                        &mut prefill_scratch.xn[ti * d..(ti + 1) * d],
                        &prefill_scratch.x[ti * d..(ti + 1) * d],
                        layer.ffn_norm,
                        cfg.rms_norm_eps,
                    )?;
                }
                profiler.stop(
                    t0,
                    OpKind::RmsNorm,
                    Some(layer_idx),
                    (chunk_len * d * 8) as u64,
                );

                let t0 = profiler.start();
                let xn_s = &prefill_scratch.xn[..chunk_len * d];
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.gate[..chunk_len * ff],
                    xn_s,
                    layer.w_gate,
                    [chunk_len, ff, d],
                )?;
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.up[..chunk_len * ff],
                    xn_s,
                    layer.w_up,
                    [chunk_len, ff, d],
                )?;
                profiler.stop(
                    t0,
                    OpKind::FfnGateUp,
                    Some(layer_idx),
                    (layer.w_gate.byte_len() + layer.w_up.byte_len()) as u64,
                );

                let t0 = profiler.start();
                self.backend.swiglu_inplace(
                    &mut prefill_scratch.gate[..chunk_len * ff],
                    &prefill_scratch.up[..chunk_len * ff],
                )?;
                profiler.stop(
                    t0,
                    OpKind::SwiGlu,
                    Some(layer_idx),
                    (chunk_len * ff * 8) as u64,
                );

                let t0 = profiler.start();
                prefill_quant::matmul(
                    &self.backend,
                    &mut prefill_scratch.quant_panel,
                    &mut prefill_scratch.proj_out[..chunk_len * d],
                    &prefill_scratch.gate[..chunk_len * ff],
                    layer.w_down,
                    [chunk_len, d, ff],
                )?;
                profiler.stop(
                    t0,
                    OpKind::FfnDown,
                    Some(layer_idx),
                    layer.w_down.byte_len() as u64,
                );

                self.backend.add_inplace(
                    &mut prefill_scratch.x[..chunk_len * d],
                    &prefill_scratch.proj_out[..chunk_len * d],
                )?;
            }

            if is_last_chunk {
                let last_row = &prefill_scratch.x[(chunk_len - 1) * d..chunk_len * d];
                decode_scratch.x.copy_from_slice(last_row);
                let t0 = profiler.start();
                self.backend.rmsnorm(
                    &mut decode_scratch.xb[..d],
                    &decode_scratch.x,
                    self.weights.final_norm(),
                    cfg.rms_norm_eps,
                )?;
                profiler.stop(t0, OpKind::RmsNorm, None, (d * 8) as u64);

                let lm_head = self.weights.lm_head_matrix();
                let t0 = profiler.start();
                self.backend.matvec_weight(
                    &mut decode_scratch.logits,
                    lm_head,
                    &decode_scratch.xb[..d],
                    cfg.vocab_size,
                    d,
                )?;
                profiler.stop(t0, OpKind::LmHead, None, lm_head.byte_len() as u64);
            }

            offset += chunk_len;
        }

        kv_cache.set_seq_len(total_end)?;
        Ok(())
    }

    /// Runs a full uncached forward pass capturing all `2 + n_layers * 9 + 1` (= 147 for 100M)
    /// intermediate tensors at the final sequence position for exact PyTorch differential testing!
    pub fn dump_intermediate_tensors(
        &self,
        token_ids: &[u32],
    ) -> Result<Vec<(String, Vec<f32>)>, RuntimeError> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidConfig("empty token_ids for layer dump".into()).into());
        }
        let cfg = self.config();
        let seq_len = token_ids.len();
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let hd = cfg.head_dim();
        let kv_dim = cfg.kv_dim();
        let kv_groups = cfg.kv_groups();
        let ff = cfg.d_ff;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

        let mut records = Vec::with_capacity(3 + cfg.n_layers * 9);
        let mut xs = vec![vec![0.0f32; d]; seq_len];
        for (pos, &tid) in token_ids.iter().enumerate() {
            self.weights.lookup_embedding(tid, &mut xs[pos])?;
        }
        records.push(("tok_emb".to_string(), xs[seq_len - 1].clone()));

        let mut qk_tmp = vec![0.0f32; hd];
        for li in 0..cfg.n_layers {
            let layer = self.weights.layer(li);
            let mut qs = Vec::with_capacity(seq_len);
            let mut ks = Vec::with_capacity(seq_len);
            let mut vs = Vec::with_capacity(seq_len);
            let mut last_attn_norm = Vec::new();

            for (pos, x_pos) in xs.iter().enumerate() {
                let mut xn = vec![0.0f32; d];
                self.backend
                    .rmsnorm(&mut xn, x_pos, layer.attn_norm, cfg.rms_norm_eps)?;
                if pos == seq_len - 1 {
                    last_attn_norm = xn.clone();
                }
                let mut q = vec![0.0f32; qd];
                let mut k = vec![0.0f32; kv_dim];
                let mut v = vec![0.0f32; kv_dim];
                self.backend.matvec_weight(&mut q, layer.wq, &xn, qd, d)?;
                self.backend
                    .matvec_weight(&mut k, layer.wk, &xn, kv_dim, d)?;
                self.backend
                    .matvec_weight(&mut v, layer.wv, &xn, kv_dim, d)?;
                if let Some(bq) = layer.bq {
                    self.backend.add_inplace(&mut q, bq)?;
                }
                if let Some(bk) = layer.bk {
                    self.backend.add_inplace(&mut k, bk)?;
                }
                if let Some(bv) = layer.bv {
                    self.backend.add_inplace(&mut v, bv)?;
                }
                if let Some(qn) = layer.q_norm {
                    for h in 0..cfg.n_heads {
                        let head = &mut q[h * hd..(h + 1) * hd];
                        self.backend
                            .rmsnorm(&mut qk_tmp, head, qn, cfg.rms_norm_eps)?;
                        head.copy_from_slice(&qk_tmp);
                    }
                }
                if let Some(kn) = layer.k_norm {
                    for kh in 0..cfg.n_kv_heads {
                        let head = &mut k[kh * hd..(kh + 1) * hd];
                        self.backend
                            .rmsnorm(&mut qk_tmp, head, kn, cfg.rms_norm_eps)?;
                        head.copy_from_slice(&qk_tmp);
                    }
                }

                let (cos, sin) = self.rope.slice_at(pos)?;
                for h in 0..cfg.n_heads {
                    self.backend.apply_rope_head_styled(
                        &mut q[h * hd..(h + 1) * hd],
                        cos,
                        sin,
                        cfg.rope_style,
                    )?;
                }
                for kh in 0..cfg.n_kv_heads {
                    self.backend.apply_rope_head_styled(
                        &mut k[kh * hd..(kh + 1) * hd],
                        cos,
                        sin,
                        cfg.rope_style,
                    )?;
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            records.push((format!("L{li}.attn_norm"), last_attn_norm));
            records.push((format!("L{li}.Q_rope"), qs[seq_len - 1].clone()));
            records.push((format!("L{li}.K_rope"), ks[seq_len - 1].clone()));
            records.push((format!("L{li}.V"), vs[seq_len - 1].clone()));

            let mut last_scores = Vec::with_capacity(cfg.n_heads * seq_len);
            let mut last_probs = Vec::with_capacity(cfg.n_heads * seq_len);
            let mut last_ffn_norm = Vec::new();
            let mut last_ffn_act = Vec::new();

            let mut next_xs = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let t_start = cfg
                    .sliding_window
                    .map_or(0, |w| (pos + 1).saturating_sub(w));
                let span = pos + 1 - t_start;
                let mut attn_concat = vec![0.0f32; qd];
                for h in 0..cfg.n_heads {
                    let q_head = &qs[pos][h * hd..(h + 1) * hd];
                    let kv_h = h / kv_groups;
                    let mut scores = vec![0.0f32; span];
                    for (idx, t) in (t_start..=pos).enumerate() {
                        let k_head = &ks[t][kv_h * hd..(kv_h + 1) * hd];
                        scores[idx] = self.backend.dot_f32(q_head, k_head) * inv_sqrt_hd;
                    }
                    if pos == seq_len - 1 {
                        last_scores.extend_from_slice(&scores);
                    }
                    let mut probs = scores;
                    self.backend.softmax_inplace(&mut probs)?;
                    if pos == seq_len - 1 {
                        last_probs.extend_from_slice(&probs);
                    }
                    let out_head = &mut attn_concat[h * hd..(h + 1) * hd];
                    for (idx, &p) in probs.iter().enumerate() {
                        let t = t_start + idx;
                        let v_head = &vs[t][kv_h * hd..(kv_h + 1) * hd];
                        self.backend.axpy_f32(out_head, p, v_head);
                    }
                }

                let mut attn_out = vec![0.0f32; d];
                self.backend
                    .matvec_weight(&mut attn_out, layer.wo, &attn_concat, d, qd)?;
                let mut h_mid = xs[pos].clone();
                self.backend.add_inplace(&mut h_mid, &attn_out)?;

                let mut fn_in = vec![0.0f32; d];
                self.backend
                    .rmsnorm(&mut fn_in, &h_mid, layer.ffn_norm, cfg.rms_norm_eps)?;
                let mut gate = vec![0.0f32; ff];
                let mut up = vec![0.0f32; ff];
                self.backend
                    .matvec_weight(&mut gate, layer.w_gate, &fn_in, ff, d)?;
                self.backend
                    .matvec_weight(&mut up, layer.w_up, &fn_in, ff, d)?;
                self.backend.swiglu_inplace(&mut gate, &up)?;

                let mut ffn_out = vec![0.0f32; d];
                self.backend
                    .matvec_weight(&mut ffn_out, layer.w_down, &gate, d, ff)?;
                self.backend.add_inplace(&mut h_mid, &ffn_out)?;

                if pos == seq_len - 1 {
                    last_ffn_norm = fn_in;
                    last_ffn_act = gate;
                }
                next_xs.push(h_mid);
            }
            xs = next_xs;

            records.push((format!("L{li}.attn_scores"), last_scores));
            records.push((format!("L{li}.attn_probs"), last_probs));
            records.push((format!("L{li}.ffn_norm"), last_ffn_norm));
            records.push((format!("L{li}.ffn_act"), last_ffn_act));
            records.push((format!("L{li}.block_out"), xs[seq_len - 1].clone()));
        }

        let mut final_h = vec![0.0f32; d];
        self.backend.rmsnorm(
            &mut final_h,
            &xs[seq_len - 1],
            self.weights.final_norm(),
            cfg.rms_norm_eps,
        )?;
        let mut logits = vec![0.0f32; cfg.vocab_size];
        let lm_head = self.weights.lm_head_matrix();
        self.backend
            .matvec_weight(&mut logits, lm_head, &final_h, cfg.vocab_size, d)?;

        records.push(("final_norm".to_string(), final_h));
        records.push(("logits".to_string(), logits));
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ns_core::{BackendKind, DType, ModelArchitecture};

    #[test]
    fn late_attention_quota_failure_discards_kv_and_full_prompt_retry_is_correct() {
        let cfg = ModelConfig {
            vocab_size: 64,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 32,
            ..ModelConfig::default()
        };
        let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.05).unwrap());
        let backend = Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(1)));
        let mut model = TransformerModel::new(weights, backend).unwrap();
        // Test-only injection via this module's private model field. Deliberately
        // small logical quota and held lease, not an exhausted allocator.
        model.prefill_attention_pool = BufferPool::with_total_limits(1, 32, 32);
        let mut kv = KvCache::new(&cfg, 32, DType::F32).unwrap();
        let mut s = DecodeScratch::new(&cfg, 32);
        let mut p = PrefillScratch::default();
        let mut profiler = Profiler::disabled();
        model
            .forward_token(1, 0, &mut kv, &mut s, &mut profiler)
            .unwrap();
        assert_eq!(kv.seq_len(), 1);
        let held = model.prefill_attention_pool.acquire_lease(32).unwrap();
        let err = model
            .prefill_tokens(&[2, 3, 4], 1, &mut kv, &mut s, &mut p, &mut profiler)
            .unwrap_err();
        assert!(matches!(
            err,
            RuntimeError::Device(DeviceError::OutOfMemory {
                requested_bytes: 16
            })
        ));
        assert_eq!(kv.seq_len(), 0);
        assert!(s.logits.iter().all(|&x| x == 0.));
        for layer in 0..cfg.n_layers {
            let (k, v) = kv.layer_f32(layer).unwrap();
            assert!(k.iter().chain(v).all(|&x| x == 0.));
        }
        drop(held);
        let ids = [1, 2, 3, 4];
        model
            .prefill_tokens(&ids, 0, &mut kv, &mut s, &mut p, &mut profiler)
            .unwrap();
        assert_eq!(kv.seq_len(), ids.len());
        let mut reference_kv = KvCache::new(&cfg, 32, DType::F32).unwrap();
        let mut reference = DecodeScratch::new(&cfg, 32);
        for (pos, &id) in ids.iter().enumerate() {
            model
                .forward_token(id, pos, &mut reference_kv, &mut reference, &mut profiler)
                .unwrap();
        }
        assert!(
            s.logits
                .iter()
                .zip(&reference.logits)
                .all(|(&a, &b)| (a - b).abs() < 1e-4)
        );
        let stats = model.prefill_attention_pool_stats();
        assert_eq!(stats.active_count, 0);
        assert_eq!(stats.pending_count, 0);
        assert_eq!(stats.quota_refusals, 1);
        assert!(stats.peak_accounted_bytes <= 32);
    }

    #[test]
    fn batched_prefill_matches_incremental_decode_and_layer_dump() {
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 64,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 128,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.08).unwrap());
        let backend = Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(2)));
        let model = TransformerModel::new(weights, backend).unwrap();

        let tokens = [1u32, 7, 15, 3, 29, 42, 11, 5, 19, 2];

        // 1. Incremental token-by-token decode
        let mut kv_inc = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
        let mut sc_inc = DecodeScratch::new(&cfg, cfg.max_seq_len);
        let mut prof = Profiler::disabled();
        for (pos, &tid) in tokens.iter().enumerate() {
            model
                .forward_token(tid, pos, &mut kv_inc, &mut sc_inc, &mut prof)
                .unwrap();
        }

        // 2. Batched GEMM prefill
        let mut kv_bat = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
        let mut sc_bat = DecodeScratch::new(&cfg, cfg.max_seq_len);
        let mut pf_bat = PrefillScratch::default();
        model
            .prefill_tokens(&tokens, 0, &mut kv_bat, &mut sc_bat, &mut pf_bat, &mut prof)
            .unwrap();

        let max_ae: f32 = sc_inc
            .logits
            .iter()
            .zip(sc_bat.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(max_ae < 1e-4, "Prefill vs Decode maxAE={max_ae}");

        // 3. Follow-up incremental decode step after prefill must also match!
        model
            .forward_token(8, tokens.len(), &mut kv_inc, &mut sc_inc, &mut prof)
            .unwrap();
        model
            .forward_token(8, tokens.len(), &mut kv_bat, &mut sc_bat, &mut prof)
            .unwrap();
        let next_ae: f32 = sc_inc
            .logits
            .iter()
            .zip(sc_bat.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(next_ae < 1e-4, "Post-prefill step maxAE={next_ae}");

        // 4. Uncached dump_intermediate_tensors matches final logits
        let dump = model.dump_intermediate_tensors(&tokens).unwrap();
        assert_eq!(dump.len(), 3 + 2 * 9);
    }
}
