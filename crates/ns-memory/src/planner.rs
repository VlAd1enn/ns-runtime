//! Memory-Budget-Aware Planning & Telemetry (`ns-memory::planner` — NS Memory v3, Spec §09).
//!
//! Provides explicit [`MemoryBudget`], runtime [`MemoryTelemetry`], [`AllocationPlan`], and
//! [`MemoryPlanner`] for enforcing `--vram-budget` / `--ram-budget` across training and inference
//! without OOM crashes.

/// Explicit user or hardware memory constraints (`--vram-budget` / `--ram-budget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Hard VRAM ceiling in bytes (`None` = auto-detect / unbounded).
    pub vram_budget_bytes: Option<u64>,
    /// Hard host RAM ceiling in bytes (`None` = unbounded).
    pub ram_budget_bytes: Option<u64>,
    /// Driver / WDDM / CUDA context safety reserve in bytes (default 512 MiB).
    pub reserve_vram_bytes: u64,
    /// When `true`, reject plans that cannot fit even after adaptation.
    pub strict_enforcement: bool,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self {
            vram_budget_bytes: None,
            ram_budget_bytes: None,
            reserve_vram_bytes: 512 * 1024 * 1024,
            strict_enforcement: true,
        }
    }
}

/// Complete categorized runtime memory telemetry snapshot (Spec §05 & §09).
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryTelemetry {
    pub weights_bytes: u64,
    pub gradients_bytes: u64,
    pub optimizer_bytes: u64,
    pub activations_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub cuda_context_bytes: u64,
    pub allocated_vram_bytes: u64,
    pub reserved_vram_bytes: u64,
    pub peak_vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub peak_host_ram_bytes: u64,
}

impl MemoryTelemetry {
    /// Ratio of reserved-to-allocated VRAM (`>= 1.0`; `1.0` = zero pool fragmentation).
    #[must_use]
    pub fn fragmentation_ratio(&self) -> f64 {
        if self.allocated_vram_bytes == 0 {
            1.0
        } else {
            (self.reserved_vram_bytes.max(self.allocated_vram_bytes) as f64)
                / (self.allocated_vram_bytes as f64)
        }
    }

    /// Total tracked logical GPU footprint (`weights + grads + opt + acts + kv + scratch`).
    #[must_use]
    pub const fn logical_gpu_total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.gradients_bytes)
            .saturating_add(self.optimizer_bytes)
            .saturating_add(self.activations_bytes)
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.scratch_bytes)
    }
}

/// Model-agnostic Transformer memory shape descriptor used by [`MemoryPlanner`].
#[derive(Debug, Clone, Copy)]
pub struct TransformerMemorySpec {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub tie_embeddings: bool,
}

impl TransformerMemorySpec {
    /// Mathematical parameter count, saturated on unrepresentable input.
    #[must_use]
    pub const fn unique_params(&self) -> u64 {
        let d = self.d_model as u64;
        let q = (self.n_heads as u64).saturating_mul(self.head_dim as u64);
        let kv = (self.n_kv_heads as u64).saturating_mul(self.head_dim as u64);
        let embed = (self.vocab_size as u64).saturating_mul(d);
        let per_layer = d
            .saturating_mul(2)
            .saturating_add(q.saturating_mul(d).saturating_mul(2))
            .saturating_add(kv.saturating_mul(d).saturating_mul(2))
            .saturating_add((self.d_ff as u64).saturating_mul(d).saturating_mul(3));
        embed
            .saturating_add((self.n_layers as u64).saturating_mul(per_layer))
            .saturating_add(d)
            .saturating_add(if self.tie_embeddings { 0 } else { embed })
    }
}

/// Concrete adaptive allocation plan emitted by [`MemoryPlanner`].
#[derive(Debug, Clone)]
pub struct AllocationPlan {
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub effective_batch_size: usize,
    pub grad_ckpt_every_block: bool,
    pub grad_ckpt_every_n: usize,
    pub optimizer_8bit: bool,
    pub native_half_acts: bool,
    pub tiled_sram_attn: bool,
    pub estimated_vram_bytes: u64,
    pub budget_bytes: u64,
    pub fits_budget: bool,
    pub adjustments: Vec<String>,
}

/// Nominal initial host-side payload of one inference session. Counts the
/// preallocated KV data, recent-window tags, decode workspace, and initial
/// sampler capacities. Excludes model-shared storage, allocation metadata,
/// transient/dynamically grown prefill/penalty work, and GPU allocations.
/// This is a storage plan, not an operating-system process RSS bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceAllocationPlan {
    pub context_tokens: usize,
    pub kv_cache_bytes: usize,
    pub decode_scratch_bytes: usize,
    pub sampler_bytes: usize,
    pub total_initial_bytes: usize,
}

/// Nominal CPU batched projection workspace payload for one retained scratch.
/// Counts its nine FP32 vectors, not KV, score buffers, optional panel
/// workspace or allocator capacity rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillAllocationPlan {
    pub capacity_tokens: usize,
    pub batch_workspace_bytes: usize,
}

/// Conservative per-model CPU attention work-buffer pool quota. Includes the
/// idle cache and capacity for two complete groups of simultaneous worker
/// leases; not a reservation of OS pages or a global host memory limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionPoolPlan {
    pub max_cached_count: usize,
    pub max_cached_bytes: usize,
    pub max_worker_bytes: usize,
    pub one_dispatch_bytes: usize,
    pub max_total_bytes: usize,
}

/// Memory-budget-aware planner for NS Memory v3.
#[derive(Debug, Default)]
pub struct MemoryPlanner;

impl MemoryPlanner {
    /// Bounds scored attention's worker workspace at the effective model
    /// context and actual available CPU workers. Include one dequantized
    /// head even for dense KV so one plan covers all supported cache dtypes.
    pub fn plan_attention_pool(
        cfg: &ns_core::ModelConfig,
        threads: usize,
        max_cached_bytes: usize,
    ) -> Result<AttentionPoolPlan, ns_core::ModelError> {
        use ns_core::ModelError;
        cfg.validate()?;
        if threads == 0 {
            return Err(ModelError::InvalidConfig(
                "attention pool requires at least one worker".into(),
            ));
        }
        let overflow = || {
            ModelError::InvalidConfig("attention work-pool payload exceeds addressable size".into())
        };
        let workers = threads.min(cfg.n_heads);
        let span = cfg
            .sliding_window
            .map_or(cfg.max_seq_len, |w| cfg.max_seq_len.min(w.max(1)));
        let max_worker_bytes = span
            .checked_add(cfg.head_dim())
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(overflow)?;
        let one_dispatch_bytes = max_worker_bytes.checked_mul(workers).ok_or_else(overflow)?;
        let two_dispatch_bytes = one_dispatch_bytes.checked_mul(2).ok_or_else(overflow)?;
        // Keep the existing idle-cache ceiling. It is not additive to this
        // quota: idle payload may be evicted to admit active work.
        let max_total_bytes = max_cached_bytes.max(two_dispatch_bytes);
        if max_total_bytes > isize::MAX as usize {
            return Err(overflow());
        }
        Ok(AttentionPoolPlan {
            max_cached_count: workers,
            max_cached_bytes,
            max_worker_bytes,
            one_dispatch_bytes,
            max_total_bytes,
        })
    }

    /// Checked plan for the dynamically retained CPU prefill vectors.
    /// Single-token decode needs no batched workspace. Chunking bounds the
    /// largest reservation independently of prompt size.
    pub fn plan_prefill_workspace(
        cfg: &ns_core::ModelConfig,
        requested_tokens: usize,
        chunk_limit: usize,
    ) -> Result<PrefillAllocationPlan, ns_core::ModelError> {
        use ns_core::ModelError;
        cfg.validate()?;
        if chunk_limit == 0 {
            return Err(ModelError::InvalidConfig(
                "prefill chunk limit must be positive".into(),
            ));
        }
        let tokens = if requested_tokens <= 1 {
            0
        } else {
            requested_tokens.min(chunk_limit).min(cfg.max_seq_len)
        };
        let overflow =
            || ModelError::InvalidConfig("CPU prefill workspace exceeds addressable size".into());
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(overflow);
        let add = |a: usize, b: usize| a.checked_add(b).ok_or_else(overflow);
        let q = mul(cfg.n_heads, cfg.head_dim())?;
        let kv = mul(cfg.n_kv_heads, cfg.head_dim())?;
        let d = cfg.d_model;
        let per_token = [d, d, q, kv, kv, q, d, cfg.d_ff, cfg.d_ff]
            .into_iter()
            .try_fold(0usize, add)?;
        let bytes = mul(mul(tokens, per_token)?, std::mem::size_of::<f32>())?;
        if bytes > isize::MAX as usize {
            return Err(overflow());
        }
        Ok(PrefillAllocationPlan {
            capacity_tokens: tokens,
            batch_workspace_bytes: bytes,
        })
    }

    /// Compute the checked payload before any session buffer is allocated.
    /// The requested context is clipped only to the model's declared validated
    /// context, matching KvCache construction (not to a memory budget).
    pub fn plan_inference(
        cfg: &ns_core::ModelConfig,
        context_tokens: usize,
        dtype: ns_core::DType,
        recent_window: usize,
    ) -> Result<InferenceAllocationPlan, ns_core::ModelError> {
        use ns_core::{DType, ModelError};
        cfg.validate()?;
        let context = context_tokens.min(cfg.max_seq_len);
        if context == 0 {
            return Err(ModelError::InvalidConfig(
                "inference context must be positive".into(),
            ));
        }
        let overflow = || {
            ModelError::InvalidConfig(
                "inference allocation payload exceeds addressable size".into(),
            )
        };
        let add = |a: usize, b: usize| a.checked_add(b).ok_or_else(overflow);
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(overflow);

        let d = cfg.d_model;
        let hd = cfg.head_dim();
        let q = mul(cfg.n_heads, hd)?;
        let kv = mul(cfg.n_kv_heads, hd)?;
        let elems = mul(context, kv)?;
        let heads = mul(context, cfg.n_kv_heads)?;
        // Both K and V are stored. Quantized caches keep a scale per head
        // per token per K/V stream; Q4 packs two elements into one byte.
        let per_layer = match dtype {
            DType::F32 => mul(elems, 8)?,
            DType::F16 | DType::BF16 => mul(elems, 4)?,
            DType::Q8_0 => add(mul(elems, 2)?, mul(heads, 8)?)?,
            DType::Q4_0 => {
                if !hd.is_multiple_of(2) {
                    return Err(ModelError::InvalidConfig(
                        "Q4 KV-cache requires even head_dim".into(),
                    ));
                }
                add(elems, mul(heads, 8)?)?
            }
            _ => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported KV-cache dtype {dtype}"
                )));
            }
        };
        let recent = if dtype == DType::F32 {
            0
        } else {
            recent_window.min(context)
        };
        let recent_per_layer = mul(recent, add(mul(kv, 8)?, std::mem::size_of::<usize>())?)?;
        let kv_cache_bytes = mul(add(per_layer, recent_per_layer)?, cfg.n_layers)?;
        // Match DecodeScratch's x, xb, xb2, q, k, v, qk_tmp, att, hb, hb2,
        // logits in order, preserving head dimension overrides.
        let decode_elems = [
            d,
            d.max(q),
            d,
            q,
            kv,
            kv,
            hd,
            context,
            cfg.d_ff,
            cfg.d_ff,
            cfg.vocab_size,
        ]
        .into_iter()
        .try_fold(0usize, add)?;
        let decode_scratch_bytes = mul(decode_elems, std::mem::size_of::<f32>())?;
        // SamplingWorkspace: scores + candidate pairs + three u32 tables +
        // initial touched-index capacity (256). Capacity can grow at runtime.
        let sampler_per_vocab = std::mem::size_of::<f32>()
            + std::mem::size_of::<(usize, f32)>()
            + 3 * std::mem::size_of::<u32>();
        let sampler_bytes = add(
            mul(cfg.vocab_size, sampler_per_vocab)?,
            mul(256, std::mem::size_of::<usize>())?,
        )?;
        let total_initial_bytes = add(add(kv_cache_bytes, decode_scratch_bytes)?, sampler_bytes)?;
        // Individual Vec allocations are limited to isize::MAX bytes, and
        // no useful session can have a total initial payload larger than that.
        if total_initial_bytes > isize::MAX as usize {
            return Err(overflow());
        }
        Ok(InferenceAllocationPlan {
            context_tokens: context,
            kv_cache_bytes,
            decode_scratch_bytes,
            sampler_bytes,
            total_initial_bytes,
        })
    }

    /// Estimates logical training VRAM, saturating to `u64::MAX` on overflow (native 2B half activations,
    /// O(S) SRAM-Tiled Attention, chunked CE, and 2.03 B/param `AdamW8` vs 8 B/param FP32 `AdamW`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_training_vram_bytes(
        spec: &TransformerMemorySpec,
        native_half: bool,
        tiled_sram_attn: bool,
        optimizer_8bit: bool,
        micro_batch_size: usize,
        seq_len: usize,
        grad_ckpt_every_block: bool,
        grad_ckpt_every_n: usize,
        ce_chunk_size: usize,
        reserve_bytes: u64,
    ) -> u64 {
        // A shape or intermediate count that does not fit u64 must never
        // wrap into an apparently affordable plan. Keep normal-case arithmetic
        // identical in debug and release. This is not a measured physical peak.
        let sum = |terms: &[u64]| terms.iter().copied().try_fold(0u64, u64::checked_add);
        let product = |terms: &[u64]| terms.iter().copied().try_fold(1u64, u64::checked_mul);
        let estimate = || -> Option<u64> {
            let p = spec.unique_params();
            let d = spec.d_model as u64;
            let qd = product(&[spec.n_heads as u64, spec.head_dim as u64])?;
            let kvd = product(&[spec.n_kv_heads as u64, spec.head_dim as u64])?;
            let ff = spec.d_ff as u64;
            let v = spec.vocab_size as u64;
            let layers = spec.n_layers as u64;
            let mb = micro_batch_size.max(1) as u64;
            let seq = seq_len.max(1) as u64;
            let tokens = product(&[mb, seq])?;
            let ab = if native_half { 2 } else { 4 };

            let master = p.checked_mul(4)?;
            let half = if native_half { p.checked_mul(2)? } else { 0 };
            let grads = master;
            let opt = if optimizer_8bit {
                sum(&[
                    p.checked_mul(2)?,
                    p.div_ceil(256).checked_mul(8)?,
                    product(&[sum(&[layers, layers, 1])?, d, 6])?,
                ])?
            } else {
                p.checked_mul(8)?
            };
            // CUDA's LayerActSlot owns native x_norm, q, k, v, attn_out,
            // ffn_norm, gate, up and (unless recomputed) swiglu_out; h1, rstd1,
            // rstd2 and attention lse always remain FP32. Count the retained
            // SwiGLU output for a conservative slot estimate.
            let slot_fp32 = sum(&[d, spec.n_heads as u64, 2])?.checked_mul(4)?;
            let full_native = sum(&[d, d, qd, qd, kvd, kvd, ff, ff, ff])?.checked_mul(ab)?;
            let slot_per_token = sum(&[slot_fp32, full_native])?;

            // EveryNBlocks retains zero-based layers 0, N, 2N, ... and only
            // needs one shared recomputation slot if any layer is discarded.
            let retained = if grad_ckpt_every_block {
                0
            } else if grad_ckpt_every_n > 1 {
                layers.div_ceil(grad_ckpt_every_n as u64)
            } else {
                layers
            };
            let slots = retained.checked_add(u64::from(retained < layers))?;
            // layer_x_in allocates L+1 FP32 residual buffers regardless of
            // checkpoint policy; final_norm_out and final_rstd are separate.
            let residuals = product(&[layers.checked_add(1)?, d, 4])?;
            let final_norm = d.checked_mul(ab)?.checked_add(4)?;
            let saved = product(&[
                tokens,
                sum(&[residuals, slots.checked_mul(slot_per_token)?, final_norm])?,
            ])?;
            let ce = product(&[
                (ce_chunk_size as u64).min(tokens),
                v,
                if native_half { 6 } else { 4 },
            ])?;
            let attention = if tiled_sram_attn && native_half {
                product(&[tokens, sum(&[qd, kvd, kvd])?, 4])?
            } else if !tiled_sram_attn {
                let batch_chunk = if seq <= 512 { mb } else { mb.clamp(1, 2) };
                product(&[batch_chunk, spec.n_heads as u64, seq, seq, ab, 2])?
            } else {
                0
            };
            let backward = product(&[tokens, sum(&[d.checked_mul(4)?, full_native])?])?;
            sum(&[
                master,
                half,
                grads,
                opt,
                saved,
                ce,
                backward,
                attention,
                reserve_bytes,
            ])
        };
        estimate().unwrap_or(u64::MAX)
    }

    /// Adapts gradient checkpointing, micro-batch size (preserving effective batch size via
    /// `grad_accum_steps`), and optional 8-bit AdamW to fit the estimated device payload
    /// within the VRAM budget. This is not a measured physical peak or a host RAM ceiling.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn plan_training(
        spec: &TransformerMemorySpec,
        native_half: bool,
        tiled_sram_attn: bool,
        requested_opt_8bit: bool,
        allow_auto_opt_8bit: bool,
        requested_mb: usize,
        requested_ga: usize,
        seq_len: usize,
        requested_ckpt_every: bool,
        requested_ckpt_n: usize,
        ce_chunk_size: usize,
        budget: MemoryBudget,
    ) -> AllocationPlan {
        let budget_bytes = budget.vram_budget_bytes.unwrap_or(u64::MAX);
        let mut mb = requested_mb.max(1);
        let mut ga = requested_ga.max(1);
        let mut ckpt_every = requested_ckpt_every;
        let mut ckpt_n = requested_ckpt_n;
        let mut opt_8bit = requested_opt_8bit;
        let mut adjustments = Vec::new();
        let Some(eff_batch) = mb.checked_mul(ga) else {
            // No pair can preserve an unrepresentable requested effective batch.
            return AllocationPlan {
                micro_batch_size: mb,
                grad_accum_steps: ga,
                effective_batch_size: usize::MAX,
                grad_ckpt_every_block: ckpt_every,
                grad_ckpt_every_n: ckpt_n,
                optimizer_8bit: opt_8bit,
                native_half_acts: native_half,
                tiled_sram_attn,
                estimated_vram_bytes: u64::MAX,
                budget_bytes,
                fits_budget: false,
                adjustments: vec!["requested effective batch size overflows usize".into()],
            };
        };
        let fits = |estimate| estimate != u64::MAX && estimate <= budget_bytes;

        let eval = |mb: usize, ckpt_e: bool, ckpt_n: usize, o8: bool| {
            Self::estimate_training_vram_bytes(
                spec,
                native_half,
                tiled_sram_attn,
                o8,
                mb,
                seq_len,
                ckpt_e,
                ckpt_n,
                ce_chunk_size,
                budget.reserve_vram_bytes,
            )
        };

        let mut est = eval(mb, ckpt_every, ckpt_n, opt_8bit);

        // Step 1: Enable selective or full gradient checkpointing if over budget
        if !fits(est) && !ckpt_every {
            if ckpt_n <= 1 {
                let est_n2 = eval(mb, false, 2, opt_8bit);
                if fits(est_n2) {
                    ckpt_n = 2;
                    est = est_n2;
                    adjustments
                        .push("enabled selective GradientCheckpointing(every 2 blocks)".into());
                } else {
                    ckpt_every = true;
                    ckpt_n = 1;
                    est = eval(mb, ckpt_every, ckpt_n, opt_8bit);
                    adjustments.push("enabled full GradientCheckpointing(EveryBlock)".into());
                }
            } else {
                ckpt_every = true;
                ckpt_n = 1;
                est = eval(mb, ckpt_every, ckpt_n, opt_8bit);
                adjustments.push("escalated to full GradientCheckpointing(EveryBlock)".into());
            }
        }

        // Step 2: Optionally switch to 8-bit AdamW if allowed and still over budget
        if !fits(est) && !opt_8bit && allow_auto_opt_8bit {
            opt_8bit = true;
            est = eval(mb, ckpt_every, ckpt_n, opt_8bit);
            adjustments.push("enabled block-wise 8-bit AdamW8 (-74% optimizer VRAM)".into());
        }

        // Step 3: Reduce micro_batch_size while preserving effective_batch_size via grad_accum
        while !fits(est) && mb > 1 {
            // Choose an exact divisor at or below half; ceil division changed
            // the effective batch and therefore the training workload on odd sizes.
            let (mut a, mut b) = (eff_batch, mb / 2);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            mb = a;
            ga = eff_batch / mb;
            est = eval(mb, ckpt_every, ckpt_n, opt_8bit);
            adjustments.push(format!(
                "auto-scaled micro_batch={mb}, grad_accum={ga} (preserving effective batch {eff_batch})"
            ));
        }

        AllocationPlan {
            micro_batch_size: mb,
            grad_accum_steps: ga,
            effective_batch_size: eff_batch,
            grad_ckpt_every_block: ckpt_every,
            grad_ckpt_every_n: ckpt_n,
            optimizer_8bit: opt_8bit,
            native_half_acts: native_half,
            tiled_sram_attn,
            estimated_vram_bytes: est,
            budget_bytes,
            fits_budget: fits(est),
            adjustments,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_payload_accounts_for_quantized_scales_and_recent_ring() {
        use ns_core::{DType, ModelConfig};
        let cfg = ModelConfig {
            vocab_size: 128,
            d_model: 256,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 512,
            max_seq_len: 128,
            ..ModelConfig::default()
        };
        let ctx = 64;
        let ring = 7;
        let f32_plan = MemoryPlanner::plan_inference(&cfg, ctx, DType::F32, ring).unwrap();
        let f16_plan = MemoryPlanner::plan_inference(&cfg, ctx, DType::F16, ring).unwrap();
        let bf16_plan = MemoryPlanner::plan_inference(&cfg, ctx, DType::BF16, ring).unwrap();
        let q8_plan = MemoryPlanner::plan_inference(&cfg, ctx, DType::Q8_0, ring).unwrap();
        let q4_plan = MemoryPlanner::plan_inference(&cfg, ctx, DType::Q4_0, ring).unwrap();
        let kv = cfg.kv_dim();
        let layers = cfg.n_layers;
        let tag_bytes = std::mem::size_of::<usize>();
        let recent = layers * ring * (8 * kv + tag_bytes);
        assert_eq!(f32_plan.kv_cache_bytes, layers * ctx * kv * 8);
        assert_eq!(f16_plan.kv_cache_bytes, layers * ctx * kv * 4 + recent);
        assert_eq!(bf16_plan, f16_plan);
        assert_eq!(
            q8_plan.kv_cache_bytes,
            layers * ctx * (2 * kv + 8 * cfg.n_kv_heads) + recent
        );
        assert_eq!(
            q4_plan.kv_cache_bytes,
            layers * ctx * (kv + 8 * cfg.n_kv_heads) + recent
        );
        assert!(q4_plan.total_initial_bytes < q8_plan.total_initial_bytes);
        assert!(q8_plan.total_initial_bytes < f16_plan.total_initial_bytes);
        assert!(f16_plan.total_initial_bytes < f32_plan.total_initial_bytes);
        for plan in [f32_plan, f16_plan, q8_plan, q4_plan] {
            assert_eq!(
                plan.total_initial_bytes,
                plan.kv_cache_bytes + plan.decode_scratch_bytes + plan.sampler_bytes
            );
        }
    }

    #[test]
    fn inference_plan_rejects_overflow_and_zero_context_before_allocation() {
        use ns_core::{DType, ModelConfig};
        let cfg = ModelConfig {
            max_seq_len: usize::MAX,
            ..ModelConfig::default()
        };
        assert!(MemoryPlanner::plan_inference(&cfg, usize::MAX, DType::F32, 0).is_err());
        assert!(MemoryPlanner::plan_inference(&cfg, 0, DType::F16, 0).is_err());
        let plan = MemoryPlanner::plan_inference(&cfg, 8, DType::Q4_0, usize::MAX).unwrap();
        let clamped = MemoryPlanner::plan_inference(&cfg, 8, DType::Q4_0, 8).unwrap();
        assert_eq!(plan, clamped);
    }

    fn rustai_100m_spec() -> TransformerMemorySpec {
        TransformerMemorySpec {
            vocab_size: 16384,
            d_model: 768,
            n_layers: 16,
            n_heads: 12,
            n_kv_heads: 4,
            head_dim: 64,
            d_ff: 2048,
            tie_embeddings: true,
        }
    }

    fn activation_fixture(n_layers: usize) -> TransformerMemorySpec {
        TransformerMemorySpec {
            vocab_size: 128,
            d_model: 32,
            n_layers,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            d_ff: 64,
            tie_embeddings: true,
        }
    }

    #[test]
    fn training_estimate_matches_cuda_retained_and_recompute_slots() {
        // Independent expected bytes for 3 * 7 tokens, CE chunk 4,
        // AdamW, 16 KiB reserve, retained SwiGLU and tiled attention.
        // For 5 layers, the per-slot native-half payload is 17,976 B,
        // six FP32 residuals total 16,128 B and final norm is 1,428 B.
        // FP32 slot payload is 32,760 B, final norm is 2,772 B.
        // Unchanged other estimated categories total 951,808 / 859,136 B.
        // N2 retains layers 0,2,4 plus one recompute slot (not 2+1).
        let estimate = |layers, half, every_block, n| {
            MemoryPlanner::estimate_training_vram_bytes(
                &activation_fixture(layers),
                half,
                true,
                false,
                3,
                7,
                every_block,
                n,
                4,
                16384,
            )
        };
        for (every_block, n, half_total, fp32_total) in [
            (false, 0, 1_059_244, 1_041_836),
            (false, 1, 1_059_244, 1_041_836),
            (false, 2, 1_041_268, 1_009_076),
            (false, 3, 1_023_292, 976_316),
            (false, 8, 1_005_316, 943_556),
            (true, 1, 987_340, 910_796),
        ] {
            assert_eq!(estimate(5, true, every_block, n), half_total);
            assert_eq!(estimate(5, false, every_block, n), fp32_total);
        }

        // A single layer is retained under any EveryN policy, so no
        // recompute slot exists. EveryBlock has one recompute slot instead.
        for (every_block, n) in [(false, 0), (false, 1), (false, 8), (true, 1)] {
            assert_eq!(estimate(1, true, every_block, n), 308_428);
            assert_eq!(estimate(1, false, every_block, n), 306_124);
        }
    }

    #[test]
    fn odd_layer_plan_adapts_when_old_estimate_would_admit() {
        // Old floor-based N2 estimate was 1,021,864 B; the actual slot
        // allocation shape raises the estimate to 1,041,268 B. The limit
        // sits between them: don't silently keep the original policy.
        let limit = 1_030_000;
        let spec = activation_fixture(5);
        let plan = MemoryPlanner::plan_training(
            &spec,
            true,
            true,
            false,
            false,
            3,
            2,
            7,
            false,
            2,
            4,
            MemoryBudget {
                vram_budget_bytes: Some(limit),
                reserve_vram_bytes: 16384,
                ..Default::default()
            },
        );
        assert!(plan.fits_budget);
        assert!(plan.grad_ckpt_every_block);
        assert_eq!(plan.estimated_vram_bytes, 987_340);
        assert_eq!(plan.micro_batch_size, 3);
        assert_eq!(plan.grad_accum_steps, 2);
        assert_eq!(plan.effective_batch_size, 6);
        assert!(!plan.adjustments.is_empty());
    }

    #[test]
    fn overflows_never_look_affordable_with_an_unbounded_budget() {
        let huge = TransformerMemorySpec {
            d_model: usize::MAX,
            d_ff: usize::MAX,
            n_layers: usize::MAX,
            ..rustai_100m_spec()
        };
        let plan = MemoryPlanner::plan_training(
            &huge,
            true,
            true,
            false,
            true,
            1,
            1,
            1024,
            true,
            1,
            256,
            MemoryBudget::default(),
        );
        assert_eq!(huge.unique_params(), u64::MAX);
        assert_eq!(plan.estimated_vram_bytes, u64::MAX);
        assert!(!plan.fits_budget);

        let bad_batch = MemoryPlanner::plan_training(
            &rustai_100m_spec(),
            false,
            true,
            false,
            true,
            usize::MAX,
            2,
            128,
            false,
            1,
            128,
            MemoryBudget::default(),
        );
        assert!(!bad_batch.fits_budget);
        assert!(
            bad_batch
                .adjustments
                .iter()
                .any(|msg| msg.contains("effective batch"))
        );
    }

    #[test]
    fn adaptive_plan_preserves_exact_odd_effective_batch() {
        let spec = rustai_100m_spec();
        let limit = MemoryPlanner::estimate_training_vram_bytes(
            &spec, true, true, false, 2, 64, true, 1, 32, 0,
        );
        let make_plan = |mb, ga| {
            MemoryPlanner::plan_training(
                &spec,
                true,
                true,
                false,
                false,
                mb,
                ga,
                64,
                true,
                1,
                32,
                MemoryBudget {
                    vram_budget_bytes: Some(limit),
                    reserve_vram_bytes: 0,
                    ..Default::default()
                },
            )
        };
        assert!(make_plan(2, 1).fits_budget);
        for (requested_mb, requested_ga) in [(5, 1), (5, 2), (6, 3)] {
            let plan = make_plan(requested_mb, requested_ga);
            assert!(plan.fits_budget && plan.micro_batch_size < requested_mb);
            assert_eq!(
                plan.micro_batch_size * plan.grad_accum_steps,
                requested_mb * requested_ga
            );
            assert_eq!(plan.effective_batch_size, requested_mb * requested_ga);
        }
    }

    #[test]
    fn training_estimate_handles_overflow_in_quadratic_attention_and_reserve() {
        let spec = rustai_100m_spec();
        assert_eq!(
            MemoryPlanner::estimate_training_vram_bytes(
                &spec,
                false,
                false,
                false,
                1,
                usize::MAX,
                false,
                1,
                1,
                0,
            ),
            u64::MAX
        );
        assert_eq!(
            MemoryPlanner::estimate_training_vram_bytes(
                &spec,
                true,
                true,
                true,
                1,
                64,
                true,
                1,
                32,
                u64::MAX,
            ),
            u64::MAX
        );
    }

    #[test]
    fn memory_planner_auto_adapts_for_tight_vram_budget() {
        let spec = rustai_100m_spec();
        // Tight 2.2 GiB VRAM budget for RustAI-100M 4x1024 -> planner auto-enables ckpt + AdamW8!
        let budget = MemoryBudget {
            vram_budget_bytes: Some(2200 * 1024 * 1024),
            ram_budget_bytes: None,
            reserve_vram_bytes: 256 * 1024 * 1024,
            strict_enforcement: true,
        };
        let plan = MemoryPlanner::plan_training(
            &spec, true, true, false, true, 4, 8, 1024, false, 0, 256, budget,
        );
        assert!(plan.fits_budget, "plan should fit 2.2 GiB: {plan:?}");
        assert!(plan.grad_ckpt_every_block);
        assert!(plan.optimizer_8bit);
        assert!(plan.effective_batch_size >= 32);
        assert!(!plan.adjustments.is_empty());
    }
}
