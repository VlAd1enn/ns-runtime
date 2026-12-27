//! Independent inference `Session` with isolated KV-cache, zero-alloc decode workspace,
//! streaming callbacks, cooperative cancellation, and built-in profiling.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nc_attention::KvCache;
use nc_core::{DType, GenerationConfig, ModelArchitecture, RuntimeError};
use nc_memory::{
    InferenceAllocationPlan, MemoryCategory, MemoryPlanner, MemoryTracker, process_memory_info,
};
#[cfg(feature = "cuda")]
use nc_model::GpuSessionState;
use nc_model::{DecodeScratch, PrefillScratch, transformer::PREFILL_CHUNK_SIZE};
use nc_profiler::{OpKind, Profiler};
use nc_sampling::{SamplerRng, SamplingWorkspace, StopSequenceFilter};
use nc_tokenizer::{PromptMode, StreamingDetokenizer, Tokenizer};

use crate::model::Model;

/// Thread-safe cooperative cancellation handle for in-flight generation.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Creates a new non-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation to any session observing this token.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns true if cancellation was requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Measured performance and resource statistics for one generation call.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub overall_tok_per_sec: f64,
    pub kv_cache_bytes: usize,
    pub peak_ram_bytes: u64,
    pub peak_vram_bytes: u64,
}

/// Result returned by [`Session::generate`] and streaming generation methods.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub logprobs: Vec<f32>,
    pub eos_stopped: bool,
    pub cancelled: bool,
    pub stats: GenerationStats,
}

/// Stateful, isolated inference session holding its own KV-cache, scratchpad, sampler,
/// profiler, and multi-turn conversation history.
#[derive(Debug)]
pub struct Session {
    model: Model,
    kv_cache: KvCache,
    decode_scratch: DecodeScratch,
    prefill_scratch: PrefillScratch,
    #[cfg(feature = "cuda")]
    gpu_state: Option<GpuSessionState>,
    sampling_ws: SamplingWorkspace,
    profiler: Profiler,
    turns: Vec<(String, String)>,
    memory: Arc<MemoryTracker>,
    tracked_kv_bytes: usize,
    tracked_ws_bytes: usize,
    // Opt-in, private and budget-admitted: IDs of completed batched prefill
    // chunks only, never hypothetical/generated or uncommitted history.
    private_prefix: Option<Vec<u32>>,
    reused_prefix_tokens: usize,
}

impl Session {
    /// Inspect initial host buffer payload without allocating a session. The
    /// configured context/dtype are respected; no budget-driven shrink occurs.
    pub fn planned_initial_allocation(
        model: &Model,
    ) -> Result<InferenceAllocationPlan, RuntimeError> {
        let cfg = model.config();
        let rt = model.runtime_config();
        // Default context cap avoids allocating gigabytes of KV-cache on 32k/128k models unless requested.
        let default_ctx = cfg.max_seq_len.min(4096);
        let max_ctx = rt
            .max_context_override
            .map_or(default_ctx, |o| o.min(cfg.max_seq_len));
        Ok(MemoryPlanner::plan_inference(
            cfg,
            max_ctx,
            rt.kv_cache_dtype,
            rt.kv_recent_window,
        )?)
    }

    /// Creates a new isolated session referencing shared immutable weights of `model`.
    ///
    /// If max_memory_bytes is set, reject before allocation when the model's
    /// tracked initial host payload plus this session would exceed it. All
    /// sessions sharing a Model participate in serialized initial admissions.
    /// Optional CPU NCM panel workspace is admitted separately and charged to
    /// the same payload cap; default adaptive mode falls back when it will not fit.
    /// This soft cap does not cover OS allocator overhead, shared RoPE, dynamic
    /// prefill/penalty work (including the bounded shared prefill pool), GPU buffers, or other processes.
    pub fn new(model: &Model) -> Result<Self, RuntimeError> {
        // A 512 KiB panel is worthwhile for the verified native packed formats.
        // Default is adaptive: keep baseline when unsupported or budget would
        // be exceeded. The explicit switch is retained for reproducible A/B.
        // GGUF remains explicitly opt-in, independently of native NCM defaults.
        if model.transformer().weights().format_name() == "GGUF"
            && std::env::var_os("NC_EXPERIMENTAL_GGUF_PREFILL_PANELS").is_some_and(|v| v == "1")
        {
            return Self::new_with_gguf_quant_panel_workspace(model, 4 * 1024 * 1024);
        }
        match std::env::var_os("NC_EXPERIMENTAL_NCM_PREFILL_PANELS") {
            Some(v) if v == "1" => Self::new_impl(model, Some(512 * 1024), true, false),
            Some(_) => Self::new_impl(model, None, false, false),
            None => Self::new_impl(model, Some(512 * 1024), false, false),
        }
    }

    /// Explicit opt-in CPU NCM prefill workspace, admitted and tracked in
    /// addition to the base session. Unsupported backends/formats retain the
    /// ordinary prefill path. Budget refusal on supported NCM is returned.
    pub fn new_with_quant_panel_workspace(
        model: &Model,
        bytes: usize,
    ) -> Result<Self, RuntimeError> {
        Self::new_impl(model, Some(bytes), true, false)
    }

    /// Explicit experimental GGUF CPU prefill panel workspace. The supported
    /// formats use the same serialized payload cap as existing session state.
    /// A supported explicit request fails when the allocation cannot be admitted.
    pub fn new_with_gguf_quant_panel_workspace(
        model: &Model,
        bytes: usize,
    ) -> Result<Self, RuntimeError> {
        Self::new_impl(model, Some(bytes), true, true)
    }

    /// Force the reference prefill workspace regardless of environment.
    pub fn new_without_quant_panel_workspace(model: &Model) -> Result<Self, RuntimeError> {
        Self::new_impl(model, None, false, false)
    }

    fn new_impl(
        model: &Model,
        panel_request: Option<usize>,
        panel_required: bool,
        gguf_panel: bool,
    ) -> Result<Self, RuntimeError> {
        let cfg = model.config();
        let rt = model.runtime_config();
        let plan = Self::planned_initial_allocation(model)?;
        let max_ctx = plan.context_tokens;
        let _admission = model.lock_session_admission();
        let memory = Arc::clone(model.memory_tracker());
        let live_before = memory.snapshot().total_live_bytes;
        let check_payload = |additional| {
            let requested_bytes =
                live_before
                    .checked_add(additional)
                    .ok_or(RuntimeError::MemoryLimitExceeded {
                        requested_bytes: usize::MAX,
                        limit_bytes: rt.max_memory_bytes.unwrap_or(usize::MAX),
                    })?;
            if let Some(limit_bytes) = rt.max_memory_bytes
                && requested_bytes > limit_bytes
            {
                return Err(RuntimeError::MemoryLimitExceeded {
                    requested_bytes,
                    limit_bytes,
                });
            }
            Ok(())
        };
        check_payload(plan.total_initial_bytes)?;

        let kv_cache =
            KvCache::new_with_recent_window(cfg, max_ctx, rt.kv_cache_dtype, rt.kv_recent_window)?;
        let decode_scratch = DecodeScratch::new(cfg, max_ctx);
        let mut prefill_scratch = PrefillScratch::default();
        #[cfg(feature = "cuda")]
        let gpu_state = match model.gpu_weights() {
            Some(gw) => Some(GpuSessionState::new_with_kv_dtype(
                Arc::clone(gw),
                cfg,
                max_ctx,
                rt.kv_cache_dtype,
            )?),
            None => None,
        };
        let sampling_ws = SamplingWorkspace::new(cfg.vocab_size);
        let profiler = if rt.enable_profiling {
            Profiler::enabled(cfg.n_layers, false)
        } else {
            Profiler::disabled()
        };

        let kv_bytes = kv_cache.memory_bytes();
        let mut ws_bytes = decode_scratch
            .memory_bytes()
            .checked_add(sampling_ws.memory_bytes())
            .ok_or(RuntimeError::MemoryLimitExceeded {
                requested_bytes: usize::MAX,
                limit_bytes: rt.max_memory_bytes.unwrap_or(usize::MAX),
            })?;
        // Cross-check actual initial vector capacities before publishing the
        // session; this also handles allocator-specific capacity rounding.
        let actual_bytes =
            kv_bytes
                .checked_add(ws_bytes)
                .ok_or(RuntimeError::MemoryLimitExceeded {
                    requested_bytes: usize::MAX,
                    limit_bytes: rt.max_memory_bytes.unwrap_or(usize::MAX),
                })?;
        check_payload(actual_bytes)?;
        let cpu_runtime = {
            #[cfg(feature = "cuda")]
            {
                gpu_state.is_none()
            }
            #[cfg(not(feature = "cuda"))]
            {
                true
            }
        };
        let weights = model.transformer().weights();
        let supports_panel = if gguf_panel {
            weights.format_name() == "GGUF"
                && matches!(
                    weights.primary_dtype(),
                    DType::GgufQ5_0 | DType::GgufQ4K | DType::GgufQ6K | DType::GgufQ8_0
                )
        } else {
            weights.format_name() == "NCM1"
                && (panel_required || matches!(weights.primary_dtype(), DType::Q6_0 | DType::Q8_0))
        };
        if let Some(bytes) = panel_request
            && cpu_runtime
            && supports_panel
        {
            let admission = |additional| {
                check_payload(actual_bytes.checked_add(additional).ok_or(
                    RuntimeError::MemoryLimitExceeded {
                        requested_bytes: usize::MAX,
                        limit_bytes: rt.max_memory_bytes.unwrap_or(usize::MAX),
                    },
                )?)
            };
            let outcome = admission(bytes)
                .and_then(|_| {
                    if gguf_panel {
                        prefill_scratch.enable_gguf_quant_panel_prefill(bytes)
                    } else {
                        prefill_scratch.enable_quant_panel_prefill(bytes)
                    }
                })
                .and_then(|_| admission(prefill_scratch.quant_panel_bytes()));
            if let Err(e) = outcome {
                if panel_required {
                    return Err(e);
                }
                prefill_scratch.disable_quant_panel_prefill();
            } else {
                ws_bytes = ws_bytes
                    .checked_add(prefill_scratch.quant_panel_bytes())
                    .ok_or(RuntimeError::MemoryLimitExceeded {
                        requested_bytes: usize::MAX,
                        limit_bytes: rt.max_memory_bytes.unwrap_or(usize::MAX),
                    })?;
            }
        }
        memory.try_record_allocations(
            &[
                (MemoryCategory::KvCache, kv_bytes),
                (MemoryCategory::Workspace, ws_bytes),
            ],
            rt.max_memory_bytes,
        )?;

        Ok(Self {
            model: model.clone(),
            kv_cache,
            decode_scratch,
            prefill_scratch,
            #[cfg(feature = "cuda")]
            gpu_state,
            sampling_ws,
            profiler,
            turns: Vec::new(),
            memory,
            tracked_kv_bytes: kv_bytes,
            tracked_ws_bytes: ws_bytes,
            private_prefix: None,
            reused_prefix_tokens: 0,
        })
    }

    /// Optional CPU quantized prefill panel workspace bytes charged to this session.
    #[must_use]
    pub fn quant_panel_prefill_bytes(&self) -> usize {
        self.prefill_scratch.quant_panel_bytes()
    }

    /// Number of actual supported prefill projections dispatched via panels.
    #[must_use]
    pub fn quant_panel_prefill_calls(&self) -> usize {
        self.prefill_scratch.quant_panel_calls()
    }

    /// Lazily enable reuse of complete, exactly matching CPU prefill chunks.
    ///
    /// The cache is private to this immutable model/session, never shared across
    /// users or models. Admission failure or any unvalidated backend/configuration
    /// leaves full prefill available. Additional retained token IDs are charged to
    /// the existing shared model memory budget as workspace.
    #[must_use]
    pub fn enable_private_prefix_cache(&mut self) -> bool {
        if self.private_prefix.is_some() {
            return true;
        }
        let cfg = self.model.config();
        let weights = self.model.transformer().weights();
        #[cfg(feature = "cuda")]
        if self.gpu_state.is_some() {
            return false;
        }
        if cfg.architecture != ModelArchitecture::RustAi
            || weights.primary_dtype() != DType::F32
            || weights.embedding_dtype() != DType::F32
            || self.kv_cache.dtype() != DType::F32
            || self.kv_cache.recent_window() != 0
            || cfg.sliding_window.is_some()
            || cfg.rope_scaling_factor != 1.0
            || self.model.context_extension_policy().is_some()
        {
            return false;
        }
        // Keep metadata modest even when explicitly using a huge context. A
        // reusable hit must leave at least two fresh tokens for batched prefill.
        let capacity = self.max_context().saturating_sub(2).min(4096) / PREFILL_CHUNK_SIZE
            * PREFILL_CHUNK_SIZE;
        if capacity == 0 {
            return false;
        }
        let _admission = self.model.lock_session_admission();
        let limit = self
            .model
            .runtime_config()
            .max_memory_bytes
            .unwrap_or(usize::MAX);
        let live = self.memory.snapshot().total_live_bytes;
        let admitted = |bytes: usize| live.checked_add(bytes).is_some_and(|sum| sum <= limit);
        if !admitted(capacity * size_of::<u32>()) {
            return false;
        }
        let mut ids = Vec::new();
        if ids.try_reserve_exact(capacity).is_err() {
            return false;
        }
        let Some(bytes) = ids.capacity().checked_mul(size_of::<u32>()) else {
            return false;
        };
        let Some(workspace) = self.tracked_ws_bytes.checked_add(bytes) else {
            return false;
        };
        if !admitted(bytes) {
            return false;
        }
        if self
            .memory
            .try_record_allocations(&[(MemoryCategory::Workspace, bytes)], Some(limit))
            .is_err()
        {
            return false;
        }
        self.tracked_ws_bytes = workspace;
        self.private_prefix = Some(ids);
        true
    }

    /// Discard eligibility to reuse any previous work, retaining the admitted
    /// metadata allocation. The next prompt starts with a full cache reset.
    /// Call on rejected turns (including a late cancellation) before accepting
    /// further work. Does not alter stored turns or other sessions.
    pub fn invalidate_private_prefix_cache(&mut self) {
        if let Some(ids) = self.private_prefix.as_mut() {
            ids.clear();
        }
        self.reused_prefix_tokens = 0;
    }

    /// Exact number of tokens whose prefill was skipped on the last successful
    /// opted-in prompt. Reset on unrelated/raw forward operations or rejection.
    #[must_use]
    pub const fn last_reused_prefix_tokens(&self) -> usize {
        self.reused_prefix_tokens
    }

    /// Admit the retained CPU prefill vectors before mutating KV or prompt
    /// history. Model admission serializes growth across shared sessions;
    /// the tracker lock is scoped to metadata transactions, not allocations.
    fn admit_cpu_prefill(&mut self, tokens: usize) -> Result<(), RuntimeError> {
        if tokens <= 1
            || tokens.min(PREFILL_CHUNK_SIZE) <= self.prefill_scratch.batch_capacity_tokens()
        {
            return Ok(());
        }
        let cfg = self.model.config();
        let plan = MemoryPlanner::plan_prefill_workspace(cfg, tokens, PREFILL_CHUNK_SIZE)?;
        let _admission = self.model.lock_session_admission();
        let old = self.prefill_scratch.batch_workspace_bytes();
        let base = self.tracked_ws_bytes.checked_sub(old).ok_or_else(|| {
            RuntimeError::InvalidConfig("prefill workspace accounting invariant".into())
        })?;
        let limit = self.model.runtime_config().max_memory_bytes;
        // Reserve the planned delta before growth; keep charge for the old
        // vectors until prepare drops them. New vectors never coexist with
        // the old batch; optional panel storage is already counted in base.
        let delta = plan.batch_workspace_bytes.saturating_sub(old);
        let mut charged = old
            .checked_add(delta)
            .ok_or(nc_core::TensorError::SizeOverflow)?;
        self.memory
            .try_record_allocations(&[(MemoryCategory::Workspace, delta)], limit)?;
        let prepared = self
            .prefill_scratch
            .prepare_batch_capacity(cfg, plan.capacity_tokens);
        let actual = self.prefill_scratch.batch_workspace_bytes();
        if let Err(error) = prepared {
            // A failed new allocation drops its local partial vectors. If a
            // validation error occurred before clearing, old capacity may remain.
            if actual > charged {
                self.prefill_scratch.clear_batch_workspace();
                self.memory.record_free(MemoryCategory::Workspace, charged);
                self.tracked_ws_bytes = base;
            } else {
                self.memory
                    .record_free(MemoryCategory::Workspace, charged - actual);
                self.tracked_ws_bytes = base + actual;
            }
            return Err(error);
        }
        if actual > charged {
            // Allocator-specific Vec capacity rounding: admit the actual
            // retained payload before exposing it; on refusal drop the new batch.
            let extra = actual - charged;
            if let Err(error) = self
                .memory
                .try_record_allocations(&[(MemoryCategory::Workspace, extra)], limit)
            {
                self.prefill_scratch.clear_batch_workspace();
                self.memory.record_free(MemoryCategory::Workspace, charged);
                self.tracked_ws_bytes = base;
                return Err(error.into());
            }
            charged = actual;
        }
        // Given coherent tracker totals, base + actual must fit; retain a
        // checked failure cleanup rather than trusting that invariant blindly.
        let Some(workspace) = base.checked_add(actual) else {
            self.prefill_scratch.clear_batch_workspace();
            self.memory.record_free(MemoryCategory::Workspace, charged);
            self.tracked_ws_bytes = base;
            return Err(nc_core::TensorError::SizeOverflow.into());
        };
        self.memory
            .record_free(MemoryCategory::Workspace, charged - actual);
        self.tracked_ws_bytes = workspace;
        Ok(())
    }

    fn prefill_prompt_with_prefix(&mut self, prompt: &[u32]) -> Result<usize, RuntimeError> {
        // Preserve the fresh prefill's chunk shapes even when a short exact
        // prefix is available. A lone suffix token would use GEMV rather than
        // the trailing batched GEMM used in a full multi-token prefill.
        let matched = self.private_prefix.as_ref().map_or(0, |ids| {
            ids.iter().zip(prompt).take_while(|(a, b)| a == b).count()
        });
        let reused = matched
            .min(self.kv_cache.seq_len())
            .min(prompt.len().saturating_sub(2))
            / PREFILL_CHUNK_SIZE
            * PREFILL_CHUNK_SIZE;

        if let Err(error) = self.validate_model_tokens(prompt) {
            self.invalidate_private_prefix_cache();
            return Err(error);
        }
        #[cfg(feature = "cuda")]
        let cpu_runtime = self.gpu_state.is_none();
        #[cfg(not(feature = "cuda"))]
        let cpu_runtime = true;
        if cpu_runtime {
            // Budget refusal must leave existing prefix/KV intact.
            self.admit_cpu_prefill(prompt.len() - reused)?;
        }
        // Invalidate before fallible backend work, after successful admission.
        self.invalidate_private_prefix_cache();
        if reused > 0 {
            self.kv_cache.truncate(reused);
        } else {
            self.kv_cache.reset();
        }

        #[cfg(feature = "cuda")]
        if let Some(ref mut gs) = self.gpu_state {
            debug_assert_eq!(reused, 0);
            gs.prefill_tokens(
                self.model.transformer(),
                prompt,
                0,
                &mut self.kv_cache,
                &mut self.decode_scratch,
                &mut self.profiler,
            )?;
            return Ok(0);
        }

        self.model.transformer().prefill_tokens(
            &prompt[reused..],
            reused,
            &mut self.kv_cache,
            &mut self.decode_scratch,
            &mut self.prefill_scratch,
            &mut self.profiler,
        )?;
        Ok(reused)
    }

    fn publish_private_prefix(&mut self, prompt: &[u32], reused: usize) {
        if let Some(ids) = self.private_prefix.as_mut() {
            let count = prompt
                .len()
                .min(ids.capacity())
                .min(self.kv_cache.seq_len())
                / PREFILL_CHUNK_SIZE
                * PREFILL_CHUNK_SIZE;
            ids.extend_from_slice(&prompt[..count]);
            self.reused_prefix_tokens = reused;
        }
    }

    /// Explicit read-only-prompt evaluation with the same private-prefix path
    /// as generation. Does not perform sampling or update conversation history.
    /// Without successful opt-in this simply performs full prefill.
    pub fn forward_logits_with_private_prefix(
        &mut self,
        token_ids: &[u32],
    ) -> Result<&[f32], RuntimeError> {
        let reused = self.prefill_prompt_with_prefix(token_ids)?;
        self.publish_private_prefix(token_ids, reused);
        Ok(&self.decode_scratch.logits)
    }

    /// Enables or disables detailed per-op / per-layer profiling on this session.
    pub fn set_profiling(&mut self, enabled: bool, record_trace: bool) {
        if enabled {
            self.profiler = Profiler::enabled(self.model.config().n_layers, record_trace);
        } else {
            self.profiler = Profiler::disabled();
        }
    }

    /// Returns the session's profiler instance.
    #[must_use]
    pub const fn profiler(&self) -> &Profiler {
        &self.profiler
    }

    /// Clears KV-cache and conversation history without deallocating session buffers.
    pub fn reset(&mut self) {
        self.invalidate_private_prefix_cache();
        self.kv_cache.reset();
        self.turns.clear();
    }

    /// Returns a reference to the backing [`Model`].
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Truncates logical KV-cache length to `new_len` (used for speculative decoding rollback).
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.invalidate_private_prefix_cache();
        self.kv_cache.truncate(new_len);
    }

    /// Prefills `prompt_ids` from position `0` on the session's active backend (CPU or CUDA)
    /// and returns the greedy argmax next token ID.
    pub fn prefill_prompt_greedy(&mut self, prompt_ids: &[u32]) -> Result<u32, RuntimeError> {
        self.forward_logits(prompt_ids)?;
        self.generation_argmax()
    }

    /// Runs a single autoregressive step `(token_id, pos)` on the session's active backend
    /// (CPU or CUDA) and returns the greedy argmax next token ID.
    pub fn step_token_greedy(&mut self, token_id: u32, pos: usize) -> Result<u32, RuntimeError> {
        self.invalidate_private_prefix_cache();
        self.validate_model_tokens(&[token_id])?;
        self.forward_token_on_active_backend(token_id, pos, true)?;
        self.generation_argmax()
    }

    // Validate before dispatch. Direct CUDA embedding (including graph replay)
    // does not run the CPU lookup's bounds check. Diagnostic input IDs index
    // model rows, while output generation has a stricter tokenizer constraint.
    fn validate_model_tokens(&self, ids: &[u32]) -> Result<(), RuntimeError> {
        if ids.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "expected nonempty token input".into(),
            ));
        }
        if ids.len() > self.max_context() {
            return Err(nc_core::ModelError::ContextLengthExceeded {
                pos: ids.len() - 1,
                max_seq_len: self.max_context(),
            }
            .into());
        }
        let vocab_size = self.model.config().vocab_size;
        if let Some(&token_id) = ids.iter().find(|&&id| id as usize >= vocab_size) {
            return Err(nc_core::ModelError::TokenOutOfRange {
                token_id,
                vocab_size,
            }
            .into());
        }
        Ok(())
    }

    /// Keep diagnostic, generation and teacher-forced decode on the same
    /// active backend. CUDA must copy logits for every scored target, whereas
    /// a raw incremental final-logit trace can skip intermediate copies.
    fn forward_token_on_active_backend(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), RuntimeError> {
        #[cfg(feature = "cuda")]
        if let Some(ref mut gs) = self.gpu_state {
            return gs.forward_token(
                self.model.transformer(),
                token_id,
                pos,
                &mut self.kv_cache,
                &mut self.decode_scratch,
                &mut self.profiler,
                compute_logits,
            );
        }
        let _ = compute_logits;
        self.model.transformer().forward_token(
            token_id,
            pos,
            &mut self.kv_cache,
            &mut self.decode_scratch,
            &mut self.profiler,
        )
    }

    fn generation_argmax(&mut self) -> Result<u32, RuntimeError> {
        let logits = generation_logits(self.model.tokenizer(), &mut self.decode_scratch.logits)?;
        // Match the standard greedy sampler's first-index tie break, including
        // when speculative decoding verifies a proposal against these scores.
        let mut best = None;
        let mut best_score = f32::NEG_INFINITY;
        for (id, &score) in logits.iter().enumerate() {
            if score.is_finite() && score > best_score {
                best = Some(id as u32);
                best_score = score;
            }
        }
        best.ok_or_else(|| RuntimeError::InvalidConfig("no finite generation logits".into()))
    }

    /// Verifies a contiguous sequence `tokens` starting at `start_pos` in one verification pass,
    /// returning the greedy argmax prediction produced after each position `0..tokens.len()`.
    ///
    /// *Note:* On both CPU and CUDA this populates KV slots `start_pos..start_pos + tokens.len()`
    /// and returns exact per-position argmax predictions matching sequential greedy decoding.
    pub fn verify_tokens_greedy(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let mut preds = Vec::with_capacity(tokens.len());
        for (i, &tid) in tokens.iter().enumerate() {
            let next = self.step_token_greedy(tid, start_pos + i)?;
            preds.push(next);
        }
        Ok(preds)
    }

    /// Replaces stored multi-turn `(user, assistant)` conversation history (used by stateless HTTP APIs).
    pub fn set_turns(&mut self, turns: Vec<(String, String)>) {
        self.turns = turns;
    }

    /// Returns allocated KV-cache size in bytes (CPU + GPU).
    #[must_use]
    pub fn kv_cache_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(ref gs) = self.gpu_state {
            return self.kv_cache.memory_bytes() + gs.kv_vram_bytes();
        }
        self.kv_cache.memory_bytes()
    }

    /// Currently written logical KV token count, not allocated capacity.
    #[must_use]
    pub fn kv_sequence_len(&self) -> usize {
        self.kv_cache.seq_len()
    }

    /// Returns maximum context window configured for this session.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.kv_cache.max_seq_len()
    }

    /// Generates a reply in default chat mode for `prompt`.
    pub fn generate(
        &mut self,
        prompt: &str,
        cfg: &GenerationConfig,
    ) -> Result<GenerationResult, RuntimeError> {
        self.generate_with_options(prompt, PromptMode::Chat, None, "", cfg, None, |_| true)
    }

    /// Generates a reply in default chat mode while streaming UTF-8 text chunks to `on_chunk`.
    /// Returning `false` from `on_chunk` cancels generation cooperatively.
    pub fn generate_stream<F>(
        &mut self,
        prompt: &str,
        cfg: &GenerationConfig,
        on_chunk: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        self.generate_with_options(prompt, PromptMode::Chat, None, "", cfg, None, on_chunk)
    }

    /// Executes one multi-turn chat turn and appends it to session history (capped at 8 turns).
    pub fn chat_turn<F>(
        &mut self,
        user_prompt: &str,
        system_override: Option<&str>,
        cfg: &GenerationConfig,
        on_chunk: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        let res = self.generate_with_options(
            user_prompt,
            PromptMode::Chat,
            system_override,
            "",
            cfg,
            None,
            on_chunk,
        )?;
        if !res.text.trim().is_empty() && !res.cancelled {
            self.turns
                .push((user_prompt.to_string(), res.text.trim().to_string()));
            if self.turns.len() > 8 {
                self.turns.remove(0);
            }
        }
        Ok(res)
    }

    /// Full-control generation supporting Chat, Complete, and FIM modes, custom system prompts,
    /// external `CancellationToken`, and streaming callback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_options<F>(
        &mut self,
        prompt: &str,
        mode: PromptMode,
        system_override: Option<&str>,
        fim_suffix: &str,
        cfg: &GenerationConfig,
        cancel: Option<&CancellationToken>,
        mut on_chunk: F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        let tok = self.model.tokenizer();
        let max_ctx = self.kv_cache.max_seq_len();

        let t_tok = self.profiler.start();
        let (prompt_ids, default_stops) = match mode {
            PromptMode::Chat => {
                let max_prompt = max_ctx
                    .saturating_sub(cfg.max_tokens.min(max_ctx / 2))
                    .max(64);
                tok.build_chat_prompt(system_override, &self.turns, prompt, max_prompt)
            }
            PromptMode::Complete => tok.build_complete_prompt(prompt),
            PromptMode::Fim => tok.build_fim_prompt(prompt, fim_suffix),
        };
        self.profiler
            .stop(t_tok, OpKind::Tokenize, None, prompt.len() as u64);

        let mut stop_ids = default_stops;
        for &sid in &cfg.stop_token_ids {
            if !stop_ids.contains(&sid) {
                stop_ids.push(sid);
            }
        }

        let stop_seqs = if mode == PromptMode::Chat {
            cfg.stop_sequences.clone()
        } else {
            Vec::new()
        };

        self.generate_from_token_ids(
            &prompt_ids,
            &stop_ids,
            stop_seqs,
            cfg,
            cancel,
            &mut on_chunk,
        )
    }

    /// Low-level generation starting directly from pre-tokenized `prompt_ids`.
    pub fn generate_from_token_ids<F>(
        &mut self,
        prompt_ids: &[u32],
        stop_ids: &[u32],
        stop_sequences: Vec<String>,
        cfg: &GenerationConfig,
        cancel: Option<&CancellationToken>,
        on_chunk: &mut F,
    ) -> Result<GenerationResult, RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        let max_ctx = self.kv_cache.max_seq_len();
        let start_slice = if prompt_ids.len() >= max_ctx {
            prompt_ids.len() - (max_ctx - 1)
        } else {
            0
        };
        let active_prompt = &prompt_ids[start_slice..];
        let prompt_len = active_prompt.len();

        // Caller budgets, including C ABI inputs, may exceed this session's context.
        // Only reserve space for tokens the existing decode loop can actually emit.
        let output_capacity = cfg.max_tokens.min(max_ctx.saturating_sub(prompt_len));
        let mut history: Vec<u32> = Vec::with_capacity(prompt_len + output_capacity);
        history.extend_from_slice(active_prompt);
        let mut generated_tokens: Vec<u32> = Vec::with_capacity(output_capacity);
        let mut logprobs: Vec<f32> = if cfg.return_logprobs {
            Vec::with_capacity(output_capacity)
        } else {
            Vec::new()
        };

        let mut rng = SamplerRng::new(cfg.seed);
        let mut detok = StreamingDetokenizer::new(true);
        let mut stop_filter = StopSequenceFilter::new(stop_sequences);

        let t_start = Instant::now();

        // 1. Prefill only the non-reused suffix (full prefill on a cache miss).
        let reused = self.prefill_prompt_with_prefix(active_prompt)?;
        let prefill_dur = t_start.elapsed();

        let mut pos = prompt_len;
        let mut ttft_ms = 0.0f64;
        let mut eos_stopped = false;
        let mut cancelled = false;
        let decode_start = Instant::now();

        // 2. Zero-alloc autoregressive decode loop
        for step in 0..cfg.max_tokens {
            if pos >= max_ctx {
                break;
            }
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                cancelled = true;
                break;
            }

            let t_samp = self.profiler.start();
            let logits =
                generation_logits(self.model.tokenizer(), &mut self.decode_scratch.logits)?;
            let sample = self
                .sampling_ws
                .try_sample(logits, &history, &generated_tokens, cfg, &mut rng)
                .ok_or_else(|| RuntimeError::InvalidConfig("no finite generation logits".into()))?;
            self.profiler.stop(t_samp, OpKind::Sampling, None, 0);
            if !self.model.tokenizer().has_token_id(sample.token_id) {
                return Err(RuntimeError::InvalidConfig(
                    "sampling produced no declared token ID".into(),
                ));
            }

            if stop_ids.contains(&sample.token_id) {
                eos_stopped = true;
                break;
            }
            if step == 0 {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            }

            history.push(sample.token_id);
            generated_tokens.push(sample.token_id);
            if let Some(lp) = sample.logprob {
                logprobs.push(lp);
            }

            let piece = detok.push_token(self.model.tokenizer(), sample.token_id);
            if !piece.is_empty() {
                let (delta, hit_stop) = stop_filter.push(&piece);
                if !delta.is_empty() && !on_chunk(&delta) {
                    cancelled = true;
                    break;
                }
                if hit_stop {
                    eos_stopped = true;
                    break;
                }
            }

            if step + 1 < cfg.max_tokens && pos < max_ctx {
                self.forward_token_on_active_backend(sample.token_id, pos, true)?;
                pos += 1;
            }
        }

        // Flush any remaining UTF-8 / stop-buffer tail
        if !cancelled && !eos_stopped {
            let tail_utf8 = detok.flush();
            if !tail_utf8.is_empty() {
                let (delta, _) = stop_filter.push(&tail_utf8);
                if !delta.is_empty() && !on_chunk(&delta) {
                    cancelled = true;
                }
            }
            if !cancelled {
                let rem = stop_filter.finish();
                if !rem.is_empty() && !on_chunk(&rem) {
                    cancelled = true;
                }
            }
        } else if eos_stopped && !cancelled {
            let rem = stop_filter.finish();
            if !rem.is_empty() && !on_chunk(&rem) {
                cancelled = true;
            }
        }
        cancelled |= cancel.is_some_and(CancellationToken::is_cancelled);
        if !cancelled {
            // Publish only previously *prefilled* tokens, never decoded output.
            // Decode may not have forwarded its last emitted token, and the
            // next rendered chat history might tokenize output differently.
            self.publish_private_prefix(active_prompt, reused);
        }

        let total_dur = t_start.elapsed();
        let decode_dur = decode_start.elapsed();
        let prefill_ms = prefill_dur.as_secs_f64() * 1000.0;
        let decode_ms = decode_dur.as_secs_f64() * 1000.0;
        let total_ms = total_dur.as_secs_f64() * 1000.0;
        if generated_tokens.is_empty() {
            ttft_ms = total_ms;
        }

        let n_gen = generated_tokens.len();
        // First generated token came from prefill; remaining `n_gen - 1` tokens executed decode forward passes
        let decode_steps = n_gen.saturating_sub(1);
        let decode_tok_per_sec = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else if n_gen > 0 && total_ms > 0.0 {
            (n_gen as f64) / (total_ms / 1000.0)
        } else {
            0.0
        };
        let prefill_tok_per_sec = if prompt_len > 0 && prefill_ms > 0.0 {
            (prompt_len.saturating_sub(reused) as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let overall_tok_per_sec = if n_gen > 0 && total_ms > 0.0 {
            (n_gen as f64) / (total_ms / 1000.0)
        } else {
            0.0
        };

        let proc_mem = process_memory_info();
        let stats = GenerationStats {
            prompt_tokens: prompt_len,
            generated_tokens: n_gen,
            prefill_ms,
            decode_ms,
            ttft_ms,
            total_ms,
            prefill_tok_per_sec,
            decode_tok_per_sec,
            overall_tok_per_sec,
            kv_cache_bytes: self.kv_cache_bytes(),
            peak_ram_bytes: proc_mem.peak_rss_bytes,
            peak_vram_bytes: self.model.peak_vram_bytes(),
        };

        Ok(GenerationResult {
            text: stop_filter.text().to_string(),
            token_ids: generated_tokens,
            logprobs,
            eos_stopped,
            cancelled,
            stats,
        })
    }

    /// Prefills `token_ids` from position 0 and returns final-position logits slice.
    pub fn forward_logits(&mut self, token_ids: &[u32]) -> Result<&[f32], RuntimeError> {
        self.validate_model_tokens(token_ids)?;
        #[cfg(feature = "cuda")]
        let cpu_runtime = self.gpu_state.is_none();
        #[cfg(not(feature = "cuda"))]
        let cpu_runtime = true;
        if cpu_runtime {
            self.admit_cpu_prefill(token_ids.len())?;
        }
        self.invalidate_private_prefix_cache();
        self.kv_cache.reset();
        #[cfg(feature = "cuda")]
        if let Some(ref mut gs) = self.gpu_state {
            gs.prefill_tokens(
                self.model.transformer(),
                token_ids,
                0,
                &mut self.kv_cache,
                &mut self.decode_scratch,
                &mut self.profiler,
            )?;
            return Ok(&self.decode_scratch.logits);
        }
        self.model.transformer().prefill_tokens(
            token_ids,
            0,
            &mut self.kv_cache,
            &mut self.decode_scratch,
            &mut self.prefill_scratch,
            &mut self.profiler,
        )?;
        Ok(&self.decode_scratch.logits)
    }

    /// Runs incremental token-by-token forward pass from position 0 and returns final logits
    /// (useful for verifying KV-cache decode parity vs batched prefill).
    pub fn forward_logits_incremental(
        &mut self,
        token_ids: &[u32],
    ) -> Result<&[f32], RuntimeError> {
        self.validate_model_tokens(token_ids)?;
        self.invalidate_private_prefix_cache();
        self.kv_cache.reset();
        let last = token_ids.len() - 1;
        for (pos, &tid) in token_ids.iter().enumerate() {
            self.forward_token_on_active_backend(tid, pos, pos == last)?;
        }
        Ok(&self.decode_scratch.logits)
    }

    /// Evaluates teacher-forced cross-entropy perplexity on the active session
    /// backend, across all model output rows. Uses at most the session context.
    pub fn evaluate_perplexity(&mut self, token_ids: &[u32]) -> Result<f64, RuntimeError> {
        self.invalidate_private_prefix_cache();
        let max_len = token_ids.len().min(self.kv_cache.max_seq_len());
        if max_len < 2 {
            return Err(RuntimeError::InvalidConfig(
                "perplexity requires at least 2 tokens within the session context".into(),
            ));
        }
        self.validate_model_tokens(&token_ids[..max_len])?;
        self.kv_cache.reset();
        let mut nll_sum = 0.0f64;
        let count = max_len - 1;
        for pos in 0..count {
            self.forward_token_on_active_backend(token_ids[pos], pos, true)?;
            let target = token_ids[pos + 1] as usize;
            let logits = &self.decode_scratch.logits;
            let max_v = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
            let log_prob = (f64::from(logits[target]) - max_v) - sum_exp.ln();
            nll_sum -= log_prob;
        }
        let perplexity = (nll_sum / count as f64).exp();
        if !perplexity.is_finite() {
            return Err(RuntimeError::InvalidConfig("non-finite perplexity".into()));
        }
        Ok(perplexity)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.memory.record_frees(&[
            (MemoryCategory::KvCache, self.tracked_kv_bytes),
            (MemoryCategory::Workspace, self.tracked_ws_bytes),
        ]);
    }
}

/// A production sampling view, not a model geometry change. HF checkpoints
/// can have extra output rows for alignment and gaps inside the tokenizer ID
/// extent. Only generation asks for this view; raw logits and PPL remain full.
fn generation_logits<'a>(
    tokenizer: &Tokenizer,
    logits: &'a mut [f32],
) -> Result<&'a [f32], RuntimeError> {
    let output = logits
        .get_mut(..tokenizer.vocab_size())
        .filter(|v| !v.is_empty())
        .ok_or_else(|| {
            RuntimeError::InvalidConfig("invalid generation vocabulary extent".into())
        })?;
    for &id in tokenizer.undefined_token_ids() {
        output[id] = f32::NEG_INFINITY;
    }
    Ok(output)
}
