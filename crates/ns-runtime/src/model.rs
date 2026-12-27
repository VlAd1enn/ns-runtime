//! Shared immutable `Model` handle managing weights, universal tokenizer, compute backend
//! (CPU scalar/SIMD, optional CUDA Full GPU, or Hybrid CPU/GPU), and memory stats.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ns_core::config::{ContextExtensionMode, ContextExtensionPolicy};
use ns_core::{
    ArchitectureRegistry, Backend, BackendKind, DType, DeviceCapabilities, ModelConfig,
    RuntimeConfig, RuntimeError,
};
use ns_cpu::CpuBackend;
use ns_formats::r5m1::R5m1File;
use ns_memory::{
    MemoryCategory, MemorySnapshot, MemoryTracker, ProcessMemoryInfo, process_memory_info,
};
#[cfg(feature = "cuda")]
use ns_model::GpuTransformerWeights;
use ns_model::{ModelWeights, TransformerModel};
use ns_tokenizer::{GgufTokenizerData, Tokenizer};

/// Read-only summary of a loaded model's architecture, format, and runtime environment.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub tokenizer_kind: &'static str,
    pub format: &'static str,
    pub config: ModelConfig,
    pub param_count: usize,
    pub tensor_count: usize,
    pub file_bytes: usize,
    pub weight_dtype: DType,
    pub embedding_dtype: DType,
    pub is_mmap: bool,
    pub backend_name: &'static str,
    pub active_threads: usize,
    pub gpu_device_name: Option<String>,
    pub gpu_layers_offloaded: usize,
    pub vram_allocated_bytes: u64,
    pub vram_peak_bytes: u64,
    pub execution_plan_note: String,
    pub load_duration: Duration,
    pub capabilities: DeviceCapabilities,
}

/// Shared, thread-safe loaded model (`weights + tokenizer + CPU/GPU backend`).
///
/// Multiple independent [`crate::Session`] instances can borrow or clone references to a single
/// `Model` with zero duplication of model weights.
#[derive(Debug, Clone)]
pub struct Model {
    inner: Arc<ModelInner>,
}

#[derive(Debug)]
struct ModelInner {
    path: PathBuf,
    tokenizer_path: PathBuf,
    transformer: Arc<TransformerModel>,
    #[cfg(feature = "cuda")]
    gpu_weights: Option<Arc<GpuTransformerWeights>>,
    execution_plan_note: String,
    tokenizer: Arc<Tokenizer>,
    runtime_config: RuntimeConfig,
    architecture_registry: ArchitectureRegistry,
    context_extension: Option<ContextExtensionPolicy>,
    memory: Arc<MemoryTracker>,
    // Serializes initial host-payload admission and tracking for this shared
    // model. Does not serialize live inference or reserve OS physical RAM.
    session_admission: Mutex<()>,
    load_duration: Duration,
}

impl Model {
    /// Loads a model from `weights_path` (R5M1 `.bin`, `.nsm`, `.gguf`, `.safetensors`, or HF directory),
    /// automatically loading an embedded GGUF tokenizer or discovering `tokenizer.json` / `tokenizer.bin`.
    pub fn load<P: AsRef<Path>>(
        weights_path: P,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        Self::load_with_registry(
            weights_path,
            runtime,
            &ArchitectureRegistry::with_builtins(),
        )
    }

    /// Loads a model with explicit weights and tokenizer paths.
    pub fn load_with_tokenizer<P: AsRef<Path>, Q: AsRef<Path>>(
        weights_path: P,
        tokenizer_path: Q,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        Self::load_with_tokenizer_and_registry(
            weights_path,
            tokenizer_path,
            runtime,
            &ArchitectureRegistry::with_builtins(),
        )
    }

    /// Load a model with a caller-provided registry of confirmed compatible
    /// dense architecture aliases. This is native dispatch, not arbitrary
    /// model code execution or an extension of supported neural operations.
    pub fn load_with_registry<P: AsRef<Path>>(
        weights_path: P,
        runtime: RuntimeConfig,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, RuntimeError> {
        Self::load_internal(weights_path.as_ref(), None, runtime, None, registry)
    }

    /// Registry-aware load with an explicit tokenizer path.
    pub fn load_with_tokenizer_and_registry<P: AsRef<Path>, Q: AsRef<Path>>(
        weights_path: P,
        tokenizer_path: Q,
        runtime: RuntimeConfig,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, RuntimeError> {
        Self::load_internal(
            weights_path.as_ref(),
            Some(tokenizer_path.as_ref()),
            runtime,
            None,
            registry,
        )
    }

    /// Explicitly opt into experimental linear position interpolation on a
    /// known native, unscaled RustAI R5M1/NSM1 checkpoint. Only explicit CPU
    /// backends and FP32 KV are supported. The declared model metadata is kept
    /// and the target context becomes the session allocation. The requested
    /// budget bounds context-dependent payloads for one session, not process
    /// RSS, base weights or simultaneous sessions.
    ///
    /// NSM1 does not encode original scaling provenance; only use a native
    /// unscaled file. This is a mechanism for extending positional execution,
    /// not evidence of learned quality at the longer context.
    pub fn load_with_linear_context<P: AsRef<Path>>(
        weights_path: P,
        tokenizer_path: Option<&Path>,
        runtime: RuntimeConfig,
        target: usize,
        storage_budget_bytes: usize,
    ) -> Result<Self, RuntimeError> {
        Self::load_with_context_extension(
            weights_path,
            tokenizer_path,
            runtime,
            ContextExtensionPolicy {
                mode: ContextExtensionMode::LinearInterpolation,
                target,
                storage_budget_bytes,
            },
        )
    }

    /// Explicit bounded CPU positional extension from original declared
    /// checkpoint metadata. Unscaled extrapolation preserves all original
    /// RoPE angles and is restricted to native F32 R5M1. It is not a learned
    /// long-context improvement. Linear interpolation retains its old
    /// R5M1/NSM1 behavior. Both require CPU and uniform F32 KV.
    pub fn load_with_context_extension<P: AsRef<Path>>(
        weights_path: P,
        tokenizer_path: Option<&Path>,
        mut runtime: RuntimeConfig,
        policy: ContextExtensionPolicy,
    ) -> Result<Self, RuntimeError> {
        let target = policy.target;
        let label = match policy.mode {
            ContextExtensionMode::LinearInterpolation => "linear context",
            ContextExtensionMode::UnscaledExtrapolation => "unscaled context",
        };
        if !matches!(
            runtime.backend,
            BackendKind::CpuScalar | BackendKind::CpuSimd
        ) || runtime.gpu_layers.is_some()
            || runtime.vram_budget_bytes.is_some()
            || runtime.kv_cache_dtype != DType::F32
            || runtime.kv_recent_window != 0
        {
            return Err(RuntimeError::InvalidConfig(format!(
                "{label} extension requires explicit CPU backend, F32 KV and no GPU/recent window options"
            )));
        }
        if runtime.max_context_override.is_some_and(|n| n != target) {
            return Err(RuntimeError::InvalidConfig(format!(
                "max context override must equal the explicit {label} target"
            )));
        }
        runtime.max_context_override = Some(target);
        if policy.mode == ContextExtensionMode::UnscaledExtrapolation {
            // The new original-F32 R5M1 path can reject invalid target/budget
            // using only header and file length before loading model tensors.
            // Revalidate the actual opened model below against file changes.
            let (declared, file_bytes, _) = R5m1File::inspect_header(weights_path.as_ref())?;
            if let Some(limit_bytes) = runtime.max_memory_bytes
                && file_bytes > limit_bytes
            {
                return Err(RuntimeError::MemoryLimitExceeded {
                    requested_bytes: file_bytes,
                    limit_bytes,
                });
            }
            let storage_budget_bytes =
                runtime
                    .max_memory_bytes
                    .map_or(policy.storage_budget_bytes, |limit| {
                        policy
                            .storage_budget_bytes
                            .min(limit.saturating_sub(file_bytes))
                    });
            declared.context_extension(ContextExtensionPolicy {
                storage_budget_bytes,
                ..policy
            })?;
        }
        Self::load_internal(
            weights_path.as_ref(),
            tokenizer_path,
            runtime,
            Some(policy),
            &ArchitectureRegistry::with_builtins(),
        )
    }

    fn load_internal(
        wp: &Path,
        explicit_tok: Option<&Path>,
        runtime: RuntimeConfig,
        context_extension: Option<ContextExtensionPolicy>,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, RuntimeError> {
        let t0 = Instant::now();

        crate::backends::validate_model_request(runtime.backend, runtime.gpu_layers)?;

        // A capped load must not first map/copy the tensor data (or construct
        // a tokenizer) to learn its encoded source footprint. Directory paths
        // share SafeTensors' real shard selection; no model pages are read.
        // This is a logical source-byte limit, not a bound on RSS or VRAM.
        if let Some(limit_bytes) = runtime.max_memory_bytes {
            let requested_bytes = ns_formats::safetensors::weight_source_file_bytes(wp)?;
            if requested_bytes > limit_bytes {
                return Err(RuntimeError::MemoryLimitExceeded {
                    requested_bytes,
                    limit_bytes,
                });
            }
        }

        let weights = Arc::new(ModelWeights::load_with_registry(
            wp,
            runtime.use_mmap,
            registry,
        )?);
        // Recheck the opened representation; inputs may have changed since stat.
        if let Some(limit) = runtime.max_memory_bytes
            && weights.file_bytes() > limit
        {
            return Err(RuntimeError::MemoryLimitExceeded {
                requested_bytes: weights.file_bytes(),
                limit_bytes: limit,
            });
        }

        let cfg = weights.config();

        let (tokenizer, tp) = if let Some(tp) = explicit_tok {
            (Arc::new(Tokenizer::load(tp)?), tp.to_path_buf())
        } else if let Some(gguf_meta) = weights.gguf_tokenizer_meta()? {
            let tok = Tokenizer::from_gguf(GgufTokenizerData {
                model_kind: gguf_meta.model_kind,
                pre_kind: gguf_meta.pre_kind,
                tokens: gguf_meta.tokens,
                scores: gguf_meta.scores,
                token_types: gguf_meta.token_types,
                merges: gguf_meta.merges,
                bos_token_id: gguf_meta.bos_token_id,
                eos_token_id: gguf_meta.eos_token_id,
                add_bos_token: gguf_meta.add_bos_token,
                add_space_prefix: gguf_meta.add_space_prefix,
                chat_template: gguf_meta.chat_template,
            })?;
            (Arc::new(tok), wp.to_path_buf())
        } else {
            let tp = discover_tokenizer_path(wp)?;
            (Arc::new(Tokenizer::load(&tp)?), tp)
        };

        // Note: Modern models (e.g. Qwen2.5: 151665 tokenizer tokens vs 151936 padded embedding rows)
        // intentionally pad `config.vocab_size` to multiples of 64/128 for Tensor Core alignment.
        if tokenizer.vocab_size() > cfg.vocab_size {
            return Err(RuntimeError::InvalidConfig(format!(
                "tokenizer vocab_size ({}) exceeds model vocab_size ({})",
                tokenizer.vocab_size(),
                cfg.vocab_size
            )));
        }

        let cpu_kind = match runtime.backend {
            BackendKind::CpuScalar => BackendKind::CpuScalar,
            _ => BackendKind::CpuSimd,
        };
        let backend = Arc::new(CpuBackend::new_checked(cpu_kind, runtime.num_threads)?);
        let (transformer, extension_storage) = if let Some(policy) = context_extension {
            let storage_budget_bytes =
                runtime
                    .max_memory_bytes
                    .map_or(policy.storage_budget_bytes, |limit| {
                        policy
                            .storage_budget_bytes
                            .min(limit.saturating_sub(weights.file_bytes()))
                    });
            let (model, storage) = TransformerModel::new_with_context_extension(
                Arc::clone(&weights),
                backend,
                ContextExtensionPolicy {
                    storage_budget_bytes,
                    ..policy
                },
            )?;
            (Arc::new(model), Some(storage))
        } else {
            (
                Arc::new(TransformerModel::new(Arc::clone(&weights), backend)?),
                None,
            )
        };
        let memory = Arc::new(MemoryTracker::new());
        memory.record_alloc(MemoryCategory::Weights, weights.file_bytes());

        #[allow(unused_mut)]
        let mut execution_plan_note = if let (Some(storage), Some(policy)) =
            (extension_storage, context_extension)
        {
            let label = match policy.mode {
                ContextExtensionMode::LinearInterpolation => "linear context",
                ContextExtensionMode::UnscaledExtrapolation => "unscaled context extrapolation",
            };
            format!(
                "CPU-only experimental {label} {} -> {} (RoPE factor {}, context storage estimate {} bytes; quality unverified)",
                cfg.max_seq_len,
                transformer.config().max_seq_len,
                transformer.config().rope_scaling_factor,
                storage
            )
        } else {
            "CPU-only execution".to_string()
        };

        #[cfg(feature = "cuda")]
        let gpu_weights = {
            let want_cuda = runtime.backend == BackendKind::Cuda
                || (runtime.backend == BackendKind::Auto
                    && (runtime.gpu_layers.is_some()
                        || runtime.vram_budget_bytes.is_some()
                        || cfg.param_count().unwrap_or(0) >= 25_000_000));
            if want_cuda {
                match ns_cuda::CudaBackend::new(0, runtime.vram_budget_bytes) {
                    Ok(cuda_be) => {
                        let (free_vram, _total_vram) = cuda_be.context().memory_info()?;
                        let default_ctx = cfg.max_seq_len.min(4096);
                        let max_ctx = runtime
                            .max_context_override
                            .map_or(default_ctx, |o| o.min(cfg.max_seq_len));
                        let plan = ns_cuda::CudaExecutionPlan::plan_v2(
                            runtime.backend,
                            cfg,
                            weights.primary_dtype(),
                            weights.embedding_dtype(),
                            runtime.kv_cache_dtype,
                            max_ctx,
                            free_vram,
                            runtime.gpu_layers,
                            runtime.vram_budget_bytes,
                        );
                        crate::backends::validate_cuda_placement(runtime.backend, &plan)?;
                        execution_plan_note = plan.reason.clone();
                        if plan.gpu_layers > 0 {
                            let uploaded = GpuTransformerWeights::upload(
                                Arc::new(cuda_be),
                                &weights,
                                plan,
                                max_ctx,
                            )?;
                            Some(Arc::new(uploaded))
                        } else {
                            None
                        }
                    }
                    Err(e) => {
                        if runtime.backend == BackendKind::Cuda {
                            return Err(e.into());
                        }
                        execution_plan_note = format!("CUDA unavailable ({e}); fell back to CPU");
                        None
                    }
                }
            } else {
                if runtime.backend == BackendKind::Auto {
                    execution_plan_note = "Auto policy kept compact model on CPU".to_string();
                }
                None
            }
        };

        Ok(Self {
            inner: Arc::new(ModelInner {
                path: wp.to_path_buf(),
                tokenizer_path: tp,
                transformer,
                #[cfg(feature = "cuda")]
                gpu_weights,
                execution_plan_note,
                tokenizer,
                runtime_config: runtime,
                architecture_registry: registry.clone(),
                context_extension,
                memory,
                session_admission: Mutex::new(()),
                load_duration: t0.elapsed(),
            }),
        })
    }

    /// Returns static model metadata and runtime backend details.
    #[must_use]
    pub fn info(&self) -> ModelInfo {
        let w = self.inner.transformer.weights();
        let be = self.inner.transformer.backend();
        let cfg = self.inner.transformer.config().clone();
        #[cfg(feature = "cuda")]
        let (
            backend_name,
            gpu_device_name,
            gpu_layers_offloaded,
            vram_allocated_bytes,
            vram_peak_bytes,
        ) = if let Some(ref gw) = self.inner.gpu_weights {
            let ms = gw.memory_stats();
            (
                gw.mode_label(),
                Some(gw.gpu().device().name.clone()),
                gw.plan().gpu_layers,
                ms.allocated_bytes,
                ms.peak_bytes,
            )
        } else {
            (be.name(), None, 0, 0, 0)
        };
        #[cfg(not(feature = "cuda"))]
        let (
            backend_name,
            gpu_device_name,
            gpu_layers_offloaded,
            vram_allocated_bytes,
            vram_peak_bytes,
        ) = (be.name(), None, 0, 0, 0);

        ModelInfo {
            path: self.inner.path.clone(),
            tokenizer_path: self.inner.tokenizer_path.clone(),
            tokenizer_kind: self.inner.tokenizer.kind_name(),
            format: w.format_name(),
            param_count: cfg.param_count().unwrap_or(0),
            tensor_count: cfg.tensor_count(),
            file_bytes: w.file_bytes(),
            weight_dtype: w.primary_dtype(),
            embedding_dtype: w.embedding_dtype(),
            is_mmap: w.is_mmap(),
            backend_name,
            active_threads: be.num_threads(),
            gpu_device_name,
            gpu_layers_offloaded,
            vram_allocated_bytes,
            vram_peak_bytes,
            execution_plan_note: self.inner.execution_plan_note.clone(),
            load_duration: self.inner.load_duration,
            capabilities: be.capabilities().clone(),
            config: cfg,
        }
    }

    /// Returns active execution hyperparameters, including explicit interpolation.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        self.inner.transformer.config()
    }

    /// Returns original declared checkpoint metadata even when an opt-in
    /// execution context extension is active.
    #[must_use]
    pub fn declared_config(&self) -> &ModelConfig {
        self.inner.transformer.weights().config()
    }

    /// Returns shared universal tokenizer reference.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.inner.tokenizer
    }

    /// Returns underlying `TransformerModel` (for differential testing & low-level inspection).
    #[must_use]
    pub fn transformer(&self) -> &Arc<TransformerModel> {
        &self.inner.transformer
    }

    /// Returns resident GPU weights handle if CUDA or Hybrid execution is active.
    #[cfg(feature = "cuda")]
    #[must_use]
    pub fn gpu_weights(&self) -> Option<&Arc<GpuTransformerWeights>> {
        self.inner.gpu_weights.as_ref()
    }

    /// Returns peak tracked GPU VRAM bytes (`0` when running CPU-only).
    #[must_use]
    pub fn peak_vram_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let Some(ref gw) = self.inner.gpu_weights {
            return gw.memory_stats().peak_bytes;
        }
        0
    }

    /// Returns runtime configuration used to load this model.
    #[must_use]
    pub fn runtime_config(&self) -> &RuntimeConfig {
        &self.inner.runtime_config
    }

    /// Caller-owned architecture alias registry preserved for native reloads.
    #[must_use]
    pub fn architecture_registry(&self) -> &ArchitectureRegistry {
        &self.inner.architecture_registry
    }

    /// Original positional extension request including selected mode and
    /// requested storage budget. Use this for faithful reloads.
    #[must_use]
    pub fn context_extension_policy(&self) -> Option<ContextExtensionPolicy> {
        self.inner.context_extension
    }

    /// Legacy accessor returns only linear interpolation requests. Reload code
    /// supporting both modes must use `context_extension_policy` instead.
    #[must_use]
    pub fn linear_context_policy(&self) -> Option<(usize, usize)> {
        self.inner.context_extension.and_then(|policy| {
            (policy.mode == ContextExtensionMode::LinearInterpolation)
                .then_some((policy.target, policy.storage_budget_bytes))
        })
    }

    /// Returns runtime-tracked memory snapshot.
    #[must_use]
    pub fn memory_snapshot(&self) -> MemorySnapshot {
        self.inner.memory.snapshot()
    }

    /// Returns OS-reported current and peak resident memory usage.
    #[must_use]
    pub fn process_memory(&self) -> ProcessMemoryInfo {
        process_memory_info()
    }

    /// Verifies weight container checksum integrity (if `.nsm`).
    pub fn verify_integrity(&self) -> Result<(), RuntimeError> {
        self.inner.transformer.weights().verify_integrity()?;
        Ok(())
    }

    /// Touches every 4 KiB page of mapped/loaded weights to ensure OS residency before warm benchmarks.
    #[must_use]
    pub fn prefault_weights(&self) -> u8 {
        self.inner.transformer.weights().prefault_pages()
    }

    /// Shared bounded CPU prefill-attention active, pending and idle logical payload/reuse telemetry.
    /// This dynamic model-shared pool quota is separate from tracked initial/session payload
    /// and is not an operating-system RAM limit.
    #[must_use]
    pub fn prefill_attention_pool_stats(&self) -> ns_memory::BufferPoolStats {
        self.inner.transformer.prefill_attention_pool_stats()
    }

    pub(crate) fn lock_session_admission(&self) -> MutexGuard<'_, ()> {
        self.inner
            .session_admission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn memory_tracker(&self) -> &Arc<MemoryTracker> {
        &self.inner.memory
    }
}

fn discover_tokenizer_path(weights_path: &Path) -> Result<PathBuf, RuntimeError> {
    let dir = if weights_path.is_dir() {
        Some(weights_path)
    } else {
        weights_path.parent()
    };
    if let Some(parent) = dir {
        let hf_json = parent.join("tokenizer.json");
        if hf_json.exists() {
            return Ok(hf_json);
        }
        let r5_bin = parent.join("tokenizer.bin");
        if r5_bin.exists() {
            return Ok(r5_bin);
        }
        if let Some(stem) = weights_path.file_stem().and_then(|s| s.to_str()) {
            let named = parent.join(format!("{stem}.tokenizer.bin"));
            if named.exists() {
                return Ok(named);
            }
        }
    }
    Err(RuntimeError::InvalidConfig(format!(
        "could not auto-discover tokenizer.json or tokenizer.bin next to {}; pass --tokenizer explicitly",
        weights_path.display()
    )))
}
