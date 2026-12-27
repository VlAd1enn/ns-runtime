//! Model, generation, and runtime configuration types.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::backend::BackendKind;
use crate::device::DeviceCapabilities;
use crate::dtype::DType;
use crate::error::ModelError;

/// Supported neural model architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ModelArchitecture {
    /// RustAI decoder-only Transformer (Pre-RMSNorm, half-split RoPE, GQA, SwiGLU, tied embeddings).
    #[default]
    RustAi,
    /// Llama-family dense Transformer.
    Llama,
    /// Qwen-family dense Transformer.
    Qwen,
    /// Unrecognized architecture.
    Unknown,
}

impl fmt::Display for ModelArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RustAi => write!(f, "rustai"),
            Self::Llama => write!(f, "llama"),
            Self::Qwen => write!(f, "qwen"),
            Self::Unknown => write!(f, "unknown"),
        }
    }
}

/// Rotary Positional Embedding (RoPE) pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RopeStyle {
    /// Half-split (GPT-NeoX / Hugging Face Llama & Qwen / RustAI / GGUF Qwen2 & Qwen3):
    /// rotates `(x[i], x[i + head_dim / 2])`.
    #[default]
    HalfSplit,
    /// Interleaved adjacent pairs (GGUF Llama / Mistral converted weights):
    /// rotates `(x[2*i], x[2*i + 1])`.
    Interleaved,
}

/// Hyperparameters describing a Transformer model instance.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: ModelArchitecture,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tie_embeddings: bool,
    /// Optional explicit per-head dimension (used when `n_heads * head_dim != d_model`, e.g. Qwen3-0.6B).
    pub head_dim_override: Option<usize>,
    /// RoPE pair layout (`HalfSplit` vs `Interleaved` for GGUF Llama).
    pub rope_style: RopeStyle,
    /// Linear RoPE position scaling factor (`1.0` = unscaled).
    pub rope_scaling_factor: f32,
    /// Optional sliding window size for attention (if active).
    pub sliding_window: Option<usize>,
    /// Whether attention Q/K/V projections carry additive biases (Qwen2 / Qwen2.5).
    pub has_qkv_bias: bool,
    /// Whether per-head Q/K RMSNorm is applied prior to RoPE (Qwen3 Dense).
    pub has_qk_norm: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 8192,
            d_model: 768,
            n_layers: 16,
            n_heads: 12,
            n_kv_heads: 4,
            d_ff: 1856,
            max_seq_len: 1024,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            head_dim_override: None,
            rope_style: RopeStyle::HalfSplit,
            rope_scaling_factor: 1.0,
            sliding_window: None,
            has_qkv_bias: false,
            has_qk_norm: false,
        }
    }
}

/// Explicit experimental positional execution policy for a known original
/// native RustAI checkpoint. This is not a trained-context or quality claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextExtensionMode {
    /// Compress all positions by the target/declared ratio (legacy option).
    LinearInterpolation,
    /// Keep all original positional angles and extend their original recurrence
    /// into unseen positions. Original-range angles remain exactly unchanged.
    UnscaledExtrapolation,
}

/// A context extension request, kept separate from serialized architecture.
/// The target is relative to the original declared model metadata, never a
/// previously extended execution configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextExtensionPolicy {
    pub mode: ContextExtensionMode,
    pub target: usize,
    pub storage_budget_bytes: usize,
}

/// Experimental native RustAI context execution is deliberately bounded. Larger
/// windows and model-specific scaling algorithms require separate validation.
pub const MAX_LINEAR_CONTEXT_TOKENS: usize = 131_072;
pub const MAX_LINEAR_CONTEXT_STORAGE_BYTES: usize = 512 * 1024 * 1024;

impl ModelConfig {
    /// Plan opt-in linear position interpolation for a native, unscaled
    /// RustAI dense decoder. The returned configuration changes only the
    /// execution context and RoPE frequency scale; serialized metadata/weights
    /// remain unchanged. The caller must additionally establish native format
    /// provenance and use an F32, CPU-only session.
    ///
    /// The estimate covers context-dependent payloads for one session (FP32 KV,
    /// RoPE tables, per-head attention scratch and token buffers), not the
    /// process RAM total, model weights, context-independent workspaces,
    /// allocator overhead or concurrent sessions. It is not a quality guarantee.
    pub fn linear_context_extension(
        &self,
        target: usize,
        storage_budget_bytes: usize,
    ) -> Result<(Self, usize), ModelError> {
        self.context_extension(ContextExtensionPolicy {
            mode: ContextExtensionMode::LinearInterpolation,
            target,
            storage_budget_bytes,
        })
    }

    /// Plan a bounded explicit context extension from the **original declared**
    /// native RustAI configuration. Both policies use the same checked
    /// storage estimate and at-most-4x cap. Only position interpolation
    /// modifies the original angles. No training or file format is affected.
    /// The production model loader additionally checks format and execution
    /// backend provenance; this config-only planner cannot validate a file.
    pub fn context_extension(
        &self,
        policy: ContextExtensionPolicy,
    ) -> Result<(Self, usize), ModelError> {
        self.validate()?;
        let ContextExtensionPolicy {
            mode,
            target,
            storage_budget_bytes,
        } = policy;
        let label = match mode {
            ContextExtensionMode::LinearInterpolation => "linear context",
            ContextExtensionMode::UnscaledExtrapolation => "unscaled context",
        };
        let invalid = |msg: &str| ModelError::InvalidConfig(format!("{label} {msg}"));
        if self.architecture != ModelArchitecture::RustAi
            || self.rope_style != RopeStyle::HalfSplit
            || self.rope_scaling_factor != 1.0
            || self.sliding_window.is_some()
            || self.head_dim_override.is_some()
            || self.has_qkv_bias
            || self.has_qk_norm
        {
            return Err(invalid(
                "extension requires native unscaled RustAI full attention",
            ));
        }
        let max_target = self
            .max_seq_len
            .saturating_mul(4)
            .min(MAX_LINEAR_CONTEXT_TOKENS);
        if target <= self.max_seq_len || target > max_target {
            return Err(invalid(
                "target must exceed declared context, at most 4x and 131072 tokens",
            ));
        }
        let budget = storage_budget_bytes.min(MAX_LINEAR_CONTEXT_STORAGE_BYTES);
        // F32 K + V across every layer, both RoPE tables, score scratch
        // for every head (a conservative worker bound), decode score scratch
        // and token IDs/logprobs/encoded prompt buffers.
        let kv = self
            .kv_dim()
            .checked_mul(self.n_layers)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| invalid("KV size overflow"))?;
        let floats = kv
            .checked_add(self.head_dim())
            .and_then(|n| n.checked_add(self.n_heads))
            .and_then(|n| n.checked_add(5))
            .and_then(|n| n.checked_mul(target))
            .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
            .ok_or_else(|| invalid("storage size overflow"))?;
        if floats > budget {
            return Err(ModelError::InvalidConfig(format!(
                "{label} storage requires {floats} bytes; allowed {budget}"
            )));
        }
        let mut effective = self.clone();
        effective.max_seq_len = target;
        if mode == ContextExtensionMode::LinearInterpolation {
            effective.rope_scaling_factor = target as f32 / self.max_seq_len as f32;
        }
        effective.validate()?;
        Ok((effective, floats))
    }

    /// Validates all architectural invariants before allocating buffers or loading weights.
    pub fn validate(&self) -> Result<(), ModelError> {
        if self.vocab_size == 0 {
            return Err(ModelError::InvalidConfig("vocab_size must be > 0".into()));
        }
        if self.d_model == 0 {
            return Err(ModelError::InvalidConfig("d_model must be > 0".into()));
        }
        if self.n_layers == 0 {
            return Err(ModelError::InvalidConfig("n_layers must be > 0".into()));
        }
        if self.n_heads == 0 {
            return Err(ModelError::InvalidConfig("n_heads must be > 0".into()));
        }
        if self.n_kv_heads == 0 {
            return Err(ModelError::InvalidConfig("n_kv_heads must be > 0".into()));
        }
        if self.head_dim_override.is_none() && !self.d_model.is_multiple_of(self.n_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        if let Some(hd) = self.head_dim_override
            && hd == 0
        {
            return Err(ModelError::InvalidConfig(
                "head_dim_override must be > 0".into(),
            ));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ModelError::InvalidConfig(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if !self.head_dim().is_multiple_of(2) {
            return Err(ModelError::InvalidConfig(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim()
            )));
        }
        if self.d_ff == 0 {
            return Err(ModelError::InvalidConfig("d_ff must be > 0".into()));
        }
        if self.max_seq_len == 0 {
            return Err(ModelError::InvalidConfig("max_seq_len must be > 0".into()));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(ModelError::InvalidConfig(
                "rope_theta must be finite and > 0".into(),
            ));
        }
        if !self.rope_scaling_factor.is_finite() || self.rope_scaling_factor <= 0.0 {
            return Err(ModelError::InvalidConfig(
                "rope_scaling_factor must be finite and > 0".into(),
            ));
        }
        // Match the f32 operations used by RopeCache before allocating any table.
        // Positivity alone permits a subnormal factor whose reciprocal is infinite.
        let inv_scale = 1.0f32 / self.rope_scaling_factor;
        let last_position = (self.max_seq_len - 1) as f32;
        let max_position = last_position * inv_scale;
        // CUDA's table builder divides by the factor directly; f32 rounding
        // can overflow in one order but not the other at the numeric limit.
        let max_position_div = last_position / self.rope_scaling_factor;
        let hd = self.head_dim();
        let max_freq = if self.rope_theta < 1.0 {
            #[cfg(feature = "std")]
            {
                1.0f32 / self.rope_theta.powf((hd - 2) as f32 / hd as f32)
            }
            #[cfg(not(feature = "std"))]
            {
                if hd <= 2 {
                    1.0
                } else {
                    1.0f32 / self.rope_theta
                }
            }
        } else {
            1.0
        };
        if !inv_scale.is_finite()
            || !max_position.is_finite()
            || !max_position_div.is_finite()
            || !max_freq.is_finite()
            || !(max_position * max_freq).is_finite()
            || !(max_position_div * max_freq).is_finite()
        {
            return Err(ModelError::InvalidConfig(
                "RoPE frequency or scaled position exceeds f32 range".into(),
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(ModelError::InvalidConfig(
                "rms_norm_eps must be finite and > 0".into(),
            ));
        }
        if self.param_count().is_none() {
            return Err(ModelError::InvalidConfig(
                "model dimensions or parameter count exceed addressable size".into(),
            ));
        }
        Ok(())
    }

    /// Dimension of each attention head (`head_dim_override` or `d_model / n_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.head_dim_override {
            Some(hd) => hd,
            None => self.d_model / self.n_heads,
        }
    }

    /// Total width of Q projection (`n_heads * head_dim`, equals `d_model` on standard Llama/Qwen2/RustAI).
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim()
    }

    /// Total width of K/V projections (`n_kv_heads * head_dim`).
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    /// Number of query heads sharing each KV head (`n_heads / n_kv_heads`).
    #[must_use]
    pub const fn kv_groups(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Total unique parameters, including optional biases and norms.
    /// Returns `None` if head counts are zero or an intermediate size overflows.
    #[must_use]
    pub fn param_count(&self) -> Option<usize> {
        let d = self.d_model;
        if self.n_heads == 0 || self.n_kv_heads == 0 {
            return None;
        }
        let ff = self.d_ff;
        let hd = self.head_dim();
        let q = self.n_heads.checked_mul(hd)?;
        let kv = self.n_kv_heads.checked_mul(hd)?;
        let tok_emb = self.vocab_size.checked_mul(d)?;
        let qkv_bias = if self.has_qkv_bias {
            q.checked_add(kv)?.checked_add(kv)?
        } else {
            0
        };
        let qk_norm = if self.has_qk_norm {
            hd.checked_mul(2)?
        } else {
            0
        };
        let per_layer = d
            .checked_add(q.checked_mul(d)?)? // attn_norm + wq
            .checked_add(kv.checked_mul(d)?)? // wk
            .checked_add(kv.checked_mul(d)?)? // wv
            .checked_add(d.checked_mul(q)?)? // wo
            .checked_add(qkv_bias)?
            .checked_add(qk_norm)?
            .checked_add(d)? // ffn_norm
            .checked_add(ff.checked_mul(d)?)? // w_gate
            .checked_add(ff.checked_mul(d)?)? // w_up
            .checked_add(d.checked_mul(ff)?)?; // w_down
        let all_layers = per_layer.checked_mul(self.n_layers)?;
        let lm_head = if self.tie_embeddings { 0 } else { tok_emb };
        tok_emb
            .checked_add(all_layers)?
            .checked_add(d)?
            .checked_add(lm_head)
    }

    /// Number of weight tensors stored in this model.
    #[must_use]
    pub const fn tensor_count(&self) -> usize {
        let extra_global = if self.tie_embeddings { 0 } else { 1 };
        let extra_layer =
            (if self.has_qkv_bias { 3 } else { 0 }) + (if self.has_qk_norm { 2 } else { 0 });
        2 + self.n_layers * (9 + extra_layer) + extra_global
    }
}

/// Text generation and sampling parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub no_repeat_ngram: usize,
    pub seed: u64,
    pub stop_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
    pub return_logprobs: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self::chat()
    }
}

impl GenerationConfig {
    /// Deterministic greedy decoding configuration.
    #[must_use]
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            no_repeat_ngram: 0,
            seed: 42,
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            return_logprobs: false,
        }
    }

    /// Balanced chat generation preset matching `RustAI-100M v3.2` generation profiles.
    #[must_use]
    pub fn chat() -> Self {
        Self {
            max_tokens: 224,
            temperature: 0.35,
            top_k: 40,
            top_p: 0.90,
            min_p: 0.05,
            repetition_penalty: 1.10,
            frequency_penalty: 0.08,
            presence_penalty: 0.04,
            no_repeat_ngram: 6,
            seed: 42,
            stop_token_ids: Vec::new(),
            stop_sequences: vec![String::from("\nПользователь:"), String::from("\nUser:")],
            return_logprobs: false,
        }
    }

    /// Low-temperature code generation preset matching `RustAI-100M v3.2`.
    #[must_use]
    pub fn code() -> Self {
        Self {
            max_tokens: 288,
            temperature: 0.20,
            top_k: 40,
            top_p: 0.90,
            min_p: 0.05,
            repetition_penalty: 1.05,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            no_repeat_ngram: 10,
            seed: 42,
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            return_logprobs: false,
        }
    }
}

/// Engine runtime configuration controlling backend selection, threading, and memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeConfig {
    pub backend: BackendKind,
    /// Number of CPU worker threads (`None` = auto-detect physical cores).
    pub num_threads: Option<usize>,
    /// Use memory-mapped zero-copy model weight loading when supported by the format.
    pub use_mmap: bool,
    /// Optional override capping KV-cache maximum sequence length.
    pub max_context_override: Option<usize>,
    /// Storage data type for KV-cache (default `DType::F32`; supports `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`).
    pub kv_cache_dtype: DType,
    /// Optional mixed-precision KV-cache recent token window kept in exact `F32` while older tokens stay compressed (`0` = disabled).
    pub kv_recent_window: usize,
    /// Enable session-isolated prefix KV-cache reuse across repeated system prompts.
    pub enable_prefix_cache: bool,
    /// Enable detailed per-op timing instrumentation.
    pub enable_profiling: bool,
    /// Optional soft host memory cap in bytes.
    pub max_memory_bytes: Option<usize>,
    /// Optional explicit number of Transformer layers to offload to GPU (Hybrid CPU/GPU mode).
    pub gpu_layers: Option<usize>,
    /// Optional GPU VRAM budget cap in bytes (used for automatic Hybrid layer planning).
    pub vram_budget_bytes: Option<u64>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::Auto,
            num_threads: None,
            use_mmap: true,
            max_context_override: None,
            kv_cache_dtype: DType::F32,
            kv_recent_window: 0,
            enable_prefix_cache: false,
            enable_profiling: false,
            max_memory_bytes: None,
            gpu_layers: None,
            vram_budget_bytes: None,
        }
    }
}

/// Resolved execution context created when initializing a model or session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionContext {
    pub runtime: RuntimeConfig,
    pub active_backend: BackendKind,
    pub active_threads: usize,
    pub capabilities: DeviceCapabilities,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rustai_100m_param_count_exact() {
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 8192,
            d_model: 768,
            n_layers: 16,
            n_heads: 12,
            n_kv_heads: 4,
            d_ff: 1856,
            max_seq_len: 1024,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.kv_dim(), 256);
        assert_eq!(cfg.kv_groups(), 3);
        assert_eq!(cfg.param_count(), Some(99_902_208));
        assert_eq!(cfg.tensor_count(), 146);
    }
}
