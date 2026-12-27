//! Universal model loader abstractions (`ModelLoader`, `ModelMetadata`, `TensorProvider`,
//! `WeightMapper`, `TokenizerProvider`, `ChatTemplate`, `ArchitectureRegistry`,
//! `ModelDescriptor`, `ModelCapabilities`).
//!
//! Decouples container formats (`R5M1`, `NSM1`, `SafeTensors`, `GGUF`), neural architectures
//! (`RustAI`, `Llama`, `Qwen2/2.5`, `Qwen3`), tensor storage, tokenizers, and chat templates.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::config::{ModelArchitecture, ModelConfig};
use crate::dtype::DType;
use crate::error::ModelError;

/// Supported on-disk model container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFormat {
    R5m1,
    Nsm1,
    SafeTensors,
    Gguf,
    Unknown,
}

impl ModelFormat {
    /// Canonical lowercase format name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::R5m1 => "r5m1",
            Self::Nsm1 => "nsm1",
            Self::SafeTensors => "safetensors",
            Self::Gguf => "gguf",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Architectural capabilities supported by a model family or specific checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModelCapabilities {
    pub supports_rmsnorm: bool,
    pub supports_rope: bool,
    pub supports_gqa: bool,
    pub supports_swiglu: bool,
    pub supports_qkv_bias: bool,
    pub supports_qk_norm: bool,
    pub supports_tied_embeddings: bool,
    pub supports_separate_lm_head: bool,
    pub supports_sliding_window: bool,
    pub supports_cpu: bool,
    pub supports_cuda: bool,
}

impl ModelCapabilities {
    /// Capabilities for dense decoder Transformer models (`RustAI`, `Llama`, `Qwen2/2.5`, `Qwen3`).
    #[must_use]
    pub const fn dense_decoder(has_qkv_bias: bool, has_qk_norm: bool) -> Self {
        Self {
            supports_rmsnorm: true,
            supports_rope: true,
            supports_gqa: true,
            supports_swiglu: true,
            supports_qkv_bias: has_qkv_bias,
            supports_qk_norm: has_qk_norm,
            supports_tied_embeddings: true,
            supports_separate_lm_head: true,
            supports_sliding_window: false,
            supports_cpu: true,
            supports_cuda: false,
        }
    }
}

/// Lightweight metadata extracted from a model file or directory without loading all weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelMetadata {
    pub format: ModelFormat,
    pub architecture: ModelArchitecture,
    pub name: String,
    pub config: ModelConfig,
    pub primary_dtype: DType,
    pub total_bytes: u64,
    pub tensor_count: usize,
    pub quantization_label: String,
    pub chat_template_kind: ChatTemplateKind,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub extra: BTreeMap<String, String>,
}

/// Complete descriptor combining metadata, capabilities, and estimated resource budgets.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDescriptor {
    pub metadata: ModelMetadata,
    pub capabilities: ModelCapabilities,
    pub estimated_ram_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub compatible: bool,
    pub compatibility_note: String,
}

impl ModelDescriptor {
    /// Estimates RAM/VRAM requirements for `metadata` at a given `context_len` and `kv_dtype`.
    #[must_use]
    pub fn from_metadata(
        metadata: ModelMetadata,
        capabilities: ModelCapabilities,
        context_len: usize,
        kv_dtype: DType,
    ) -> Self {
        let kv_elem_bytes = if kv_dtype == DType::F16 { 2u64 } else { 4u64 };
        let ctx = context_len.min(metadata.config.max_seq_len) as u64;
        let kv_bytes = (metadata.config.n_layers as u64)
            .saturating_mul(2)
            .saturating_mul(ctx)
            .saturating_mul(metadata.config.kv_dim() as u64)
            .saturating_mul(kv_elem_bytes);
        // Workspace overhead (~32 MB + prefill scratch)
        let workspace_bytes = 32u64 * 1024 * 1024
            + (metadata.config.d_ff as u64)
                .saturating_mul(64)
                .saturating_mul(8);
        let estimated_ram_bytes = metadata
            .total_bytes
            .saturating_add(kv_bytes)
            .saturating_add(workspace_bytes);
        let estimated_vram_bytes = metadata
            .total_bytes
            .saturating_add(kv_bytes)
            .saturating_add(workspace_bytes);
        let (compatible, compatibility_note) = match metadata.config.validate() {
            Ok(()) if !matches!(metadata.architecture, ModelArchitecture::Unknown) => {
                (true, "supported dense decoder architecture".to_string())
            }
            Ok(()) => (
                false,
                "unrecognized architecture family (supported: rustai, llama, qwen)".to_string(),
            ),
            Err(e) => (false, e.to_string()),
        };
        Self {
            metadata,
            capabilities,
            estimated_ram_bytes,
            estimated_vram_bytes,
            compatible,
            compatibility_note,
        }
    }
}

/// Canonical logical weight roles mapped independently of container naming conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightRole {
    TokenEmbedding,
    LmHead,
    FinalNorm,
    LayerAttnNorm(usize),
    LayerQWeight(usize),
    LayerQBias(usize),
    LayerQNorm(usize),
    LayerKWeight(usize),
    LayerKBias(usize),
    LayerKNorm(usize),
    LayerVWeight(usize),
    LayerVBias(usize),
    LayerOWeight(usize),
    LayerFfnNorm(usize),
    LayerGateWeight(usize),
    LayerUpWeight(usize),
    LayerDownWeight(usize),
}

/// Maps architecture- and format-specific tensor names to logical [`WeightRole`]s.
pub trait WeightMapper: Send + Sync {
    /// Returns candidate tensor names (in priority order) for `role`.
    fn candidate_names(&self, role: WeightRole) -> Vec<String>;
}

/// Built-in weight mapper for Hugging Face SafeTensors (`Llama` / `Qwen2` / `Qwen2.5` / `Qwen3` / `Mistral`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HfWeightMapper;

impl WeightMapper for HfWeightMapper {
    fn candidate_names(&self, role: WeightRole) -> Vec<String> {
        match role {
            WeightRole::TokenEmbedding => {
                vec!["model.embed_tokens.weight".into(), "tok_emb.weight".into()]
            }
            WeightRole::LmHead => vec!["lm_head.weight".into()],
            WeightRole::FinalNorm => vec!["model.norm.weight".into(), "final_norm.weight".into()],
            WeightRole::LayerAttnNorm(i) => vec![
                alloc::format!("model.layers.{i}.input_layernorm.weight"),
                alloc::format!("layers.{i}.attn_norm.weight"),
            ],
            WeightRole::LayerQWeight(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.q_proj.weight"),
                alloc::format!("layers.{i}.attn.wq.weight"),
            ],
            WeightRole::LayerQBias(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.q_proj.bias"),
                alloc::format!("layers.{i}.attn.wq.bias"),
            ],
            WeightRole::LayerQNorm(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.q_norm.weight"),
                alloc::format!("layers.{i}.attn.q_norm.weight"),
            ],
            WeightRole::LayerKWeight(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.k_proj.weight"),
                alloc::format!("layers.{i}.attn.wk.weight"),
            ],
            WeightRole::LayerKBias(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.k_proj.bias"),
                alloc::format!("layers.{i}.attn.wk.bias"),
            ],
            WeightRole::LayerKNorm(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.k_norm.weight"),
                alloc::format!("layers.{i}.attn.k_norm.weight"),
            ],
            WeightRole::LayerVWeight(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.v_proj.weight"),
                alloc::format!("layers.{i}.attn.wv.weight"),
            ],
            WeightRole::LayerVBias(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.v_proj.bias"),
                alloc::format!("layers.{i}.attn.wv.bias"),
            ],
            WeightRole::LayerOWeight(i) => vec![
                alloc::format!("model.layers.{i}.self_attn.o_proj.weight"),
                alloc::format!("layers.{i}.attn.wo.weight"),
            ],
            WeightRole::LayerFfnNorm(i) => vec![
                alloc::format!("model.layers.{i}.post_attention_layernorm.weight"),
                alloc::format!("layers.{i}.ffn_norm.weight"),
            ],
            WeightRole::LayerGateWeight(i) => vec![
                alloc::format!("model.layers.{i}.mlp.gate_proj.weight"),
                alloc::format!("layers.{i}.ffn.w_gate.weight"),
            ],
            WeightRole::LayerUpWeight(i) => vec![
                alloc::format!("model.layers.{i}.mlp.up_proj.weight"),
                alloc::format!("layers.{i}.ffn.w_up.weight"),
            ],
            WeightRole::LayerDownWeight(i) => vec![
                alloc::format!("model.layers.{i}.mlp.down_proj.weight"),
                alloc::format!("layers.{i}.ffn.w_down.weight"),
            ],
        }
    }
}

/// Built-in weight mapper for GGUF (`blk.{i}.*`, `token_embd.weight`, `output_norm.weight`, `output.weight`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GgufWeightMapper;

impl WeightMapper for GgufWeightMapper {
    fn candidate_names(&self, role: WeightRole) -> Vec<String> {
        match role {
            WeightRole::TokenEmbedding => vec!["token_embd.weight".into()],
            WeightRole::LmHead => vec!["output.weight".into()],
            WeightRole::FinalNorm => vec!["output_norm.weight".into()],
            WeightRole::LayerAttnNorm(i) => vec![alloc::format!("blk.{i}.attn_norm.weight")],
            WeightRole::LayerQWeight(i) => vec![alloc::format!("blk.{i}.attn_q.weight")],
            WeightRole::LayerQBias(i) => vec![alloc::format!("blk.{i}.attn_q.bias")],
            WeightRole::LayerQNorm(i) => vec![alloc::format!("blk.{i}.attn_q_norm.weight")],
            WeightRole::LayerKWeight(i) => vec![alloc::format!("blk.{i}.attn_k.weight")],
            WeightRole::LayerKBias(i) => vec![alloc::format!("blk.{i}.attn_k.bias")],
            WeightRole::LayerKNorm(i) => vec![alloc::format!("blk.{i}.attn_k_norm.weight")],
            WeightRole::LayerVWeight(i) => vec![alloc::format!("blk.{i}.attn_v.weight")],
            WeightRole::LayerVBias(i) => vec![alloc::format!("blk.{i}.attn_v.bias")],
            WeightRole::LayerOWeight(i) => vec![alloc::format!("blk.{i}.attn_output.weight")],
            WeightRole::LayerFfnNorm(i) => vec![alloc::format!("blk.{i}.ffn_norm.weight")],
            WeightRole::LayerGateWeight(i) => vec![alloc::format!("blk.{i}.ffn_gate.weight")],
            WeightRole::LayerUpWeight(i) => vec![alloc::format!("blk.{i}.ffn_up.weight")],
            WeightRole::LayerDownWeight(i) => vec![alloc::format!("blk.{i}.ffn_down.weight")],
        }
    }
}

/// Descriptor for a single raw tensor exposed by a [`TensorProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub byte_len: usize,
}

/// Abstract read-only provider of named raw tensors (implemented by R5M1, NSM1, SafeTensors, GGUF).
pub trait TensorProvider: Send + Sync {
    /// Lists all available tensor descriptors.
    fn tensor_infos(&self) -> Vec<RawTensorInfo>;
    /// Looks up raw bytes and descriptor for `name`.
    fn get_tensor_bytes(&self, name: &str) -> Option<(RawTensorInfo, &[u8])>;
}

/// Built-in chat prompt template styles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplateKind {
    /// RustAI `<|system|>` / `<|user|>` / `<|assistant|>` / `<|end|>` template.
    #[default]
    RustAi,
    /// ChatML `<|im_start|>role\ncontent<|im_end|>\n` (Qwen2 / Qwen2.5 / Qwen3 / SmolLM).
    ChatMl,
    /// TinyLlama / Zephyr `<|system|>\n...</s>\n<|user|>\n...</s>\n<|assistant|>\n`.
    Zephyr,
    /// Llama 3 `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`.
    Llama3,
    /// Llama 2 `[INST] <<SYS>> ... <</SYS>> ... [/INST]`.
    Llama2,
    /// Raw pass-through without chat framing.
    Raw,
}

/// Chat prompt formatting abstraction decoupled from model architecture.
pub trait ChatTemplate: Send + Sync {
    /// Returns canonical template kind.
    fn kind(&self) -> ChatTemplateKind;
    /// Formats a system prompt + multi-turn `(user, assistant)` history + current user message into text.
    fn format_chat(
        &self,
        system: Option<&str>,
        turns: &[(String, String)],
        current_user: &str,
    ) -> String;
}

/// Abstract tokenizer interface decoupled from tokenizer storage format (`R5TK`, HF `tokenizer.json`, GGUF).
pub trait TokenizerProvider: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32], skip_special: bool) -> String;
    fn decode_token_bytes(&self, token_id: u32, skip_special: bool) -> &[u8];
    fn bos_token_id(&self) -> Option<u32>;
    fn eos_token_ids(&self) -> &[u32];
}

/// Abstract format loader probing metadata and creating a [`TensorProvider`].
pub trait ModelLoader: Send + Sync {
    fn format(&self) -> ModelFormat;
    fn probe_metadata(&self, path: &str) -> Result<ModelMetadata, ModelError>;
}

/// Metadata entry registered in [`ArchitectureRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchitectureSpec {
    pub architecture: ModelArchitecture,
    pub aliases: Vec<String>,
    pub capabilities: ModelCapabilities,
    pub default_template: ChatTemplateKind,
}

/// Registry mapping Hugging Face `model_type` / `architectures` and GGUF `general.architecture`
/// strings to canonical [`ModelArchitecture`] specifications.
#[derive(Debug, Clone)]
pub struct ArchitectureRegistry {
    specs: Vec<ArchitectureSpec>,
}

impl Default for ArchitectureRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl ArchitectureRegistry {
    /// Creates a registry populated with all supported Phase II dense decoder architectures.
    #[must_use]
    pub fn with_builtins() -> Self {
        Self {
            specs: vec![
                ArchitectureSpec {
                    architecture: ModelArchitecture::RustAi,
                    aliases: vec!["rustai".into(), "rustgpt".into()],
                    capabilities: ModelCapabilities::dense_decoder(false, false),
                    default_template: ChatTemplateKind::RustAi,
                },
                ArchitectureSpec {
                    architecture: ModelArchitecture::Llama,
                    aliases: vec![
                        "llama".into(),
                        "llamaforcausallm".into(),
                        "mistral".into(),
                        "mistralforcausallm".into(),
                    ],
                    capabilities: ModelCapabilities::dense_decoder(false, false),
                    default_template: ChatTemplateKind::Zephyr,
                },
                ArchitectureSpec {
                    architecture: ModelArchitecture::Qwen,
                    aliases: vec![
                        "qwen2".into(),
                        "qwen2forcausallm".into(),
                        "qwen2.5".into(),
                        "qwen3".into(),
                        "qwen3forcausallm".into(),
                        "qwen".into(),
                    ],
                    capabilities: ModelCapabilities::dense_decoder(true, true),
                    default_template: ChatTemplateKind::ChatMl,
                },
            ],
        }
    }

    /// Associate a caller-confirmed compatible dense-checkpoint alias with an
    /// existing executable family. Registration affects only this registry
    /// instance; it cannot introduce new operators or replace a built-in alias.
    ///
    /// The alias is an ASCII architecture identifier, not a path or code. The host
    /// must establish actual compatibility before registering it.
    pub fn register_alias(
        &mut self,
        alias: &str,
        architecture: ModelArchitecture,
    ) -> Result<(), ModelError> {
        let alias = alias.trim().to_ascii_lowercase();
        if alias.is_empty()
            || alias.len() > 128
            || alias == "unknown"
            || !alias
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            return Err(ModelError::InvalidConfig(
                "invalid architecture alias".into(),
            ));
        }
        let existing = self.resolve(&alias);
        if let Some(spec) = existing {
            return if spec.architecture == architecture {
                Ok(())
            } else {
                Err(ModelError::InvalidConfig(
                    "architecture alias already belongs to another family".into(),
                ))
            };
        }
        if self
            .specs
            .iter()
            .map(|spec| spec.aliases.len())
            .sum::<usize>()
            >= 256
        {
            return Err(ModelError::InvalidConfig(
                "architecture alias capacity reached".into(),
            ));
        }
        let spec = self
            .specs
            .iter_mut()
            .find(|spec| spec.architecture == architecture)
            .ok_or_else(|| ModelError::UnsupportedArchitecture(architecture.to_string()))?;
        spec.aliases.push(alias);
        Ok(())
    }

    /// Resolve a HF architecture/class and model type consistently. Unknown
    /// names may be catalogued as Unknown; conflicting recognized families
    /// are rejected rather than silently selecting the wrong execution semantics.
    pub fn resolve_hf(
        &self,
        architecture: &str,
        model_type: &str,
    ) -> Result<ModelArchitecture, ModelError> {
        let a = self.resolve(architecture).map(|spec| spec.architecture);
        let b = self.resolve(model_type).map(|spec| spec.architecture);
        match (a, b) {
            (Some(a), Some(b)) if a != b => Err(ModelError::InvalidConfig(
                "conflicting Hugging Face architecture and model_type".into(),
            )),
            (Some(a), _) | (_, Some(a)) => Ok(a),
            _ => Ok(ModelArchitecture::Unknown),
        }
    }

    /// Resolves a Hugging Face `model_type`, `architectures[0]`, or GGUF `general.architecture` name.
    #[must_use]
    pub fn resolve(&self, name: &str) -> Option<&ArchitectureSpec> {
        let lower = name.trim().to_ascii_lowercase();
        self.specs
            .iter()
            .find(|s| s.aliases.iter().any(|a| a == &lower))
    }

    /// Returns all registered architecture specifications.
    #[must_use]
    pub fn all(&self) -> &[ArchitectureSpec] {
        &self.specs
    }
}
