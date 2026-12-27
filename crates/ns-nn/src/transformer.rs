//! Trainable decoder-only Transformer architecture (`ns-nn::transformer`) matching
//! RustAI-5M / 25M / 100M, Llama, Qwen2.5, and Qwen3 Dense via [`ModelConfig`].
//!
//! Includes zero-Python loading directly from existing `R5M1` (`.bin`) and `NSM1` (`.nsm`) files!

use std::path::Path;

use ns_autograd::{AutogradError, GradTensor, Graph, Parameter};
use ns_core::{DType, ModelConfig, RopeStyle};
use ns_formats::{NsmFile, R5m1File};

use crate::init::{InitScheme, Rng};
use crate::modules::{Dropout, Embedding, Linear, Module, ModuleList, RmsNorm};

/// Precomputed RoPE cosine & sine lookup tables `[max_seq_len, head_dim / 2]`.
#[derive(Debug, Clone)]
pub struct RopeCache {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub max_seq_len: usize,
    pub half_dim: usize,
    pub style: RopeStyle,
}

impl RopeCache {
    #[must_use]
    pub fn new(
        max_seq_len: usize,
        head_dim: usize,
        theta: f32,
        scaling: f32,
        style: RopeStyle,
    ) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq_len * half];
        let mut sin = vec![0.0f32; max_seq_len * half];
        for pos in 0..max_seq_len {
            let p = (pos as f64) / f64::from(scaling);
            for i in 0..half {
                let exponent = (2 * i) as f64 / (head_dim as f64);
                let freq = 1.0 / f64::from(theta).powf(exponent);
                let ang = p * freq;
                cos[pos * half + i] = ang.cos() as f32;
                sin[pos * half + i] = ang.sin() as f32;
            }
        }
        Self {
            cos,
            sin,
            max_seq_len,
            half_dim: half,
            style,
        }
    }
}

/// Grouped-Query Self-Attention block with RoPE and optional QKV bias / QK RMSNorm.
#[derive(Debug, Clone)]
pub struct Attention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub resid_drop: Dropout,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    training: bool,
}

impl Attention {
    pub fn new(
        layer_idx: usize,
        cfg: &ModelConfig,
        dropout: f32,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        let d = cfg.d_model;
        let hd = cfg.head_dim();
        let q_dim = cfg.n_heads * hd;
        let kv_dim = cfg.n_kv_heads * hd;
        let base_init = InitScheme::RustAi {
            std: 0.02,
            residual_layers: None,
        };
        let resid_init = InitScheme::RustAi {
            std: 0.02,
            residual_layers: Some(cfg.n_layers),
        };
        let pfx = format!("layers.{layer_idx}.attn");
        let wq = Linear::new(
            &format!("{pfx}.wq"),
            d,
            q_dim,
            cfg.has_qkv_bias,
            base_init,
            rng,
        )?;
        let wk = Linear::new(
            &format!("{pfx}.wk"),
            d,
            kv_dim,
            cfg.has_qkv_bias,
            base_init,
            rng,
        )?;
        let wv = Linear::new(
            &format!("{pfx}.wv"),
            d,
            kv_dim,
            cfg.has_qkv_bias,
            base_init,
            rng,
        )?;
        let wo = Linear::new(&format!("{pfx}.wo"), q_dim, d, false, resid_init, rng)?;
        let q_norm = if cfg.has_qk_norm {
            Some(RmsNorm::new(
                &format!("{pfx}.q_norm.weight"),
                hd,
                cfg.rms_norm_eps,
            )?)
        } else {
            None
        };
        let k_norm = if cfg.has_qk_norm {
            Some(RmsNorm::new(
                &format!("{pfx}.k_norm.weight"),
                hd,
                cfg.rms_norm_eps,
            )?)
        } else {
            None
        };
        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            resid_drop: Dropout::new(dropout, rng.next_u64()),
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
            training: true,
        })
    }

    pub fn forward(&self, x: &GradTensor, rope: &RopeCache) -> Result<GradTensor, AutogradError> {
        let sx = x.shape();
        if sx.len() != 3 {
            return Err(AutogradError::ShapeMismatch(format!(
                "Attention expects [B, S, D], got {sx:?}"
            )));
        }
        let (bsz, seq_len) = (sx[0], sx[1]);
        let hd = self.head_dim;

        let mut q = self
            .wq
            .forward(x)?
            .reshape(vec![bsz, seq_len, self.n_heads, hd])?;
        let mut k = self
            .wk
            .forward(x)?
            .reshape(vec![bsz, seq_len, self.n_kv_heads, hd])?;
        let v = self
            .wv
            .forward(x)?
            .reshape(vec![bsz, seq_len, self.n_kv_heads, hd])?
            .transpose(1, 2)?; // [B, H_kv, S, Hd]

        if let Some(ref qn) = self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(ref kn) = self.k_norm {
            k = kn.forward(&k)?;
        }

        let q = q
            .transpose(1, 2)?
            .apply_rope(&rope.cos, &rope.sin, rope.style)?;
        let k = k
            .transpose(1, 2)?
            .apply_rope(&rope.cos, &rope.sin, rope.style)?;

        let attn_out = GradTensor::causal_gqa_attention(&q, &k, &v, true)?; // [B, H, S, Hd]
        let merged = attn_out
            .transpose(1, 2)?
            .reshape(vec![bsz, seq_len, self.n_heads * hd])?;
        let proj = self.wo.forward(&merged)?;
        self.resid_drop.forward(&proj)
    }
}

impl Module for Attention {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        out.extend(self.wq.named_parameters());
        out.extend(self.wk.named_parameters());
        out.extend(self.wv.named_parameters());
        out.extend(self.wo.named_parameters());
        if let Some(ref qn) = self.q_norm {
            out.extend(qn.named_parameters());
        }
        if let Some(ref kn) = self.k_norm {
            out.extend(kn.named_parameters());
        }
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.wq.set_training(training);
        self.wk.set_training(training);
        self.wv.set_training(training);
        self.wo.set_training(training);
        self.resid_drop.set_training(training);
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// SwiGLU Feed-Forward Network (`w_down(silu(w_gate(x)) * w_up(x))`).
#[derive(Debug, Clone)]
pub struct FeedForward {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
    pub drop: Dropout,
    training: bool,
}

impl FeedForward {
    pub fn new(
        layer_idx: usize,
        cfg: &ModelConfig,
        dropout: f32,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        let base_init = InitScheme::RustAi {
            std: 0.02,
            residual_layers: None,
        };
        let resid_init = InitScheme::RustAi {
            std: 0.02,
            residual_layers: Some(cfg.n_layers),
        };
        let pfx = format!("layers.{layer_idx}.ffn");
        let w_gate = Linear::new(
            &format!("{pfx}.w_gate"),
            cfg.d_model,
            cfg.d_ff,
            false,
            base_init,
            rng,
        )?;
        let w_up = Linear::new(
            &format!("{pfx}.w_up"),
            cfg.d_model,
            cfg.d_ff,
            false,
            base_init,
            rng,
        )?;
        let w_down = Linear::new(
            &format!("{pfx}.w_down"),
            cfg.d_ff,
            cfg.d_model,
            false,
            resid_init,
            rng,
        )?;
        Ok(Self {
            w_gate,
            w_up,
            w_down,
            drop: Dropout::new(dropout, rng.next_u64()),
            training: true,
        })
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let g = self.w_gate.forward(x)?;
        let u = self.w_up.forward(x)?;
        let h = GradTensor::swiglu(&g, &u)?;
        let y = self.w_down.forward(&h)?;
        self.drop.forward(&y)
    }
}

impl Module for FeedForward {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        out.extend(self.w_gate.named_parameters());
        out.extend(self.w_up.named_parameters());
        out.extend(self.w_down.named_parameters());
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.w_gate.set_training(training);
        self.w_up.set_training(training);
        self.w_down.set_training(training);
        self.drop.set_training(training);
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Pre-RMSNorm decoder Transformer block matching RustAI / Llama / Qwen.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attn_norm: RmsNorm,
    pub attn: Attention,
    pub ffn_norm: RmsNorm,
    pub ffn: FeedForward,
    training: bool,
}

impl TransformerBlock {
    pub fn new(
        layer_idx: usize,
        cfg: &ModelConfig,
        dropout: f32,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        let attn_norm = RmsNorm::new(
            &format!("layers.{layer_idx}.attn_norm.weight"),
            cfg.d_model,
            cfg.rms_norm_eps,
        )?;
        let attn = Attention::new(layer_idx, cfg, dropout, rng)?;
        let ffn_norm = RmsNorm::new(
            &format!("layers.{layer_idx}.ffn_norm.weight"),
            cfg.d_model,
            cfg.rms_norm_eps,
        )?;
        let ffn = FeedForward::new(layer_idx, cfg, dropout, rng)?;
        Ok(Self {
            attn_norm,
            attn,
            ffn_norm,
            ffn,
            training: true,
        })
    }

    pub fn forward(&self, x: &GradTensor, rope: &RopeCache) -> Result<GradTensor, AutogradError> {
        let h = x.residual_add(&self.attn.forward(&self.attn_norm.forward(x)?, rope)?)?;
        let out = h.residual_add(&self.ffn.forward(&self.ffn_norm.forward(&h)?)?)?;
        Ok(out)
    }
}

impl Module for TransformerBlock {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        out.extend(self.attn_norm.named_parameters());
        out.extend(self.attn.named_parameters());
        out.extend(self.ffn_norm.named_parameters());
        out.extend(self.ffn.named_parameters());
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.attn_norm.set_training(training);
        self.attn.set_training(training);
        self.ffn_norm.set_training(training);
        self.ffn.set_training(training);
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Complete trainable Decoder-Only Causal Language Model (`RustAI-5M/25M/100M`, Llama, Qwen).
#[derive(Debug, Clone)]
pub struct CausalLanguageModel {
    pub config: ModelConfig,
    pub tok_emb: Embedding,
    pub emb_drop: Dropout,
    pub layers: ModuleList<TransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Linear,
    pub rope: RopeCache,
    training: bool,
}

/// Alias matching Spec §11 (`Transformer`).
pub type Transformer = CausalLanguageModel;

/// Canonical [`ModelConfig`] presets for the RustAI model family (verified from `RUSTAI_ARCHITECTURE.md`).
pub mod presets {
    use ns_core::{ModelArchitecture, ModelConfig};

    /// `RustAI-5M` (`5,029,824` unique params).
    #[must_use]
    pub fn rustai_5m() -> ModelConfig {
        ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 4096,
            d_model: 192,
            n_layers: 10,
            n_heads: 6,
            n_kv_heads: 3,
            d_ff: 544,
            max_seq_len: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        }
    }

    /// `RustAI-25M` (`25,176,960` unique params).
    #[must_use]
    pub fn rustai_25m() -> ModelConfig {
        ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 8192,
            d_model: 384,
            n_layers: 14,
            n_heads: 6,
            n_kv_heads: 2,
            d_ff: 1024,
            max_seq_len: 1024,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        }
    }

    /// `RustAI-100M` v3.0–v3.2 (`99,902,208` unique params).
    #[must_use]
    pub fn rustai_100m() -> ModelConfig {
        ModelConfig::default()
    }
}

impl CausalLanguageModel {
    /// Constructs a randomly initialized model following `ModelConfig` and deterministic `seed`.
    pub fn new(config: ModelConfig, dropout: f32, seed: u64) -> Result<Self, AutogradError> {
        config
            .validate()
            .map_err(|e| AutogradError::InvalidArgument(e.to_string()))?;
        let mut rng = Rng::seed_from_u64(seed);
        let tok_emb = Embedding::new(
            "tok_emb.weight",
            config.vocab_size,
            config.d_model,
            InitScheme::RustAi {
                std: 0.02,
                residual_layers: None,
            },
            &mut rng,
        )?;
        let emb_drop = Dropout::new(dropout, rng.next_u64());
        let mut blocks = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            blocks.push(TransformerBlock::new(i, &config, dropout, &mut rng)?);
        }
        let final_norm = RmsNorm::new("final_norm.weight", config.d_model, config.rms_norm_eps)?;
        let lm_head = if config.tie_embeddings {
            Linear::from_shared_weight(tok_emb.weight.clone())
        } else {
            Linear::new(
                "lm_head",
                config.d_model,
                config.vocab_size,
                false,
                InitScheme::RustAi {
                    std: 0.02,
                    residual_layers: None,
                },
                &mut rng,
            )?
        };
        let rope = RopeCache::new(
            config.max_seq_len,
            config.head_dim(),
            config.rope_theta,
            config.rope_scaling_factor,
            config.rope_style,
        );
        Ok(Self {
            config,
            tok_emb,
            emb_drop,
            layers: ModuleList::new(blocks),
            final_norm,
            lm_head,
            rope,
            training: true,
        })
    }

    /// Loads an existing RustAI `R5M1` (`.bin`) FP32 model directly for continued pretraining or SFT (ZERO Python!).
    pub fn from_r5m1<P: AsRef<Path>>(
        path: P,
        dropout: f32,
        seed: u64,
    ) -> Result<Self, AutogradError> {
        let r5 = R5m1File::open(path, true)
            .map_err(|e| AutogradError::InvalidArgument(format!("failed to open R5M1: {e}")))?;
        let cfg = r5.config().clone();
        let model = Self::new(cfg, dropout, seed)?;

        let mut map = std::collections::BTreeMap::new();
        for (idx, desc) in r5.tensors().iter().enumerate() {
            let data = if let Some(s) = r5.tensor_f32_zero_copy(idx) {
                s.to_vec()
            } else {
                r5.tensor_f32_owned(idx)
                    .map_err(|e| AutogradError::InvalidArgument(e.to_string()))?
            };
            map.insert(desc.name.clone(), (desc.shape.clone(), data));
        }
        model.load_state_dict(&map)?;
        Ok(model)
    }

    /// Loads an existing Neural Systems `NSM1` (`.nsm`) FP32/FP16/BF16 model for training (dequantizing to FP32 master weights).
    pub fn from_nsm<P: AsRef<Path>>(
        path: P,
        dropout: f32,
        seed: u64,
    ) -> Result<Self, AutogradError> {
        let nsm = NsmFile::open(path, true)
            .map_err(|e| AutogradError::InvalidArgument(format!("failed to open NSM1: {e}")))?;
        let cfg = nsm.config().clone();
        let model = Self::new(cfg, dropout, seed)?;

        let mut map = std::collections::BTreeMap::new();
        for desc in nsm.tensors() {
            let (_td, raw) = nsm.tensor_bytes(&desc.name).ok_or_else(|| {
                AutogradError::InvalidArgument(format!("missing NSM1 tensor '{}'", desc.name))
            })?;
            let data: Vec<f32> = match desc.dtype {
                DType::F32 => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect(),
                DType::BF16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                    .collect(),
                DType::F16 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_bits_to_f32_local(u16::from_le_bytes(c)))
                    .collect(),
                other => {
                    return Err(AutogradError::InvalidArgument(format!(
                        "NSM1 tensor '{}' dtype {} cannot be directly loaded as FP32 master weights",
                        desc.name,
                        other.name()
                    )));
                }
            };
            map.insert(desc.name.clone(), (desc.shape.clone(), data));
        }
        model.load_state_dict(&map)?;
        Ok(model)
    }

    /// Forward pass returning normalized final hidden states `[B, S, D]` (before LM head).
    pub fn forward_hidden(
        &self,
        graph: &Graph,
        token_ids: &[usize],
        bsz: usize,
        seq_len: usize,
    ) -> Result<GradTensor, AutogradError> {
        if seq_len > self.config.max_seq_len {
            return Err(AutogradError::InvalidArgument(format!(
                "seq_len {seq_len} exceeds model max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let mut h = self.tok_emb.forward(graph, &[bsz, seq_len], token_ids)?;
        h = self.emb_drop.forward(&h)?;
        for block in &self.layers.items {
            h = block.forward(&h, &self.rope)?;
        }
        self.final_norm.forward(&h)
    }

    /// Full forward pass returning vocabulary logits `[B, S, V]`.
    pub fn forward(
        &self,
        graph: &Graph,
        token_ids: &[usize],
        bsz: usize,
        seq_len: usize,
    ) -> Result<GradTensor, AutogradError> {
        let hidden = self.forward_hidden(graph, token_ids, bsz, seq_len)?;
        self.lm_head.forward(&hidden)
    }

    /// Total unique parameter count (deduplicating tied `tok_emb` / `lm_head`).
    #[must_use]
    pub fn num_parameters(&self) -> usize {
        self.param_store().trainable_param_count()
    }
}

impl Module for CausalLanguageModel {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        out.extend(self.tok_emb.named_parameters());
        out.extend(self.layers.named_parameters());
        out.extend(self.final_norm.named_parameters());
        if !self.config.tie_embeddings {
            out.extend(self.lm_head.named_parameters());
        }
        out
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.tok_emb.set_training(training);
        self.emb_drop.set_training(training);
        self.layers.set_training(training);
        self.final_norm.set_training(training);
        self.lm_head.set_training(training);
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

fn f16_bits_to_f32_local(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        let f32_frac = if frac == 0 {
            0
        } else {
            0x0040_0000 | (frac << 13)
        };
        return f32::from_bits(sign | 0x7F80_0000 | f32_frac);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}
