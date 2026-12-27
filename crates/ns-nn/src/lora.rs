//! Parameter-Efficient Fine-Tuning: **LoRA** & **QLoRA** (`ns-nn::lora`, Phase IV Spec §21).
//!
//! Features:
//! - [`LoraConfig`]: configurable rank `r`, scaling `alpha`, dropout, target linear modules,
//!   and optional 4-bit/8-bit frozen base quantization (`Q4_0` / `Q8_0`) for QLoRA.
//! - [`LoraLinear`]: frozen FP32 base weight `W` + trainable low-rank adapters `A [r, in]`
//!   (Kaiming uniform) and `B [out, r]` (zero-initialized so initial delta is identically zero),
//!   plus exact lossless [`LoraLinear::merge_into_base`].
//! - [`QLoraLinear`]: frozen quantized `Q4_0` (`5.0 bpw`) or `Q8_0` (`9.0 bpw`) base weights
//!   stored compactly via `ns-quant` with on-the-fly dequantization forward + trainable FP32
//!   LoRA adapters, reducing base weight RAM/VRAM by `~6.4×` (Q4_0) and optimizer state by `>98%`.
//! - [`LoraTransformer`]: wraps any [`CausalLanguageModel`] (`RustAI`, `Llama`, `Qwen2.5`)
//!   with LoRA or QLoRA adapters, supporting full autograd training, standalone adapter
//!   save/load (`NSLA` binary with CRC32), and lossless merge back into standard inference weights.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use ns_autograd::{AutogradError, GradTensor, Graph, Parameter};
use ns_core::{DType, ModelConfig};
use ns_quant::{dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0};

use crate::init::{InitScheme, Rng, initialize_weights};
use crate::modules::{Dropout, Embedding, Linear, Module, RmsNorm, StateDict};
use crate::transformer::{CausalLanguageModel, RopeCache};

const LORA_MAGIC: &[u8; 4] = b"NSLA";
const LORA_VERSION: u32 = 1;

/// Configuration for LoRA / QLoRA adaptation.
#[derive(Debug, Clone)]
pub struct LoraConfig {
    /// Low-rank bottleneck dimension `r` (e.g., `4`, `8`, `16`, `32`).
    pub rank: usize,
    /// Scaling numerator `alpha` (`scale = alpha / rank`).
    pub alpha: f32,
    /// Optional LoRA input dropout probability (`0.0` disables).
    pub dropout: f32,
    /// Target projection names: any subset of `["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"]`.
    pub target_modules: Vec<String>,
    /// Optional frozen base quantization dtype for **QLoRA**: `Some(DType::Q4_0)` or `Some(DType::Q8_0)`.
    /// `None` keeps frozen base weights in FP32 (standard LoRA).
    pub quantize_base: Option<DType>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            dropout: 0.0,
            target_modules: vec![
                "wq".into(),
                "wk".into(),
                "wv".into(),
                "wo".into(),
                "w_gate".into(),
                "w_up".into(),
                "w_down".into(),
            ],
            quantize_base: None,
        }
    }
}

impl LoraConfig {
    /// Standard attention-only LoRA (`wq`, `wk`, `wv`, `wo`).
    #[must_use]
    pub fn attention_only(rank: usize, alpha: f32) -> Self {
        Self {
            rank,
            alpha,
            dropout: 0.0,
            target_modules: vec!["wq".into(), "wk".into(), "wv".into(), "wo".into()],
            quantize_base: None,
        }
    }

    /// QLoRA configuration with frozen `Q4_0` base weights and trainable FP32 adapters.
    #[must_use]
    pub fn qlora_q4(rank: usize, alpha: f32) -> Self {
        Self {
            rank,
            alpha,
            dropout: 0.0,
            quantize_base: Some(DType::Q4_0),
            ..Self::default()
        }
    }

    /// QLoRA configuration with frozen `Q8_0` base weights and trainable FP32 adapters.
    #[must_use]
    pub fn qlora_q8(rank: usize, alpha: f32) -> Self {
        Self {
            rank,
            alpha,
            dropout: 0.0,
            quantize_base: Some(DType::Q8_0),
            ..Self::default()
        }
    }

    /// Effective adapter scaling factor `alpha / rank`.
    #[must_use]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank.max(1) as f32)
    }

    /// Returns whether `proj_name` (e.g. `"wq"`) should receive a LoRA adapter.
    #[must_use]
    pub fn targets(&self, proj_name: &str) -> bool {
        self.target_modules.iter().any(|t| t == proj_name)
    }
}

/// FP32 frozen base linear layer augmented with trainable low-rank adapters `A` and `B`:
/// `y = x @ W^T + bias + (alpha / r) * ((dropout(x) @ A^T) @ B^T)`.
#[derive(Debug, Clone)]
pub struct LoraLinear {
    pub name_prefix: String,
    pub base_weight: Parameter,
    pub base_bias: Option<Parameter>,
    pub lora_a: Parameter,
    pub lora_b: Parameter,
    pub dropout: Dropout,
    pub rank: usize,
    pub scaling: f32,
    pub in_features: usize,
    pub out_features: usize,
    training: bool,
}

impl LoraLinear {
    /// Wraps an existing [`Linear`] layer, freezing its base weight & bias and attaching
    /// Kaiming-initialized `lora_a` `[r, in]` and zero-initialized `lora_b` `[out, r]`.
    pub fn from_linear(
        base: &Linear,
        rank: usize,
        alpha: f32,
        dropout_p: f32,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        if rank == 0 {
            return Err(AutogradError::InvalidArgument(
                "LoRA rank must be >= 1".into(),
            ));
        }
        let name_prefix = base
            .weight
            .name
            .strip_suffix(".weight")
            .unwrap_or(&base.weight.name)
            .to_string();

        let mut base_weight = base.weight.clone();
        base_weight.set_requires_grad(false);
        let base_bias = base.bias.as_ref().map(|b| {
            let mut nb = b.clone();
            nb.set_requires_grad(false);
            nb
        });

        let a_data = initialize_weights(&[rank, base.in_features], InitScheme::KaimingUniform, rng);
        let b_data = vec![0.0f32; base.out_features * rank];
        let lora_a = Parameter::new(
            format!("{name_prefix}.lora_a"),
            vec![rank, base.in_features],
            a_data,
        )?;
        let lora_b = Parameter::new(
            format!("{name_prefix}.lora_b"),
            vec![base.out_features, rank],
            b_data,
        )?;

        Ok(Self {
            name_prefix,
            base_weight,
            base_bias,
            lora_a,
            lora_b,
            dropout: Dropout::new(dropout_p, rng.next_u64()),
            rank,
            scaling: alpha / (rank as f32),
            in_features: base.in_features,
            out_features: base.out_features,
            training: true,
        })
    }

    /// Forward pass: frozen base projection + scaled low-rank adapter delta.
    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let g = x.graph();
        let tw = g.param(&self.base_weight);
        let tb = self.base_bias.as_ref().map(|b| g.param(b));
        let y_base = x.linear(&tw, tb.as_ref())?;

        let xd = self.dropout.forward(x)?;
        let ta = g.param(&self.lora_a);
        let tb_lora = g.param(&self.lora_b);
        let low = xd.linear(&ta, None)?;
        let delta = low.linear(&tb_lora, None)?.scale(self.scaling);
        y_base.add(&delta)
    }

    /// Losslessly merges `W_merged = W_base + (alpha / r) * (B @ A)` into a standard [`Linear`]
    /// layer with zero inference overhead.
    pub fn merge_into_base(&self) -> Result<Linear, AutogradError> {
        let mut w = self.base_weight.data_vec();
        let a = self.lora_a.data_vec();
        let b = self.lora_b.data_vec();
        let (out_f, in_f, r) = (self.out_features, self.in_features, self.rank);
        for o in 0..out_f {
            for k in 0..r {
                let bk = b[o * r + k] * self.scaling;
                if bk == 0.0 {
                    continue;
                }
                let a_row = &a[k * in_f..(k + 1) * in_f];
                let w_row = &mut w[o * in_f..(o + 1) * in_f];
                for i in 0..in_f {
                    w_row[i] += bk * a_row[i];
                }
            }
        }
        let weight = Parameter::new(self.base_weight.name.clone(), vec![out_f, in_f], w)?;
        let bias = match &self.base_bias {
            Some(pb) => Some(Parameter::new(pb.name.clone(), pb.shape(), pb.data_vec())?),
            None => None,
        };
        let mut lin = Linear::from_shared_weight(weight);
        lin.bias = bias;
        lin.set_training(false);
        Ok(lin)
    }

    /// Number of trainable LoRA parameters (`r * (in + out)`).
    #[must_use]
    pub const fn trainable_params(&self) -> usize {
        self.rank * (self.in_features + self.out_features)
    }

    /// Number of frozen base parameters.
    #[must_use]
    pub const fn frozen_params(&self) -> usize {
        self.out_features * self.in_features
            + if self.base_bias.is_some() {
                self.out_features
            } else {
                0
            }
    }
}

impl Module for LoraLinear {
    /// Returns ONLY the trainable adapter parameters (`lora_a`, `lora_b`) so optimizers never
    /// allocate moments for frozen base weights!
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![
            (self.lora_a.name.clone(), self.lora_a.clone()),
            (self.lora_b.name.clone(), self.lora_b.clone()),
        ]
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.dropout.set_training(training);
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// **QLoRA** Linear layer: frozen base weight stored quantized in `Q4_0` (`5.0 bpw`) or
/// `Q8_0` (`9.0 bpw`) with on-the-fly dequantization forward + trainable FP32 LoRA adapters.
#[derive(Debug, Clone)]
pub struct QLoraLinear {
    pub name_prefix: String,
    pub base_dtype: DType,
    pub quantized_weight: Vec<u8>,
    pub base_bias: Option<Parameter>,
    pub lora_a: Parameter,
    pub lora_b: Parameter,
    pub dropout: Dropout,
    pub rank: usize,
    pub scaling: f32,
    pub in_features: usize,
    pub out_features: usize,
    training: bool,
}

impl QLoraLinear {
    /// Quantizes `base.weight` into `Q4_0` or `Q8_0`, discarding FP32 base storage and attaching
    /// trainable FP32 LoRA adapters `A [r, in]` and `B [out, r]`.
    pub fn from_linear(
        base: &Linear,
        base_dtype: DType,
        rank: usize,
        alpha: f32,
        dropout_p: f32,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        if rank == 0 {
            return Err(AutogradError::InvalidArgument(
                "QLoRA rank must be >= 1".into(),
            ));
        }
        let w_f32 = base.weight.data_vec();
        let quantized_weight = match base_dtype {
            DType::Q4_0 => quantize_q4_0(&w_f32).map_err(|e| {
                AutogradError::InvalidArgument(format!("QLoRA Q4_0 quant failed: {e}"))
            })?,
            DType::Q8_0 => quantize_q8_0(&w_f32).map_err(|e| {
                AutogradError::InvalidArgument(format!("QLoRA Q8_0 quant failed: {e}"))
            })?,
            other => {
                return Err(AutogradError::InvalidArgument(format!(
                    "QLoRA requires base_dtype Q4_0 or Q8_0, got {other}"
                )));
            }
        };

        let name_prefix = base
            .weight
            .name
            .strip_suffix(".weight")
            .unwrap_or(&base.weight.name)
            .to_string();
        let base_bias = base.bias.as_ref().map(|b| {
            let mut nb = b.clone();
            nb.set_requires_grad(false);
            nb
        });

        let a_data = initialize_weights(&[rank, base.in_features], InitScheme::KaimingUniform, rng);
        let b_data = vec![0.0f32; base.out_features * rank];
        let lora_a = Parameter::new(
            format!("{name_prefix}.lora_a"),
            vec![rank, base.in_features],
            a_data,
        )?;
        let lora_b = Parameter::new(
            format!("{name_prefix}.lora_b"),
            vec![base.out_features, rank],
            b_data,
        )?;

        Ok(Self {
            name_prefix,
            base_dtype,
            quantized_weight,
            base_bias,
            lora_a,
            lora_b,
            dropout: Dropout::new(dropout_p, rng.next_u64()),
            rank,
            scaling: alpha / (rank as f32),
            in_features: base.in_features,
            out_features: base.out_features,
            training: true,
        })
    }

    fn dequantize_base(&self) -> Result<Vec<f32>, AutogradError> {
        match self.base_dtype {
            DType::Q4_0 => dequantize_q4_0(&self.quantized_weight)
                .map_err(|e| AutogradError::InvalidArgument(format!("QLoRA Q4_0 dequant: {e}"))),
            DType::Q8_0 => dequantize_q8_0(&self.quantized_weight)
                .map_err(|e| AutogradError::InvalidArgument(format!("QLoRA Q8_0 dequant: {e}"))),
            other => Err(AutogradError::InvalidArgument(format!(
                "unsupported QLoRA base dtype {other}"
            ))),
        }
    }

    /// Forward pass: on-the-fly dequantized frozen base projection + trainable FP32 LoRA delta.
    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let g = x.graph();
        let w_deq = self.dequantize_base()?;
        let tw = g.tensor(vec![self.out_features, self.in_features], w_deq, false)?;
        let tb = self.base_bias.as_ref().map(|b| g.param(b));
        let y_base = x.linear(&tw, tb.as_ref())?;

        let xd = self.dropout.forward(x)?;
        let ta = g.param(&self.lora_a);
        let tb_lora = g.param(&self.lora_b);
        let low = xd.linear(&ta, None)?;
        let delta = low.linear(&tb_lora, None)?.scale(self.scaling);
        y_base.add(&delta)
    }

    /// Dequantizes base weights and merges the trained LoRA delta into an FP32 [`Linear`].
    pub fn merge_to_f32(&self) -> Result<Linear, AutogradError> {
        let mut w = self.dequantize_base()?;
        let a = self.lora_a.data_vec();
        let b = self.lora_b.data_vec();
        let (out_f, in_f, r) = (self.out_features, self.in_features, self.rank);
        for o in 0..out_f {
            for k in 0..r {
                let bk = b[o * r + k] * self.scaling;
                if bk == 0.0 {
                    continue;
                }
                let a_row = &a[k * in_f..(k + 1) * in_f];
                let w_row = &mut w[o * in_f..(o + 1) * in_f];
                for i in 0..in_f {
                    w_row[i] += bk * a_row[i];
                }
            }
        }
        let weight = Parameter::new(format!("{}.weight", self.name_prefix), vec![out_f, in_f], w)?;
        let bias = match &self.base_bias {
            Some(pb) => Some(Parameter::new(pb.name.clone(), pb.shape(), pb.data_vec())?),
            None => None,
        };
        let mut lin = Linear::from_shared_weight(weight);
        lin.bias = bias;
        lin.set_training(false);
        Ok(lin)
    }

    /// Compact quantized base weight bytes stored in memory.
    #[must_use]
    pub fn base_storage_bytes(&self) -> usize {
        self.quantized_weight.len()
    }

    /// Equivalent FP32 base weight bytes saved.
    #[must_use]
    pub const fn fp32_equivalent_bytes(&self) -> usize {
        self.out_features * self.in_features * 4
    }

    /// Trainable LoRA parameter count.
    #[must_use]
    pub const fn trainable_params(&self) -> usize {
        self.rank * (self.in_features + self.out_features)
    }
}

impl Module for QLoraLinear {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![
            (self.lora_a.name.clone(), self.lora_a.clone()),
            (self.lora_b.name.clone(), self.lora_b.clone()),
        ]
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        self.dropout.set_training(training);
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Unified linear projection inside [`LoraTransformer`]: frozen base, LoRA, or QLoRA.
#[derive(Debug, Clone)]
pub enum LoraProjection {
    Frozen(Linear),
    Lora(LoraLinear),
    QLora(QLoraLinear),
}

impl LoraProjection {
    fn wrap(
        base: &Linear,
        proj_tag: &str,
        cfg: &LoraConfig,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        if cfg.targets(proj_tag) {
            if let Some(qdt) = cfg.quantize_base {
                Ok(Self::QLora(QLoraLinear::from_linear(
                    base,
                    qdt,
                    cfg.rank,
                    cfg.alpha,
                    cfg.dropout,
                    rng,
                )?))
            } else {
                Ok(Self::Lora(LoraLinear::from_linear(
                    base,
                    cfg.rank,
                    cfg.alpha,
                    cfg.dropout,
                    rng,
                )?))
            }
        } else {
            let mut frozen = base.clone();
            frozen.weight.set_requires_grad(false);
            if let Some(ref mut b) = frozen.bias {
                b.set_requires_grad(false);
            }
            Ok(Self::Frozen(frozen))
        }
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        match self {
            Self::Frozen(l) => l.forward(x),
            Self::Lora(l) => l.forward(x),
            Self::QLora(l) => l.forward(x),
        }
    }

    pub fn merge_to_linear(&self) -> Result<Linear, AutogradError> {
        match self {
            Self::Frozen(l) => Ok(l.clone()),
            Self::Lora(l) => l.merge_into_base(),
            Self::QLora(l) => l.merge_to_f32(),
        }
    }

    pub fn base_bytes(&self) -> usize {
        match self {
            Self::Frozen(l) => l.in_features * l.out_features * 4,
            Self::Lora(l) => l.in_features * l.out_features * 4,
            Self::QLora(l) => l.base_storage_bytes(),
        }
    }

    pub fn trainable_params(&self) -> usize {
        match self {
            Self::Frozen(_) => 0,
            Self::Lora(l) => l.trainable_params(),
            Self::QLora(l) => l.trainable_params(),
        }
    }
}

impl Module for LoraProjection {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        match self {
            Self::Frozen(_) => Vec::new(),
            Self::Lora(l) => l.named_parameters(),
            Self::QLora(l) => l.named_parameters(),
        }
    }

    fn set_training(&mut self, training: bool) {
        match self {
            Self::Frozen(l) => l.set_training(training),
            Self::Lora(l) => l.set_training(training),
            Self::QLora(l) => l.set_training(training),
        }
    }

    fn is_training(&self) -> bool {
        match self {
            Self::Frozen(l) => l.is_training(),
            Self::Lora(l) => l.is_training(),
            Self::QLora(l) => l.is_training(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraBlock {
    pub attn_norm: RmsNorm,
    pub wq: LoraProjection,
    pub wk: LoraProjection,
    pub wv: LoraProjection,
    pub wo: LoraProjection,
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub ffn_norm: RmsNorm,
    pub w_gate: LoraProjection,
    pub w_up: LoraProjection,
    pub w_down: LoraProjection,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl LoraBlock {
    pub fn forward(&self, x: &GradTensor, rope: &RopeCache) -> Result<GradTensor, AutogradError> {
        let h_norm = self.attn_norm.forward(x)?;
        let sx = h_norm.shape();
        let (bsz, seq_len) = (sx[0], sx[1]);
        let hd = self.head_dim;

        let mut q = self
            .wq
            .forward(&h_norm)?
            .reshape(vec![bsz, seq_len, self.n_heads, hd])?;
        let mut k = self
            .wk
            .forward(&h_norm)?
            .reshape(vec![bsz, seq_len, self.n_kv_heads, hd])?;
        let v = self
            .wv
            .forward(&h_norm)?
            .reshape(vec![bsz, seq_len, self.n_kv_heads, hd])?
            .transpose(1, 2)?;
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
        let attn_out = GradTensor::causal_gqa_attention(&q, &k, &v, true)?
            .transpose(1, 2)?
            .reshape(vec![bsz, seq_len, self.n_heads * hd])?;
        let h = x.residual_add(&self.wo.forward(&attn_out)?)?;

        let fn_x = self.ffn_norm.forward(&h)?;
        let g = self.w_gate.forward(&fn_x)?;
        let u = self.w_up.forward(&fn_x)?;
        let sw = GradTensor::swiglu(&g, &u)?;
        h.residual_add(&self.w_down.forward(&sw)?)
    }
}

/// Memory footprint breakdown comparing full fine-tuning vs LoRA / QLoRA.
#[derive(Debug, Clone, Copy)]
pub struct LoraMemoryReport {
    pub total_base_params: usize,
    pub trainable_adapter_params: usize,
    pub trainable_ratio_pct: f64,
    pub full_ft_weights_and_opt_bytes: usize,
    pub lora_weights_and_opt_bytes: usize,
    pub memory_reduction_ratio: f64,
}

/// Complete LoRA / QLoRA adapted decoder-only Transformer wrapping any [`CausalLanguageModel`].
#[derive(Debug, Clone)]
pub struct LoraTransformer {
    pub config: ModelConfig,
    pub lora_config: LoraConfig,
    pub tok_emb: Embedding,
    pub layers: Vec<LoraBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Linear,
    pub rope: RopeCache,
    training: bool,
}

impl LoraTransformer {
    /// Adapts `base` by freezing all base weights (quantizing target projections to `Q4_0`/`Q8_0`
    /// if `lora_cfg.quantize_base.is_some()`) and attaching trainable low-rank adapters.
    pub fn from_model(
        base: &CausalLanguageModel,
        lora_cfg: LoraConfig,
        seed: u64,
    ) -> Result<Self, AutogradError> {
        let mut rng = Rng::seed_from_u64(seed);
        let mut tok_emb = base.tok_emb.clone();
        tok_emb.weight.set_requires_grad(false);
        let mut final_norm = base.final_norm.clone();
        final_norm.weight.set_requires_grad(false);
        let mut lm_head = base.lm_head.clone();
        lm_head.weight.set_requires_grad(false);
        if let Some(ref mut b) = lm_head.bias {
            b.set_requires_grad(false);
        }

        let mut layers = Vec::with_capacity(base.layers.len());
        for blk in &base.layers.items {
            let mut attn_norm = blk.attn_norm.clone();
            attn_norm.weight.set_requires_grad(false);
            let mut ffn_norm = blk.ffn_norm.clone();
            ffn_norm.weight.set_requires_grad(false);
            let q_norm = blk.attn.q_norm.clone().map(|mut n| {
                n.weight.set_requires_grad(false);
                n
            });
            let k_norm = blk.attn.k_norm.clone().map(|mut n| {
                n.weight.set_requires_grad(false);
                n
            });

            layers.push(LoraBlock {
                attn_norm,
                wq: LoraProjection::wrap(&blk.attn.wq, "wq", &lora_cfg, &mut rng)?,
                wk: LoraProjection::wrap(&blk.attn.wk, "wk", &lora_cfg, &mut rng)?,
                wv: LoraProjection::wrap(&blk.attn.wv, "wv", &lora_cfg, &mut rng)?,
                wo: LoraProjection::wrap(&blk.attn.wo, "wo", &lora_cfg, &mut rng)?,
                q_norm,
                k_norm,
                ffn_norm,
                w_gate: LoraProjection::wrap(&blk.ffn.w_gate, "w_gate", &lora_cfg, &mut rng)?,
                w_up: LoraProjection::wrap(&blk.ffn.w_up, "w_up", &lora_cfg, &mut rng)?,
                w_down: LoraProjection::wrap(&blk.ffn.w_down, "w_down", &lora_cfg, &mut rng)?,
                n_heads: blk.attn.n_heads,
                n_kv_heads: blk.attn.n_kv_heads,
                head_dim: blk.attn.head_dim,
            });
        }

        Ok(Self {
            config: base.config.clone(),
            lora_config: lora_cfg,
            tok_emb,
            layers,
            final_norm,
            lm_head,
            rope: base.rope.clone(),
            training: true,
        })
    }

    /// Forward pass returning logits `[B, S, vocab_size]` with gradients flowing strictly into
    /// the trainable LoRA adapters.
    pub fn forward(
        &self,
        graph: &Graph,
        batch_size: usize,
        seq_len: usize,
        token_ids: &[usize],
    ) -> Result<GradTensor, AutogradError> {
        let mut h = self
            .tok_emb
            .forward(graph, &[batch_size, seq_len], token_ids)?;
        for blk in &self.layers {
            h = blk.forward(&h, &self.rope)?;
        }
        let normed = self.final_norm.forward(&h)?;
        self.lm_head.forward(&normed)
    }

    /// Merges all trained LoRA/QLoRA adapters back into a standard inference-ready
    /// [`CausalLanguageModel`] with zero runtime adapter overhead.
    pub fn merge_into_model(&self) -> Result<CausalLanguageModel, AutogradError> {
        let mut out = CausalLanguageModel::new(self.config.clone(), 0.0, 42)?;
        out.tok_emb
            .weight
            .set_data(self.tok_emb.weight.data_vec())?;
        out.final_norm
            .weight
            .set_data(self.final_norm.weight.data_vec())?;
        if !self.config.tie_embeddings {
            out.lm_head
                .weight
                .set_data(self.lm_head.weight.data_vec())?;
        }
        for (dst, src) in out.layers.items.iter_mut().zip(&self.layers) {
            dst.attn_norm
                .weight
                .set_data(src.attn_norm.weight.data_vec())?;
            dst.ffn_norm
                .weight
                .set_data(src.ffn_norm.weight.data_vec())?;
            dst.attn.wq = src.wq.merge_to_linear()?;
            dst.attn.wk = src.wk.merge_to_linear()?;
            dst.attn.wv = src.wv.merge_to_linear()?;
            dst.attn.wo = src.wo.merge_to_linear()?;
            dst.ffn.w_gate = src.w_gate.merge_to_linear()?;
            dst.ffn.w_up = src.w_up.merge_to_linear()?;
            dst.ffn.w_down = src.w_down.merge_to_linear()?;
        }
        Ok(out)
    }

    /// Analytical + actual memory savings report vs full FP32/AdamW fine-tuning.
    #[must_use]
    pub fn memory_report(&self) -> LoraMemoryReport {
        let base_params = self.config.param_count().unwrap_or(0);
        let trainable: usize = self
            .layers
            .iter()
            .map(|b| {
                b.wq.trainable_params()
                    + b.wk.trainable_params()
                    + b.wv.trainable_params()
                    + b.wo.trainable_params()
                    + b.w_gate.trainable_params()
                    + b.w_up.trainable_params()
                    + b.w_down.trainable_params()
            })
            .sum();
        let layer_base_bytes: usize = self
            .layers
            .iter()
            .map(|b| {
                b.wq.base_bytes()
                    + b.wk.base_bytes()
                    + b.wv.base_bytes()
                    + b.wo.base_bytes()
                    + b.w_gate.base_bytes()
                    + b.w_up.base_bytes()
                    + b.w_down.base_bytes()
            })
            .sum();
        let emb_bytes = self.tok_emb.vocab_size * self.tok_emb.d_model * 4;
        // Full FT: 4B weights + 4B grads + 8B AdamW = 16 B/param
        let full_ft_bytes = base_params * 16;
        // LoRA/QLoRA: base storage + 16B per trainable adapter param
        let lora_bytes = emb_bytes + layer_base_bytes + trainable * 16;
        LoraMemoryReport {
            total_base_params: base_params,
            trainable_adapter_params: trainable,
            trainable_ratio_pct: if base_params > 0 {
                (trainable as f64) * 100.0 / (base_params as f64)
            } else {
                0.0
            },
            full_ft_weights_and_opt_bytes: full_ft_bytes,
            lora_weights_and_opt_bytes: lora_bytes,
            memory_reduction_ratio: (full_ft_bytes as f64) / (lora_bytes.max(1) as f64),
        }
    }
}

impl Module for LoraTransformer {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        for blk in &self.layers {
            out.extend(blk.wq.named_parameters());
            out.extend(blk.wk.named_parameters());
            out.extend(blk.wv.named_parameters());
            out.extend(blk.wo.named_parameters());
            out.extend(blk.w_gate.named_parameters());
            out.extend(blk.w_up.named_parameters());
            out.extend(blk.w_down.named_parameters());
        }
        out
    }

    fn set_training(&mut self, training: bool) {
        self.training = training;
        for blk in &mut self.layers {
            blk.wq.set_training(training);
            blk.wk.set_training(training);
            blk.wv.set_training(training);
            blk.wo.set_training(training);
            blk.w_gate.set_training(training);
            blk.w_up.set_training(training);
            blk.w_down.set_training(training);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Persists standalone LoRA adapter weights (`StateDict` + config metadata) in compact
/// CRC32-verified `NSLA` binary format.
pub fn save_lora_adapters<P: AsRef<Path>>(
    path: P,
    cfg: &LoraConfig,
    state: &StateDict,
) -> Result<usize, AutogradError> {
    let mut payload = Vec::new();
    payload.extend_from_slice(LORA_MAGIC);
    payload.extend_from_slice(&LORA_VERSION.to_le_bytes());
    payload.extend_from_slice(&(cfg.rank as u32).to_le_bytes());
    payload.extend_from_slice(&cfg.alpha.to_le_bytes());
    payload.extend_from_slice(&(state.len() as u32).to_le_bytes());
    for (name, (shape, vals)) in state {
        let nb = name.as_bytes();
        payload.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        payload.extend_from_slice(nb);
        payload.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape {
            payload.extend_from_slice(&(d as u64).to_le_bytes());
        }
        payload.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    let crc = crc32_ieee(&payload);
    payload.extend_from_slice(&crc.to_le_bytes());

    let mut f = File::create(path.as_ref())
        .map_err(|e| AutogradError::InvalidArgument(format!("create adapter file: {e}")))?;
    f.write_all(&payload)
        .map_err(|e| AutogradError::InvalidArgument(format!("write adapter file: {e}")))?;
    Ok(payload.len())
}

/// Loads and CRC32-verifies standalone LoRA adapters saved via [`save_lora_adapters`].
pub fn load_lora_adapters<P: AsRef<Path>>(
    path: P,
) -> Result<(usize, f32, StateDict), AutogradError> {
    let mut buf = Vec::new();
    File::open(path.as_ref())
        .and_then(|mut f| f.read_to_end(&mut buf))
        .map_err(|e| AutogradError::InvalidArgument(format!("read adapter file: {e}")))?;
    if buf.len() < 24 || &buf[..4] != LORA_MAGIC {
        return Err(AutogradError::InvalidArgument(
            "invalid NSLA LoRA adapter header".into(),
        ));
    }
    let body = &buf[..buf.len() - 4];
    let stored_crc = u32::from_le_bytes(buf[buf.len() - 4..].try_into().unwrap_or([0; 4]));
    if crc32_ieee(body) != stored_crc {
        return Err(AutogradError::InvalidArgument(
            "LoRA adapter CRC32 checksum mismatch".into(),
        ));
    }
    let mut cur = 4usize;
    let rd_u32 = |c: &mut usize| -> Result<u32, AutogradError> {
        let s = body
            .get(*c..*c + 4)
            .ok_or_else(|| AutogradError::InvalidArgument("truncated NSLA adapter".into()))?;
        *c += 4;
        Ok(u32::from_le_bytes(s.try_into().unwrap_or([0; 4])))
    };
    let rd_u64 = |c: &mut usize| -> Result<u64, AutogradError> {
        let s = body
            .get(*c..*c + 8)
            .ok_or_else(|| AutogradError::InvalidArgument("truncated NSLA adapter".into()))?;
        *c += 8;
        Ok(u64::from_le_bytes(s.try_into().unwrap_or([0; 8])))
    };
    let ver = rd_u32(&mut cur)?;
    if ver != LORA_VERSION {
        return Err(AutogradError::InvalidArgument(format!(
            "unsupported NSLA version {ver}"
        )));
    }
    let rank = rd_u32(&mut cur)? as usize;
    let alpha = f32::from_bits(rd_u32(&mut cur)?);
    let n_tensors = rd_u32(&mut cur)? as usize;
    let mut state = BTreeMap::new();
    for _ in 0..n_tensors {
        let nlen = rd_u32(&mut cur)? as usize;
        let nb = body
            .get(cur..cur + nlen)
            .ok_or_else(|| AutogradError::InvalidArgument("truncated tensor name".into()))?;
        cur += nlen;
        let name = String::from_utf8(nb.to_vec())
            .map_err(|_| AutogradError::InvalidArgument("invalid UTF-8 tensor name".into()))?;
        let ndim = rd_u32(&mut cur)? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(rd_u64(&mut cur)? as usize);
        }
        let nvals = rd_u64(&mut cur)? as usize;
        let mut vals = Vec::with_capacity(nvals);
        for _ in 0..nvals {
            vals.push(f32::from_bits(rd_u32(&mut cur)?));
        }
        state.insert(name, (shape, vals));
    }
    Ok((rank, alpha, state))
}
