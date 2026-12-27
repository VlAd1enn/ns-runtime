//! Zero-copy and owned universal model weight storage supporting:
//! - RustAI `R5M1` (`.bin`)
//! - Neural Systems `NSM1` (`.nsm`)
//! - Hugging Face `SafeTensors` (single-file or sharded directory, `F32`/`F16`/`BF16`)
//! - `GGUF` v2/v3 (`.gguf`, `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q2_K`..`Q8_K`)
//!
//! Supports optional QKV biases (Qwen2/2.5), optional per-head QK RMSNorm (Qwen3 Dense),
//! tied embeddings, and separate LM heads without expanding 2D quantized/BF16/F16 weights to FP32.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use ns_core::{
    ArchitectureRegistry, DType, FormatError, GgufWeightMapper, HfWeightMapper, ModelArchitecture,
    ModelConfig, ModelError, WeightMapper, WeightRole,
};
use ns_cpu::WeightMatrixRef;
use ns_formats::{GgufFile, GgufTokenizerMeta, NsmFile, R5m1File, SafeTensorsBundle};
use ns_quant::{
    Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QUANT_BLOCK_SIZE, bf16_bits_to_f32, dequantize_row_to_f32,
    f16_bits_to_f32,
};

/// Borrowed references to all weights of a single Transformer decoder layer.
#[derive(Debug, Clone, Copy)]
pub struct LayerWeightRefs<'a> {
    pub attn_norm: &'a [f32],
    pub wq: WeightMatrixRef<'a>,
    pub wk: WeightMatrixRef<'a>,
    pub wv: WeightMatrixRef<'a>,
    pub wo: WeightMatrixRef<'a>,
    pub bq: Option<&'a [f32]>,
    pub bk: Option<&'a [f32]>,
    pub bv: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub w_gate: WeightMatrixRef<'a>,
    pub w_up: WeightMatrixRef<'a>,
    pub w_down: WeightMatrixRef<'a>,
}

#[derive(Debug)]
struct OwnedLayerF32 {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

#[derive(Debug)]
struct OwnedModelF32 {
    config: ModelConfig,
    tok_emb: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    layers: Vec<OwnedLayerF32>,
    final_norm: Vec<f32>,
    file_bytes: usize,
}

#[derive(Debug)]
struct MappedLayerNames {
    wq: String,
    wk: String,
    wv: String,
    wo: String,
    w_gate: String,
    w_up: String,
    w_down: String,
}

impl MappedLayerNames {
    /// Logical row-major geometry consumed by the dense decoder, including GQA and
    /// architectures where the Q projection width differs from the residual width.
    fn matrices(&self, cfg: &ModelConfig) -> [(&str, [usize; 2]); 7] {
        let d = cfg.d_model;
        let q = cfg.q_dim();
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        [
            (&self.wq, [q, d]),
            (&self.wk, [kv, d]),
            (&self.wv, [kv, d]),
            (&self.wo, [d, q]),
            (&self.w_gate, [ff, d]),
            (&self.w_up, [ff, d]),
            (&self.w_down, [d, ff]),
        ]
    }
}

/// A container validates byte counts, not architectural axis order or kernel support.
fn validate_weight_geometry(
    name: &str,
    dtype: Option<DType>,
    actual: &[usize],
    expected: &[usize],
    quantized: bool,
) -> Result<(), ModelError> {
    let invalid = |reason| ModelError::InvalidWeight {
        name: name.into(),
        reason,
    };
    if actual != expected {
        return Err(invalid(format!(
            "expected shape {expected:?}, found {actual:?}"
        )));
    }
    match dtype {
        Some(DType::F32 | DType::F16 | DType::BF16) => Ok(()),
        Some(dt) if quantized && dt.is_quantized() => {
            if actual
                .last()
                .is_some_and(|width| width.is_multiple_of(dt.block_size()))
            {
                Ok(())
            } else {
                Err(invalid(format!(
                    "row width must be a multiple of the {}-element block for {dt:?}",
                    dt.block_size()
                )))
            }
        }
        _ => Err(invalid(format!("unsupported weight dtype {dtype:?}"))),
    }
}

/// Pre-converted F32 1D vectors (norms & biases) for a single layer (tiny: a few KB per layer).
#[derive(Debug)]
struct LayerVectorsF32 {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

#[derive(Debug)]
struct NsmLayerIndices {
    attn_norm: String,
    wq: String,
    wk: String,
    wv: String,
    wo: String,
    ffn_norm: String,
    w_gate: String,
    w_up: String,
    w_down: String,
}

#[derive(Debug)]
enum WeightSource {
    /// Zero-copy mmap or aligned-buffer `R5M1` FP32 model.
    R5m1ZeroCopy(R5m1File),
    /// Endian-converted or synthetic owned FP32 model.
    OwnedF32(OwnedModelF32),
    /// Zero-copy 64-byte aligned `.nsm` v1 model (supports F32/F16/BF16/Q8_0/Q4_0/Mixed).
    Nsm {
        file: NsmFile,
        layer_names: Vec<NsmLayerIndices>,
        primary_dtype: DType,
    },
    /// Zero-copy mmap'd single-file or sharded SafeTensors bundle (`F32`/`F16`/`BF16`).
    SafeTensors {
        bundle: SafeTensorsBundle,
        tok_emb_name: String,
        lm_head_name: Option<String>,
        final_norm: Vec<f32>,
        layers: Vec<(MappedLayerNames, LayerVectorsF32)>,
        aligned_f32: HashMap<String, Vec<f32>>,
        primary_dtype: DType,
    },
    /// Zero-copy mmap'd GGUF v2/v3 file (all standard & K-quant tensor types).
    Gguf {
        file: GgufFile,
        config: ModelConfig,
        tok_emb_name: String,
        lm_head_name: Option<String>,
        final_norm: Vec<f32>,
        layers: Vec<(MappedLayerNames, LayerVectorsF32)>,
        aligned_f32: HashMap<String, Vec<f32>>,
        primary_dtype: DType,
    },
}

/// Immutable, `Send + Sync` model weights shared safely across any number of inference sessions.
#[derive(Debug)]
pub struct ModelWeights {
    source: WeightSource,
}

impl ModelWeights {
    /// Loads a model automatically detecting directory (SafeTensors), `.safetensors`,
    /// `GGUF`, `R5M1`, or `NSM1`.
    pub fn load<P: AsRef<Path>>(path: P, use_mmap: bool) -> Result<Self, ModelError> {
        Self::load_with_registry(path, use_mmap, &ArchitectureRegistry::with_builtins())
    }

    /// Load actual dense weights using caller-registered compatible aliases.
    /// The registry cannot introduce new operators; normal geometry and dtype
    /// validation still runs. Binary R5M1/NSM formats carry canonical family IDs.
    pub fn load_with_registry<P: AsRef<Path>>(
        path: P,
        use_mmap: bool,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, ModelError> {
        let p = path.as_ref();
        if p.is_dir() {
            return Self::load_safetensors_with_registry(p, registry);
        }
        if p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            return Self::load_safetensors_with_registry(p, registry);
        }

        let mut magic = [0u8; 4];
        {
            let mut f = File::open(p).map_err(FormatError::from)?;
            f.read_exact(&mut magic)
                .map_err(|_| FormatError::UnexpectedEof {
                    context: "model magic bytes".into(),
                })?;
        }

        match &magic {
            b"R5M1" => Self::load_r5m1(p, use_mmap),
            b"NSM1" => Self::load_nsm(p, use_mmap),
            b"GGUF" => Self::load_gguf_with_registry(p, registry),
            other => Err(FormatError::InvalidMagic {
                expected: "R5M1, NSM1, GGUF, or SafeTensors".into(),
                actual: String::from_utf8_lossy(other).into_owned(),
            }
            .into()),
        }
    }

    /// Loads a single-file or sharded SafeTensors Hugging Face model directory/file with zero-copy mmap.
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<Self, ModelError> {
        Self::load_safetensors_with_registry(path, &ArchitectureRegistry::with_builtins())
    }

    pub fn load_safetensors_with_registry<P: AsRef<Path>>(
        path: P,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, ModelError> {
        let bundle = SafeTensorsBundle::open_with_registry(path, registry)?;
        let cfg = bundle.config().clone();
        if cfg.architecture == ModelArchitecture::Unknown {
            return Err(ModelError::UnsupportedArchitecture(
                bundle.model_type().to_owned(),
            ));
        }
        let mapper = HfWeightMapper;

        let resolve_req = |role: WeightRole, label: &str| -> Result<String, ModelError> {
            for cand in mapper.candidate_names(role) {
                if bundle.tensor(&cand).is_some() {
                    return Ok(cand);
                }
            }
            Err(ModelError::InvalidWeight {
                name: label.to_string(),
                reason: "missing required tensor in SafeTensors bundle".into(),
            })
        };
        let resolve_opt = |role: WeightRole| -> Option<String> {
            mapper
                .candidate_names(role)
                .into_iter()
                .find(|c| bundle.tensor(c).is_some())
        };
        let check_matrix = |name: &str, expected: &[usize]| -> Result<(), ModelError> {
            let (entry, _) = bundle
                .tensor(name)
                .ok_or_else(|| ModelError::InvalidWeight {
                    name: name.to_string(),
                    reason: "tensor missing".into(),
                })?;
            validate_weight_geometry(name, entry.ns_dtype(), &entry.shape, expected, false)
        };
        let load_vec_f32 = |name: &str, expected_len: usize| -> Result<Vec<f32>, ModelError> {
            let (entry, bytes) = bundle
                .tensor(name)
                .ok_or_else(|| ModelError::InvalidWeight {
                    name: name.to_string(),
                    reason: "tensor missing".into(),
                })?;
            validate_weight_geometry(name, entry.ns_dtype(), &entry.shape, &[expected_len], false)?;
            let dtype = entry.ns_dtype().ok_or_else(|| ModelError::InvalidWeight {
                name: name.to_string(),
                reason: format!("unsupported SafeTensors dtype '{}'", entry.dtype),
            })?;
            let mut out = vec![0.0f32; expected_len];
            dequantize_row_to_f32(dtype, bytes, &mut out).map_err(|e| {
                ModelError::InvalidWeight {
                    name: name.to_string(),
                    reason: e.to_string(),
                }
            })?;
            Ok(out)
        };

        let tok_emb_name = resolve_req(WeightRole::TokenEmbedding, "tok_emb")?;
        let lm_head_name = if cfg.tie_embeddings {
            None
        } else {
            resolve_opt(WeightRole::LmHead)
        };
        check_matrix(&tok_emb_name, &[cfg.vocab_size, cfg.d_model])?;
        if let Some(name) = &lm_head_name {
            check_matrix(name, &[cfg.vocab_size, cfg.d_model])?;
        }
        let fn_name = resolve_req(WeightRole::FinalNorm, "final_norm")?;
        let final_norm = load_vec_f32(&fn_name, cfg.d_model)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let an_name = resolve_req(WeightRole::LayerAttnNorm(i), "attn_norm")?;
            let fn_l_name = resolve_req(WeightRole::LayerFfnNorm(i), "ffn_norm")?;
            let names = MappedLayerNames {
                wq: resolve_req(WeightRole::LayerQWeight(i), "wq")?,
                wk: resolve_req(WeightRole::LayerKWeight(i), "wk")?,
                wv: resolve_req(WeightRole::LayerVWeight(i), "wv")?,
                wo: resolve_req(WeightRole::LayerOWeight(i), "wo")?,
                w_gate: resolve_req(WeightRole::LayerGateWeight(i), "w_gate")?,
                w_up: resolve_req(WeightRole::LayerUpWeight(i), "w_up")?,
                w_down: resolve_req(WeightRole::LayerDownWeight(i), "w_down")?,
            };
            for (name, expected) in names.matrices(&cfg) {
                check_matrix(name, &expected)?;
            }
            let vecs = LayerVectorsF32 {
                attn_norm: load_vec_f32(&an_name, cfg.d_model)?,
                ffn_norm: load_vec_f32(&fn_l_name, cfg.d_model)?,
                bq: match resolve_opt(WeightRole::LayerQBias(i)) {
                    Some(n) => Some(load_vec_f32(&n, cfg.q_dim())?),
                    None => None,
                },
                bk: match resolve_opt(WeightRole::LayerKBias(i)) {
                    Some(n) => Some(load_vec_f32(&n, cfg.kv_dim())?),
                    None => None,
                },
                bv: match resolve_opt(WeightRole::LayerVBias(i)) {
                    Some(n) => Some(load_vec_f32(&n, cfg.kv_dim())?),
                    None => None,
                },
                q_norm: match resolve_opt(WeightRole::LayerQNorm(i)) {
                    Some(n) => Some(load_vec_f32(&n, cfg.head_dim())?),
                    None => None,
                },
                k_norm: match resolve_opt(WeightRole::LayerKNorm(i)) {
                    Some(n) => Some(load_vec_f32(&n, cfg.head_dim())?),
                    None => None,
                },
            };
            layers.push((names, vecs));
        }

        let primary_dtype = layers
            .first()
            .and_then(|(n, _)| bundle.tensor(&n.wq))
            .and_then(|(e, _)| e.ns_dtype())
            .unwrap_or(DType::F32);

        // Materialize aligned F32 fallback ONLY for F32 2D tensors whose JSON header offset is unaligned.
        let mut aligned_f32 = HashMap::new();
        let mut cache_if_unaligned = |name: &str| {
            if let Some((entry, bytes)) = bundle.tensor(name)
                && entry.ns_dtype() == Some(DType::F32)
                && bundle.tensor_f32_zero_copy(name).is_none()
            {
                let vals: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                aligned_f32.insert(name.to_string(), vals);
            }
        };
        cache_if_unaligned(&tok_emb_name);
        if let Some(ref lm) = lm_head_name {
            cache_if_unaligned(lm);
        }
        for (n, _) in &layers {
            cache_if_unaligned(&n.wq);
            cache_if_unaligned(&n.wk);
            cache_if_unaligned(&n.wv);
            cache_if_unaligned(&n.wo);
            cache_if_unaligned(&n.w_gate);
            cache_if_unaligned(&n.w_up);
            cache_if_unaligned(&n.w_down);
        }

        Ok(Self {
            source: WeightSource::SafeTensors {
                bundle,
                tok_emb_name,
                lm_head_name,
                final_norm,
                layers,
                aligned_f32,
                primary_dtype,
            },
        })
    }

    /// Loads a GGUF v2/v3 model file with zero-copy mmap across all supported standard and K-quant types.
    pub fn load_gguf<P: AsRef<Path>>(path: P) -> Result<Self, ModelError> {
        Self::load_gguf_with_registry(path, &ArchitectureRegistry::with_builtins())
    }

    pub fn load_gguf_with_registry<P: AsRef<Path>>(
        path: P,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, ModelError> {
        let file = GgufFile::open(path)?;
        let config = file.extract_model_config_with_registry(registry)?;
        if config.architecture == ModelArchitecture::Unknown {
            return Err(ModelError::UnsupportedArchitecture(
                file.arch_name().to_owned(),
            ));
        }
        let mapper = GgufWeightMapper;

        let resolve_req = |role: WeightRole, label: &str| -> Result<String, ModelError> {
            for cand in mapper.candidate_names(role) {
                if file.tensor(&cand).is_some() {
                    return Ok(cand);
                }
            }
            Err(ModelError::InvalidWeight {
                name: label.to_string(),
                reason: "missing required tensor in GGUF file".into(),
            })
        };
        let resolve_opt = |role: WeightRole| -> Option<String> {
            mapper
                .candidate_names(role)
                .into_iter()
                .find(|c| file.tensor(c).is_some())
        };
        let load_vec_f32 = |name: &str, expected_len: usize| -> Result<Vec<f32>, ModelError> {
            let (info, bytes) = file.tensor(name).ok_or_else(|| ModelError::InvalidWeight {
                name: name.to_string(),
                reason: "tensor missing".into(),
            })?;
            validate_weight_geometry(name, info.dtype, &info.shape, &[expected_len], true)?;
            let dtype = info.dtype.ok_or_else(|| ModelError::InvalidWeight {
                name: name.to_string(),
                reason: format!("unsupported GGML type {}", info.ggml_type),
            })?;
            let mut out = vec![0.0f32; expected_len];
            dequantize_row_to_f32(dtype, bytes, &mut out).map_err(|e| {
                ModelError::InvalidWeight {
                    name: name.to_string(),
                    reason: e.to_string(),
                }
            })?;
            Ok(out)
        };
        let check_matrix = |name: &str, expected: &[usize]| -> Result<(), ModelError> {
            let (info, _) = file.tensor(name).ok_or_else(|| ModelError::InvalidWeight {
                name: name.into(),
                reason: "tensor missing".into(),
            })?;
            validate_weight_geometry(name, info.dtype, &info.shape, expected, true)
        };

        let tok_emb_name = resolve_req(WeightRole::TokenEmbedding, "token_embd.weight")?;
        check_matrix(&tok_emb_name, &[config.vocab_size, config.d_model])?;
        let lm_head_name = if config.tie_embeddings {
            None
        } else {
            let n = resolve_opt(WeightRole::LmHead);
            if let Some(ref name) = n {
                check_matrix(name, &[config.vocab_size, config.d_model])?;
            }
            n
        };
        let fn_name = resolve_req(WeightRole::FinalNorm, "output_norm.weight")?;
        let final_norm = load_vec_f32(&fn_name, config.d_model)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let an_name = resolve_req(WeightRole::LayerAttnNorm(i), "attn_norm")?;
            let fn_l_name = resolve_req(WeightRole::LayerFfnNorm(i), "ffn_norm")?;
            let names = MappedLayerNames {
                wq: resolve_req(WeightRole::LayerQWeight(i), "attn_q")?,
                wk: resolve_req(WeightRole::LayerKWeight(i), "attn_k")?,
                wv: resolve_req(WeightRole::LayerVWeight(i), "attn_v")?,
                wo: resolve_req(WeightRole::LayerOWeight(i), "attn_output")?,
                w_gate: resolve_req(WeightRole::LayerGateWeight(i), "ffn_gate")?,
                w_up: resolve_req(WeightRole::LayerUpWeight(i), "ffn_up")?,
                w_down: resolve_req(WeightRole::LayerDownWeight(i), "ffn_down")?,
            };
            for (name, expected) in names.matrices(&config) {
                check_matrix(name, &expected)?;
            }
            let vecs = LayerVectorsF32 {
                attn_norm: load_vec_f32(&an_name, config.d_model)?,
                ffn_norm: load_vec_f32(&fn_l_name, config.d_model)?,
                bq: match resolve_opt(WeightRole::LayerQBias(i)) {
                    Some(n) => Some(load_vec_f32(&n, config.q_dim())?),
                    None => None,
                },
                bk: match resolve_opt(WeightRole::LayerKBias(i)) {
                    Some(n) => Some(load_vec_f32(&n, config.kv_dim())?),
                    None => None,
                },
                bv: match resolve_opt(WeightRole::LayerVBias(i)) {
                    Some(n) => Some(load_vec_f32(&n, config.kv_dim())?),
                    None => None,
                },
                q_norm: match resolve_opt(WeightRole::LayerQNorm(i)) {
                    Some(n) => Some(load_vec_f32(&n, config.head_dim())?),
                    None => None,
                },
                k_norm: match resolve_opt(WeightRole::LayerKNorm(i)) {
                    Some(n) => Some(load_vec_f32(&n, config.head_dim())?),
                    None => None,
                },
            };
            layers.push((names, vecs));
        }

        let primary_dtype = layers
            .first()
            .and_then(|(n, _)| file.tensor(&n.w_gate))
            .and_then(|(info, _)| info.dtype)
            .unwrap_or(DType::F32);

        let mut aligned_f32 = HashMap::new();
        let mut cache_if_unaligned = |name: &str| {
            if let Some((info, bytes)) = file.tensor(name)
                && info.dtype == Some(DType::F32)
                && file.tensor_f32_zero_copy(name).is_none()
            {
                let vals: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                aligned_f32.insert(name.to_string(), vals);
            }
        };
        cache_if_unaligned(&tok_emb_name);
        if let Some(ref lm) = lm_head_name {
            cache_if_unaligned(lm);
        }
        for (n, _) in &layers {
            cache_if_unaligned(&n.wq);
            cache_if_unaligned(&n.wk);
            cache_if_unaligned(&n.wv);
            cache_if_unaligned(&n.wo);
            cache_if_unaligned(&n.w_gate);
            cache_if_unaligned(&n.w_up);
            cache_if_unaligned(&n.w_down);
        }

        Ok(Self {
            source: WeightSource::Gguf {
                file,
                config,
                tok_emb_name,
                lm_head_name,
                final_norm,
                layers,
                aligned_f32,
                primary_dtype,
            },
        })
    }

    /// Extracts embedded GGUF tokenizer metadata if this `ModelWeights` was loaded from `.gguf`.
    pub fn gguf_tokenizer_meta(&self) -> Result<Option<GgufTokenizerMeta>, ModelError> {
        match &self.source {
            WeightSource::Gguf { file, .. } => file.extract_tokenizer_meta().map(Some),
            _ => Ok(None),
        }
    }

    /// Loads a RustAI `R5M1` FP32 binary weight file.
    pub fn load_r5m1<P: AsRef<Path>>(path: P, use_mmap: bool) -> Result<Self, ModelError> {
        let file = R5m1File::open(path, use_mmap)?;
        if file.tensor_f32_zero_copy(0).is_some() {
            return Ok(Self {
                source: WeightSource::R5m1ZeroCopy(file),
            });
        }
        let cfg = file.config().clone();
        let file_bytes = file.file_bytes();
        let tok_emb = file.tensor_f32_owned(0)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let base = 1 + i * 9;
            layers.push(OwnedLayerF32 {
                attn_norm: file.tensor_f32_owned(base)?,
                wq: file.tensor_f32_owned(base + 1)?,
                wk: file.tensor_f32_owned(base + 2)?,
                wv: file.tensor_f32_owned(base + 3)?,
                wo: file.tensor_f32_owned(base + 4)?,
                bq: None,
                bk: None,
                bv: None,
                q_norm: None,
                k_norm: None,
                ffn_norm: file.tensor_f32_owned(base + 5)?,
                w_gate: file.tensor_f32_owned(base + 6)?,
                w_up: file.tensor_f32_owned(base + 7)?,
                w_down: file.tensor_f32_owned(base + 8)?,
            });
        }
        let final_norm = file.tensor_f32_owned(1 + cfg.n_layers * 9)?;
        Ok(Self {
            source: WeightSource::OwnedF32(OwnedModelF32 {
                config: cfg,
                tok_emb,
                lm_head: None,
                layers,
                final_norm,
                file_bytes,
            }),
        })
    }

    /// Loads a Neural Systems `.nsm` v1 model file (FP32, FP16, BF16, Q8_0, Q4_0, or mixed precision).
    pub fn load_nsm<P: AsRef<Path>>(path: P, use_mmap: bool) -> Result<Self, ModelError> {
        let file = NsmFile::open(path, use_mmap)?;
        let cfg = file.config();
        if cfg.architecture == ModelArchitecture::Unknown {
            return Err(ModelError::UnsupportedArchitecture(
                "NSM unknown architecture".into(),
            ));
        }
        // The container validates each payload against its own descriptor. Validate
        // every consumed descriptor against the decoder before passing it to kernels.
        let check = |name: &str, expected: &[usize], vector: bool| -> Result<(), ModelError> {
            let (desc, _) = file
                .tensor_bytes(name)
                .ok_or_else(|| ModelError::InvalidWeight {
                    name: name.into(),
                    reason: "missing required tensor in .nsm file".into(),
                })?;
            validate_weight_geometry(name, Some(desc.dtype), &desc.shape, expected, !vector)?;
            if (vector || desc.dtype == DType::F32) && file.tensor_f32_zero_copy(name).is_none() {
                return Err(ModelError::InvalidWeight {
                    name: name.into(),
                    reason: "NSM vectors and F32 matrices require aligned native F32 storage"
                        .into(),
                });
            }
            Ok(())
        };
        let d = cfg.d_model;
        let q = cfg.q_dim();
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        check("tok_emb.weight", &[cfg.vocab_size, d], false)?;
        check("final_norm.weight", &[d], true)?;
        if !cfg.tie_embeddings {
            check("lm_head.weight", &[cfg.vocab_size, d], false)?;
        }
        // Do not reserve using a file-supplied layer count unsupported by the
        // actual directory, even if individual tensor descriptors are consistent.
        if cfg.n_layers > file.tensors().len() / 9 {
            return Err(ModelError::InvalidConfig(
                "NSM has too few tensors for its declared layers".into(),
            ));
        }
        let mut layer_names = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let names = NsmLayerIndices {
                attn_norm: format!("layers.{i}.attn_norm.weight"),
                wq: format!("layers.{i}.attn.wq.weight"),
                wk: format!("layers.{i}.attn.wk.weight"),
                wv: format!("layers.{i}.attn.wv.weight"),
                wo: format!("layers.{i}.attn.wo.weight"),
                ffn_norm: format!("layers.{i}.ffn_norm.weight"),
                w_gate: format!("layers.{i}.ffn.w_gate.weight"),
                w_up: format!("layers.{i}.ffn.w_up.weight"),
                w_down: format!("layers.{i}.ffn.w_down.weight"),
            };
            for (name, shape) in [
                (&names.wq, [q, d]),
                (&names.wk, [kv, d]),
                (&names.wv, [kv, d]),
                (&names.wo, [d, q]),
                (&names.w_gate, [ff, d]),
                (&names.w_up, [ff, d]),
                (&names.w_down, [d, ff]),
            ] {
                check(name, &shape, false)?;
            }
            check(&names.attn_norm, &[d], true)?;
            check(&names.ffn_norm, &[d], true)?;
            for (suffix, width) in [
                ("attn.wq.bias", q),
                ("attn.wk.bias", kv),
                ("attn.wv.bias", kv),
                ("attn.q_norm.weight", cfg.head_dim()),
                ("attn.k_norm.weight", cfg.head_dim()),
            ] {
                let name = format!("layers.{i}.{suffix}");
                if file.tensor_bytes(&name).is_some() {
                    check(&name, &[width], true)?;
                }
            }
            layer_names.push(names);
        }

        let primary_dtype = file
            .tensor_bytes("layers.0.attn.wq.weight")
            .map(|(d, _)| d.dtype)
            .unwrap_or(DType::F32);

        Ok(Self {
            source: WeightSource::Nsm {
                file,
                layer_names,
                primary_dtype,
            },
        })
    }

    /// Constructs a small synthetic deterministic FP32 model in memory for unit/integration tests
    /// (supports optional QKV bias, QK-norm, and separate LM head!).
    pub fn synthetic_f32(config: ModelConfig, scale: f32) -> Result<Self, ModelError> {
        config.validate()?;
        let d = config.d_model;
        let q = config.q_dim();
        let kv = config.kv_dim();
        let ff = config.d_ff;
        let hd = config.head_dim();

        let mut gen_state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_val = || -> f32 {
            gen_state ^= gen_state << 13;
            gen_state ^= gen_state >> 7;
            gen_state ^= gen_state << 17;
            let u = ((gen_state >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        };

        let tok_emb: Vec<f32> = (0..config.vocab_size * d).map(|_| next_val()).collect();
        let lm_head = if config.tie_embeddings {
            None
        } else {
            Some((0..config.vocab_size * d).map(|_| next_val()).collect())
        };
        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(OwnedLayerF32 {
                attn_norm: vec![1.0; d],
                wq: (0..q * d).map(|_| next_val()).collect(),
                wk: (0..kv * d).map(|_| next_val()).collect(),
                wv: (0..kv * d).map(|_| next_val()).collect(),
                wo: (0..d * q).map(|_| next_val()).collect(),
                bq: if config.has_qkv_bias {
                    Some((0..q).map(|_| next_val()).collect())
                } else {
                    None
                },
                bk: if config.has_qkv_bias {
                    Some((0..kv).map(|_| next_val()).collect())
                } else {
                    None
                },
                bv: if config.has_qkv_bias {
                    Some((0..kv).map(|_| next_val()).collect())
                } else {
                    None
                },
                q_norm: if config.has_qk_norm {
                    Some(vec![1.0; hd])
                } else {
                    None
                },
                k_norm: if config.has_qk_norm {
                    Some(vec![1.0; hd])
                } else {
                    None
                },
                ffn_norm: vec![1.0; d],
                w_gate: (0..ff * d).map(|_| next_val()).collect(),
                w_up: (0..ff * d).map(|_| next_val()).collect(),
                w_down: (0..d * ff).map(|_| next_val()).collect(),
            });
        }
        let final_norm = vec![1.0; d];
        let file_bytes = config.param_count().unwrap_or(0) * 4;
        Ok(Self {
            source: WeightSource::OwnedF32(OwnedModelF32 {
                config,
                tok_emb,
                lm_head,
                layers,
                final_norm,
                file_bytes,
            }),
        })
    }

    /// Returns model configuration.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        match &self.source {
            WeightSource::R5m1ZeroCopy(f) => f.config(),
            WeightSource::OwnedF32(m) => &m.config,
            WeightSource::Nsm { file, .. } => file.config(),
            WeightSource::SafeTensors { bundle, .. } => bundle.config(),
            WeightSource::Gguf { config, .. } => config,
        }
    }

    /// Returns primary linear-layer weight data type.
    #[must_use]
    pub fn primary_dtype(&self) -> DType {
        match &self.source {
            WeightSource::R5m1ZeroCopy(_) | WeightSource::OwnedF32(_) => DType::F32,
            WeightSource::Nsm { primary_dtype, .. }
            | WeightSource::SafeTensors { primary_dtype, .. }
            | WeightSource::Gguf { primary_dtype, .. } => *primary_dtype,
        }
    }

    /// Returns embedding matrix data type (may differ in mixed-precision models).
    #[must_use]
    pub fn embedding_dtype(&self) -> DType {
        self.tok_emb_matrix().dtype()
    }

    /// Returns true if weights are zero-copy memory mapped from disk.
    #[must_use]
    pub fn is_mmap(&self) -> bool {
        match &self.source {
            WeightSource::R5m1ZeroCopy(f) => f.is_mmap(),
            WeightSource::OwnedF32(_) => false,
            WeightSource::Nsm { file, .. } => file.is_mmap(),
            WeightSource::SafeTensors { .. } | WeightSource::Gguf { .. } => true,
        }
    }

    /// Total weight file size in bytes.
    #[must_use]
    pub fn file_bytes(&self) -> usize {
        match &self.source {
            WeightSource::R5m1ZeroCopy(f) => f.file_bytes(),
            WeightSource::OwnedF32(m) => m.file_bytes,
            WeightSource::Nsm { file, .. } => file.file_bytes(),
            WeightSource::SafeTensors { bundle, .. } => bundle.total_bytes(),
            WeightSource::Gguf { file, .. } => file.file_bytes(),
        }
    }

    /// Touches every 4 KiB page of resident/mapped weights to measure true page-in latency.
    #[must_use]
    pub fn prefault_pages(&self) -> u8 {
        let mut acc = 0u8;
        let touch_slice = |bytes: &[u8], acc: &mut u8| {
            let mut off = 0usize;
            while off < bytes.len() {
                *acc = acc.wrapping_add(bytes[off]);
                off += 4096;
            }
            if let Some(&last) = bytes.last() {
                *acc = acc.wrapping_add(last);
            }
        };
        let touch_w = |w: WeightMatrixRef<'_>, acc: &mut u8| match w {
            WeightMatrixRef::F32(s) => {
                let mut i = 0usize;
                while i < s.len() {
                    *acc = acc.wrapping_add(s[i].to_bits() as u8);
                    i += 1024;
                }
            }
            WeightMatrixRef::F16(b)
            | WeightMatrixRef::BF16(b)
            | WeightMatrixRef::Q8_0(b)
            | WeightMatrixRef::Q4_0(b)
            | WeightMatrixRef::Gguf { data: b, .. } => touch_slice(b, acc),
        };
        touch_w(self.tok_emb_matrix(), &mut acc);
        for l in 0..self.config().n_layers {
            let lr = self.layer(l);
            touch_w(lr.wq, &mut acc);
            touch_w(lr.wk, &mut acc);
            touch_w(lr.wv, &mut acc);
            touch_w(lr.wo, &mut acc);
            touch_w(lr.w_gate, &mut acc);
            touch_w(lr.w_up, &mut acc);
            touch_w(lr.w_down, &mut acc);
        }
        acc
    }

    /// Verifies container integrity checksum if backed by `.nsm`.
    pub fn verify_integrity(&self) -> Result<(), FormatError> {
        match &self.source {
            WeightSource::Nsm { file, .. } => file.verify_payload_checksum(),
            _ => Ok(()),
        }
    }

    /// Returns format label (`"R5M1"`, `"NSM1"`, `"SafeTensors"`, `"GGUF"`, or `"in-memory"`).
    #[must_use]
    pub fn format_name(&self) -> &'static str {
        match &self.source {
            WeightSource::R5m1ZeroCopy(_) => "R5M1",
            WeightSource::OwnedF32(_) => "in-memory",
            WeightSource::Nsm { .. } => "NSM1",
            WeightSource::SafeTensors { .. } => "SafeTensors",
            WeightSource::Gguf { .. } => "GGUF",
        }
    }

    /// Copies token embedding row `token_id` into `dst[..d_model]`, dequantizing on the fly if quantized.
    pub fn lookup_embedding(&self, token_id: u32, dst: &mut [f32]) -> Result<(), ModelError> {
        let cfg = self.config();
        let tid = token_id as usize;
        if tid >= cfg.vocab_size {
            return Err(ModelError::TokenOutOfRange {
                token_id,
                vocab_size: cfg.vocab_size,
            });
        }
        let d = cfg.d_model;
        if dst.len() < d {
            return Err(ModelError::InvalidWeight {
                name: "tok_emb.weight".into(),
                reason: format!(
                    "destination embedding buffer too small: need {d}, got {}",
                    dst.len()
                ),
            });
        }
        match self.tok_emb_matrix() {
            WeightMatrixRef::F32(w) => {
                dst[..d].copy_from_slice(&w[tid * d..(tid + 1) * d]);
            }
            WeightMatrixRef::F16(b) => {
                let row = &b[tid * d * 2..(tid + 1) * d * 2];
                for (slot, &chunk) in dst[..d].iter_mut().zip(row.as_chunks::<2>().0) {
                    *slot = f16_bits_to_f32(u16::from_le_bytes(chunk));
                }
            }
            WeightMatrixRef::BF16(b) => {
                let row = &b[tid * d * 2..(tid + 1) * d * 2];
                for (slot, &chunk) in dst[..d].iter_mut().zip(row.as_chunks::<2>().0) {
                    *slot = bf16_bits_to_f32(u16::from_le_bytes(chunk));
                }
            }
            WeightMatrixRef::Q8_0(b) => {
                let row_bytes = (d / QUANT_BLOCK_SIZE) * Q8_0_BLOCK_BYTES;
                let row = &b[tid * row_bytes..(tid + 1) * row_bytes];
                for (blk, out_blk) in row
                    .as_chunks::<Q8_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(dst[..d].as_chunks_mut::<QUANT_BLOCK_SIZE>().0.iter_mut())
                {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    for (slot, &qb) in out_blk.iter_mut().zip(&blk[4..]) {
                        *slot = f32::from(qb as i8) * scale;
                    }
                }
            }
            WeightMatrixRef::Q4_0(b) => {
                let row_bytes = (d / QUANT_BLOCK_SIZE) * Q4_0_BLOCK_BYTES;
                let row = &b[tid * row_bytes..(tid + 1) * row_bytes];
                for (blk, out_blk) in row
                    .as_chunks::<Q4_0_BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(dst[..d].as_chunks_mut::<QUANT_BLOCK_SIZE>().0.iter_mut())
                {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    for (i, &packed) in blk[4..].iter().enumerate() {
                        out_blk[2 * i] = ((i32::from(packed & 0x0F) - 8) as f32) * scale;
                        out_blk[2 * i + 1] = ((i32::from(packed >> 4) - 8) as f32) * scale;
                    }
                }
            }
            WeightMatrixRef::Gguf { dtype, data } => {
                let row_bytes = (d / dtype.block_size()) * dtype.block_bytes();
                let row = &data[tid * row_bytes..(tid + 1) * row_bytes];
                dequantize_row_to_f32(dtype, row, &mut dst[..d]).map_err(|e| {
                    ModelError::InvalidWeight {
                        name: "token_embd.weight".into(),
                        reason: e.to_string(),
                    }
                })?;
            }
        }
        Ok(())
    }

    /// Returns token embedding matrix (also tied LM head when `tie_embeddings` is true).
    #[must_use]
    pub fn tok_emb_matrix(&self) -> WeightMatrixRef<'_> {
        match &self.source {
            WeightSource::R5m1ZeroCopy(f) => {
                WeightMatrixRef::F32(f.tensor_f32_zero_copy(0).unwrap_or(&[]))
            }
            WeightSource::OwnedF32(m) => WeightMatrixRef::F32(&m.tok_emb),
            WeightSource::Nsm { file, .. } => nsm_matrix_ref(file, "tok_emb.weight"),
            WeightSource::SafeTensors {
                bundle,
                tok_emb_name,
                aligned_f32,
                ..
            } => st_matrix_ref(bundle, tok_emb_name, aligned_f32),
            WeightSource::Gguf {
                file,
                tok_emb_name,
                aligned_f32,
                ..
            } => gguf_matrix_ref(file, tok_emb_name, aligned_f32),
        }
    }

    /// Returns LM head weight matrix.
    #[must_use]
    pub fn lm_head_matrix(&self) -> WeightMatrixRef<'_> {
        match &self.source {
            WeightSource::OwnedF32(m) => match &m.lm_head {
                Some(h) => WeightMatrixRef::F32(h),
                None => WeightMatrixRef::F32(&m.tok_emb),
            },
            WeightSource::Nsm { file, .. }
                if !file.config().tie_embeddings
                    && file.tensor_bytes("lm_head.weight").is_some() =>
            {
                nsm_matrix_ref(file, "lm_head.weight")
            }
            WeightSource::SafeTensors {
                bundle,
                lm_head_name: Some(name),
                aligned_f32,
                ..
            } => st_matrix_ref(bundle, name, aligned_f32),
            WeightSource::Gguf {
                file,
                lm_head_name: Some(name),
                aligned_f32,
                ..
            } => gguf_matrix_ref(file, name, aligned_f32),
            _ => self.tok_emb_matrix(),
        }
    }

    /// Returns final RMSNorm scale vector (`F32`).
    #[must_use]
    pub fn final_norm(&self) -> &[f32] {
        match &self.source {
            WeightSource::R5m1ZeroCopy(f) => {
                let idx = 1 + f.config().n_layers * 9;
                f.tensor_f32_zero_copy(idx).unwrap_or(&[])
            }
            WeightSource::OwnedF32(m) => &m.final_norm,
            WeightSource::Nsm { file, .. } => file
                .tensor_f32_zero_copy("final_norm.weight")
                .unwrap_or(&[]),
            WeightSource::SafeTensors { final_norm, .. }
            | WeightSource::Gguf { final_norm, .. } => final_norm,
        }
    }

    /// Returns borrowed weight references for Transformer layer `layer_idx`.
    #[must_use]
    pub fn layer(&self, layer_idx: usize) -> LayerWeightRefs<'_> {
        match &self.source {
            WeightSource::R5m1ZeroCopy(f) => {
                let b = 1 + layer_idx * 9;
                LayerWeightRefs {
                    attn_norm: f.tensor_f32_zero_copy(b).unwrap_or(&[]),
                    wq: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 1).unwrap_or(&[])),
                    wk: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 2).unwrap_or(&[])),
                    wv: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 3).unwrap_or(&[])),
                    wo: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 4).unwrap_or(&[])),
                    bq: None,
                    bk: None,
                    bv: None,
                    q_norm: None,
                    k_norm: None,
                    ffn_norm: f.tensor_f32_zero_copy(b + 5).unwrap_or(&[]),
                    w_gate: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 6).unwrap_or(&[])),
                    w_up: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 7).unwrap_or(&[])),
                    w_down: WeightMatrixRef::F32(f.tensor_f32_zero_copy(b + 8).unwrap_or(&[])),
                }
            }
            WeightSource::OwnedF32(m) => {
                let l = &m.layers[layer_idx];
                LayerWeightRefs {
                    attn_norm: &l.attn_norm,
                    wq: WeightMatrixRef::F32(&l.wq),
                    wk: WeightMatrixRef::F32(&l.wk),
                    wv: WeightMatrixRef::F32(&l.wv),
                    wo: WeightMatrixRef::F32(&l.wo),
                    bq: l.bq.as_deref(),
                    bk: l.bk.as_deref(),
                    bv: l.bv.as_deref(),
                    q_norm: l.q_norm.as_deref(),
                    k_norm: l.k_norm.as_deref(),
                    ffn_norm: &l.ffn_norm,
                    w_gate: WeightMatrixRef::F32(&l.w_gate),
                    w_up: WeightMatrixRef::F32(&l.w_up),
                    w_down: WeightMatrixRef::F32(&l.w_down),
                }
            }
            WeightSource::Nsm {
                file, layer_names, ..
            } => {
                let n = &layer_names[layer_idx];
                LayerWeightRefs {
                    attn_norm: file.tensor_f32_zero_copy(&n.attn_norm).unwrap_or(&[]),
                    wq: nsm_matrix_ref(file, &n.wq),
                    wk: nsm_matrix_ref(file, &n.wk),
                    wv: nsm_matrix_ref(file, &n.wv),
                    wo: nsm_matrix_ref(file, &n.wo),
                    bq: file.tensor_f32_zero_copy(&format!("layers.{layer_idx}.attn.wq.bias")),
                    bk: file.tensor_f32_zero_copy(&format!("layers.{layer_idx}.attn.wk.bias")),
                    bv: file.tensor_f32_zero_copy(&format!("layers.{layer_idx}.attn.wv.bias")),
                    q_norm: file
                        .tensor_f32_zero_copy(&format!("layers.{layer_idx}.attn.q_norm.weight")),
                    k_norm: file
                        .tensor_f32_zero_copy(&format!("layers.{layer_idx}.attn.k_norm.weight")),
                    ffn_norm: file.tensor_f32_zero_copy(&n.ffn_norm).unwrap_or(&[]),
                    w_gate: nsm_matrix_ref(file, &n.w_gate),
                    w_up: nsm_matrix_ref(file, &n.w_up),
                    w_down: nsm_matrix_ref(file, &n.w_down),
                }
            }
            WeightSource::SafeTensors {
                bundle,
                layers,
                aligned_f32,
                ..
            } => {
                let (n, v) = &layers[layer_idx];
                LayerWeightRefs {
                    attn_norm: &v.attn_norm,
                    wq: st_matrix_ref(bundle, &n.wq, aligned_f32),
                    wk: st_matrix_ref(bundle, &n.wk, aligned_f32),
                    wv: st_matrix_ref(bundle, &n.wv, aligned_f32),
                    wo: st_matrix_ref(bundle, &n.wo, aligned_f32),
                    bq: v.bq.as_deref(),
                    bk: v.bk.as_deref(),
                    bv: v.bv.as_deref(),
                    q_norm: v.q_norm.as_deref(),
                    k_norm: v.k_norm.as_deref(),
                    ffn_norm: &v.ffn_norm,
                    w_gate: st_matrix_ref(bundle, &n.w_gate, aligned_f32),
                    w_up: st_matrix_ref(bundle, &n.w_up, aligned_f32),
                    w_down: st_matrix_ref(bundle, &n.w_down, aligned_f32),
                }
            }
            WeightSource::Gguf {
                file,
                layers,
                aligned_f32,
                ..
            } => {
                let (n, v) = &layers[layer_idx];
                LayerWeightRefs {
                    attn_norm: &v.attn_norm,
                    wq: gguf_matrix_ref(file, &n.wq, aligned_f32),
                    wk: gguf_matrix_ref(file, &n.wk, aligned_f32),
                    wv: gguf_matrix_ref(file, &n.wv, aligned_f32),
                    wo: gguf_matrix_ref(file, &n.wo, aligned_f32),
                    bq: v.bq.as_deref(),
                    bk: v.bk.as_deref(),
                    bv: v.bv.as_deref(),
                    q_norm: v.q_norm.as_deref(),
                    k_norm: v.k_norm.as_deref(),
                    ffn_norm: &v.ffn_norm,
                    w_gate: gguf_matrix_ref(file, &n.w_gate, aligned_f32),
                    w_up: gguf_matrix_ref(file, &n.w_up, aligned_f32),
                    w_down: gguf_matrix_ref(file, &n.w_down, aligned_f32),
                }
            }
        }
    }
}

fn nsm_matrix_ref<'a>(file: &'a NsmFile, name: &str) -> WeightMatrixRef<'a> {
    if let Some((desc, bytes)) = file.tensor_bytes(name) {
        match desc.dtype {
            DType::F32 => WeightMatrixRef::F32(file.tensor_f32_zero_copy(name).unwrap_or(&[])),
            DType::F16 => WeightMatrixRef::F16(bytes),
            DType::BF16 => WeightMatrixRef::BF16(bytes),
            DType::Q8_0 => WeightMatrixRef::Q8_0(bytes),
            DType::Q4_0 => WeightMatrixRef::Q4_0(bytes),
            dt if dt.is_quantized() => WeightMatrixRef::Gguf {
                dtype: dt,
                data: bytes,
            },
            _ => WeightMatrixRef::F32(&[]),
        }
    } else {
        WeightMatrixRef::F32(&[])
    }
}

fn st_matrix_ref<'a>(
    bundle: &'a SafeTensorsBundle,
    name: &str,
    aligned_f32: &'a HashMap<String, Vec<f32>>,
) -> WeightMatrixRef<'a> {
    if let Some((entry, bytes)) = bundle.tensor(name) {
        match entry.ns_dtype() {
            Some(DType::F32) => {
                if let Some(zc) = bundle.tensor_f32_zero_copy(name) {
                    WeightMatrixRef::F32(zc)
                } else if let Some(owned) = aligned_f32.get(name) {
                    WeightMatrixRef::F32(owned.as_slice())
                } else {
                    WeightMatrixRef::F32(&[])
                }
            }
            Some(DType::F16) => WeightMatrixRef::F16(bytes),
            Some(DType::BF16) => WeightMatrixRef::BF16(bytes),
            _ => WeightMatrixRef::F32(&[]),
        }
    } else {
        WeightMatrixRef::F32(&[])
    }
}

fn gguf_matrix_ref<'a>(
    file: &'a GgufFile,
    name: &str,
    aligned_f32: &'a HashMap<String, Vec<f32>>,
) -> WeightMatrixRef<'a> {
    if let Some((info, bytes)) = file.tensor(name) {
        match info.dtype {
            Some(DType::F32) => {
                if let Some(zc) = file.tensor_f32_zero_copy(name) {
                    WeightMatrixRef::F32(zc)
                } else if let Some(owned) = aligned_f32.get(name) {
                    WeightMatrixRef::F32(owned.as_slice())
                } else {
                    WeightMatrixRef::F32(&[])
                }
            }
            Some(DType::F16) => WeightMatrixRef::F16(bytes),
            Some(DType::BF16) => WeightMatrixRef::BF16(bytes),
            Some(dt) if dt.is_quantized() => WeightMatrixRef::Gguf {
                dtype: dt,
                data: bytes,
            },
            _ => WeightMatrixRef::F32(&[]),
        }
    } else {
        WeightMatrixRef::F32(&[])
    }
}
