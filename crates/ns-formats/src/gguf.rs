//! Full GGUF v2/v3 pure-Rust parser, validator, metadata extractor, and zero-copy tensor loader.
//!
//! Independently implements the GGUF binary specification without llama.cpp or GGML.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use ns_core::{
    ArchitectureRegistry, DType, FormatError, ModelArchitecture, ModelConfig, ModelError,
    RawTensorInfo, RopeStyle, TensorProvider,
};
use ns_memory::MmapFile;

/// Parsed GGUF binary header summary (fast header-only probe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufHeaderInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub file_bytes: u64,
}

/// Validates and reads a GGUF file header without loading tensor payloads.
pub fn inspect_gguf<P: AsRef<Path>>(path: P) -> Result<GgufHeaderInfo, FormatError> {
    let mut file = File::open(path.as_ref())?;
    let file_bytes = file.metadata()?.len();
    let mut buf = [0u8; 24];
    file.read_exact(&mut buf)
        .map_err(|_| FormatError::UnexpectedEof {
            context: "GGUF 24-byte header".into(),
        })?;
    if &buf[0..4] != b"GGUF" {
        return Err(FormatError::InvalidMagic {
            expected: "GGUF".into(),
            actual: String::from_utf8_lossy(&buf[0..4]).into_owned(),
        });
    }
    let version = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    if version != 2 && version != 3 {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let tensor_count = u64::from_le_bytes([
        buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
    ]);
    let metadata_kv_count = u64::from_le_bytes([
        buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
    ]);
    Ok(GgufHeaderInfo {
        version,
        tensor_count,
        metadata_kv_count,
        file_bytes,
    })
}

/// Typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    #[must_use]
    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::I8(v) => Some(i32::from(v)),
            Self::I16(v) => Some(i32::from(v)),
            Self::I32(v) => Some(v),
            Self::U8(v) => Some(i32::from(v)),
            Self::U16(v) => Some(i32::from(v)),
            Self::U32(v) => i32::try_from(v).ok(),
            Self::I64(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor inside a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML inner-first dimensions (`[ne0, ne1, ...]`). For a 2D weight matrix `[rows, cols]`,
    /// `dims = [cols, rows]`.
    pub ggml_dims: Vec<usize>,
    /// Row-major C-order logical shape (`dims` reversed).
    pub shape: Vec<usize>,
    /// Raw GGML type ID from the GGUF header.
    pub ggml_type: u32,
    /// Mapped Neural Systems [`DType`], if supported.
    pub dtype: Option<DType>,
    /// Absolute byte offset in the file (`data_offset + rel_offset`).
    pub abs_offset: usize,
    /// Validated tensor byte length.
    pub byte_len: usize,
}

/// Extracted tokenizer metadata embedded in a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTokenizerMeta {
    pub model_kind: String,
    pub pre_kind: Option<String>,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_space_prefix: bool,
    pub chat_template: Option<String>,
}

/// Maps GGML `ggml_type` enum ID to Neural Systems [`DType`].
#[must_use]
pub const fn ggml_type_to_dtype(ty: u32) -> Option<DType> {
    match ty {
        0 => Some(DType::F32),
        1 => Some(DType::F16),
        2 => Some(DType::GgufQ4_0),
        3 => Some(DType::GgufQ4_1),
        6 => Some(DType::GgufQ5_0),
        7 => Some(DType::GgufQ5_1),
        8 => Some(DType::GgufQ8_0),
        10 => Some(DType::GgufQ2K),
        11 => Some(DType::GgufQ3K),
        12 => Some(DType::GgufQ4K),
        13 => Some(DType::GgufQ5K),
        14 => Some(DType::GgufQ6K),
        15 => Some(DType::GgufQ8K),
        30 => Some(DType::BF16),
        _ => None,
    }
}

/// Human-readable GGML type name.
#[must_use]
pub const fn ggml_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

/// Loaded zero-copy GGUF v2/v3 file with full validated metadata and tensor directory.
#[derive(Debug)]
pub struct GgufFile {
    mmap: Arc<MmapFile>,
    version: u32,
    alignment: usize,
    data_offset: usize,
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<GgufTensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Opens, parses, and fully bounds-checks a GGUF v2 or v3 file.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let mmap = Arc::new(MmapFile::open(path)?);
        let raw = mmap.as_bytes();
        let mut r = GgufCursor { bytes: raw, pos: 0 };

        let magic = r.read_bytes(4, "GGUF magic")?;
        if magic != b"GGUF" {
            return Err(FormatError::InvalidMagic {
                expected: "GGUF".into(),
                actual: String::from_utf8_lossy(magic).into_owned(),
            });
        }
        let version = r.read_u32("GGUF version")?;
        if version != 2 && version != 3 {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let tensor_count = r.read_u64("GGUF tensor_count")?;
        let kv_count = r.read_u64("GGUF metadata_kv_count")?;
        if tensor_count > 100_000 || kv_count > 100_000 {
            return Err(FormatError::InvalidHeader(format!(
                "GGUF excessive header counts: tensors={tensor_count}, kvs={kv_count}"
            )));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = r.read_string("GGUF metadata key")?;
            // A second value must not silently disable an earlier declaration,
            // particularly an unsupported attention window.
            if metadata.contains_key(&key) {
                return Err(FormatError::InvalidHeader(format!(
                    "duplicate GGUF metadata key '{key}'"
                )));
            }
            let val_type = r.read_u32("GGUF metadata type")?;
            let val = r.read_value(val_type, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_usize)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(32);

        let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.read_string("GGUF tensor name")?;
            let n_dims = r.read_u32("GGUF tensor n_dims")? as usize;
            if n_dims > 8 {
                return Err(FormatError::InvalidHeader(format!(
                    "GGUF tensor '{name}' has excessive rank {n_dims}"
                )));
            }
            let mut ggml_dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(r.read_u64("GGUF tensor dim")?).map_err(|_| {
                    FormatError::InvalidHeader(format!("tensor '{name}' dim overflows usize"))
                })?;
                ggml_dims.push(d);
            }
            let ggml_type = r.read_u32("GGUF tensor type")?;
            let rel_offset = usize::try_from(r.read_u64("GGUF tensor offset")?).map_err(|_| {
                FormatError::InvalidHeader(format!("tensor '{name}' offset overflows usize"))
            })?;
            raw_tensors.push((name, ggml_dims, ggml_type, rel_offset));
        }

        let data_offset = align_up(r.pos, alignment);
        if data_offset > raw.len() {
            return Err(FormatError::UnexpectedEof {
                context: "GGUF aligned tensor data start".into(),
            });
        }

        let mut tensors = Vec::with_capacity(raw_tensors.len());
        let mut tensor_index = HashMap::with_capacity(raw_tensors.len());

        for (idx, (name, ggml_dims, ggml_type, rel_offset)) in raw_tensors.into_iter().enumerate() {
            let dtype = ggml_type_to_dtype(ggml_type);
            let mut shape = ggml_dims.clone();
            shape.reverse();

            let byte_len = if let Some(dt) = dtype {
                let numel = ggml_dims.iter().try_fold(1usize, |acc, &d| {
                    acc.checked_mul(d).ok_or_else(|| {
                        FormatError::InvalidHeader(format!("tensor '{name}' numel overflow"))
                    })
                })?;
                // Inner-most GGML dimension ne0 must be divisible by block size for quantized tensors
                if dt.is_quantized() {
                    let ne0 = ggml_dims.first().copied().unwrap_or(0);
                    let bs = dt.block_size();
                    if !ne0.is_multiple_of(bs) {
                        return Err(FormatError::InvalidHeader(format!(
                            "tensor '{name}' inner dim {ne0} not divisible by block size {bs}"
                        )));
                    }
                }
                dt.storage_bytes(numel).map_err(|e| {
                    FormatError::InvalidHeader(format!("tensor '{name}' storage error: {e}"))
                })?
            } else {
                0
            };

            let abs_offset =
                data_offset
                    .checked_add(rel_offset)
                    .ok_or(FormatError::InvalidOffset {
                        offset: rel_offset as u64,
                        len: byte_len as u64,
                        file_len: raw.len() as u64,
                    })?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or(FormatError::InvalidOffset {
                    offset: abs_offset as u64,
                    len: byte_len as u64,
                    file_len: raw.len() as u64,
                })?;
            if end > raw.len() {
                return Err(FormatError::InvalidOffset {
                    offset: abs_offset as u64,
                    len: byte_len as u64,
                    file_len: raw.len() as u64,
                });
            }

            tensor_index.insert(name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name,
                ggml_dims,
                shape,
                ggml_type,
                dtype,
                abs_offset,
                byte_len,
            });
        }

        Ok(Self {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    #[must_use]
    pub const fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[must_use]
    pub fn file_bytes(&self) -> usize {
        self.mmap.len()
    }

    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    #[must_use]
    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    #[must_use]
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    #[must_use]
    pub fn meta_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(GgufValue::as_usize)
    }

    #[must_use]
    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    #[must_use]
    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    #[must_use]
    pub fn arch_name(&self) -> &str {
        self.meta_str("general.architecture").unwrap_or("unknown")
    }

    #[must_use]
    pub fn model_name(&self) -> &str {
        self.meta_str("general.name").unwrap_or(self.arch_name())
    }

    /// Returns tensor descriptor & raw zero-copy bytes by exact tensor name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<(&GgufTensorInfo, &[u8])> {
        let &idx = self.tensor_index.get(name)?;
        let info = &self.tensors[idx];
        let raw = self.mmap.as_bytes();
        Some((info, &raw[info.abs_offset..info.abs_offset + info.byte_len]))
    }

    /// Returns zero-copy `&[f32]` view if tensor `name` is aligned `F32`.
    #[must_use]
    pub fn tensor_f32_zero_copy(&self, name: &str) -> Option<&[f32]> {
        let &idx = self.tensor_index.get(name)?;
        let info = &self.tensors[idx];
        if info.dtype != Some(DType::F32) || !info.byte_len.is_multiple_of(4) {
            return None;
        }
        self.mmap
            .f32_slice_if_aligned(info.abs_offset, info.byte_len / 4)
    }

    /// Extracts [`ModelConfig`] from GGUF architecture metadata and tensor descriptors.
    pub fn extract_model_config(&self) -> Result<ModelConfig, ModelError> {
        self.extract_model_config_with_registry(&ArchitectureRegistry::with_builtins())
    }

    /// Extract architecture geometry with an explicit host-owned alias registry.
    pub fn extract_model_config_with_registry(
        &self,
        registry: &ArchitectureRegistry,
    ) -> Result<ModelConfig, ModelError> {
        let arch_key = self.arch_name();
        let architecture = registry
            .resolve(arch_key)
            .map_or(ModelArchitecture::Unknown, |s| s.architecture);

        let get_u = |suffix: &str| -> Result<usize, ModelError> {
            let full = format!("{arch_key}.{suffix}");
            self.meta_usize(&full).ok_or_else(|| {
                ModelError::InvalidConfig(format!("GGUF missing required metadata '{full}'"))
            })
        };

        let n_layers = get_u("block_count")?;
        let d_model = get_u("embedding_length")?;
        let n_heads = get_u("attention.head_count")?;
        let n_kv_heads = self
            .meta_usize(&format!("{arch_key}.attention.head_count_kv"))
            .unwrap_or(n_heads);
        let d_ff = get_u("feed_forward_length")?;
        let max_seq_len = self
            .meta_usize(&format!("{arch_key}.context_length"))
            .unwrap_or(2048);
        let rope_theta = self
            .meta_f32(&format!("{arch_key}.rope.freq_base"))
            .unwrap_or(10000.0);
        let rms_norm_eps = self
            .meta_f32(&format!("{arch_key}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let declared_width = |suffix: &str| -> Result<Option<usize>, ModelError> {
            let key = format!("{arch_key}.{suffix}");
            self.metadata
                .get(&key)
                .map(|v| {
                    v.as_usize().filter(|&n| n != 0).ok_or_else(|| {
                        ModelError::InvalidConfig(format!(
                            "invalid GGUF '{key}': expected a positive integer"
                        ))
                    })
                })
                .transpose()
        };
        let head_dim_override = declared_width("attention.key_length")?
            .filter(|&hd| hd.checked_mul(n_heads) != Some(d_model));
        let factor_key = format!("{arch_key}.rope.scaling.factor");
        let rope_scaling_factor = match self.metadata.get(&factor_key) {
            None => 1.0,
            Some(v) => v
                .as_f32()
                .filter(|f| f.is_finite() && *f > 0.0)
                .ok_or_else(|| {
                    ModelError::InvalidConfig(format!(
                        "invalid GGUF '{factor_key}': expected a finite positive factor"
                    ))
                })?,
        };
        // The native RoPE cache scales positions linearly. Nonlinear policies
        // require different frequencies; silently treating them as linear
        // can produce plausible yet incorrect logits.
        let type_key = format!("{arch_key}.rope.scaling.type");
        if let Some(value) = self.metadata.get(&type_key) {
            match value.as_str() {
                Some("linear") => {}
                Some("none") if rope_scaling_factor == 1.0 => {}
                Some(kind) => {
                    return Err(ModelError::InvalidConfig(format!(
                        "unsupported GGUF '{type_key}'={kind:?} with factor {rope_scaling_factor}"
                    )));
                }
                None => {
                    return Err(ModelError::InvalidConfig(format!(
                        "invalid GGUF '{type_key}': expected a string"
                    )));
                }
            }
        }

        // A single global ModelConfig window cannot represent every GGUF
        // architecture's sliding-window pattern (e.g. alternating layers).
        // Until those semantics are independently verified, reject active or
        // ill-typed declarations rather than quietly run full attention.
        let window_key = format!("{arch_key}.attention.sliding_window");
        let pattern_key = format!("{window_key}_pattern");
        if self.metadata.contains_key(&pattern_key) {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported GGUF sliding-window pattern: {pattern_key}"
            )));
        }
        if let Some(window) = self.metadata.get(&window_key) {
            match window.as_usize() {
                Some(0) => {}
                Some(window) => {
                    return Err(ModelError::InvalidConfig(format!(
                        "unsupported GGUF sliding-window attention: {window_key}={window}"
                    )));
                }
                None => {
                    return Err(ModelError::InvalidConfig(format!(
                        "invalid GGUF sliding-window metadata '{window_key}': expected a nonnegative integer"
                    )));
                }
            }
        }

        let vocab_size = self
            .meta_usize(&format!("{arch_key}.vocab_size"))
            .or_else(|| {
                self.tensor("token_embd.weight")
                    .and_then(|(t, _)| t.shape.first().copied())
            })
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_array)
                    .map(|a| a.len())
            })
            .ok_or_else(|| ModelError::InvalidConfig("cannot determine GGUF vocab_size".into()))?;

        let tie_embeddings = !self.tensor_index.contains_key("output.weight");
        let has_qkv_bias = [
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
            "blk.0.attn_v.bias",
        ]
        .iter()
        .any(|name| self.tensor_index.contains_key(*name));
        let has_qk_norm = self.tensor_index.contains_key("blk.0.attn_q_norm.weight")
            || self.tensor_index.contains_key("blk.0.attn_k_norm.weight");

        // GGUF Llama/Mistral checkpoints store permuted Q/K rows expecting Interleaved RoPE,
        // whereas GGUF Qwen2/Qwen2.5/Qwen3 store HalfSplit (NEOX) RoPE!
        // Supported compatible aliases use canonical execution semantics.
        // Unknown metadata remains inspectable; the model loader rejects it.
        let rope_style = match architecture {
            ModelArchitecture::Qwen | ModelArchitecture::RustAi => RopeStyle::HalfSplit,
            _ => RopeStyle::Interleaved,
        };

        let cfg = ModelConfig {
            architecture,
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            d_ff,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            tie_embeddings,
            head_dim_override,
            rope_style,
            rope_scaling_factor,
            sliding_window: None,
            has_qkv_bias,
            has_qk_norm,
        };
        cfg.validate()?;
        // ModelConfig has one head width for K and V and applies RoPE to
        // the entire Q/K head. Never reinterpret explicit, different widths.
        let supported_width = cfg.head_dim();
        for suffix in ["attention.value_length", "rope.dimension_count"] {
            if let Some(width) = declared_width(suffix)?
                && width != supported_width
            {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported GGUF '{arch_key}.{suffix}'={width}: expected full head width {supported_width}"
                )));
            }
        }
        Ok(cfg)
    }

    /// Extracts embedded tokenizer metadata from `tokenizer.ggml.*` GGUF keys.
    pub fn extract_tokenizer_meta(&self) -> Result<GgufTokenizerMeta, ModelError> {
        let model_kind = self
            .meta_str("tokenizer.ggml.model")
            .unwrap_or("llama")
            .to_string();
        let pre_kind = self.meta_str("tokenizer.ggml.pre").map(String::from);

        let tok_arr = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| {
                ModelError::InvalidConfig("GGUF missing 'tokenizer.ggml.tokens'".into())
            })?;
        let mut tokens = Vec::with_capacity(tok_arr.len());
        for v in tok_arr {
            tokens.push(v.as_str().unwrap_or("").to_string());
        }

        let scores = self
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(GgufValue::as_array)
            .map(|a| a.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_default();

        let token_types = self
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
            .map(|a| a.iter().map(|v| v.as_i32().unwrap_or(1)).collect())
            .unwrap_or_default();

        let merges = self
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let bos_token_id = self
            .meta_usize("tokenizer.ggml.bos_token_id")
            .map(|v| v as u32);
        let eos_token_id = self
            .meta_usize("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32);
        let add_bos_token = self
            .meta_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or_else(|| !model_kind.eq_ignore_ascii_case("gpt2"));
        let add_space_prefix = self
            .meta_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or_else(|| !model_kind.eq_ignore_ascii_case("gpt2"));
        let chat_template = self.meta_str("tokenizer.chat_template").map(String::from);

        Ok(GgufTokenizerMeta {
            model_kind,
            pre_kind,
            tokens,
            scores,
            token_types,
            merges,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            add_space_prefix,
            chat_template,
        })
    }
}

impl TensorProvider for GgufFile {
    fn tensor_infos(&self) -> Vec<RawTensorInfo> {
        self.tensors
            .iter()
            .filter_map(|t| {
                Some(RawTensorInfo {
                    name: t.name.clone(),
                    dtype: t.dtype?,
                    shape: t.shape.clone(),
                    byte_len: t.byte_len,
                })
            })
            .collect()
    }

    fn get_tensor_bytes(&self, name: &str) -> Option<(RawTensorInfo, &[u8])> {
        let (t, bytes) = self.tensor(name)?;
        let info = RawTensorInfo {
            name: t.name.clone(),
            dtype: t.dtype?,
            shape: t.shape.clone(),
            byte_len: t.byte_len,
        };
        Some((info, bytes))
    }
}

fn align_up(v: usize, align: usize) -> usize {
    (v + (align - 1)) & !(align - 1)
}

struct GgufCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> GgufCursor<'a> {
    fn read_bytes(&mut self, n: usize, ctx: &str) -> Result<&'a [u8], FormatError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| FormatError::InvalidHeader(format!("{ctx}: offset overflow")))?;
        if end > self.bytes.len() {
            return Err(FormatError::UnexpectedEof {
                context: ctx.to_string(),
            });
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self, ctx: &str) -> Result<u8, FormatError> {
        Ok(self.read_bytes(1, ctx)?[0])
    }

    fn read_u16(&mut self, ctx: &str) -> Result<u16, FormatError> {
        let b = self.read_bytes(2, ctx)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self, ctx: &str) -> Result<u32, FormatError> {
        let b = self.read_bytes(4, ctx)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self, ctx: &str) -> Result<u64, FormatError> {
        let b = self.read_bytes(8, ctx)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self, ctx: &str) -> Result<String, FormatError> {
        let len_u64 = self.read_u64(ctx)?;
        if len_u64 > 32 * 1024 * 1024 {
            return Err(FormatError::InvalidHeader(format!(
                "{ctx}: string length {len_u64} exceeds 32 MB safety limit"
            )));
        }
        let raw = self.read_bytes(len_u64 as usize, ctx)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn read_value(&mut self, ty: u32, depth: usize) -> Result<GgufValue, FormatError> {
        if depth > 8 {
            return Err(FormatError::InvalidHeader(
                "GGUF metadata array nesting depth > 8".into(),
            ));
        }
        match ty {
            0 => Ok(GgufValue::U8(self.read_u8("gguf u8")?)),
            1 => Ok(GgufValue::I8(self.read_u8("gguf i8")? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16("gguf u16")?)),
            3 => Ok(GgufValue::I16(self.read_u16("gguf i16")? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32("gguf u32")?)),
            5 => Ok(GgufValue::I32(self.read_u32("gguf i32")? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32("gguf f32")?))),
            7 => Ok(GgufValue::Bool(self.read_u8("gguf bool")? != 0)),
            8 => Ok(GgufValue::String(self.read_string("gguf string")?)),
            9 => {
                let elem_ty = self.read_u32("gguf array elem_type")?;
                let len_u64 = self.read_u64("gguf array len")?;
                if len_u64 > 2_000_000 {
                    return Err(FormatError::InvalidHeader(format!(
                        "GGUF array length {len_u64} exceeds safety limit"
                    )));
                }
                let mut arr = Vec::with_capacity(len_u64 as usize);
                for _ in 0..len_u64 {
                    arr.push(self.read_value(elem_ty, depth + 1)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64("gguf u64")?)),
            11 => Ok(GgufValue::I64(self.read_u64("gguf i64")? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64("gguf f64")?))),
            other => Err(FormatError::InvalidHeader(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn gguf_inspector_validates_magic_and_version() {
        let path = std::env::temp_dir().join(format!("ns_gguf_test_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(b"GGUF").unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&146u64.to_le_bytes()).unwrap();
            f.write_all(&18u64.to_le_bytes()).unwrap();
        }
        let info = inspect_gguf(&path).unwrap();
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 146);
        assert_eq!(info.metadata_kv_count, 18);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gguf_full_reader_parses_metadata_and_aligned_tensors() {
        let path = std::env::temp_dir().join(format!("ns_gguf_full_{}.gguf", std::process::id()));
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 KVs

        // KV 0: general.architecture = "llama"
        let k0 = b"general.architecture";
        buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        buf.extend_from_slice(k0);
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        let v0 = b"llama";
        buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
        buf.extend_from_slice(v0);

        // KV 1: llama.block_count = 2
        let k1 = b"llama.block_count";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32
        buf.extend_from_slice(&2u32.to_le_bytes());

        // Tensor 0: "output_norm.weight", dims=[4], F32, rel_offset=0
        let tn = b"output_norm.weight";
        buf.extend_from_slice(&(tn.len() as u64).to_le_bytes());
        buf.extend_from_slice(tn);
        buf.extend_from_slice(&1u32.to_le_bytes()); // 1D
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // rel_offset=0

        // Pad to 32-byte alignment
        let pad = align_up(buf.len(), 32) - buf.len();
        buf.resize(buf.len() + pad, 0);
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &buf).unwrap();

        let gf = GgufFile::open(&path).unwrap();
        assert_eq!(gf.version(), 3);
        assert_eq!(gf.arch_name(), "llama");
        assert_eq!(gf.meta_usize("llama.block_count"), Some(2));
        assert_eq!(
            gf.tensor_f32_zero_copy("output_norm.weight").unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );
        drop(gf);
        let _ = std::fs::remove_file(&path);
    }
}
