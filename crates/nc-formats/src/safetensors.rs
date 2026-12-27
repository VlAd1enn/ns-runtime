//! SafeTensors (`.safetensors`) pure-Rust validated reader, sharded bundle loader,
//! and Hugging Face `config.json` / `generation_config.json` parser.
//!
//! Security guarantee: never executes arbitrary Python code (`trust_remote_code` is strictly unsupported).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nc_core::{
    ArchitectureRegistry, DType, FormatError, JsonValue, ModelArchitecture, ModelConfig,
    ModelError, RawTensorInfo, RopeStyle, TensorProvider,
};
use nc_memory::MmapFile;

/// Single tensor descriptor parsed from a SafeTensors JSON header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl SafeTensorEntry {
    /// Maps SafeTensors dtype string (`"F32"`, `"F16"`, `"BF16"`, etc.) to [`DType`] when supported.
    #[must_use]
    pub fn nc_dtype(&self) -> Option<DType> {
        match self.dtype.as_str() {
            "F32" => Some(DType::F32),
            "F16" => Some(DType::F16),
            "BF16" => Some(DType::BF16),
            "I8" => Some(DType::I8),
            "U8" => Some(DType::U8),
            "I16" => Some(DType::I16),
            "I32" => Some(DType::I32),
            "U32" => Some(DType::U32),
            _ => None,
        }
    }

    /// Returns tensor byte size (`data_end - data_start`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.data_end - self.data_start
    }
}

/// Validated zero-copy SafeTensors file reader.
#[derive(Debug)]
pub struct SafeTensorsFile {
    mmap: Arc<MmapFile>,
    data_base: usize,
    metadata: BTreeMap<String, String>,
    entries: Vec<SafeTensorEntry>,
}

impl SafeTensorsFile {
    /// Opens and validates a `.safetensors` file (rejects malformed JSON headers, OOB offsets,
    /// and shape/dtype byte-size mismatches).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let mmap = Arc::new(MmapFile::open(path)?);
        let raw = mmap.as_bytes();
        if raw.len() < 8 {
            return Err(FormatError::UnexpectedEof {
                context: "SafeTensors 8-byte header length".into(),
            });
        }
        let hdr_len_u64 = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        // Cap header size to 100 MB to prevent DoS / OOM on corrupted files
        if hdr_len_u64 == 0 || hdr_len_u64 > 100 * 1024 * 1024 {
            return Err(FormatError::InvalidHeader(format!(
                "invalid SafeTensors header length {hdr_len_u64}"
            )));
        }
        let hdr_len = hdr_len_u64 as usize;
        let data_base = 8usize
            .checked_add(hdr_len)
            .ok_or(FormatError::InvalidHeader(
                "SafeTensors header length overflow".into(),
            ))?;
        if data_base > raw.len() {
            return Err(FormatError::UnexpectedEof {
                context: "SafeTensors JSON header truncated".into(),
            });
        }
        let header_str = std::str::from_utf8(&raw[8..data_base]).map_err(|_| {
            FormatError::InvalidHeader("SafeTensors header is not valid UTF-8".into())
        })?;
        let payload_len = raw.len() - data_base;
        let (metadata, entries) = parse_safetensors_json(header_str, payload_len)?;

        Ok(Self {
            mmap,
            data_base,
            metadata,
            entries,
        })
    }

    /// File size in bytes.
    #[must_use]
    pub fn file_bytes(&self) -> usize {
        self.mmap.len()
    }

    /// Returns parsed `__metadata__` string map (if present in the header).
    #[must_use]
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Returns parsed tensor metadata entries.
    #[must_use]
    pub fn entries(&self) -> &[SafeTensorEntry] {
        &self.entries
    }

    /// Finds an entry by exact tensor name.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&SafeTensorEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Returns raw tensor bytes for `entry`.
    #[must_use]
    pub fn tensor_bytes(&self, entry: &SafeTensorEntry) -> &[u8] {
        let raw = self.mmap.as_bytes();
        &raw[self.data_base + entry.data_start..self.data_base + entry.data_end]
    }

    /// Returns zero-copy `&[f32]` view when `entry` is `"F32"` and properly 4-byte aligned on little-endian.
    #[must_use]
    pub fn tensor_f32_zero_copy(&self, entry: &SafeTensorEntry) -> Option<&[f32]> {
        if entry.dtype != "F32" || !entry.byte_len().is_multiple_of(4) {
            return None;
        }
        self.mmap
            .f32_slice_if_aligned(self.data_base + entry.data_start, entry.byte_len() / 4)
    }
}

/// Optional defaults parsed from Hugging Face `generation_config.json`.
#[derive(Debug, Clone, Default)]
pub struct HfGenerationDefaults {
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
}

/// Complete single-file or sharded SafeTensors Hugging Face model directory bundle.
#[derive(Debug)]
pub struct SafeTensorsBundle {
    root_dir: PathBuf,
    config: ModelConfig,
    generation_defaults: HfGenerationDefaults,
    shards: Vec<SafeTensorsFile>,
    /// `tensor_name -> (shard_idx, entry_idx)`
    index: HashMap<String, (usize, usize)>,
    total_bytes: usize,
    model_type: String,
}

impl SafeTensorsBundle {
    /// Opens a SafeTensors model from either a directory (containing `config.json` and single/sharded
    /// `.safetensors`) or a direct `.safetensors` file path (locating sibling `config.json`).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, ModelError> {
        Self::open_with_registry(path, &ArchitectureRegistry::with_builtins())
    }

    /// Open with an explicit host-owned registry of compatible architecture aliases.
    pub fn open_with_registry<P: AsRef<Path>>(
        path: P,
        registry: &ArchitectureRegistry,
    ) -> Result<Self, ModelError> {
        let p = path.as_ref();
        let (root_dir, explicit_file) = if p.is_dir() {
            (p.to_path_buf(), None)
        } else if p.is_file() {
            let parent = p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            (parent, Some(p.to_path_buf()))
        } else {
            return Err(FormatError::Io(format!("path does not exist: {}", p.display())).into());
        };

        let config_path = root_dir.join("config.json");
        if !config_path.exists() {
            return Err(ModelError::InvalidConfig(format!(
                "missing Hugging Face config.json in {}",
                root_dir.display()
            )));
        }
        let cfg_raw = fs::read_to_string(&config_path).map_err(FormatError::from)?;
        let cfg_json = hf_config_value(&cfg_raw)?;
        let explicit_tying = cfg_json.get("tie_word_embeddings").is_some();
        let (mut config, model_type, cfg_bos, cfg_eos) =
            parse_hf_config_value(&cfg_json, registry)?;

        let mut generation_defaults = HfGenerationDefaults {
            bos_token_id: cfg_bos,
            eos_token_ids: cfg_eos,
            ..HfGenerationDefaults::default()
        };
        let gen_cfg_path = root_dir.join("generation_config.json");
        if gen_cfg_path.exists()
            && let Ok(raw) = fs::read_to_string(&gen_cfg_path)
            && let Ok(g) = parse_hf_generation_config(&raw)
        {
            if g.bos_token_id.is_some() {
                generation_defaults.bos_token_id = g.bos_token_id;
            }
            for id in g.eos_token_ids {
                if !generation_defaults.eos_token_ids.contains(&id) {
                    generation_defaults.eos_token_ids.push(id);
                }
            }
            generation_defaults.temperature = g.temperature;
            generation_defaults.top_p = g.top_p;
            generation_defaults.top_k = g.top_k;
            generation_defaults.repetition_penalty = g.repetition_penalty;
        }

        let shard_paths = select_weight_shards(&root_dir, explicit_file)?;

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();
        let mut total_bytes = 0usize;
        for sp in &shard_paths {
            let sf = SafeTensorsFile::open(sp)?;
            total_bytes = total_bytes.checked_add(sf.file_bytes()).ok_or_else(|| {
                FormatError::InvalidHeader("sharded model size exceeds addressable size".into())
            })?;
            let shard_idx = shards.len();
            for (ei, entry) in sf.entries().iter().enumerate() {
                index.insert(entry.name.clone(), (shard_idx, ei));
            }
            shards.push(sf);
        }

        // Refine config flags directly from actual tensors present in shards
        use nc_core::{HfWeightMapper, WeightMapper, WeightRole};
        let mapper = HfWeightMapper;
        let has_role = |role| {
            mapper
                .candidate_names(role)
                .iter()
                .any(|name| index.contains_key(name))
        };
        if !has_role(WeightRole::LmHead) {
            if explicit_tying && !config.tie_embeddings {
                return Err(ModelError::InvalidWeight {
                    name: "lm_head.weight".into(),
                    reason: "missing output head for explicit tie_word_embeddings=false".into(),
                });
            }
            // Legacy metadata may omit this setting and serialize the tied embedding once.
            config.tie_embeddings = true;
        }
        config.has_qkv_bias = has_role(WeightRole::LayerQBias(0))
            || has_role(WeightRole::LayerKBias(0))
            || has_role(WeightRole::LayerVBias(0));
        config.has_qk_norm =
            has_role(WeightRole::LayerQNorm(0)) || has_role(WeightRole::LayerKNorm(0));
        config.validate()?;

        Ok(Self {
            root_dir,
            config,
            generation_defaults,
            shards,
            index,
            total_bytes,
            model_type,
        })
    }

    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[must_use]
    pub const fn generation_defaults(&self) -> &HfGenerationDefaults {
        &self.generation_defaults
    }

    #[must_use]
    pub fn model_type(&self) -> &str {
        &self.model_type
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Returns raw entry and zero-copy byte slice for `name`.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<(&SafeTensorEntry, &[u8])> {
        let &(si, ei) = self.index.get(name)?;
        let shard = &self.shards[si];
        let entry = &shard.entries()[ei];
        Some((entry, shard.tensor_bytes(entry)))
    }

    /// Returns zero-copy `&[f32]` view if tensor `name` is aligned `F32`.
    #[must_use]
    pub fn tensor_f32_zero_copy(&self, name: &str) -> Option<&[f32]> {
        let &(si, ei) = self.index.get(name)?;
        let shard = &self.shards[si];
        shard.tensor_f32_zero_copy(&shard.entries()[ei])
    }

    /// Lists all entries across all shards in deterministic order.
    #[must_use]
    pub fn all_entries(&self) -> Vec<&SafeTensorEntry> {
        self.shards
            .iter()
            .flat_map(|s| s.entries().iter())
            .collect()
    }
}

impl TensorProvider for SafeTensorsBundle {
    fn tensor_infos(&self) -> Vec<RawTensorInfo> {
        self.shards
            .iter()
            .flat_map(|s| s.entries().iter())
            .filter_map(|e| {
                Some(RawTensorInfo {
                    name: e.name.clone(),
                    dtype: e.nc_dtype()?,
                    shape: e.shape.clone(),
                    byte_len: e.byte_len(),
                })
            })
            .collect()
    }

    fn get_tensor_bytes(&self, name: &str) -> Option<(RawTensorInfo, &[u8])> {
        let (e, bytes) = self.tensor(name)?;
        let info = RawTensorInfo {
            name: e.name.clone(),
            dtype: e.nc_dtype()?,
            shape: e.shape.clone(),
            byte_len: e.byte_len(),
        };
        Some((info, bytes))
    }
}

/// Count the encoded bytes used by a single-file model or a Hugging Face
/// SafeTensors directory, before mapping or decoding any tensor. Directory
/// selection uses the same index/single-file/fallback policy as the loader.
/// Counts each selected shard once; includes its headers but excludes
/// tokenizer/config/index files. This is not a process RAM estimate.
pub fn weight_source_file_bytes(path: &Path) -> Result<usize, ModelError> {
    let source_len = |p: &Path| -> Result<usize, ModelError> {
        let metadata = fs::metadata(p).map_err(FormatError::from)?;
        if !metadata.is_file() {
            return Err(FormatError::Io(format!("not a weight file: {}", p.display())).into());
        }
        usize::try_from(metadata.len()).map_err(|_| {
            FormatError::InvalidHeader("model file size exceeds addressable size".into()).into()
        })
    };
    if !path.is_dir() {
        return source_len(path);
    }
    select_weight_shards(path, None)?
        .iter()
        .try_fold(0usize, |total, shard| {
            total.checked_add(source_len(shard)?).ok_or_else(|| {
                FormatError::InvalidHeader("sharded model size exceeds addressable size".into())
                    .into()
            })
        })
}

fn select_weight_shards(
    root_dir: &Path,
    explicit_file: Option<PathBuf>,
) -> Result<Vec<PathBuf>, ModelError> {
    if let Some(file) = explicit_file {
        return Ok(vec![file]);
    }
    let index = root_dir.join("model.safetensors.index.json");
    if index.try_exists().map_err(FormatError::from)? {
        return parse_shard_index(&index, root_dir);
    }
    let single = root_dir.join("model.safetensors");
    if single.try_exists().map_err(FormatError::from)? {
        return Ok(vec![single]);
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(root_dir).map_err(FormatError::from)? {
        let path = entry.map_err(FormatError::from)?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            found.push(path);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(ModelError::InvalidConfig(format!(
            "no .safetensors weight files found in {}",
            root_dir.display()
        )));
    }
    Ok(found)
}

fn parse_shard_index(index_path: &Path, root_dir: &Path) -> Result<Vec<PathBuf>, ModelError> {
    let raw = fs::read_to_string(index_path).map_err(FormatError::from)?;
    let root = JsonValue::parse(&raw)
        .map_err(|e| FormatError::InvalidHeader(format!("invalid safetensors index: {e}")))?;
    let weight_map = root
        .get("weight_map")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| {
            FormatError::InvalidHeader("safetensors index missing 'weight_map'".into())
        })?;
    let mut unique_names: Vec<String> = Vec::new();
    for v in weight_map.values() {
        if let Some(fname) = v.as_str() {
            // Security: forbid path traversal (`..` or absolute paths) inside shard filenames
            if fname.contains("..") || fname.contains('/') || fname.contains('\\') {
                return Err(FormatError::InvalidHeader(format!(
                    "unsafe shard filename '{fname}' in weight_map"
                ))
                .into());
            }
            if !unique_names.iter().any(|s| s == fname) {
                unique_names.push(fname.to_string());
            }
        }
    }
    unique_names.sort();
    if unique_names.is_empty() {
        return Err(FormatError::InvalidHeader("empty weight_map in index".into()).into());
    }
    Ok(unique_names.into_iter().map(|n| root_dir.join(n)).collect())
}

/// Parses Hugging Face `config.json` into [`ModelConfig`], model_type string, bos, and eos IDs.
pub fn parse_hf_config_json(
    json_str: &str,
) -> Result<(ModelConfig, String, Option<u32>, Vec<u32>), ModelError> {
    parse_hf_config_json_with_registry(json_str, &ArchitectureRegistry::with_builtins())
}

/// Parse config metadata using only caller-approved aliases and builtins.
pub fn parse_hf_config_json_with_registry(
    json_str: &str,
    registry: &ArchitectureRegistry,
) -> Result<(ModelConfig, String, Option<u32>, Vec<u32>), ModelError> {
    parse_hf_config_value(&hf_config_value(json_str)?, registry)
}

fn hf_config_value(json_str: &str) -> Result<JsonValue, ModelError> {
    JsonValue::parse(json_str)
        .map_err(|e| ModelError::InvalidConfig(format!("invalid config.json: {e}")))
}

fn parse_hf_config_value(
    root: &JsonValue,
    registry: &ArchitectureRegistry,
) -> Result<(ModelConfig, String, Option<u32>, Vec<u32>), ModelError> {
    let model_type = root
        .get("model_type")
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let arch_str = root
        .get("architectures")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(JsonValue::as_str)
        .unwrap_or(model_type.as_str());

    let architecture = registry.resolve_hf(arch_str, &model_type)?;

    let req_usize = |key: &str| -> Result<usize, ModelError> {
        root.get(key)
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| ModelError::InvalidConfig(format!("config.json missing '{key}'")))
    };

    let vocab_size = req_usize("vocab_size")?;
    let d_model = req_usize("hidden_size")?;
    let n_layers = req_usize("num_hidden_layers")?;
    let n_heads = req_usize("num_attention_heads")?;
    let n_kv_heads = root
        .get("num_key_value_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(n_heads);
    let d_ff = req_usize("intermediate_size")?;
    let max_seq_len = root
        .get("max_position_embeddings")
        .and_then(JsonValue::as_usize)
        .unwrap_or(2048);
    let rope_theta = root
        .get("rope_theta")
        .and_then(JsonValue::as_f32)
        .unwrap_or(10000.0);
    let rms_norm_eps = root
        .get("rms_norm_eps")
        .and_then(JsonValue::as_f32)
        .unwrap_or(1e-6);
    let tie_embeddings = root
        .get("tie_word_embeddings")
        .map(|v| {
            v.as_bool().ok_or_else(|| {
                ModelError::InvalidConfig("tie_word_embeddings must be boolean".into())
            })
        })
        .transpose()?
        .unwrap_or(false);
    let head_dim_override = root.get("head_dim").and_then(JsonValue::as_usize);
    let rope_scaling_factor = root
        .get("rope_scaling")
        .and_then(|rs| rs.get("factor"))
        .and_then(JsonValue::as_f32)
        .filter(|&f| f > 0.0 && f.is_finite())
        .unwrap_or(1.0);
    let use_sw = root
        .get("use_sliding_window")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let sliding_window = if use_sw {
        root.get("sliding_window").and_then(JsonValue::as_usize)
    } else {
        None
    };

    let bos_token_id = root
        .get("bos_token_id")
        .and_then(JsonValue::as_usize)
        .map(|v| v as u32);
    let mut eos_token_ids = Vec::new();
    if let Some(ev) = root.get("eos_token_id") {
        if let Some(id) = ev.as_usize() {
            eos_token_ids.push(id as u32);
        } else if let Some(arr) = ev.as_array() {
            for x in arr {
                if let Some(id) = x.as_usize() {
                    eos_token_ids.push(id as u32);
                }
            }
        }
    }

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
        rope_style: RopeStyle::HalfSplit,
        rope_scaling_factor,
        sliding_window,
        has_qkv_bias: matches!(architecture, ModelArchitecture::Qwen),
        has_qk_norm: model_type.eq_ignore_ascii_case("qwen3"),
    };
    cfg.validate()?;
    Ok((cfg, model_type, bos_token_id, eos_token_ids))
}

fn parse_hf_generation_config(json_str: &str) -> Result<HfGenerationDefaults, FormatError> {
    let root = JsonValue::parse(json_str)
        .map_err(|e| FormatError::InvalidHeader(format!("invalid generation_config.json: {e}")))?;
    let mut out = HfGenerationDefaults {
        bos_token_id: root
            .get("bos_token_id")
            .and_then(JsonValue::as_usize)
            .map(|v| v as u32),
        eos_token_ids: Vec::new(),
        temperature: root.get("temperature").and_then(JsonValue::as_f32),
        top_p: root.get("top_p").and_then(JsonValue::as_f32),
        top_k: root.get("top_k").and_then(JsonValue::as_usize),
        repetition_penalty: root.get("repetition_penalty").and_then(JsonValue::as_f32),
    };
    if let Some(ev) = root.get("eos_token_id") {
        if let Some(id) = ev.as_usize() {
            out.eos_token_ids.push(id as u32);
        } else if let Some(arr) = ev.as_array() {
            for item in arr {
                if let Some(id) = item.as_usize() {
                    out.eos_token_ids.push(id as u32);
                }
            }
        }
    }
    Ok(out)
}

/// Parses a SafeTensors JSON header via the shared RFC-8259 `nc_core::JsonValue` parser.
fn parse_safetensors_json(
    s: &str,
    payload_len: usize,
) -> Result<(BTreeMap<String, String>, Vec<SafeTensorEntry>), FormatError> {
    let root = JsonValue::parse(s).map_err(|e| FormatError::InvalidHeader(e.to_string()))?;
    let obj = root.as_object().ok_or_else(|| {
        FormatError::InvalidHeader("SafeTensors header must be a JSON object".into())
    })?;

    let mut metadata = BTreeMap::new();
    let mut entries = Vec::with_capacity(obj.len());

    for (key, val) in obj {
        if key == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(ms) = mv.as_str() {
                        metadata.insert(mk.clone(), ms.to_string());
                    }
                }
            }
            continue;
        }

        let entry_obj = val.as_object().ok_or_else(|| {
            FormatError::InvalidHeader(format!("SafeTensor entry '{key}' must be an object"))
        })?;
        let dtype = entry_obj
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| FormatError::InvalidHeader(format!("entry '{key}' missing dtype")))?
            .to_string();

        let shape_arr = entry_obj
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| FormatError::InvalidHeader(format!("entry '{key}' missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim_val in shape_arr {
            let d = dim_val.as_usize().ok_or_else(|| {
                FormatError::InvalidHeader(format!("entry '{key}' has non-integer shape dimension"))
            })?;
            shape.push(d);
        }

        let off_arr = entry_obj
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                FormatError::InvalidHeader(format!("entry '{key}' missing data_offsets"))
            })?;
        if off_arr.len() != 2 {
            return Err(FormatError::InvalidHeader(format!(
                "entry '{key}' data_offsets must have length 2"
            )));
        }
        let start = off_arr[0].as_usize().ok_or_else(|| {
            FormatError::InvalidHeader(format!("entry '{key}' invalid data_offsets[0]"))
        })?;
        let end = off_arr[1].as_usize().ok_or_else(|| {
            FormatError::InvalidHeader(format!("entry '{key}' invalid data_offsets[1]"))
        })?;
        if start > end || end > payload_len {
            return Err(FormatError::InvalidOffset {
                offset: start as u64,
                len: end.saturating_sub(start) as u64,
                file_len: payload_len as u64,
            });
        }

        let entry = SafeTensorEntry {
            name: key.clone(),
            dtype,
            shape,
            data_start: start,
            data_end: end,
        };
        if let Some(elem_bytes) = safetensors_dtype_elem_bytes(&entry.dtype) {
            let numel = entry.shape.iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d).ok_or_else(|| {
                    FormatError::InvalidHeader(format!("entry '{key}' shape overflow"))
                })
            })?;
            let expected_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
                FormatError::InvalidHeader(format!("entry '{key}' byte length overflow"))
            })?;
            if entry.byte_len() != expected_bytes {
                return Err(FormatError::InvalidHeader(format!(
                    "entry '{key}' byte length {} != expected {expected_bytes} for {} {:?}",
                    entry.byte_len(),
                    entry.dtype,
                    entry.shape
                )));
            }
        }
        entries.push(entry);
    }

    Ok((metadata, entries))
}

fn safetensors_dtype_elem_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(1),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn safetensors_roundtrip_and_oob_check() {
        let path =
            std::env::temp_dir().join(format!("nc_st_test_{}.safetensors", std::process::id()));
        let hdr = r#"{"__metadata__":{"format":"pt","author":"\u0422\u0435\u0441\u0442"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr.as_bytes()).unwrap();
            f.write_all(&[0u8; 16]).unwrap();
        }
        let st = SafeTensorsFile::open(&path).unwrap();
        assert_eq!(st.entries().len(), 1);
        assert_eq!(st.entries()[0].name, "w");
        assert_eq!(st.entries()[0].shape, vec![2, 2]);
        assert_eq!(st.tensor_bytes(&st.entries()[0]).len(), 16);
        assert_eq!(
            st.metadata().get("author").map(String::as_str),
            Some("Тест")
        );
        drop(st);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn hf_config_parses_qwen2_and_sharded_bundle() {
        let dir = std::env::temp_dir().join(format!("nc_st_bundle_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","vocab_size":64,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":64,"max_position_embeddings":128,"rope_theta":1000000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":true,"eos_token_id":63}"#,
        )
        .unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"shard-1.safetensors","model.norm.weight":"shard-2.safetensors"}}"#,
        )
        .unwrap();
        // Shard 1
        let h1 = r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[64,32],"data_offsets":[0,4096]}}"#;
        {
            let mut f = fs::File::create(dir.join("shard-1.safetensors")).unwrap();
            f.write_all(&(h1.len() as u64).to_le_bytes()).unwrap();
            f.write_all(h1.as_bytes()).unwrap();
            f.write_all(&vec![0u8; 4096]).unwrap();
        }
        // Shard 2
        let h2 = r#"{"model.norm.weight":{"dtype":"F32","shape":[32],"data_offsets":[0,128]}}"#;
        {
            let mut f = fs::File::create(dir.join("shard-2.safetensors")).unwrap();
            f.write_all(&(h2.len() as u64).to_le_bytes()).unwrap();
            f.write_all(h2.as_bytes()).unwrap();
            f.write_all(&[0u8; 128]).unwrap();
        }
        let bundle = SafeTensorsBundle::open(&dir).unwrap();
        assert_eq!(bundle.shard_count(), 2);
        assert_eq!(bundle.tensor_count(), 2);
        assert_eq!(bundle.config().architecture, ModelArchitecture::Qwen);
        assert!(bundle.tensor("model.embed_tokens.weight").is_some());
        assert!(bundle.tensor("model.norm.weight").is_some());
        drop(bundle);
        let _ = fs::remove_dir_all(&dir);
    }
}
