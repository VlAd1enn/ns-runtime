//! Atomic Training Checkpoints (`NSK1`) and Zero-Python Model Exporters (`ns-checkpoint`).
//!
//! Features:
//! - Atomic write-temp-and-rename `NSK1` full training state checkpoints with IEEE CRC32 verification
//!   (model weights, AdamW/SGD moments, step/epoch/tokens/best_val_loss, GradScaler, DataLoader cursor)
//! - Retention policy (`prune_step_checkpoints`) keeping the latest `K` checkpoints + `best.nsk`
//! - Zero-Python native exporters directly to:
//!   - Neural Systems `NSM1` (`.nsm`) in `F32`, `BF16`, or `F16` (64B aligned + CRC32)
//!   - RustAI `R5M1` (`.bin`) in `F32` (drop-in compatible with `nsr`)
//!   - Hugging Face `SafeTensors` (`.safetensors` + `config.json`) in `F32`, `BF16`, or `F16`!

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use ns_amp::{GradScalerState, f32_to_bf16_bits, f32_to_f16_bits};
use ns_core::{DType, ModelArchitecture, ModelConfig, RopeStyle};
use ns_data::DataLoaderCursor;
use ns_formats::{NsmWriteTensor, NsmWriter, crc32_ieee};
use ns_nn::StateDict;
use ns_optim::{OptimizerStateDict, ParamOptimState};

const NSK_MAGIC: &[u8; 4] = b"NSK1";
const NSK_VERSION: u32 = 2;
const NSK_EXACT_RESUME_VERSION: u32 = 3;
const MAX_RESUME_CONTRACT_BYTES: usize = 16 * 1024;

/// Error returned during checkpoint serialization, validation, or model export.
#[derive(Debug)]
pub enum CheckpointError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "checkpoint I/O error: {e}"),
            Self::Format(m) => write!(f, "checkpoint format error: {m}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<std::io::Error> for CheckpointError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Complete training loop progress metadata persisted inside `NSK1`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingProgress {
    pub epoch: u64,
    pub global_step: u64,
    pub attempted_steps: u64,
    pub successful_optimizer_steps: u64,
    pub skipped_steps: u64,
    pub tokens_seen: u64,
    pub supervised_tokens_seen: u64,
    pub best_val_loss: f64,
    pub last_train_loss: f64,
    pub rng_seed: u64,
    pub cursor: DataLoaderCursor,
    pub scheduler_step: u64,
    pub current_lr: f64,
    pub dataset_fingerprint: u64,
    /// Optional versioned deterministic training contract. When present it
    /// is stored in NSK1 version 3; ordinary and legacy checkpoints keep
    /// their original version 2 encoding.
    pub resume_contract: Option<String>,
}

impl Default for TrainingProgress {
    fn default() -> Self {
        Self {
            epoch: 0,
            global_step: 0,
            attempted_steps: 0,
            successful_optimizer_steps: 0,
            skipped_steps: 0,
            tokens_seen: 0,
            supervised_tokens_seen: 0,
            best_val_loss: f64::INFINITY,
            last_train_loss: f64::NAN,
            rng_seed: 42,
            cursor: DataLoaderCursor::default(),
            scheduler_step: 0,
            current_lr: 0.0,
            dataset_fingerprint: 0,
            resume_contract: None,
        }
    }
}

/// Complete deserializable training checkpoint bundle (`NSK1`).
#[derive(Debug, Clone)]
pub struct TrainingCheckpoint {
    pub config: ModelConfig,
    pub progress: TrainingProgress,
    pub grad_scaler: GradScalerState,
    pub model_state: StateDict,
    pub optimizer_state: OptimizerStateDict,
}

impl TrainingCheckpoint {
    /// Atomically writes this full training checkpoint (`NSK1` + CRC32) via temp-file + rename.
    pub fn save_atomic<P: AsRef<Path>>(&self, path: P) -> Result<usize, CheckpointError> {
        let path = path.as_ref();
        if self
            .progress
            .resume_contract
            .as_ref()
            .is_some_and(|contract| {
                contract.is_empty() || contract.len() > MAX_RESUME_CONTRACT_BYTES
            })
        {
            return Err(CheckpointError::Format(
                "invalid exact-resume contract length".into(),
            ));
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let mut buf: Vec<u8> = Vec::with_capacity(4096);
        buf.extend_from_slice(NSK_MAGIC);
        write_u32(
            &mut buf,
            if self.progress.resume_contract.is_some() {
                NSK_EXACT_RESUME_VERSION
            } else {
                NSK_VERSION
            },
        );

        // ModelConfig
        let arch_id: u32 = match self.config.architecture {
            ModelArchitecture::RustAi => 0,
            ModelArchitecture::Llama => 1,
            ModelArchitecture::Qwen => 2,
            ModelArchitecture::Unknown => 3,
        };
        write_u32(&mut buf, arch_id);
        write_u64(&mut buf, self.config.vocab_size as u64);
        write_u64(&mut buf, self.config.d_model as u64);
        write_u64(&mut buf, self.config.n_layers as u64);
        write_u64(&mut buf, self.config.n_heads as u64);
        write_u64(&mut buf, self.config.n_kv_heads as u64);
        write_u64(&mut buf, self.config.d_ff as u64);
        write_u64(&mut buf, self.config.max_seq_len as u64);
        write_f32(&mut buf, self.config.rope_theta);
        write_f32(&mut buf, self.config.rms_norm_eps);
        buf.push(u8::from(self.config.tie_embeddings));
        buf.push(u8::from(self.config.has_qkv_bias));
        buf.push(u8::from(self.config.has_qk_norm));
        buf.push(match self.config.rope_style {
            RopeStyle::HalfSplit => 0,
            RopeStyle::Interleaved => 1,
        });
        write_u64(&mut buf, self.config.head_dim_override.unwrap_or(0) as u64);
        write_f32(&mut buf, self.config.rope_scaling_factor);

        // TrainingProgress (v2 appends attempted/successful/skipped/dataset_fingerprint)
        write_u64(&mut buf, self.progress.epoch);
        write_u64(&mut buf, self.progress.global_step);
        write_u64(&mut buf, self.progress.tokens_seen);
        write_u64(&mut buf, self.progress.supervised_tokens_seen);
        write_f64(&mut buf, self.progress.best_val_loss);
        write_f64(&mut buf, self.progress.last_train_loss);
        write_u64(&mut buf, self.progress.rng_seed);
        write_u64(&mut buf, self.progress.cursor.epoch);
        write_u64(&mut buf, self.progress.cursor.batch_idx as u64);
        write_u64(&mut buf, self.progress.cursor.seed);
        write_u64(&mut buf, self.progress.scheduler_step);
        write_f64(&mut buf, self.progress.current_lr);
        write_u64(&mut buf, self.progress.attempted_steps);
        write_u64(&mut buf, self.progress.successful_optimizer_steps);
        write_u64(&mut buf, self.progress.skipped_steps);
        write_u64(&mut buf, self.progress.dataset_fingerprint);
        if let Some(contract) = &self.progress.resume_contract {
            write_str(&mut buf, contract);
        }

        // GradScalerState
        write_f32(&mut buf, self.grad_scaler.scale);
        write_f32(&mut buf, self.grad_scaler.growth_factor);
        write_f32(&mut buf, self.grad_scaler.backoff_factor);
        write_u64(&mut buf, self.grad_scaler.growth_interval);
        write_u64(&mut buf, self.grad_scaler.growth_tracker);
        buf.push(u8::from(self.grad_scaler.dynamic));
        buf.push(u8::from(self.grad_scaler.enabled));
        write_u64(&mut buf, self.grad_scaler.overflow_count);
        write_u64(&mut buf, self.grad_scaler.skipped_steps);

        // Model state_dict
        write_u32(&mut buf, self.model_state.len() as u32);
        for (name, (shape, data)) in &self.model_state {
            write_str(&mut buf, name);
            write_u32(&mut buf, shape.len() as u32);
            for &dim in shape {
                write_u64(&mut buf, dim as u64);
            }
            write_f32_slice(&mut buf, data);
        }

        // Optimizer state_dict
        write_str(&mut buf, &self.optimizer_state.optimizer_type);
        write_u64(&mut buf, self.optimizer_state.global_step);
        write_f64(&mut buf, self.optimizer_state.lr);
        write_u32(&mut buf, self.optimizer_state.params.len() as u32);
        for ps in &self.optimizer_state.params {
            write_str(&mut buf, &ps.name);
            write_u64(&mut buf, ps.step);
            write_f32_slice(&mut buf, &ps.exp_avg);
            write_f32_slice(&mut buf, &ps.exp_avg_sq);
        }

        // Trailing IEEE CRC32 over entire payload
        let crc = crc32_ieee(&buf);
        write_u32(&mut buf, crc);

        let tmp_path = tmp_sibling(path);
        {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, file);
            w.write_all(&buf)?;
            w.flush()?;
            w.into_inner()
                .map_err(|e| CheckpointError::Io(e.into_error()))?
                .sync_all()?;
        }
        // On Windows, fs::rename may fail if destination already exists; remove atomically first if present.
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp_path, path)?;
        Ok(buf.len())
    }

    /// Reads only the shared NSK1 version + model header for memory planning.
    /// No tensors or optimizer state are decoded. The header is untrusted until
    /// the complete checkpoint passes CRC32 and restore validation.
    pub fn inspect_header(path: impl AsRef<Path>) -> Result<(ModelConfig, u64), CheckpointError> {
        let mut file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(CheckpointError::Format(
                "expected a regular NSK1 file".into(),
            ));
        }
        let mut header = [0; 8 + 84];
        file.read_exact(&mut header)?;
        let (_, config) = Self::read_header(&mut ByteReader::new(&header))?;
        config
            .validate()
            .map_err(|e| CheckpointError::Format(e.to_string()))?;
        Ok((config, metadata.len()))
    }

    fn read_header(rd: &mut ByteReader<'_>) -> Result<(u32, ModelConfig), CheckpointError> {
        let magic = rd.read_bytes(4)?;
        if magic != NSK_MAGIC {
            return Err(CheckpointError::Format(format!(
                "invalid checkpoint magic: expected NSK1, got {:?}",
                String::from_utf8_lossy(magic)
            )));
        }
        let ver = rd.read_u32()?;
        if ver != 1 && ver != NSK_VERSION && ver != NSK_EXACT_RESUME_VERSION {
            return Err(CheckpointError::Format(format!(
                "unsupported NSK1 version {ver} (supported: 1, {NSK_VERSION}, {NSK_EXACT_RESUME_VERSION})"
            )));
        }

        let arch = match rd.read_u32()? {
            0 => ModelArchitecture::RustAi,
            1 => ModelArchitecture::Llama,
            2 => ModelArchitecture::Qwen,
            _ => ModelArchitecture::Unknown,
        };
        let vocab_size = rd.read_u64()? as usize;
        let d_model = rd.read_u64()? as usize;
        let n_layers = rd.read_u64()? as usize;
        let n_heads = rd.read_u64()? as usize;
        let n_kv_heads = rd.read_u64()? as usize;
        let d_ff = rd.read_u64()? as usize;
        let max_seq_len = rd.read_u64()? as usize;
        let rope_theta = rd.read_f32()?;
        let rms_norm_eps = rd.read_f32()?;
        let tie_embeddings = rd.read_u8()? != 0;
        let has_qkv_bias = rd.read_u8()? != 0;
        let has_qk_norm = rd.read_u8()? != 0;
        let rope_style = match rd.read_u8()? {
            1 => RopeStyle::Interleaved,
            _ => RopeStyle::HalfSplit,
        };
        let hd_ov = rd.read_u64()? as usize;
        let rope_scaling_factor = rd.read_f32()?;

        let config = ModelConfig {
            architecture: arch,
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
            head_dim_override: if hd_ov == 0 { None } else { Some(hd_ov) },
            rope_style,
            rope_scaling_factor,
            sliding_window: None,
            has_qkv_bias,
            has_qk_norm,
        };
        Ok((ver, config))
    }

    /// Loads and CRC32-verifies an `NSK1` training checkpoint from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, CheckpointError> {
        let mut raw = Vec::new();
        File::open(path.as_ref())?.read_to_end(&mut raw)?;
        if raw.len() < 12 {
            return Err(CheckpointError::Format("checkpoint file truncated".into()));
        }
        let body_len = raw.len() - 4;
        let stored_crc = u32::from_le_bytes(raw[body_len..].try_into().unwrap());
        let computed_crc = crc32_ieee(&raw[..body_len]);
        if stored_crc != computed_crc {
            return Err(CheckpointError::Format(format!(
                "CRC32 mismatch: stored=0x{stored_crc:08X} computed=0x{computed_crc:08X}"
            )));
        }
        let mut rd = ByteReader::new(&raw[..body_len]);
        let (ver, config) = Self::read_header(&mut rd)?;
        let epoch = rd.read_u64()?;
        let global_step = rd.read_u64()?;
        let tokens_seen = rd.read_u64()?;
        let supervised_tokens_seen = rd.read_u64()?;
        let best_val_loss = rd.read_f64()?;
        let last_train_loss = rd.read_f64()?;
        let rng_seed = rd.read_u64()?;
        let cursor = DataLoaderCursor {
            epoch: rd.read_u64()?,
            batch_idx: rd.read_u64()? as usize,
            seed: rd.read_u64()?,
        };
        let scheduler_step = rd.read_u64()?;
        let current_lr = rd.read_f64()?;
        let (attempted_steps, successful_optimizer_steps, skipped_steps, dataset_fingerprint) =
            if ver >= 2 {
                (
                    rd.read_u64()?,
                    rd.read_u64()?,
                    rd.read_u64()?,
                    rd.read_u64()?,
                )
            } else {
                (global_step, global_step, 0, 0)
            };
        let resume_contract = if ver == NSK_EXACT_RESUME_VERSION {
            let len = rd.read_u32()? as usize;
            if len == 0 || len > MAX_RESUME_CONTRACT_BYTES {
                return Err(CheckpointError::Format(
                    "invalid exact-resume contract length".into(),
                ));
            }
            let raw = rd.read_bytes(len)?;
            Some(
                std::str::from_utf8(raw)
                    .map_err(|_| {
                        CheckpointError::Format("invalid UTF-8 exact-resume contract".into())
                    })?
                    .to_owned(),
            )
        } else {
            None
        };
        let progress = TrainingProgress {
            epoch,
            global_step,
            attempted_steps,
            successful_optimizer_steps,
            skipped_steps,
            tokens_seen,
            supervised_tokens_seen,
            best_val_loss,
            last_train_loss,
            rng_seed,
            cursor,
            scheduler_step,
            current_lr,
            dataset_fingerprint,
            resume_contract,
        };

        let grad_scaler = GradScalerState {
            scale: rd.read_f32()?,
            growth_factor: rd.read_f32()?,
            backoff_factor: rd.read_f32()?,
            growth_interval: rd.read_u64()?,
            growth_tracker: rd.read_u64()?,
            dynamic: rd.read_u8()? != 0,
            enabled: rd.read_u8()? != 0,
            overflow_count: rd.read_u64()?,
            skipped_steps: rd.read_u64()?,
        };

        let n_model = rd.read_u32()? as usize;
        let mut model_state = BTreeMap::new();
        for _ in 0..n_model {
            let name = rd.read_str()?;
            let rank = rd.read_u32()? as usize;
            // Refuse impossible counts before reserving from file-supplied values.
            if rank > (body_len - rd.pos) / 8 {
                return Err(CheckpointError::Format(
                    "invalid checkpoint tensor rank".into(),
                ));
            }
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                shape.push(rd.read_u64()? as usize);
            }
            let data = rd.read_f32_vec()?;
            model_state.insert(name, (shape, data));
        }

        let optimizer_type = rd.read_str()?;
        let opt_step = rd.read_u64()?;
        let opt_lr = rd.read_f64()?;
        let n_opt = rd.read_u32()? as usize;
        // Each record has at least a name length, step and two vector lengths.
        if n_opt > (body_len - rd.pos) / (4 + 8 + 8 + 8) {
            return Err(CheckpointError::Format(
                "invalid checkpoint optimizer count".into(),
            ));
        }
        let mut params = Vec::with_capacity(n_opt);
        for _ in 0..n_opt {
            let name = rd.read_str()?;
            let step = rd.read_u64()?;
            let exp_avg = rd.read_f32_vec()?;
            let exp_avg_sq = rd.read_f32_vec()?;
            params.push(ParamOptimState {
                name,
                step,
                exp_avg,
                exp_avg_sq,
            });
        }
        let optimizer_state = OptimizerStateDict {
            optimizer_type,
            global_step: opt_step,
            lr: opt_lr,
            params,
        };
        if ver == NSK_EXACT_RESUME_VERSION && rd.pos != body_len {
            return Err(CheckpointError::Format(
                "trailing bytes in exact-resume checkpoint".into(),
            ));
        }

        Ok(Self {
            config,
            progress,
            grad_scaler,
            model_state,
            optimizer_state,
        })
    }
}

/// Keeps at most `keep_last` `step_*.nsk` checkpoints in `dir` (never removes `best.nsk`!).
pub fn prune_step_checkpoints<P: AsRef<Path>>(
    dir: P,
    keep_last: usize,
) -> Result<usize, CheckpointError> {
    if keep_last == 0 {
        return Ok(0);
    }
    let mut step_files: Vec<(u64, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir.as_ref())?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(stem) = name
            .strip_prefix("step_")
            .and_then(|s| s.strip_suffix(".nsk"))
            && let Ok(step) = stem.parse::<u64>()
        {
            step_files.push((step, entry.path()));
        }
    }
    step_files.sort_by_key(|(s, _)| *s);
    let mut removed = 0usize;
    if step_files.len() > keep_last {
        let to_drop = step_files.len() - keep_last;
        for (_, p) in &step_files[..to_drop] {
            if fs::remove_file(p).is_ok() {
                removed += 1;
            }
        }
    }
    Ok(removed)
}

// =========================================================================
// Zero-Python Model Exporters (NSM1, R5M1, SafeTensors)
// =========================================================================

/// Exports trained model weights directly to Neural Systems `NSM1` (`.nsm`, 64B aligned + CRC32)
/// in `DType::F32`, `DType::BF16`, or `DType::F16` — immediately runnable in `nsr`!
pub fn export_nsm1<P: AsRef<Path>>(
    path: P,
    config: &ModelConfig,
    state_dict: &StateDict,
    dtype: DType,
) -> Result<usize, CheckpointError> {
    let ordered_names = canonical_tensor_order(config, state_dict);
    let mut encoded: Vec<(String, Vec<usize>, DType, Vec<u8>)> =
        Vec::with_capacity(ordered_names.len());

    for name in ordered_names {
        let (shape, data) = state_dict.get(&name).ok_or_else(|| {
            CheckpointError::Format(format!("export_nsm1 missing tensor '{name}'"))
        })?;
        // Keep 1D norm weights in FP32 for maximum inference accuracy (matching NSM1 mixed policy)
        let eff_dtype = if shape.len() == 1 { DType::F32 } else { dtype };
        let bytes = encode_f32_as_dtype(data, eff_dtype)?;
        encoded.push((name, shape.clone(), eff_dtype, bytes));
    }

    let write_list: Vec<NsmWriteTensor<'_>> = encoded
        .iter()
        .map(|(n, s, dt, b)| NsmWriteTensor {
            name: n.as_str(),
            dtype: *dt,
            shape: s.clone(),
            data: b.as_slice(),
        })
        .collect();

    let tmp_path = tmp_sibling(path.as_ref());
    let written = NsmWriter::write_file(&tmp_path, config, &write_list)
        .map_err(|e| CheckpointError::Format(format!("NSM1 write failed: {e}")))?;
    if path.as_ref().exists() {
        let _ = fs::remove_file(path.as_ref());
    }
    fs::rename(&tmp_path, path.as_ref())?;
    Ok(written)
}

/// Exports trained RustAI weights directly to `R5M1` FP32 (`.bin`) drop-in compatible with `nsr`!
pub fn export_r5m1<P: AsRef<Path>>(
    path: P,
    config: &ModelConfig,
    state_dict: &StateDict,
) -> Result<usize, CheckpointError> {
    let mut buf = Vec::with_capacity(44);
    buf.extend_from_slice(b"R5M1");
    write_u32(&mut buf, 1);
    write_u32(&mut buf, config.vocab_size as u32);
    write_u32(&mut buf, config.d_model as u32);
    write_u32(&mut buf, config.n_layers as u32);
    write_u32(&mut buf, config.n_heads as u32);
    write_u32(&mut buf, config.n_kv_heads as u32);
    write_u32(&mut buf, config.d_ff as u32);
    write_u32(&mut buf, config.max_seq_len as u32);
    write_f32(&mut buf, config.rope_theta);
    write_f32(&mut buf, config.rms_norm_eps);

    let ordered = canonical_tensor_order(config, state_dict);
    for name in ordered {
        let (_, data) = state_dict.get(&name).ok_or_else(|| {
            CheckpointError::Format(format!("export_r5m1 missing tensor '{name}'"))
        })?;
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    let tmp_path = tmp_sibling(path.as_ref());
    {
        let mut f = BufWriter::new(File::create(&tmp_path)?);
        f.write_all(&buf)?;
        f.flush()?;
    }
    if path.as_ref().exists() {
        let _ = fs::remove_file(path.as_ref());
    }
    fs::rename(&tmp_path, path.as_ref())?;
    Ok(buf.len())
}

/// Exports trained model directly to Hugging Face `SafeTensors` (`.safetensors`) in `F32`/`BF16`/`F16`,
/// optionally writing sibling `config.json` when `write_config_json == true`.
pub fn export_safetensors<P: AsRef<Path>>(
    path: P,
    config: &ModelConfig,
    state_dict: &StateDict,
    dtype: DType,
    write_config_json: bool,
) -> Result<usize, CheckpointError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let st_dtype = match dtype {
        DType::F32 => "F32",
        DType::BF16 => "BF16",
        DType::F16 => "F16",
        other => {
            return Err(CheckpointError::Format(format!(
                "SafeTensors export supports F32/BF16/F16, got {other}"
            )));
        }
    };

    // Map canonical RustAI names -> standard Llama/HF SafeTensors tensor names
    let ordered = canonical_tensor_order(config, state_dict);
    let mut payload = Vec::new();
    let mut header_entries = Vec::with_capacity(ordered.len());

    for name in ordered {
        let (shape, data) = state_dict.get(&name).ok_or_else(|| {
            CheckpointError::Format(format!("export_safetensors missing tensor '{name}'"))
        })?;
        let hf_name = rustai_to_hf_name(&name);
        let bytes = encode_f32_as_dtype(data, dtype)?;
        let start = payload.len();
        payload.extend_from_slice(&bytes);
        let end = payload.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{hf_name}\":{{\"dtype\":\"{st_dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }

    let header_json = format!(
        "{{\"__metadata__\":{{\"format\":\"ns-ml\",\"architecture\":\"{}\"}},{}}}",
        config.architecture,
        header_entries.join(",")
    );
    let hdr_bytes = header_json.as_bytes();
    let hdr_len = hdr_bytes.len() as u64;

    let tmp_path = tmp_sibling(path);
    {
        let mut f = BufWriter::new(File::create(&tmp_path)?);
        f.write_all(&hdr_len.to_le_bytes())?;
        f.write_all(hdr_bytes)?;
        f.write_all(&payload)?;
        f.flush()?;
    }
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp_path, path)?;

    if write_config_json && let Some(parent) = path.parent() {
        let cfg_json = format!(
            "{{\n  \"architectures\": [\"LlamaForCausalLM\"],\n  \"model_type\": \"llama\",\n  \"vocab_size\": {},\n  \"hidden_size\": {},\n  \"num_hidden_layers\": {},\n  \"num_attention_heads\": {},\n  \"num_key_value_heads\": {},\n  \"intermediate_size\": {},\n  \"max_position_embeddings\": {},\n  \"rope_theta\": {},\n  \"rms_norm_eps\": {},\n  \"tie_word_embeddings\": {},\n  \"torch_dtype\": \"{}\"\n}}\n",
            config.vocab_size,
            config.d_model,
            config.n_layers,
            config.n_heads,
            config.n_kv_heads,
            config.d_ff,
            config.max_seq_len,
            config.rope_theta,
            config.rms_norm_eps,
            config.tie_embeddings,
            match dtype {
                DType::BF16 => "bfloat16",
                DType::F16 => "float16",
                _ => "float32",
            }
        );
        fs::write(parent.join("config.json"), cfg_json)?;
    }

    Ok(8 + hdr_bytes.len() + payload.len())
}

fn canonical_tensor_order(config: &ModelConfig, state_dict: &StateDict) -> Vec<String> {
    let mut out = vec!["tok_emb.weight".to_string()];
    for i in 0..config.n_layers {
        out.push(format!("layers.{i}.attn_norm.weight"));
        out.push(format!("layers.{i}.attn.wq.weight"));
        out.push(format!("layers.{i}.attn.wk.weight"));
        out.push(format!("layers.{i}.attn.wv.weight"));
        out.push(format!("layers.{i}.attn.wo.weight"));
        out.push(format!("layers.{i}.ffn_norm.weight"));
        out.push(format!("layers.{i}.ffn.w_gate.weight"));
        out.push(format!("layers.{i}.ffn.w_up.weight"));
        out.push(format!("layers.{i}.ffn.w_down.weight"));
    }
    out.push("final_norm.weight".to_string());
    if !config.tie_embeddings && state_dict.contains_key("lm_head.weight") {
        out.push("lm_head.weight".to_string());
    }
    // Append any optional tensors (QKV bias, QK norm) deterministically
    for k in state_dict.keys() {
        if !out.contains(k) {
            out.push(k.clone());
        }
    }
    out
}

fn rustai_to_hf_name(name: &str) -> String {
    if name == "tok_emb.weight" {
        return "model.embed_tokens.weight".into();
    }
    if name == "final_norm.weight" {
        return "model.norm.weight".into();
    }
    if name == "lm_head.weight" {
        return "lm_head.weight".into();
    }
    if let Some(rest) = name.strip_prefix("layers.")
        && let Some((idx, tail)) = rest.split_once('.')
    {
        let mapped = match tail {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn.wq.weight" => "self_attn.q_proj.weight",
            "attn.wk.weight" => "self_attn.k_proj.weight",
            "attn.wv.weight" => "self_attn.v_proj.weight",
            "attn.wo.weight" => "self_attn.o_proj.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "ffn.w_gate.weight" => "mlp.gate_proj.weight",
            "ffn.w_up.weight" => "mlp.up_proj.weight",
            "ffn.w_down.weight" => "mlp.down_proj.weight",
            other => other,
        };
        return format!("model.layers.{idx}.{mapped}");
    }
    name.to_string()
}

fn encode_f32_as_dtype(data: &[f32], dtype: DType) -> Result<Vec<u8>, CheckpointError> {
    match dtype {
        DType::F32 => {
            let mut b = Vec::with_capacity(data.len() * 4);
            for &v in data {
                b.extend_from_slice(&v.to_le_bytes());
            }
            Ok(b)
        }
        DType::BF16 => {
            let mut b = Vec::with_capacity(data.len() * 2);
            for &v in data {
                b.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Ok(b)
        }
        DType::F16 => {
            let mut b = Vec::with_capacity(data.len() * 2);
            for &v in data {
                b.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            Ok(b)
        }
        other => Err(CheckpointError::Format(format!(
            "unsupported export dtype {other}"
        ))),
    }
}

fn tmp_sibling(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}
fn write_f32_slice(buf: &mut Vec<u8>, data: &[f32]) {
    write_u64(buf, data.len() as u64);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], CheckpointError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| CheckpointError::Format("offset overflow".into()))?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| CheckpointError::Format("unexpected EOF in checkpoint".into()))?;
        self.pos = end;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, CheckpointError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u32(&mut self) -> Result<u32, CheckpointError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, CheckpointError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, CheckpointError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, CheckpointError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String, CheckpointError> {
        let len = self.read_u32()? as usize;
        let b = self.read_bytes(len)?;
        String::from_utf8(b.to_vec())
            .map_err(|e| CheckpointError::Format(format!("invalid UTF-8 string: {e}")))
    }
    fn read_f32_vec(&mut self) -> Result<Vec<f32>, CheckpointError> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(
            len.checked_mul(4)
                .ok_or_else(|| CheckpointError::Format("f32 vec byte length overflow".into()))?,
        )?;
        let mut out = Vec::with_capacity(len);
        for &c in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ns_amp::GradScaler;
    use ns_autograd::Graph;
    use ns_formats::{NsmFile, R5m1File, SafeTensorsFile};
    use ns_nn::{CausalLanguageModel, Module};
    use ns_optim::{AdamW, AdamWConfig, Optimizer};

    #[test]
    fn versioned_exact_resume_contract_and_legacy_checkpoint_compatibility() {
        let progress = TrainingProgress {
            global_step: 3,
            attempted_steps: 4,
            successful_optimizer_steps: 3,
            skipped_steps: 1,
            last_train_loss: 1.0,
            dataset_fingerprint: 0x1234,
            ..Default::default()
        };
        let checkpoint = TrainingCheckpoint {
            config: ModelConfig::default(),
            progress,
            grad_scaler: GradScaler::new(false).state(),
            model_state: BTreeMap::new(),
            optimizer_state: OptimizerStateDict {
                optimizer_type: "adamw".to_owned(),
                global_step: 3,
                lr: 1e-4,
                params: Vec::new(),
            },
        };
        let root = std::env::temp_dir().join(format!(
            "ns_resume_contract_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let v2 = root.join("v2.nsk");
        let v1 = root.join("v1.nsk");
        let v3 = root.join("v3.nsk");
        let bad = root.join("bad.nsk");
        checkpoint.save_atomic(&v2).unwrap();
        let mut legacy = fs::read(&v2).unwrap();
        assert_eq!(&legacy[4..8], &2u32.to_le_bytes());
        assert_eq!(
            TrainingCheckpoint::load(&v2).unwrap().progress,
            checkpoint.progress
        );
        // Header: magic/version + 84-byte model metadata + 96-byte v1
        // progress. Version 2 appends four u64s to that progress region.
        const V2_APPEND: usize = 8 + 84 + 96;
        const V3_LENGTH: usize = V2_APPEND + 32;
        legacy.truncate(legacy.len() - 4);
        legacy.drain(V2_APPEND..V3_LENGTH);
        legacy[4..8].copy_from_slice(&1u32.to_le_bytes());
        let crc = crc32_ieee(&legacy);
        legacy.extend_from_slice(&crc.to_le_bytes());
        fs::write(&v1, legacy).unwrap();
        let old = TrainingCheckpoint::load(&v1).unwrap();
        assert_eq!(old.progress.global_step, 3);
        assert_eq!(old.progress.attempted_steps, 3);
        assert_eq!(old.progress.skipped_steps, 0);
        assert_eq!(old.progress.dataset_fingerprint, 0);
        assert_eq!(old.progress.resume_contract, None);

        let mut exact = checkpoint.clone();
        exact.progress.resume_contract = Some("ns-exact-sft-cpu-v1\nhorizon=4".into());
        exact.save_atomic(&v3).unwrap();
        let loaded = TrainingCheckpoint::load(&v3).unwrap();
        assert_eq!(loaded.progress, exact.progress);
        assert_eq!(loaded.optimizer_state, exact.optimizer_state);
        for path in [&v1, &v2, &v3] {
            let (header, bytes) = TrainingCheckpoint::inspect_header(path).unwrap();
            assert_eq!(header, checkpoint.config);
            assert_eq!(bytes, path.metadata().unwrap().len());
        }
        let mut corrupt = fs::read(&v3).unwrap();
        assert_eq!(&corrupt[4..8], &3u32.to_le_bytes());
        corrupt.truncate(corrupt.len() - 4);
        corrupt[V3_LENGTH..V3_LENGTH + 4]
            .copy_from_slice(&((MAX_RESUME_CONTRACT_BYTES + 1) as u32).to_le_bytes());
        let crc = crc32_ieee(&corrupt);
        corrupt.extend_from_slice(&crc.to_le_bytes());
        fs::write(&bad, corrupt).unwrap();
        assert!(
            matches!(TrainingCheckpoint::load(&bad), Err(CheckpointError::Format(message)) if message.contains("contract length"))
        );
        // Header admission must never substitute for a full CRC/load check.
        assert!(TrainingCheckpoint::inspect_header(&bad).is_ok());
        fs::write(&bad, &fs::read(&v3).unwrap()[..91]).unwrap();
        assert!(TrainingCheckpoint::inspect_header(&bad).is_err());
        let mut invalid = fs::read(&v2).unwrap();
        invalid[12..20].fill(0); // zero vocabulary
        fs::write(&bad, invalid).unwrap();
        assert!(TrainingCheckpoint::inspect_header(&bad).is_err());
        exact.progress.resume_contract = Some(String::new());
        let absent = root.join("must-not-exist.nsk");
        assert!(exact.save_atomic(&absent).is_err());
        assert!(!absent.exists());
        for path in [v1, v2, v3, bad] {
            fs::remove_file(path).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn atomic_checkpoint_roundtrip_and_zero_python_exports_nsm_r5m1_safetensors() {
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 64,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let model = CausalLanguageModel::new(cfg.clone(), 0.0, 77).unwrap();
        let store = model.param_store();
        let mut opt = AdamW::new(AdamWConfig::default());

        // Run 2 steps so AdamW moments are non-zero
        let g = Graph::new();
        let logits = model.forward(&g, &[1, 2, 3, 4], 1, 4).unwrap();
        let loss = ns_autograd::GradTensor::cross_entropy(&logits, &[2, 3, 4, 5], -100, 0.0, false)
            .unwrap();
        let gs = loss.backward().unwrap();
        store.accumulate_from(&gs, 1.0);
        opt.step(&store);

        let ckpt = TrainingCheckpoint {
            config: cfg.clone(),
            progress: TrainingProgress {
                epoch: 1,
                global_step: 42,
                tokens_seen: 12345,
                supervised_tokens_seen: 6789,
                best_val_loss: 0.912,
                last_train_loss: 0.85,
                rng_seed: 3150,
                cursor: DataLoaderCursor {
                    epoch: 1,
                    batch_idx: 17,
                    seed: 3150,
                },
                scheduler_step: 42,
                current_lr: 3.1e-5,
                attempted_steps: 44,
                successful_optimizer_steps: 42,
                skipped_steps: 2,
                dataset_fingerprint: 0xABCD_1234,
                resume_contract: None,
            },
            grad_scaler: GradScaler::new(true).state(),
            model_state: model.state_dict(),
            optimizer_state: opt.state_dict(&store),
        };

        let tmp = std::env::temp_dir().join("ns_checkpoint_test_suite");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let ckpt_path = tmp.join("step_42.nsk");
        ckpt.save_atomic(&ckpt_path).unwrap();
        let loaded = TrainingCheckpoint::load(&ckpt_path).unwrap();
        assert_eq!(loaded.progress, ckpt.progress);
        assert_eq!(loaded.grad_scaler, ckpt.grad_scaler);
        assert_eq!(loaded.model_state, ckpt.model_state);
        assert_eq!(loaded.optimizer_state, ckpt.optimizer_state);

        // Corrupt 1 byte -> CRC32 must catch it!
        let mut bad = fs::read(&ckpt_path).unwrap();
        bad[32] ^= 0xFF;
        let bad_path = tmp.join("corrupt.nsk");
        fs::write(&bad_path, bad).unwrap();
        assert!(TrainingCheckpoint::load(&bad_path).is_err());

        // Export to NSM1, R5M1, and SafeTensors and validate with ns-formats readers!
        let nsm_path = tmp.join("exported.nsm");
        export_nsm1(&nsm_path, &cfg, &ckpt.model_state, DType::BF16).unwrap();
        let nsm = NsmFile::open(&nsm_path, true).unwrap();
        assert_eq!(nsm.config().vocab_size, 64);

        let r5_path = tmp.join("exported.bin");
        export_r5m1(&r5_path, &cfg, &ckpt.model_state).unwrap();
        let r5 = R5m1File::open(&r5_path, true).unwrap();
        assert_eq!(r5.config().d_model, 32);

        let st_path = tmp.join("model.safetensors");
        export_safetensors(&st_path, &cfg, &ckpt.model_state, DType::BF16, true).unwrap();
        let st = SafeTensorsFile::open(&st_path).unwrap();
        assert!(
            st.entries()
                .iter()
                .any(|t| t.name == "model.embed_tokens.weight")
        );
        assert!(tmp.join("config.json").is_file());

        let _ = fs::remove_dir_all(&tmp);
    }
}
