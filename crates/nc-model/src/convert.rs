//! Rust-native model quantizer & `.ncm` converter (`R5M1` / `SafeTensors` -> `FP32`/`FP16`/`BF16`/`Q8_0`/`Q4_0`/mixed).

use std::path::Path;

use nc_core::{DType, HfWeightMapper, ModelError, WeightMapper, WeightRole};
use nc_formats::{NcmWriteTensor, NcmWriter, R5m1File, SafeTensorsBundle, ncm::NCM_PAYLOAD_ALIGN};
use nc_quant::{
    BudgetQuantPlan, TensorSensitivitySpec, default_tensor_sensitivity, dequantize_bf16,
    dequantize_f16, dequantize_q2_0, dequantize_q3_0, dequantize_q4_0, dequantize_q5_0,
    dequantize_q6_0, dequantize_q8_0, evaluate_quant_error,
    plan_mixed_quantization_for_aligned_budget, quantize_bf16, quantize_f16, quantize_q2_0,
    quantize_q3_0, quantize_q4_0, quantize_q5_0, quantize_q6_0, quantize_q8_0,
};

/// Options controlling model quantization precision and mixed-precision embedding policy.
#[derive(Debug, Clone, Copy)]
pub struct QuantizationOptions {
    /// Target dtype for linear layer projection matrices (`wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`).
    pub linear_dtype: DType,
    /// Target dtype for tied `tok_emb` / `lm_head` (e.g., `Q8_0` or `F16` when `linear_dtype` is `Q4_0`).
    pub embedding_dtype: DType,
}

impl QuantizationOptions {
    /// Uniform target precision for linears; keeps embeddings at least `Q8_0` when `linear_dtype == Q4_0`
    /// if `mixed_embeddings` is enabled, for superior generation quality.
    #[must_use]
    pub const fn new(linear_dtype: DType, mixed_embeddings: bool) -> Self {
        let embedding_dtype = if mixed_embeddings
            && matches!(
                linear_dtype,
                DType::Q6_0 | DType::Q5_0 | DType::Q4_0 | DType::Q3_0 | DType::Q2_0
            ) {
            DType::Q8_0
        } else {
            linear_dtype
        };
        Self {
            linear_dtype,
            embedding_dtype,
        }
    }
}

/// Summary report produced by [`quantize_to_ncm`].
#[derive(Debug, Clone)]
pub struct QuantizationSummary {
    pub source_bytes: usize,
    pub output_bytes: usize,
    pub compression_ratio: f64,
    pub linear_dtype: DType,
    pub embedding_dtype: DType,
    pub tensors_written: usize,
    pub worst_tensor_sqnr_db: f32,
    pub mean_tensor_sqnr_db: f32,
}

fn require_packed_row_alignment(
    name: &str,
    shape: &[usize],
    dtype: DType,
) -> Result<(), ModelError> {
    if dtype.is_quantized()
        && !shape
            .last()
            .is_some_and(|&row| row != 0 && row.is_multiple_of(dtype.block_size()))
    {
        return Err(ModelError::InvalidWeight {
            name: name.into(),
            reason: format!(
                "row width must be a whole {}-element {} block",
                dtype.block_size(),
                dtype
            ),
        });
    }
    Ok(())
}

fn encode_f32_slice(data: &[f32], dtype: DType) -> Result<(Vec<u8>, f32), ModelError> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(data.len() * 4);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok((out, f32::INFINITY))
        }
        DType::F16 => {
            let bytes = quantize_f16(data);
            let recon = dequantize_f16(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::BF16 => {
            let bytes = quantize_bf16(data);
            let recon = dequantize_bf16(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::Q8_0 => {
            let bytes = quantize_q8_0(data)?;
            let recon = dequantize_q8_0(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::Q4_0 => {
            let bytes = quantize_q4_0(data)?;
            let recon = dequantize_q4_0(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::Q6_0 => {
            let bytes = quantize_q6_0(data)?;
            let recon = dequantize_q6_0(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::Q5_0 => {
            let bytes = quantize_q5_0(data)?;
            let recon = dequantize_q5_0(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::Q3_0 => {
            let bytes = quantize_q3_0(data)?;
            let recon = dequantize_q3_0(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        DType::Q2_0 => {
            let bytes = quantize_q2_0(data)?;
            let recon = dequantize_q2_0(&bytes)?;
            let m = evaluate_quant_error(data, &recon);
            Ok((bytes, m.sqnr_db))
        }
        other => Err(ModelError::InvalidConfig(format!(
            "unsupported quantization target dtype {other}"
        ))),
    }
}

fn decode_st_to_f32(
    bundle: &SafeTensorsBundle,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>), ModelError> {
    let (entry, bytes) = bundle
        .tensor(name)
        .ok_or_else(|| ModelError::InvalidWeight {
            name: name.to_string(),
            reason: "missing tensor in SafeTensors bundle".into(),
        })?;
    let vals = match entry.nc_dtype() {
        Some(DType::F32) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        Some(DType::F16) => dequantize_f16(bytes)?,
        Some(DType::BF16) => dequantize_bf16(bytes)?,
        other => {
            return Err(ModelError::InvalidWeight {
                name: name.to_string(),
                reason: format!("unsupported SafeTensors dtype {other:?} for conversion"),
            });
        }
    };
    Ok((entry.shape.clone(), vals))
}

/// Converts and quantizes a RustAI `R5M1` or Hugging Face `SafeTensors` model (single-file or
/// sharded directory) into a 64-byte aligned, CRC32-verified `.ncm` file.
///
/// Norm weights and biases are always preserved in `F32`.
pub fn quantize_to_ncm<P: AsRef<Path>, Q: AsRef<Path>>(
    src_path: P,
    dst_ncm: Q,
    opts: QuantizationOptions,
) -> Result<QuantizationSummary, ModelError> {
    let p = src_path.as_ref();
    let is_st = p.is_dir()
        || p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));

    let mut encoded_tensors: Vec<(String, DType, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut sqnr_values: Vec<f32> = Vec::new();
    let (cfg, source_bytes) = if is_st {
        let bundle = SafeTensorsBundle::open(p)?;
        let cfg = bundle.config().clone();
        let source_bytes = bundle.total_bytes();
        let mapper = HfWeightMapper;

        let find_req = |role: WeightRole| -> Result<String, ModelError> {
            mapper
                .candidate_names(role)
                .into_iter()
                .find(|c| bundle.tensor(c).is_some())
                .ok_or_else(|| ModelError::InvalidWeight {
                    name: format!("{role:?}"),
                    reason: "missing required tensor in SafeTensors bundle".into(),
                })
        };
        let find_opt = |role: WeightRole| -> Option<String> {
            mapper
                .candidate_names(role)
                .into_iter()
                .find(|c| bundle.tensor(c).is_some())
        };

        let mut push_tensor =
            |canonical: String, src_name: &str, target: DType| -> Result<(), ModelError> {
                let (shape, f32_vals) = decode_st_to_f32(&bundle, src_name)?;
                require_packed_row_alignment(&canonical, &shape, target)?;
                let (bytes, sqnr) = encode_f32_slice(&f32_vals, target)?;
                if sqnr.is_finite() {
                    sqnr_values.push(sqnr);
                }
                encoded_tensors.push((canonical, target, shape, bytes));
                Ok(())
            };

        push_tensor(
            "tok_emb.weight".into(),
            &find_req(WeightRole::TokenEmbedding)?,
            opts.embedding_dtype,
        )?;

        for l in 0..cfg.n_layers {
            push_tensor(
                format!("layers.{l}.attn_norm.weight"),
                &find_req(WeightRole::LayerAttnNorm(l))?,
                DType::F32,
            )?;
            push_tensor(
                format!("layers.{l}.attn.wq.weight"),
                &find_req(WeightRole::LayerQWeight(l))?,
                opts.linear_dtype,
            )?;
            push_tensor(
                format!("layers.{l}.attn.wk.weight"),
                &find_req(WeightRole::LayerKWeight(l))?,
                opts.linear_dtype,
            )?;
            push_tensor(
                format!("layers.{l}.attn.wv.weight"),
                &find_req(WeightRole::LayerVWeight(l))?,
                opts.linear_dtype,
            )?;
            push_tensor(
                format!("layers.{l}.attn.wo.weight"),
                &find_req(WeightRole::LayerOWeight(l))?,
                opts.linear_dtype,
            )?;
            if let Some(n) = find_opt(WeightRole::LayerQBias(l)) {
                push_tensor(format!("layers.{l}.attn.wq.bias"), &n, DType::F32)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerKBias(l)) {
                push_tensor(format!("layers.{l}.attn.wk.bias"), &n, DType::F32)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerVBias(l)) {
                push_tensor(format!("layers.{l}.attn.wv.bias"), &n, DType::F32)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerQNorm(l)) {
                push_tensor(format!("layers.{l}.attn.q_norm.weight"), &n, DType::F32)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerKNorm(l)) {
                push_tensor(format!("layers.{l}.attn.k_norm.weight"), &n, DType::F32)?;
            }
            push_tensor(
                format!("layers.{l}.ffn_norm.weight"),
                &find_req(WeightRole::LayerFfnNorm(l))?,
                DType::F32,
            )?;
            push_tensor(
                format!("layers.{l}.ffn.w_gate.weight"),
                &find_req(WeightRole::LayerGateWeight(l))?,
                opts.linear_dtype,
            )?;
            push_tensor(
                format!("layers.{l}.ffn.w_up.weight"),
                &find_req(WeightRole::LayerUpWeight(l))?,
                opts.linear_dtype,
            )?;
            push_tensor(
                format!("layers.{l}.ffn.w_down.weight"),
                &find_req(WeightRole::LayerDownWeight(l))?,
                opts.linear_dtype,
            )?;
        }

        push_tensor(
            "final_norm.weight".into(),
            &find_req(WeightRole::FinalNorm)?,
            DType::F32,
        )?;
        if !cfg.tie_embeddings
            && let Some(lm) = find_opt(WeightRole::LmHead)
        {
            push_tensor("lm_head.weight".into(), &lm, opts.embedding_dtype)?;
        }

        (cfg, source_bytes)
    } else {
        let src = R5m1File::open(p, true)?;
        let cfg = src.config().clone();
        let source_bytes = src.file_bytes();
        encoded_tensors.reserve(src.tensors().len());

        for (idx, desc) in src.tensors().iter().enumerate() {
            let is_norm = desc.name.ends_with("norm.weight");
            let target_dtype = if is_norm {
                DType::F32
            } else if desc.name == "tok_emb.weight" {
                opts.embedding_dtype
            } else {
                opts.linear_dtype
            };

            let owned_fallback;
            let f32_slice: &[f32] = if let Some(zc) = src.tensor_f32_zero_copy(idx) {
                zc
            } else {
                owned_fallback = src.tensor_f32_owned(idx)?;
                &owned_fallback
            };

            require_packed_row_alignment(&desc.name, &desc.shape, target_dtype)?;
            let (bytes, sqnr) = encode_f32_slice(f32_slice, target_dtype)?;
            if sqnr.is_finite() {
                sqnr_values.push(sqnr);
            }
            encoded_tensors.push((desc.name.clone(), target_dtype, desc.shape.clone(), bytes));
        }
        (cfg, source_bytes)
    };

    let write_refs: Vec<NcmWriteTensor<'_>> = encoded_tensors
        .iter()
        .map(|(name, dtype, shape, data)| NcmWriteTensor {
            name: name.as_str(),
            dtype: *dtype,
            shape: shape.clone(),
            data: data.as_slice(),
        })
        .collect();

    let output_bytes = NcmWriter::write_file_new(dst_ncm, &cfg, &write_refs)?;

    let worst_sqnr = sqnr_values.iter().copied().fold(f32::INFINITY, f32::min);
    let mean_sqnr = if sqnr_values.is_empty() {
        f32::INFINITY
    } else {
        sqnr_values.iter().sum::<f32>() / (sqnr_values.len() as f32)
    };

    Ok(QuantizationSummary {
        source_bytes,
        output_bytes,
        compression_ratio: (source_bytes as f64) / (output_bytes.max(1) as f64),
        linear_dtype: opts.linear_dtype,
        embedding_dtype: opts.embedding_dtype,
        tensors_written: encoded_tensors.len(),
        worst_tensor_sqnr_db: worst_sqnr,
        mean_tensor_sqnr_db: mean_sqnr,
    })
}

/// Summary returned by [`quantize_auto_to_ncm`] for sensitivity-aware mixed-precision budget quantization.
#[derive(Debug, Clone)]
pub struct AutoQuantSummary {
    pub source_bytes: usize,
    pub output_bytes: usize,
    pub budget_bytes: usize,
    pub fits_budget: bool,
    pub compression_ratio: f64,
    pub avg_bits_per_param: f64,
    pub tensors_written: usize,
    pub worst_tensor_sqnr_db: f32,
    pub mean_tensor_sqnr_db: f32,
    pub plan: BudgetQuantPlan,
}

fn parse_layer_idx(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("layers.")?;
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

/// Sensitivity-weighted mixed-precision automatic quantizer targeting `budget_bytes` (Spec §12).
///
/// Scores tensor structural roles, layer depth, and max-to-RMS crest factor to assign
/// precision tiers. Norms and biases stay F32. Native Q4_0 blocks are calibrated on
/// their own weights, retaining the legacy encoding whenever no candidate reduces
/// reconstruction error. This is weight-only calibration, not activation calibration.
pub fn quantize_auto_to_ncm<P: AsRef<Path>, Q: AsRef<Path>>(
    src_path: P,
    dst_ncm: Q,
    budget_bytes: usize,
    allow_experimental_q2: bool,
) -> Result<AutoQuantSummary, ModelError> {
    let p = src_path.as_ref();
    let is_st = p.is_dir()
        || p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<f32>, bool)> = Vec::new();
    let (cfg, source_bytes) = if is_st {
        let bundle = SafeTensorsBundle::open(p)?;
        let cfg = bundle.config().clone();
        let source_bytes = bundle.total_bytes();
        let mapper = HfWeightMapper;
        let find_req = |role: WeightRole| -> Result<String, ModelError> {
            mapper
                .candidate_names(role)
                .into_iter()
                .find(|c| bundle.tensor(c).is_some())
                .ok_or_else(|| ModelError::InvalidWeight {
                    name: format!("{role:?}"),
                    reason: "missing required tensor in SafeTensors bundle".into(),
                })
        };
        let find_opt = |role: WeightRole| -> Option<String> {
            mapper
                .candidate_names(role)
                .into_iter()
                .find(|c| bundle.tensor(c).is_some())
        };
        let mut add =
            |canonical: String, src_name: &str, force_f32: bool| -> Result<(), ModelError> {
                let (sh, vals) = decode_st_to_f32(&bundle, src_name)?;
                raw_tensors.push((canonical, sh, vals, force_f32));
                Ok(())
            };
        add(
            "tok_emb.weight".into(),
            &find_req(WeightRole::TokenEmbedding)?,
            false,
        )?;
        for l in 0..cfg.n_layers {
            add(
                format!("layers.{l}.attn_norm.weight"),
                &find_req(WeightRole::LayerAttnNorm(l))?,
                true,
            )?;
            add(
                format!("layers.{l}.attn.wq.weight"),
                &find_req(WeightRole::LayerQWeight(l))?,
                false,
            )?;
            add(
                format!("layers.{l}.attn.wk.weight"),
                &find_req(WeightRole::LayerKWeight(l))?,
                false,
            )?;
            add(
                format!("layers.{l}.attn.wv.weight"),
                &find_req(WeightRole::LayerVWeight(l))?,
                false,
            )?;
            add(
                format!("layers.{l}.attn.wo.weight"),
                &find_req(WeightRole::LayerOWeight(l))?,
                false,
            )?;
            if let Some(n) = find_opt(WeightRole::LayerQBias(l)) {
                add(format!("layers.{l}.attn.wq.bias"), &n, true)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerKBias(l)) {
                add(format!("layers.{l}.attn.wk.bias"), &n, true)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerVBias(l)) {
                add(format!("layers.{l}.attn.wv.bias"), &n, true)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerQNorm(l)) {
                add(format!("layers.{l}.attn.q_norm.weight"), &n, true)?;
            }
            if let Some(n) = find_opt(WeightRole::LayerKNorm(l)) {
                add(format!("layers.{l}.attn.k_norm.weight"), &n, true)?;
            }
            add(
                format!("layers.{l}.ffn_norm.weight"),
                &find_req(WeightRole::LayerFfnNorm(l))?,
                true,
            )?;
            add(
                format!("layers.{l}.ffn.w_gate.weight"),
                &find_req(WeightRole::LayerGateWeight(l))?,
                false,
            )?;
            add(
                format!("layers.{l}.ffn.w_up.weight"),
                &find_req(WeightRole::LayerUpWeight(l))?,
                false,
            )?;
            add(
                format!("layers.{l}.ffn.w_down.weight"),
                &find_req(WeightRole::LayerDownWeight(l))?,
                false,
            )?;
        }
        add(
            "final_norm.weight".into(),
            &find_req(WeightRole::FinalNorm)?,
            true,
        )?;
        if !cfg.tie_embeddings
            && let Some(lm) = find_opt(WeightRole::LmHead)
        {
            add("lm_head.weight".into(), &lm, false)?;
        }
        (cfg, source_bytes)
    } else {
        let src = R5m1File::open(p, true)?;
        let cfg = src.config().clone();
        let source_bytes = src.file_bytes();
        for (idx, desc) in src.tensors().iter().enumerate() {
            let force_f32 = desc.name.ends_with("norm.weight") || desc.name.ends_with(".bias");
            let vals = if let Some(zc) = src.tensor_f32_zero_copy(idx) {
                zc.to_vec()
            } else {
                src.tensor_f32_owned(idx)?
            };
            raw_tensors.push((desc.name.clone(), desc.shape.clone(), vals, force_f32));
        }
        (cfg, source_bytes)
    };

    // Measure outlier crest factor (max_abs / rms) * structural sensitivity per tensor
    let specs: Vec<TensorSensitivitySpec> = raw_tensors
        .iter()
        .map(|(name, _, vals, force_f32)| {
            let base = default_tensor_sensitivity(name, parse_layer_idx(name), cfg.n_layers);
            let mut sum_sq = 0.0f64;
            let mut amax = 0.0f64;
            for &v in vals {
                let a = f64::from(v).abs();
                sum_sq += a * a;
                if a > amax {
                    amax = a;
                }
            }
            let rms = (sum_sq / (vals.len().max(1) as f64)).sqrt().max(1e-8);
            let crest = (amax / rms).clamp(1.0, 20.0);
            TensorSensitivitySpec {
                name: name.clone(),
                numel: vals.len(),
                sensitivity: base * (1.0 + 0.12 * crest),
                force_f32: *force_f32,
            }
        })
        .collect();

    // Real NCM1 directory and 64B inter-tensor padding, not a fixed guessed
    // margin. Packed kernels consume whole row blocks: a matrix with divisible
    // total numel but incomplete rows remains F16 instead of being corrupted.
    let payload_start = NcmWriter::payload_start_for_metadata(
        raw_tensors
            .iter()
            .map(|(name, shape, _, _)| (name.as_str(), shape.len())),
    )?;
    let block_eligible: Vec<bool> = raw_tensors
        .iter()
        .map(|(_, shape, _, _)| {
            shape
                .last()
                .is_some_and(|&row| row != 0 && row.is_multiple_of(nc_quant::QUANT_BLOCK_SIZE))
        })
        .collect();
    let plan = plan_mixed_quantization_for_aligned_budget(
        &specs,
        &block_eligible,
        budget_bytes,
        allow_experimental_q2,
        payload_start,
        NCM_PAYLOAD_ALIGN,
    )?;
    if !plan.fits_budget {
        return Err(ModelError::InvalidConfig(format!(
            "NCM file budget {budget_bytes} bytes is below minimum {} bytes for allowed precisions",
            plan.estimated_bytes
        )));
    }

    let mut encoded_tensors: Vec<(String, DType, Vec<usize>, Vec<u8>)> =
        Vec::with_capacity(raw_tensors.len());
    let mut sqnr_values: Vec<f32> = Vec::new();
    for ((name, shape, vals, _), (_, target_dt)) in raw_tensors.iter().zip(plan.assignments.iter())
    {
        require_packed_row_alignment(name, shape, *target_dt)?;
        // Keep explicit uniform Q4 conversion byte-compatible; AUTO calibrates
        // native Q4 blocks without changing the exact planned footprint.
        let (bytes, sqnr) = if *target_dt == DType::Q4_0 {
            let bytes = nc_quant::calibrated::quantize_q4_0_calibrated(vals)?;
            let recon = dequantize_q4_0(&bytes)?;
            let sqnr = evaluate_quant_error(vals, &recon).sqnr_db;
            (bytes, sqnr)
        } else {
            encode_f32_slice(vals, *target_dt)?
        };
        if sqnr.is_finite() {
            sqnr_values.push(sqnr);
        }
        encoded_tensors.push((name.clone(), *target_dt, shape.clone(), bytes));
    }

    let write_refs: Vec<NcmWriteTensor<'_>> = encoded_tensors
        .iter()
        .map(|(name, dtype, shape, data)| NcmWriteTensor {
            name: name.as_str(),
            dtype: *dtype,
            shape: shape.clone(),
            data: data.as_slice(),
        })
        .collect();
    let exact = NcmWriter::serialized_size(payload_start, write_refs.iter().map(|t| t.data.len()))?;
    if exact != plan.estimated_bytes || exact > budget_bytes {
        return Err(ModelError::InvalidConfig(format!(
            "encoded NCM length {exact} differs from planned {} bytes or exceeds {budget_bytes} bytes",
            plan.estimated_bytes
        )));
    }
    let output_bytes = NcmWriter::write_file_new(dst_ncm, &cfg, &write_refs)?;

    let worst_sqnr = sqnr_values.iter().copied().fold(f32::INFINITY, f32::min);
    let mean_sqnr = if sqnr_values.is_empty() {
        f32::INFINITY
    } else {
        sqnr_values.iter().sum::<f32>() / (sqnr_values.len() as f32)
    };

    Ok(AutoQuantSummary {
        source_bytes,
        output_bytes,
        budget_bytes,
        fits_budget: output_bytes <= budget_bytes,
        compression_ratio: (source_bytes as f64) / (output_bytes.max(1) as f64),
        avg_bits_per_param: plan.avg_bits_per_param,
        tensors_written: encoded_tensors.len(),
        worst_tensor_sqnr_db: worst_sqnr,
        mean_tensor_sqnr_db: mean_sqnr,
        plan,
    })
}
