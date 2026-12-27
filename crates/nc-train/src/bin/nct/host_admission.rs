//! One-shot admission for nct binary CPT. Estimate the workload before reading
//! weights, checkpoint payloads or data. Inputs must stay unchanged, as for the
//! mmap loader. This is a conservative planning estimate, not an OS RSS limit.
use super::{
    ModelConfig, Path, Precision, TrainBackend, TrainError, TrainingCheckpoint, TrainingConfig,
    parse_preset,
};
use nc_data::TokenBatch;
use std::io::Read;

const RESERVE: u128 = 256 << 20;
const SCOPE: &str = "RAM budget admission requires explicit CPU FP32 AdamW binary CPT (tiny/5m/25m/100m preset or R5M1, or NCK1 resume)";

fn unsupported() -> TrainError {
    TrainError::Config(SCOPE.into())
}

fn source_charge(
    path: &Path,
    cfg: &TrainingConfig,
    seq: usize,
    validation: bool,
) -> Result<u128, TrainError> {
    let metadata = path.metadata()?;
    let size = metadata.len();
    if !metadata.is_file()
        || !size.is_multiple_of(2)
        || size < 2
        || (cfg.exact_resume && size > nc_data::EXACT_BINARY_MAX_BYTES)
    {
        return Err(TrainError::Config(
            "RAM budget requires regular uint16 CPT data within the selected loader limits".into(),
        ));
    }
    let chunks = (size / 2 - 1) / seq as u64;
    let full = chunks / cfg.micro_batch_size as u64;
    if full == 0 {
        return Err(TrainError::Config(
            "RAM budget requires at least one full CPT microbatch".into(),
        ));
    }
    // Shuffled chunk indices, retained token payloads and batch descriptors.
    // Exact validation can additionally recollate a batch to verify the binding.
    let retained = if validation {
        if cfg.eval_max_batches == 0 {
            full
        } else {
            full.min(cfg.eval_max_batches as u64)
        }
    } else {
        full.min(cfg.grad_accum_steps as u64)
    };
    let copies = u128::from(retained) + u128::from(validation && cfg.exact_resume);
    let per_batch =
        8 * cfg.micro_batch_size as u128 * seq as u128 + size_of::<TokenBatch>() as u128;
    Ok(u128::from(size) + u128::from(chunks) * size_of::<usize>() as u128 + copies * per_batch)
}

fn model_header(
    cfg: &TrainingConfig,
    resume: Option<&Path>,
) -> Result<(ModelConfig, u64), TrainError> {
    if let Some(path) = resume {
        return Ok(TrainingCheckpoint::inspect_header(path)?);
    }
    let Some(path) = cfg.init_weights_path.as_deref() else {
        return Ok((cfg.model_config.clone(), 0));
    };
    if !path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
    {
        return Err(unsupported());
    }
    // R5M1 inspection constructs a tensor descriptor per layer. Bound that
    // table before asking the canonical reader to validate the full header.
    let mut prefix = [0; 20];
    let mut f = std::fs::File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err(unsupported());
    }
    f.read_exact(&mut prefix)?;
    if u32::from_le_bytes(prefix[16..20].try_into().unwrap()) > 16 {
        return Err(unsupported());
    }
    let (model, bytes, _) = nc_formats::R5m1File::inspect_header(path)
        .map_err(|e| TrainError::Config(e.to_string()))?;
    Ok((model, bytes as u64))
}

/// Consume the CLI budget only after successful admission. Direct trainer
/// constructors have no control over already-loaded inputs and refuse budgets.
pub(super) fn admit(
    cfg: &mut TrainingConfig,
    resume: Option<&Path>,
) -> Result<Option<ModelConfig>, TrainError> {
    let Some(budget) = cfg.ram_budget_bytes else {
        return Ok(None);
    };
    let train = cfg.train_data_path.as_deref().ok_or_else(unsupported)?;
    if cfg.backend != TrainBackend::Cpu
        || cfg.precision != Precision::Fp32
        || cfg.optimizer_8bit
        || cfg.is_sft
        || train
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
    {
        return Err(unsupported());
    }
    if u128::from(budget) < RESERVE {
        return Err(TrainError::Config(format!(
            "RAM budget {budget} bytes is below the fixed {RESERVE}-byte reserve before model or data load"
        )));
    }
    let (model, input_bytes) = model_header(cfg, resume)?;
    if ![
        parse_preset("tiny")?,
        parse_preset("5m")?,
        parse_preset("25m")?,
        parse_preset("100m")?,
    ]
    .contains(&model)
    {
        return Err(unsupported());
    }
    let seq = cfg.seq_len.min(model.max_seq_len);
    if seq == 0 || cfg.micro_batch_size == 0 || cfg.grad_accum_steps == 0 {
        return Err(TrainError::Config(
            "RAM budget requires positive sequence, batch and accumulation sizes".into(),
        ));
    }
    let mut data = source_charge(train, cfg, seq, false)?;
    if let Some(val) = cfg.val_data_path.as_deref() {
        data += source_charge(val, cfg, seq, true)?;
    }
    // Fixed preset dimensions and u64 file lengths bound the u128 arithmetic.
    // Include dense CPU attention even when CUDA checkpoint flags are set.
    let tokens = cfg.micro_batch_size as u128 * seq as u128;
    let weights = 4 * model.param_count().ok_or_else(unsupported)? as u128;
    // RopeCache is shared once across the model, not allocated per layer.
    let activations = 4
        * (model.n_layers as u128
            * (64 * tokens * (model.d_model + model.d_ff) as u128
                + 4 * tokens * model.n_heads as u128 * seq as u128)
            + 4 * (model.max_seq_len * model.head_dim()) as u128
            + 16 * tokens * model.vocab_size as u128);
    // 16 FP32 weight payloads cover parameters, gradients, AdamW moments,
    // taped copies and checkpoint snapshot/serialization growth. Separately
    // charge the source file plus decoding and loader copies on resume.
    let required = RESERVE + 16 * weights + 3 * u128::from(input_bytes) + activations + data;
    if required > u128::from(budget) || required > isize::MAX as u128 {
        return Err(TrainError::Config(format!(
            "RAM budget admission refused before model/data load: estimated {required} bytes, budget {budget} bytes"
        )));
    }
    println!(
        "CPU CPT RAM admission: estimated_ram_bytes={required} budget_bytes={budget} fp32_weights_bytes={weights} data_bytes={data} activation_reserve_bytes={activations} input_file_bytes={input_bytes} (estimate only, no OS RSS limit)"
    );
    cfg.ram_budget_bytes = None;
    Ok(Some(model))
}

pub(super) fn verify(
    admitted: Option<ModelConfig>,
    actual: &ModelConfig,
) -> Result<(), TrainError> {
    if admitted.is_some_and(|m| m != *actual) {
        return Err(TrainError::Config(
            "model changed after RAM budget admission".into(),
        ));
    }
    Ok(())
}
