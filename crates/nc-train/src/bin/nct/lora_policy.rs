//! Explicit opt-in local CPU LoRA-DPO mode; no automatic output reuse or model downloads.
use nc_formats::R5m1File;
use nc_nn::{CausalLanguageModel, load_lora_adapters, save_lora_adapters};
use nc_train::TrainError;
use nc_train::lora_policy::{
    LORA_DPO_MAX_CONTEXT, LORA_DPO_MAX_RESPONSE, LORA_DPO_MAX_ROWS, LORA_DPO25_MAX_CONTEXT,
    LORA_DPO25_MAX_ROWS, LoraDpo25Admission, LoraDpoAdmission, LoraDpoOptions, LoraDpoRow,
    train_lora_dpo, train_lora_dpo25, validate_lora_dpo_rows, validate_lora_dpo25_rows,
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_DATA: u64 = 32 * 1024;
const HELP: &str = "nct policy --mode dpo-lora --data FILE.tsv --steps N --init-weights FILE.bin (--lora-ram-budget-mib N | --lora-25m-ram-budget-mib N) --output-dir NEW [--seed N] [--lr RATE] [--beta B]\nExact 5M R5M1 (1..8 rows, combined context128, budget <=1024 MiB) or explicit exact 25M R5M1 (1..4 rows, context64, budget <=3072 MiB). FP32 CPU rank4 alpha8 wv/wo; one fixed pass, estimate with external resource guard required. Creates fresh NCLA adapter + separate merged R5M1; never updates original. No rollout/QLoRA/resume. TSV: prompt<TAB>preferred<TAB>rejected integer IDs.";

fn error(v: impl Into<String>) -> TrainError {
    TrainError::Config(v.into())
}

struct Args {
    data: PathBuf,
    weights: PathBuf,
    output: PathBuf,
    steps: usize,
    larger: bool,
    options: LoraDpoOptions,
}

fn parse(args: &[String]) -> Result<Args, TrainError> {
    if !args.len().is_multiple_of(2) {
        return Err(error(HELP));
    }
    let mut m = BTreeMap::new();
    for pair in args.as_chunks::<2>().0 {
        let (k, v) = (pair[0].as_str(), pair[1].as_str());
        if !matches!(
            k,
            "--mode"
                | "--data"
                | "--steps"
                | "--init-weights"
                | "--lora-ram-budget-mib"
                | "--lora-25m-ram-budget-mib"
                | "--output-dir"
                | "--seed"
                | "--lr"
                | "--beta"
        ) || v.is_empty()
            || v.starts_with("--")
            || m.insert(k, v).is_some()
        {
            return Err(error(format!(
                "unknown, missing or duplicate LoRA-DPO argument {k}"
            )));
        }
    }
    let get = |key| {
        m.get(key)
            .copied()
            .ok_or_else(|| error(format!("{key} required")))
    };
    if get("--mode")? != "dpo-lora" {
        return Err(error(HELP));
    }
    let path = |key| -> Result<PathBuf, TrainError> { Ok(PathBuf::from(get(key)?)) };
    let number = |key, default| m.get(key).copied().unwrap_or(default);
    let steps = get("--steps")?
        .parse::<usize>()
        .map_err(|_| error("invalid steps"))?;
    let larger = m.contains_key("--lora-25m-ram-budget-mib");
    if larger == m.contains_key("--lora-ram-budget-mib") {
        return Err(error(
            "select exactly one 5M or explicit 25M adapter RAM budget",
        ));
    }
    let cap = if larger {
        LORA_DPO25_MAX_ROWS
    } else {
        LORA_DPO_MAX_ROWS
    };
    if !(1..=cap).contains(&steps) {
        return Err(error("steps outside selected adapter geometry bound"));
    }
    let options = LoraDpoOptions {
        seed: number("--seed", "42")
            .parse()
            .map_err(|_| error("invalid seed"))?,
        lr: number("--lr", "0.00004")
            .parse()
            .map_err(|_| error("invalid lr"))?,
        beta: number("--beta", "0.1")
            .parse()
            .map_err(|_| error("invalid beta"))?,
        ram_budget_mib: get(if larger {
            "--lora-25m-ram-budget-mib"
        } else {
            "--lora-ram-budget-mib"
        })?
        .parse()
        .map_err(|_| error("invalid budget"))?,
    };
    let weights = path("--init-weights")?;
    if !weights
        .extension()
        .and_then(|v| v.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("bin"))
        || !fs::metadata(&weights)?.is_file()
        || fs::metadata(&weights)?.len() != if larger { 100_707_884 } else { 20_119_340 }
    {
        return Err(error(
            "LoRA-DPO requires local exact selected 5M/25M .bin R5M1 extent",
        ));
    }
    let output = path("--output-dir")?;
    match fs::symlink_metadata(&output) {
        Ok(_) => return Err(error("--output-dir must not exist")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    let parent = output
        .parent()
        .filter(|v| !v.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.is_dir() {
        return Err(error("output parent must exist"));
    }
    Ok(Args {
        data: path("--data")?,
        weights,
        output,
        steps,
        larger,
        options,
    })
}

fn ids(s: &str, cap: usize) -> Result<Vec<usize>, TrainError> {
    let v = s
        .split_whitespace()
        .take(cap + 1)
        .map(|t| t.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| error("invalid integer token ID"))?;
    if v.is_empty() || v.len() > cap {
        return Err(error("empty or overlong token column"));
    }
    Ok(v)
}

fn data(path: &Path, steps: usize) -> Result<Vec<LoraDpoRow>, TrainError> {
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(error("data must be a regular file"));
    }
    let mut text = String::new();
    file.take(MAX_DATA + 1).read_to_string(&mut text)?;
    if text.len() as u64 > MAX_DATA {
        return Err(error("LoRA-DPO TSV exceeds 32 KiB"));
    }
    let mut pending = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        if pending.len() == steps {
            return Err(error(
                "exactly one distinct row per requested update is required",
            ));
        }
        let cols: Vec<_> = line.split('\t').take(4).collect();
        if cols.len() != 3 {
            return Err(error(
                "LoRA-DPO requires exactly three tab-separated fields",
            ));
        }
        pending.push(LoraDpoRow {
            prompt: ids(cols[0], LORA_DPO_MAX_CONTEXT)?,
            preferred: ids(cols[1], LORA_DPO_MAX_RESPONSE)?,
            rejected: ids(cols[2], LORA_DPO_MAX_RESPONSE)?,
        });
    }
    if pending.len() != steps {
        return Err(error("row count must equal requested updates"));
    }
    Ok(pending)
}

pub(super) fn run(args: &[String]) -> Result<(), TrainError> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let a = parse(args)?;
    let rows = data(&a.data, a.steps)?;
    let (cfg, bytes, _) = R5m1File::inspect_header(&a.weights).map_err(|e| error(e.to_string()))?;
    let (required_bytes, context_cap) = if a.larger {
        let plan = LoraDpo25Admission::new(&cfg, a.options)?;
        validate_lora_dpo25_rows(&cfg, &rows)?;
        (plan.required_bytes(), LORA_DPO25_MAX_CONTEXT)
    } else {
        let plan = LoraDpoAdmission::new(&cfg, a.options)?;
        validate_lora_dpo_rows(&cfg, &rows)?;
        (plan.required_bytes(), LORA_DPO_MAX_CONTEXT)
    };
    println!(
        "lora_dpo_admission estimated_ram_bytes={} external_budget_mib={} context_cap={}",
        required_bytes, a.options.ram_budget_mib, context_cap
    );
    let begin = Instant::now();
    let mut original = CausalLanguageModel::from_r5m1(&a.weights, 0., a.options.seed)?;
    let out = if a.larger {
        train_lora_dpo25(&mut original, &rows, a.options)?
    } else {
        train_lora_dpo(&mut original, &rows, a.options)?
    };
    for (i, s) in out.steps.iter().enumerate() {
        println!(
            "LORA_DPO_STEP\t{}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{}\t{}",
            i + 1,
            s.loss,
            s.reference_preferred,
            s.reference_rejected,
            s.policy_preferred,
            s.policy_rejected,
            s.grad_norm,
            s.adapter_max_change,
            s.response_tokens,
            s.input_tokens
        );
    }
    // Reserve virgin directory only after successful native updates. A
    // partially failed artifact export is not reused or silently replaced.
    fs::create_dir(&a.output)?;
    let adapter = a.output.join("adapter.ncla");
    let adapter_bytes = save_lora_adapters(&adapter, &out.adapter_config, &out.adapter_state)?;
    let (r, alpha, reload) = load_lora_adapters(&adapter)?;
    if r != out.adapter_config.rank
        || alpha.to_bits() != out.adapter_config.alpha.to_bits()
        || reload != out.adapter_state
    {
        return Err(error("saved adapter readback mismatch"));
    }
    let merged = a.output.join("merged.bin");
    let merged_bytes = nc_checkpoint::export_r5m1(&merged, &out.config, &out.merged_state)?;
    if merged_bytes != bytes {
        return Err(error("merged R5M1 extent mismatch"));
    }
    let (actual, actual_bytes, _) =
        R5m1File::inspect_header(&merged).map_err(|e| error(e.to_string()))?;
    if actual != out.config || actual_bytes != merged_bytes {
        return Err(error("merged R5M1 header mismatch"));
    }
    println!(
        "LORA_DPO_FINAL\t{}\t{}\t{}\t{}\t{}\t{:.9}\t{:.9}\t{:.6}\t{:.6}\t{}\t{}\t{}",
        out.steps.len(),
        out.original_params,
        out.trainable_params,
        out.optimizer_moment_cells,
        out.changed_target_tensors,
        out.initial_score_max_abs,
        out.merged_logit_max_abs,
        out.training_seconds,
        begin.elapsed().as_secs_f64(),
        nc_memory::process_memory_info().peak_rss_bytes,
        adapter_bytes,
        merged_bytes
    );
    println!(
        "completed attempts={} updates={} adapter-only; saved {} and {}",
        a.steps,
        out.steps.len(),
        adapter.display(),
        merged.display()
    );
    Ok(())
}
