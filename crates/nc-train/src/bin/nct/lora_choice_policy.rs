//! Explicit local one-decision action-masked GRPO/RLVR adapter mode.
use nc_formats::R5m1File;
use nc_nn::{CausalLanguageModel, load_lora_adapters, save_lora_adapters};
use nc_train::{
    TrainError,
    lora_choice_policy::{
        ChoiceAdmission, ChoiceOptions, ChoiceRow, MAX_CHOICE_CANDIDATES, train_lora_choice,
        validate_choice_rows,
    },
    lora_policy::{LORA_DPO_MAX_CONTEXT, LORA_DPO_MAX_ROWS},
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_DATA: u64 = 32 * 1024;
const HELP: &str = "nct policy --mode grpo-lora-choice --data FILE.tsv --steps 1..8 --init-weights FILE.bin --lora-ram-budget-mib N --output-dir NEW --candidates 2..64 [--seed N] [--lr RATE]\nExact 5M R5M1, FP32 CPU rank4 alpha8 wv/wo; one conditional decision over two supplied legal token IDs, not unconstrained/EOS text rollouts. Exact verifier token supplied prior to sampling. Constant reward groups skip updates; no artifact when all skip. TSV: prompt<TAB>two action IDs<TAB>correct token ID; explicit named budget <=1024 MiB (estimate, resource guard required).";
fn error(v: impl Into<String>) -> TrainError {
    TrainError::Config(v.into())
}

struct Args {
    data: PathBuf,
    weights: PathBuf,
    output: PathBuf,
    steps: usize,
    opts: ChoiceOptions,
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
                | "--output-dir"
                | "--seed"
                | "--lr"
                | "--candidates"
        ) || v.is_empty()
            || v.starts_with("--")
            || m.insert(k, v).is_some()
        {
            return Err(error(format!(
                "unknown, missing or duplicate choice GRPO argument {k}"
            )));
        }
    }
    let get = |key| {
        m.get(key)
            .copied()
            .ok_or_else(|| error(format!("{key} required")))
    };
    if get("--mode")? != "grpo-lora-choice" {
        return Err(error(HELP));
    }
    let path = |key| -> Result<PathBuf, TrainError> { Ok(PathBuf::from(get(key)?)) };
    let number = |key, default| m.get(key).copied().unwrap_or(default);
    let steps = get("--steps")?
        .parse::<usize>()
        .map_err(|_| error("invalid steps"))?;
    if !(1..=LORA_DPO_MAX_ROWS).contains(&steps) {
        return Err(error("steps outside 1..8"));
    }
    let opts = ChoiceOptions {
        seed: number("--seed", "42")
            .parse()
            .map_err(|_| error("invalid seed"))?,
        lr: number("--lr", "0.00004")
            .parse()
            .map_err(|_| error("invalid lr"))?,
        ram_budget_mib: get("--lora-ram-budget-mib")?
            .parse()
            .map_err(|_| error("invalid budget"))?,
        candidates: get("--candidates")?
            .parse()
            .map_err(|_| error("invalid candidates"))?,
    };
    if !(2..=MAX_CHOICE_CANDIDATES).contains(&opts.candidates) {
        return Err(error("candidates outside 2..64"));
    }
    let weights = path("--init-weights")?;
    if !weights
        .extension()
        .and_then(|v| v.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("bin"))
        || !fs::metadata(&weights)?.is_file()
        || fs::metadata(&weights)?.len() != 20_119_340
    {
        return Err(error("choice GRPO requires local exact 5M .bin R5M1"));
    }
    let output = path("--output-dir")?;
    match fs::symlink_metadata(&output) {
        Ok(_) => return Err(error("--output-dir must not exist")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    if !output
        .parent()
        .filter(|v| !v.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .is_dir()
    {
        return Err(error("output parent must exist"));
    }
    Ok(Args {
        data: path("--data")?,
        weights,
        output,
        steps,
        opts,
    })
}
fn ids(s: &str, cap: usize) -> Result<Vec<usize>, TrainError> {
    let out = s
        .split_whitespace()
        .take(cap + 1)
        .map(|t| t.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| error("invalid integer token ID"))?;
    if out.is_empty() || out.len() > cap {
        return Err(error("empty or overlong token column"));
    }
    Ok(out)
}
fn data(path: &Path, steps: usize) -> Result<Vec<ChoiceRow>, TrainError> {
    let f = File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err(error("data must be a regular file"));
    }
    let mut text = String::new();
    f.take(MAX_DATA + 1).read_to_string(&mut text)?;
    if text.len() as u64 > MAX_DATA {
        return Err(error("choice GRPO TSV exceeds 32 KiB"));
    }
    let mut rows = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        if rows.len() == steps {
            return Err(error(
                "exactly one distinct row per requested group is required",
            ));
        }
        let c: Vec<_> = line.split('\t').take(4).collect();
        if c.len() != 3 {
            return Err(error(
                "choice GRPO requires exactly three tab-separated fields",
            ));
        }
        let actions = ids(c[1], 2)?
            .try_into()
            .map_err(|_| error("exactly two action IDs required"))?;
        rows.push(ChoiceRow {
            prompt: ids(c[0], LORA_DPO_MAX_CONTEXT - 1)?,
            actions,
            correct: ids(c[2], 1)?[0],
        });
    }
    if rows.len() != steps {
        return Err(error("row count must equal requested groups"));
    }
    Ok(rows)
}

pub(super) fn run(args: &[String]) -> Result<(), TrainError> {
    if args.iter().any(|v| v == "--help" || v == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let a = parse(args)?;
    let rows = data(&a.data, a.steps)?;
    let (cfg, bytes, _) = R5m1File::inspect_header(&a.weights).map_err(|e| error(e.to_string()))?;
    let admission = ChoiceAdmission::new(&cfg, a.opts)?;
    validate_choice_rows(&cfg, &rows)?;
    println!(
        "choice_grpo_admission estimated_ram_bytes={} external_budget_mib={} context_cap={} conditional_action_count=2",
        admission.required_bytes(),
        a.opts.ram_budget_mib,
        LORA_DPO_MAX_CONTEXT
    );
    let begin = Instant::now();
    let mut base = CausalLanguageModel::from_r5m1(&a.weights, 0., a.opts.seed)?;
    let out = train_lora_choice(&mut base, &rows, a.opts)?;
    for (i, g) in out.groups.iter().enumerate() {
        println!(
            "CHOICE_GRPO_GROUP\t{}\t{}\t{}\t{:?}\t{}\t{:?}\t{:?}\t{:?}\t{:?}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:?}\t{:.12}\t{:.12}\t{}",
            i + 1,
            g.seed,
            g.prompt_tokens,
            g.actions,
            g.correct,
            g.samples,
            g.rewards,
            g.reference_logp,
            g.policy_logp,
            g.reward_mean,
            g.reward_std,
            g.sampled_kl,
            g.loss,
            g.action_gradient,
            g.grad_norm,
            g.adapter_max_change,
            g.applied
        );
    }
    let Some(artifact) = out.artifact else {
        println!(
            "CHOICE_GRPO_NO_UPDATE\t{}\t{}\t{}\t{}\t{:.12}\t{:.6}",
            out.groups.len(),
            out.applied_updates,
            out.original_params,
            out.trainable_params,
            out.initial_score_max_abs,
            out.training_seconds
        );
        println!(
            "completed groups={} updates=0; no checkpoint written (constant verifier reward in every group)",
            out.groups.len()
        );
        return Ok(());
    };
    fs::create_dir(&a.output)?;
    let adapter = a.output.join("adapter.ncla");
    let adapter_bytes =
        save_lora_adapters(&adapter, &artifact.adapter_config, &artifact.adapter_state)?;
    let (r, alpha, reload) = load_lora_adapters(&adapter)?;
    if r != artifact.adapter_config.rank
        || alpha.to_bits() != artifact.adapter_config.alpha.to_bits()
        || reload != artifact.adapter_state
    {
        return Err(error("saved adapter readback mismatch"));
    }
    let merged = a.output.join("merged.bin");
    let merged_bytes = nc_checkpoint::export_r5m1(&merged, &out.config, &artifact.merged_state)?;
    let (actual, actual_bytes, _) =
        R5m1File::inspect_header(&merged).map_err(|e| error(e.to_string()))?;
    if merged_bytes != bytes || actual_bytes != merged_bytes || actual != out.config {
        return Err(error("merged R5M1 header/extent mismatch"));
    }
    println!(
        "CHOICE_GRPO_FINAL\t{}\t{}\t{}\t{}\t{}\t{}\t{:.9}\t{:.9}\t{:.6}\t{:.6}\t{}\t{}\t{}",
        out.groups.len(),
        out.applied_updates,
        out.original_params,
        out.trainable_params,
        out.optimizer_moment_cells,
        artifact.changed_target_tensors,
        out.initial_score_max_abs,
        artifact.merged_logit_max_abs,
        out.training_seconds,
        begin.elapsed().as_secs_f64(),
        nc_memory::process_memory_info().peak_rss_bytes,
        adapter_bytes,
        merged_bytes
    );
    println!(
        "completed groups={} updates={} adapter-only; saved {} and {}",
        out.groups.len(),
        out.applied_updates,
        adapter.display(),
        merged.display()
    );
    Ok(())
}
