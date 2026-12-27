//! Explicit bounded CPU reference policy training on local pre-tokenized data.
#[path = "lora_choice_policy.rs"]
mod lora_choice_policy;
#[path = "lora_policy.rs"]
mod lora_policy;
use super::{load_model_for_cfg, parse_preset};
use ns_amp::Precision;
use ns_core::{ModelArchitecture, ModelConfig};
use ns_loss::grpo::GrpoConfig;
use ns_nn::{CausalLanguageModel, Module};
use ns_train::policy_trainer::{
    DPO25_CONTEXT, DPO25_MAX_BUDGET_MIB, Dpo25Admission, MAX_CONTEXT, MAX_GROUP, MAX_POLICY_PARAMS,
    MAX_RESPONSE, MAX_SCORE_CELLS, MAX_WORK_CELLS, RolloutConfig,
};
use ns_train::{CpuTransformerTrainer, TrainBackend, TrainError, TrainingConfig};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_DATA_BYTES: u64 = 256 * 1024;
const MAX_ROWS: usize = 128;
const MAX_STEPS: u64 = 32;
const MAX_INIT_BYTES: u64 = 512 * 1024 * 1024;
const HELP: &str = "nst policy --mode grpo|dpo|rejection-dpo|rejection-sft|dpo-lora|grpo-lora-choice --data <local.tsv> --steps <1..32> \
(--preset micro|tiny|5m | --init-weights <.bin/.nsm/.nsk>) \
[--seed N] [--lr RATE] [--output-dir <new-directory>]\n\
CPU FP32 reference. No files written unless a fresh output directory is explicitly requested.\n\
DPO TSV: prompt<TAB>preferred<TAB>rejected; [--beta B]. Optional --dpo-ram-budget-mib N admits only RustAI-25M R5M1, up to 8 steps, 64 combined context; reserve this RAM with the external resource guard.\n\
GRPO TSV: prompt<TAB>exact-answer-without-EOS; --eos ID [--candidates N] [--max-new N] [--kl-beta B] [--monitor-kl true|false]. Monitor KL against the initial policy without adding a penalty; positive kl-beta always measures KL.\n\
Rejection-DPO uses GRPO's exact-answer TSV, EOS and rollout limits plus [--beta B]. Requires complete correct and complete incorrect real sampled completions; missing pair means skip, no fabricated labels.\n\
Rejection-SFT uses the same exact-answer TSV, EOS and rollout limits. Only complete verified sampled responses train the model; no negative or frozen reference needed.\n\
LoRA-DPO uses fixed-label DPO TSV, exact local RustAI-5M .bin (1..8 rows, --lora-ram-budget-mib N) or explicit RustAI-25M .bin (1..4 rows, --lora-25m-ram-budget-mib N), --output-dir NEW; see policy --mode dpo-lora --help.\n\
Choice GRPO uses a two-action conditional policy with exact externally verified token labels, one-step rollouts, rank4 LoRA; see policy --mode grpo-lora-choice --help.\n\
Each field is whitespace-separated integer token IDs (same tokenizer). Blank lines ignored.\n\
Fixed-label DPO caches detached initial-policy scores before any update. Rollout references use an independent model. Input model is never overwritten.";

fn error(m: impl Into<String>) -> TrainError {
    TrainError::Config(m.into())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Grpo,
    Dpo,
    RejectionDpo,
    RejectionSft,
}
impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Grpo => "grpo",
            Self::Dpo => "dpo",
            Self::RejectionDpo => "rejection-dpo",
            Self::RejectionSft => "rejection-sft",
        }
    }
    fn rollout(self) -> bool {
        self != Self::Dpo
    }
}

struct Args {
    mode: Mode,
    data: PathBuf,
    steps: u64,
    preset: Option<String>,
    init: Option<PathBuf>,
    output: Option<PathBuf>,
    seed: u64,
    lr: f64,
    beta: f32,
    kl_beta: f32,
    monitor_kl: bool,
    dpo_ram_budget_mib: Option<u64>,
    rollout: RolloutConfig,
}

fn parse_num<T: std::str::FromStr>(
    map: &BTreeMap<&str, &str>,
    k: &str,
    fallback: Option<T>,
) -> Result<T, TrainError> {
    match map.get(k) {
        Some(s) => s
            .parse()
            .map_err(|_| error(format!("invalid value for {k}"))),
        None => fallback.ok_or_else(|| error(format!("{k} required"))),
    }
}
fn parse(args: &[String]) -> Result<Args, TrainError> {
    if !args.len().is_multiple_of(2) {
        return Err(error(HELP));
    }
    let mut m = BTreeMap::new();
    for pair in args.as_chunks::<2>().0 {
        let k = pair[0].as_str();
        let v = pair[1].as_str();
        if !matches!(
            k,
            "--mode"
                | "--data"
                | "--steps"
                | "--preset"
                | "--init-weights"
                | "--output-dir"
                | "--seed"
                | "--lr"
                | "--beta"
                | "--kl-beta"
                | "--monitor-kl"
                | "--dpo-ram-budget-mib"
                | "--eos"
                | "--candidates"
                | "--max-new"
        ) {
            return Err(error(format!("unknown policy argument {k}")));
        }
        if v.is_empty() || v.starts_with("--") || m.insert(k, v).is_some() {
            return Err(error(format!("missing or duplicated value for {k}")));
        }
    }
    let mode = match m.get("--mode") {
        Some(&"grpo") => Mode::Grpo,
        Some(&"dpo") => Mode::Dpo,
        Some(&"rejection-dpo") => Mode::RejectionDpo,
        Some(&"rejection-sft") => Mode::RejectionSft,
        _ => {
            return Err(error(
                "--mode grpo|dpo|rejection-dpo|rejection-sft required",
            ));
        }
    };
    let get_path = |k| m.get(k).map(|p| PathBuf::from(*p));
    let data = get_path("--data").ok_or_else(|| error("--data required"))?;
    let steps = parse_num(&m, "--steps", None)?;
    if !(1..=MAX_STEPS).contains(&steps) {
        return Err(error("steps outside 1..=32"));
    }
    let preset = m.get("--preset").map(|v| (*v).to_owned());
    let init = get_path("--init-weights");
    if preset.is_some() == init.is_some() {
        return Err(error("select exactly one --preset or --init-weights"));
    }
    if let Some(p) = &preset
        && !matches!(p.as_str(), "micro" | "tiny" | "5m")
    {
        return Err(error("policy preset must be micro, tiny or 5m"));
    }
    if let Some(p) = &init {
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "bin" | "nsm" | "nsk") {
            return Err(error("unsupported initial weights extension"));
        }
        let md = fs::metadata(p)?;
        if !md.is_file() || md.len() > MAX_INIT_BYTES {
            return Err(error(
                "initial weights exceed CPU reference input file bound",
            ));
        }
    }
    let dpo_ram_budget_mib = m
        .get("--dpo-ram-budget-mib")
        .map(|_| parse_num::<u64>(&m, "--dpo-ram-budget-mib", None))
        .transpose()?;
    if let Some(budget) = dpo_ram_budget_mib
        && (mode != Mode::Dpo
            || steps > 8
            || !(1..=DPO25_MAX_BUDGET_MIB).contains(&budget)
            || !init
                .as_ref()
                .and_then(|p| p.extension())
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bin")))
    {
        return Err(error(
            "DPO25 requires fixed-label DPO, local .bin weights, at most eight steps and budget 1..=4096 MiB",
        ));
    }
    let output = get_path("--output-dir");
    if let Some(p) = &output {
        match fs::symlink_metadata(p) {
            Ok(_) => return Err(error("--output-dir must not exist")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        let parent = p
            .parent()
            .filter(|v| !v.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if !parent.is_dir() {
            return Err(error("--output-dir parent must already exist"));
        }
    }
    let seed = parse_num(&m, "--seed", Some(42u64))?;
    let lr = parse_num(&m, "--lr", Some(4e-5f64))?;
    if !lr.is_finite() || !(0. < lr && lr <= 0.1) {
        return Err(error("lr must be finite in (0,0.1]"));
    }
    let beta = parse_num(&m, "--beta", Some(0.1f32))?;
    let kl_beta = parse_num(&m, "--kl-beta", Some(0.0f32))?;
    let monitor_kl = parse_num(&m, "--monitor-kl", Some(false))?;
    if mode != Mode::Grpo && m.contains_key("--monitor-kl") {
        return Err(error("--monitor-kl is GRPO-only"));
    }
    if !beta.is_finite()
        || !(0. < beta && beta <= 10.)
        || !kl_beta.is_finite()
        || !(0.0..=10.).contains(&kl_beta)
    {
        return Err(error("beta must be in (0,10], kl-beta in [0,10]"));
    }
    if mode == Mode::Dpo
        && ["--eos", "--candidates", "--max-new", "--kl-beta"]
            .iter()
            .any(|k| m.contains_key(k))
    {
        return Err(error("GRPO-only options used with DPO"));
    }
    if mode == Mode::Grpo && m.contains_key("--beta") {
        return Err(error("--beta is DPO-only; use --kl-beta for GRPO"));
    }
    if mode == Mode::RejectionDpo && m.contains_key("--kl-beta") {
        return Err(error("--kl-beta is GRPO-only"));
    }
    if mode == Mode::RejectionSft && (m.contains_key("--beta") || m.contains_key("--kl-beta")) {
        return Err(error("rejection-SFT has no DPO or KL coefficient"));
    }
    let candidates = parse_num(&m, "--candidates", Some(8usize))?;
    let max_new_tokens = parse_num(&m, "--max-new", Some(8usize))?;
    if !(2..=MAX_GROUP).contains(&candidates) || !(2..=MAX_RESPONSE).contains(&max_new_tokens) {
        return Err(error("invalid rollout group or token bound"));
    }
    let eos = parse_num(
        &m,
        "--eos",
        if mode == Mode::Dpo {
            Some(0usize)
        } else {
            None
        },
    )?;
    Ok(Args {
        mode,
        data,
        steps,
        preset,
        init,
        output,
        seed,
        lr,
        beta,
        kl_beta,
        monitor_kl,
        dpo_ram_budget_mib,
        rollout: RolloutConfig {
            candidates,
            max_new_tokens,
            eos,
            seed,
        },
    })
}

struct Row {
    prompt: Vec<usize>,
    preferred: Vec<usize>,
    rejected: Vec<usize>,
}

fn ids(field: &str, bound: usize, line: usize) -> Result<Vec<usize>, TrainError> {
    let v: Vec<_> = field
        .split_whitespace()
        .take(bound + 1)
        .map(|x| x.parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| error(format!("line {line}: invalid integer token ID")))?;
    if v.is_empty() || v.len() > bound {
        return Err(error(format!("line {line}: empty or overlong token field")));
    }
    Ok(v)
}

fn read_data(a: &Args) -> Result<Vec<Row>, TrainError> {
    let file = File::open(&a.data)?;
    if !file.metadata()?.is_file() {
        return Err(error("policy data must be a regular file"));
    }
    let mut text = String::new();
    file.take(MAX_DATA_BYTES + 1).read_to_string(&mut text)?;
    if text.len() as u64 > MAX_DATA_BYTES {
        return Err(error("policy dataset exceeds byte limit"));
    }
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        if rows.len() == MAX_ROWS {
            return Err(error("policy dataset exceeds 128 rows"));
        }
        let cols: Vec<_> = line.split('\t').take(4).collect();
        let required = if a.mode.rollout() { 2 } else { 3 };
        if cols.len() != required {
            return Err(error(format!(
                "line {}: expected {required} tab-separated fields",
                i + 1
            )));
        }
        let prompt = ids(cols[0], MAX_CONTEXT, i + 1)?;
        let preferred = ids(cols[1], MAX_RESPONSE, i + 1)?;
        let rejected = if a.mode == Mode::Dpo {
            ids(cols[2], MAX_RESPONSE, i + 1)?
        } else {
            Vec::new()
        };
        if a.mode.rollout() {
            if preferred.len() >= a.rollout.max_new_tokens || preferred.contains(&a.rollout.eos) {
                return Err(error(format!(
                    "line {}: verified answer must exclude EOS and leave one EOS slot",
                    i + 1
                )));
            }
        } else if preferred == rejected {
            return Err(error(format!("line {}: identical DPO alternatives", i + 1)));
        }
        rows.push(Row {
            prompt,
            preferred,
            rejected,
        });
    }
    if rows.is_empty() {
        return Err(error("empty policy dataset"));
    }
    Ok(rows)
}

fn check_model_data(a: &Args, cfg: &ModelConfig, rows: &[Row]) -> Result<(), TrainError> {
    cfg.validate()
        .map_err(|e| error(format!("invalid model configuration: {e}")))?;
    let context_cap = if let Some(budget) = a.dpo_ram_budget_mib {
        Dpo25Admission::new(cfg, budget)?;
        DPO25_CONTEXT
    } else {
        MAX_CONTEXT
    };
    if cfg.vocab_size < 2
        || cfg.max_seq_len > 8192
        || (a.dpo_ram_budget_mib.is_none()
            && cfg.param_count().is_none_or(|n| n > MAX_POLICY_PARAMS))
    {
        return Err(error("model exceeds CPU policy parameter bound"));
    }
    if a.mode.rollout() && a.rollout.eos >= cfg.vocab_size {
        return Err(error("EOS outside vocabulary"));
    }
    for (i, row) in rows.iter().enumerate() {
        if row
            .prompt
            .iter()
            .chain(&row.preferred)
            .chain(&row.rejected)
            .any(|&v| v >= cfg.vocab_size)
        {
            return Err(error(format!("line {}: token outside vocabulary", i + 1)));
        }
        let cells = |n: usize| -> Result<usize, TrainError> {
            let context = row
                .prompt
                .len()
                .checked_add(n)
                .filter(|&v| v <= context_cap && v <= cfg.max_seq_len)
                .ok_or_else(|| error("context bound exceeded"))?;
            (context - 1)
                .checked_mul(cfg.vocab_size)
                .filter(|&v| v <= MAX_SCORE_CELLS)
                .ok_or_else(|| error("score tensor bound exceeded"))
        };
        let work = if a.mode.rollout() {
            let c = cells(a.rollout.max_new_tokens)?;
            let n = a.rollout.candidates;
            let reference_scored = a.monitor_kl || a.kl_beta > 0. || a.mode == Mode::RejectionDpo;
            let sample =
                c.checked_mul(n * a.rollout.max_new_tokens + if reference_scored { n } else { 0 });
            let update = c.checked_mul(if a.mode == Mode::RejectionDpo {
                4
            } else {
                n * 2
            });
            sample.zip(update).map(|(x, y)| x.max(y))
        } else {
            (cells(row.preferred.len())? + cells(row.rejected.len())?).checked_mul(2)
        };
        if work.is_none_or(|n| n > MAX_WORK_CELLS) {
            return Err(error(format!("line {}: score-work budget exceeded", i + 1)));
        }
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<(), TrainError> {
    if args
        .as_chunks::<2>()
        .0
        .iter()
        .any(|p| p[0] == "--mode" && p[1] == "grpo-lora-choice")
    {
        return lora_choice_policy::run(args);
    }
    if args
        .as_chunks::<2>()
        .0
        .iter()
        .any(|p| p[0] == "--mode" && p[1] == "dpo-lora")
    {
        return lora_policy::run(args);
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let a = parse(args)?;
    let rows = read_data(&a)?;
    let mut cfg = TrainingConfig {
        backend: TrainBackend::Cpu,
        precision: Precision::Fp32,
        seed: a.seed,
        max_lr: a.lr,
        min_lr: a.lr,
        lr_schedule: "constant".into(),
        warmup_steps: 0,
        micro_batch_size: 1,
        grad_accum_steps: 1,
        pad_multiple: 1,
        dropout: 0.,
        weight_decay: 0.,
        init_weights_path: a.init.clone(),
        max_steps: Some(a.steps),
        ..TrainingConfig::default()
    };
    if let Some(p) = &a.preset {
        cfg.model_config = if p == "micro" {
            ModelConfig {
                architecture: ModelArchitecture::RustAi,
                vocab_size: 8,
                d_model: 8,
                n_layers: 1,
                n_heads: 2,
                n_kv_heads: 1,
                d_ff: 16,
                max_seq_len: 12,
                ..ModelConfig::default()
            }
        } else {
            parse_preset(p)?
        };
        check_model_data(&a, &cfg.model_config, &rows)?;
    }
    // Validate the actual local model header/config against policy bounds
    // before allocating a trainable transformer. NSK1 needs its bounded
    // checkpoint load to verify the CRC and recover the model config.
    let model = if let Some(path) = &cfg.init_weights_path {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "bin" => {
                let (header, _, _) =
                    ns_formats::R5m1File::inspect_header(path).map_err(|e| error(e.to_string()))?;
                check_model_data(&a, &header, &rows)?;
                load_model_for_cfg(&cfg)?
            }
            "nsm" => {
                let input =
                    ns_formats::NsmFile::open(path, true).map_err(|e| error(e.to_string()))?;
                check_model_data(&a, input.config(), &rows)?;
                drop(input);
                load_model_for_cfg(&cfg)?
            }
            "nsk" => {
                let ck = ns_checkpoint::TrainingCheckpoint::load(path)?;
                check_model_data(&a, &ck.config, &rows)?;
                let model = CausalLanguageModel::new(ck.config, cfg.dropout, cfg.seed)?;
                model.load_state_dict(&ck.model_state)?;
                model
            }
            _ => return Err(error("unsupported model format")),
        }
    } else {
        load_model_for_cfg(&cfg)?
    };
    cfg.model_config = model.config.clone();
    cfg.seq_len = cfg.model_config.max_seq_len.min(MAX_CONTEXT);
    check_model_data(&a, &cfg.model_config, &rows)?;
    cfg.validate()?;
    let admission = a
        .dpo_ram_budget_mib
        .map(|mib| Dpo25Admission::new(&model.config, mib))
        .transpose()?;
    if let Some(plan) = admission {
        println!(
            "dpo25 estimated_ram_bytes={} fp32_weights_bytes={} activation_reserve_bytes={} external_budget_mib={} context_cap={DPO25_CONTEXT}",
            plan.required_bytes(),
            plan.weight_bytes(),
            plan.activation_reserve_bytes(),
            a.dpo_ram_budget_mib.unwrap_or_default()
        );
    }
    let mut reference = if a.mode == Mode::RejectionDpo || a.monitor_kl || a.kl_beta > 0. {
        let r = CausalLanguageModel::new(cfg.model_config.clone(), 0., cfg.seed)?;
        r.load_state_dict(&model.state_dict())?;
        Some(r)
    } else {
        None
    };
    let mut trainer = CpuTransformerTrainer::new(model, cfg, a.steps)?;
    let mut dpo_pairs = Vec::new();
    if a.mode == Mode::Dpo {
        for row in rows.iter().take(a.steps as usize) {
            dpo_pairs.push(trainer.prepare_initial_dpo_pair(
                &row.prompt,
                &row.preferred,
                &row.rejected,
                admission,
            )?);
        }
    }
    println!(
        "policy mode={} backend=cpu rows={} steps={} parameters={}",
        a.mode.label(),
        rows.len(),
        a.steps,
        trainer.param_count()
    );
    let mut missing_pairs = 0u64;
    let mut empty_sft_groups = 0u64;
    for i in 0..a.steps {
        let idx = i as usize % rows.len();
        let (step, reward) = match a.mode {
            Mode::Dpo => (
                trainer.dpo_step(std::slice::from_ref(&dpo_pairs[idx]), a.beta)?,
                None,
            ),
            Mode::Grpo => {
                let row = &rows[idx];
                let group = trainer.rollout_exact(
                    &row.prompt,
                    &row.preferred,
                    RolloutConfig {
                        seed: a.seed.wrapping_add(i),
                        ..a.rollout
                    },
                    reference.as_mut(),
                )?;
                let (step, diag) = trainer.grpo_step_with_diagnostics(
                    &group,
                    GrpoConfig {
                        kl_beta: a.kl_beta,
                        ..GrpoConfig::default()
                    },
                )?;
                let rows = group.rollouts();
                println!(
                    "grpo_group={} candidates={} ended={} verified={} reward_std={:.8} clipped_tokens={} sampled_kl={}",
                    i + 1,
                    rows.len(),
                    rows.iter().filter(|r| r.ended()).count(),
                    rows.iter().filter(|r| r.reward() == 1.).count(),
                    diag.reward_std,
                    diag.clipped_tokens,
                    diag.sampled_kl
                        .map_or_else(|| "not_measured".into(), |v| format!("{v:.8e}")),
                );
                (step, Some(diag.reward_mean as f32))
            }
            Mode::RejectionDpo => {
                let row = &rows[idx];
                let r = reference
                    .as_mut()
                    .ok_or_else(|| error("missing frozen reference"))?;
                let sampled = trainer.rejection_preference_exact(
                    r,
                    &row.prompt,
                    &row.preferred,
                    RolloutConfig {
                        seed: a.seed.wrapping_add(i),
                        ..a.rollout
                    },
                )?;
                let reward = sampled.group().mean_reward();
                println!(
                    "rollout_group={} candidates={} preferred_index={:?} rejected_index={:?} pair_found={} mean_reward={:.6}",
                    i + 1,
                    sampled.group().rollouts().len(),
                    sampled.preferred_index(),
                    sampled.rejected_index(),
                    sampled.pair().is_some(),
                    reward
                );
                let Some(pair) = sampled.pair() else {
                    missing_pairs += 1;
                    continue;
                };
                (
                    trainer.dpo_step(std::slice::from_ref(pair), a.beta)?,
                    Some(reward),
                )
            }
            Mode::RejectionSft => {
                let row = &rows[idx];
                let group = trainer.rollout_exact(
                    &row.prompt,
                    &row.preferred,
                    RolloutConfig {
                        seed: a.seed.wrapping_add(i),
                        ..a.rollout
                    },
                    None,
                )?;
                let accepted = group
                    .rollouts()
                    .iter()
                    .filter(|r| r.ended() && r.reward() == 1.)
                    .count();
                println!(
                    "rollout_group={} candidates={} accepted={accepted} mean_reward={:.6}",
                    i + 1,
                    group.rollouts().len(),
                    group.mean_reward()
                );
                let Some(step) = trainer.rejection_sft_step(&group)? else {
                    empty_sft_groups += 1;
                    continue;
                };
                (step, Some(group.mean_reward()))
            }
        };
        println!(
            "attempt={} loss={:.8} grad_norm={:.8} applied={} overflow={} scored_tokens={} mean_reward={}",
            i + 1,
            step.loss,
            step.grad_norm,
            step.applied,
            step.skipped_overflow,
            step.scored_tokens,
            reward.map_or("-".to_owned(), |v| format!("{v:.6}"))
        );
    }
    if a.mode == Mode::RejectionDpo {
        println!(
            "completed rollout_groups={} missing_pairs={} optimizer_attempts={} updates={}",
            a.steps, missing_pairs, trainer.progress.attempted_steps, trainer.progress.global_step
        );
        if missing_pairs == a.steps {
            println!("no checkpoint written: no complete verified preference pair");
            return Ok(());
        }
    } else if a.mode == Mode::RejectionSft {
        println!(
            "completed rollout_groups={} no_accepted={} optimizer_attempts={} updates={}",
            a.steps,
            empty_sft_groups,
            trainer.progress.attempted_steps,
            trainer.progress.global_step
        );
        if empty_sft_groups == a.steps {
            println!("no checkpoint written: no complete verified response");
            return Ok(());
        }
    } else {
        println!(
            "completed attempts={} updates={}",
            trainer.progress.attempted_steps, trainer.progress.global_step
        );
    }
    if let Some(dir) = &a.output {
        // create_dir fails if the path already exists, including a race after
        // preflight. Existing checkpoint directories are never reused.
        fs::create_dir(dir)?;
        let dest = dir.join("policy.nsk");
        trainer.snapshot_checkpoint().save_atomic(&dest)?;
        println!("saved {}", dest.display());
    } else {
        println!("no checkpoint written (pass --output-dir to save in a new directory)");
    }
    Ok(())
}
