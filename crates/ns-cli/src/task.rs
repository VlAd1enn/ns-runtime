//! Terminal entry points for fixed and explicitly capability-granted workflows.
use super::{CommonOpts, json_escape, next_val, try_parse_common};
use ns_runtime::{
    CancellationToken, Session,
    agent::{TaskLimits, TaskStep, run_task},
    permissions::{Allowance, Capability, Grant, ResourceId, Scope, TaskPermissions},
    retrieval::{LocalMemory, MAX_QUERY_BYTES, MAX_SNAPSHOT_BYTES, MemoryFilter, MemoryScope},
    workflow::reasoning::{Ranking, ReasoningEffort, ReasoningOptions, run_reasoning_workflow},
    workflow::{MemoryContext, Verification, WorkflowConfig, WorkflowStep, run_workflow},
};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const USAGE: &str = "usage: nsr task <model> --step <text> [--step <text> ...] [--tokens-per-step N] [--dry-run] [--json] [common options]\n\
Steps run in order; each step after the first receives the previous output. Default: 64 tokens per step; at most 16 steps and 1024 requested tokens total.\n\
Opt-in workflow: --allow generate[,verify][,read-memory] (exactly the operations needed).\n\
  --verify-int N    Verify the final step against one caller-supplied signed integer; only complete EOS-terminated answers qualify. Reference is not a prompt.\n\
  --candidates N    Final verified step only, 1..128 (default 1); all requested branches count toward the total token budget.\n\
  --effort instant|low|medium|high|extra-high|research  Final-step branches: 1/2/4/8/16 or explicit --candidates 1..128 for research. Requires --allow generate (plus any verifier/memory grants). Budgets are never silently enlarged or clamped.\n\
  --ranking best-score|self-consistency|locked-consensus  With --effort: score (default), sample votes then score, or stop when remaining votes cannot tie the leader. Agreement is not truth confidence.\n\
  --seed N          Verified sampling seed (default 42).\n\
  --temperature T   Verified sampling temperature in 0..=2 (default 0.7; 0 = greedy).\n\
  --memory-read P   Explicitly select a read-only NSMEM001/002 snapshot; requires read-memory. Search each step's instruction and include bounded matching data only if it fits.\n\
  --memory-hits N   At most 1..8 hits per instruction (default 2).\n\
  --memory-rank bm25  Opt into bounded BM25 ranking. Default: legacy unscoped keyword matching.\n\
  --memory-project P --memory-session S  With BM25, select both exact scope IDs; omitting both selects unscoped data only.\n\
  --memory-kind K --memory-source S --memory-revision R  Optional exact filters; require project/session.\n\
Dry-run validates arguments, limits and grants without loading a model or reading memory. Actual model/tokenizer context fit is checked at execution, before generation. No shell, network, arbitrary callbacks or memory writes.";

const MODEL: ResourceId = ResourceId(0);
const MEMORY: ResourceId = ResourceId(1);

fn parse_allow(value: &str) -> Result<[bool; 3], String> {
    let mut flags = [false; 3];
    for name in value.split(',') {
        let i = match name.trim() {
            "generate" => 0,
            "verify" => 1,
            "read-memory" => 2,
            other => return Err(format!("unknown task capability '{other}'")),
        };
        if flags[i] {
            return Err("duplicate task capability".into());
        }
        flags[i] = true;
    }
    Ok(flags)
}

fn grant(
    capability: Capability,
    resource: ResourceId,
    calls: usize,
    units: usize,
    per: usize,
) -> Grant {
    // All bounds were checked by the CLI and are <= 1024 work units.
    Grant {
        scope: Scope {
            capability,
            resource,
        },
        allowance: Allowance {
            calls: calls as u32,
            units: units as u64,
            max_units_per_call: per as u64,
        },
    }
}

// This file read is an explicit CLI request, not an instruction from generated
// text. The runtime separately charges the ReadMemory capability for retrieval.
// Reject directories/devices and oversize files before interpreting any data.
fn read_snapshot(path: &Path) -> Result<LocalMemory, String> {
    let valid = |m: &std::fs::Metadata| m.is_file() && m.len() <= MAX_SNAPSHOT_BYTES;
    let m = std::fs::metadata(path).map_err(|e| format!("memory snapshot: {e}"))?;
    if !valid(&m) {
        return Err("memory snapshot must be a bounded regular file".into());
    }
    let file = File::open(path).map_err(|e| format!("memory snapshot: {e}"))?;
    if !valid(
        &file
            .metadata()
            .map_err(|e| format!("memory snapshot: {e}"))?,
    ) {
        return Err("memory snapshot must be a bounded regular file".into());
    }
    LocalMemory::read_from(BufReader::new(file)).map_err(|e| format!("memory snapshot: {e}"))
}

pub(super) fn run(args: &[String]) -> Result<(), String> {
    let Some(model_path) = args.first() else {
        return Err(USAGE.into());
    };
    if matches!(model_path.as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let limits = TaskLimits::default();
    let mut common = CommonOpts::default();
    let mut instructions = Vec::new();
    let mut tokens = 64usize;
    let mut dry_run = false;
    let mut verification = None;
    let mut candidates = None;
    let mut effort_label = None;
    let mut ranking = None;
    let mut seed = None;
    let mut temperature = None;
    let mut memory_path = None;
    let mut memory_hits = None;
    let mut memory_rank = false;
    let mut project = None;
    let mut session = None;
    let mut memory_filter = MemoryFilter::default();
    let mut allow = None;
    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--step" => {
                let step = next_val(args, &mut i, "--step")?;
                if step.trim().is_empty() || step.len() > limits.max_text_bytes {
                    return Err("step must contain nonblank text within the byte limit".into());
                }
                if instructions.len() >= limits.max_steps {
                    return Err(format!("task allows at most {} steps", limits.max_steps));
                }
                instructions.push(step);
            }
            "--tokens-per-step" => {
                tokens = next_val(args, &mut i, "--tokens-per-step")?
                    .parse()
                    .map_err(|_| "invalid --tokens-per-step")?;
            }
            "--verify-int" if verification.is_none() => {
                verification = Some(
                    next_val(args, &mut i, "--verify-int")?
                        .parse::<i64>()
                        .map_err(|_| "invalid --verify-int signed 64-bit integer")?,
                );
            }
            "--candidates" if candidates.is_none() => {
                candidates = Some(
                    next_val(args, &mut i, "--candidates")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --candidates")?,
                );
            }
            "--effort" if effort_label.is_none() => {
                effort_label = Some(next_val(args, &mut i, "--effort")?);
            }
            "--ranking" if ranking.is_none() => {
                ranking = Some(match next_val(args, &mut i, "--ranking")? {
                    "best-score" => Ranking::BestScore,
                    "self-consistency" => Ranking::SelfConsistency,
                    "locked-consensus" => Ranking::LockedConsensus,
                    _ => {
                        return Err(
                            "unknown --ranking; choose best-score, self-consistency or locked-consensus".into()
                        );
                    }
                });
            }
            "--seed" if seed.is_none() => {
                seed = Some(
                    next_val(args, &mut i, "--seed")?
                        .parse::<u64>()
                        .map_err(|_| "invalid --seed")?,
                );
            }
            "--temperature" if temperature.is_none() => {
                temperature = Some(
                    next_val(args, &mut i, "--temperature")?
                        .parse::<f32>()
                        .map_err(|_| "invalid --temperature")?,
                );
            }
            "--memory-read" if memory_path.is_none() => {
                let path = next_val(args, &mut i, "--memory-read")?;
                if path.trim().is_empty() {
                    return Err("--memory-read needs a local snapshot path".into());
                }
                memory_path = Some(Path::new(path));
            }
            "--memory-rank" if !memory_rank => {
                if next_val(args, &mut i, "--memory-rank")? != "bm25" {
                    return Err("--memory-rank supports only bm25".into());
                }
                memory_rank = true;
            }
            "--memory-project" if project.is_none() => {
                project = Some(next_val(args, &mut i, "--memory-project")?.to_owned());
            }
            "--memory-session" if session.is_none() => {
                session = Some(next_val(args, &mut i, "--memory-session")?.to_owned());
            }
            "--memory-kind" if memory_filter.kind.is_none() => {
                memory_filter.kind = Some(next_val(args, &mut i, "--memory-kind")?.to_owned());
            }
            "--memory-source" if memory_filter.source.is_none() => {
                memory_filter.source = Some(next_val(args, &mut i, "--memory-source")?.to_owned());
            }
            "--memory-revision" if memory_filter.revision.is_none() => {
                memory_filter.revision =
                    Some(next_val(args, &mut i, "--memory-revision")?.to_owned());
            }
            "--memory-hits" if memory_hits.is_none() => {
                memory_hits = Some(
                    next_val(args, &mut i, "--memory-hits")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --memory-hits")?,
                );
            }
            "--allow" if allow.is_none() => {
                allow = Some(parse_allow(next_val(args, &mut i, "--allow")?)?);
            }
            "--dry-run" => dry_run = true,
            other => {
                return Err(format!(
                    "unknown or repeated task option '{other}'; see nsr task --help"
                ));
            }
        }
        i += 1;
    }
    if instructions.is_empty() {
        return Err("task needs at least one --step".into());
    }
    if effort_label.is_none() && ranking.is_some() {
        return Err("--ranking requires --effort".into());
    }
    if effort_label.is_none()
        && verification.is_none()
        && (candidates.is_some() || seed.is_some() || temperature.is_some())
    {
        return Err("--candidates, --seed and --temperature require --verify-int".into());
    }
    let reasoning = effort_label
        .map(|label| ReasoningEffort::parse(label, candidates))
        .transpose()?
        .map(|effort| ReasoningOptions {
            effort,
            ranking: ranking.unwrap_or(Ranking::BestScore),
        });
    let candidates = if let Some(options) = reasoning {
        options.effort.candidates()?
    } else {
        candidates.unwrap_or(1)
    };
    let temperature = temperature.unwrap_or(0.7);
    if !(1..=128).contains(&candidates) || !(0.0..=2.0).contains(&temperature) {
        return Err("candidates must be in 1..=128 and temperature finite in 0..=2".into());
    }
    if memory_path.is_none() && memory_hits.is_some() {
        return Err("--memory-hits requires --memory-read".into());
    }
    if memory_rank && memory_path.is_none() {
        return Err("--memory-rank requires --memory-read".into());
    }
    memory_filter.scope = match (project, session) {
        (Some(project), Some(session)) => Some(MemoryScope { project, session }),
        (None, None) => None,
        _ => return Err("--memory-project and --memory-session must be supplied together".into()),
    };
    if memory_filter != MemoryFilter::default() && !memory_rank {
        return Err("memory scope and metadata filters require --memory-rank bm25".into());
    }
    memory_filter.validate().map_err(|e| e.to_string())?;
    let memory_hits = memory_hits.unwrap_or(2);
    if !(1..=8).contains(&memory_hits) {
        return Err("--memory-hits must be in 1..=8".into());
    }
    if memory_path.is_some() && instructions.iter().any(|s| s.len() > MAX_QUERY_BYTES) {
        return Err("memory search instruction exceeds query byte limit".into());
    }
    let steps_count = instructions.len();
    let total_candidates = (steps_count - 1) + candidates;
    let requested = tokens
        .checked_mul(total_candidates)
        .filter(|&n| n > 0 && n <= limits.max_total_tokens)
        .ok_or_else(|| {
            format!(
                "requested token budget must be 1..={}",
                limits.max_total_tokens
            )
        })?;
    let advanced =
        reasoning.is_some() || verification.is_some() || memory_path.is_some() || allow.is_some();
    let required = [true, verification.is_some(), memory_path.is_some()];
    if advanced && allow != Some(required) {
        let mut names = String::from("generate");
        if required[1] {
            names.push_str(",verify");
        }
        if required[2] {
            names.push_str(",read-memory");
        }
        return Err(format!(
            "workflow requires exact capability grants: --allow {names}"
        ));
    }
    if advanced && common.max_context.is_some_and(|window| tokens >= window) {
        return Err("output token reservation leaves no prompt context".into());
    }
    if dry_run {
        if common.json {
            if advanced {
                println!(
                    "{{\"dry_run\":true,\"steps\":{steps_count},\"reserved_tokens\":{requested},\"candidate_budget\":{total_candidates},\"verify_final\":{},\"read_memory\":{},\"model_context_checked\":false,\"memory_read_performed\":false}}",
                    required[1], required[2]
                );
            } else {
                // Preserve the stable simple-task output.
                println!(
                    "{{\"dry_run\":true,\"steps\":{steps_count},\"reserved_tokens\":{requested}}}"
                );
            }
        } else {
            println!("Validated {steps_count} steps; {requested} tokens reserved (no inference).");
        }
        return Ok(());
    }

    if !advanced {
        let steps: Vec<_> = instructions
            .into_iter()
            .enumerate()
            .map(|(i, instruction)| TaskStep {
                instruction,
                include_previous: i != 0,
                max_tokens: tokens,
            })
            .collect();
        let model = common.load_model(Path::new(model_path), false)?;
        let mut session = Session::new(&model).map_err(|e| e.to_string())?;
        let result = run_task(&mut session, &steps, limits, &CancellationToken::new())
            .map_err(|e| e.to_string())?;
        if common.json {
            println!(
                "{{\"text\":\"{}\",\"steps_completed\":{},\"generated_tokens\":{}}}",
                json_escape(&result.text),
                result.steps_completed,
                result.generated_tokens
            );
        } else {
            println!("{}", result.text);
            eprintln!(
                "[{} steps; {} generated tokens]",
                result.steps_completed, result.generated_tokens
            );
        }
        return Ok(());
    }

    // Only the explicitly granted resources needed by this fixed plan are bound.
    // Grant budgets are derived from preflight bounds, not mutable model output.
    let mut grants = vec![grant(
        Capability::Generate,
        MODEL,
        total_candidates,
        requested,
        tokens,
    )];
    if verification.is_some() {
        grants.push(grant(Capability::Verify, MODEL, candidates, candidates, 1));
    }
    if memory_path.is_some() {
        grants.push(grant(
            Capability::ReadMemory,
            MEMORY,
            steps_count,
            steps_count * memory_hits,
            memory_hits,
        ));
    }
    let mut permissions = TaskPermissions::from_grants(&grants).map_err(|e| e.to_string())?;

    // Preflight and grants come before opening either file. Memory selection is
    // read-only and model-generated paths/actions are never interpreted.
    let mut memory = memory_path.map(read_snapshot).transpose()?;
    if let Some(store) = &mut memory
        && memory_rank
    {
        store
            .enable_bm25(memory_filter)
            .map_err(|e| format!("memory index: {e}"))?;
    }
    let memory = memory.as_ref().map(|m| MemoryContext {
        memory: m,
        resource: MEMORY,
        max_hits: memory_hits,
    });
    let steps: Vec<_> = instructions
        .iter()
        .enumerate()
        .map(|(i, instruction)| {
            let last = i + 1 == steps_count;
            WorkflowStep {
                instruction,
                include_previous: i != 0,
                max_tokens: tokens,
                candidates: if last { candidates } else { 1 },
                verification: if last {
                    verification.map(Verification::Integer)
                } else {
                    None
                },
            }
        })
        .collect();

    let model = common.load_model(Path::new(model_path), false)?;
    let mut session = Session::new(&model).map_err(|e| e.to_string())?;
    let cfg = WorkflowConfig {
        limits,
        seed: seed.unwrap_or(42),
        temperature: if verification.is_some() || reasoning.is_some() {
            temperature
        } else {
            0.0
        },
        model_resource: MODEL,
    };
    let cancel = CancellationToken::new();
    let (result, agreement) = if let Some(options) = reasoning {
        run_reasoning_workflow(
            &mut session,
            &steps,
            cfg,
            memory,
            &mut permissions,
            &cancel,
            options,
        )
        .map(|(r, a)| (r, Some(a)))
    } else {
        run_workflow(&mut session, &steps, cfg, memory, &mut permissions, &cancel)
            .map(|r| (r, None))
    }
    .map_err(|e| e.to_string())?;
    if common.json {
        let ids = result
            .retrieved_ids
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let counts = agreement.map_or_else(String::new, |a| format!(",\"final_candidate_counts\":{{\"generated\":{},\"unique\":{},\"accepted\":{},\"selected_votes\":{}}}", a.generated, a.unique, a.accepted, a.selected_votes));
        println!(
            "{{\"text\":\"{}\",\"steps_completed\":{},\"generated_tokens\":{},\"selected_tokens\":{},\"candidates_generated\":{},\"verified_steps\":{},\"retrieved_ids\":[{}],\"reserved_tokens\":{requested}{counts}}}",
            json_escape(&result.text),
            result.steps_completed,
            result.generated_tokens,
            result.selected_tokens,
            result.candidates_generated,
            result.verified_steps,
            ids,
        );
    } else {
        println!("{}", result.text);
        eprintln!(
            "[{} steps; {} verified; {} candidates; {} generated tokens; {} selected tokens]",
            result.steps_completed,
            result.verified_steps,
            result.candidates_generated,
            result.generated_tokens,
            result.selected_tokens,
        );
        if let Some(a) = agreement {
            eprintln!(
                "[final step: {} unique, {} accepted, {}/{} candidates agreed with selection]",
                a.unique, a.accepted, a.selected_votes, a.generated
            );
        }
    }
    Ok(())
}
