use std::process::{Command, Output};

fn ncr(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ncr"))
        .args(args)
        .output()
        .expect("launch ncr")
}

#[test]
fn task_dry_run_cli_needs_no_model() {
    let out = ncr(&[
        "task",
        "not-a-model",
        "--step",
        "draft",
        "--step",
        "revise",
        "--tokens-per-step",
        "5",
        "--json",
        "--dry-run",
    ]);
    assert!(out.status.success(), "{:?}", out.stderr);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        r#"{"dry_run":true,"steps":2,"reserved_tokens":10}"#
    );
}

#[test]
fn task_cli_rejects_empty_plan_and_overbudget_before_loading() {
    for (args, reason) in [
        (vec!["task", "no-model"], "at least one"),
        (
            vec!["task", "no-model", "--step", "a", "--tokens-per-step", "0"],
            "token budget",
        ),
        (
            vec![
                "task",
                "no-model",
                "--step",
                "a",
                "--step",
                "b",
                "--tokens-per-step",
                "600",
            ],
            "token budget",
        ),
        (vec!["task", "no-model", "--step", "   "], "nonblank"),
    ] {
        let out = ncr(&args);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(reason));
    }
}

#[test]
fn incompatible_strict_context_rejected_before_loading_model() {
    let out = ncr(&["run", "no-model", "--mode", "complete", "--strict-context"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("regular chat generation only"));
}

#[path = "fixtures/phase_v.rs"]
mod phase_v_fixture;

use nc_core::json::JsonValue;
use phase_v_fixture::Fixture;

fn output_json(out: &Output) -> JsonValue {
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("CLI JSON")
}

fn int(json: &JsonValue, key: &str) -> i64 {
    match json.as_object().unwrap().get(key) {
        Some(JsonValue::Int(n)) => *n,
        other => panic!("missing integer {key}: {other:?}"),
    }
}

#[test]
fn workflow_dry_run_counts_all_branches_without_opening_snapshot() {
    let out = ncr(&[
        "task",
        "no-model",
        "--step",
        "draft",
        "--step",
        "check",
        "--verify-int",
        "7",
        "--candidates",
        "3",
        "--tokens-per-step",
        "4",
        "--memory-read",
        "does-not-exist.ncmem",
        "--allow",
        "generate,verify,read-memory",
        "--dry-run",
        "--json",
    ]);
    let json = output_json(&out);
    assert_eq!(int(&json, "steps"), 2);
    assert_eq!(int(&json, "candidate_budget"), 4);
    assert_eq!(int(&json, "reserved_tokens"), 16);
    assert_eq!(
        json.as_object().unwrap()["memory_read_performed"],
        JsonValue::Bool(false)
    );
    assert_eq!(
        json.as_object().unwrap()["model_context_checked"],
        JsonValue::Bool(false)
    );
}

#[test]
fn opt_in_workflow_rejects_bad_grants_and_budgets_before_io() {
    for (extra, expected) in [
        (
            vec!["--verify-int", "7", "--allow", "generate"],
            "exact capability grants",
        ),
        (
            vec!["--memory-read", "missing", "--allow", "generate"],
            "exact capability grants",
        ),
        (
            vec!["--verify-int", "7", "--allow", "generate,verify,shell"],
            "unknown task capability",
        ),
        (
            vec!["--allow", "generate,generate"],
            "duplicate task capability",
        ),
        (
            vec![
                "--verify-int",
                "7",
                "--allow",
                "generate,verify",
                "--candidates",
                "128",
            ],
            "token budget",
        ),
        (
            vec![
                "--verify-int",
                "7",
                "--allow",
                "generate,verify",
                "--temperature",
                "NaN",
            ],
            "temperature",
        ),
        (vec!["--candidates", "2"], "require --verify-int"),
        (vec!["--memory-hits", "2"], "requires --memory-read"),
        (
            vec![
                "--allow",
                "generate",
                "--max-ctx",
                "4",
                "--tokens-per-step",
                "4",
            ],
            "no prompt context",
        ),
    ] {
        let mut args = vec!["task", "no-model", "--step", "check"];
        args.extend(extra);
        let out = ncr(&args);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(expected),
            "{expected}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn real_binary_verifies_model_candidates_and_reads_only_explicit_memory() {
    let f = Fixture::new();
    let before = std::fs::read(&f.memory).unwrap();
    let args = [
        "task",
        f.model.to_str().unwrap(),
        "--step",
        "blue",
        "--step",
        "star",
        "--verify-int",
        "7",
        "--candidates",
        "3",
        "--tokens-per-step",
        "4",
        "--temperature",
        "0",
        "--seed",
        "42",
        "--memory-read",
        f.memory.to_str().unwrap(),
        "--memory-hits",
        "1",
        "--allow",
        "generate,verify,read-memory",
        "--backend",
        "scalar",
        "--threads",
        "1",
        "--tokenizer",
        f.tokenizer.to_str().unwrap(),
        "--json",
    ];
    let json = output_json(&ncr(&args));
    let obj = json.as_object().unwrap();
    assert_eq!(obj["text"], JsonValue::String("7".into()));
    assert_eq!(
        obj["retrieved_ids"],
        JsonValue::Array(vec![JsonValue::Int(42), JsonValue::Int(42)])
    );
    assert_eq!(int(&json, "verified_steps"), 1);
    assert_eq!(int(&json, "candidates_generated"), 4);
    assert_eq!(int(&json, "generated_tokens"), 4);
    assert_eq!(int(&json, "selected_tokens"), 2);
    assert_eq!(int(&json, "reserved_tokens"), 16);
    assert_eq!(std::fs::read(&f.memory).unwrap(), before);
}

#[test]
fn real_binary_rejects_wrong_answer_truncation_and_context_overflow() {
    let f = Fixture::new();
    for (reference, tokens, ctx, expected) in [
        ("8", "4", "512", "no candidate verified"),
        ("7", "1", "512", "no candidate verified"),
        ("7", "4", "8", "context"),
    ] {
        let out = ncr(&[
            "task",
            f.model.to_str().unwrap(),
            "--step",
            "longer than eight input tokens",
            "--verify-int",
            reference,
            "--candidates",
            "2",
            "--tokens-per-step",
            tokens,
            "--allow",
            "generate,verify",
            "--backend",
            "scalar",
            "--threads",
            "1",
            "--max-ctx",
            ctx,
            "--tokenizer",
            f.tokenizer.to_str().unwrap(),
            "--json",
        ]);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(expected),
            "{expected}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.stdout.is_empty(),
            "refused workflow emitted success JSON"
        );
    }
}

#[cfg(feature = "server")]
#[test]
fn serve_model_session_limit_checked_before_model_load() {
    let help = ncr(&["serve", "--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--max-model-sessions"));
    for limit in ["0", "17"] {
        let out = ncr(&["serve", "missing-model", "--max-model-sessions", limit]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("1..=16"));
    }
}

#[test]
fn explicit_linear_context_prefills_beyond_declared_without_checkpoint_changes() {
    let f = Fixture::new(); // Native unscaled 512-token RustAI NCM1 with byte tokenizer.
    let before = std::fs::read(&f.model).unwrap();
    let prompt = "a".repeat(520);
    let common = [
        "run",
        f.model.to_str().unwrap(),
        "--prompt",
        prompt.as_str(),
        "--backend",
        "scalar",
        "--threads",
        "1",
        "--tokenizer",
        f.tokenizer.to_str().unwrap(),
        "--greedy",
        "--max-tokens",
        "2",
        "--json",
    ];
    let mut baseline_args = common.to_vec();
    baseline_args.push("--strict-context"); // legacy strict chat explicitly refuses overflow
    let baseline = ncr(&baseline_args);
    assert!(
        !baseline.status.success(),
        "baseline unexpectedly accepted an oversized prompt"
    );

    let mut args = common.to_vec();
    args.extend([
        "--mode",
        "complete",
        "--extend-context",
        "1024",
        "--context-storage-budget",
        "1MiB",
    ]);
    let json = output_json(&ncr(&args));
    let obj = json.as_object().unwrap();
    // Exactly 520 byte tokens plus BOS; no clipping or omitted prefix.
    assert_eq!(int(&json, "prompt_tokens"), 521);
    assert_eq!(int(&json, "declared_context"), 512);
    assert_eq!(int(&json, "effective_context"), 1024);
    assert_eq!(obj["rope_scaling_factor"], JsonValue::Int(2));
    assert_eq!(obj["experimental_context_extension"], JsonValue::Bool(true));
    assert_eq!(obj["text"], JsonValue::String("7".into()));
    assert_eq!(int(&json, "generated_tokens"), 1);
    assert_eq!(std::fs::read(&f.model).unwrap(), before);
}

#[test]
fn linear_context_requires_explicit_cpu_and_matching_budget() {
    for (extra, expected) in [
        (
            vec!["--extend-context", "1024"],
            "requires --context-storage-budget",
        ),
        (
            vec!["--context-storage-budget", "1MiB"],
            "requires --context-storage-budget",
        ),
        (
            vec![
                "--extend-context",
                "1024",
                "--context-storage-budget",
                "1MiB",
            ],
            "explicit CPU",
        ),
        (
            vec![
                "--extend-context",
                "1024",
                "--context-storage-budget",
                "1MiB",
                "--backend",
                "scalar",
                "--max-ctx",
                "512",
            ],
            "must equal",
        ),
        (
            vec![
                "--extend-context",
                "1024",
                "--context-storage-budget",
                "1MiB",
                "--backend",
                "scalar",
                "--draft-model",
                "missing",
            ],
            "does not support --draft-model",
        ),
        (
            vec![
                "--extend-context",
                "131073",
                "--context-storage-budget",
                "1MiB",
            ],
            "131072",
        ),
    ] {
        let mut args = vec!["run", "missing-model", "--max-tokens", "2"];
        args.extend(extra);
        let out = ncr(&args);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(expected),
            "{expected}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let f = Fixture::new();
    for (target, budget, expected) in [
        ("1024", "1", "storage requires"),
        ("2049", "1MiB", "at most 4x"),
    ] {
        let out = ncr(&[
            "run",
            f.model.to_str().unwrap(),
            "--backend",
            "scalar",
            "--threads",
            "1",
            "--tokenizer",
            f.tokenizer.to_str().unwrap(),
            "--max-tokens",
            "2",
            "--mode",
            "complete",
            "--extend-context",
            target,
            "--context-storage-budget",
            budget,
            "--json",
        ]);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(expected),
            "{expected}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn cli_ram_budget_bounds_initial_session_and_rejects_bad_limits() {
    use nc_core::{BackendKind, RuntimeConfig};
    use nc_runtime::{Model, Session};
    let f = Fixture::new();
    let model = Model::load_with_tokenizer(
        &f.model,
        &f.tokenizer,
        RuntimeConfig {
            backend: BackendKind::CpuScalar,
            max_context_override: Some(32),
            num_threads: Some(1),
            ..RuntimeConfig::default()
        },
    )
    .unwrap();
    let plan = Session::planned_initial_allocation(&model).unwrap();
    let exact = model.memory_snapshot().total_live_bytes + plan.total_initial_bytes;
    // Multi-token task prefill now has an admitted, tracked retained batch.
    // Budget the full configured context as a conservative upper bound for
    // this fixture; retain the explicit initial-only rejection below.
    let batch = nc_memory::MemoryPlanner::plan_prefill_workspace(model.config(), 32, 64)
        .unwrap()
        .batch_workspace_bytes;
    drop(model);
    let insufficient = (exact - 1).to_string();
    let initial_only = exact.to_string();
    let sufficient = (exact + batch).to_string();
    let path = f.model.to_str().unwrap();
    let tok = f.tokenizer.to_str().unwrap();
    let base = [
        "task",
        path,
        "--step",
        "compute",
        "--tokens-per-step",
        "4",
        "--backend",
        "scalar",
        "--threads",
        "1",
        "--max-ctx",
        "32",
        "--tokenizer",
        tok,
        "--json",
        "--ram-budget",
    ];
    let mut args = base.to_vec();
    args.push(&insufficient);
    let denied = ncr(&args);
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("memory limit exceeded"));
    let mut args = base.to_vec();
    args.push(&initial_only);
    let denied_prefill = ncr(&args);
    assert!(!denied_prefill.status.success());
    assert!(String::from_utf8_lossy(&denied_prefill.stderr).contains("memory limit exceeded"));
    let mut args = base.to_vec();
    args.push(&sufficient);
    let ok = output_json(&ncr(&args));
    assert_eq!(int(&ok, "steps_completed"), 1);
    let out = ncr(&[
        "run",
        path,
        "--prompt",
        "compute",
        "--mode",
        "complete",
        "--backend",
        "scalar",
        "--max-ctx",
        "32",
        "--tokenizer",
        tok,
        "--ram-budget",
        &insufficient,
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("memory limit exceeded"));
    for invalid in ["0", "1e100GiB"] {
        let out = ncr(&["task", "no-model", "--step", "a", "--ram-budget", invalid]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("--ram-budget"));
    }
    #[cfg(feature = "server")]
    {
        let out = ncr(&[
            "serve",
            path,
            "--port",
            "0",
            "--backend",
            "scalar",
            "--max-ctx",
            "32",
            "--tokenizer",
            tok,
            "--ram-budget",
            &insufficient,
        ]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("memory limit exceeded"));
    }
}
