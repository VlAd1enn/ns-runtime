#[path = "fixtures/phase_v.rs"]
mod fixture;
use ns_core::json::JsonValue;
use std::process::{Command, Output};

fn nsr(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nsr"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn effort_budgets_are_explicit_and_never_silently_clamped() {
    for (name, count) in [
        ("instant", 1),
        ("low", 2),
        ("medium", 4),
        ("high", 8),
        ("extra-high", 16),
        ("research", 23),
    ] {
        let mut args = vec![
            "task",
            "no-model",
            "--step",
            "draft",
            "--allow",
            "generate",
            "--effort",
            name,
            "--tokens-per-step",
            "2",
            "--dry-run",
            "--json",
        ];
        if name == "research" {
            args.extend(["--candidates", "23"]);
        }
        let out = nsr(&args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).unwrap();
        assert_eq!(
            j.as_object().unwrap()["candidate_budget"],
            JsonValue::Int(count)
        );
        assert_eq!(
            j.as_object().unwrap()["reserved_tokens"],
            JsonValue::Int(count * 2)
        );
    }
    for flags in [
        vec!["--effort", "research"],
        vec!["--effort", "high", "--candidates", "2"],
        vec!["--effort", "research", "--candidates", "129"],
        vec!["--effort", "extra-high", "--tokens-per-step", "65"],
        vec!["--ranking", "self-consistency"],
    ] {
        let mut args = vec![
            "task",
            "missing",
            "--step",
            "x",
            "--allow",
            "generate",
            "--dry-run",
        ];
        args.extend(flags);
        assert!(!nsr(&args).status.success());
    }
}

#[test]
fn actual_native_cli_generates_four_candidates_and_reuses_unique_verification() {
    let f = fixture::Fixture::new();
    let base = [
        "task",
        f.model.to_str().unwrap(),
        "--step",
        "compute",
        "--effort",
        "medium",
        "--ranking",
        "self-consistency",
        "--temperature",
        "0",
        "--tokens-per-step",
        "4",
        "--allow",
        "generate,verify",
        "--backend",
        "scalar",
        "--threads",
        "1",
        "--tokenizer",
        f.tokenizer.to_str().unwrap(),
        "--json",
        "--verify-int",
    ];
    let mut args = base.to_vec();
    args.push("7");
    let ok = nsr(&args);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let json = JsonValue::parse(&String::from_utf8_lossy(&ok.stdout)).unwrap();
    let obj = json.as_object().unwrap();
    assert_eq!(obj["text"], JsonValue::String("7".into()));
    assert_eq!(obj["generated_tokens"], JsonValue::Int(4));
    let counts = obj["final_candidate_counts"].as_object().unwrap();
    for (k, v) in [
        ("generated", 4),
        ("unique", 1),
        ("accepted", 4),
        ("selected_votes", 4),
    ] {
        assert_eq!(counts[k], JsonValue::Int(v));
    }
    let mut wrong = base.to_vec();
    wrong.push("8");
    let refused = nsr(&wrong);
    assert!(
        !refused.status.success()
            && String::from_utf8_lossy(&refused.stderr).contains("no candidate verified")
    );
}
