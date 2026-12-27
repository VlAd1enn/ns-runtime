//! Public route refusal tests: no real model files or heavy workloads.
use std::fs::{self, File};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn nct(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nct"))
        .args(args)
        .output()
        .unwrap()
}
#[test]
fn choice_help_and_incompatible_options() {
    let result = nct(&["policy", "--mode", "grpo-lora-choice", "--help"]);
    assert!(result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stdout).contains("not unconstrained/EOS text rollouts")
    );
    for flags in [
        vec!["policy", "--mode", "grpo-lora-choice", "--eos", "6"],
        vec!["policy", "--mode", "grpo-lora-choice", "--beta", "0.1"],
        vec![
            "policy",
            "--mode",
            "grpo-lora-choice",
            "--mode",
            "grpo-lora-choice",
        ],
    ] {
        let r = nct(&flags);
        assert!(!r.status.success());
        assert!(
            String::from_utf8_lossy(&r.stderr)
                .contains("unknown, missing or duplicate choice GRPO argument")
        );
    }
}
#[test]
fn malformed_choice_rows_and_existing_output_rejected_before_model_load() {
    let d = std::env::temp_dir().join(format!(
        "nc-grpo-choice-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&d).unwrap();
    let weights = d.join("fixture.bin");
    File::create_new(&weights)
        .unwrap()
        .set_len(20_119_340)
        .unwrap();
    let path = d.join("data.tsv");
    let output = d.join("output");
    let args = [
        "policy",
        "--mode",
        "grpo-lora-choice",
        "--data",
        path.to_str().unwrap(),
        "--steps",
        "1",
        "--init-weights",
        weights.to_str().unwrap(),
        "--candidates",
        "32",
        "--lora-ram-budget-mib",
        "1024",
        "--output-dir",
        output.to_str().unwrap(),
    ];
    fs::write(&path, "1 2\t3\t3\n").unwrap();
    let r = nct(&args);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("exactly two action IDs"));
    assert!(!output.exists());
    fs::write(&path, "1 2\t3 4\t3 4\n").unwrap();
    let r = nct(&args);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("overlong token column"));
    assert!(!output.exists());
    fs::create_dir(&output).unwrap();
    let r = nct(&args);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("must not exist"));
    assert!(output.read_dir().unwrap().next().is_none());
    fs::remove_dir(output).unwrap();
    fs::remove_file(weights).unwrap();
    fs::remove_file(path).unwrap();
    fs::remove_dir(d).unwrap();
}
