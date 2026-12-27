//! Explicit 25M adapter mode CLI refuses implicit widening, malformed bounds,
//! and synthetic invalid headers without loading real pretrained weights.
use std::fs::{self, File};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn nst(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nst"))
        .args(args)
        .output()
        .unwrap()
}
fn fail(args: &[&str], needle: &str) {
    let out = nst(args);
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains(needle),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
#[test]
fn explicit_25m_budget_and_row_cap() {
    let help = nst(&["policy", "--mode", "dpo-lora", "--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--lora-25m-ram-budget-mib"));
    fail(
        &[
            "policy",
            "--mode",
            "dpo-lora",
            "--steps",
            "4",
            "--lora-ram-budget-mib",
            "1024",
            "--lora-25m-ram-budget-mib",
            "2048",
        ],
        "select exactly one",
    );
    fail(
        &[
            "policy",
            "--mode",
            "dpo-lora",
            "--steps",
            "5",
            "--lora-25m-ram-budget-mib",
            "2048",
        ],
        "steps outside selected adapter geometry",
    );
    fail(
        &[
            "policy",
            "--mode",
            "grpo-lora-choice",
            "--lora-25m-ram-budget-mib",
            "2048",
        ],
        "unknown, missing or duplicate choice GRPO argument",
    );
}

#[test]
fn refuses_implicit_25m_and_validates_actual_header_before_loading() {
    let d = std::env::temp_dir().join(format!(
        "ns-dpo-lora25-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&d).unwrap();
    let w = d.join("fixture.bin");
    File::create_new(&w).unwrap().set_len(100_707_884).unwrap();
    let t = d.join("data.tsv");
    let out = d.join("out");
    fs::write(&t, "1 2\t3\t4\n").unwrap();
    let mut args = vec![
        "policy",
        "--mode",
        "dpo-lora",
        "--data",
        t.to_str().unwrap(),
        "--steps",
        "1",
        "--init-weights",
        w.to_str().unwrap(),
        "--output-dir",
        out.to_str().unwrap(),
        "--lora-ram-budget-mib",
        "1024",
    ];
    fail(&args, "exact selected 5M/25M");
    let i = args.len() - 2;
    args[i] = "--lora-25m-ram-budget-mib";
    args[i + 1] = "2048";
    // The test file has correct extent but an intentionally invalid header.
    let actual = nst(&args);
    assert!(!actual.status.success());
    assert!(!out.exists());
    fs::remove_file(w).unwrap();
    fs::remove_file(t).unwrap();
    fs::remove_dir(d).unwrap();
}
