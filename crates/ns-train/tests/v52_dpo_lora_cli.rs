//! CLI boundary regressions without real model assets or expensive training.
use std::fs::{self, File};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn nst(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nst"))
        .args(args)
        .output()
        .unwrap()
}
fn temp() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ns-lora-dpo-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    dir
}

#[test]
fn explicit_adapter_mode_help_and_forbidden_arguments() {
    let help = nst(&["policy", "--mode", "dpo-lora", "--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--lora-ram-budget-mib"));
    for flags in [
        vec!["policy", "--mode", "dpo-lora", "--preset", "micro"],
        vec!["policy", "--mode", "dpo-lora", "--kl-beta", "0.1"],
        vec!["policy", "--mode", "dpo-lora", "--mode", "dpo-lora"],
    ] {
        let o = nst(&flags);
        assert!(!o.status.success());
        assert!(
            String::from_utf8_lossy(&o.stderr)
                .contains("unknown, missing or duplicate LoRA-DPO argument")
        );
    }
}

#[test]
fn row_count_malformed_data_and_no_clobber_before_expensive_load() {
    let dir = temp();
    let weights = dir.join("fake.bin");
    // Header-invalid local test file; the CLI must reject data or output BEFORE loading.
    File::create_new(&weights)
        .unwrap()
        .set_len(20_119_340)
        .unwrap();
    let data = dir.join("pairs.tsv");
    let dest = dir.join("output");
    let args = [
        "policy",
        "--mode",
        "dpo-lora",
        "--data",
        data.to_str().unwrap(),
        "--init-weights",
        weights.to_str().unwrap(),
        "--steps",
        "1",
        "--lora-ram-budget-mib",
        "1024",
        "--output-dir",
        dest.to_str().unwrap(),
    ];
    fs::write(&data, "1\t2\n").unwrap();
    let o = nst(&args);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("exactly three tab-separated"));
    assert!(!dest.exists());
    fs::write(&data, "1\t2\t3\n4\t5\t6\n").unwrap();
    let o = nst(&args);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("one distinct row per requested update"));
    assert!(!dest.exists());
    fs::create_dir(&dest).unwrap();
    let o = nst(&args);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("must not exist"));
    assert!(dest.is_dir() && dest.read_dir().unwrap().next().is_none());
    fs::remove_dir(dest).unwrap();
    fs::remove_file(data).unwrap();
    fs::remove_file(weights).unwrap();
    fs::remove_dir(dir).unwrap();
}
