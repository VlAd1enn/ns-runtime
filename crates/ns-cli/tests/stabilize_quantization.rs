use std::process::Command;

#[test]
fn evaluation_cannot_silently_skip_a_missing_tokenizer() {
    let dir = std::env::temp_dir().join(format!("ns_eval_no_tok_{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let output = dir.join("absent.nsm");
    for (command, args) in [
        ("quantize", ["--type", "q8"]),
        ("quantize-auto", ["--memory-budget", "10MiB"]),
    ] {
        let run = Command::new(env!("CARGO_BIN_EXE_nsr"))
            .current_dir(&dir)
            .args([
                command,
                "source.bin",
                "--eval",
                "--json",
                "--output",
                "absent.nsm",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(!run.status.success());
        let err = String::from_utf8_lossy(&run.stderr);
        assert!(err.contains("--tokenizer"), "{err}");
        assert!(!output.exists());
    }
    std::fs::remove_dir(dir).unwrap();
}
