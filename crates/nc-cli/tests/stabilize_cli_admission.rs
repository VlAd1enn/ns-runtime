#![cfg(feature = "server")]

use std::process::Command;

#[test]
fn invalid_named_idle_timeout_refused_before_model_loading() {
    for value in ["0", "3601", "-1", "18446744073709551616", "oops"] {
        let output = Command::new(env!("CARGO_BIN_EXE_ncr"))
            .args([
                "serve",
                "nonexistent-stabilization-idle-admission.gguf",
                "--named-session-idle-secs",
                value,
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--named-session-idle-secs"), "{stderr}");
        assert!(
            !stderr.contains("nonexistent-stabilization-idle-admission"),
            "unexpected model load: {stderr}"
        );
    }
    let output = Command::new(env!("CARGO_BIN_EXE_ncr"))
        .args(["serve", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("--named-session-idle-secs"));
}
