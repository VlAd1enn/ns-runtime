//! Command-level checks of the registry estimator; no GPU or real model loading.
#[path = "fixtures/phase_v.rs"]
mod phase_v;

use nc_core::JsonValue;
use std::process::Command;

#[test]
fn cli_model_estimate_reports_exact_single_cache_payload() {
    let fixture = phase_v::Fixture::new();
    for (dtype, expected) in [
        ("f32", 448),
        ("f16", 224),
        ("bf16", 224),
        ("q8", 224),
        ("q4", 168),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_ncr"))
            .args(["models", "estimate"])
            .arg(&fixture.model)
            .args([
                "--ctx",
                "7",
                "--kv-dtype",
                dtype,
                "--vram-budget",
                "2GiB",
                "--json",
            ])
            .env("NC_REGISTRY_PATH", fixture.root.join("empty-models.json"))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j = JsonValue::parse(std::str::from_utf8(&out.stdout).unwrap().trim()).unwrap();
        assert_eq!(
            j.get("kv_cache_bytes").unwrap().as_u64(),
            Some(expected),
            "{dtype}"
        );
        assert!(
            j.get("notes")
                .unwrap()
                .as_str()
                .unwrap()
                .contains("physical fit not checked")
        );
    }
}

#[test]
fn cli_model_estimate_rejects_unsupported_kv_dtype_before_model_inspection() {
    let out = Command::new(env!("CARGO_BIN_EXE_ncr"))
        .args([
            "models",
            "estimate",
            "nonexistent-s2-estimate.gguf",
            "--kv-dtype",
            "q6",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unsupported KV-cache dtype"), "{stderr}");
    assert!(!stderr.contains("nonexistent-s2-estimate"), "{stderr}");
}
