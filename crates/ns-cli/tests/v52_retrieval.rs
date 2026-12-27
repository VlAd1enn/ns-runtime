#[path = "fixtures/phase_v.rs"]
mod fixture;

use ns_core::json::JsonValue;
use ns_runtime::retrieval::{LocalMemory, MemoryMetadata, MemoryScope};
use std::process::{Command, Output};

fn nsr(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nsr"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn dry_run_requires_explicit_scope_and_capabilities_before_file_access() {
    let base = [
        "task",
        "missing-model",
        "--step",
        "rust",
        "--dry-run",
        "--json",
    ];
    for invalid in [
        vec!["--memory-rank", "bm25"],
        vec![
            "--memory-read",
            "missing",
            "--memory-project",
            "a",
            "--memory-session",
            "s",
            "--allow",
            "generate,read-memory",
        ],
        vec![
            "--memory-read",
            "missing",
            "--memory-rank",
            "bm25",
            "--memory-project",
            "a",
            "--allow",
            "generate,read-memory",
        ],
        vec![
            "--memory-read",
            "missing",
            "--memory-rank",
            "bm25",
            "--memory-kind",
            "code",
            "--allow",
            "generate,read-memory",
        ],
        vec![
            "--memory-read",
            "missing",
            "--memory-rank",
            "bm25",
            "--memory-project",
            "a",
            "--memory-session",
            "s",
            "--allow",
            "generate",
        ],
        vec![
            "--memory-read",
            "missing",
            "--memory-rank",
            "unknown",
            "--allow",
            "generate,read-memory",
        ],
    ] {
        let mut args = base.to_vec();
        args.extend(invalid);
        assert!(!nsr(&args).status.success());
    }
    let mut args = base.to_vec();
    args.extend([
        "--memory-read",
        "missing",
        "--memory-rank",
        "bm25",
        "--memory-project",
        "a",
        "--memory-session",
        "s",
        "--memory-kind",
        "code",
        "--allow",
        "generate,read-memory",
    ]);
    let out = nsr(&args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!(
        json.as_object().unwrap()["memory_read_performed"],
        JsonValue::Bool(false)
    );
}

fn metadata(project: &str, session: &str, kind: &str) -> MemoryMetadata {
    MemoryMetadata {
        scope: MemoryScope {
            project: project.into(),
            session: session.into(),
        },
        kind: Some(kind.into()),
        source: Some("file.rs".into()),
        revision: Some("1".into()),
    }
}

#[test]
fn real_workflow_ranks_only_selected_project_session_and_metadata() {
    let f = fixture::Fixture::new();
    // This is the fixture-owned temporary file, not a real user's snapshot.
    std::fs::remove_file(&f.memory).unwrap();
    let mut store = LocalMemory::default();
    store.insert(1, "rust").unwrap();
    store
        .insert_scoped(
            21,
            "rust long padding and other terms",
            metadata("p", "s", "code"),
        )
        .unwrap();
    store
        .insert_scoped(22, "rust rust rust", metadata("p", "s", "code"))
        .unwrap();
    store
        .insert_scoped(3, "rust rust", metadata("p", "other", "code"))
        .unwrap();
    store
        .insert_scoped(4, "rust rust", metadata("other", "s", "code"))
        .unwrap();
    store
        .insert_scoped(5, "rust rust", metadata("p", "s", "note"))
        .unwrap();
    store.save_new(&f.memory).unwrap();
    let original = std::fs::read(&f.memory).unwrap();
    let base = [
        "task",
        f.model.to_str().unwrap(),
        "--step",
        "rust",
        "--memory-read",
        f.memory.to_str().unwrap(),
        "--memory-hits",
        "1",
        "--allow",
        "generate,read-memory",
        "--backend",
        "scalar",
        "--threads",
        "1",
        "--tokenizer",
        f.tokenizer.to_str().unwrap(),
        "--tokens-per-step",
        "4",
        "--json",
    ];
    let show = |args: &[&str]| {
        let out = nsr(args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).unwrap();
        j.as_object().unwrap()["retrieved_ids"].clone()
    };
    assert_eq!(show(&base), JsonValue::Array(vec![JsonValue::Int(1)]));
    let mut args = base.to_vec();
    args.extend([
        "--memory-rank",
        "bm25",
        "--memory-project",
        "p",
        "--memory-session",
        "s",
        "--memory-kind",
        "code",
        "--memory-source",
        "file.rs",
        "--memory-revision",
        "1",
        "--effort",
        "instant",
        "--temperature",
        "0",
    ]);
    assert_eq!(show(&args), JsonValue::Array(vec![JsonValue::Int(22)]));
    assert_eq!(std::fs::read(&f.memory).unwrap(), original);
}
