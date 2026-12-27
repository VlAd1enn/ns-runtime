//! Public CLI snapshot lifecycle. Runs without a model, daemon, or network.
use nc_core::JsonValue;
use nc_runtime::retrieval::{LocalMemory, MemoryFilter, MemoryScope};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "nc-memory-cli-v52-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("{e}"),
            }
        }
    }
    fn run(&self, args: &[&str], input: &[u8]) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_nc"))
            .current_dir(&self.0)
            .arg("memory")
            .args(args)
            .env("NC_ADDR", "invalid/non-loopback")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(input).unwrap();
        drop(stdin);
        child.wait_with_output().unwrap()
    }
    fn call(&self, op: &str, store: &str, project: &str, session: &str, args: &[&str]) -> Output {
        let mut all = vec![
            op,
            "--store",
            store,
            "--project",
            project,
            "--session",
            session,
        ];
        all.extend_from_slice(args);
        self.run(&all, b"")
    }
    fn success(&self, out: Output) -> JsonValue {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        JsonValue::parse(std::str::from_utf8(&out.stdout).unwrap().trim()).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn fail(out: Output) -> String {
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    String::from_utf8(out.stderr).unwrap()
}

#[test]
fn persistent_crud_ranking_filtering_and_scope_survive_separate_processes() {
    let t = Temp::new();
    t.success(t.run(&["init", "--out", "v0"], b""));
    let text = "Résumé \"λ\"\ntask";
    t.success(t.run(
        &[
            "add",
            "--store",
            "v0",
            "--out",
            "v1",
            "--project",
            "p",
            "--session",
            "s",
            "--id",
            "18446744073709551615",
            "--kind",
            "memo",
            "--source",
            "label.rs",
            "--revision",
            "rev1",
            "--stdin",
        ],
        text.as_bytes(),
    ));
    t.success(t.call(
        "add",
        "v1",
        "p",
        "s",
        &[
            "--id", "2", "--kind", "code", "--text", "task", "--out", "v2",
        ],
    ));
    t.success(t.call(
        "add",
        "v2",
        "other",
        "s",
        &[
            "--id",
            "3",
            "--text",
            "private cross-project task",
            "--out",
            "v3",
        ],
    ));
    t.success(t.call(
        "add",
        "v3",
        "p",
        "other",
        &[
            "--id",
            "4",
            "--text",
            "private cross-session task",
            "--out",
            "v4",
        ],
    ));
    let huge = "18446744073709551615";
    let old = t.success(t.call("get", "v4", "p", "s", &["--id", huge]));
    assert_eq!(old.get("text").unwrap().as_str(), Some(text));
    assert_eq!(old.get("id").unwrap().as_str(), Some(huge));
    let list = t.success(t.call("list", "v4", "p", "s", &["--after", "2", "--limit", "1"]));
    let rows = list.get("records").unwrap().as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("id").unwrap().as_str(), Some(huge));
    assert!(rows[0].get("text").is_none());
    let list = t.success(t.call("list", "v4", "p", "s", &[]));
    assert_eq!(list.get("records").unwrap().as_array().unwrap().len(), 2);
    let search = t.success(t.call(
        "search",
        "v4",
        "p",
        "s",
        &[
            "--query",
            "task",
            "--kind",
            "memo",
            "--source",
            "label.rs",
            "--revision",
            "rev1",
        ],
    ));
    let hits = search.get("hits").unwrap().as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].get("id").unwrap().as_str(), Some(huge));
    let bytes = std::fs::read(t.0.join("v4")).unwrap();
    for op in ["get", "edit", "delete"] {
        for id in ["3", "4"] {
            let mut args = vec!["--id", id];
            if op != "get" {
                args.extend(["--out", "denied"]);
            }
            if op == "edit" {
                args.extend(["--text", "unauthorized"]);
            }
            assert!(
                fail(t.call(op, "v4", "p", "s", &args)).contains("no such record in this scope")
            );
            assert!(!t.0.join("denied").exists());
        }
    }
    t.success(t.call(
        "edit",
        "v4",
        "p",
        "s",
        &["--id", huge, "--text", "new words", "--out", "v5"],
    ));
    assert_eq!(bytes, std::fs::read(t.0.join("v4")).unwrap());
    let edited = t.success(t.call("get", "v5", "p", "s", &["--id", huge]));
    assert_eq!(edited.get("kind").unwrap().as_str(), Some("memo"));
    assert_eq!(edited.get("text").unwrap().as_str(), Some("new words"));
    t.success(t.call("delete", "v5", "p", "s", &["--id", huge, "--out", "v6"]));
    assert!(fail(t.call("get", "v6", "p", "s", &["--id", huge])).contains("no such record"));
    let mut store = LocalMemory::load(t.0.join("v6")).unwrap();
    store
        .enable_bm25(MemoryFilter {
            scope: Some(MemoryScope {
                project: "p".into(),
                session: "s".into(),
            }),
            ..Default::default()
        })
        .unwrap();
    assert!(store.search_bm25("new", 10).unwrap().is_empty());
    assert_eq!(store.search_bm25("task", 10).unwrap()[0].id, 2);
    for (p, s, id) in [("p", "other", "4"), ("other", "s", "3")] {
        t.success(t.call("get", "v6", p, s, &["--id", id]));
    }
}

#[test]
fn rejects_bounds_invalid_snapshots_and_overwrites_without_touching_inputs() {
    let t = Temp::new();
    t.success(t.run(&["init", "--out", "src"], b""));
    let old = std::fs::read(t.0.join("src")).unwrap();
    fail(t.run(&["init", "--out", "src"], b""));
    fail(t.call(
        "add",
        "src",
        "p",
        "s",
        &["--out", "src", "--id", "1", "--text", "x"],
    ));
    assert_eq!(old, std::fs::read(t.0.join("src")).unwrap());
    for bad in [
        vec!["list", "--store", "src", "--project", "p"],
        vec![
            "list",
            "--store",
            "src",
            "--project",
            "p",
            "--session",
            "s",
            "--limit",
            "65",
        ],
        vec!["init", "--out", "unused", "--out", "other"],
        vec![
            "add",
            "--store",
            "src",
            "--project",
            "p",
            "--session",
            "s",
            "--out",
            "unused",
            "--id",
            "1",
            "--stdin",
            "--text",
            "x",
        ],
        vec![
            "delete",
            "--store",
            "src",
            "--project",
            "p",
            "--session",
            "s",
            "--id",
            "-1",
            "--out",
            "unused",
        ],
    ] {
        fail(t.run(&bad, b""));
    }
    let add = [
        "add",
        "--store",
        "src",
        "--project",
        "p",
        "--session",
        "s",
        "--id",
        "1",
        "--out",
        "unused",
        "--stdin",
    ];
    assert!(fail(t.run(&add, &vec![b'a'; 65_537])).contains("exceeds"));
    assert!(fail(t.run(&add, &[0xff])).contains("UTF-8"));
    let oversized = "a".repeat(1025);
    fail(t.call("search", "src", "p", "s", &["--query", &oversized]));
    std::fs::write(t.0.join("invalid"), b"not a snapshot").unwrap();
    fail(t.call(
        "add",
        "invalid",
        "p",
        "s",
        &["--out", "unused", "--id", "1", "--text", "x"],
    ));
    assert!(!t.0.join("unused").exists());
    assert!(!t.0.join("other").exists());
    assert_eq!(
        std::fs::read(t.0.join("invalid")).unwrap(),
        b"not a snapshot"
    );
}
