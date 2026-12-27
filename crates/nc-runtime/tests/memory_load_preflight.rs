//! Black-box model API checks of the logical encoded-source budget. Corrupt
//! tiny inputs at the exact boundary prove that normal validation still runs;
//! below it, the typed budget error must win before reading any weight contents.
use nc_core::{BackendKind, RuntimeConfig, RuntimeError};
use nc_runtime::Model;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let dir = std::env::temp_dir().join(format!(
                "nc_load_preflight_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("test directory: {e}"),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn load_error(path: &Path, cap: usize, mmap: bool) -> RuntimeError {
    Model::load_with_tokenizer(
        path,
        path.join("unused-tokenizer.bin"),
        RuntimeConfig {
            backend: BackendKind::CpuScalar,
            max_memory_bytes: Some(cap),
            use_mmap: mmap,
            ..Default::default()
        },
    )
    .unwrap_err()
}

fn assert_refusal(requested: usize, cap: usize, err: RuntimeError) {
    assert_eq!(
        err,
        RuntimeError::MemoryLimitExceeded {
            requested_bytes: requested,
            limit_bytes: cap,
        }
    );
}

#[test]
fn single_file_refuses_before_owned_or_mapped_load_and_preserves_exact_boundary() {
    let dir = Scratch::new();
    for ext in ["bin", "ncm", "gguf", "safetensors"] {
        let file = dir.0.join(format!("not-valid.{ext}"));
        // Unparseable contents detect whether the loader ran before admission.
        fs::write(&file, [0; 31]).unwrap();
        for mmap in [false, true] {
            assert_refusal(31, 30, load_error(&file, 30, mmap));
            assert!(!matches!(
                load_error(&file, 31, mmap),
                RuntimeError::MemoryLimitExceeded { .. }
            ));
        }
    }
}

#[test]
fn directory_weight_budget_follows_actual_shard_precedence_and_deduplication() {
    let dir = Scratch::new();
    for (name, n) in [("a.safetensors", 7), ("b.safetensors", 11)] {
        fs::write(dir.0.join(name), vec![0; n]).unwrap();
    }
    // With no index or canonical name, all safetensors files are selected.
    assert_refusal(18, 17, load_error(&dir.0, 17, true));
    fs::write(dir.0.join("model.safetensors"), [0; 9]).unwrap();
    // A canonical single file now wins; unrelated shards do not count.
    assert_refusal(9, 8, load_error(&dir.0, 8, true));
    // The index wins even with a canonical file present. Aliases into one
    // selected shard must not double-charge that shard.
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"x":"b.safetensors","y":"a.safetensors","z":"a.safetensors"}}"#,
    )
    .unwrap();
    assert_refusal(18, 17, load_error(&dir.0, 17, true));
    // Exactly enough: usual loader now diagnoses the missing model config.
    assert!(matches!(
        load_error(&dir.0, 18, true),
        RuntimeError::Model(nc_core::ModelError::InvalidConfig(_))
    ));
}
