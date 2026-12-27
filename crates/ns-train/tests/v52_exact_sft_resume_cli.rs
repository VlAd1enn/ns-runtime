//! Real tiny native nst process restart, no project models or GPU involved.
use ns_checkpoint::TrainingCheckpoint;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let parent = std::env::temp_dir().canonicalize().unwrap();
        let path = parent.join(format!(
            "ns_exact_cli_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if self.0.canonicalize().is_ok_and(|path| path == self.0)
            && self
                .0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("ns_exact_cli_")
        {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

fn nst(
    mode: &str,
    config: &Path,
    train: &Path,
    val: &Path,
    out: &Path,
    checkpoint: Option<&Path>,
    extra: &[&str],
) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nst"));
    command.args([mode, "--preset", "tiny", "--config"]);
    command
        .arg(config)
        .arg("--train-data")
        .arg(train)
        .arg("--val-data")
        .arg(val)
        .arg("--output-dir")
        .arg(out);
    if let Some(path) = checkpoint {
        command.arg("--checkpoint").arg(path);
    }
    command.args(extra).output().unwrap()
}

fn success(output: Output) {
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn exact_sft_cli_split_preserves_schedule_weights_moments_cursor_and_validation() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let config = root.join("run.toml");
    fs::write(
        &config,
        r#"
backend = "cpu"
precision = "fp32"
exact_resume = true
is_sft = true
max_steps = 4
epochs = 2
micro_batch_size = 1
grad_accum_steps = 2
seq_len = 8
pad_multiple = 8
max_lr = 0.001
min_lr = 0.0001
warmup_steps = 1
lr_schedule = "cosine_with_warmup"
seed = 53123
eval_every_steps = 2
eval_max_batches = 1
save_every_steps = 1
keep_last_checkpoints = 8
save_initial_checkpoint = true
save_epoch_checkpoints = false
cuda_graphs = false
allow_tf32 = false
"#,
    )
    .unwrap();
    let train = root.join("train.jsonl");
    let val = root.join("val.jsonl");
    let mut rows = Vec::new();
    for i in 0..5 {
        rows.push(format!(
            r#"{{"input_ids":[1,{},7,8,2],"labels":[-100,-100,7,8,2]}}"#,
            10 + i
        ));
    }
    fs::write(&train, rows.join("\n") + "\n").unwrap();
    fs::write(
        &val,
        r#"{"input_ids":[1,33,7,8,2],"labels":[-100,-100,7,8,2]}"#,
    )
    .unwrap();
    let full = root.join("full");
    let split = root.join("split");
    let resumed = root.join("resumed");
    success(nst("sft", &config, &train, &val, &full, None, &[]));
    // Step 1 is NOT an evaluation boundary. With a distinct stop limit
    // it must not insert a new final validation into the split invocation.
    success(nst(
        "sft",
        &config,
        &train,
        &val,
        &split,
        None,
        &["--stop-at-step", "1"],
    ));
    let split_path = split.join("checkpoints/latest.nsk");
    let full_mid = full.join("checkpoints/step_000001.nsk");
    let before = fs::read(&split_path).unwrap();
    assert_eq!(&before[4..8], &3u32.to_le_bytes());
    assert_eq!(before, fs::read(full_mid).unwrap());
    let mid = TrainingCheckpoint::load(&split_path).unwrap();
    assert_eq!(mid.progress.global_step, 1);
    assert_eq!(mid.progress.cursor.epoch, 0);
    assert_eq!(mid.progress.cursor.batch_idx, 2);
    assert_eq!(mid.progress.cursor.seed, 53123);
    assert!(
        mid.progress
            .resume_contract
            .as_deref()
            .unwrap()
            .contains("horizon=4")
    );
    success(nst(
        "resume",
        &config,
        &train,
        &val,
        &resumed,
        Some(&split_path),
        &[],
    ));
    let full_latest = full.join("checkpoints/latest.nsk");
    let resumed_latest = resumed.join("checkpoints/latest.nsk");
    assert_eq!(
        fs::read(&full_latest).unwrap(),
        fs::read(&resumed_latest).unwrap()
    );
    assert_eq!(fs::read(&split_path).unwrap(), before);
    let last = TrainingCheckpoint::load(&resumed_latest).unwrap();
    assert_eq!(last.progress.global_step, 4);
    assert_eq!(last.progress.scheduler_step, 4);
    assert_eq!(last.progress.attempted_steps, 4);
    assert_eq!(last.progress.cursor.epoch, 1);
    assert_eq!(last.progress.cursor.batch_idx, 2);
    assert_ne!(
        last.progress.current_lr.to_bits(),
        mid.progress.current_lr.to_bits()
    );
    assert!(last.progress.best_val_loss.is_finite());

    // A changed masked example and every incompatible numerical option
    // must fail before creating output, with the original split immutable.
    let changed = root.join("changed.jsonl");
    rows[0] = r#"{"input_ids":[1,10,7,8,2],"labels":[-100,-100,-100,8,2]}"#.into();
    fs::write(&changed, rows.join("\n") + "\n").unwrap();
    let invalid_data = root.join("bad-data");
    let denied = nst(
        "resume",
        &config,
        &changed,
        &val,
        &invalid_data,
        Some(&split_path),
        &[],
    );
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("contract"));
    assert!(!invalid_data.exists());
    for (i, flag) in [
        ["--seed", "99"],
        ["--max-steps", "5"],
        ["--lr", "0.002"],
        ["--dropout", "0.1"],
        ["--optimizer", "adamw8"],
    ]
    .into_iter()
    .enumerate()
    {
        let invalid = root.join(format!("bad-{i}"));
        let denied = nst(
            "resume",
            &config,
            &train,
            &val,
            &invalid,
            Some(&split_path),
            &flag,
        );
        assert!(!denied.status.success());
        assert!(String::from_utf8_lossy(&denied.stderr).contains("exact"));
        assert!(!invalid.exists());
    }
    // Explicit weights-only restarts progress/moments rather than inheriting
    // the source checkpoint's step. The new initial checkpoint contains
    // exactly the source weight bytes with a fresh optimizer.
    let fresh = root.join("weights-only");
    success(nst(
        "resume",
        &config,
        &train,
        &val,
        &fresh,
        Some(&split_path),
        &["--weights-only", "--stop-at-step", "1"],
    ));
    let new_initial = TrainingCheckpoint::load(fresh.join("checkpoints/initial.nsk")).unwrap();
    assert_eq!(new_initial.model_state, mid.model_state);
    assert_eq!(new_initial.progress.global_step, 0);
    assert_eq!(new_initial.progress.scheduler_step, 0);
    assert_eq!(new_initial.optimizer_state.global_step, 0);
    assert!(new_initial.optimizer_state.params.is_empty());
    assert_eq!(new_initial.progress.cursor.batch_idx, 0);
    assert_eq!(fs::read(split_path).unwrap(), before);
}
