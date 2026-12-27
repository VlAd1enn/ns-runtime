//! Actual native nst process restart from a bounded immutable CPT snapshot.
use ns_checkpoint::TrainingCheckpoint;
use ns_data::BinaryTokenDataset;
use ns_train::{Trainer, TrainingConfig};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let parent = std::env::temp_dir().canonicalize().unwrap();
        let path = parent.join(format!(
            "ns_exact_cpt_cli_{}_{}",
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
                .starts_with("ns_exact_cpt_cli_")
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
    command
        .args([mode, "--preset", "tiny", "--config"])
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

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn denied(output: Output, destination: &Path, marker: &str) {
    assert!(
        !output.status.success(),
        "unexpected success: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains(marker), "{message}");
    assert!(!destination.exists());
}

fn raw_tokens(count: usize, offset: usize) -> Vec<u8> {
    (0..count)
        .map(|i| (1 + (i * 13 + offset) % 70) as u16)
        .flat_map(u16::to_le_bytes)
        .collect()
}

#[test]
fn exact_cpt_cli_preserves_weights_schedule_cursor_and_bound_snapshot() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let config = root.join("run.toml");
    fs::write(
        &config,
        r#"
backend = "cpu"
precision = "fp32"
exact_resume = true
is_sft = false
max_steps = 4
epochs = 2
micro_batch_size = 2
grad_accum_steps = 2
seq_len = 8
max_lr = 0.001
min_lr = 0.0001
warmup_steps = 1
lr_schedule = "cosine_with_warmup"
seed = 53124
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
    // 11 full chunks + 3 unused raw tokens. With microbatch=2 there are
    // 5 complete microbatches, one omitted shuffled chunk, and a short
    // last GA window (2,2,1). Validation includes its own unused tail.
    let train = root.join("train.bin");
    let train_bytes = raw_tokens(11 * 8 + 1 + 3, 0);
    fs::write(&train, &train_bytes).unwrap();
    let val = root.join("val.bin");
    let val_bytes = raw_tokens(5 * 8 + 1 + 2, 9);
    fs::write(&val, &val_bytes).unwrap();
    let full = root.join("full");
    let split = root.join("split");
    let resumed = root.join("resumed");
    let log = success(nst("pretrain", &config, &train, &val, &full, None, &[]));
    assert!(log.contains(
        "3 unused tail tokens, 1 complete chunks omitted by incomplete microbatch per epoch"
    ));
    assert!(log.contains(
        "evaluating 1 complete microbatches, 2 unused tail tokens, 1 complete chunks omitted"
    ));
    // A successful CLI admission must not change math, the exact-resume
    // contract or checkpoint bytes relative to the run without a budget.
    let split_log = success(nst(
        "pretrain",
        &config,
        &train,
        &val,
        &split,
        None,
        &["--stop-at-step", "1", "--ram-budget", "512MiB"],
    ));
    assert!(split_log.contains("estimated_ram_bytes="));
    let split_checkpoint = split.join("checkpoints/latest.nsk");
    let mid_bytes = fs::read(&split_checkpoint).unwrap();
    assert_eq!(&mid_bytes[4..8], &3u32.to_le_bytes());
    assert_eq!(
        mid_bytes,
        fs::read(full.join("checkpoints/step_000001.nsk")).unwrap()
    );
    let mid = TrainingCheckpoint::load(&split_checkpoint).unwrap();
    let mut resolved = TrainingConfig::from_toml_file(&config).unwrap();
    resolved.model_config = mid.config.clone();
    let mapped = BinaryTokenDataset::open(&train, 8, 256).unwrap();
    assert!(Trainer::exact_cpt_batches(&resolved, &mapped, false).is_err());
    let snapshot = BinaryTokenDataset::load_exact_snapshot(&train, 8, 256).unwrap();
    assert_eq!(
        Trainer::exact_cpt_batches(&resolved, &snapshot, false).unwrap(),
        5
    );
    drop(mapped);
    drop(snapshot);
    let contract = mid.progress.resume_contract.as_deref().unwrap();
    assert!(contract.starts_with("ns-exact-cpt-cpu-v1\n"));
    assert!(contract.contains("horizon=4"));
    assert!(contract.contains("batches_per_epoch=5;validation_batches=1"));
    assert_eq!(mid.progress.global_step, 1);
    assert_eq!(
        (mid.progress.cursor.epoch, mid.progress.cursor.batch_idx),
        (0, 2)
    );
    denied(
        nst(
            "resume",
            &config,
            &train,
            &val,
            &resumed,
            Some(&split_checkpoint),
            &["--ram-budget", "256MiB"],
        ),
        &resumed,
        "RAM budget admission refused",
    );
    let resume_log = success(nst(
        "resume",
        &config,
        &train,
        &val,
        &resumed,
        Some(&split_checkpoint),
        &["--ram-budget", "512MiB"],
    ));
    assert!(resume_log.contains(&format!("input_file_bytes={}", mid_bytes.len())));
    let last = resumed.join("checkpoints/latest.nsk");
    assert_eq!(
        fs::read(full.join("checkpoints/latest.nsk")).unwrap(),
        fs::read(&last).unwrap()
    );
    let last = TrainingCheckpoint::load(last).unwrap();
    assert_eq!(last.progress.global_step, 4);
    assert_eq!(last.progress.scheduler_step, 4);
    assert_eq!(last.progress.attempted_steps, 4);
    assert_eq!(
        (
            last.progress.cursor.epoch,
            last.progress.cursor.batch_idx,
            last.progress.cursor.seed
        ),
        (1, 2, 53124)
    );
    assert_eq!(last.progress.tokens_seen, 112);
    assert_eq!(last.progress.supervised_tokens_seen, 112);
    assert_ne!(
        last.progress.current_lr.to_bits(),
        mid.progress.current_lr.to_bits()
    );
    assert!(last.progress.best_val_loss.is_finite());

    // Even an unused source-tail mutation is a distinct immutable snapshot.
    for (name, token_index) in [
        ("changed-consumed", 0),
        ("changed-tail", train_bytes.len() / 2 - 1),
    ] {
        let changed = root.join(format!("{name}.bin"));
        let mut bytes = train_bytes.clone();
        bytes[token_index * 2..token_index * 2 + 2].copy_from_slice(&99u16.to_le_bytes());
        fs::write(&changed, bytes).unwrap();
        let output = root.join(name);
        denied(
            nst(
                "resume",
                &config,
                &changed,
                &val,
                &output,
                Some(&split_checkpoint),
                &[],
            ),
            &output,
            "contract mismatch",
        );
    }
    let bad_val = root.join("changed-val-tail.bin");
    let mut bytes = val_bytes.clone();
    bytes[val_bytes.len() - 2..].copy_from_slice(&99u16.to_le_bytes());
    fs::write(&bad_val, bytes).unwrap();
    let output = root.join("changed-val");
    denied(
        nst(
            "resume",
            &config,
            &train,
            &bad_val,
            &output,
            Some(&split_checkpoint),
            &[],
        ),
        &output,
        "contract mismatch",
    );

    // Invalid raw token anywhere (even an unused tail) must fail rather than
    // legacy modulo coercion. No exact checkpoint or output may be created.
    let invalid = root.join("invalid.bin");
    let mut bytes = train_bytes.clone();
    bytes[train_bytes.len() - 2..].copy_from_slice(&65535u16.to_le_bytes());
    fs::write(&invalid, bytes).unwrap();
    let output = root.join("bad-token");
    denied(
        nst(
            "resume",
            &config,
            &invalid,
            &val,
            &output,
            Some(&split_checkpoint),
            &[],
        ),
        &output,
        "token",
    );

    for (name, flag, value) in [
        ("bad-lr", "--lr", "0.002"),
        ("bad-seed", "--seed", "99"),
        ("bad-horizon", "--max-steps", "5"),
        ("bad-dropout", "--dropout", "0.1"),
        ("bad-optimizer", "--optimizer", "adamw8"),
    ] {
        let output = root.join(name);
        denied(
            nst(
                "resume",
                &config,
                &train,
                &val,
                &output,
                Some(&split_checkpoint),
                &[flag, value],
            ),
            &output,
            "exact",
        );
    }

    // A valid SFT dataset/config cannot be substituted for an exact CPT
    // checkpoint; distinct domains are enforced even with compatible model.
    let sft = root.join("train.jsonl");
    let sft_val = root.join("val.jsonl");
    let rows = (0..5)
        .map(|i| {
            format!(
                r#"{{"input_ids":[1,{},7,8,2],"labels":[-100,-100,7,8,2]}}"#,
                10 + i
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&sft, &rows).unwrap();
    fs::write(&sft_val, &rows).unwrap();
    let output = root.join("bad-mode");
    denied(
        nst(
            "resume",
            &config,
            &sft,
            &sft_val,
            &output,
            Some(&split_checkpoint),
            &[],
        ),
        &output,
        "contract mismatch",
    );

    assert_eq!(fs::read(&split_checkpoint).unwrap(), mid_bytes);
    assert_eq!(fs::read(&train).unwrap(), train_bytes);
    assert_eq!(fs::read(&val).unwrap(), val_bytes);
}

#[test]
fn ordinary_cpt_rejects_bad_inputs_before_output_and_preserves_cpu_dropout() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let config = root.join("run.toml");
    fs::write(
        &config,
        r#"
backend = "cpu"
precision = "fp32"
max_steps = 1
micro_batch_size = 1
grad_accum_steps = 1
seq_len = 8
save_epoch_checkpoints = false
"#,
    )
    .unwrap();
    let train = root.join("train.bin");
    let invalid = root.join("invalid.bin");
    let out = root.join("run");
    let mut tokens = raw_tokens(12, 0);
    fs::write(&train, &tokens).unwrap();
    tokens[22..].copy_from_slice(&256u16.to_le_bytes());
    fs::write(&invalid, tokens).unwrap();
    for (a, b) in [(&train, &invalid), (&invalid, &train)] {
        denied(
            nst("pretrain", &config, a, b, &out, None, &[]),
            &out,
            "token 256 at index 11 outside vocabulary 256",
        );
    }
    let missing = root.join("missing.bin");
    let checkpoint = root.join("missing.nsk");
    // A missing model, dataset or checkpoint must not mask early refusals.
    let budget = ["--ram-budget", "1MiB"];
    let cuda = ["--backend", "cuda", "--dropout", "0.2"];
    for (flags, reason) in [
        (budget.as_slice(), "RAM budget"),
        (
            cuda.as_slice(),
            "CUDA training does not support nonzero dropout",
        ),
    ] {
        denied(
            nst("pretrain", &config, &missing, &train, &out, None, flags),
            &out,
            reason,
        );
        denied(
            nst(
                "resume",
                &config,
                &missing,
                &train,
                &out,
                Some(&checkpoint),
                flags,
            ),
            &out,
            reason,
        );
    }
    for (flags, reason) in [
        (
            vec!["--ram-budget", "256MiB"],
            "RAM budget admission refused",
        ),
        (
            vec!["--ram-budget", "1GiB", "--optimizer", "adamw8"],
            "RAM budget",
        ),
        (
            vec!["--ram-budget", "1GiB", "--ram-budget", "1"],
            "duplicate",
        ),
        (vec!["--dropout", "0", "--dropout", "0.3"], "duplicate"),
        (vec!["--dropout"], "requires a value"),
        (vec!["--ram-budget"], "requires a value"),
        (vec!["--ram-budget", "1e300GiB"], "byte budget"),
        (vec!["--ram-budget", "0"], "byte budget"),
    ] {
        denied(
            nst("pretrain", &config, &train, &train, &out, None, &flags),
            &out,
            reason,
        );
    }
    let log = success(nst(
        "pretrain",
        &config,
        &train,
        &train,
        &out,
        None,
        &["--ram-budget", "512MiB", "--dropout", "0.1"],
    ));
    assert!(log.contains("estimated_ram_bytes="));
    let checkpoint = TrainingCheckpoint::load(out.join("checkpoints/latest.nsk")).unwrap();
    assert_eq!(checkpoint.progress.global_step, 1);
    assert!(checkpoint.progress.last_train_loss.is_finite());
}

#[test]
fn auto_dropout_matches_actual_backend_and_direct_constructors_cannot_ignore_budgets() {
    use ns_nn::CausalLanguageModel;
    use ns_train::{CpuTransformerTrainer, TrainBackend};
    let mut cfg = TrainingConfig {
        model_config: ns_core::ModelConfig {
            vocab_size: 16,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 16,
            max_seq_len: 8,
            ..Default::default()
        },
        seq_len: 8,
        ..Default::default()
    };
    let resolved = Trainer::preflight_configuration(&cfg).unwrap();
    cfg.dropout = 0.1;
    let auto = Trainer::preflight_configuration(&cfg);
    if resolved == TrainBackend::Cuda {
        assert!(auto.unwrap_err().to_string().contains("dropout"));
    } else {
        assert_eq!(auto.unwrap(), TrainBackend::Cpu);
    }
    let model = CausalLanguageModel::new(cfg.model_config.clone(), cfg.dropout, 17).unwrap();
    cfg.dropout = 0.;
    #[cfg(feature = "cuda")]
    {
        let refusal =
            ns_train::CudaTransformerTrainer::from_model(&model, cfg.clone(), 1).unwrap_err();
        assert!(
            refusal
                .to_string()
                .contains("dropout in the supplied model")
        );
    }
    cfg.backend = TrainBackend::Cpu;
    cfg.ram_budget_bytes = Some(1);
    assert!(Trainer::preflight_configuration(&cfg).is_err());
    assert!(CpuTransformerTrainer::new(model, cfg, 1).is_err());
}
