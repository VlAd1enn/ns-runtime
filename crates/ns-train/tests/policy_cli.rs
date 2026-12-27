use ns_checkpoint::TrainingCheckpoint;
use ns_train::policy_trainer::RolloutConfig;
use ns_train::prelude::*;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "nst-policy-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&path).unwrap();
    path
}
fn nst(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nst"))
        .args(args)
        .output()
        .unwrap()
}
fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn cli_dpo_real_update_new_snapshot_and_no_clobber() {
    let d = dir();
    let data = d.join("pairs.tsv");
    fs::write(&data, "1 2\t3 0\t4 0\n").unwrap();
    let outdir = d.join("run");
    let run_args = [
        "policy",
        "--mode",
        "dpo",
        "--data",
        data.to_str().unwrap(),
        "--steps",
        "1",
        "--preset",
        "micro",
        "--seed",
        "7",
        "--lr",
        "0.01",
        "--beta",
        "1",
        "--output-dir",
        outdir.to_str().unwrap(),
    ];
    let out = success(nst(&run_args));
    assert!(
        out.contains("applied=true") && out.contains("completed attempts=1 updates=1"),
        "{out}"
    );
    let ckpt = outdir.join("policy.nsk");
    let saved = TrainingCheckpoint::load(&ckpt).unwrap();
    assert_eq!(saved.progress.global_step, 1);
    let bytes = fs::read(&ckpt).unwrap();
    let refused = nst(&run_args);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("must not exist"));
    assert_eq!(fs::read(&ckpt).unwrap(), bytes);
    // Initial weights are usable via a separate bounded policy run; the
    // original checkpoint remains byte-identical.
    let resumed = success(nst(&[
        "policy",
        "--mode",
        "dpo",
        "--data",
        data.to_str().unwrap(),
        "--steps",
        "1",
        "--init-weights",
        ckpt.to_str().unwrap(),
        "--seed",
        "7",
        "--lr",
        "0.01",
    ]));
    assert!(
        resumed.contains("completed attempts=1 updates=1")
            && resumed.contains("no checkpoint written")
    );
    assert_eq!(fs::read(&ckpt).unwrap(), bytes);
    // Remove only this test's own explicitly created files/directories.
    fs::remove_file(&ckpt).unwrap();
    fs::remove_dir(&outdir).unwrap();
    fs::remove_file(&data).unwrap();
    fs::remove_dir(&d).unwrap();
}

#[test]
fn cli_grpo_runs_real_rollouts_and_optimizer() {
    let d = dir();
    let data = d.join("verified.tsv");
    let m = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 8,
        d_model: 8,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 16,
        max_seq_len: 12,
        ..ModelConfig::default()
    };
    let model = CausalLanguageModel::new(m.clone(), 0., 7).unwrap();
    let mut trainer = CpuTransformerTrainer::new(
        model,
        TrainingConfig {
            model_config: m,
            ..TrainingConfig::default()
        },
        1,
    )
    .unwrap();
    // Choose a deterministic completed known-answer fixture to ensure a mixed
    // group; this is a mechanics test, not a held-out reasoning benchmark.
    let group = trainer
        .rollout_exact(
            &[1, 2],
            &[1],
            RolloutConfig {
                candidates: 64,
                max_new_tokens: 4,
                eos: 0,
                seed: 7,
            },
            None,
        )
        .unwrap();
    let good = group
        .rollouts()
        .iter()
        .find(|r| r.ended() && r.tokens().len() > 1)
        .unwrap();
    let answer = good.tokens()[..good.tokens().len() - 1]
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(&data, format!("1 2\t{answer}\n")).unwrap();
    let args = [
        "policy",
        "--mode",
        "grpo",
        "--data",
        data.to_str().unwrap(),
        "--steps",
        "1",
        "--preset",
        "micro",
        "--seed",
        "7",
        "--lr",
        "0.01",
        "--eos",
        "0",
        "--candidates",
        "64",
        "--max-new",
        "4",
    ];
    let out = success(nst(&args));
    assert!(
        out.contains("mean_reward=") && out.contains("applied=true"),
        "{out}"
    );
    assert!(
        out.contains("completed attempts=1 updates=1") && out.contains("no checkpoint written"),
        "{out}"
    );
    assert!(out.contains("sampled_kl=not_measured"), "{out}");
    let mut args_with_kl = args.to_vec();
    args_with_kl.extend(["--monitor-kl", "true"]);
    let monitored = success(nst(&args_with_kl));
    let kl = monitored
        .split_whitespace()
        .find_map(|s| s.strip_prefix("sampled_kl="))
        .unwrap()
        .parse::<f64>()
        .unwrap();
    // At initialization the reference equals the policy. Score monitoring
    // alone does not change any field in the optimizer's update.
    assert_eq!(kl, 0.0);
    assert_eq!(
        out.lines().find(|s| s.starts_with("attempt=")).unwrap(),
        monitored
            .lines()
            .find(|s| s.starts_with("attempt="))
            .unwrap()
    );
    assert!(monitored.contains("candidates=64") && monitored.contains("reward_std="));
    let mut sft = args;
    sft[2] = "rejection-sft";
    let out = success(nst(&sft));
    assert!(
        out.contains("no_accepted=0 optimizer_attempts=1 updates=1")
            && out.contains("applied=true"),
        "{out}"
    );
    // At most 64 sampled completions cannot cover all 343 references.
    let absent = (1..8)
        .flat_map(|x| (1..8).flat_map(move |y| (1..8).map(move |z| [x, y, z])))
        .find(|a| {
            group
                .rollouts()
                .iter()
                .all(|r| !(r.ended() && r.tokens() == [a[0], a[1], a[2], 0]))
        })
        .unwrap();
    fs::write(
        &data,
        format!("1 2\t{} {} {}\n", absent[0], absent[1], absent[2]),
    )
    .unwrap();
    let never = d.join("unaccepted");
    let mut sft = sft.to_vec();
    sft.extend(["--output-dir", never.to_str().unwrap()]);
    let out = success(nst(&sft));
    assert!(
        out.contains("no_accepted=1 optimizer_attempts=0 updates=0")
            && out.contains("no checkpoint written"),
        "{out}"
    );
    assert!(!never.exists());
    fs::remove_file(&data).unwrap();
    fs::remove_dir(d).unwrap();
}

#[test]
fn cli_policy_rejects_bad_data_unknown_flag_and_overbound_before_write() {
    let d = dir();
    let data = d.join("invalid.tsv");
    fs::write(&data, "1 2\t9\t4\n").unwrap();
    let dest = d.join("never-created");
    let common = [
        "policy",
        "--mode",
        "dpo",
        "--data",
        data.to_str().unwrap(),
        "--steps",
        "1",
        "--preset",
        "micro",
        "--output-dir",
        dest.to_str().unwrap(),
    ];
    let out = nst(&common);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("outside vocabulary"));
    assert!(!dest.exists());
    let mut unknown = common.to_vec();
    unknown.extend(["--backend", "cuda"]);
    assert!(!nst(&unknown).status.success());
    let mut over = common;
    over[6] = "33";
    assert!(!nst(&over).status.success());
    assert!(!dest.exists());
    fs::remove_file(&data).unwrap();
    fs::remove_dir(d).unwrap();
}

#[test]
fn cli_rejection_dpo_real_pair_updates_and_missing_class_skips() {
    let d = dir();
    let data = d.join("rejection.tsv");
    let m = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 8,
        d_model: 8,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 16,
        max_seq_len: 12,
        ..ModelConfig::default()
    };
    let model = CausalLanguageModel::new(m.clone(), 0., 7).unwrap();
    let mut trainer = CpuTransformerTrainer::new(
        model,
        TrainingConfig {
            model_config: m,
            ..TrainingConfig::default()
        },
        1,
    )
    .unwrap();
    let prompt = [1, 2];
    let group = trainer
        .rollout_exact(
            &prompt,
            &[1],
            RolloutConfig {
                candidates: 64,
                max_new_tokens: 4,
                eos: 0,
                seed: 7,
            },
            None,
        )
        .unwrap();
    let candidate = group
        .rollouts()
        .iter()
        .find(|r| r.ended() && r.tokens().len() > 1)
        .unwrap();
    assert!(
        group
            .rollouts()
            .iter()
            .any(|r| r.ended() && r.tokens() != candidate.tokens())
    );
    let answer = candidate.tokens()[..candidate.tokens().len() - 1]
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(&data, format!("1 2\t{answer}\n")).unwrap();
    let out = success(nst(&[
        "policy",
        "--mode",
        "rejection-dpo",
        "--data",
        data.to_str().unwrap(),
        "--steps",
        "1",
        "--preset",
        "micro",
        "--seed",
        "7",
        "--lr",
        "0.01",
        "--beta",
        "1",
        "--eos",
        "0",
        "--candidates",
        "64",
        "--max-new",
        "4",
    ]));
    assert!(
        out.contains("pair_found=true") && out.contains("applied=true"),
        "{out}"
    );
    assert!(
        out.contains("completed rollout_groups=1 missing_pairs=0 optimizer_attempts=1 updates=1"),
        "{out}"
    );
    let missing_data = d.join("missing.tsv");
    let group = trainer
        .rollout_exact(
            &prompt,
            &[1],
            RolloutConfig {
                candidates: 2,
                max_new_tokens: 2,
                eos: 0,
                seed: 7,
            },
            None,
        )
        .unwrap();
    let unused = (1..8)
        .find(|&token| {
            group
                .rollouts()
                .iter()
                .all(|r| !(r.ended() && r.tokens() == [token, 0]))
        })
        .unwrap();
    fs::write(&missing_data, format!("1 2\t{unused}\n")).unwrap();
    let never = d.join("no-pair-output");
    let out = success(nst(&[
        "policy",
        "--mode",
        "rejection-dpo",
        "--data",
        missing_data.to_str().unwrap(),
        "--steps",
        "1",
        "--preset",
        "micro",
        "--seed",
        "7",
        "--eos",
        "0",
        "--candidates",
        "2",
        "--max-new",
        "2",
        "--output-dir",
        never.to_str().unwrap(),
    ]));
    assert!(
        out.contains("pair_found=false")
            && out.contains("missing_pairs=1 optimizer_attempts=0 updates=0"),
        "{out}"
    );
    assert!(out.contains("no checkpoint written: no complete verified preference pair"));
    assert!(!never.exists());
    fs::remove_file(&data).unwrap();
    fs::remove_file(&missing_data).unwrap();
    fs::remove_dir(&d).unwrap();
}
