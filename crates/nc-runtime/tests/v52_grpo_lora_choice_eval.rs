//! Independent native read-only evaluation of two-action GRPO adapter study.
//! Conditional expected reward/greedy and *unconstrained* greedy are separate.
use nc_core::{BackendKind, GenerationConfig, RuntimeConfig};
use nc_runtime::{Model, Session};
use nc_tokenizer::{END_ID, EOS_ID, SYSTEM_ID, USER_ID};
use std::collections::BTreeSet;
use std::path::Path;

const TRAIN: [&str; 8] = [
    "15043ec45c16e016c9c0c516",
    "1a59877b82d67476fa63614a",
    "2142f4d3baff5878f9cd3fb7",
    "2985a51c27e60d9ea336e863",
    "0d90b5ac04a8db61500de9f3",
    "0faf95bed1a361af8c4e461e",
    "1076189fc0033f737f89adda",
    "1852672cf934086a0ce72522",
];
const HELDOUT: [&str; 8] = [
    "12e9a97edef06610d60f35ab",
    "17fd5ab8d3e8c654a1ccc4e3",
    "1a17183dabca266c1cccd5de",
    "1b91a6dfb11dc9568b8249c0",
    "291d91304a3d32054094f3f7",
    "29fa81f1a8b5e8bf19e918ec",
    "2bfece9173a42c829860489b",
    "2c64e705d9cf10695bd1c043",
];

fn choice_logp(logits: [f32; 2]) -> [f64; 2] {
    assert!(logits.iter().all(|v| v.is_finite()));
    let m = f64::from(logits[0].max(logits[1]));
    let den = logits
        .iter()
        .map(|&v| (f64::from(v) - m).exp())
        .sum::<f64>()
        .ln();
    logits.map(|v| f64::from(v) - m - den)
}
fn full_nll(logits: &[f32], id: u32) -> f64 {
    assert_eq!(logits.len(), 4096);
    assert!(logits.iter().all(|v| v.is_finite()));
    let m = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let den = logits
        .iter()
        .map(|&v| (f64::from(v) - m).exp())
        .sum::<f64>()
        .ln();
    m + den - f64::from(logits[id as usize])
}
#[test]
fn independent_choice_normalization() {
    let p = choice_logp([10000., 10000.]);
    assert_eq!(p, [-2f64.ln(); 2]);
    assert!((full_nll(&[10000.; 4096], 18) - (4096f64).ln()).abs() < 1e-10);
    let p = choice_logp([1., -1.]);
    assert!((p.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-12);
}

struct Score {
    expected: f64,
    nll: f64,
    full_nll: f64,
    restricted: bool,
    first: bool,
    full: bool,
}
fn eval(root: &Path, weights: &Path, variant: &str) -> Vec<Vec<Score>> {
    assert_eq!(weights.metadata().unwrap().len(), 20_119_340);
    let tok = root.join("../rust-ai-5m/releases/v1-65m-tokens/tokenizer.bin");
    assert_eq!(tok.metadata().unwrap().len(), 76_951);
    let model = Model::load_with_tokenizer(
        weights,
        tok,
        RuntimeConfig {
            backend: BackendKind::CpuSimd,
            num_threads: Some(1),
            max_memory_bytes: Some(256 * 1024 * 1024),
            max_context_override: Some(512),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(model.info().param_count, 5_029_824);
    assert_eq!(model.tokenizer().kind_name(), "R5TK-ByteBPE");
    assert_eq!(model.tokenizer().vocab_size(), 4096);
    let mut session = Session::new(&model).unwrap();
    let mut seen = BTreeSet::new();
    let mut splits = Vec::new();
    for (split, ids, families, cap) in [
        ("train", TRAIN, ["stack", "swap"], 128),
        ("heldout", HELDOUT, ["ring", "transaction"], 224),
    ] {
        let file = root.join(format!(
            "experiments/phase_v2_reasoning/grpo_lora_choice_seed52980/{split}_audit.tsv"
        ));
        assert!(file.metadata().unwrap().len() <= 20_480);
        let text = std::fs::read_to_string(file).unwrap();
        assert_eq!(text.lines().count(), 8);
        let mut scores = Vec::new();
        for (i, (line, uid)) in text.lines().zip(ids).enumerate() {
            let c: Vec<_> = line.split('\t').collect();
            assert_eq!(c.len(), 10);
            assert_eq!(c[0], uid);
            assert_eq!(c[1], families[i / 4]);
            let (p, stops) = model.tokenizer().build_chat_prompt(
                Some("Reply with one digit only."),
                &[],
                c[6],
                512,
            );
            let parse = |s: &str| {
                s.split_whitespace()
                    .map(|x| x.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(p, parse(c[7]));
            assert!(seen.insert(p.clone()) && p.len() < cap);
            assert_eq!(stops, [END_ID, EOS_ID, USER_ID, SYSTEM_ID]);
            let actions: [u32; 2] = parse(c[8]).try_into().unwrap();
            assert_ne!(actions[0], actions[1]);
            assert_eq!(model.tokenizer().encode(c[3]), [actions[0]]);
            assert_eq!(model.tokenizer().encode(c[4]), [actions[1]]);
            let correct: u32 = c[9].parse().unwrap();
            assert_eq!(model.tokenizer().encode(c[2]), [correct]);
            assert!(actions.contains(&correct));
            let idx = usize::from(actions[1] == correct);
            let logits = session.forward_logits(&p).unwrap();
            let raw = actions.map(|t| logits[t as usize]);
            let lp = choice_logp(raw);
            let expected = lp[idx].exp();
            let restricted = actions[usize::from(raw[1] > raw[0])] == correct;
            let firstid = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let unrestricted_nll = full_nll(logits, correct);
            session.reset();
            let r = session
                .generate_from_token_ids(
                    &p,
                    &stops,
                    Vec::new(),
                    &GenerationConfig::greedy(8),
                    None,
                    &mut |_| true,
                )
                .unwrap();
            assert!(!r.cancelled);
            let full = r.text.trim_matches(|v: char| v.is_ascii_whitespace()) == c[2];
            println!(
                "CHOICE_EVAL\t{variant}\t{split}\t{uid}\t{}\t{}\t{actions:?}\t{correct}\t{raw:?}\t{lp:?}\t{expected:.12}\t{restricted}\t{firstid}\t{}\t{unrestricted_nll:.12}\t{full}\t{}\t{:?}\t{:?}",
                c[1],
                c[2],
                firstid == correct,
                r.eos_stopped,
                r.token_ids,
                r.text
            );
            scores.push(Score {
                expected,
                nll: -lp[idx],
                full_nll: unrestricted_nll,
                restricted,
                first: firstid == correct,
                full,
            });
        }
        let avg = |f: fn(&Score) -> f64| scores.iter().map(f).sum::<f64>() / 8.;
        println!(
            "CHOICE_EVAL_SUMMARY\t{variant}\t{split}\t{:.12}\t{:.12}\t{}\t{:.12}\t{}\t{}",
            avg(|s| s.expected),
            avg(|s| s.nll),
            scores.iter().filter(|s| s.restricted).count(),
            avg(|s| s.full_nll),
            scores.iter().filter(|s| s.first).count(),
            scores.iter().filter(|s| s.full).count()
        );
        splits.push(scores);
    }
    splits
}
#[test]
#[ignore = "fixed local original + separate merged GRPO-choice artifact, central lane required"]
fn paired_original_merged_choice() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let a = eval(
        &root,
        &root.join("../rust-ai-5m/releases/v1-65m-tokens/rust_ai_5m.bin"),
        "original",
    );
    let b = eval(
        &root,
        &root.join("training_runs/v52_stage_b_grpo_lora_choice_seed52980/merged.bin"),
        "merged",
    );
    for (i, split) in ["train", "heldout"].iter().enumerate() {
        let changes: Vec<_> = a[i]
            .iter()
            .zip(&b[i])
            .map(|(x, y)| y.expected - x.expected)
            .collect();
        println!(
            "CHOICE_EVAL_PAIRED\t{split}\t{}\t{:.12}",
            changes.iter().filter(|&&d| d > 0.).count(),
            changes.iter().sum::<f64>() / 8.
        );
    }
}
