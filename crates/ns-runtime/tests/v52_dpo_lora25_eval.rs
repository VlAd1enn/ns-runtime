//! Independent, native CPU read-only evaluation of the distinct 25M LoRA-DPO study.
use ns_core::{BackendKind, GenerationConfig, RuntimeConfig};
use ns_runtime::{Model, Session};
use ns_tokenizer::{END_ID, EOS_ID, SYSTEM_ID, USER_ID};
use std::collections::BTreeSet;
use std::path::Path;

const TRAIN: [&str; 4] = [
    "0042c8bd29c0eb86261c",
    "0099b5f83bf975167444",
    "09743847b63458c9b325",
    "131f801eeccc83ec62f2",
];
const HELDOUT: [&str; 4] = [
    "000c50edba40af7d3ffc",
    "02571e1c314a312cd498",
    "00ed7db36db7e5e8938c",
    "0122ade7157a5b6f6d88",
];

fn nll(logits: &[f32], target: u32) -> f64 {
    assert_eq!(logits.len(), 8192);
    assert!(logits.iter().all(|v| v.is_finite()));
    let peak = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mass = logits
        .iter()
        .map(|&x| (f64::from(x) - peak).exp())
        .sum::<f64>();
    peak + mass.ln() - f64::from(logits[target as usize])
}
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}
#[test]
fn independent_float64_score_boundaries() {
    assert!((nll(&[10000.; 8192], 27) - (8192f64).ln()).abs() < 1e-10);
    assert_eq!(softplus(0.), 2f64.ln());
    assert_eq!(softplus(10000.), 10000.);
    assert_eq!(softplus(-10000.), 0.);
}
fn response(session: &mut Session, prompt: &[u32], target: &[u32]) -> (Vec<f64>, u32) {
    let mut prefix = prompt.to_vec();
    let mut result = Vec::new();
    let mut first = 0;
    for (i, &id) in target.iter().enumerate() {
        let logits = session.forward_logits(&prefix).unwrap();
        result.push(nll(logits, id));
        if i == 0 {
            first = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
        }
        prefix.push(id);
    }
    (result, first)
}
struct RowScore {
    margin: f64,
    preferred_nll: f64,
    positive_first_nll: f64,
    first_correct: bool,
    full_correct: bool,
    shared_first_token: bool,
}
fn eval(root: &Path, weights: &Path, variant: &str) -> Vec<Vec<RowScore>> {
    assert_eq!(weights.metadata().unwrap().len(), 100_707_884);
    let tokenizer = root.join("../rust-ai-5m/releases/RustAI-25M-v2.5-Chat/tokenizer.bin");
    assert_eq!(tokenizer.metadata().unwrap().len(), 165_066);
    let model = Model::load_with_tokenizer(
        weights,
        tokenizer,
        RuntimeConfig {
            backend: BackendKind::CpuSimd,
            num_threads: Some(1),
            max_memory_bytes: Some(512 * 1024 * 1024),
            max_context_override: Some(128),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(model.info().param_count, 25_176_960);
    assert_eq!(model.config(), &ns_nn_preset());
    assert_eq!(model.tokenizer().kind_name(), "R5TK-ByteBPE");
    assert_eq!(model.tokenizer().vocab_size(), 8192);
    let mut session = Session::new(&model).unwrap();
    let mut seen = BTreeSet::new();
    let mut splits = Vec::new();
    for (split, ids, families) in [
        ("train", TRAIN, ["remainder", "array_max"]),
        ("heldout", HELDOUT, ["gcd", "boolean_xor"]),
    ] {
        let file = root.join(format!(
            "experiments/phase_v2_reasoning/dpo_lora25_numeric_seed53000/{split}_audit.tsv"
        ));
        assert!(file.metadata().unwrap().len() <= 12_288);
        let text = std::fs::read_to_string(file).unwrap();
        assert_eq!(text.lines().count(), 4);
        let mut scores = Vec::new();
        for (i, (line, uid)) in text.lines().zip(ids).enumerate() {
            let c: Vec<_> = line.split('\t').collect();
            assert_eq!(c.len(), 8);
            assert_eq!(c[0], uid);
            assert_eq!(c[1], families[i / 2]);
            let (p, stops) =
                model
                    .tokenizer()
                    .build_chat_prompt(Some("Give only the integer."), &[], c[4], 128);
            let parse = |s: &str| {
                s.split_whitespace()
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(p, parse(c[5]));
            assert!(seen.insert(p.clone()));
            assert_eq!(stops, [END_ID, EOS_ID, USER_ID, SYSTEM_ID]);
            let response_ids = |s: &str| {
                let mut v = model.tokenizer().encode(&format!("{s}\n"));
                v.push(END_ID);
                v
            };
            let pos = response_ids(c[2]);
            let neg = response_ids(c[3]);
            assert_eq!(pos, parse(c[6]));
            assert_eq!(neg, parse(c[7]));
            assert_ne!(pos, neg);
            assert_eq!(pos.len(), neg.len());
            assert!(p.len() + pos.len() <= 64);
            let (pl, first) = response(&mut session, &p, &pos);
            let (nl, again) = response(&mut session, &p, &neg);
            assert_eq!(first, again);
            let p_sum = -pl.iter().sum::<f64>();
            let n_sum = -nl.iter().sum::<f64>();
            session.reset();
            let reply = session
                .generate_from_token_ids(
                    &p,
                    &stops,
                    Vec::new(),
                    &GenerationConfig::greedy(8),
                    None,
                    &mut |_| true,
                )
                .unwrap();
            assert!(!reply.cancelled);
            let full = reply.text.trim_matches(|c: char| c.is_ascii_whitespace()) == c[2];
            println!(
                "DPO25_LORA_EVAL\t{variant}\t{split}\t{uid}\t{}\t{}\t{}\t{p_sum:.12}\t{n_sum:.12}\t{first}\t{}\t{full}\t{}\t{}\t{pl:?}\t{nl:?}\t{:?}\t{:?}",
                c[1],
                c[2],
                c[3],
                first == pos[0],
                pos[0] == neg[0],
                reply.eos_stopped,
                reply.token_ids,
                reply.text
            );
            scores.push(RowScore {
                margin: p_sum - n_sum,
                preferred_nll: -p_sum / pos.len() as f64,
                positive_first_nll: pl[0],
                first_correct: first == pos[0],
                full_correct: full,
                shared_first_token: pos[0] == neg[0],
            });
        }
        let avg = |f: fn(&RowScore) -> f64| scores.iter().map(f).sum::<f64>() / 4.;
        println!(
            "DPO25_LORA_SUMMARY\t{variant}\t{split}\t{}\t{}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{}\t{}\t{}",
            scores.iter().filter(|s| s.margin > 0.).count(),
            scores.iter().filter(|s| s.margin == 0.).count(),
            avg(|s| s.margin),
            avg(|s| softplus(-s.margin)),
            avg(|s| s.positive_first_nll),
            avg(|s| s.preferred_nll),
            scores.iter().filter(|s| s.first_correct).count(),
            scores.iter().filter(|s| s.full_correct).count(),
            scores.iter().filter(|s| s.shared_first_token).count()
        );
        splits.push(scores);
    }
    splits
}
// Independent exact header expectation; no dependency on the training crate/preset.
fn ns_nn_preset() -> ns_core::ModelConfig {
    ns_core::ModelConfig {
        architecture: ns_core::ModelArchitecture::RustAi,
        vocab_size: 8192,
        d_model: 384,
        n_layers: 14,
        n_heads: 6,
        n_kv_heads: 2,
        d_ff: 1024,
        max_seq_len: 1024,
        rope_theta: 50_000.,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..Default::default()
    }
}
#[test]
#[ignore = "fixed local original + separate 25M merged native artifact; central lane required"]
fn paired_original_merged25() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let a = eval(
        &root,
        &root.join("../rust-ai-5m/releases/RustAI-25M-v2.5-Chat/rust_ai_25m_v25_chat.bin"),
        "original",
    );
    let b = eval(
        &root,
        &root.join("training_runs/v52_stage_c_dpo_lora_numeric_seed53000/merged.bin"),
        "merged",
    );
    for (i, split) in ["train", "heldout"].iter().enumerate() {
        let shifts: Vec<_> = a[i]
            .iter()
            .zip(&b[i])
            .map(|(r, p)| p.margin - r.margin)
            .collect();
        println!(
            "DPO25_LORA_PAIRED\t{split}\t{}\t{:.12}\t{:.12}",
            shifts.iter().filter(|&&s| s > 0.).count(),
            shifts.iter().sum::<f64>() / 4.,
            shifts.iter().map(|&s| softplus(-0.1 * s)).sum::<f64>() / 4.
        );
    }
}
