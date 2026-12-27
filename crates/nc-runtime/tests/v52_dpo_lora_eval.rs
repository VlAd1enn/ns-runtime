//! Independent, native CPU read-only full-vocabulary scoring of the predeclared LoRA-DPO study.
use nc_core::{BackendKind, GenerationConfig, RuntimeConfig};
use nc_runtime::{Model, Session};
use nc_tokenizer::{END_ID, EOS_ID, SYSTEM_ID, USER_ID};
use std::collections::BTreeSet;
use std::path::Path;

const TRAIN: [&str; 8] = [
    "0604ba5f545991ddfa70e364",
    "11b766318b1542626e07ddf8",
    "1283daa76a60d55a6eb5692b",
    "1320e2fcab36472c2788cfdc",
    "0889b5302a4835a94a86382e",
    "0ab816bb656152de6fdeb00f",
    "0b34340fd74a974c94b612d7",
    "0b3d421d256b2b66cc83ea8f",
];
const HELDOUT: [&str; 8] = [
    "0da81176d3b4845f2d1d3645",
    "0dbf111d2d1e85f98fcf4c8e",
    "0e808d959e355496fd53eff7",
    "116f00ebfcc6dd76e5fbbad6",
    "1a6be76900b594f0ecef3cbc",
    "21669f7063bcc35aaa52b5d1",
    "2497f053008ab10357f8bbc9",
    "27c9a1641c54e971af6bfdc0",
];

fn nll(logits: &[f32], target: u32) -> f64 {
    assert_eq!(logits.len(), 4096);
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
fn independent_pair_likelihood_boundaries() {
    assert!((nll(&[10000.; 4096], 18) - (4096f64).ln()).abs() < 1e-10);
    assert_eq!(softplus(0.), 2f64.ln());
    assert_eq!(softplus(10000.), 10000.);
    assert_eq!(softplus(-10000.), 0.);
}

fn response(session: &mut Session, prompt: &[u32], target: &[u32]) -> ([f64; 3], u32) {
    let mut prefix = prompt.to_vec();
    let mut result = [0.; 3];
    let mut first = 0;
    for (i, &id) in target.iter().enumerate() {
        let logits = session.forward_logits(&prefix).unwrap();
        result[i] = nll(logits, id);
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
    digit_nll: f64,
    first_correct: bool,
    full_correct: bool,
}

fn eval(root: &Path, weights: &Path, variant: &str) -> Vec<Vec<RowScore>> {
    assert_eq!(weights.metadata().unwrap().len(), 20_119_340);
    let tokenizer = root.join("../rust-ai-5m/releases/v1-65m-tokens/tokenizer.bin");
    assert_eq!(tokenizer.metadata().unwrap().len(), 76_951);
    let model = Model::load_with_tokenizer(
        weights,
        tokenizer,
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
        ("heldout", HELDOUT, ["ring", "transaction"], 192),
    ] {
        let file = root.join(format!(
            "experiments/phase_v2_reasoning/dpo_lora_trace_seed52960/{split}_audit.tsv"
        ));
        assert!(file.metadata().unwrap().len() <= 16_384);
        let text = std::fs::read_to_string(file).unwrap();
        assert_eq!(text.lines().count(), 8);
        let mut scores = Vec::new();
        for (i, (line, uid)) in text.lines().zip(ids).enumerate() {
            let c: Vec<_> = line.split('\t').collect();
            assert_eq!(c.len(), 8);
            assert_eq!(c[0], uid);
            assert_eq!(c[1], families[i / 4]);
            let (prompt, stops) = model.tokenizer().build_chat_prompt(
                Some("Reply with one digit only."),
                &[],
                c[4],
                512,
            );
            let parse = |s: &str| {
                s.split_whitespace()
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(prompt, parse(c[5]));
            assert!(seen.insert(prompt.clone()));
            assert_eq!(stops, [END_ID, EOS_ID, USER_ID, SYSTEM_ID]);
            let response_ids = |label: &str| {
                let mut out = model.tokenizer().encode(&format!("{label}\n"));
                out.push(END_ID);
                out
            };
            let p = response_ids(c[2]);
            let n = response_ids(c[3]);
            assert_eq!(p, parse(c[6]));
            assert_eq!(n, parse(c[7]));
            assert_eq!(p.len(), 3);
            assert_eq!(n.len(), 3);
            assert_ne!(p, n);
            assert!(prompt.len() + 3 <= cap);
            let (pl, first) = response(&mut session, &prompt, &p);
            let (nl, again) = response(&mut session, &prompt, &n);
            assert_eq!(first, again);
            let p_sum = -pl.iter().sum::<f64>();
            let n_sum = -nl.iter().sum::<f64>();
            let margin = p_sum - n_sum;
            session.reset();
            let reply = session
                .generate_from_token_ids(
                    &prompt,
                    &stops,
                    Vec::new(),
                    &GenerationConfig::greedy(8),
                    None,
                    &mut |_| true,
                )
                .unwrap();
            assert!(!reply.cancelled);
            let full = reply.text.trim_matches(|v: char| v.is_ascii_whitespace()) == c[2];
            println!(
                "DPO_LORA_EVAL\t{variant}\t{split}\t{uid}\t{}\t{}\t{}\t{p_sum:.12}\t{n_sum:.12}\t{first}\t{}\t{full}\t{}\t{pl:?}\t{nl:?}\t{:?}\t{:?}",
                c[1],
                c[2],
                c[3],
                first == p[0],
                reply.eos_stopped,
                reply.token_ids,
                reply.text
            );
            scores.push(RowScore {
                margin,
                preferred_nll: -p_sum / 3.,
                digit_nll: pl[0],
                first_correct: first == p[0],
                full_correct: full,
            });
        }
        let n = scores.len() as f64;
        let acc = scores.iter().filter(|s| s.margin > 0.).count();
        let ties = scores.iter().filter(|s| s.margin == 0.).count();
        let mean_margin = scores.iter().map(|s| s.margin).sum::<f64>() / n;
        let pair_nll = scores.iter().map(|s| softplus(-s.margin)).sum::<f64>() / n;
        let digit = scores.iter().map(|s| s.digit_nll).sum::<f64>() / n;
        let pref = scores.iter().map(|s| s.preferred_nll).sum::<f64>() / n;
        let first = scores.iter().filter(|s| s.first_correct).count();
        let full = scores.iter().filter(|s| s.full_correct).count();
        println!(
            "DPO_LORA_SUMMARY\t{variant}\t{split}\t{acc}\t{ties}\t{mean_margin:.12}\t{pair_nll:.12}\t{digit:.12}\t{pref:.12}\t{first}\t{full}"
        );
        splits.push(scores);
    }
    splits
}

#[test]
#[ignore = "fixed local immutable 5M + separate native merged LoRA-DPO artifact; central lane required"]
fn paired_original_merged() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let original = root.join("../rust-ai-5m/releases/v1-65m-tokens/rust_ai_5m.bin");
    let merged = root.join("training_runs/v52_stage_b_dpo_lora_trace_seed52960/merged.bin");
    let before = eval(&root, &original, "original");
    let after = eval(&root, &merged, "merged");
    for (i, split) in ["train", "heldout"].iter().enumerate() {
        let shifts: Vec<_> = before[i]
            .iter()
            .zip(&after[i])
            .map(|(r, p)| p.margin - r.margin)
            .collect();
        assert_eq!(shifts.len(), 8);
        let positive = shifts.iter().filter(|&&s| s > 0.).count();
        let mean = shifts.iter().sum::<f64>() / 8.;
        let dpo = shifts.iter().map(|&s| softplus(-0.1 * s)).sum::<f64>() / 8.;
        println!("DPO_LORA_PAIRED\t{split}\t{positive}\t{mean:.12}\t{dpo:.12}");
    }
}
