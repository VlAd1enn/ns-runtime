//! Independent, read-only *native inference* evaluation of frozen LoRA trace study.
//! Original and exported merged R5M1, one model resident at a time; no optimizer.
use nc_core::{BackendKind, GenerationConfig, RuntimeConfig};
use nc_runtime::{Model, Session};
use nc_tokenizer::{END_ID, EOS_ID, SYSTEM_ID, USER_ID};
use std::collections::BTreeSet;
use std::path::Path;

const SYSTEM: &str = "Reply with one digit only.";
const TRAIN: [&str; 8] = [
    "008834ddb6ac855bac0ad05e",
    "00a81b432f1ec5cc20f96ff1",
    "02a95062554e902d6a82baca",
    "04fec30f4fec98b6565b3a79",
    "01274519a5aa32f162e9335e",
    "016e20ec8caefed2361da177",
    "05840aadba56fc124336348c",
    "07748736fd1391d4d5918ea4",
];
const HELDOUT: [&str; 8] = [
    "06af289f304d4767eee319ac",
    "085b192dff886aa5e49c7e11",
    "098c90f4dad5613aecda1943",
    "0b3a7278c67029a0c9b1616d",
    "0cd094ed1bdf883535ffb783",
    "0d9278d32db4c61782101c26",
    "0e79ef489f7011a8cb6e904f",
    "165a0f921bb206d87bbe0fe0",
];

fn nll(logits: &[f32], target: u32) -> f64 {
    assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()));
    let peak = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mass = logits
        .iter()
        .map(|&x| (f64::from(x) - peak).exp())
        .sum::<f64>();
    peak + mass.ln() - f64::from(logits[target as usize])
}

#[test]
fn fp64_log_probability_reference() {
    assert_eq!(nll(&[0., 0.], 0), 2f64.ln());
    assert!((nll(&[10000., 10000.], 1) - 2f64.ln()).abs() < 1e-11);
    assert!((nll(&[1., 0., -1.], 1) - (1f64.exp() + 1. + (-1f64).exp()).ln()).abs() < 1e-12);
}

struct Score {
    token_nll: [f64; 3],
    first: bool,
    full: bool,
}

fn evaluate(root: &Path, weights: &Path, variant: &str) {
    assert_eq!(weights.metadata().unwrap().len(), 20_119_340);
    let release = root.join("../rust-ai-5m/releases/v1-65m-tokens");
    let tokenizer = release.join("tokenizer.bin");
    assert_eq!(tokenizer.metadata().unwrap().len(), 76_951);
    let model = Model::load_with_tokenizer(
        weights,
        tokenizer,
        RuntimeConfig {
            backend: BackendKind::CpuSimd,
            num_threads: Some(1),
            max_context_override: Some(512),
            max_memory_bytes: Some(256 * 1024 * 1024),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(model.info().param_count, 5_029_824);
    assert_eq!(model.tokenizer().kind_name(), "R5TK-ByteBPE");
    assert_eq!(model.tokenizer().vocab_size(), 4096);
    let mut session = Session::new(&model).unwrap();
    let mut seen = BTreeSet::new();
    for (split, expected_ids, families, cap) in [
        ("train", TRAIN, ["stack", "swap"], 128),
        ("heldout", HELDOUT, ["ring", "transaction"], 192),
    ] {
        let path = root.join(format!(
            "experiments/phase_v2_reasoning/lora_trace_seed52940/{split}.tsv"
        ));
        assert!(path.metadata().unwrap().len() <= 16_384);
        let text = std::fs::read_to_string(path).unwrap();
        assert_eq!(text.lines().count(), expected_ids.len());
        let mut scores = Vec::new();
        for (i, (line, uid)) in text.lines().zip(expected_ids).enumerate() {
            let c: Vec<_> = line.split('\t').collect();
            assert_eq!(c.len(), 6);
            assert_eq!(c[0], uid);
            assert_eq!(c[1], families[i / 4]);
            let (prompt, stops) = model
                .tokenizer()
                .build_chat_prompt(Some(SYSTEM), &[], c[3], 512);
            let parse = |s: &str| {
                s.split_whitespace()
                    .map(|t| t.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(prompt, parse(c[4]));
            assert!(seen.insert(prompt.clone()));
            let response = parse(c[5]);
            let mut independently_encoded = model.tokenizer().encode(&format!("{}\n", c[2]));
            independently_encoded.push(END_ID);
            assert_eq!(response, independently_encoded);
            assert_eq!(response.len(), 3);
            assert!(prompt.len() + response.len() <= cap);
            assert_eq!(stops, [END_ID, EOS_ID, USER_ID, SYSTEM_ID]);
            let mut prefix = prompt.clone();
            let mut token_nll = [0.; 3];
            let mut first = false;
            let mut first_id = 0u32;
            for (j, &target) in response.iter().enumerate() {
                let logits = session.forward_logits(&prefix).unwrap();
                assert_eq!(logits.len(), 4096);
                token_nll[j] = nll(logits, target);
                if j == 0 {
                    first_id = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0 as u32;
                    first = first_id == target;
                }
                prefix.push(target);
            }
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
            let full = reply.text.trim_matches(|c: char| c.is_ascii_whitespace()) == c[2];
            println!(
                "LORA_EVAL\t{variant}\t{split}\t{uid}\t{}\t{}\t{first_id}\t{first}\t{full}\t{}\t{token_nll:?}\t{:?}\t{:?}",
                c[1], c[2], reply.eos_stopped, reply.token_ids, reply.text
            );
            scores.push(Score {
                token_nll,
                first,
                full,
            });
        }
        let first = scores.iter().filter(|s| s.first).count();
        let full = scores.iter().filter(|s| s.full).count();
        let digit_nll = scores.iter().map(|s| s.token_nll[0]).sum::<f64>() / scores.len() as f64;
        let response_nll =
            scores.iter().flat_map(|s| s.token_nll).sum::<f64>() / (3 * scores.len()) as f64;
        println!(
            "LORA_SUMMARY\t{variant}\t{split}\t{}\t{first}\t{full}\t{digit_nll:.9}\t{response_nll:.9}",
            scores.len()
        );
    }
}

#[test]
#[ignore = "requires predeclared original + distinct trained adapter's merged release in central CPU lane"]
fn heldout_and_train_readonly() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let original = root.join("../rust-ai-5m/releases/v1-65m-tokens/rust_ai_5m.bin");
    let exported = root.join("training_runs/v52_stage_b_lora_trace_seed52940/merged.bin");
    evaluate(&root, &original, "original");
    evaluate(&root, &exported, "merged");
}
