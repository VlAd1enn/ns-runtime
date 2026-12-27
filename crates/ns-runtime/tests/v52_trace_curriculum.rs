//! Fixed, opt-in native 5M free-generation research experiment. No checkpoint writes,
//! downloads, optimizer or generated code execution. See PHASE_V_2_TRACE_CURRICULUM.md.
use ns_core::{BackendKind, GenerationConfig, RuntimeConfig};
use ns_formats::r5m1::R5m1File;
use ns_runtime::{Model, Session};
use ns_tokenizer::{END_ID, EOS_ID, SYSTEM_ID, USER_ID};
use std::fmt::Write as _;
use std::path::Path;

const PROBES: [(&str, &str, &str); 4] = [
    ("016562b80acf7aec7042b9a2", "ring", "3"),
    ("02434e58600c3b4db6f10570", "ring", "7"),
    ("0338f127e06bd7d9e5b6a051", "transaction", "3"),
    ("0ad03a90650ca5ba4e963f7b", "transaction", "1"),
];
const SAMPLES: usize = 8;
const TOKENS: usize = 8;

fn pass_at(correct: usize, k: usize) -> f64 {
    assert!(correct <= SAMPLES && (1..=SAMPLES).contains(&k));
    if SAMPLES - correct < k {
        return 1.0;
    }
    let fail = (0..k).fold(1.0, |p, i| {
        p * (SAMPLES - correct - i) as f64 / (SAMPLES - i) as f64
    });
    1.0 - fail
}

fn has_repeated_bigram(ids: &[u32]) -> bool {
    ids.windows(2)
        .enumerate()
        .any(|(i, pair)| ids[i + 1..].windows(2).any(|p| p == pair))
}

#[test]
fn metric_boundaries() {
    for k in [1, 4, 8] {
        assert_eq!(pass_at(0, k), 0.0);
        assert_eq!(pass_at(8, k), 1.0);
    }
    assert_eq!(pass_at(1, 1), 0.125);
    assert!((pass_at(1, 4) - 0.5).abs() < 1e-12);
    assert!((pass_at(2, 4) - (1.0 - 15.0 / 70.0)).abs() < 1e-12);
    assert!(has_repeated_bigram(&[1, 2, 1, 2]));
    assert!(!has_repeated_bigram(&[1, 2, 1]));
}

#[test]
#[ignore = "requires pinned local original 5M/tokenizer, fixed heldout archive and exclusive resource lane"]
fn heldout_native_5m() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let archive = root.join("experiments/phase_v2_reasoning/trace_curriculum_seed52901/probe.tsv");
    assert!(archive.metadata().unwrap().len() <= 4096);
    let probe = std::fs::read_to_string(archive).unwrap();
    assert_eq!(probe.lines().count(), PROBES.len());

    let release = root.join("../rust-ai-5m/releases/v1-65m-tokens");
    let weights = release.join("rust_ai_5m.bin");
    let tokenizer = release.join("tokenizer.bin");
    assert_eq!(weights.metadata().unwrap().len(), 20_119_340);
    assert_eq!(tokenizer.metadata().unwrap().len(), 76_951);
    let (cfg, _, _) = R5m1File::inspect_header(&weights).unwrap();
    assert_eq!(cfg.param_count().unwrap(), 5_029_824);
    assert_eq!((cfg.vocab_size, cfg.max_seq_len), (4096, 512));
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
    assert_eq!(model.tokenizer().kind_name(), "R5TK-ByteBPE");
    assert_eq!(model.tokenizer().vocab_size(), cfg.vocab_size);
    let mut session = Session::new(&model).unwrap();
    let mut totals = [0.0; 3];
    for (row, (line, frozen)) in probe.lines().zip(PROBES).enumerate() {
        let cols: Vec<_> = line.split('\t').collect();
        assert_eq!(cols.len(), 4);
        let (id, family, expected) = frozen;
        assert_eq!((cols[0], cols[1], cols[2]), frozen);
        let (prompt, stops) = model.tokenizer().build_chat_prompt(
            Some("Reply with one digit only."),
            &[],
            cols[3],
            512,
        );
        assert!(prompt.len() + TOKENS <= session.max_context());
        assert_eq!(stops, [END_ID, EOS_ID, USER_ID, SYSTEM_ID]);
        let mut correct = 0usize;
        for i in 0..SAMPLES {
            session.reset();
            let seed = 52_902 + (row * SAMPLES + i) as u64;
            let params = GenerationConfig {
                temperature: 0.8,
                top_k: 40,
                top_p: 1.0,
                seed,
                ..GenerationConfig::greedy(TOKENS)
            };
            // Capture eight actual sampled IDs, including terminators. Score only the
            // prefix before the first normal chat stop; discarded suffix is never used.
            let r = session
                .generate_from_token_ids(&prompt, &[], Vec::new(), &params, None, &mut |_| true)
                .unwrap();
            assert!(!r.cancelled && !r.eos_stopped);
            assert_eq!(r.stats.prompt_tokens, prompt.len());
            assert_eq!(r.token_ids.len(), TOKENS);
            let stop = r.token_ids.iter().position(|t| stops.contains(t));
            let prefix = &r.token_ids[..stop.unwrap_or(TOKENS)];
            let visible = model.tokenizer().decode(prefix, true);
            let visible_hex = visible.as_bytes().iter().fold(String::new(), |mut s, b| {
                write!(s, "{b:02x}").unwrap();
                s
            });
            let label = visible.trim_matches(|c: char| c.is_ascii_whitespace());
            let hit = label == expected;
            let format = label.len() == 1 && label.as_bytes()[0].is_ascii_digit();
            correct += usize::from(hit);
            let stop_id = stop.map_or(-1, |j| i64::from(r.token_ids[j]));
            let repeat = has_repeated_bigram(prefix);
            println!(
                "TRACE_RAW\t{id}\t{family}\t{i}\t{seed}\t{expected}\t{visible_hex}\t{stop_id}\t{hit}\t{format}\t{repeat}\t{:?}",
                r.token_ids
            );
        }
        let p = [1, 4, 8].map(|k| pass_at(correct, k));
        for (total, value) in totals.iter_mut().zip(p) {
            *total += value;
        }
        println!("TRACE_TASK\t{id}\t{correct}\t{p:?}");
    }
    let means = totals.map(|s| s / PROBES.len() as f64);
    println!("TRACE_MEAN\t{means:?}");
}
