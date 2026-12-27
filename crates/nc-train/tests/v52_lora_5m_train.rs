//! Predeclared, opt-in native LoRA SFT study on exact RustAI-5M; only adapter parameters update.
use nc_autograd::Graph;
use nc_checkpoint::export_r5m1;
use nc_formats::r5m1::R5m1File;
use nc_memory::process_memory_info;
use nc_nn::{
    CausalLanguageModel, LoraConfig, LoraTransformer, Module, StateDict, load_lora_adapters,
    presets, save_lora_adapters,
};
use nc_optim::{AdamW, AdamWConfig, Optimizer};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const SEED: u64 = 52940;
const PARAMS: usize = 5_029_824;
const ADAPTERS: usize = 26_880;
const MAX_TOKENS: usize = 128;
const RAM: usize = 1024 * 1024 * 1024;
const IDS: [&str; 8] = [
    "008834ddb6ac855bac0ad05e",
    "00a81b432f1ec5cc20f96ff1",
    "02a95062554e902d6a82baca",
    "04fec30f4fec98b6565b3a79",
    "01274519a5aa32f162e9335e",
    "016e20ec8caefed2361da177",
    "05840aadba56fc124336348c",
    "07748736fd1391d4d5918ea4",
];

struct Row {
    id: String,
    prompt: Vec<usize>,
    response: Vec<usize>,
}

fn rows(path: &Path) -> Vec<Row> {
    assert!(path.metadata().unwrap().len() <= 16_384);
    let text = std::fs::read_to_string(path).unwrap();
    assert_eq!(text.lines().count(), IDS.len());
    let mut seen = BTreeSet::new();
    text.lines()
        .zip(IDS)
        .enumerate()
        .map(|(i, (line, id))| {
            let c: Vec<_> = line.split('\t').collect();
            assert_eq!(c.len(), 6);
            assert_eq!(c[0], id);
            assert_eq!(c[1], if i < 4 { "stack" } else { "swap" });
            let digit = c[2].as_bytes();
            assert!(digit.len() == 1 && digit[0].is_ascii_digit());
            let parse = |s: &str| {
                s.split_whitespace()
                    .map(|t| {
                        let t: usize = t.parse().unwrap();
                        assert!(t < 4096);
                        t
                    })
                    .collect::<Vec<_>>()
            };
            let prompt = parse(c[4]);
            let response = parse(c[5]);
            assert!(!prompt.is_empty() && prompt.len() + response.len() <= MAX_TOKENS);
            // Original pinned token table: ASCII byte IDs are byte + 12.
            assert_eq!(response, [usize::from(digit[0]) + 12, 22, 6]);
            assert!(seen.insert(prompt.clone()));
            Row {
                id: id.into(),
                prompt,
                response,
            }
        })
        .collect()
}

// Deliberately conservative payload estimate for this exact geometry and bounded
// unbatched training graph, including verification and export copies. An estimate,
// NOT a measured process maximum or hard OS cap.
fn estimated_bytes() -> usize {
    let c = presets::rustai_5m();
    let w = PARAMS * 4;
    let s = MAX_TOKENS;
    // 12 W: base + snapshots + loader/export buffers, optimizer verification,
    // reloaded/merged copies; no simultaneous training graph during export.
    // 16 B per adapter: parameter, gradient and two FP32 Adam states.
    let graph = 4
        * (c.n_layers
            * (64 * s * (c.d_model + c.d_ff)
                + 4 * c.n_heads * s * s
                + 4 * c.max_seq_len * c.head_dim())
            + 16 * s * c.vocab_size);
    12 * w + 16 * ADAPTERS + graph + 256 * 1024 * 1024
}

fn delta(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max)
}

fn identical(a: &StateDict, b: &StateDict) {
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (name, (shape, data)) in a {
        let (other_shape, other) = &b[name];
        assert_eq!(shape, other_shape);
        assert_eq!(data.len(), other.len());
        assert!(
            data.iter()
                .zip(other)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "{name} modified"
        );
    }
}

fn adapter_config() -> LoraConfig {
    LoraConfig {
        rank: 4,
        alpha: 8.0,
        dropout: 0.0,
        target_modules: vec!["wv".into(), "wo".into()],
        quantize_base: None,
    }
}

#[test]
fn explicit_small_geometry_budget() {
    assert_eq!(presets::rustai_5m().param_count(), Some(PARAMS));
    assert_eq!(10 * 4 * (192 + 96 + 192 + 192), ADAPTERS);
    assert!(estimated_bytes() > PARAMS * 4 && estimated_bytes() < RAM);
}

#[test]
#[ignore = "fixed 5M release and seed-52940 training assets; requires central exclusive CPU lane"]
fn train_fixed_adapter() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let train = rows(&root.join("experiments/phase_v2_reasoning/lora_trace_seed52940/train.tsv"));
    let weights = root.join("../rust-ai-5m/releases/v1-65m-tokens/rust_ai_5m.bin");
    let (cfg, bytes, _) = R5m1File::inspect_header(&weights).unwrap();
    assert_eq!(cfg, presets::rustai_5m());
    assert_eq!(bytes, 20_119_340);
    assert!(estimated_bytes() <= RAM);
    println!(
        "LORA_ADMISSION\t{}\t{}\t{}\t{}",
        estimated_bytes(),
        RAM,
        PARAMS,
        ADAPTERS
    );
    // New directory only; even a partially failed study is never overwritten.
    let dir = root.join("training_runs/v52_stage_b_lora_trace_seed52940");
    std::fs::create_dir(&dir).expect("refusing existing or unavailable output path");
    let run_start = Instant::now();
    let base = CausalLanguageModel::from_r5m1(weights, 0.0, SEED).unwrap();
    let original = base.state_dict();
    assert_eq!(
        original.values().map(|(_, v)| v.len()).sum::<usize>(),
        PARAMS
    );
    assert!(
        original
            .values()
            .flat_map(|(_, v)| v)
            .all(|x| x.is_finite())
    );
    let cfg = adapter_config();
    let mut model = LoraTransformer::from_model(&base, cfg.clone(), SEED).unwrap();
    model.eval();
    let store = model.param_store();
    assert_eq!(store.params().len(), 40);
    assert_eq!(store.trainable_param_count(), ADAPTERS);
    let base_params = base.parameters();
    assert!(store.params().iter().all(|p| p.requires_grad
        && (p.name.ends_with(".lora_a") || p.name.ends_with(".lora_b"))
        && !base_params.iter().any(|b| b.id == p.id)));
    let probe = &train[0].prompt;
    let base_logits = base
        .forward(&Graph::inference_mode(), probe, 1, probe.len())
        .unwrap()
        .data_vec();
    let lora_logits = |m: &LoraTransformer| {
        m.forward(&Graph::inference_mode(), 1, probe.len(), probe)
            .unwrap()
            .data_vec()
    };
    let initial_error = delta(&base_logits, &lora_logits(&model));
    assert!(
        initial_error <= 1e-5,
        "initial logit mismatch {initial_error}"
    );
    let init_adapters = model.state_dict();
    let mut opt = AdamW::new(AdamWConfig {
        lr: 0.0005,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.,
        decoupled_weight_decay: true,
    });
    model.train();
    let train_start = Instant::now();
    let mut num_targets = 0;
    let mut input_tokens = 0;
    for (i, row) in train.iter().enumerate() {
        opt.zero_grad(&store);
        let mut ids = row.prompt.clone();
        ids.extend_from_slice(&row.response[..2]);
        let g = Graph::new();
        let logits = model.forward(&g, 1, ids.len(), &ids).unwrap();
        let targets = logits
            .slice(1, row.prompt.len() - 1, ids.len())
            .unwrap()
            .log_softmax(2)
            .unwrap()
            .gather(2, &[1, 3, 1], &row.response)
            .unwrap();
        let loss = targets.mean_all().scale(-1.0);
        let nll = loss.data_vec()[0];
        assert!(nll.is_finite() && nll >= 0.);
        let grads = g.backward(&loss, false).unwrap();
        assert!(
            base_params.iter().all(|p| grads.get(p.id).is_none()),
            "unexpected gradient in frozen original parameter"
        );
        let mut norm2 = 0.0f64;
        for param in store.params() {
            let grad = grads
                .get(param.id)
                .expect("adapter disconnected from native loss");
            assert_eq!(grad.len(), param.numel());
            assert!(grad.iter().all(|v| v.is_finite()));
            norm2 += grad.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        }
        assert!(norm2.is_finite() && norm2 > 0.);
        store.accumulate_from(&grads, 1.0);
        let before = model.state_dict();
        opt.step(&store);
        assert_eq!(opt.global_step(), (i + 1) as u64);
        let after = model.state_dict();
        let max_change = before
            .iter()
            .map(|(name, (_, v))| delta(v, &after[name].1))
            .fold(0., f32::max);
        assert!(max_change > 0.);
        num_targets += row.response.len();
        input_tokens += ids.len();
        println!(
            "LORA_STEP\t{}\t{}\t{}\t{nll:.9}\t{:.9}\t{max_change:.9}\t{}",
            i + 1,
            row.id,
            ids.len(),
            norm2.sqrt(),
            process_memory_info().peak_rss_bytes
        );
    }
    let train_s = train_start.elapsed().as_secs_f64();
    let states = opt.state_dict(&store);
    assert_eq!(states.params.len(), 40);
    assert!(states.params.iter().all(|s| s.step == 8));
    let moment_cells: usize = states
        .params
        .iter()
        .map(|s| s.exp_avg.len() + s.exp_avg_sq.len())
        .sum();
    assert_eq!(moment_cells, 2 * ADAPTERS);
    let learned = model.state_dict();
    assert!(
        learned
            .iter()
            .filter(|(name, _)| name.ends_with(".lora_b"))
            .any(|(name, (_, v))| delta(v, &init_adapters[name].1) > 0.)
    );
    identical(&original, &base.state_dict());

    model.eval();
    let final_logits = lora_logits(&model);
    let learned_error = delta(&base_logits, &final_logits);
    assert!(learned_error > 0.);
    let adapter = dir.join("adapter.ncla");
    let saved = save_lora_adapters(&adapter, &cfg, &learned).unwrap();
    let (rank, alpha, loaded) = load_lora_adapters(&adapter).unwrap();
    assert_eq!(rank, cfg.rank);
    assert_eq!(alpha.to_bits(), cfg.alpha.to_bits());
    identical(&learned, &loaded);
    let mut reload = LoraTransformer::from_model(&base, cfg, SEED).unwrap();
    reload.load_state_dict(&loaded).unwrap();
    reload.eval();
    let reload_error = delta(&final_logits, &lora_logits(&reload));
    assert_eq!(reload_error, 0.0);
    let mut merged = reload.merge_into_model().unwrap();
    merged.eval();
    let ms = merged.state_dict();
    assert_eq!(original.len(), ms.len());
    let mut changed = 0;
    for (name, (_, data)) in &original {
        let err = delta(data, &ms[name].1);
        if err > 0. {
            assert!(
                name.ends_with(".wv.weight") || name.ends_with(".wo.weight"),
                "unexpected merged tensor: {name}"
            );
            changed += 1;
        }
    }
    assert!(changed > 0 && changed <= 20);
    let merge_error = delta(
        &final_logits,
        &merged
            .forward(&Graph::inference_mode(), probe, 1, probe.len())
            .unwrap()
            .data_vec(),
    );
    assert!(merge_error <= 5e-3, "merge logit drift {merge_error}");
    let path = dir.join("merged.bin");
    let exported = export_r5m1(&path, &base.config, &ms).unwrap();
    assert_eq!(exported, bytes);
    let file_model = CausalLanguageModel::from_r5m1(path, 0.0, SEED).unwrap();
    identical(&ms, &file_model.state_dict());
    identical(&original, &base.state_dict());
    println!(
        "LORA_CHECKPOINT\t{saved}\t{exported}\t{changed}\t{initial_error:.9}\t{learned_error:.9}\t{reload_error:.9}\t{merge_error:.9}"
    );
    println!(
        "LORA_FINAL\t{}\t{num_targets}\t{input_tokens}\t{moment_cells}\t{train_s:.6}\t{:.6}\t{}",
        opt.global_step(),
        run_start.elapsed().as_secs_f64(),
        process_memory_info().peak_rss_bytes
    );
}
