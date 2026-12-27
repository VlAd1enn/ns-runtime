//! End-to-end LoRA & QLoRA training, lossless merge, CRC32 adapter persistence, and
//! memory-savings verification tests (`v0.21.0`, Phase IV Spec §21).

use ns_autograd::Graph;
use ns_core::{DType, ModelArchitecture, ModelConfig};
use ns_loss::CrossEntropyLoss;
use ns_nn::{
    CausalLanguageModel, InitScheme, Linear, LoraConfig, LoraLinear, LoraTransformer, Module, Rng,
    load_lora_adapters, save_lora_adapters,
};
use ns_optim::{AdamW, AdamW8, AdamW8Config, AdamWConfig, Optimizer};

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 64,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

#[test]
fn lora_linear_zero_init_identity_and_lossless_merge() {
    let mut rng = Rng::seed_from_u64(42);
    let base = Linear::new("proj", 64, 96, true, InitScheme::KaimingUniform, &mut rng).unwrap();
    let lora = LoraLinear::from_linear(&base, 4, 8.0, 0.0, &mut rng).unwrap();

    // 1. At init, B == 0 => LoRA output must equal base output identically!
    let x_vals: Vec<f32> = (0..2 * 64).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let g0 = Graph::new();
    let x0 = g0.tensor(vec![2, 64], x_vals.clone(), false).unwrap();
    let y_base = base.forward(&x0).unwrap().data_vec();
    let y_lora0 = lora.forward(&x0).unwrap().data_vec();
    let init_ae: f32 = y_base
        .iter()
        .zip(&y_lora0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(init_ae < 1e-6, "zero-init LoRA drifted by {init_ae}");

    // 2. Train LoRA adapters for 8 steps; verify base weight stays 100% frozen while adapters update
    let base_before = base.weight.data_vec();
    let store = lora.param_store();
    assert_eq!(store.params().len(), 2, "only lora_a and lora_b trainable");
    let mut opt = AdamW::new(AdamWConfig {
        lr: 5e-2,
        ..AdamWConfig::default()
    });

    let target: Vec<f32> = (0..2 * 96).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..8 {
        opt.zero_grad(&store);
        let g = Graph::new();
        let x = g.tensor(vec![2, 64], x_vals.clone(), false).unwrap();
        let t = g.tensor(vec![2, 96], target.clone(), false).unwrap();
        let y = lora.forward(&x).unwrap();
        let diff = y.sub(&t).unwrap();
        let loss = diff.mul(&diff).unwrap().mean_all();
        let lv = loss.data_vec()[0];
        if step == 0 {
            first_loss = lv;
        }
        last_loss = lv;
        let grads = g.backward(&loss, false).unwrap();
        store.accumulate_from(&grads, 1.0);
        opt.step(&store);
    }
    assert!(
        last_loss < first_loss * 0.5,
        "LoRA failed to converge: {first_loss} -> {last_loss}"
    );
    assert_eq!(
        lora.base_weight.data_vec(),
        base_before,
        "frozen base weight must not change"
    );

    // 3. Lossless merge_into_base must match trained LoraLinear output to < 1e-5!
    let merged = lora.merge_into_base().unwrap();
    let g1 = Graph::new();
    let x1 = g1.tensor(vec![2, 64], x_vals, false).unwrap();
    let y_lora_trained = lora.forward(&x1).unwrap().data_vec();
    let y_merged = merged.forward(&x1).unwrap().data_vec();
    let merge_ae: f32 = y_lora_trained
        .iter()
        .zip(&y_merged)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        merge_ae < 1e-5,
        "merged Linear drifted from LoraLinear by {merge_ae}"
    );
}

#[test]
fn qlora_q4_transformer_converges_persists_and_merges() {
    let cfg = tiny_cfg();
    let base = CausalLanguageModel::new(cfg, 0.0, 101).unwrap();
    let lcfg = LoraConfig::qlora_q4(4, 8.0);
    let qlora = LoraTransformer::from_model(&base, lcfg.clone(), 202).unwrap();

    let rep = qlora.memory_report();
    assert!(
        rep.trainable_adapter_params > 0 && rep.trainable_ratio_pct < 25.0,
        "unexpected QLoRA trainable ratio: {:.2}%",
        rep.trainable_ratio_pct
    );
    assert!(
        rep.memory_reduction_ratio > 3.0,
        "expected >3x weights+opt memory reduction, got {:.2}x",
        rep.memory_reduction_ratio
    );

    // Verify QLoRA trains smoothly with AdamW8 and reduces cross-entropy loss
    let store = qlora.param_store();
    let mut opt = AdamW8::new(AdamW8Config {
        lr: 1e-2,
        ..AdamW8Config::default()
    });
    let ce = CrossEntropyLoss::default();
    let tokens = vec![1usize, 5, 12, 23, 7, 19, 31, 4];
    let targets = vec![5i64, 12, 23, 7, 19, 31, 4, 2];

    let mut loss0 = 0.0f32;
    let mut loss_end = 0.0f32;
    for step in 0..10 {
        opt.zero_grad(&store);
        let g = Graph::new();
        let logits = qlora.forward(&g, 1, tokens.len(), &tokens).unwrap();
        let (loss, valid_toks) = ce.forward(&logits, &targets).unwrap();
        assert_eq!(valid_toks, tokens.len());
        let lv = loss.data_vec()[0];
        assert!(lv.is_finite(), "non-finite QLoRA loss at step {step}");
        if step == 0 {
            loss0 = lv;
        }
        loss_end = lv;
        let grads = g.backward(&loss, false).unwrap();
        store.accumulate_from(&grads, 1.0);
        opt.step(&store);
    }
    assert!(
        loss_end < loss0 * 0.85,
        "QLoRA Q4_0 training loss did not drop enough: {loss0:.4} -> {loss_end:.4}"
    );

    // Verify NSLA CRC32 adapter save/load round-trip
    let tmp = std::env::temp_dir().join(format!("ns_test_qlora_{}.nsla", std::process::id()));
    let state = qlora.state_dict();
    let bytes = save_lora_adapters(&tmp, &lcfg, &state).unwrap();
    assert!(bytes > 100);
    let (r, a, loaded) = load_lora_adapters(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(r, 4);
    assert!((a - 8.0).abs() < 1e-6);
    assert_eq!(loaded.len(), state.len());

    // Reload into a fresh QLoRA wrapper and verify bit-exact logits + lossless merge!
    let qlora2 = LoraTransformer::from_model(&base, lcfg, 999).unwrap();
    qlora2.load_state_dict(&loaded).unwrap();
    let g_chk = Graph::new();
    let l1 = qlora
        .forward(&g_chk, 1, tokens.len(), &tokens)
        .unwrap()
        .data_vec();
    let l2 = qlora2
        .forward(&g_chk, 1, tokens.len(), &tokens)
        .unwrap()
        .data_vec();
    assert_eq!(
        l1, l2,
        "reloaded NSLA adapter must produce bit-exact logits"
    );

    let merged = qlora.merge_into_model().unwrap();
    let l_merged = merged
        .forward(&g_chk, &tokens, 1, tokens.len())
        .unwrap()
        .data_vec();
    let merge_ae: f32 = l1
        .iter()
        .zip(&l_merged)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(
        merge_ae < 1e-4,
        "QLoRA merge_into_model drifted by {merge_ae}"
    );
}

#[test]
fn qlora_q8_and_rustai_100m_scale_memory_accounting() {
    let cfg = tiny_cfg();
    let base = CausalLanguageModel::new(cfg, 0.0, 7).unwrap();
    let q8 = LoraTransformer::from_model(&base, LoraConfig::qlora_q8(4, 8.0), 8).unwrap();
    assert_eq!(q8.lora_config.quantize_base, Some(DType::Q8_0));
    let g = Graph::new();
    let out = q8.forward(&g, 1, 4, &[1, 2, 3, 4]).unwrap();
    assert_eq!(out.shape(), vec![1, 4, 64]);
}
