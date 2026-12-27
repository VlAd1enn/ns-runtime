//! Production Session regressions, with small synthetic decoder weights and
//! Qwen2.5's actual padded vocabulary geometry; not a trained quality benchmark.
use ns_core::{
    BackendKind, DType, GenerationConfig, ModelConfig, ModelError, RuntimeConfig, RuntimeError,
};
use ns_runtime::{Model, Session};
use std::fs;
use std::path::PathBuf;

const HF_EXTENT: usize = 151_665;
const MODEL_ROWS: usize = 151_936;
const GAP: usize = 1;
const PAD: usize = MODEL_ROWS - 1;
const VALID: u32 = 2;

struct Fixture {
    model: Model,
    dir: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let dir =
            std::env::temp_dir().join(format!("ns_stabilize_inference_{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let weight_path = dir.join("fixture.bin");
        let tokenizer_path = dir.join("tokenizer.json");
        // The aligned output rows do not belong to the HF tokenizer. Include a
        // real sparse-ID gap, and an explicitly present empty added token.
        fs::write(&tokenizer_path,
            format!(r#"{{"model":{{"type":"BPE","vocab":{{"a":0,"b":2,"c":{}}},"merges":[]}},"added_tokens":[{{"id":3,"content":"","special":true}}]}}"#, HF_EXTENT - 1)
        ).unwrap();

        let cfg = ModelConfig {
            vocab_size: MODEL_ROWS,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 8,
            max_seq_len: 16,
            ..Default::default()
        };
        let mut file = b"R5M1".to_vec();
        for v in [1, MODEL_ROWS as u32, 8, 1, 2, 1, 8, 16] {
            file.extend_from_slice(&v.to_le_bytes());
        }
        file.extend_from_slice(&cfg.rope_theta.to_le_bytes());
        file.extend_from_slice(&cfg.rms_norm_eps.to_le_bytes());
        for row in 0..MODEL_ROWS {
            let value: f32 = match row {
                PAD => 2.0,
                GAP => 1.5,
                2 => 1.0,
                _ => 0.0,
            };
            for _ in 0..cfg.d_model {
                file.extend_from_slice(&value.to_le_bytes());
            }
        }
        // Zero all attention/FFN matrices, keep residual and final norm:
        // both the padded and gap logits beat the valid token deterministically.
        file.resize(44 + (cfg.param_count().unwrap() - cfg.d_model) * 4, 0);
        for _ in 0..cfg.d_model {
            file.extend_from_slice(&1.0f32.to_le_bytes());
        }
        fs::write(&weight_path, file).unwrap();
        let model = Model::load_with_tokenizer(
            &weight_path,
            &tokenizer_path,
            RuntimeConfig {
                backend: BackendKind::CpuScalar,
                kv_cache_dtype: DType::F32,
                num_threads: Some(1),
                max_context_override: Some(16),
                use_mmap: false,
                ..Default::default()
            },
        )
        .unwrap();
        Self { model, dir }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // use_mmap=false gives an owned R5M1 payload, not a held file mapping.
        let _ = fs::remove_file(self.dir.join("fixture.bin"));
        let _ = fs::remove_file(self.dir.join("tokenizer.json"));
        let _ = fs::remove_dir(&self.dir);
    }
}

fn reference_ppl(model: &Model, tokens: &[u32]) -> f64 {
    let mut trace = Session::new(model).unwrap();
    let mut nll = 0.0;
    for (i, &target) in tokens[1..].iter().enumerate() {
        let logits = trace.forward_logits_incremental(&tokens[..=i]).unwrap();
        let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let z = logits
            .iter()
            .map(|&x| (f64::from(x) - max).exp())
            .sum::<f64>();
        nll += max + z.ln() - f64::from(logits[target as usize]);
    }
    (nll / (tokens.len() - 1) as f64).exp()
}

fn check_input_validation(session: &mut Session) {
    let rows = session.model().config().vocab_size;
    let oov = rows as u32;
    let before = session.kv_sequence_len();
    assert!(session.forward_logits(&[]).is_err());
    assert!(session.forward_logits_incremental(&[]).is_err());
    for error in [
        session.forward_logits(&[VALID, oov]).unwrap_err(),
        session.forward_logits_incremental(&[oov]).unwrap_err(),
        session
            .forward_logits_with_private_prefix(&[oov])
            .unwrap_err(),
        session.step_token_greedy(oov, 0).unwrap_err(),
        session.evaluate_perplexity(&[oov, VALID]).unwrap_err(),
        session.evaluate_perplexity(&[VALID, oov]).unwrap_err(),
    ] {
        assert!(
            matches!(error, RuntimeError::Model(ModelError::TokenOutOfRange {
            token_id, vocab_size
        }) if token_id == oov && vocab_size == rows)
        );
    }
    assert_eq!(before, session.kv_sequence_len());
}

#[test]
fn generation_excludes_padding_and_sparse_hf_ids_but_diagnostics_keep_full_logits() {
    let fixture = Fixture::new();
    let model = &fixture.model;
    let tokenizer = model.tokenizer();
    assert_eq!(tokenizer.vocab_size(), HF_EXTENT);
    assert_eq!(model.config().vocab_size, MODEL_ROWS);
    assert!(!tokenizer.has_token_id(GAP as u32));
    assert!(!tokenizer.has_token_id(PAD as u32));
    assert!(
        tokenizer.has_token_id(3),
        "declared empty token is not a gap"
    );
    let mut session = Session::new(model).unwrap();
    let raw = session
        .forward_logits_incremental(&[VALID])
        .unwrap()
        .to_vec();
    assert_eq!(raw.len(), MODEL_ROWS);
    assert!(raw[PAD] > raw[GAP]);
    assert!(raw[GAP] > raw[VALID as usize]);
    check_input_validation(&mut session);

    assert_eq!(session.prefill_prompt_greedy(&[VALID]).unwrap(), VALID);
    assert_eq!(session.step_token_greedy(VALID, 1).unwrap(), VALID);
    assert_eq!(
        session.verify_tokens_greedy(&[VALID; 2], 2).unwrap(),
        [VALID; 2]
    );
    // ID zero has a zero embedding. With all rows tied, both greedy
    // implementations must choose the first declared ID.
    assert_eq!(session.prefill_prompt_greedy(&[0]).unwrap(), 0);
    let tied = session
        .generate_from_token_ids(
            &[0],
            &[],
            Vec::new(),
            &GenerationConfig::greedy(1),
            None,
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(tied.token_ids, [0]);
    for temperature in [0.0, 0.8] {
        let config = GenerationConfig {
            temperature,
            top_k: 1,
            repetition_penalty: 1.0,
            return_logprobs: true,
            ..GenerationConfig::greedy(3)
        };
        let result = session
            .generate_from_token_ids(&[VALID], &[], Vec::new(), &config, None, &mut |_| true)
            .unwrap();
        assert_eq!(result.token_ids, [VALID; 3]);
        assert_eq!(result.logprobs.len(), 3);
        assert!(result.logprobs.iter().all(|lp| lp.is_finite()));
    }
    assert_eq!(session.forward_logits_incremental(&[VALID]).unwrap(), raw);

    // Independent teacher forcing uses the raw model output distribution,
    // including the padded rows (do not change diagnostic probability mass).
    let tokens = [VALID, VALID, VALID];
    let expected = reference_ppl(model, &tokens);
    let actual = session.evaluate_perplexity(&tokens).unwrap();
    assert!(
        (actual / expected - 1.0).abs() < 1e-6,
        "teacher-forced PPL={actual}, reference={expected}"
    );
    assert!(session.evaluate_perplexity(&[VALID]).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "actual cached RustAI-5M; run only in centralized GPU resource lane"]
fn cuda_teacher_forced_perplexity_matches_active_backend() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let path = root
        .parent()
        .unwrap()
        .join("rust-ai-5m/releases/v1-65m-tokens/rust_ai_5m.bin");
    let load = |backend| {
        Model::load_with_tokenizer(
            &path,
            path.with_file_name("tokenizer.bin"),
            RuntimeConfig {
                backend,
                kv_cache_dtype: DType::F32,
                max_context_override: Some(16),
                num_threads: Some(1),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let model = load(BackendKind::Cuda);
    assert!(
        model.gpu_weights().is_some(),
        "CUDA must not silently fall back"
    );
    let info = model.info();
    assert!(info.gpu_layers_offloaded > 0);
    let tokens = [15, 25, 16, 23, 24];
    let expected = reference_ppl(&model, &tokens);
    let mut session = Session::new(&model).unwrap();
    check_input_validation(&mut session);
    let actual = session.evaluate_perplexity(&tokens).unwrap();
    let cpu = reference_ppl(&load(BackendKind::CpuScalar), &tokens);
    let relative_error = (actual / cpu - 1.0).abs();
    println!(
        "backend={} device={:?} gpu_layers={} CUDA PPL={actual}, active backend reference={expected}, scalar reference={cpu}, relative error={relative_error:e}",
        info.backend_name, info.gpu_device_name, info.gpu_layers_offloaded
    );
    assert!(expected.is_finite() && actual.is_finite());
    assert!(
        (actual / expected - 1.0).abs() < 1e-4,
        "CUDA PPL={actual}, active backend reference={expected}"
    );
    assert!(
        relative_error < 1e-4,
        "CUDA PPL={actual}, CPU scalar reference={cpu}"
    );
}
