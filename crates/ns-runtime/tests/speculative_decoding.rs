//! Exact greedy equivalence & KV-rollback tests for Speculative Decoding (`v0.21.0`, Spec §20).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use ns_core::{
    BackendKind, DType, GenerationConfig, ModelArchitecture, ModelConfig, RuntimeConfig,
    RuntimeError,
};
use ns_runtime::{Model, Session, SpeculativeConfig, SpeculativeDecoder};

fn write_r5m1(path: &Path, cfg: &ModelConfig, seed: u64) {
    let mut f = File::create(path).unwrap();
    let mut hdr = Vec::with_capacity(44);
    hdr.extend_from_slice(b"R5M1");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&(cfg.vocab_size as u32).to_le_bytes());
    hdr.extend_from_slice(&(cfg.d_model as u32).to_le_bytes());
    hdr.extend_from_slice(&(cfg.n_layers as u32).to_le_bytes());
    hdr.extend_from_slice(&(cfg.n_heads as u32).to_le_bytes());
    hdr.extend_from_slice(&(cfg.n_kv_heads as u32).to_le_bytes());
    hdr.extend_from_slice(&(cfg.d_ff as u32).to_le_bytes());
    hdr.extend_from_slice(&(cfg.max_seq_len as u32).to_le_bytes());
    hdr.extend_from_slice(&cfg.rope_theta.to_le_bytes());
    hdr.extend_from_slice(&cfg.rms_norm_eps.to_le_bytes());
    f.write_all(&hdr).unwrap();

    let total_params = cfg.param_count().unwrap();
    let mut s = seed;
    for _ in 0..total_params {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        let v = (u - 0.5) * 0.25;
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn write_r5tk(path: &Path) {
    let mut f = File::create(path).unwrap();
    f.write_all(b"R5TK").unwrap();
    f.write_all(&1u32.to_le_bytes()).unwrap();
    f.write_all(&280u32.to_le_bytes()).unwrap();
    f.write_all(&10u32.to_le_bytes()).unwrap();
    f.write_all(&0u32.to_le_bytes()).unwrap();
    for b in 0u32..256 {
        f.write_all(&(10 + b).to_le_bytes()).unwrap();
    }
    let specials = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
    ];
    for sp in specials {
        f.write_all(&[1u8]).unwrap();
        f.write_all(&(sp.len() as u16).to_le_bytes()).unwrap();
        f.write_all(sp.as_bytes()).unwrap();
    }
    for b in 0u8..=255 {
        f.write_all(&[0u8]).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap();
        f.write_all(&[b]).unwrap();
    }
    for _ in 266..280 {
        f.write_all(&[0u8]).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap();
        f.write_all(b"?").unwrap();
    }
}

fn setup_pair(tag: &str) -> (PathBuf, Model, Model) {
    let rt = RuntimeConfig {
        num_threads: Some(2),
        use_mmap: false,
        ..RuntimeConfig::default()
    };
    setup_pair_with_runtime(tag, rt.clone(), rt)
}

fn setup_pair_with_runtime(
    tag: &str,
    target_runtime: RuntimeConfig,
    draft_runtime: RuntimeConfig,
) -> (PathBuf, Model, Model) {
    let dir = std::env::temp_dir().join(format!("ns_spec_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tok_path = dir.join("tokenizer.bin");
    write_r5tk(&tok_path);

    let target_cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 280,
        d_model: 64,
        n_layers: 3,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 128,
        rope_theta: 50000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };
    let draft_cfg = ModelConfig {
        d_model: 32,
        n_layers: 1,
        d_ff: 64,
        ..target_cfg.clone()
    };

    let t_path = dir.join("target.bin");
    let d_path = dir.join("draft.bin");
    write_r5m1(&t_path, &target_cfg, 0xCAFE_BABE_1234_5678);
    write_r5m1(&d_path, &draft_cfg, 0xDEAD_BEEF_8765_4321);

    let target = Model::load(&t_path, target_runtime).unwrap();
    let draft = Model::load(&d_path, draft_runtime).unwrap();
    (dir, target, draft)
}

#[test]
fn speculative_greedy_matches_standard_target_bit_exact() {
    let (dir, target_model, draft_model) = setup_pair("exact");
    let prompt_ids: Vec<u32> = vec![1, 75, 111, 114, 120, 42, 88, 99];
    let gen_cfg = GenerationConfig::greedy(24);

    // 1. Reference standard non-speculative greedy decoding
    let mut ref_sess = Session::new(&target_model).unwrap();
    let ref_res = ref_sess
        .generate_from_token_ids(&prompt_ids, &[2], Vec::new(), &gen_cfg, None, &mut |_| true)
        .unwrap();
    assert_eq!(ref_res.token_ids.len(), 24);

    // 2. Self-drafting (identical model) => 100% acceptance rate + bonus tokens + exact match!
    for &k in &[1usize, 2, 4, 6] {
        let mut t_sess = Session::new(&target_model).unwrap();
        let mut d_sess = Session::new(&target_model).unwrap();
        let sr = SpeculativeDecoder::generate_from_token_ids(
            &mut t_sess,
            &mut d_sess,
            &prompt_ids,
            &[2],
            Vec::new(),
            &gen_cfg,
            SpeculativeConfig { draft_k: k },
            None,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(
            sr.result.token_ids, ref_res.token_ids,
            "self-draft speculative k={k} diverged from standard greedy decoding!"
        );
        assert!(
            (sr.spec_stats.acceptance_rate - 1.0).abs() < 1e-9,
            "self-draft must have 100% acceptance rate, got {}",
            sr.spec_stats.acceptance_rate
        );
        assert!(sr.spec_stats.bonus_tokens_accepted > 0);
    }

    // 3. Mismatched smaller draft model => frequent rejections & KV rollbacks, STILL 100% bit-exact!
    for &k in &[1usize, 2, 4, 6] {
        let mut t_sess = Session::new(&target_model).unwrap();
        let mut d_sess = Session::new(&draft_model).unwrap();
        let sr = SpeculativeDecoder::generate_from_token_ids(
            &mut t_sess,
            &mut d_sess,
            &prompt_ids,
            &[2],
            Vec::new(),
            &gen_cfg,
            SpeculativeConfig { draft_k: k },
            None,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(
            sr.result.token_ids, ref_res.token_ids,
            "mismatched-draft speculative k={k} diverged after KV rollback!"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn speculative_mixed_recent_cache_is_refused_without_mutating_either_session() {
    let ordinary = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        num_threads: Some(1),
        use_mmap: false,
        ..RuntimeConfig::default()
    };
    let mixed = RuntimeConfig {
        kv_cache_dtype: DType::F16,
        kv_recent_window: 2,
        ..ordinary.clone()
    };
    for (tag, t_rt, d_rt) in [
        ("mixed_target", mixed.clone(), ordinary.clone()),
        ("mixed_draft", ordinary, mixed),
    ] {
        let (dir, target, draft) = setup_pair_with_runtime(tag, t_rt, d_rt);
        let mut t = Session::new(&target).unwrap();
        let mut d = Session::new(&draft).unwrap();
        t.prefill_prompt_greedy(&[1, 75, 111]).unwrap();
        d.prefill_prompt_greedy(&[1, 114, 120, 42]).unwrap();
        let before = (t.kv_sequence_len(), d.kv_sequence_len());
        assert_eq!(before, (3, 4));
        let mut callbacks = 0;
        let err = SpeculativeDecoder::generate_from_token_ids(
            &mut t,
            &mut d,
            &[1, 75],
            &[2],
            Vec::new(),
            &GenerationConfig::greedy(24),
            SpeculativeConfig::default(),
            None,
            &mut |_| {
                callbacks += 1;
                true
            },
        )
        .unwrap_err();
        assert!(matches!(err, RuntimeError::InvalidConfig(ref reason)
            if reason.contains("FP32 recent window")));
        assert_eq!((t.kv_sequence_len(), d.kv_sequence_len()), before);
        assert_eq!(callbacks, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn speculative_uses_bounded_output_capacity_and_preserves_unmixed_parity() {
    // Plain F16 has no exact recent rows to lose; F32 ignores the requested
    // recent window. Both remain supported, including an oversized output
    // budget at the context boundary.
    for (tag, dtype, recent) in [("plain_f16", DType::F16, 0), ("f32_window", DType::F32, 2)] {
        let rt = RuntimeConfig {
            backend: BackendKind::CpuScalar,
            num_threads: Some(1),
            use_mmap: false,
            kv_cache_dtype: dtype,
            kv_recent_window: recent,
            ..RuntimeConfig::default()
        };
        let (dir, target, draft) = setup_pair_with_runtime(tag, rt.clone(), rt);
        let mut t = Session::new(&target).unwrap();
        let mut d = Session::new(&draft).unwrap();
        let mut reference = Session::new(&target).unwrap();
        let prompt = vec![75; 124];
        let gen_cfg = GenerationConfig::greedy(usize::MAX);
        let expected = reference
            .generate_from_token_ids(&prompt, &[], Vec::new(), &gen_cfg, None, &mut |_| true)
            .unwrap();
        assert_eq!(expected.token_ids.len(), 4);
        let actual = SpeculativeDecoder::generate_from_token_ids(
            &mut t,
            &mut d,
            &prompt,
            &[],
            Vec::new(),
            &gen_cfg,
            SpeculativeConfig::default(),
            None,
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(actual.result.token_ids, expected.token_ids);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
