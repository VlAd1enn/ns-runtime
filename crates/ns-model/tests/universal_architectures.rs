//! Universal architecture tests: Qwen2/2.5 (QKV bias), Qwen3 Dense (head_dim_override + QK-norm),
//! GGUF Llama (Interleaved RoPE + untied lm_head), and sharded SafeTensors -> NSM conversion.

use std::fs;
use std::sync::Arc;

use ns_attention::KvCache;
use ns_core::{BackendKind, DType, ModelArchitecture, ModelConfig, RopeStyle};
use ns_cpu::CpuBackend;
use ns_model::{
    DecodeScratch, ModelWeights, PrefillScratch, QuantizationOptions, TransformerModel,
    quantize_to_nsm,
};
use ns_profiler::Profiler;

fn assert_prefill_decode_and_scalar_parity(cfg: ModelConfig, seed: f32) {
    let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), seed).unwrap());
    let be_simd = Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(2)));
    let be_scalar = Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(1)));
    let m_simd = TransformerModel::new(Arc::clone(&weights), be_simd).unwrap();
    let m_scalar = TransformerModel::new(weights, be_scalar).unwrap();

    let tokens = [1u32, 5, 17, 3, 29, 11, 2, 41, 7];
    let mut prof = Profiler::disabled();

    let mut kv_inc = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_inc = DecodeScratch::new(&cfg, cfg.max_seq_len);
    for (p, &tid) in tokens.iter().enumerate() {
        m_simd
            .forward_token(tid, p, &mut kv_inc, &mut sc_inc, &mut prof)
            .unwrap();
    }

    let mut kv_pf = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_pf = DecodeScratch::new(&cfg, cfg.max_seq_len);
    let mut pf = PrefillScratch::default();
    m_simd
        .prefill_tokens(&tokens, 0, &mut kv_pf, &mut sc_pf, &mut pf, &mut prof)
        .unwrap();

    let mut kv_sc = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut sc_sc = DecodeScratch::new(&cfg, cfg.max_seq_len);
    for (p, &tid) in tokens.iter().enumerate() {
        m_scalar
            .forward_token(tid, p, &mut kv_sc, &mut sc_sc, &mut prof)
            .unwrap();
    }

    let dump = m_simd.dump_intermediate_tensors(&tokens).unwrap();
    let dump_logits = &dump.last().unwrap().1;

    let ae_pf: f32 = sc_inc
        .logits
        .iter()
        .zip(&sc_pf.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let ae_sc: f32 = sc_inc
        .logits
        .iter()
        .zip(&sc_sc.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let ae_dump: f32 = sc_inc
        .logits
        .iter()
        .zip(dump_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);

    assert!(ae_pf < 1e-4, "prefill vs decode maxAE={ae_pf}");
    assert!(ae_sc < 1e-4, "simd vs scalar maxAE={ae_sc}");
    assert!(ae_dump < 1e-4, "dump vs decode maxAE={ae_dump}");
}

#[test]
fn qwen2_qkv_bias_half_split_rope_parity() {
    let cfg = ModelConfig {
        architecture: ModelArchitecture::Qwen,
        vocab_size: 64,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 128,
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        has_qkv_bias: true,
        has_qk_norm: false,
        rope_style: RopeStyle::HalfSplit,
        ..ModelConfig::default()
    };
    assert_prefill_decode_and_scalar_parity(cfg, 0.07);
}

#[test]
fn qwen3_head_dim_override_and_qk_norm_untied_parity() {
    // Qwen3-0.6B style: d_model=32, n_heads=4, head_dim_override=16 => q_dim=64 != d_model!
    let cfg = ModelConfig {
        architecture: ModelArchitecture::Qwen,
        vocab_size: 64,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 96,
        max_seq_len: 128,
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: false,
        head_dim_override: Some(16),
        has_qkv_bias: false,
        has_qk_norm: true,
        rope_style: RopeStyle::HalfSplit,
        ..ModelConfig::default()
    };
    assert_eq!(cfg.q_dim(), 64);
    assert_ne!(cfg.q_dim(), cfg.d_model);
    assert_prefill_decode_and_scalar_parity(cfg, 0.06);
}

#[test]
fn llama_gguf_interleaved_rope_and_sliding_window_parity() {
    let cfg = ModelConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 64,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 1, // MQA
        d_ff: 128,
        max_seq_len: 128,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_embeddings: false,
        rope_style: RopeStyle::Interleaved,
        rope_scaling_factor: 2.0,
        sliding_window: Some(4),
        ..ModelConfig::default()
    };
    assert_prefill_decode_and_scalar_parity(cfg, 0.05);
}

fn write_safetensors_file(path: &std::path::Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = String::from("{");
    let mut payload = Vec::new();
    for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        let shape_s: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    header.push('}');
    let hdr_bytes = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hdr_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(path, file_bytes).unwrap();
}

#[test]
fn sharded_safetensors_qwen2_load_and_convert_to_nsm_matches_logits() {
    let dir = std::env::temp_dir().join("ns_test_st_sharded_qwen2");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let cfg_json = r#"{
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 32,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    }"#;
    fs::write(dir.join("config.json"), cfg_json).unwrap();

    let f32_bytes = |n: usize, seed: u32| -> Vec<u8> {
        let mut s = seed.wrapping_add(1);
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as f32) / 32768.0 - 1.0) * 0.08;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let ones_bytes = |n: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    };

    let shard1 = vec![
        (
            "model.embed_tokens.weight",
            "F32",
            vec![32, 32],
            f32_bytes(32 * 32, 1),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "F32",
            vec![32],
            ones_bytes(32),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "F32",
            vec![32, 32],
            f32_bytes(32 * 32, 2),
        ),
        (
            "model.layers.0.self_attn.q_proj.bias",
            "F32",
            vec![32],
            f32_bytes(32, 3),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "F32",
            vec![16, 32],
            f32_bytes(16 * 32, 4),
        ),
        (
            "model.layers.0.self_attn.k_proj.bias",
            "F32",
            vec![16],
            f32_bytes(16, 5),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "F32",
            vec![16, 32],
            f32_bytes(16 * 32, 6),
        ),
        (
            "model.layers.0.self_attn.v_proj.bias",
            "F32",
            vec![16],
            f32_bytes(16, 7),
        ),
    ];
    let shard2 = vec![
        (
            "model.layers.0.self_attn.o_proj.weight",
            "F32",
            vec![32, 32],
            f32_bytes(32 * 32, 8),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "F32",
            vec![32],
            ones_bytes(32),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "F32",
            vec![64, 32],
            f32_bytes(64 * 32, 9),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "F32",
            vec![64, 32],
            f32_bytes(64 * 32, 10),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            "F32",
            vec![32, 64],
            f32_bytes(32 * 64, 11),
        ),
        ("model.norm.weight", "F32", vec![32], ones_bytes(32)),
    ];
    write_safetensors_file(&dir.join("model-00001-of-00002.safetensors"), &shard1);
    write_safetensors_file(&dir.join("model-00002-of-00002.safetensors"), &shard2);

    let mut wmap = String::from("{\"metadata\":{},\"weight_map\":{");
    let mut first = true;
    for (name, _, _, _) in &shard1 {
        if !first {
            wmap.push(',');
        }
        first = false;
        wmap.push_str(&format!("\"{name}\":\"model-00001-of-00002.safetensors\""));
    }
    for (name, _, _, _) in &shard2 {
        wmap.push_str(&format!(",\"{name}\":\"model-00002-of-00002.safetensors\""));
    }
    wmap.push_str("}}");
    fs::write(dir.join("model.safetensors.index.json"), wmap).unwrap();

    // Load sharded SafeTensors directly
    let w_st = Arc::new(ModelWeights::load(&dir, true).unwrap());
    assert!(w_st.config().has_qkv_bias);
    assert_eq!(w_st.format_name(), "SafeTensors");

    // Convert SafeTensors directory -> .nsm (FP32) and reload
    let nsm_path = dir.join("converted.nsm");
    let summary =
        quantize_to_nsm(&dir, &nsm_path, QuantizationOptions::new(DType::F32, false)).unwrap();
    assert_eq!(summary.tensors_written, 14);
    let w_nsm = Arc::new(ModelWeights::load(&nsm_path, true).unwrap());
    assert!(w_nsm.config().has_qkv_bias);

    let be = Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(1)));
    let m_st = TransformerModel::new(Arc::clone(&w_st), Arc::clone(&be)).unwrap();
    let m_nsm = TransformerModel::new(Arc::clone(&w_nsm), be).unwrap();

    let mut kv1 = KvCache::new(w_st.config(), 64, DType::F32).unwrap();
    let mut sc1 = DecodeScratch::new(w_st.config(), 64);
    let mut pf1 = PrefillScratch::default();
    let mut kv2 = KvCache::new(w_nsm.config(), 64, DType::F32).unwrap();
    let mut sc2 = DecodeScratch::new(w_nsm.config(), 64);
    let mut pf2 = PrefillScratch::default();
    let mut prof = Profiler::disabled();

    let toks = [1u32, 4, 9, 15, 22];
    m_st.prefill_tokens(&toks, 0, &mut kv1, &mut sc1, &mut pf1, &mut prof)
        .unwrap();
    m_nsm
        .prefill_tokens(&toks, 0, &mut kv2, &mut sc2, &mut pf2, &mut prof)
        .unwrap();

    let max_ae: f32 = sc1
        .logits
        .iter()
        .zip(&sc2.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        max_ae < 1e-6,
        "SafeTensors -> NSM conversion maxAE={max_ae}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_incompatible_safetensors_geometry_before_model_dispatch() {
    // All payload lengths are internally valid: this is an architecture/schema check,
    // not a container corruption check. Reject before allocating kernel workspaces.
    let cfg = r#"{"model_type":"llama","hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":16,"max_position_embeddings":32,"tie_word_embeddings":true}"#;
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ns_model_geometry_{}_{uniq}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("config.json"), cfg).unwrap();
    let file = dir.join("model.safetensors");
    for (name, dtype, shape, bytes, expected_message) in [
        (
            "model.embed_tokens.weight",
            "F32",
            vec![8, 16],
            16 * 8 * 4,
            "expected shape [16, 8]",
        ),
        (
            "model.embed_tokens.weight",
            "I8",
            vec![16, 8],
            16 * 8,
            "unsupported weight dtype",
        ),
        (
            "model.norm.weight",
            "F32",
            vec![2, 4],
            8 * 4,
            "expected shape [8]",
        ),
    ] {
        let mut tensors = vec![(name, dtype, shape, vec![0; bytes])];
        if name != "model.embed_tokens.weight" {
            tensors.push((
                "model.embed_tokens.weight",
                "F32",
                vec![16, 8],
                vec![0; 16 * 8 * 4],
            ));
        }
        write_safetensors_file(&file, &tensors);
        let err = ModelWeights::load(&file, true).unwrap_err();
        match err {
            ns_core::ModelError::InvalidWeight {
                name: actual,
                reason,
            } => {
                assert_eq!(actual, name);
                assert!(reason.contains(expected_message), "{reason}");
            }
            other => panic!("unexpected loader error: {other}"),
        }
    }
    fs::remove_file(file).unwrap();
    fs::remove_file(dir.join("config.json")).unwrap();
    fs::remove_dir(dir).unwrap();
}
