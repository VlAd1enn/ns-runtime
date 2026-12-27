//! Actual native model loads across HF/GGUF aliases and portable CPU dispatch.

use nc_core::{
    ArchitectureRegistry, BackendKind, CpuFeatures, Device, ModelArchitecture, ModelError,
    RopeStyle, RuntimeConfig,
};
use nc_cpu::{CpuBackend, CpuKernelLevel};
use nc_model::ModelWeights;
use nc_runtime::{
    GenerationConfig, Model, PromptMode, Session,
    backends::{BackendAvailability, BackendCatalog},
};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("nc_registry_{}_{stamp}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        // Only files created in this uniquely owned fixture; no recursive removal.
        for directory in ["hf", "hf_alias"] {
            let path = self.0.join(directory);
            for name in ["config.json", "model.safetensors"] {
                let _ = fs::remove_file(path.join(name));
            }
            let _ = fs::remove_dir(path);
        }
        for name in ["model.gguf", "alias.gguf", "tokenizer.bin"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}
fn file(path: &Path, bytes: &[u8]) {
    File::create_new(path).unwrap().write_all(bytes).unwrap();
}
fn push32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_le_bytes());
}
fn push64(out: &mut Vec<u8>, value: u64) {
    out.extend(value.to_le_bytes());
}
fn string(out: &mut Vec<u8>, value: &str) {
    push64(out, value.len() as u64);
    out.extend(value.as_bytes());
}
fn align(out: &mut Vec<u8>, multiple: usize, pad: u8) {
    out.resize(out.len().div_ceil(multiple) * multiple, pad);
}

struct Tensor {
    hf: &'static str,
    gguf: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}
fn tensors() -> Vec<Tensor> {
    [
        (
            "model.embed_tokens.weight",
            "token_embd.weight",
            vec![280, 8],
        ),
        ("model.norm.weight", "output_norm.weight", vec![8]),
        (
            "model.layers.0.input_layernorm.weight",
            "blk.0.attn_norm.weight",
            vec![8],
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "blk.0.attn_q.weight",
            vec![8, 8],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "blk.0.attn_k.weight",
            vec![4, 8],
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "blk.0.attn_v.weight",
            vec![4, 8],
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "blk.0.attn_output.weight",
            vec![8, 8],
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "blk.0.ffn_norm.weight",
            vec![8],
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "blk.0.ffn_gate.weight",
            vec![16, 8],
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "blk.0.ffn_up.weight",
            vec![16, 8],
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            "blk.0.ffn_down.weight",
            vec![8, 16],
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (hf, gguf, shape))| {
        let bytes = (0..shape.iter().product::<usize>())
            .flat_map(|i| {
                let value = if shape.len() == 1 {
                    1.0
                } else {
                    ((((i * 37 + index * 11) % 101) as f32) - 50.0) * 0.004
                };
                value.to_le_bytes()
            })
            .collect();
        Tensor {
            hf,
            gguf,
            shape,
            bytes,
        }
    })
    .collect()
}
fn tokenizer(path: &Path) {
    let mut out = b"R5TK".to_vec();
    for x in [1, 280, 10, 0] {
        push32(&mut out, x);
    }
    for b in 0..256 {
        push32(&mut out, 10 + b);
    }
    for symbol in [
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
    ] {
        out.push(1);
        out.extend((symbol.len() as u16).to_le_bytes());
        out.extend(symbol.as_bytes());
    }
    for b in 0u8..=255 {
        out.extend([0, 1, 0, b]);
    }
    for _ in 266..280 {
        out.extend([0, 0, 0]);
    }
    file(path, &out);
}
fn hf(dir: &Path, arch: &str, tensors: &[Tensor]) {
    fs::create_dir(dir).unwrap();
    let config = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{arch}","vocab_size":280,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":16,"max_position_embeddings":64,"rope_theta":10000.0,"rms_norm_eps":0.00001,"tie_word_embeddings":true}}"#
    );
    file(&dir.join("config.json"), config.as_bytes());
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (i, t) in tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let start = data.len();
        data.extend(&t.bytes);
        let shape = t
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            r#""{}":{{"dtype":"F32","shape":[{shape}],"data_offsets":[{start},{}]}}"#,
            t.hf,
            data.len()
        ));
    }
    header.push('}');
    let mut header = header.into_bytes();
    align(&mut header, 8, b' ');
    let mut out = Vec::new();
    push64(&mut out, header.len() as u64);
    out.extend(header);
    out.extend(data);
    file(&dir.join("model.safetensors"), &out);
}
fn gguf(path: &Path, arch: &str, tensors: &[Tensor]) {
    let mut out = b"GGUF".to_vec();
    push32(&mut out, 3);
    push64(&mut out, tensors.len() as u64);
    push64(&mut out, 9);
    string(&mut out, "general.architecture");
    push32(&mut out, 8);
    string(&mut out, arch);
    for (key, value) in [
        ("block_count", 1),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("feed_forward_length", 16),
        ("context_length", 64),
        ("vocab_size", 280),
    ] {
        string(&mut out, &format!("{arch}.{key}"));
        push32(&mut out, 4);
        push32(&mut out, value);
    }
    string(
        &mut out,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
    );
    push32(&mut out, 6);
    out.extend(0.00001f32.to_le_bytes());
    let mut data = Vec::new();
    for t in tensors {
        align(&mut data, 32, 0);
        let offset = data.len();
        string(&mut out, t.gguf);
        push32(&mut out, t.shape.len() as u32);
        for &d in t.shape.iter().rev() {
            push64(&mut out, d as u64);
        }
        push32(&mut out, 0);
        push64(&mut out, offset as u64);
        data.extend(&t.bytes);
    }
    align(&mut out, 32, 0);
    out.extend(data);
    file(path, &out);
}
fn output(model: &Model) -> (String, Vec<u32>) {
    let mut session = Session::new(model).unwrap();
    let result = session
        .generate_with_options(
            "abc",
            PromptMode::Complete,
            None,
            "",
            &GenerationConfig::greedy(4),
            None,
            |_| true,
        )
        .unwrap();
    (result.text, result.token_ids)
}
fn logits(model: &Model) -> Vec<f32> {
    let cfg = model.config();
    let mut cache = nc_attention::KvCache::new(cfg, 64, nc_core::DType::F32).unwrap();
    let mut scratch = nc_model::DecodeScratch::new(cfg, 64);
    let mut profiler = nc_profiler::Profiler::disabled();
    for (p, token) in [10u32, 20, 30].into_iter().enumerate() {
        model
            .transformer()
            .forward_token(token, p, &mut cache, &mut scratch, &mut profiler)
            .unwrap();
    }
    scratch.logits
}

#[test]
fn explicit_registry_drives_actual_hf_and_gguf_inference() {
    let fixture = Fixture::new();
    let tensors = tensors();
    let canonical = fixture.0.join("hf");
    let alias = fixture.0.join("hf_alias");
    let canonical_gguf = fixture.0.join("model.gguf");
    let alias_gguf = fixture.0.join("alias.gguf");
    let tokenizer_path = fixture.0.join("tokenizer.bin");
    tokenizer(&tokenizer_path);
    hf(&canonical, "qwen2", &tensors);
    hf(&alias, "local-qwen-v1", &tensors);
    gguf(&canonical_gguf, "qwen2", &tensors);
    gguf(&alias_gguf, "local-qwen-v1", &tensors);
    let mut registry = ArchitectureRegistry::default();
    assert!(matches!(
        ModelWeights::load(&alias, true),
        Err(ModelError::UnsupportedArchitecture(_))
    ));
    assert!(matches!(
        ModelWeights::load(&alias_gguf, true),
        Err(ModelError::UnsupportedArchitecture(_))
    ));
    registry
        .register_alias("Local-Qwen-V1", ModelArchitecture::Qwen)
        .unwrap();
    assert!(
        registry
            .register_alias("LOCAL-QWEN-V1", ModelArchitecture::Llama)
            .is_err()
    );
    let runtime = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        num_threads: Some(1),
        ..Default::default()
    };
    let canonical_hf =
        Model::load_with_tokenizer(&canonical, &tokenizer_path, runtime.clone()).unwrap();
    let alias_hf = Model::load_with_tokenizer_and_registry(
        &alias,
        &tokenizer_path,
        runtime.clone(),
        &registry,
    )
    .unwrap();
    let canonical_gg =
        Model::load_with_tokenizer(&canonical_gguf, &tokenizer_path, runtime.clone()).unwrap();
    let alias_gg =
        Model::load_with_tokenizer_and_registry(&alias_gguf, &tokenizer_path, runtime, &registry)
            .unwrap();
    for model in [&canonical_hf, &alias_hf, &canonical_gg, &alias_gg] {
        assert_eq!(model.config().architecture, ModelArchitecture::Qwen);
        assert_eq!(model.config().rope_style, RopeStyle::HalfSplit);
    }
    let reference = logits(&canonical_hf);
    assert!(reference.iter().all(|v| v.is_finite()));
    for candidate in [&alias_hf, &canonical_gg, &alias_gg] {
        assert_eq!(reference, logits(candidate));
        assert_eq!(output(&canonical_hf), output(candidate));
    }
    assert!(
        alias_gg
            .architecture_registry()
            .resolve("local-qwen-v1")
            .is_some()
    );
    assert!(
        ArchitectureRegistry::default()
            .resolve("local-qwen-v1")
            .is_none()
    );
}

#[test]
fn portable_catalog_uses_real_cpu_implementations_and_honest_availability() {
    let catalog = BackendCatalog::discover();
    assert_eq!(catalog.all().len(), 5);
    assert_eq!(
        catalog.get(BackendKind::Wgpu).availability,
        BackendAvailability::Unavailable
    );
    assert!(catalog.open_portable(BackendKind::Wgpu, Some(1)).is_err());
    assert!(catalog.open_portable(BackendKind::Cuda, Some(1)).is_err());
    let cuda_expected = if cfg!(feature = "cuda") {
        BackendAvailability::CompiledUnchecked
    } else {
        BackendAvailability::Unavailable
    };
    assert_eq!(catalog.get(BackendKind::Cuda).availability, cuda_expected);
    for policy in [
        BackendKind::Auto,
        BackendKind::CpuScalar,
        BackendKind::CpuSimd,
    ] {
        let backend = catalog.open_portable(policy, Some(1)).unwrap();
        assert_eq!(backend.device(), Device::Cpu);
        assert_eq!(
            backend.name(),
            catalog.get(policy).cpu_kernel.unwrap().name()
        );
        let mut out = [0.0; 2];
        backend
            .matvec_f32(&mut out, &[1., 2., 3., 4.], &[2., -1.], 2, 2)
            .unwrap();
        assert_eq!(out, [0., 2.]);
    }
    assert!(CpuBackend::new_checked(BackendKind::Cuda, Some(1)).is_err());
    let flags = CpuFeatures {
        avx512f: true,
        ..Default::default()
    };
    assert_eq!(
        CpuKernelLevel::for_features(BackendKind::CpuSimd, flags),
        CpuKernelLevel::Scalar
    );
    let flags = CpuFeatures {
        avx512f: true,
        avx2: true,
        fma: true,
        ..Default::default()
    };
    assert_eq!(
        CpuKernelLevel::for_features(BackendKind::CpuScalar, flags),
        CpuKernelLevel::Scalar
    );
    let expected = if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
        CpuKernelLevel::Avx512
    } else {
        CpuKernelLevel::Scalar
    };
    assert_eq!(
        CpuKernelLevel::for_features(BackendKind::CpuSimd, flags),
        expected
    );
}

#[test]
fn alias_conflicts_and_invalid_identifiers_fail_closed() {
    let mut registry = ArchitectureRegistry::default();
    assert!(
        registry
            .register_alias("qwen2", ModelArchitecture::Llama)
            .is_err()
    );
    assert!(
        registry
            .register_alias("../model", ModelArchitecture::Llama)
            .is_err()
    );
    assert!(
        registry
            .register_alias("unknown-model", ModelArchitecture::Unknown)
            .is_err()
    );
    assert!(registry.resolve_hf("LlamaForCausalLM", "qwen2").is_err());
    assert_eq!(
        registry.resolve_hf("UnlistedWrapper", "llama").unwrap(),
        ModelArchitecture::Llama
    );
    assert_eq!(
        registry.resolve_hf("unlisted", "unknown").unwrap(),
        ModelArchitecture::Unknown
    );
}
