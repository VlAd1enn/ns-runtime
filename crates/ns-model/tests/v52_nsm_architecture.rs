//! Architecture-level acceptance, independent of the container's own shape checks.
use ns_attention::KvCache;
use ns_core::{BackendKind, DType, ModelConfig, ModelError, RopeStyle};
use ns_cpu::CpuBackend;
use ns_formats::{NsmFile, NsmWriteTensor, NsmWriter};
use ns_model::{
    DecodeScratch, ModelWeights, PrefillScratch, QuantizationOptions, TransformerModel,
    quantize_to_nsm,
};
use ns_profiler::Profiler;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_FIXTURE_ID: AtomicUsize = AtomicUsize::new(0);

struct Fixture {
    dir: PathBuf,
    cfg: ModelConfig,
}
impl Fixture {
    fn new() -> Self {
        let seq = NEXT_FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ns-v52-arch-{}-{}-{seq}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let cfg = ModelConfig {
            vocab_size: 64,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 64,
            max_seq_len: 32,
            ..ModelConfig::default()
        };
        let src = dir.join("base.bin");
        let mut f = File::create_new(&src).unwrap();
        f.write_all(b"R5M1").unwrap();
        for n in [
            1,
            cfg.vocab_size,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.d_ff,
            cfg.max_seq_len,
        ] {
            f.write_all(&(n as u32).to_le_bytes()).unwrap();
        }
        f.write_all(&cfg.rope_theta.to_le_bytes()).unwrap();
        f.write_all(&cfg.rms_norm_eps.to_le_bytes()).unwrap();
        for i in 0..cfg.param_count().unwrap() {
            let v = (((i * 19 + 3) % 101) as f32 - 50.0) * 0.004;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        drop(f);
        quantize_to_nsm(
            &src,
            dir.join("base.nsm"),
            QuantizationOptions::new(DType::F32, false),
        )
        .unwrap();
        Self { dir, cfg }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for entry in fs::read_dir(&self.dir).unwrap().flatten() {
            let _ = fs::remove_file(entry.path());
        }
        let _ = fs::remove_dir(&self.dir);
    }
}
fn descriptors(file: &NsmFile) -> Vec<NsmWriteTensor<'_>> {
    file.tensors()
        .iter()
        .map(|t| NsmWriteTensor {
            name: &t.name,
            dtype: t.dtype,
            shape: t.shape.clone(),
            data: file.tensor_bytes(&t.name).unwrap().1,
        })
        .collect()
}
fn logits(path: &Path) -> Vec<f32> {
    let weights = Arc::new(ModelWeights::load(path, true).unwrap());
    let cfg = weights.config().clone();
    let m = TransformerModel::new(
        weights,
        Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(1))),
    )
    .unwrap();
    let mut kv = KvCache::new(&cfg, 8, DType::F32).unwrap();
    let mut s = DecodeScratch::new(&cfg, 8);
    let mut p = Profiler::disabled();
    m.prefill_tokens(
        &[1, 3, 7],
        0,
        &mut kv,
        &mut s,
        &mut PrefillScratch::default(),
        &mut p,
    )
    .unwrap();
    m.forward_token(2, 3, &mut kv, &mut s, &mut p).unwrap();
    assert!(s.logits.iter().all(|v| v.is_finite()));
    assert!(s.logits.iter().any(|v| v.abs() > 1e-5));
    s.logits
}

#[test]
fn tied_f32_roundtrip_reproduces_native_logits_and_untied_uses_its_own_head() {
    let f = Fixture::new();
    let reference = logits(&f.path("base.bin"));
    assert_eq!(reference, logits(&f.path("base.nsm")));
    let n = NsmFile::open(f.path("base.nsm"), true).unwrap();
    let mut ds = descriptors(&n);
    let (_, embedding) = n.tensor_bytes("tok_emb.weight").unwrap();
    let neg: Vec<u8> = embedding
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&v| (-f32::from_le_bytes(v)).to_le_bytes())
        .collect();
    ds.push(NsmWriteTensor {
        name: "lm_head.weight",
        dtype: DType::F32,
        shape: vec![f.cfg.vocab_size, f.cfg.d_model],
        data: &neg,
    });
    let mut cfg = f.cfg.clone();
    cfg.tie_embeddings = false;
    NsmWriter::write_file_new(f.path("untied.nsm"), &cfg, &ds).unwrap();
    let untied = logits(&f.path("untied.nsm"));
    for (a, b) in reference.iter().zip(untied) {
        assert_eq!(-*a, b);
    }
}

#[test]
fn wrong_gqa_axes_wrong_norm_and_missing_untied_head_fail_before_execution() {
    let f = Fixture::new();
    let n = NsmFile::open(f.path("base.nsm"), true).unwrap();
    for (variant, name, replacement) in [
        ("axes.nsm", "layers.0.attn.wk.weight", vec![32, 16]),
        ("norm.nsm", "layers.0.attn_norm.weight", vec![1, 32]),
    ] {
        let mut ds = descriptors(&n);
        ds.iter_mut().find(|t| t.name == name).unwrap().shape = replacement;
        let p = f.path(variant);
        NsmWriter::write_file_new(&p, &f.cfg, &ds).unwrap();
        NsmFile::open(&p, true)
            .unwrap()
            .verify_payload_checksum()
            .unwrap();
        assert!(
            matches!(ModelWeights::load(&p,true),Err(ModelError::InvalidWeight{name:bad,..}) if bad==name)
        );
    }
    let mut cfg = f.cfg.clone();
    cfg.tie_embeddings = false;
    let p = f.path("missing-head.nsm");
    NsmWriter::write_file_new(&p, &cfg, &descriptors(&n)).unwrap();
    assert!(
        matches!(ModelWeights::load(p,true),Err(ModelError::InvalidWeight{name,..}) if name=="lm_head.weight")
    );
}

#[test]
fn nsm1_rejects_unrepresentable_semantics_without_touching_destination() {
    let f = Fixture::new();
    let n = NsmFile::open(f.path("base.nsm"), true).unwrap();
    for cfg in [
        ModelConfig {
            head_dim_override: Some(32),
            ..f.cfg.clone()
        },
        ModelConfig {
            rope_style: RopeStyle::Interleaved,
            ..f.cfg.clone()
        },
        ModelConfig {
            rope_scaling_factor: 2.0,
            ..f.cfg.clone()
        },
        ModelConfig {
            sliding_window: Some(4),
            ..f.cfg.clone()
        },
    ] {
        let p = f.path("refused.nsm");
        cfg.validate().unwrap();
        let err = NsmWriter::write_file_new(&p, &cfg, &descriptors(&n)).unwrap_err();
        assert!(err.to_string().contains("NSM1 cannot represent"));
        assert!(!p.exists());
    }
    let cfg = ModelConfig {
        head_dim_override: Some(f.cfg.d_model / f.cfg.n_heads),
        ..f.cfg.clone()
    };
    let p = f.path("redundant.nsm");
    NsmWriter::write_file_new(&p, &cfg, &descriptors(&n)).unwrap();
    assert_eq!(logits(&p), logits(&f.path("base.bin")));
}

#[test]
fn explicit_safetensors_tying_is_respected_without_breaking_legacy_tied_files() {
    // All values originate in the same tiny native checkpoint. Only container
    // names/metadata change, so the complete native logits should be identical.
    let f = Fixture::new();
    let n = NsmFile::open(f.path("base.nsm"), true).unwrap();
    let mut metadata = Vec::new();
    let mut payload = Vec::new();
    for t in descriptors(&n) {
        let start = payload.len();
        payload.extend_from_slice(t.data);
        metadata.push(format!(
            r#""{}":{{"dtype":"F32","shape":{:?},"data_offsets":[{},{}]}}"#,
            t.name,
            t.shape,
            start,
            payload.len()
        ));
    }
    let mut header = format!("{{{}}}", metadata.join(",")).into_bytes();
    header.resize(header.len().div_ceil(8) * 8, b' ');
    let path = f.path("model.safetensors");
    let mut out = File::create_new(&path).unwrap();
    out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    out.write_all(&header).unwrap();
    out.write_all(&payload).unwrap();
    drop(out);
    let common = r#"{"model_type":"llama","hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":64,"max_position_embeddings":32,"rope_theta":50000,"rms_norm_eps":0.000001"#;
    let expected = logits(&f.path("base.bin"));
    for field in ["", r#","tie_word_embeddings":true"#] {
        fs::write(f.path("config.json"), format!("{common}{field}}}")).unwrap();
        assert_eq!(logits(&path), expected);
    }
    let missing = format!("{common},\"tie_word_embeddings\":false}}");
    fs::write(f.path("config.json"), missing).unwrap();
    assert!(
        matches!(ModelWeights::load(&path,true),Err(ModelError::InvalidWeight{name,..}) if name=="lm_head.weight")
    );
    // The converter also consumes the common bundle: refuse before creating output.
    let dst = f.path("invalid.nsm");
    assert!(quantize_to_nsm(&path, &dst, QuantizationOptions::new(DType::F32, false)).is_err());
    assert!(!dst.exists());
    fs::write(
        f.path("config.json"),
        format!("{common},\"tie_word_embeddings\":\"false\"}}"),
    )
    .unwrap();
    assert!(matches!(
        ModelWeights::load(&path, true),
        Err(ModelError::InvalidConfig(_))
    ));
}
