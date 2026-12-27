use ns_attention::KvCache;
use ns_core::{BackendKind, DType, ModelArchitecture, ModelConfig};
use ns_cpu::CpuBackend;
use ns_formats::NsmFile;
use ns_model::{
    DecodeScratch, ModelWeights, PrefillScratch, QuantizationOptions, TransformerModel,
    quantize_auto_to_nsm, quantize_to_nsm,
};
use ns_profiler::Profiler;
use ns_quant::compare_logits_quality;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture {
    dir: PathBuf,
    source: PathBuf,
}
impl Fixture {
    fn new(width: usize, heads: usize) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "ns_budget_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let source = dir.join("source.bin");
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 128,
            d_model: width,
            n_layers: 1,
            n_heads: heads,
            n_kv_heads: heads,
            d_ff: 2 * width,
            max_seq_len: 64,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let mut f = fs::File::create_new(&source).unwrap();
        f.write_all(b"R5M1").unwrap();
        for v in [
            1,
            cfg.vocab_size,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.d_ff,
            cfg.max_seq_len,
        ] {
            f.write_all(&(v as u32).to_le_bytes()).unwrap();
        }
        f.write_all(&cfg.rope_theta.to_le_bytes()).unwrap();
        f.write_all(&cfg.rms_norm_eps.to_le_bytes()).unwrap();
        // Nonconstant deterministic weights; actual native loading and forward inference.
        for i in 0..cfg.param_count().unwrap() {
            let v = (((i * 13) % 97) as f32 - 48.0) * 0.005;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        Self { dir, source }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for name in [
            "source.bin",
            "f16.nsm",
            "q4.nsm",
            "auto.nsm",
            "small.nsm",
            "blocked.nsm",
            "absent.nsm",
            "source-alias.nsm",
        ] {
            let _ = fs::remove_file(self.path(name));
        }
        let _ = fs::remove_dir(&self.dir);
    }
}

fn logits(path: &Path) -> Vec<f32> {
    let weights = Arc::new(ModelWeights::load(path, true).unwrap());
    let cfg = weights.config().clone();
    let model = TransformerModel::new(
        weights,
        Arc::new(CpuBackend::new(BackendKind::CpuScalar, Some(1))),
    )
    .unwrap();
    let mut kv = KvCache::new(&cfg, 64, DType::F32).unwrap();
    let mut scratch = DecodeScratch::new(&cfg, 64);
    let mut prefill = PrefillScratch::default();
    let mut profiler = Profiler::disabled();
    model
        .prefill_tokens(
            &[1, 7, 19],
            0,
            &mut kv,
            &mut scratch,
            &mut prefill,
            &mut profiler,
        )
        .unwrap();
    assert!(scratch.logits.iter().all(|v| v.is_finite()));
    scratch.logits
}

#[test]
fn exact_budget_preserves_f16_when_it_fits_and_compresses_to_a_real_smaller_nsm() {
    let f = Fixture::new(32, 2);
    let f16 = quantize_to_nsm(
        &f.source,
        f.path("f16.nsm"),
        QuantizationOptions::new(DType::F16, false),
    )
    .unwrap();
    let q4 = quantize_to_nsm(
        &f.source,
        f.path("q4.nsm"),
        QuantizationOptions::new(DType::Q4_0, false),
    )
    .unwrap();
    let auto =
        quantize_auto_to_nsm(&f.source, f.path("auto.nsm"), f16.output_bytes, false).unwrap();
    assert!(auto.fits_budget && auto.plan.fits_budget);
    assert_eq!(auto.plan.estimated_bytes, f16.output_bytes);
    assert_eq!(auto.output_bytes, f16.output_bytes);
    assert!(
        auto.plan
            .assignments
            .iter()
            .all(|(_, d)| matches!(d, DType::F32 | DType::F16))
    );
    // Identical byte encoding and layout when the same precision fits.
    assert_eq!(
        fs::read(f.path("auto.nsm")).unwrap(),
        fs::read(f.path("f16.nsm")).unwrap()
    );

    let smaller =
        quantize_auto_to_nsm(&f.source, f.path("small.nsm"), q4.output_bytes, false).unwrap();
    assert!(smaller.fits_budget);
    assert!(smaller.output_bytes <= q4.output_bytes && smaller.output_bytes < f16.output_bytes);
    assert_eq!(smaller.plan.estimated_bytes, smaller.output_bytes);
    assert_eq!(
        fs::metadata(f.path("small.nsm")).unwrap().len(),
        smaller.output_bytes as u64
    );
    assert!(
        smaller
            .plan
            .assignments
            .iter()
            .any(|(_, dtype)| dtype.is_quantized())
    );
    let file = NsmFile::open(f.path("small.nsm"), true).unwrap();
    file.verify_payload_checksum().unwrap();
    assert_eq!(
        file.config().param_count(),
        NsmFile::open(f.path("f16.nsm"), true)
            .unwrap()
            .config()
            .param_count()
    );
    let reference = logits(&f.source);
    let dense = logits(&f.path("auto.nsm"));
    let packed = logits(&f.path("small.nsm"));
    let dense_quality = compare_logits_quality(&reference, &dense);
    let packed_quality = compare_logits_quality(&reference, &packed);
    assert!(dense_quality.max_abs_diff < 0.05);
    assert!(
        packed_quality.kl_divergence.is_finite() && packed_quality.cosine_similarity.is_finite()
    );
    println!(
        "B10 tiny native fixture: source={} F16={} Q4-target={} mixed={} bytes; params={:?}; F16 max_abs={:.7}; mixed max_abs={:.7}, KL={:.7}, top1={}, top5={:.3}",
        smaller.source_bytes,
        f16.output_bytes,
        q4.output_bytes,
        smaller.output_bytes,
        file.config().param_count(),
        dense_quality.max_abs_diff,
        packed_quality.max_abs_diff,
        packed_quality.kl_divergence,
        packed_quality.top1_match,
        packed_quality.top5_overlap
    );
}

#[test]
fn impossible_budget_never_creates_or_overwrites_destination() {
    let f = Fixture::new(32, 2);
    let before = fs::read(&f.source).unwrap();
    let blocked = f.path("blocked.nsm");
    fs::write(&blocked, b"preserve me").unwrap();
    for path in [blocked.clone(), f.path("absent.nsm")] {
        let err = quantize_auto_to_nsm(&f.source, &path, 4, false).unwrap_err();
        assert!(err.to_string().contains("below minimum"));
    }
    assert_eq!(fs::read(&blocked).unwrap(), b"preserve me");
    assert!(!f.path("absent.nsm").exists());
    assert_eq!(fs::read(&f.source).unwrap(), before);
}

#[test]
fn feasible_budget_never_replaces_existing_or_linked_input() {
    let f = Fixture::new(32, 2);
    let source_before = fs::read(&f.source).unwrap();
    let blocked = f.path("blocked.nsm");
    let alias = f.path("source-alias.nsm");
    fs::write(&blocked, b"preserve me").unwrap();
    fs::hard_link(&f.source, &alias).unwrap();
    let budget = 1_000_000;
    // A genuinely feasible plan, not merely an impossible-budget rejection.
    for path in [&blocked, &f.source, &alias] {
        assert!(quantize_auto_to_nsm(&f.source, path, budget, false).is_err());
        assert!(
            quantize_to_nsm(&f.source, path, QuantizationOptions::new(DType::F16, false)).is_err()
        );
        assert_eq!(fs::read(&blocked).unwrap(), b"preserve me");
        assert_eq!(fs::read(&f.source).unwrap(), source_before);
        assert_eq!(fs::read(&alias).unwrap(), source_before);
    }
    let fresh = f.path("auto.nsm");
    let written = quantize_auto_to_nsm(&f.source, &fresh, budget, false).unwrap();
    assert!(written.fits_budget);
    let original_nsm = fs::read(&fresh).unwrap();
    assert!(quantize_auto_to_nsm(&f.source, &fresh, budget, true).is_err());
    assert_eq!(fs::read(&fresh).unwrap(), original_nsm);
    NsmFile::open(&fresh, false)
        .unwrap()
        .verify_payload_checksum()
        .unwrap();
}

#[test]
fn incomplete_quant_rows_keep_dense_precision_in_loadable_auto_file() {
    let f = Fixture::new(48, 3);
    // Explicit Q4 cannot encode the incomplete 48-element rows safely.
    assert!(
        quantize_to_nsm(
            &f.source,
            f.path("q4.nsm"),
            QuantizationOptions::new(DType::Q4_0, false)
        )
        .is_err()
    );
    assert!(!f.path("q4.nsm").exists());
    let f16 = quantize_to_nsm(
        &f.source,
        f.path("f16.nsm"),
        QuantizationOptions::new(DType::F16, false),
    )
    .unwrap();
    let compressed =
        quantize_auto_to_nsm(&f.source, f.path("auto.nsm"), f16.output_bytes - 256, false).unwrap();
    assert!(compressed.fits_budget && compressed.output_bytes < f16.output_bytes);
    let file = NsmFile::open(f.path("auto.nsm"), true).unwrap();
    file.verify_payload_checksum().unwrap();
    let mut packed = 0;
    for t in file.tensors() {
        if t.dtype.is_quantized() {
            packed += 1;
            assert!(t.shape.last().unwrap().is_multiple_of(t.dtype.block_size()));
        } else if t.shape.len() == 2 && !t.shape.last().unwrap().is_multiple_of(32) {
            assert_eq!(t.dtype, DType::F16);
        }
    }
    assert!(packed > 0);
    assert!(logits(&f.path("auto.nsm")).iter().all(|x| x.is_finite()));
}
