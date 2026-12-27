//! Comprehensive integration tests for `ns-runtime`:
//! - Multi-session isolation (shared weights, independent KV-caches)
//! - Seeded determinism and context reset
//! - Cooperative cancellation
//! - Corrupted model/tokenizer file rejection
//! - End-to-end R5M1 -> NSM quantization (F16, BF16, Q8_0, Q4_0) and integrity check

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use ns_core::{DType, GenerationConfig, ModelArchitecture, ModelConfig, RuntimeConfig};
use ns_runtime::{
    CancellationToken, Model, PromptMode, QuantizationOptions, Session, quantize_to_nsm,
};

const R5M1_HEADER_BYTES: usize = 44;

fn write_synthetic_r5m1_and_tokenizer(tag: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("ns_integ_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let weights_path = dir.join("tiny_model.bin");
    let tok_path = dir.join("tokenizer.bin");

    let cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 280,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 128,
        rope_theta: 50000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    // Write valid R5M1 v1 file
    {
        let mut f = File::create(&weights_path).unwrap();
        let mut hdr = Vec::with_capacity(R5M1_HEADER_BYTES);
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
        let mut s = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..total_params {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            let v = (u - 0.5) * 0.25;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }

    // Write valid R5TK v1 byte-level tokenizer matching vocab_size = 280
    {
        let mut f = File::create(&tok_path).unwrap();
        f.write_all(b"R5TK").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&280u32.to_le_bytes()).unwrap();
        f.write_all(&10u32.to_le_bytes()).unwrap();
        f.write_all(&0u32.to_le_bytes()).unwrap(); // 0 merges
        // byte_to_id[0..256] -> ids 10..266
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
            f.write_all(&0u16.to_le_bytes()).unwrap();
        }
    }

    (weights_path, tok_path)
}

#[test]
fn multi_session_isolation_determinism_and_cancellation() {
    let (wp, _tp) = write_synthetic_r5m1_and_tokenizer("sess");
    let model = Model::load(&wp, RuntimeConfig::default()).unwrap();

    // Concurrent independent sessions sharing one immutable Model
    let m1 = model.clone();
    let m2 = model.clone();
    let h1 = thread::spawn(move || {
        let mut s = Session::new(&m1).unwrap();
        let cfg = GenerationConfig::greedy(16);
        let r1 = s
            .generate_with_options(
                "hello world",
                PromptMode::Complete,
                None,
                "",
                &cfg,
                None,
                |_| true,
            )
            .unwrap();
        s.reset();
        let r2 = s
            .generate_with_options(
                "hello world",
                PromptMode::Complete,
                None,
                "",
                &cfg,
                None,
                |_| true,
            )
            .unwrap();
        assert_eq!(
            r1.token_ids, r2.token_ids,
            "reset + greedy must be deterministic"
        );
        r1.token_ids
    });
    let h2 = thread::spawn(move || {
        let mut s = Session::new(&m2).unwrap();
        let cfg = GenerationConfig::greedy(16);
        let r = s
            .generate_with_options(
                "hello world",
                PromptMode::Complete,
                None,
                "",
                &cfg,
                None,
                |_| true,
            )
            .unwrap();
        r.token_ids
    });
    let t1 = h1.join().unwrap();
    let t2 = h2.join().unwrap();
    assert_eq!(
        t1, t2,
        "concurrent sessions must produce identical outputs with no crosstalk"
    );

    // Cancellation via CancellationToken
    let mut s = Session::new(&model).unwrap();
    let cancel = CancellationToken::new();
    cancel.cancel();
    let r_cancel = s
        .generate_with_options(
            "hello",
            PromptMode::Complete,
            None,
            "",
            &GenerationConfig::greedy(32),
            Some(&cancel),
            |_| true,
        )
        .unwrap();
    assert!(r_cancel.cancelled);
    assert_eq!(r_cancel.token_ids.len(), 0);

    // Callback early stop
    let mut seen_chunks = 0usize;
    let r_early = s
        .generate_with_options(
            "hello",
            PromptMode::Complete,
            None,
            "",
            &GenerationConfig::greedy(32),
            None,
            |_| {
                seen_chunks += 1;
                seen_chunks < 3
            },
        )
        .unwrap();
    assert!(r_early.cancelled);
    assert!(r_early.token_ids.len() <= 4);

    let _ = std::fs::remove_dir_all(wp.parent().unwrap());
}

#[test]
fn quantization_pipeline_f16_bf16_q8_q4_and_corruption_rejection() {
    let (wp, tp) = write_synthetic_r5m1_and_tokenizer("quant");
    let dir = wp.parent().unwrap();

    let base_model = Model::load_with_tokenizer(&wp, &tp, RuntimeConfig::default()).unwrap();
    let mut base_sess = Session::new(&base_model).unwrap();
    let ref_logits = base_sess
        .forward_logits(&[1, 15, 22, 33, 44])
        .unwrap()
        .to_vec();

    for (name, opts, min_cos) in [
        ("f16", QuantizationOptions::new(DType::F16, false), 0.999),
        ("bf16", QuantizationOptions::new(DType::BF16, false), 0.99),
        ("q8", QuantizationOptions::new(DType::Q8_0, false), 0.995),
        ("q4", QuantizationOptions::new(DType::Q4_0, true), 0.90),
    ] {
        let out_nsm = dir.join(format!("tiny_{name}.nsm"));
        let summary = quantize_to_nsm(&wp, &out_nsm, opts).unwrap();
        assert!(summary.output_bytes < summary.source_bytes);

        let qm = Model::load_with_tokenizer(&out_nsm, &tp, RuntimeConfig::default()).unwrap();
        qm.verify_integrity().unwrap();
        let mut qs = Session::new(&qm).unwrap();
        let q_logits = qs.forward_logits(&[1, 15, 22, 33, 44]).unwrap().to_vec();
        let cos = cosine_sim(&ref_logits, &q_logits);
        assert!(cos > min_cos, "{name} cosine similarity too low: {cos}");
    }

    // Corrupted model file test: truncated R5M1 must fail cleanly without panic
    let corrupt_path = dir.join("corrupt.bin");
    std::fs::write(&corrupt_path, b"R5M1\x01\x00\x00\x00short").unwrap();
    assert!(Model::load_with_tokenizer(&corrupt_path, &tp, RuntimeConfig::default()).is_err());

    // Memory limit rejection test
    let capped_rt = RuntimeConfig {
        max_memory_bytes: Some(128),
        ..RuntimeConfig::default()
    };
    assert!(Model::load_with_tokenizer(&wp, &tp, capped_rt).is_err());

    let _ = Arc::new(base_model);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn perplexity_bounds_check_f16_kv_and_scalar_vs_simd_session_parity() {
    let (wp, tp) = write_synthetic_r5m1_and_tokenizer("ppl_parity");
    let dir = wp.parent().unwrap();

    let m_scalar = Model::load_with_tokenizer(
        &wp,
        &tp,
        RuntimeConfig {
            backend: ns_core::BackendKind::CpuScalar,
            num_threads: Some(1),
            ..RuntimeConfig::default()
        },
    )
    .unwrap();
    let m_simd = Model::load_with_tokenizer(
        &wp,
        &tp,
        RuntimeConfig {
            backend: ns_core::BackendKind::CpuSimd,
            num_threads: Some(4),
            ..RuntimeConfig::default()
        },
    )
    .unwrap();
    let m_f16kv = Model::load_with_tokenizer(
        &wp,
        &tp,
        RuntimeConfig {
            kv_cache_dtype: DType::F16,
            ..RuntimeConfig::default()
        },
    )
    .unwrap();

    let mut s_sc = Session::new(&m_scalar).unwrap();
    let mut s_si = Session::new(&m_simd).unwrap();
    let mut s_kv = Session::new(&m_f16kv).unwrap();

    let ids = [1u32, 15, 22, 33, 44, 55, 66];
    let l_sc = s_sc.forward_logits(&ids).unwrap().to_vec();
    let l_si = s_si.forward_logits(&ids).unwrap().to_vec();
    let l_inc = s_si.forward_logits_incremental(&ids).unwrap().to_vec();
    let l_kv = s_kv.forward_logits(&ids).unwrap().to_vec();

    let diff_simd: f32 = l_sc
        .iter()
        .zip(&l_si)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let diff_inc: f32 = l_si
        .iter()
        .zip(&l_inc)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let diff_kv: f32 = l_si
        .iter()
        .zip(&l_kv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(diff_simd < 1e-4, "scalar vs simd maxAE={diff_simd}");
    assert!(diff_inc < 1e-4, "prefill vs incremental maxAE={diff_inc}");
    assert!(diff_kv < 1e-2, "f32 vs f16 kv maxAE={diff_kv}");

    // Valid perplexity is finite and > 1.0
    let ppl = s_si.evaluate_perplexity(&ids).unwrap();
    assert!(ppl.is_finite() && ppl >= 1.0);
    // Out-of-vocab target token rejected cleanly (P1-04 regression!)
    assert!(s_si.evaluate_perplexity(&[1, 999_999]).is_err());
    // Too short sequence rejected cleanly
    assert!(s_si.evaluate_perplexity(&[1]).is_err());

    let _ = std::fs::remove_dir_all(dir);
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / ((na.sqrt() * nb.sqrt()) + 1e-12)
}

#[test]
fn registry_service_shares_admission_and_drains_on_close() {
    use ns_runtime::registry::{ModelService, OpenSessionError};
    use std::num::NonZeroUsize;

    let (weights, tokenizer) = write_synthetic_r5m1_and_tokenizer("registry_service");
    {
        let model = Model::load(&weights, RuntimeConfig::default()).unwrap();
        let service = ModelService::new(model, NonZeroUsize::new(1).unwrap());
        let client = service.clone();
        let first = service.try_open_session().unwrap();
        assert_eq!(service.stats().active, 1);
        assert!(matches!(
            client.try_open_session(),
            Err(OpenSessionError::Busy)
        ));
        drop(first);
        let mut next = client.try_open_session().unwrap();
        service.close();
        assert!(matches!(
            client.try_open_session(),
            Err(OpenSessionError::Closed)
        ));
        // Draining does not invalidate already-admitted sessions.
        assert!(next.prefill_prompt_greedy(&[1, 21]).is_ok());
        drop(next);
        assert_eq!(service.stats().active, 0);
        assert!(service.stats().closed);
    }
    std::fs::remove_file(tokenizer).unwrap();
    std::fs::remove_file(&weights).unwrap();
    std::fs::remove_dir(weights.parent().unwrap()).unwrap();
}

#[test]
fn registry_concurrent_snapshots_publish_one_complete_catalog() {
    use ns_runtime::ModelRegistry;
    use std::sync::Barrier;
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ns_snapshot_{}_{nonce}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("models.json");
    ModelRegistry::new().save_to(&path).unwrap();
    let barrier = Arc::new(Barrier::new(4));
    thread::scope(|scope| {
        for i in 0..4 {
            let path = &path;
            let barrier = Arc::clone(&barrier);
            scope.spawn(move || {
                let mut reg = ModelRegistry::new();
                reg.register(format!("writer{i}"), path.with_extension("unused"), None);
                barrier.wait();
                for _ in 0..4 {
                    reg.save_to(path).unwrap();
                    assert_eq!(ModelRegistry::load_from(path).unwrap().list().len(), 1);
                }
            });
        }
    });
    assert_eq!(ModelRegistry::load_from(&path).unwrap().list().len(), 1);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn generation_reserves_only_the_remaining_session_window() {
    let (wp, _) = write_synthetic_r5m1_and_tokenizer("bounded_generation_budget");
    let model = Model::load(
        &wp,
        RuntimeConfig {
            max_context_override: Some(8),
            ..RuntimeConfig::default()
        },
    )
    .unwrap();
    let mut session = Session::new(&model).unwrap();
    let mut config = GenerationConfig::greedy(1024);
    config.return_logprobs = true;
    let input = [10, 11];
    let room = session.max_context() - input.len();
    let out = session
        .generate_from_token_ids(&input, &[], vec![], &config, None, &mut |_| true)
        .unwrap();
    assert_eq!(out.token_ids.len(), room);
    assert_eq!(out.logprobs.len(), room);
    assert!(out.token_ids.capacity() <= room);
    assert!(out.logprobs.capacity() <= room);
}

#[test]
fn static_inference_plan_matches_real_initial_payload_all_cache_dtypes() {
    use ns_core::BackendKind;
    let (path, _) = write_synthetic_r5m1_and_tokenizer("memory_plan_payload");
    let mut payloads = Vec::new();
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::Q8_0,
        DType::Q4_0,
    ] {
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: BackendKind::CpuScalar,
                max_context_override: Some(64),
                kv_cache_dtype: dtype,
                kv_recent_window: 7,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        let plan = Session::planned_initial_allocation(&model).unwrap();
        let before = model.memory_snapshot();
        let session = Session::new(&model).unwrap();
        let observed = model.memory_snapshot();
        assert_eq!(session.max_context(), 64);
        assert_eq!(session.kv_cache_bytes(), plan.kv_cache_bytes);
        assert_eq!(
            observed.kv_cache_bytes - before.kv_cache_bytes,
            plan.kv_cache_bytes
        );
        assert_eq!(
            observed.workspace_bytes - before.workspace_bytes,
            plan.decode_scratch_bytes + plan.sampler_bytes
        );
        assert_eq!(
            observed.total_live_bytes - before.total_live_bytes,
            plan.total_initial_bytes
        );
        assert_eq!(
            observed.peak_live_bytes - before.peak_live_bytes,
            plan.total_initial_bytes
        );
        println!(
            "dtype={dtype} kv_payload={} static_session_payload={}",
            plan.kv_cache_bytes, plan.total_initial_bytes
        );
        payloads.push(plan.kv_cache_bytes);
        drop(session);
        assert_eq!(
            model.memory_snapshot().total_live_bytes,
            before.total_live_bytes
        );
    }
    assert!(payloads[4] < payloads[3] && payloads[3] < payloads[1] && payloads[1] < payloads[0]);
    assert_eq!(payloads[1], payloads[2]);
}

#[test]
fn explicit_host_payload_cap_rejects_before_allocation_and_serializes_sessions() {
    use ns_core::{BackendKind, RuntimeError};
    use std::sync::{Barrier, mpsc};
    let (path, _) = write_synthetic_r5m1_and_tokenizer("memory_plan_cap");
    let base = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        max_context_override: Some(48),
        kv_cache_dtype: DType::Q4_0,
        kv_recent_window: 6,
        ..RuntimeConfig::default()
    };
    let uncapped = Model::load(&path, base.clone()).unwrap();
    let plan = Session::planned_initial_allocation(&uncapped).unwrap();
    let exact = uncapped.memory_snapshot().total_live_bytes + plan.total_initial_bytes;
    drop(uncapped);
    let rejected = Model::load(
        &path,
        RuntimeConfig {
            max_memory_bytes: Some(exact - 1),
            ..base.clone()
        },
    )
    .unwrap();
    let snapshot = rejected.memory_snapshot();
    assert!(matches!(Session::new(&rejected),
        Err(RuntimeError::MemoryLimitExceeded {requested_bytes,limit_bytes})
            if requested_bytes==exact && limit_bytes==exact-1));
    // No published allocation and no transient logical high-water increase.
    assert_eq!(rejected.memory_snapshot(), snapshot);
    drop(rejected);

    let model = Model::load(
        &path,
        RuntimeConfig {
            max_memory_bytes: Some(exact),
            ..base
        },
    )
    .unwrap();
    let initial = model.memory_snapshot();
    let start = Arc::new(Barrier::new(3));
    let (tx, rx) = mpsc::channel();
    let mut joins = Vec::new();
    let mut releases = Vec::new();
    for _ in 0..2 {
        let (m, start, tx) = (model.clone(), Arc::clone(&start), tx.clone());
        let (release_tx, release_rx) = mpsc::channel::<()>();
        releases.push(release_tx);
        joins.push(thread::spawn(move || {
            start.wait();
            let result = Session::new(&m);
            let accepted = result.is_ok();
            let budget_denial = matches!(&result, Err(RuntimeError::MemoryLimitExceeded { .. }));
            tx.send((accepted, budget_denial)).unwrap();
            // Hold the admission until both constructors return, but never
            // strand this worker if the test thread fails before signalling.
            let _ = release_rx.recv_timeout(std::time::Duration::from_secs(10));
            drop(result);
        }));
    }
    drop(tx);
    start.wait();
    let one = rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
    let two = rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
    let live = model.memory_snapshot().total_live_bytes;
    for release in releases {
        release.send(()).unwrap();
    }
    for h in joins {
        h.join().unwrap();
    }
    assert_eq!([one, two].iter().filter(|x| x.0).count(), 1);
    assert_eq!([one, two].iter().filter(|x| x.1).count(), 1);
    assert_eq!(live, exact);
    assert_eq!(
        model.memory_snapshot().total_live_bytes,
        initial.total_live_bytes
    );
    let new_session = Session::new(&model).unwrap();
    assert_eq!(new_session.max_context(), 48); // no silent context change
    assert_eq!(model.memory_snapshot().total_live_bytes, exact);
}

#[test]
fn private_prefix_full_logits_seeded_sampling_and_invalidation() {
    use ns_core::BackendKind;
    let (path, _) = write_synthetic_r5m1_and_tokenizer("prefix_full_logits");
    for backend in [BackendKind::CpuScalar, BackendKind::CpuSimd] {
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend,
                num_threads: Some(1),
                kv_cache_dtype: DType::F32,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        let initial = model.memory_snapshot().total_live_bytes;
        {
            let mut cached = Session::new(&model).unwrap();
            let mut fresh = Session::new(&model).unwrap();
            let before_enable = model.memory_snapshot().total_live_bytes;
            assert!(cached.enable_private_prefix_cache());
            let after_enable = model.memory_snapshot().total_live_bytes;
            assert!(after_enable >= before_enable + 64 * size_of::<u32>());
            assert!(cached.enable_private_prefix_cache()); // idempotent
            assert_eq!(model.memory_snapshot().total_live_bytes, after_enable);
            let tokens: Vec<u32> = (0..108).map(|i| 10 + (i * 13) % 251).collect();
            let mut changed = tokens.clone();
            changed[83] = 12;
            let logits = cached.forward_logits_with_private_prefix(&tokens).unwrap();
            assert_eq!(logits, fresh.forward_logits(&tokens).unwrap());
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            let logits = cached.forward_logits_with_private_prefix(&changed).unwrap();
            let baseline = fresh.forward_logits(&changed).unwrap();
            let max_error = logits
                .iter()
                .zip(baseline.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(logits.iter().all(|v| v.is_finite()));
            assert_eq!(
                logits, baseline,
                "complete chunk replay must preserve all logits"
            );
            assert_eq!(cached.last_reused_prefix_tokens(), 64);
            // The identical 65-token input must still replay, avoiding GEMV
            // versus GEMM comparison with a one-token suffix.
            cached
                .forward_logits_with_private_prefix(&tokens[..65])
                .unwrap();
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            let mut divergent = tokens.clone();
            divergent[13] = 11;
            cached
                .forward_logits_with_private_prefix(&divergent)
                .unwrap();
            assert_eq!(cached.last_reused_prefix_tokens(), 0);

            for mut config in [GenerationConfig::greedy(5), GenerationConfig::chat()] {
                config.max_tokens = 5;
                config.seed = 20261225;
                config.return_logprobs = true;
                cached.forward_logits_with_private_prefix(&tokens).unwrap();
                let a = cached
                    .generate_from_token_ids(&changed, &[], vec![], &config, None, &mut |_| true)
                    .unwrap();
                let b = fresh
                    .generate_from_token_ids(&changed, &[], vec![], &config, None, &mut |_| true)
                    .unwrap();
                assert_eq!(cached.last_reused_prefix_tokens(), 64);
                assert_eq!(fresh.last_reused_prefix_tokens(), 0);
                assert_eq!(a.token_ids, b.token_ids);
                assert_eq!(a.logprobs, b.logprobs);
                assert_eq!(a.text, b.text);
                assert_eq!(a.token_ids.len(), 5);
                assert_eq!(a.logprobs.len(), 5);
            }
            let mut bad = changed.clone();
            bad[90] = u32::MAX;
            assert!(cached.forward_logits_with_private_prefix(&bad).is_err());
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            assert_eq!(
                cached.forward_logits_with_private_prefix(&changed).unwrap(),
                fresh.forward_logits(&changed).unwrap()
            );
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            let cancel = CancellationToken::new();
            cancel.cancel();
            let res = cached
                .generate_from_token_ids(
                    &changed,
                    &[],
                    vec![],
                    &GenerationConfig::greedy(5),
                    Some(&cancel),
                    &mut |_| true,
                )
                .unwrap();
            assert!(res.cancelled);
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            cached.forward_logits_with_private_prefix(&changed).unwrap();
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            // Any raw operation can poison the KV provenance; it must invalidate.
            cached.forward_logits(&tokens).unwrap();
            cached.forward_logits_with_private_prefix(&changed).unwrap();
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            cached.truncate_kv(64);
            cached.forward_logits_with_private_prefix(&changed).unwrap();
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            cached.reset();
            cached.forward_logits_with_private_prefix(&changed).unwrap();
            assert_eq!(cached.last_reused_prefix_tokens(), 0);
            println!(
                "private prefix backend={backend:?}, max_logit_delta={max_error}, actual_reused_tokens=64, logical_metadata_bytes={}",
                after_enable - before_enable
            );
        }
        assert_eq!(model.memory_snapshot().total_live_bytes, initial);
    }
}

#[test]
fn private_prefix_admission_and_unsupported_dtype_fall_back() {
    use ns_core::BackendKind;
    let (path, _) = write_synthetic_r5m1_and_tokenizer("prefix_admission");
    let base = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        num_threads: Some(1),
        kv_cache_dtype: DType::F32,
        ..Default::default()
    };
    let uncapped = Model::load(&path, base.clone()).unwrap();
    let exact = uncapped.memory_snapshot().total_live_bytes
        + Session::planned_initial_allocation(&uncapped)
            .unwrap()
            .total_initial_bytes
        + ns_memory::MemoryPlanner::plan_prefill_workspace(uncapped.config(), 96, 64)
            .unwrap()
            .batch_workspace_bytes;
    drop(uncapped);
    let capped = Model::load(
        &path,
        RuntimeConfig {
            max_memory_bytes: Some(exact),
            ..base.clone()
        },
    )
    .unwrap();
    let mut s = Session::new(&capped).unwrap();
    let prompt = vec![15; 96];
    // The full retained batch workspace now consumes its admitted payload.
    // With no remaining room for private-prefix metadata, unchanged fallback
    // must still return identical logits.
    let expected = s.forward_logits(&prompt).unwrap().to_vec();
    assert!(!s.enable_private_prefix_cache());
    assert_eq!(capped.memory_snapshot().total_live_bytes, exact);
    assert_eq!(
        s.forward_logits_with_private_prefix(&prompt).unwrap(),
        expected
    );
    assert_eq!(
        s.forward_logits_with_private_prefix(&prompt).unwrap(),
        expected
    );
    assert_eq!(s.last_reused_prefix_tokens(), 0);
    for dtype in [DType::F16, DType::Q8_0] {
        let model = Model::load(
            &path,
            RuntimeConfig {
                kv_cache_dtype: dtype,
                ..base.clone()
            },
        )
        .unwrap();
        let mut fallback = Session::new(&model).unwrap();
        assert!(!fallback.enable_private_prefix_cache());
        let expected = fallback.forward_logits(&prompt).unwrap().to_vec();
        assert_eq!(
            fallback
                .forward_logits_with_private_prefix(&prompt)
                .unwrap(),
            expected
        );
        assert_eq!(fallback.last_reused_prefix_tokens(), 0);
    }
}

#[test]
fn dynamically_grown_cpu_prefill_refused_before_existing_kv_mutation() {
    use ns_core::{BackendKind, RuntimeError};
    let (path, _) = write_synthetic_r5m1_and_tokenizer("prefill_dynamic_refusal");
    let config = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        num_threads: Some(1),
        max_context_override: Some(64),
        ..Default::default()
    };
    let baseline = Model::load(&path, config.clone()).unwrap();
    let limit = baseline.memory_snapshot().total_live_bytes
        + Session::planned_initial_allocation(&baseline)
            .unwrap()
            .total_initial_bytes;
    let expected = {
        let mut reference = Session::new_without_quant_panel_workspace(&baseline).unwrap();
        reference.forward_logits(&[15]).unwrap();
        reference.step_token_greedy(16, 1).unwrap()
    };
    drop(baseline);
    let bounded = Model::load(
        &path,
        RuntimeConfig {
            max_memory_bytes: Some(limit),
            ..config
        },
    )
    .unwrap();
    let mut s = Session::new_without_quant_panel_workspace(&bounded).unwrap();
    s.forward_logits(&[15]).unwrap();
    let before = bounded.memory_snapshot();
    assert_eq!(before.total_live_bytes, limit);
    let kv_len = s.kv_sequence_len();
    assert_eq!(kv_len, 1);
    for err in [
        s.forward_logits(&[22, 33]).unwrap_err(),
        s.forward_logits_with_private_prefix(&[22, 33]).unwrap_err(),
    ] {
        assert!(
            matches!(err,RuntimeError::MemoryLimitExceeded{limit_bytes,..} if limit_bytes==limit)
        );
        assert_eq!(bounded.memory_snapshot(), before);
        assert_eq!(s.kv_sequence_len(), kv_len);
    }
    assert_eq!(s.step_token_greedy(16, 1).unwrap(), expected);
    drop(s);
    assert_eq!(bounded.memory_snapshot().workspace_bytes, 0);
}
#[test]
fn quant_panel_session_workspace_admission_isolated_and_actual_prefill() {
    use ns_core::BackendKind;
    let (wp, tp) = write_synthetic_r5m1_and_tokenizer("quant_panel_admission");
    let target = wp.parent().unwrap().join("tiny_q8.nsm");
    quantize_to_nsm(&wp, &target, QuantizationOptions::new(DType::Q8_0, false)).unwrap();
    let config = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        num_threads: Some(1),
        ..Default::default()
    };
    let model = Model::load_with_tokenizer(&target, &tp, config.clone()).unwrap();
    let base_live = model.memory_snapshot().total_live_bytes;
    let prompt = [15u32; 24];
    let mut legacy = Session::new_without_quant_panel_workspace(&model).unwrap();
    assert_eq!(legacy.quant_panel_prefill_bytes(), 0);
    let base_with_one = model.memory_snapshot().total_live_bytes;
    let reference = legacy.forward_logits(&prompt).unwrap().to_vec();
    drop(legacy);
    assert_eq!(model.memory_snapshot().total_live_bytes, base_live);
    let bytes = 4096;
    let mut panel = Session::new_with_quant_panel_workspace(&model, bytes).unwrap();
    assert_eq!(panel.quant_panel_prefill_bytes(), bytes);
    assert_eq!(
        model.memory_snapshot().total_live_bytes,
        base_with_one + bytes
    );
    let candidate = panel.forward_logits(&prompt).unwrap();
    assert!(
        reference
            .iter()
            .zip(candidate)
            .all(|(a, b)| (a - b).abs() <= 1e-4)
    );
    assert!(panel.quant_panel_prefill_calls() > 0);
    drop(panel);
    assert_eq!(model.memory_snapshot().total_live_bytes, base_live);
    drop(model);
    let capped = Model::load_with_tokenizer(
        &target,
        &tp,
        RuntimeConfig {
            max_memory_bytes: Some(base_with_one),
            ..config.clone()
        },
    )
    .unwrap();
    assert!(Session::new_with_quant_panel_workspace(&capped, bytes).is_err());
    assert_eq!(capped.memory_snapshot().total_live_bytes, base_live);
    // Adaptive default cannot exceed the hard named payload budget.
    let capped_default = Session::new(&capped).unwrap();
    assert_eq!(capped_default.quant_panel_prefill_bytes(), 0);
    drop(capped_default);
    let default_model = Model::load_with_tokenizer(&target, &tp, config.clone()).unwrap();
    let mut default_panel = Session::new(&default_model).unwrap();
    assert_eq!(default_panel.quant_panel_prefill_bytes(), 512 * 1024);
    let adaptive = default_panel.forward_logits(&prompt).unwrap();
    assert!(
        reference
            .iter()
            .zip(adaptive)
            .all(|(a, b)| (a - b).abs() <= 1e-4)
    );
    assert!(default_panel.quant_panel_prefill_calls() > 0);
    let f32 = Model::load_with_tokenizer(&wp, &tp, config).unwrap();
    let fallback = Session::new_with_quant_panel_workspace(&f32, bytes).unwrap();
    assert_eq!(fallback.quant_panel_prefill_bytes(), 0);
}
