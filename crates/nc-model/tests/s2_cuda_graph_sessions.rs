//! Explicit real-device regressions for CUDA model submissions on one shared stream.
#![cfg(feature = "cuda")]

use std::sync::{Arc, Barrier};

use nc_attention::KvCache;
use nc_core::{BackendKind, DType, DeviceError, ModelConfig};
use nc_cpu::CpuBackend;
use nc_cuda::{CudaBackend, CudaExecutionPlan, CudaGraph};
use nc_model::{
    DecodeScratch, GpuSessionState, GpuTransformerWeights, ModelWeights, TransformerModel,
};
use nc_profiler::Profiler;

#[test]
#[ignore = "requires a CUDA GPU with graph support"]
fn failed_and_unwound_captures_release_the_stream() {
    let gpu = CudaBackend::new(0, None).expect("real CUDA device required");
    let stream = gpu.stream();
    let mut dst = gpu.allocator().upload_f32(&[2.0]).unwrap();
    let src = gpu.allocator().upload_f32(&[3.0]).unwrap();
    let failure = CudaGraph::capture(stream, || {
        gpu.add_inplace_f32(&mut dst, &src, 1)?;
        Err(DeviceError::BackendFailure("injected capture error".into()))
    });
    assert!(
        matches!(failure, Err(DeviceError::BackendFailure(msg)) if msg == "injected capture error")
    );
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = CudaGraph::capture(stream, || {
            gpu.add_inplace_f32(&mut dst, &src, 1)?;
            panic!("injected capture panic")
        });
    }));
    assert_eq!(
        panic.unwrap_err().downcast_ref::<&str>().copied(),
        Some("injected capture panic")
    );
    let graph = gpu
        .capture_graph(|| gpu.add_inplace_f32(&mut dst, &src, 1))
        .unwrap();
    graph.launch(stream).unwrap();
    gpu.synchronize().unwrap();
    let mut result = [0.0];
    dst.copy_to_host_f32(&mut result).unwrap();
    assert_eq!(
        result,
        [5.0],
        "only the final successfully launched graph may execute"
    );
}

#[test]
#[ignore = "requires a CUDA GPU with graph replay enabled"]
fn concurrent_model_sessions_match_their_isolated_graph_traces() {
    let cfg = ModelConfig {
        vocab_size: 64,
        d_model: 128,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 256,
        max_seq_len: 16,
        tie_embeddings: true,
        ..ModelConfig::default()
    };
    let gpu = Arc::new(CudaBackend::new(0, None).expect("real CUDA device required"));
    let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.05).unwrap());
    let cpu = TransformerModel::new(
        Arc::clone(&weights),
        Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(1))),
    )
    .unwrap();
    let (free, _) = gpu.context().memory_info().unwrap();
    let plan = CudaExecutionPlan::plan(
        BackendKind::Cuda,
        &cfg,
        DType::F32,
        DType::F32,
        cfg.max_seq_len,
        free,
        Some(cfg.n_layers),
        None,
    );
    let gw = Arc::new(GpuTransformerWeights::upload(gpu, &weights, plan, cfg.max_seq_len).unwrap());
    let new_session = || GpuSessionState::new(Arc::clone(&gw), &cfg, cfg.max_seq_len).unwrap();
    let trace = |mut state: GpuSessionState, ids: &[u32; 5], barrier: Option<&Barrier>| {
        let mut kv = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
        let mut scratch = DecodeScratch::new(&cfg, cfg.max_seq_len);
        let mut prof = Profiler::disabled();
        // Both models first record their own graph, then replay on independent histories.
        if let Some(start) = barrier {
            start.wait();
        }
        let mut out = Vec::new();
        state
            .prefill_tokens(&cpu, &ids[..1], 0, &mut kv, &mut scratch, &mut prof)
            .unwrap();
        assert!(
            state.is_cuda_graph_active(),
            "graph fallback cannot pass this regression"
        );
        out.extend_from_slice(&scratch.logits);
        state
            .prefill_tokens(&cpu, &ids[1..3], 1, &mut kv, &mut scratch, &mut prof)
            .unwrap();
        out.extend_from_slice(&scratch.logits);
        for (pos, &token) in ids.iter().enumerate().skip(3) {
            state
                .forward_token(&cpu, token, pos, &mut kv, &mut scratch, &mut prof, true)
                .unwrap();
            out.extend_from_slice(&scratch.logits);
        }
        assert!(out.iter().all(|v| v.is_finite()));
        out
    };
    let a = [1, 2, 7, 11, 3];
    let b = [31, 5, 15, 23, 8];
    let expected_a = trace(new_session(), &a, None);
    let expected_b = trace(new_session(), &b, None);
    assert_ne!(
        expected_a, expected_b,
        "test inputs must produce distinct traces"
    );
    let sa = new_session();
    let sb = new_session();
    let gate = Barrier::new(2);
    let (got_a, got_b) = std::thread::scope(|s| {
        let ha = s.spawn(|| trace(sa, &a, Some(&gate)));
        let hb = s.spawn(|| trace(sb, &b, Some(&gate)));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    for (got, expected) in [(got_a, expected_a), (got_b, expected_b)] {
        assert_eq!(got.len(), expected.len());
        let max_error = got
            .iter()
            .zip(expected)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_error < 1e-5,
            "isolated/concurrent max logit error={max_error}"
        );
    }
}
