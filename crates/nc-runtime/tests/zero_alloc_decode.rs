//! Verifies ZERO heap allocations inside the hot decode step (`forward_token` + `SamplingWorkspace::sample`)
//! after session warmup (Section 7 & Section 23 requirement).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use nc_attention::KvCache;
use nc_core::{BackendKind, DType, GenerationConfig, ModelArchitecture, ModelConfig};
use nc_cpu::CpuBackend;
use nc_model::{DecodeScratch, ModelWeights, TransformerModel};
use nc_profiler::Profiler;
use nc_sampling::{SamplerRng, SamplingWorkspace};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System`, only incrementing an atomic counter when enabled.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding unchanged `layout` to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding unchanged `ptr` and `layout` to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn zero_heap_allocations_in_decode_hot_loop() {
    // Dimensions large enough (work = 256 * 512 = 131,072 >= 120,000) to actively exercise
    // multi-threaded `ThreadPool::parallel_for` dispatch on every decode token!
    let cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 256,
        d_model: 256,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 512,
        max_seq_len: 128,
        rope_theta: 50000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    let weights = Arc::new(ModelWeights::synthetic_f32(cfg.clone(), 0.05).unwrap());
    let backend = Arc::new(CpuBackend::new(BackendKind::CpuSimd, Some(4)));
    let model = TransformerModel::new(weights, backend).unwrap();

    let mut kv = KvCache::new(&cfg, cfg.max_seq_len, DType::F32).unwrap();
    let mut scratch = DecodeScratch::new(&cfg, cfg.max_seq_len);
    let mut sampler = SamplingWorkspace::new(cfg.vocab_size);
    let mut profiler = Profiler::disabled();
    let mut rng = SamplerRng::new(42);
    let gen_cfg = GenerationConfig::chat();

    let mut history = Vec::with_capacity(64);
    let mut generated = Vec::with_capacity(64);

    // Warmup 2 tokens (ensures all worker threads finish OS TLS / condvar init before measurement)
    let mut tok = 1u32;
    for pos in 0..2 {
        model
            .forward_token(tok, pos, &mut kv, &mut scratch, &mut profiler)
            .unwrap();
        let out = sampler.sample(&scratch.logits, &history, &generated, &gen_cfg, &mut rng);
        tok = out.token_id;
        history.push(tok);
        generated.push(tok);
    }

    // Enable strict global allocation counting across 20 full parallel decode + sampling steps!
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for pos in 2..22 {
        model
            .forward_token(tok, pos, &mut kv, &mut scratch, &mut profiler)
            .unwrap();
        let out = sampler.sample(&scratch.logits, &history, &generated, &gen_cfg, &mut rng);
        tok = out.token_id;
        history.push(tok);
        generated.push(tok);
    }

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations across 20 multi-threaded decode+sample steps, observed {allocs}"
    );
}
