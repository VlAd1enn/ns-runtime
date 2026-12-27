# ADR-002: Runtime CPUID SIMD Dispatch & Spin-Then-Park ThreadPool

- **Status:** Accepted
- **Date:** 2026-12-21
- **Context:** Hardcoding `-C target-cpu=native` breaks portable binaries on older CPUs, while standard `Mutex`/`Condvar` thread pools add OS kernel wakeup overhead across ~65–113 parallel matrix dispatches per token.
- **Decision:**
  1. Never set `-C target-cpu=native` in workspace Cargo config; instead dispatch `#[target_feature]` `std::arch` kernels (`AVX-512F`, `AVX2+FMA+F16C`, `AVX2+FMA`) dynamically via `is_x86_feature_detected!` with a 100% safe scalar fallback.
  2. Use a spin-then-park `ThreadPool` with `Ordering::SeqCst` Dekker store-load barrier (`generation` / `parked_workers`) and fused multi-matrix dispatches (`Q+K+V` in 1 barrier, `Gate+Up` in 1 barrier).
- **Consequences:**
  - Single portable `898 KB` binary saturates DDR4 memory bandwidth (`32.0 GB/s`, `80.1 tok/s` FP32, `261.9 tok/s` Q8_0, `347.1 tok/s` Q4_0-mixed) while remaining safe on any x86-64 host.
  - Workers drop to 0% CPU when idle between requests and wake in sub-microseconds during active decode.
