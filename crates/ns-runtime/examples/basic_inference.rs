//! Minimal public Rust API example for Neural Systems Runtime (`ns-runtime`).
//!
//! Run with:
//! ```bash
//! cargo run --release -p ns-runtime --example basic_inference -- <path/to/model.bin>
//! ```

use std::env;

use ns_runtime::{GenerationConfig, Model, RuntimeConfig, Session};

fn main() -> Result<(), ns_runtime::Error> {
    let model_path = env::args()
        .nth(1)
        .unwrap_or_else(|| "rust_ai_100m_v32.bin".to_string());

    let runtime = RuntimeConfig::default();
    let model = Model::load(&model_path, runtime)?;
    let info = model.info();
    eprintln!(
        "Loaded {} ({} params, dtype={}, backend={} {}T, load={:.1} ms)",
        info.format,
        info.param_count,
        info.weight_dtype,
        info.backend_name,
        info.active_threads,
        info.load_duration.as_secs_f64() * 1000.0,
    );

    let mut session = Session::new(&model)?;
    let result = session.generate("Explain ownership in Rust", &GenerationConfig::default())?;
    println!("{}", result.text);
    eprintln!(
        "[{} tok | prefill={:.1} tok/s | decode={:.1} tok/s | ttft={:.1} ms]",
        result.stats.generated_tokens,
        result.stats.prefill_tok_per_sec,
        result.stats.decode_tok_per_sec,
        result.stats.ttft_ms,
    );
    Ok(())
}
