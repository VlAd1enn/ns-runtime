//! Small public Rust SDK smoke using the same tiny model as examples/c_sdk.
use nc_runtime::{BackendKind, GenerationConfig, Model, RuntimeConfig, Session};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let weights = PathBuf::from(args.next().ok_or("expected weights path")?);
    let tokenizer = PathBuf::from(args.next().ok_or("expected tokenizer path")?);
    let config = RuntimeConfig {
        backend: BackendKind::CpuScalar,
        num_threads: Some(1),
        ..RuntimeConfig::default()
    };
    let model = Model::load_with_tokenizer(weights, tokenizer, config)?;
    let mut session = Session::new(&model)?;
    let generation = GenerationConfig::greedy(4);
    let result = session.generate("hi", &generation)?;
    assert!((1..=4).contains(&result.stats.generated_tokens));
    session.reset();
    let repeated = session.generate("hi", &generation)?;
    assert_eq!(result.text, repeated.text);
    println!(
        "Rust SDK OK: {} generated tokens, {} bytes, deterministic reset.",
        result.stats.generated_tokens,
        result.text.len()
    );
    Ok(())
}
