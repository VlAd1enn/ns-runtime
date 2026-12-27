//! Stage C Example 5: Pretraining `RustAI-5M` (5,029,824 params) natively in Rust.
//!
//! Usage:
//!   cargo run --release -p nc-train --example train_rustai_5m [optional_pretrain_bin_path]

use std::path::PathBuf;

use nc_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data_arg = std::env::args().nth(1).map(PathBuf::from);
    let model_cfg = presets::rustai_5m();
    let precision = Precision::Bf16;
    let mb = 2usize;
    let ga = 2usize;
    let seq = 256usize;

    let est = estimate_transformer_training_vram(
        &model_cfg,
        precision,
        mb,
        seq,
        GradientCheckpointing::Disabled,
        256,
        8 * 1024 * 1024 * 1024,
    );
    println!(
        "RustAI-5M ({} params) | Est VRAM: {:.1} MiB | Fits 8 GiB: {}",
        est.unique_params,
        est.total_estimated_bytes as f64 / (1024.0 * 1024.0),
        est.fits_budget
    );

    let model = CausalLanguageModel::new(model_cfg.clone(), 0.0, 42)?;
    let cfg = TrainingConfig {
        run_name: "example_rustai_5m".into(),
        backend: TrainBackend::Auto,
        precision,
        model_config: model_cfg.clone(),
        micro_batch_size: mb,
        grad_accum_steps: ga,
        seq_len: seq,
        max_lr: 6e-4,
        min_lr: 6e-5,
        warmup_steps: 2,
        weight_decay: 0.04,
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 256,
        ..TrainingConfig::default()
    };

    let steps = 5u64;
    let mut trainer = Trainer::new(model, cfg, steps)?;
    println!("Backend: {}", trainer.backend_label());

    let microbatches: Vec<TokenBatch> = if let Some(path) = data_arg.filter(|p| p.is_file()) {
        let ds = BinaryTokenDataset::open(&path, seq, model_cfg.vocab_size)?;
        println!(
            "Loaded real CPT dataset {} ({} tokens)",
            path.display(),
            ds.num_tokens()
        );
        ds.build_epoch_batches(
            mb,
            DataLoaderCursor {
                epoch: 0,
                batch_idx: 0,
                seed: 42,
            },
            Some(ga),
        )
    } else {
        println!("No CPT .bin argument passed — running deterministic synthetic tokens.");
        (0..ga)
            .map(|g_idx| {
                let mut input_ids = Vec::with_capacity(mb * seq);
                let mut targets = Vec::with_capacity(mb * seq);
                for i in 0..(mb * seq) {
                    let v = ((i + g_idx * 13) % (model_cfg.vocab_size - 2) + 1) as u32;
                    let nxt = ((i + 1 + g_idx * 13) % (model_cfg.vocab_size - 2) + 1) as i32;
                    input_ids.push(v);
                    targets.push(nxt);
                }
                TokenBatch {
                    bsz: mb,
                    seq_len: seq,
                    input_ids,
                    targets,
                    all_tokens: mb * seq,
                    non_pad_tokens: mb * seq,
                    supervised_tokens: mb * seq,
                }
            })
            .collect()
    };

    for _ in 0..steps {
        let rep = trainer.train_step(&microbatches, 0.0)?;
        println!(
            "step {:>2}/{steps} | loss={:.4} | grad_norm={:.3} | {:.1} tok/s | vram={:.1} MiB",
            rep.step,
            rep.loss,
            rep.grad_norm,
            rep.all_tok_per_sec(),
            rep.vram_peak_mb
        );
    }
    Ok(())
}
