//! Stage F Example 6: Configuring & Running `RustAI-100M` (99,902,208 params) SFT / Pretraining
//! inside an 8 GiB VRAM budget using BF16 + Gradient Checkpointing + Fused Chunked Linear CE.
//!
//! Usage:
//!   cargo run --release -p nc-train --example train_rustai_100m [optional_init.bin] [optional_sft.jsonl]

use std::path::PathBuf;

use nc_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let init_bin = std::env::args().nth(1).map(PathBuf::from);
    let sft_jsonl = std::env::args().nth(2).map(PathBuf::from);

    let model_cfg = presets::rustai_100m();
    let est = estimate_transformer_training_vram(
        &model_cfg,
        Precision::Bf16,
        4,
        1024,
        GradientCheckpointing::EveryBlock,
        256,
        8 * 1024 * 1024 * 1024,
    );
    println!(
        "RustAI-100M ({} unique params) | 8 GiB SFT Planner -> Est VRAM: {:.1} MiB | Fits: {}",
        est.unique_params,
        est.total_estimated_bytes as f64 / (1024.0 * 1024.0),
        est.fits_budget
    );

    let model = if let Some(ref bin_path) = init_bin
        && bin_path.is_file()
    {
        println!("Loading real R5M1 weights from {} ...", bin_path.display());
        CausalLanguageModel::from_r5m1(bin_path, 0.0, 3150)?
    } else {
        println!(
            "Initializing fresh RustAI-100M weights (pass <init.bin> <sft.jsonl> for real SFT)."
        );
        CausalLanguageModel::new(model_cfg.clone(), 0.0, 3150)?
    };

    let cfg = TrainingConfig {
        run_name: "example_rustai_100m".into(),
        backend: TrainBackend::Auto,
        precision: Precision::Bf16,
        model_config: model_cfg.clone(),
        micro_batch_size: 2,
        grad_accum_steps: 2,
        seq_len: 512,
        max_lr: 4e-5,
        min_lr: 3e-6,
        warmup_steps: 2,
        weight_decay: 0.04,
        grad_clip: 1.0,
        grad_checkpointing: GradientCheckpointing::EveryBlock,
        ce_chunk_size: 256,
        ..TrainingConfig::default()
    };

    let mut trainer = Trainer::new(model, cfg, 10)?;
    println!("Active backend: {}", trainer.backend_label());

    let microbatches: Vec<TokenBatch> = if let Some(ref jsonl) = sft_jsonl
        && jsonl.is_file()
    {
        let ds = SftJsonlDataset::load(jsonl, 512, 0, -100)?;
        println!(
            "Loaded SFT JSONL {} ({} dialogs, {} supervised tokens)",
            jsonl.display(),
            ds.len(),
            ds.total_supervised_tokens
        );
        ds.build_epoch_batches(
            2,
            DataLoaderCursor {
                epoch: 0,
                batch_idx: 0,
                seed: 3150,
            },
            true,
            8,
        )
        .into_iter()
        .take(2)
        .collect()
    } else {
        (0..2i32)
            .map(|idx| TokenBatch {
                bsz: 2,
                seq_len: 512,
                input_ids: (0..1024i32)
                    .map(|i| ((i + idx * 17) % 8190 + 1) as u32)
                    .collect(),
                targets: (0..1024i32)
                    .map(|i| (i + 1 + idx * 17) % 8190 + 1)
                    .collect(),
                all_tokens: 1024,
                non_pad_tokens: 1024,
                supervised_tokens: 1024,
            })
            .collect()
    };

    for _ in 0..2 {
        let rep = trainer.train_step(&microbatches, 0.0)?;
        println!(
            "step {} | loss={:.4} | grad_norm={:.3} | all={:.1} tok/s | vram={:.1} MiB",
            rep.step,
            rep.loss,
            rep.grad_norm,
            rep.all_tok_per_sec(),
            rep.vram_peak_mb
        );
    }
    Ok(())
}
