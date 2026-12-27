//! Neural Systems Train (`nst`) — Standalone Rust-Native Training CLI (Zero Python!).
//!
//! Subcommands (Spec §20):
//! - `doctor`     — Hardware, CPU SIMD, CUDA driver, cuBLAS, and VRAM diagnostics
//! - `devices`    — Enumerate CPU and CUDA devices
//! - `inspect`    — Inspect an `R5M1`, `NSM1`, or `NSK1` checkpoint/model file
//! - `estimate`   — Pre-flight VRAM & memory breakdown planner (RTX 3070M 8 GB aware)
//! - `train`      — Train from a TOML config file or CLI options
//! - `pretrain`   — Continued Pre-Training (CPT) on `uint16` `.bin` token streams
//! - `sft`        — Supervised Fine-Tuning (SFT) on assistant-masked `.jsonl` dialogs
//! - `resume`     — Resume training from an atomic `NSK1` checkpoint
//! - `evaluate`   — Evaluate validation loss & perplexity on CPT or SFT datasets
//! - `benchmark`  — CUDA-event timed training throughput benchmark (writes JSON + CSV)
//! - `parity`     — Run deterministic Tiny/5M training parity dump for PyTorch cross-checking
//! - `export`     — Zero-Python export from `NSK1` to `NSM1`, `R5M1`, or `SafeTensors`
//! - `profile`    — Detailed Forward / Backward / Optimizer / Data bottleneck breakdown

#[path = "nst/host_admission.rs"]
mod host_admission;

#[path = "nst/policy.rs"]
mod policy;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ns_amp::Precision;
use ns_checkpoint::{TrainingCheckpoint, export_nsm1, export_r5m1, export_safetensors};
use ns_core::{DType, ModelArchitecture, ModelConfig};
use ns_data::{BinaryTokenDataset, DataLoaderCursor, SftJsonlDataset, TokenBatch};
use ns_graph::{GradientCheckpointing, estimate_transformer_training_vram_v3};
use ns_memory::{MemoryBudget, MemoryPlanner, TransformerMemorySpec};
use ns_nn::{CausalLanguageModel, Module, presets};
use ns_train::{RestoreMode, TrainBackend, TrainError, Trainer, TrainingConfig, parse_byte_budget};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("nst {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    // These constraints must not silently disappear under a subcommand
    // whose hand-written parser does not accept them.
    let unparsed_ram =
        matches!(cmd, "estimate" | "autotune" | "parity") && has_flag(rest, "--ram-budget");
    let unparsed_dropout = matches!(cmd, "autotune" | "parity") && has_flag(rest, "--dropout");
    let unsupported_equals = rest
        .iter()
        .any(|arg| arg.starts_with("--ram-budget=") || arg.starts_with("--dropout="));
    let duplicated = ["--ram-budget", "--dropout"]
        .into_iter()
        .find(|key| rest.iter().filter(|arg| arg.as_str() == *key).count() > 1);
    let res = if let Some(key) = duplicated {
        Err(TrainError::Config(format!("duplicate argument {key}")))
    } else if unparsed_ram {
        Err(TrainError::Config(
            "RAM budget is not supported by this nst subcommand".into(),
        ))
    } else if unparsed_dropout {
        Err(TrainError::Config(
            "dropout is not configurable in deterministic parity/autotune probes".into(),
        ))
    } else if unsupported_equals {
        Err(TrainError::Config(
            "use separate argument values for --ram-budget and --dropout".into(),
        ))
    } else {
        match cmd {
            "doctor" => cmd_doctor(),
            "devices" => cmd_devices(),
            "inspect" => cmd_inspect(rest),
            "estimate" => cmd_estimate(rest),
            "train" => cmd_train(rest, None),
            "policy" => policy::run(rest),
            "pretrain" => cmd_train(rest, Some(false)),
            "sft" => cmd_train(rest, Some(true)),
            "resume" => cmd_resume(rest),
            "evaluate" => cmd_evaluate(rest),
            "benchmark" => cmd_benchmark(rest),
            "autotune" => cmd_autotune(rest),
            "parity" => cmd_parity(rest),
            "export" => cmd_export(rest),
            "profile" => cmd_profile(rest),
            other => Err(TrainError::Config(format!(
                "unknown nst subcommand '{other}'. Run `nst --help`."
            ))),
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nst error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_help() {
    println!(
        "Neural Systems Train CLI (nst v{})\n\
         Standalone Rust-native ML training engine (zero Python / zero PyTorch)\n\n\
         USAGE:\n\
           nst <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
           doctor      Diagnose CPU, CUDA Driver, cuBLAS Tensor Cores, and VRAM\n\
           devices     List compute devices available for training\n\
           inspect     Inspect model weights (.bin/.nsm) or training checkpoint (.nsk)\n\
           estimate    Estimate training VRAM breakdown before launch\n\
           train       Run training from --config <file.toml> or CLI flags\n\
           pretrain    Run CPT on uint16 .bin token streams\n\
           sft         Run assistant-masked SFT on pre-tokenized .jsonl datasets\n\
           policy      Bounded CPU GRPO/RLVR, DPO or rejection-DPO on pre-tokenized TSV (policy --help)\n\
           resume      Resume training from an NSK1 checkpoint (--checkpoint <file.nsk>)\n\
           evaluate    Evaluate validation loss & perplexity\n\
           benchmark   Benchmark steady-state training tok/s (CPU or CUDA, FP32/FP16/BF16)\n\
           autotune    Empirically tune attention, CUDA graphs, and AdamW/AdamW8 for hardware\n\
           parity      Run deterministic 1-step & 10-step training parity check\n\
           export      Export NSK1 checkpoint -> NSM1 / R5M1 / SafeTensors (zero Python)\n\
           profile     Profile matched benchmark Forward / Backward / Optimizer timings\n\
           Native CUDA requires --dropout 0. --ram-budget <bytes|MiB|GiB> estimates CPU FP32 AdamW binary CPT (tiny/5m/25m/100m, R5M1 or NSK1 resume). No OS RSS limit.\n\
           Exact training: --exact-resume (CPU FP32 AdamW zero dropout; masked SFT or bounded immutable CPT snapshot), --max-steps H, --stop-at-step K\n\
           Native CUDA training option: --recompute-swiglu-output (experimental memory tradeoff); --store-swiglu-output (default)",
        env!("CARGO_PKG_VERSION")
    );
}

fn arg_val<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_preset(name: &str) -> Result<ModelConfig, TrainError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "tiny" => Ok(ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 256,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 128,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        }),
        "rustai-5m" | "5m" => Ok(presets::rustai_5m()),
        "rustai-25m" | "25m" => Ok(presets::rustai_25m()),
        "rustai-100m" | "100m" => Ok(presets::rustai_100m()),
        other => Err(TrainError::Config(format!(
            "unknown preset '{other}' (expected tiny | 5m | 25m | 100m)"
        ))),
    }
}

fn cmd_doctor() -> Result<(), TrainError> {
    println!("=== Neural Systems Train (nst) System Doctor ===");
    println!("Version:      v{}", env!("CARGO_PKG_VERSION"));
    println!("OS / Arch:    {} / {}", env::consts::OS, env::consts::ARCH);
    println!(
        "CPU Threads:  {}",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    );
    #[cfg(feature = "cuda")]
    {
        match ns_cuda::discover_cuda_devices() {
            Ok(devs) if !devs.is_empty() => {
                for d in &devs {
                    println!(
                        "CUDA [{}]:     {} | sm_{}{} | VRAM {:.2} GiB",
                        d.ordinal,
                        d.name,
                        d.compute_major,
                        d.compute_minor,
                        d.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
                match ns_cuda::CudaBackend::new(0, None) {
                    Ok(gpu) => {
                        println!(
                            "cuBLAS TC:    {}",
                            if let Some(cb) = gpu.cublas() {
                                format!("READY (v{}, {})", cb.version(), cb.library_path())
                            } else {
                                "UNAVAILABLE (PTX fallback)".into()
                            }
                        );
                        println!("PTX Train:    14 kernels JIT-compiled OK");
                    }
                    Err(e) => println!("CUDA Init:    ERROR ({e})"),
                }
            }
            Ok(_) => println!("CUDA:         No NVIDIA CUDA devices detected (CPU-only mode)"),
            Err(e) => println!("CUDA:         Unavailable ({e})"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        println!("CUDA:         Disabled at compile time (--no-default-features CPU-only build)");
    }
    Ok(())
}

fn cmd_devices() -> Result<(), TrainError> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!(
        "cpu:0  | Host CPU ({} logical threads, FP32 Autograd)",
        threads
    );
    #[cfg(feature = "cuda")]
    {
        for d in ns_cuda::discover_cuda_devices().unwrap_or_default() {
            println!(
                "cuda:{} | {} (sm_{}{}, {:.2} GiB VRAM, BF16={})",
                d.ordinal,
                d.name,
                d.compute_major,
                d.compute_minor,
                d.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                d.compute_major >= 8
            );
        }
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), TrainError> {
    let path_str = args.first().ok_or_else(|| {
        TrainError::Config("usage: nst inspect <file.nsk|file.bin|file.nsm>".into())
    })?;
    let path = Path::new(path_str);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "nsk" => {
            let ckpt = TrainingCheckpoint::load(path)?;
            println!("Format:       NSK1 (CRC32 verified)");
            println!(
                "Architecture: {} | d={} L={} H={}/{} ff={} V={}",
                ckpt.config.architecture,
                ckpt.config.d_model,
                ckpt.config.n_layers,
                ckpt.config.n_heads,
                ckpt.config.n_kv_heads,
                ckpt.config.d_ff,
                ckpt.config.vocab_size
            );
            println!(
                "Progress:     epoch={} step={} tokens={} sup_tokens={}",
                ckpt.progress.epoch,
                ckpt.progress.global_step,
                ckpt.progress.tokens_seen,
                ckpt.progress.supervised_tokens_seen
            );
            println!(
                "Loss / LR:    last_train={:.5} best_val={:.5} lr={:.3e}",
                ckpt.progress.last_train_loss,
                ckpt.progress.best_val_loss,
                ckpt.progress.current_lr
            );
            println!(
                "Tensors:      {} model params, {} optimizer states ({})",
                ckpt.model_state.len(),
                ckpt.optimizer_state.params.len(),
                ckpt.optimizer_state.optimizer_type
            );
        }
        "bin" => {
            let (cfg, bytes, tensors) = ns_formats::R5m1File::inspect_header(path)
                .map_err(|e| TrainError::Config(e.to_string()))?;
            println!(
                "Format:       R5M1 FP32 ({:.2} MB, {} tensors)",
                bytes as f64 / 1e6,
                tensors.len()
            );
            println!(
                "Config:       d={} L={} H={}/{} ff={} V={} max_seq={}",
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ff,
                cfg.vocab_size,
                cfg.max_seq_len
            );
        }
        "nsm" => {
            let nsm = ns_formats::NsmFile::open(path, true)
                .map_err(|e| TrainError::Config(e.to_string()))?;
            let cfg = nsm.config();
            println!("Format:       NSM1 ({} tensors)", nsm.tensors().len());
            println!(
                "Config:       d={} L={} H={}/{} ff={} V={} max_seq={}",
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ff,
                cfg.vocab_size,
                cfg.max_seq_len
            );
        }
        other => {
            return Err(TrainError::Config(format!(
                "unsupported inspect extension '.{other}'"
            )));
        }
    }
    Ok(())
}

fn cmd_estimate(args: &[String]) -> Result<(), TrainError> {
    let preset = arg_val(args, "--preset").unwrap_or("100m");
    let cfg = parse_preset(preset)?;
    let prec = Precision::parse(arg_val(args, "--precision").unwrap_or("bf16"))
        .ok_or_else(|| TrainError::Config("invalid --precision".into()))?;
    let mb: usize = arg_val(args, "--micro-batch")
        .unwrap_or("4")
        .parse()
        .unwrap_or(4);
    let seq: usize = arg_val(args, "--seq-len")
        .unwrap_or("1024")
        .parse()
        .unwrap_or(1024);
    let ce_chunk: usize = arg_val(args, "--ce-chunk")
        .unwrap_or("256")
        .parse()
        .unwrap_or(256);
    let vram_gib: f64 = arg_val(args, "--vram-gib")
        .unwrap_or("8.0")
        .parse()
        .unwrap_or(8.0);
    let ckpt = if has_flag(args, "--grad-ckpt") {
        GradientCheckpointing::EveryBlock
    } else {
        GradientCheckpointing::Disabled
    };
    let opt_8bit = has_flag(args, "--adamw8")
        || matches!(
            arg_val(args, "--optimizer"),
            Some("adamw8" | "adamw_8bit" | "8bit")
        );
    let ga: usize = arg_val(args, "--grad-accum")
        .unwrap_or("1")
        .parse()
        .unwrap_or(1);
    let budget_bytes = (vram_gib * 1024.0 * 1024.0 * 1024.0) as u64;
    let est = estimate_transformer_training_vram_v3(
        &cfg,
        prec,
        mb,
        seq,
        ckpt,
        ce_chunk,
        opt_8bit,
        budget_bytes,
    );
    let to_mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!("=== Neural Systems ML Training Memory Estimate (NS Memory v3) ===");
    println!(
        "Model:            {} ({} unique params)",
        preset, est.unique_params
    );
    println!(
        "Config:           precision={} opt={} mb={} ga={} seq={} grad_ckpt={:?} ce_chunk={}",
        prec,
        if opt_8bit { "adamw8" } else { "adamw" },
        mb,
        ga,
        seq,
        ckpt,
        ce_chunk
    );
    println!(
        "Master FP32 W:    {:>8.1} MiB",
        to_mb(est.master_weights_bytes)
    );
    println!(
        "Half Shadow W:    {:>8.1} MiB",
        to_mb(est.half_weights_bytes)
    );
    println!("Gradients FP32:   {:>8.1} MiB", to_mb(est.gradients_bytes));
    println!(
        "Optimizer States: {:>8.1} MiB ({})",
        to_mb(est.optimizer_states_bytes),
        if opt_8bit {
            "8-bit block-wise AdamW8"
        } else {
            "FP32 AdamW"
        }
    );
    println!(
        "Activations:      {:>8.1} MiB",
        to_mb(est.activations_bytes)
    );
    println!(
        "Workspace + CE:   {:>8.1} MiB",
        to_mb(est.workspace_and_ce_bytes)
    );
    println!(
        "Driver/OS Resv:   {:>8.1} MiB",
        to_mb(est.driver_os_reserve_bytes)
    );
    println!("---------------------------------------------");
    println!(
        "Total Estimated:  {:>8.1} MiB ({:.2} GiB)",
        to_mb(est.total_estimated_bytes),
        est.total_estimated_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("Verdict:          {}", est.recommendation);
    if has_flag(args, "--auto-memory-plan") {
        let spec = TransformerMemorySpec {
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim(),
            d_ff: cfg.d_ff,
            tie_embeddings: cfg.tie_embeddings,
        };
        let plan = MemoryPlanner::plan_training(
            &spec,
            prec != Precision::Fp32,
            true,
            opt_8bit,
            true,
            mb,
            ga,
            seq,
            ckpt == GradientCheckpointing::EveryBlock,
            0,
            ce_chunk,
            MemoryBudget {
                vram_budget_bytes: Some(budget_bytes),
                ram_budget_bytes: None,
                reserve_vram_bytes: 512 * 1024 * 1024,
                strict_enforcement: true,
            },
        );
        println!(
            "Auto-Plan:        fits={} mb={} ga={} opt={} ckpt_every={} ckpt_n={} est={:.1} MiB",
            plan.fits_budget,
            plan.micro_batch_size,
            plan.grad_accum_steps,
            if plan.optimizer_8bit {
                "adamw8"
            } else {
                "adamw"
            },
            plan.grad_ckpt_every_block,
            plan.grad_ckpt_every_n,
            to_mb(plan.estimated_vram_bytes)
        );
        for adj in &plan.adjustments {
            println!("  * {adj}");
        }
    }
    Ok(())
}

fn load_model_for_cfg(cfg: &TrainingConfig) -> Result<CausalLanguageModel, TrainError> {
    if let Some(ref init_p) = cfg.init_weights_path {
        let ext = init_p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let m = match ext.as_str() {
            "bin" => CausalLanguageModel::from_r5m1(init_p, cfg.dropout, cfg.seed)?,
            "nsm" => CausalLanguageModel::from_nsm(init_p, cfg.dropout, cfg.seed)?,
            "nsk" => {
                let ck = TrainingCheckpoint::load(init_p)?;
                let m = CausalLanguageModel::new(ck.config, cfg.dropout, cfg.seed)?;
                m.load_state_dict(&ck.model_state)?;
                m
            }
            other => {
                return Err(TrainError::Config(format!(
                    "unsupported --init-weights format '.{other}'"
                )));
            }
        };
        Ok(m)
    } else {
        Ok(CausalLanguageModel::new(
            cfg.model_config.clone(),
            cfg.dropout,
            cfg.seed,
        )?)
    }
}

fn apply_cli_overrides(
    mut cfg: TrainingConfig,
    args: &[String],
    force_sft: Option<bool>,
) -> Result<TrainingConfig, TrainError> {
    if let Some(p) = arg_val(args, "--preset") {
        cfg.model_config = parse_preset(p)?;
        cfg.seq_len = cfg.seq_len.min(cfg.model_config.max_seq_len);
    }
    if let Some(b) = arg_val(args, "--backend") {
        cfg.backend = TrainBackend::parse(b)
            .ok_or_else(|| TrainError::Config(format!("invalid --backend '{b}'")))?;
    }
    if let Some(p) = arg_val(args, "--precision") {
        cfg.precision = Precision::parse(p)
            .ok_or_else(|| TrainError::Config(format!("invalid --precision '{p}'")))?;
    }
    if has_flag(args, "--no-tf32") {
        cfg.allow_tf32 = false;
    }
    if let Some(w) = arg_val(args, "--init-weights") {
        cfg.init_weights_path = Some(PathBuf::from(w));
    }
    if let Some(d) = arg_val(args, "--train-data") {
        cfg.train_data_path = Some(PathBuf::from(d));
    }
    if let Some(d) = arg_val(args, "--val-data") {
        cfg.val_data_path = Some(PathBuf::from(d));
    }
    if let Some(o) = arg_val(args, "--output-dir") {
        cfg.output_dir = PathBuf::from(o);
    }
    if let Some(v) = arg_val(args, "--epochs") {
        cfg.epochs = v
            .parse()
            .map_err(|_| TrainError::Config("bad --epochs".into()))?;
    }
    if let Some(v) = arg_val(args, "--max-steps") {
        cfg.max_steps = Some(
            v.parse()
                .map_err(|_| TrainError::Config("bad --max-steps".into()))?,
        );
    }
    if has_flag(args, "--exact-resume") {
        cfg.exact_resume = true;
    }
    if let Some(v) = arg_val(args, "--stop-at-step") {
        cfg.stop_at_step = Some(
            v.parse()
                .map_err(|_| TrainError::Config("bad --stop-at-step".into()))?,
        );
    }
    if let Some(v) = arg_val(args, "--micro-batch") {
        cfg.micro_batch_size = v
            .parse()
            .map_err(|_| TrainError::Config("bad --micro-batch".into()))?;
    }
    if let Some(v) = arg_val(args, "--grad-accum") {
        cfg.grad_accum_steps = v
            .parse()
            .map_err(|_| TrainError::Config("bad --grad-accum".into()))?;
    }
    if let Some(v) = arg_val(args, "--seq-len") {
        cfg.seq_len = v
            .parse()
            .map_err(|_| TrainError::Config("bad --seq-len".into()))?;
    }
    if let Some(v) = arg_val(args, "--lr") {
        cfg.max_lr = v
            .parse()
            .map_err(|_| TrainError::Config("bad --lr".into()))?;
    }
    if let Some(v) = arg_val(args, "--min-lr") {
        cfg.min_lr = v
            .parse()
            .map_err(|_| TrainError::Config("bad --min-lr".into()))?;
    }
    if let Some(v) = arg_val(args, "--warmup") {
        cfg.warmup_steps = v
            .parse()
            .map_err(|_| TrainError::Config("bad --warmup".into()))?;
    }
    if let Some(v) = arg_val(args, "--weight-decay") {
        cfg.weight_decay = v
            .parse()
            .map_err(|_| TrainError::Config("bad --weight-decay".into()))?;
    }
    if let Some(v) = arg_val(args, "--seed") {
        cfg.seed = v
            .parse()
            .map_err(|_| TrainError::Config("bad --seed".into()))?;
    }
    if let Some(v) = arg_val(args, "--ce-chunk") {
        cfg.ce_chunk_size = v
            .parse()
            .map_err(|_| TrainError::Config("bad --ce-chunk".into()))?;
    }
    if let Some(v) = arg_val(args, "--log-every") {
        cfg.log_every_steps = v.parse().unwrap_or(10);
    }
    if let Some(v) = arg_val(args, "--eval-every") {
        cfg.eval_every_steps = v.parse().unwrap_or(100);
    }
    if let Some(v) = arg_val(args, "--eval-batches") {
        cfg.eval_max_batches = v
            .parse()
            .map_err(|_| TrainError::Config("bad --eval-batches".into()))?;
    }
    if let Some(v) = arg_val(args, "--save-every") {
        cfg.save_every_steps = v
            .parse()
            .map_err(|_| TrainError::Config("bad --save-every".into()))?;
    }
    if let Some(v) = arg_val(args, "--keep-last") {
        cfg.keep_last_checkpoints = v
            .parse()
            .map_err(|_| TrainError::Config("bad --keep-last".into()))?;
    }
    if let Some(v) = arg_val(args, "--beta1") {
        cfg.beta1 = v
            .parse()
            .map_err(|_| TrainError::Config("bad --beta1".into()))?;
    }
    if let Some(v) = arg_val(args, "--beta2") {
        cfg.beta2 = v
            .parse()
            .map_err(|_| TrainError::Config("bad --beta2".into()))?;
    }
    if let Some(v) = arg_val(args, "--eps") {
        cfg.eps = v
            .parse()
            .map_err(|_| TrainError::Config("bad --eps".into()))?;
    }
    if has_flag(args, "--dropout") {
        let v = arg_val(args, "--dropout")
            .ok_or_else(|| TrainError::Config("--dropout requires a value".into()))?;
        cfg.dropout = v
            .parse()
            .map_err(|_| TrainError::Config("bad --dropout".into()))?;
    }
    if let Some(v) = arg_val(args, "--grad-clip") {
        cfg.grad_clip = v
            .parse()
            .map_err(|_| TrainError::Config("bad --grad-clip".into()))?;
    }
    if let Some(v) = arg_val(args, "--scheduler") {
        cfg.lr_schedule = v.into();
    }
    if let Some(v) = arg_val(args, "--vram-budget") {
        cfg.vram_budget_bytes = Some(parse_byte_budget(v)?);
    }
    if has_flag(args, "--ram-budget") {
        let v = arg_val(args, "--ram-budget")
            .ok_or_else(|| TrainError::Config("--ram-budget requires a value".into()))?;
        cfg.ram_budget_bytes = Some(parse_byte_budget(v)?);
    }
    if let Some(v) = arg_val(args, "--attn-backend") {
        cfg.attention_backend = ns_train::AttentionBackend::parse(v)
            .ok_or_else(|| TrainError::Config(format!("invalid --attn-backend '{v}'")))?;
    }
    if has_flag(args, "--no-cuda-graphs") {
        cfg.cuda_graphs = false;
    } else if has_flag(args, "--cuda-graphs") {
        cfg.cuda_graphs = true;
    }
    if has_flag(args, "--recompute-swiglu-output") && has_flag(args, "--store-swiglu-output") {
        return Err(TrainError::Config(
            "choose one SwiGLU output storage policy".into(),
        ));
    }
    if has_flag(args, "--recompute-swiglu-output") {
        cfg.recompute_swiglu_output = true;
    } else if has_flag(args, "--store-swiglu-output") {
        cfg.recompute_swiglu_output = false;
    }
    if let Some(opt) = arg_val(args, "--optimizer") {
        match opt.trim().to_ascii_lowercase().as_str() {
            "adamw" | "adamw_fp32" | "fp32" => cfg.optimizer_8bit = false,
            "adamw8" | "adamw_8bit" | "8bit" => cfg.optimizer_8bit = true,
            other => {
                return Err(TrainError::Config(format!(
                    "invalid --optimizer '{other}' (expected adamw | adamw8)"
                )));
            }
        }
    }
    if has_flag(args, "--adamw8") {
        cfg.optimizer_8bit = true;
    }
    if has_flag(args, "--auto-memory-plan") {
        cfg.auto_memory_plan = true;
    }
    if has_flag(args, "--save-initial") {
        cfg.save_initial_checkpoint = true;
    }
    if has_flag(args, "--no-epoch-ckpts") {
        cfg.save_epoch_checkpoints = false;
    }
    if has_flag(args, "--no-global-token-norm") {
        cfg.global_token_norm = false;
    }
    if has_flag(args, "--grad-ckpt") {
        cfg.grad_checkpointing = GradientCheckpointing::EveryBlock;
    }
    if let Some(v) = arg_val(args, "--attn-backend") {
        cfg.attention_backend = ns_train::AttentionBackend::parse(v)
            .ok_or_else(|| TrainError::Config(format!("invalid --attn-backend '{v}'")))?;
    }
    if has_flag(args, "--no-cuda-graphs") {
        cfg.cuda_graphs = false;
    } else if has_flag(args, "--cuda-graphs") {
        cfg.cuda_graphs = true;
    }
    if let Some(opt) = arg_val(args, "--optimizer") {
        match opt.trim().to_ascii_lowercase().as_str() {
            "adamw" | "adamw_fp32" | "fp32" => cfg.optimizer_8bit = false,
            "adamw8" | "adamw_8bit" | "8bit" => cfg.optimizer_8bit = true,
            other => {
                return Err(TrainError::Config(format!(
                    "invalid --optimizer '{other}' (expected adamw | adamw8)"
                )));
            }
        }
    }
    if has_flag(args, "--adamw8") {
        cfg.optimizer_8bit = true;
    }
    if has_flag(args, "--auto-memory-plan") {
        cfg.auto_memory_plan = true;
    }
    if has_flag(args, "--no-grad-ckpt") {
        cfg.grad_checkpointing = GradientCheckpointing::Disabled;
    }
    if let Some(sft) = force_sft {
        cfg.is_sft = sft;
    }
    Ok(cfg)
}

struct PreparedTrainingData {
    cpt: Option<BinaryTokenDataset>,
    cpt_val: Option<BinaryTokenDataset>,
    sft: Option<SftJsonlDataset>,
    val_batches: Vec<TokenBatch>,
    val_digest: Option<String>,
    total_steps: u64,
}

impl PreparedTrainingData {
    fn bind_exact(&mut self, trainer: &mut Trainer) -> Result<(), TrainError> {
        match (&self.cpt, &self.sft) {
            (Some(train), None) => {
                trainer.bind_exact_cpt_resume(train, self.cpt_val.as_ref(), &self.val_batches)?
            }
            (None, Some(train)) => trainer.bind_exact_sft_resume(
                train,
                self.val_digest.as_deref(),
                &self.val_batches,
            )?,
            _ => {
                return Err(TrainError::Config(
                    "missing or conflicting exact datasets".into(),
                ));
            }
        }
        // The validation snapshot is no longer needed: its actual batch
        // contents and full loaded-source digest have been bound. Retain the
        // validated prepared batches, not a second source-sized allocation.
        self.cpt_val = None;
        Ok(())
    }
}

fn prepare_training_data(
    cfg: &mut TrainingConfig,
    train_path: &Path,
) -> Result<PreparedTrainingData, TrainError> {
    let (cpt, cpt_val, sft, val_batches, val_digest, batches_per_epoch) = if cfg.is_sft
        || train_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("jsonl"))
    {
        cfg.is_sft = true;
        let ds = SftJsonlDataset::load(train_path, cfg.seq_len, 0, -100)?;
        let batches = ds.len().div_ceil(cfg.micro_batch_size);
        let (values, digest) = if let Some(ref path) = cfg.val_data_path {
            let val = SftJsonlDataset::load(path, cfg.seq_len, 0, -100)?;
            let digest = val.content_fingerprint_hex();
            let cap = if cfg.eval_max_batches == 0 {
                usize::MAX
            } else {
                cfg.eval_max_batches
            };
            let batches = val
                .iter_epoch_batches(
                    cfg.micro_batch_size,
                    DataLoaderCursor {
                        epoch: 0,
                        batch_idx: 0,
                        seed: cfg.seed,
                    },
                    false,
                    cfg.pad_multiple,
                )
                .take(cap)
                .collect();
            (batches, Some(digest))
        } else {
            (Vec::new(), None)
        };
        (None, None, Some(ds), values, digest, batches)
    } else {
        let open = |path: &Path| {
            if cfg.exact_resume {
                BinaryTokenDataset::load_exact_snapshot(
                    path,
                    cfg.seq_len,
                    cfg.model_config.vocab_size,
                )
            } else {
                BinaryTokenDataset::open(path, cfg.seq_len, cfg.model_config.vocab_size)
            }
        };
        let ds = open(train_path)?;
        let batches = if cfg.exact_resume {
            let count = Trainer::exact_cpt_batches(cfg, &ds, false)?;
            println!(
                "Exact CPT train snapshot: {} source tokens, {} complete chunks, {} complete microbatches/epoch, {} unused tail tokens, {} complete chunks omitted by incomplete microbatch per epoch",
                ds.num_tokens(),
                ds.num_chunks(),
                count,
                ds.remainder_tokens(),
                ds.num_chunks() % cfg.micro_batch_size
            );
            count
        } else {
            ds.num_chunks() / cfg.micro_batch_size
        };
        let (values, cpt_val) = if let Some(ref path) = cfg.val_data_path {
            let val = open(path)?;
            let cap = if cfg.exact_resume {
                let count = Trainer::exact_cpt_batches(cfg, &val, true)?;
                println!(
                    "Exact CPT validation snapshot: {} source tokens, {} complete chunks, evaluating {} complete microbatches, {} unused tail tokens, {} complete chunks omitted by incomplete microbatch",
                    val.num_tokens(),
                    val.num_chunks(),
                    count,
                    val.remainder_tokens(),
                    val.num_chunks() % cfg.micro_batch_size
                );
                Some(count)
            } else if cfg.eval_max_batches > 0 {
                Some(cfg.eval_max_batches)
            } else {
                None
            };
            let batches = val
                .iter_epoch_batches(
                    cfg.micro_batch_size,
                    DataLoaderCursor {
                        epoch: 0,
                        batch_idx: 0,
                        seed: cfg.seed,
                    },
                    cap,
                )
                .collect();
            (batches, cfg.exact_resume.then_some(val))
        } else {
            (Vec::new(), None)
        };
        (Some(ds), cpt_val, None, values, None, batches)
    };
    let per_epoch = batches_per_epoch.div_ceil(cfg.grad_accum_steps);
    let total_steps = cfg
        .max_steps
        .unwrap_or((per_epoch as u64).saturating_mul(cfg.epochs).max(1));
    Ok(PreparedTrainingData {
        cpt,
        cpt_val,
        sft,
        val_batches,
        val_digest,
        total_steps,
    })
}

fn require_exact_output(cfg: &TrainingConfig) -> Result<(), TrainError> {
    if cfg.exact_resume
        && (cfg.output_dir == TrainingConfig::default().output_dir || cfg.output_dir.exists())
    {
        return Err(TrainError::Config(
            "exact-resume contract requires an explicit, new --output-dir".into(),
        ));
    }
    Ok(())
}

fn validate_exact_training_args(args: &[String], resume: bool) -> Result<(), TrainError> {
    let values = [
        "--config",
        "--preset",
        "--backend",
        "--precision",
        "--init-weights",
        "--train-data",
        "--val-data",
        "--output-dir",
        "--epochs",
        "--max-steps",
        "--stop-at-step",
        "--micro-batch",
        "--grad-accum",
        "--seq-len",
        "--lr",
        "--min-lr",
        "--warmup",
        "--weight-decay",
        "--seed",
        "--ce-chunk",
        "--log-every",
        "--eval-every",
        "--eval-batches",
        "--save-every",
        "--keep-last",
        "--beta1",
        "--beta2",
        "--eps",
        "--dropout",
        "--grad-clip",
        "--scheduler",
        "--vram-budget",
        "--ram-budget",
        "--attn-backend",
        "--optimizer",
    ];
    let flags = [
        "--exact-resume",
        "--no-tf32",
        "--no-cuda-graphs",
        "--cuda-graphs",
        "--recompute-swiglu-output",
        "--store-swiglu-output",
        "--adamw8",
        "--auto-memory-plan",
        "--save-initial",
        "--no-epoch-ckpts",
        "--no-global-token-norm",
        "--grad-ckpt",
        "--no-grad-ckpt",
    ];
    let mut seen = std::collections::BTreeSet::new();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        if !seen.insert(key) {
            return Err(TrainError::Config(format!(
                "duplicate exact-resume argument {key}"
            )));
        }
        if values.contains(&key) || (resume && key == "--checkpoint") {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| {
                    TrainError::Config(format!("missing exact-resume value for {key}"))
                })?;
            if key == "--log-every" && value.parse::<u64>().is_err() {
                return Err(TrainError::Config(
                    "invalid exact-resume --log-every".into(),
                ));
            }
            i += 2;
        } else if flags.contains(&key) || (resume && key == "--weights-only") {
            i += 1;
        } else {
            return Err(TrainError::Config(format!(
                "unknown exact-resume argument {key}"
            )));
        }
    }
    if (seen.contains("--grad-ckpt") && seen.contains("--no-grad-ckpt"))
        || (seen.contains("--cuda-graphs") && seen.contains("--no-cuda-graphs"))
    {
        return Err(TrainError::Config(
            "contradictory exact-resume training flags".into(),
        ));
    }
    Ok(())
}

fn cmd_train(args: &[String], force_sft: Option<bool>) -> Result<(), TrainError> {
    let base_cfg = if let Some(toml_p) = arg_val(args, "--config") {
        TrainingConfig::from_toml_file(toml_p)?
    } else {
        TrainingConfig::default()
    };
    let mut cfg = apply_cli_overrides(base_cfg, args, force_sft)?;
    if cfg.exact_resume {
        validate_exact_training_args(args, false)?;
    }

    let train_path = cfg
        .train_data_path
        .clone()
        .ok_or_else(|| TrainError::Config("--train-data <path> is required".into()))?;
    if cfg.exact_resume
        && force_sft == Some(false)
        && train_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("jsonl"))
    {
        return Err(TrainError::Config(
            "exact CPT pretrain requires binary token data, not SFT JSONL".into(),
        ));
    }

    let admitted = host_admission::admit(&mut cfg, None)?;
    cfg.backend = Trainer::preflight_configuration(&cfg)?;
    let model = load_model_for_cfg(&cfg)?;
    host_admission::verify(admitted, &model.config)?;
    cfg.model_config = model.config.clone();
    if cfg.exact_resume && cfg.seq_len > cfg.model_config.max_seq_len {
        return Err(TrainError::Config(
            "exact-resume sequence length exceeds the loaded model".into(),
        ));
    }
    cfg.seq_len = cfg.seq_len.min(cfg.model_config.max_seq_len);
    cfg.validate()?;
    require_exact_output(&cfg)?;
    let mut data = prepare_training_data(&mut cfg, &train_path)?;
    let est_total_steps = data.total_steps;
    let mut trainer = Trainer::new(model, cfg.clone(), est_total_steps)?;
    if cfg.exact_resume {
        data.bind_exact(&mut trainer)?;
        println!(
            "Exact resume contract bound (same implementation/build and validated CPU host; schedule horizon={est_total_steps})"
        );
    }
    println!(
        "=== Neural Systems Train ({}) ===\nBackend: {} | params={} | mb={}x{} seq={} | total_steps={}",
        if cfg.is_sft { "SFT" } else { "CPT" },
        trainer.backend_label(),
        trainer.param_count(),
        cfg.micro_batch_size,
        cfg.grad_accum_steps,
        cfg.seq_len,
        est_total_steps
    );

    let summary = trainer.fit_datasets(
        data.cpt.as_ref(),
        data.sft.as_ref(),
        &data.val_batches,
        true,
    )?;
    println!(
        "=== Training Finished ===\nSteps: {} (attempted={}, skipped={}) | Loss: {:.4} -> {:.4} | Best Val: {:.5} (trained: {:.5})\nCompute Throughput: {:.1} all / {:.1} non-pad / {:.1} sup tok/s (steady {:.1})\nEnd-to-End Throughput: {:.1} all / {:.1} sup tok/s | {:.2} opt/s | {:.1} samples/s\nTiming Breakdown: total={:.2}s (compute={:.2}s [fwd={:.2}s bwd={:.2}s opt={:.2}s h2d={:.2}s] data={:.2}s eval={:.2}s ckpt={:.2}s)\nPeak VRAM: {:.1} MiB",
        summary.total_steps,
        summary.attempted_steps,
        summary.skipped_steps,
        summary.initial_loss,
        summary.final_loss,
        summary.best_val_loss,
        summary.best_trained_val_loss,
        summary.avg_all_tok_s,
        summary.compute_non_pad_tok_s,
        summary.avg_sup_tok_s,
        summary.steady_state_all_tok_s,
        summary.e2e_all_tok_s,
        summary.e2e_sup_tok_s,
        summary.opt_updates_per_sec,
        summary.samples_per_sec,
        summary.elapsed_secs,
        summary.compute_secs,
        summary.fwd_secs,
        summary.bwd_secs,
        summary.opt_secs,
        summary.h2d_secs,
        summary.data_secs,
        summary.eval_secs,
        summary.ckpt_secs,
        summary.peak_vram_mb,
    );
    Ok(())
}

fn cmd_resume(args: &[String]) -> Result<(), TrainError> {
    let ckpt_p = arg_val(args, "--checkpoint").ok_or_else(|| {
        TrainError::Config(
            "usage: nst resume --checkpoint <file.nsk> --train-data <path> [...]".into(),
        )
    })?;
    let base_cfg = if let Some(toml) = arg_val(args, "--config") {
        TrainingConfig::from_toml_file(toml)?
    } else {
        TrainingConfig::default()
    };
    let mut cfg = apply_cli_overrides(base_cfg, args, None)?;
    if cfg.exact_resume {
        validate_exact_training_args(args, true)?;
    }
    // Reject unsupported host/backend settings before decoding the checkpoint.
    let admitted = host_admission::admit(&mut cfg, Some(Path::new(ckpt_p)))?;
    cfg.backend = Trainer::preflight_configuration(&cfg)?;
    let ckpt = TrainingCheckpoint::load(ckpt_p)?;
    host_admission::verify(admitted, &ckpt.config)?;
    let restore_mode = if has_flag(args, "--weights-only") {
        RestoreMode::WeightsOnly
    } else {
        RestoreMode::Strict
    };
    if restore_mode == RestoreMode::Strict {
        match (cfg.exact_resume, ckpt.progress.resume_contract.is_some()) {
            (true, false) => {
                return Err(TrainError::Config(
                    "legacy checkpoint has no exact-resume contract".into(),
                ));
            }
            (false, true) => return Err(TrainError::Config(
                "exact-resume checkpoint requires --exact-resume and matching training contract"
                    .into(),
            )),
            (false, false) => {
                eprintln!(
                    "Legacy checkpoint has no exact-resume contract; restoring compatible state, not claiming exact restart."
                );
                if arg_val(args, "--config").is_none() && arg_val(args, "--seed").is_none() {
                    cfg.seed = ckpt.progress.rng_seed;
                }
                if cfg.seed != ckpt.progress.rng_seed
                    || (ckpt.progress.cursor.seed != 0 && ckpt.progress.cursor.seed != cfg.seed)
                    || (ckpt.progress.dataset_fingerprint != 0
                        && ckpt.progress.dataset_fingerprint != cfg.dataset_fingerprint)
                {
                    return Err(TrainError::Config(
                        "legacy checkpoint seed or dataset fingerprint mismatch".into(),
                    ));
                }
            }
            (true, true) => {}
        }
    }
    if cfg.exact_resume && cfg.init_weights_path.is_some() {
        return Err(TrainError::Config(
            "resume source is --checkpoint; remove --init-weights from exact-resume config".into(),
        ));
    }
    if cfg.exact_resume && arg_val(args, "--preset").is_some() && cfg.model_config != ckpt.config {
        return Err(TrainError::Config(
            "exact-resume preset/model metadata mismatch".into(),
        ));
    }
    cfg.model_config = ckpt.config.clone();
    if cfg.exact_resume && cfg.seq_len > cfg.model_config.max_seq_len {
        return Err(TrainError::Config(
            "exact-resume sequence length exceeds checkpoint model".into(),
        ));
    }
    cfg.seq_len = cfg.seq_len.min(cfg.model_config.max_seq_len);
    cfg.validate()?;
    require_exact_output(&cfg)?;
    let train_path = cfg
        .train_data_path
        .clone()
        .ok_or_else(|| TrainError::Config("--train-data <path> required for resume".into()))?;
    // Use identical dataset mode, validation collation and schedule horizon
    // derivation for initial and resumed invocations. Weights-only starts
    // a new optimizer/scheduler and seeds from the new configuration.
    let mut data = prepare_training_data(&mut cfg, &train_path)?;
    let model = CausalLanguageModel::new(ckpt.config.clone(), cfg.dropout, cfg.seed)?;
    let exact = cfg.exact_resume;
    let mut trainer = Trainer::new(model, cfg, data.total_steps)?;
    if exact {
        data.bind_exact(&mut trainer)?;
    }
    trainer.restore_checkpoint_with_mode(&ckpt, restore_mode)?;
    if exact {
        println!(
            "Exact resume contract validated (same implementation/build and validated CPU host; schedule horizon={})",
            data.total_steps
        );
    }
    println!(
        "Resumed checkpoint '{}' ({:?}) source epoch={} step={} (cursor ep={} batch={}); actual restored step={}",
        ckpt_p,
        restore_mode,
        ckpt.progress.epoch,
        ckpt.progress.global_step,
        ckpt.progress.cursor.epoch,
        ckpt.progress.cursor.batch_idx,
        trainer.global_step()
    );
    let summary = trainer.fit_datasets(
        data.cpt.as_ref(),
        data.sft.as_ref(),
        &data.val_batches,
        true,
    )?;
    println!(
        "Resumed run complete at step {} | final_loss={:.4} | avg={:.1} tok/s",
        summary.total_steps, summary.final_loss, summary.avg_all_tok_s
    );
    Ok(())
}

fn cmd_evaluate(args: &[String]) -> Result<(), TrainError> {
    let weights_p = arg_val(args, "--checkpoint")
        .or_else(|| arg_val(args, "--weights"))
        .ok_or_else(|| {
            TrainError::Config("usage: nst evaluate --checkpoint <file> --val-data <path>".into())
        })?;
    let val_p = arg_val(args, "--val-data")
        .ok_or_else(|| TrainError::Config("--val-data <path> is required".into()))?;
    let mut cfg = apply_cli_overrides(TrainingConfig::default(), args, None)?;
    cfg.init_weights_path = Some(PathBuf::from(weights_p));
    cfg.backend = Trainer::preflight_configuration(&cfg)?;
    let model = load_model_for_cfg(&cfg)?;
    cfg.model_config = model.config.clone();
    cfg.seq_len = cfg.seq_len.min(cfg.model_config.max_seq_len);

    let val_batches = if Path::new(val_p).extension().and_then(|s| s.to_str()) == Some("jsonl") {
        let vds = SftJsonlDataset::load(val_p, cfg.seq_len, 0, -100)?;
        let mut vb = vds.build_epoch_batches(
            cfg.micro_batch_size,
            DataLoaderCursor::default(),
            false,
            cfg.pad_multiple,
        );
        if cfg.eval_max_batches > 0 {
            vb.truncate(cfg.eval_max_batches);
        }
        vb
    } else {
        let vds = BinaryTokenDataset::open(val_p, cfg.seq_len, cfg.model_config.vocab_size)?;
        let cap = if cfg.eval_max_batches > 0 {
            Some(cfg.eval_max_batches)
        } else {
            None
        };
        vds.build_epoch_batches(cfg.micro_batch_size, DataLoaderCursor::default(), cap)
    };

    let mut trainer = Trainer::new(model, cfg, 1)?;
    let rep = trainer.evaluate_detailed(&val_batches)?;
    println!(
        "val_loss = {:.6} | perplexity = {:.4} | batches = {}/{} | samples = {} | non_pad = {} | supervised = {}",
        rep.val_loss,
        rep.perplexity,
        rep.processed_batches,
        rep.expected_batches,
        rep.total_samples,
        rep.non_pad_tokens,
        rep.supervised_tokens
    );
    Ok(())
}

fn cmd_autotune(args: &[String]) -> Result<(), TrainError> {
    use ns_profiler::{AutoTuneCandidate, AutoTuneObjective, AutoTuneProfile};
    use ns_train::AttentionBackend;
    use std::collections::BTreeMap;

    let preset = arg_val(args, "--preset").unwrap_or("25m");
    let mcfg = parse_preset(preset)?;
    let obj_str = arg_val(args, "--objective").unwrap_or("balanced");
    let objective = AutoTuneObjective::parse(obj_str).ok_or_else(|| {
        TrainError::Config(format!(
            "invalid --objective '{obj_str}' (speed|memory|balanced)"
        ))
    })?;
    let prec = Precision::parse(arg_val(args, "--precision").unwrap_or("bf16"))
        .ok_or_else(|| TrainError::Config("invalid --precision".into()))?;
    let mb: usize = arg_val(args, "--micro-batch")
        .unwrap_or("4")
        .parse()
        .unwrap_or(4);
    let seq: usize = arg_val(args, "--seq-len")
        .unwrap_or("512")
        .parse()
        .unwrap_or(512)
        .min(mcfg.max_seq_len);
    let save_path = arg_val(args, "--save")
        .map(PathBuf::from)
        .unwrap_or_else(AutoTuneProfile::default_cache_path);

    let configs: [(&str, AttentionBackend, bool, bool, GradientCheckpointing); 4] = [
        (
            "tiled_sram+graphs+adamw+nockpt",
            AttentionBackend::TiledSram,
            true,
            false,
            GradientCheckpointing::Disabled,
        ),
        (
            "tiled_sram+graphs+adamw8+nockpt",
            AttentionBackend::TiledSram,
            true,
            true,
            GradientCheckpointing::Disabled,
        ),
        (
            "tiled_sram+graphs+adamw8+ckpt",
            AttentionBackend::TiledSram,
            true,
            true,
            GradientCheckpointing::EveryBlock,
        ),
        (
            "cublas_strided+nographs+adamw",
            AttentionBackend::CublasStrided,
            false,
            false,
            GradientCheckpointing::Disabled,
        ),
    ];

    let n = mb * seq;
    let batch = TokenBatch {
        bsz: mb,
        seq_len: seq,
        input_ids: (0..n)
            .map(|i| ((i * 31 + 7) % (mcfg.vocab_size - 1) + 1) as u32)
            .collect(),
        targets: (0..n)
            .map(|i| ((i * 31 + 13) % (mcfg.vocab_size - 1) + 1) as i32)
            .collect(),
        all_tokens: n,
        non_pad_tokens: n,
        supervised_tokens: n,
    };

    let mut candidates = Vec::new();
    let mut best_params = BTreeMap::new();
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut hw_key = String::from("CPU");

    for (label, attn, graphs, opt8, ckpt) in configs {
        let mut cfg = TrainingConfig {
            model_config: mcfg.clone(),
            ..TrainingConfig::default()
        };
        cfg.backend = TrainBackend::Auto;
        cfg.precision = prec;
        cfg.micro_batch_size = mb;
        cfg.grad_accum_steps = 1;
        cfg.seq_len = seq;
        cfg.attention_backend = attn;
        cfg.cuda_graphs = graphs;
        cfg.optimizer_8bit = opt8;
        cfg.grad_checkpointing = ckpt;

        let model = CausalLanguageModel::new(mcfg.clone(), 0.0, 42)?;
        let Ok(mut trainer) = Trainer::new(model, cfg, 6) else {
            continue;
        };
        hw_key = trainer.backend_label();
        let _ = trainer.train_step(std::slice::from_ref(&batch), 0.0)?;
        let mut ms_sum = 0.0;
        let mut peak_vram = 0.0f64;
        for _ in 0..3 {
            let rep = trainer.train_step(std::slice::from_ref(&batch), 0.0)?;
            ms_sum += rep.step_ms;
            peak_vram = peak_vram.max(rep.vram_peak_mb);
        }
        let tok_s = (n as f64 * 3.0) / (ms_sum / 1000.0).max(1e-6);
        let score = objective.score(tok_s, peak_vram.max(64.0));
        if score > best_score {
            best_score = score;
            best_idx = candidates.len();
            best_params.clear();
            best_params.insert("attention_backend".into(), attn.as_str().into());
            best_params.insert("cuda_graphs".into(), graphs.to_string());
            best_params.insert(
                "optimizer".into(),
                if opt8 { "adamw8" } else { "adamw" }.into(),
            );
            best_params.insert("grad_ckpt".into(), format!("{ckpt:?}"));
        }
        candidates.push(AutoTuneCandidate {
            label: label.into(),
            tok_per_sec: tok_s,
            memory_mb: peak_vram,
            score,
        });
    }

    if candidates.is_empty() {
        return Err(TrainError::Config(
            "no autotune candidates succeeded".into(),
        ));
    }
    let best = &candidates[best_idx];
    let profile = AutoTuneProfile {
        hardware_key: hw_key,
        mode: "training".into(),
        model_key: format!("{preset}_{mb}x{seq}_{prec}"),
        objective: objective.as_str().into(),
        best_label: best.label.clone(),
        best_tok_per_sec: best.tok_per_sec,
        best_memory_mb: best.memory_mb,
        params: best_params,
        candidates,
    };
    profile
        .save_json(&save_path)
        .map_err(|e| TrainError::Config(format!("failed to save autotune profile: {e}")))?;

    println!("=== Neural Systems NS AutoTune (Training) ===");
    println!(
        "Preset    : {preset} ({mb}x{seq} {prec}) | Objective: {}",
        profile.objective
    );
    println!("Saved to  : {}", save_path.display());
    println!("----------------------------------------");
    for c in &profile.candidates {
        let mark = if c.label == profile.best_label {
            " <-- BEST"
        } else {
            ""
        };
        println!(
            "  {:<32} | {:>9.1} tok/s | {:>7.1} MiB | score={:>8.1}{mark}",
            c.label, c.tok_per_sec, c.memory_mb, c.score
        );
    }
    Ok(())
}

fn cmd_benchmark(args: &[String]) -> Result<(), TrainError> {
    run_training_probe(args, false)
}

fn graph_stats_json(stats: Option<ns_train::profiler::CudaGraphExecutionStats>) -> String {
    stats.map_or_else(|| "null".into(), |s| format!(
        r#"{{"capture_attempts":{},"capture_successes":{},"capture_failures":{},"replayed_microbatches":{},"eager_microbatches":{}}}"#,
        s.capture_attempts, s.capture_successes, s.capture_failures,
        s.replayed_microbatches, s.eager_microbatches
    ))
}

/// Both benchmark and profile deliberately use the same synthetic tokens,
/// optimizer geometry and timing instrumentation. Warm-up captures are kept
/// separate from timed graph dispatches.
fn run_training_probe(args: &[String], profile: bool) -> Result<(), TrainError> {
    let preset = arg_val(args, "--preset").unwrap_or("100m");
    let mcfg = parse_preset(preset)?;
    let mut cfg = apply_cli_overrides(TrainingConfig::default(), args, None)?;
    cfg.model_config = mcfg.clone();
    cfg.seq_len = cfg.seq_len.min(mcfg.max_seq_len);
    cfg.validate()?;
    cfg.backend = Trainer::preflight_configuration(&cfg)?;
    let count = |key, default: usize| -> Result<usize, TrainError> {
        let n = arg_val(args, key)
            .map_or(Ok(default), |s| s.parse::<usize>())
            .map_err(|_| TrainError::Config(format!("invalid {key}")))?;
        if n > 1000 {
            return Err(TrainError::Config(format!("{key} exceeds 1000")));
        }
        Ok(n)
    };
    let warmup = count("--warmup-steps", 2)?;
    let steps = count("--steps", if profile { 4 } else { 8 })?;
    if steps == 0 {
        return Err(TrainError::Config("--steps must be positive".into()));
    }

    let model = CausalLanguageModel::new(mcfg.clone(), cfg.dropout, 42)?;
    let params = model.num_parameters();
    let mut trainer = Trainer::new(model, cfg, (warmup + steps) as u64)?;
    // Use resolved/auto-planned config (respects --auto-memory-plan adaptations).
    let cfg = trainer.cfg.clone();
    let ga = cfg.grad_accum_steps;
    let n = cfg
        .micro_batch_size
        .checked_mul(cfg.seq_len)
        .ok_or_else(|| TrainError::Config("benchmark microbatch token overflow".into()))?;
    let eff_tok = n
        .checked_mul(ga)
        .ok_or_else(|| TrainError::Config("benchmark effective token count overflow".into()))?;

    // Preserve the deterministic historical benchmark workload.
    let mut mbs = Vec::with_capacity(ga);
    for g in 0..ga {
        let ids: Vec<u32> = (0..n)
            .map(|i| (((i * 31 + g * 17 + 7) % (mcfg.vocab_size - 1)) + 1) as u32)
            .collect();
        let tgts: Vec<i32> = (0..n)
            .map(|i| (((i * 31 + g * 17 + 13) % (mcfg.vocab_size - 1)) + 1) as i32)
            .collect();
        mbs.push(TokenBatch {
            bsz: cfg.micro_batch_size,
            seq_len: cfg.seq_len,
            input_ids: ids,
            targets: tgts,
            all_tokens: n,
            non_pad_tokens: n,
            supervised_tokens: n,
        });
    }

    let mut previous_step = trainer.global_step();
    let mut warmup_skips = 0usize;
    for _ in 0..warmup {
        let rep = trainer.train_step(&mbs, 0.0)?;
        if rep.step == previous_step || rep.skipped_overflow {
            warmup_skips += 1;
        }
        previous_step = rep.step;
    }
    let graph_warmup = trainer.cuda_graph_execution_stats();

    let mut step_ms_list = Vec::with_capacity(steps);
    let mut fwd_ms_sum = 0.0;
    let mut bwd_ms_sum = 0.0;
    let mut opt_ms_sum = 0.0;
    let mut host_stage_ms_sum = 0.0;
    let mut peak_vram = 0.0f64;
    let mut last_loss = 0.0;

    for _ in 0..steps {
        let rep = trainer.train_step(&mbs, 0.0)?;
        if rep.skipped_overflow
            || rep.step != previous_step.saturating_add(1)
            || rep.all_tokens != eff_tok
            || rep.supervised_tokens != eff_tok
        {
            return Err(TrainError::Config("timed training probe did not perform the requested optimizer update/token workload".into()));
        }
        if !rep.loss.is_finite()
            || !rep.grad_norm.is_finite()
            || rep.step_ms <= 0.0
            || ![
                rep.step_ms,
                rep.fwd_ms,
                rep.bwd_ms,
                rep.opt_ms,
                rep.h2d_ms,
                rep.vram_peak_mb,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(TrainError::Config(
                "nonfinite or invalid timed training observation".into(),
            ));
        }
        previous_step = rep.step;
        step_ms_list.push(rep.step_ms);
        fwd_ms_sum += rep.fwd_ms;
        bwd_ms_sum += rep.bwd_ms;
        opt_ms_sum += rep.opt_ms;
        host_stage_ms_sum += rep.h2d_ms;
        peak_vram = peak_vram.max(rep.vram_peak_mb);
        last_loss = rep.loss;
    }
    let graph_measured = trainer
        .cuda_graph_execution_stats()
        .zip(graph_warmup)
        .map(|(after, before)| after.since(before));
    let samples = step_ms_list
        .iter()
        .map(|ms| format!("{ms:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    let mean_ms = step_ms_list.iter().sum::<f64>() / steps as f64;
    step_ms_list.sort_by(f64::total_cmp);
    // Retain the historical upper-middle value for matched old reports.
    // Also supply the conventional sample median for an even-sized sample.
    let med_ms = step_ms_list[steps / 2];
    let sample_median = if steps.is_multiple_of(2) {
        (step_ms_list[steps / 2 - 1] + med_ms) / 2.0
    } else {
        med_ms
    };
    let min_ms = step_ms_list[0];
    let max_ms = *step_ms_list.last().unwrap();
    let med_tok_s = eff_tok as f64 / (med_ms / 1000.0);
    let tflops = 6.0 * (params as f64) * med_tok_s / 1e12;
    let fwd_ms = fwd_ms_sum / steps as f64;
    let bwd_ms = bwd_ms_sum / steps as f64;
    let opt_ms = opt_ms_sum / steps as f64;
    let host_stage_ms = host_stage_ms_sum / steps as f64;
    let saved = trainer.swiglu_output_saved_bytes();

    if has_flag(args, "--json") {
        println!(
            concat!(
                r#"{{"preset":"{}","params":{},"backend":"{}","precision":"{}","grad_ckpt":"{:?}","seq_len":{},"micro_batch":{},"grad_accum":{},"eff_tokens":{},"median_step_ms":{:.3},"min_step_ms":{:.3},"max_step_ms":{:.3},"fwd_ms":{:.3},"bwd_ms":{:.3},"opt_ms":{:.3},"tok_per_sec":{:.2},"est_tflops":{:.3},"peak_vram_mb":{:.2},"last_loss":{:.5},"#,
                r#""median_convention":"upper_middle_legacy","sample_median_step_ms":{:.6},"mean_step_ms":{:.6},"step_ms_samples":[{}],"host_stage_ms":{:.6},"warmup_steps":{},"warmup_skips":{},"timed_steps":{},"recompute_swiglu_output":{},"swiglu_output_saved_bytes":{},"graph_warmup":{},"graph_measured":{}}}"#
            ),
            ns_core::json_escape(preset),
            params,
            ns_core::json_escape(&trainer.backend_label()),
            cfg.precision,
            cfg.grad_checkpointing,
            cfg.seq_len,
            cfg.micro_batch_size,
            ga,
            eff_tok,
            med_ms,
            min_ms,
            max_ms,
            fwd_ms,
            bwd_ms,
            opt_ms,
            med_tok_s,
            tflops,
            peak_vram,
            last_loss,
            sample_median,
            mean_ms,
            samples,
            host_stage_ms,
            warmup,
            warmup_skips,
            steps,
            cfg.recompute_swiglu_output,
            saved,
            graph_stats_json(graph_warmup),
            graph_stats_json(graph_measured)
        );
    } else if profile {
        let stage_total = (fwd_ms + bwd_ms + opt_ms).max(1e-6);
        println!("=== Neural Systems Matched Training Profiler ===");
        println!(
            "Model: {} | {} | precision={} ckpt={:?} | {}x{}x{} | warmup={} timed={}",
            preset,
            trainer.backend_label(),
            cfg.precision,
            cfg.grad_checkpointing,
            cfg.micro_batch_size,
            cfg.seq_len,
            ga,
            warmup,
            steps
        );
        println!(
            "Forward:   {fwd_ms:.3} ms ({:.1}% of measured stages)",
            100.0 * fwd_ms / stage_total
        );
        println!(
            "Backward:  {bwd_ms:.3} ms ({:.1}% of measured stages)",
            100.0 * bwd_ms / stage_total
        );
        println!(
            "Optimizer: {opt_ms:.3} ms ({:.1}% of measured stages)",
            100.0 * opt_ms / stage_total
        );
        println!("Host staging: {host_stage_ms:.3} ms (not DMA timing); mean wall {mean_ms:.3} ms");
        println!(
            "Legacy upper median {med_ms:.3} ms; sample median {sample_median:.3} ms; {med_tok_s:.2} tok/s; allocator peak {peak_vram:.2} MiB"
        );
        println!(
            "SwiGLU recompute: {} | omitted payload {saved} bytes",
            cfg.recompute_swiglu_output
        );
        println!("Graph warmup: {}", graph_stats_json(graph_warmup));
        println!("Graph timed:  {}", graph_stats_json(graph_measured));
    } else {
        println!(
            "BENCH {} ({} params) | {} | prec={} ckpt={:?} | {}x{}x{} ({} tok/step)\n\
             median={:.2}ms (min={:.2} max={:.2}) | fwd={:.2}ms bwd={:.2}ms opt={:.2}ms\n\
             throughput={:.1} tok/s | est={:.2} TFLOPS | peak_vram={:.1} MiB | loss={:.4}",
            preset,
            params,
            trainer.backend_label(),
            cfg.precision,
            cfg.grad_checkpointing,
            cfg.micro_batch_size,
            cfg.seq_len,
            ga,
            eff_tok,
            med_ms,
            min_ms,
            max_ms,
            fwd_ms,
            bwd_ms,
            opt_ms,
            med_tok_s,
            tflops,
            peak_vram,
            last_loss
        );
        println!(
            "SwiGLU recompute: {} | omitted payload {saved} bytes | graph timed: {}",
            cfg.recompute_swiglu_output,
            graph_stats_json(graph_measured)
        );
    }
    Ok(())
}

/// Runs deterministic 1-step & 10-step training on a reproducible Tiny Transformer or RustAI-5M,
/// exporting initial weights + per-step losses, grad norms, LRs, and final weights as JSON
/// for 19-point cross-verification against PyTorch!
fn cmd_parity(args: &[String]) -> Result<(), TrainError> {
    let weights_in = arg_val(args, "--weights");
    let out_json = arg_val(args, "--output");
    let steps: usize = arg_val(args, "--steps")
        .unwrap_or("10")
        .parse()
        .unwrap_or(10);
    let backend = TrainBackend::parse(arg_val(args, "--backend").unwrap_or("cpu"))
        .unwrap_or(TrainBackend::Cpu);
    let prec =
        Precision::parse(arg_val(args, "--precision").unwrap_or("fp32")).unwrap_or(Precision::Fp32);

    let model = if let Some(wp) = weights_in {
        CausalLanguageModel::from_r5m1(wp, 0.0, 42)?
    } else {
        CausalLanguageModel::new(parse_preset("tiny")?, 0.0, 42)?
    };
    let mcfg = model.config.clone();

    // Optionally dump initial R5M1 so Python loads the EXACT identical FP32 weights!
    if let Some(dump_r5) = arg_val(args, "--dump-init-r5m1") {
        export_r5m1(dump_r5, &mcfg, &model.state_dict())?;
    }

    let bsz: usize = arg_val(args, "--micro-batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let seq_len: usize = arg_val(args, "--seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16)
        .min(mcfg.max_seq_len);
    let ga: usize = arg_val(args, "--grad-accum")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let max_lr: f64 = arg_val(args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1e-3);
    let min_lr: f64 = arg_val(args, "--min-lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(max_lr * 0.1);
    let mut cfg = TrainingConfig {
        backend,
        precision: prec,
        allow_tf32: false,
        model_config: mcfg.clone(),
        micro_batch_size: bsz,
        grad_accum_steps: ga,
        seq_len,
        max_lr,
        min_lr,
        warmup_steps: 2,
        lr_schedule: "cosine_with_warmup".into(),
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.04,
        grad_clip: 1.0,
        grad_checkpointing: GradientCheckpointing::Disabled,
        ce_chunk_size: 32,
        ..TrainingConfig::default()
    };
    if has_flag(args, "--grad-ckpt") {
        cfg.grad_checkpointing = GradientCheckpointing::EveryBlock;
    }
    if let Some(v) = arg_val(args, "--attn-backend") {
        cfg.attention_backend = ns_train::AttentionBackend::parse(v)
            .ok_or_else(|| TrainError::Config(format!("invalid --attn-backend '{v}'")))?;
    }
    if has_flag(args, "--no-cuda-graphs") {
        cfg.cuda_graphs = false;
    } else if has_flag(args, "--cuda-graphs") {
        cfg.cuda_graphs = true;
    }
    if let Some(opt) = arg_val(args, "--optimizer") {
        match opt.trim().to_ascii_lowercase().as_str() {
            "adamw" | "adamw_fp32" | "fp32" => cfg.optimizer_8bit = false,
            "adamw8" | "adamw_8bit" | "8bit" => cfg.optimizer_8bit = true,
            other => {
                return Err(TrainError::Config(format!(
                    "invalid --optimizer '{other}' (expected adamw | adamw8)"
                )));
            }
        }
    }
    if has_flag(args, "--adamw8") {
        cfg.optimizer_8bit = true;
    }
    if has_flag(args, "--auto-memory-plan") {
        cfg.auto_memory_plan = true;
    }

    let mut trainer = Trainer::new(model, cfg, steps as u64)?;
    let mut records = Vec::new();
    let mut peak_vram_mb = 0.0f64;
    for s in 0..steps {
        let mut mbs = Vec::with_capacity(ga);
        for g in 0..ga {
            let n = bsz * seq_len;
            let ids: Vec<u32> = (0..n)
                .map(|i| (((i * 13 + s * 7 + g * 11 + 3) % (mcfg.vocab_size - 1)) + 1) as u32)
                .collect();
            let tgts: Vec<i32> = (0..n)
                .map(|i| {
                    if (i + g) % 9 == 0 {
                        -100
                    } else {
                        (((i * 17 + s * 5 + g * 19 + 1) % (mcfg.vocab_size - 1)) + 1) as i32
                    }
                })
                .collect();
            let sup = tgts.iter().filter(|&&t| t != -100).count();
            mbs.push(TokenBatch {
                bsz,
                seq_len,
                input_ids: ids,
                targets: tgts,
                all_tokens: n,
                non_pad_tokens: n,
                supervised_tokens: sup,
            });
        }
        let rep = trainer.train_step(&mbs, 0.0)?;
        peak_vram_mb = peak_vram_mb.max(rep.vram_peak_mb);
        records.push(format!(
            "{{\"step\":{},\"loss\":{:.8},\"grad_norm\":{:.8},\"lr\":{:.10}}}",
            rep.step, rep.loss, rep.grad_norm, rep.lr
        ));
    }

    let ckpt = trainer.snapshot_checkpoint()?;
    let emb_first8: Vec<String> = ckpt
        .model_state
        .get("tok_emb.weight")
        .map(|(_, d)| d.iter().take(8).map(|v| format!("{v:.8}")).collect())
        .unwrap_or_default();
    let wq0_first8: Vec<String> = ckpt
        .model_state
        .get("layers.0.attn.wq.weight")
        .map(|(_, d)| d.iter().take(8).map(|v| format!("{v:.8}")).collect())
        .unwrap_or_default();
    let m0_first8: Vec<String> = ckpt
        .optimizer_state
        .params
        .iter()
        .find(|p| p.name == "layers.0.attn.wq.weight")
        .map(|p| {
            p.exp_avg
                .iter()
                .take(8)
                .map(|v| format!("{v:.8}"))
                .collect()
        })
        .unwrap_or_default();

    let payload = format!(
        "{{\n  \"backend\": \"{}\",\n  \"precision\": \"{}\",\n  \"peak_vram_mb\": {:.2},\n  \"steps\": [{}],\n  \"final_tok_emb_head8\": [{}],\n  \"final_l0_wq_head8\": [{}],\n  \"final_l0_wq_m_head8\": [{}]\n}}\n",
        trainer.backend_label(),
        prec,
        peak_vram_mb,
        records.join(","),
        emb_first8.join(","),
        wq0_first8.join(","),
        m0_first8.join(",")
    );

    if let Some(op) = out_json {
        fs::write(op, &payload)?;
        println!("Wrote parity report to {op}");
    } else {
        println!("{payload}");
    }
    Ok(())
}

fn cmd_export(args: &[String]) -> Result<(), TrainError> {
    let ckpt_p = arg_val(args, "--checkpoint")
        .ok_or_else(|| TrainError::Config("usage: nst export --checkpoint <file.nsk> --format <nsm|r5m1|safetensors> --output <path> [--dtype f32|bf16|f16]".into()))?;
    let format = arg_val(args, "--format").unwrap_or("nsm");
    let out_p = arg_val(args, "--output")
        .ok_or_else(|| TrainError::Config("--output <path> is required".into()))?;
    let dtype = match arg_val(args, "--dtype")
        .unwrap_or("f32")
        .to_ascii_lowercase()
        .as_str()
    {
        "f32" | "fp32" => DType::F32,
        "bf16" => DType::BF16,
        "f16" | "fp16" => DType::F16,
        other => {
            return Err(TrainError::Config(format!(
                "unsupported export dtype '{other}'"
            )));
        }
    };

    let ckpt = TrainingCheckpoint::load(ckpt_p)?;
    let bytes = match format.to_ascii_lowercase().as_str() {
        "nsm" | "nsm1" => export_nsm1(out_p, &ckpt.config, &ckpt.model_state, dtype)?,
        "r5m1" | "bin" => export_r5m1(out_p, &ckpt.config, &ckpt.model_state)?,
        "safetensors" | "st" => {
            export_safetensors(out_p, &ckpt.config, &ckpt.model_state, dtype, true)?
        }
        other => {
            return Err(TrainError::Config(format!(
                "unknown export format '{other}'"
            )));
        }
    };
    println!(
        "Exported '{}' -> '{}' ({}, {}, {:.2} MB) — ZERO Python!",
        ckpt_p,
        out_p,
        format,
        dtype,
        bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn cmd_profile(args: &[String]) -> Result<(), TrainError> {
    run_training_probe(args, true)
}
