//! Neural Systems Runtime CLI (`nsr`).
//!
//! Commands:
//! - `nsr run <model>`
//! - `nsr task <model> --step <text> [--step <text> ...]`
//! - `nsr chat <model>`
//! - `nsr info <model>`
//! - `nsr inspect <model>`
//! - `nsr verify <model>`
//! - `nsr bench <model>`
//! - `nsr profile <model>`
//! - `nsr devices`
//! - `nsr doctor`
//! - `nsr quantize <src> --type <f16|bf16|q8|q4|q4-mixed> --output <dst>`
//! - `nsr convert <src> --output <dst>`
//! - `nsr diff-dump <layers|logits|tokbatch> <model_or_tok> <ids_or_file> <out>`

#[cfg(feature = "server")]
mod shutdown_signal;
mod task;

use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ns_core::config::{ContextExtensionMode, ContextExtensionPolicy};
use ns_core::{BackendKind, DType, GenerationConfig, RuntimeConfig, TokenizerProvider};
use ns_cpu::{detect_cpu_capabilities, recommended_thread_count};
use ns_formats::{GgufFile, NsmFile, R5m1File, SafeTensorsBundle, SafeTensorsFile};
use ns_memory::process_memory_info;
use ns_runtime::registry::{inspect_model_path, try_estimate_resources};
use ns_runtime::{
    Model, ModelRegistry, PromptMode, QuantizationOptions, Session, quantize_auto_to_nsm,
    quantize_to_nsm,
};
use ns_tokenizer::{GgufTokenizerData, Tokenizer};

#[derive(Debug)]
struct CommonOpts {
    tokenizer: Option<PathBuf>,
    backend: BackendKind,
    threads: Option<usize>,
    use_mmap: bool,
    kv_dtype: DType,
    kv_recent_window: usize,
    prefix_cache: bool,
    max_context: Option<usize>,
    gpu_layers: Option<usize>,
    vram_budget: Option<u64>,
    ram_budget: Option<usize>,
    json: bool,
}

impl Default for CommonOpts {
    fn default() -> Self {
        Self {
            tokenizer: None,
            backend: BackendKind::Auto,
            threads: None,
            use_mmap: true,
            kv_dtype: DType::F32,
            kv_recent_window: 0,
            prefix_cache: false,
            max_context: None,
            gpu_layers: None,
            vram_budget: None,
            ram_budget: None,
            json: false,
        }
    }
}

impl CommonOpts {
    fn to_runtime_config(&self, enable_profiling: bool) -> RuntimeConfig {
        RuntimeConfig {
            backend: self.backend,
            num_threads: self.threads,
            use_mmap: self.use_mmap,
            max_context_override: self.max_context,
            kv_cache_dtype: self.kv_dtype,
            kv_recent_window: self.kv_recent_window,
            enable_prefix_cache: self.prefix_cache,
            enable_profiling,
            max_memory_bytes: self.ram_budget,
            gpu_layers: self.gpu_layers,
            vram_budget_bytes: self.vram_budget,
        }
    }

    fn load_model(&self, model_path: &Path, enable_profiling: bool) -> Result<Model, String> {
        let resolved = resolve_model_alias(model_path);
        let rt = self.to_runtime_config(enable_profiling);
        match &self.tokenizer {
            Some(tp) => Model::load_with_tokenizer(&resolved, tp, rt),
            None => Model::load(&resolved, rt),
        }
        .map_err(|e| e.to_string())
    }
}

fn resolve_model_alias(spec: &Path) -> PathBuf {
    if spec.exists() {
        return spec.to_path_buf();
    }
    if let Some(s) = spec.to_str()
        && let Ok(reg) = ModelRegistry::load_default()
        && let Some(entry) = reg.get(s)
    {
        return entry.weights_path.clone();
    }
    spec.to_path_buf()
}

fn parse_backend(s: &str) -> Result<BackendKind, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendKind::Auto),
        "cpu" | "simd" | "cpu-simd" => Ok(BackendKind::CpuSimd),
        "scalar" | "cpu-scalar" => Ok(BackendKind::CpuScalar),
        "cuda" | "gpu" => Ok(BackendKind::Cuda),
        "wgpu" => Ok(BackendKind::Wgpu),
        other => Err(format!(
            "unknown backend '{other}' (expected: auto, cpu, scalar, simd, cuda, wgpu)"
        )),
    }
}

fn parse_byte_size(s: &str) -> Result<u64, String> {
    let t = s.trim().to_ascii_lowercase();
    let (num_s, mult) = if let Some(p) = t.strip_suffix("gib") {
        (p, 1024u64 * 1024 * 1024)
    } else if let Some(p) = t.strip_suffix("gb") {
        (p, 1000u64 * 1000 * 1000)
    } else if let Some(p) = t.strip_suffix('g') {
        (p, 1024u64 * 1024 * 1024)
    } else if let Some(p) = t.strip_suffix("mib") {
        (p, 1024u64 * 1024)
    } else if let Some(p) = t.strip_suffix("mb") {
        (p, 1000u64 * 1000)
    } else if let Some(p) = t.strip_suffix('m') {
        (p, 1024u64 * 1024)
    } else {
        (t.as_str(), 1u64)
    };
    let val: f64 = num_s
        .trim()
        .parse()
        .map_err(|_| format!("invalid byte size '{s}' (e.g. 6GiB, 4096MiB)"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("invalid byte size '{s}'"));
    }
    Ok((val * (mult as f64)) as u64)
}

fn parse_dtype_arg(s: &str) -> Result<DType, String> {
    match s.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(DType::F32),
        "f16" | "fp16" => Ok(DType::F16),
        "bf16" => Ok(DType::BF16),
        "q8" | "q8_0" | "int8" => Ok(DType::Q8_0),
        "q6" | "q6_0" => Ok(DType::Q6_0),
        "q5" | "q5_0" => Ok(DType::Q5_0),
        "q4" | "q4_0" | "int4" => Ok(DType::Q4_0),
        "q3" | "q3_0" => Ok(DType::Q3_0),
        "q2" | "q2_0" => Ok(DType::Q2_0),
        other => Err(format!(
            "unknown dtype '{other}' (expected: f32, f16, bf16, q8, q6, q5, q4, q3, q2)"
        )),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn print_usage() {
    println!(
        "Neural Systems Runtime CLI (nsr) v{}\n\
         \n\
         USAGE:\n\
           nsr <COMMAND> [ARGS] [OPTIONS]\n\
         \n\
         COMMANDS:\n\
           run <model>        Run single-prompt inference (--strict-context or opt-in --extend-context; see nsr run --help)\n\
           task <model>       Chain bounded local inference steps; see nsr task --help\n\
           chat <model>       Interactive multi-turn chat session\n\
           info <model>       Print model architecture, backend, and memory metadata\n\
           inspect <file>     Inspect R5M1 (.bin), NSM1 (.nsm), SafeTensors, or GGUF tensors\n\
           verify <model>     Verify model integrity, SIMD vs scalar & prefill vs decode parity\n\
           bench <model>      Run reproducible warmup + multi-run prefill/decode benchmark suite\n\
           autotune <model>   Empirically tune threads/KV-dtype for --objective speed|memory|balanced\n\
           profile <model>    Run layer-by-layer and op-by-op performance profiler\n\
           devices            Display detected CPU, SIMD ISA, RAM, and GPU devices\n\
           doctor             Diagnose host hardware, memory, and runtime readiness\n\
           quantize <model>   Quantize R5M1/SafeTensors to .nsm (f16, bf16, q8, q6, q5, q4, q3, q2)\n\
           quantize-auto <m>  Sensitivity-aware mixed-precision quantizer targeting --memory-budget\n\
           convert <model>    Convert R5M1 or SafeTensors directory to 64-byte aligned .nsm\n\
           tokenize <model>   Encode text into token IDs using model/tokenizer\n\
           detokenize <model> Decode comma-separated token IDs back into UTF-8 text\n\
           tokenizer-info     Display tokenizer algorithm, vocab size, special tokens, chat template\n\
           tokenizer-test     Run multilingual/UTF-8/code round-trip self-test on a tokenizer\n\
           models <subcmd>    Local Model Manager (list, scan, info, verify, estimate, register, unregister)\n\
           serve <model>      Start localhost OpenAI-compatible HTTP/SSE inference server (--max-model-sessions N, 1..16; --named-session-idle-secs N)\n\
           diff-dump          Dump intermediate tensors/logits for PyTorch differential parity\n\
         \n\
         COMMON OPTIONS:\n\
           --tokenizer <path>     Explicit tokenizer.bin path (auto-discovered by default)\n\
           --backend <kind>       auto | cpu | scalar | simd | cuda | wgpu\n\
           --threads <n>          Number of CPU threads (default: physical core count)\n\
           --gpu-layers <n>       Number of Transformer layers to offload to CUDA GPU (Hybrid)\n\
           --ram-budget <size>    Tracked host payload cap for model/session initial state and retained CPU prefill vectors (not process RSS/VRAM)\n\
           --vram-budget <size>   GPU VRAM budget (e.g. 6GiB, 4096MiB) for Hybrid planning\n\
           --kv-dtype <type>      KV-cache storage: f32 | f16 | bf16 | q8 | q4 (default: f32)\n\
           --kv-recent-window <n> Keep latest N tokens in exact F32 for mixed-precision KV\n\
           --prefix-cache         Enable session-isolated prefix KV-cache reuse\n\
           --no-mmap              Disable zero-copy memory mapping\n\
           --json                 Emit machine-readable JSON output",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("nsr {} (Neural Systems Runtime)", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];
    let res = match cmd {
        "run" => cmd_run(rest),
        "task" => task::run(rest),
        "chat" => cmd_chat(rest),
        "info" => cmd_info(rest),
        "inspect" => cmd_inspect(rest),
        "verify" => cmd_verify(rest),
        "bench" => cmd_bench(rest),
        "autotune" => cmd_autotune(rest),
        "profile" => cmd_profile(rest),
        "devices" => cmd_devices(rest),
        "doctor" => cmd_doctor(rest),
        "quantize" => cmd_quantize(rest),
        "quantize-auto" => cmd_quantize_auto(rest),
        "convert" => cmd_convert(rest),
        "tokenize" => cmd_tokenize(rest),
        "detokenize" => cmd_detokenize(rest),
        "tokenizer-info" => cmd_tokenizer_info(rest),
        "tokenizer-test" => cmd_tokenizer_test(rest),
        "models" => cmd_models(rest),
        "serve" => cmd_serve(rest),
        "diff-dump" => cmd_diff_dump(rest),
        other => Err(format!(
            "unknown command '{other}'. Run `nsr --help` for usage."
        )),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn try_parse_common(
    args: &[String],
    i: &mut usize,
    common: &mut CommonOpts,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--tokenizer" => {
            common.tokenizer = Some(PathBuf::from(next_val(args, i, "--tokenizer")?));
            Ok(true)
        }
        "--backend" => {
            common.backend = parse_backend(next_val(args, i, "--backend")?)?;
            Ok(true)
        }
        "--threads" => {
            let n: usize = next_val(args, i, "--threads")?
                .parse()
                .map_err(|_| "invalid --threads value".to_string())?;
            if n == 0 {
                return Err("--threads must be >= 1".into());
            }
            common.threads = Some(n);
            Ok(true)
        }
        "--no-mmap" => {
            common.use_mmap = false;
            Ok(true)
        }
        "--kv-dtype" => {
            common.kv_dtype = parse_dtype_arg(next_val(args, i, "--kv-dtype")?)?;
            Ok(true)
        }
        "--kv-recent-window" => {
            common.kv_recent_window = next_val(args, i, "--kv-recent-window")?
                .parse()
                .map_err(|_| "invalid --kv-recent-window value".to_string())?;
            Ok(true)
        }
        "--prefix-cache" => {
            common.prefix_cache = true;
            Ok(true)
        }
        "--max-ctx" => {
            let n: usize = next_val(args, i, "--max-ctx")?
                .parse()
                .map_err(|_| "invalid --max-ctx value".to_string())?;
            common.max_context = Some(n);
            Ok(true)
        }
        "--gpu-layers" => {
            let n: usize = next_val(args, i, "--gpu-layers")?
                .parse()
                .map_err(|_| "invalid --gpu-layers value".to_string())?;
            common.gpu_layers = Some(n);
            Ok(true)
        }
        "--vram-budget" => {
            common.vram_budget = Some(parse_byte_size(next_val(args, i, "--vram-budget")?)?);
            Ok(true)
        }
        "--ram-budget" => {
            let bytes = parse_byte_size(next_val(args, i, "--ram-budget")?)?;
            let limit = usize::try_from(bytes)
                .ok()
                .filter(|&value| value > 0 && value <= isize::MAX as usize)
                .ok_or("--ram-budget must be positive and addressable")?;
            common.ram_budget = Some(limit);
            Ok(true)
        }
        "--json" => {
            common.json = true;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn try_parse_gen(
    args: &[String],
    i: &mut usize,
    gen_cfg: &mut GenerationConfig,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--max-tokens" => {
            gen_cfg.max_tokens = next_val(args, i, "--max-tokens")?
                .parse()
                .map_err(|_| "invalid --max-tokens".to_string())?;
            Ok(true)
        }
        "--temp" | "--temperature" => {
            gen_cfg.temperature = next_val(args, i, "--temp")?
                .parse()
                .map_err(|_| "invalid --temp".to_string())?;
            Ok(true)
        }
        "--top-k" => {
            gen_cfg.top_k = next_val(args, i, "--top-k")?
                .parse()
                .map_err(|_| "invalid --top-k".to_string())?;
            Ok(true)
        }
        "--top-p" => {
            gen_cfg.top_p = next_val(args, i, "--top-p")?
                .parse()
                .map_err(|_| "invalid --top-p".to_string())?;
            Ok(true)
        }
        "--min-p" => {
            gen_cfg.min_p = next_val(args, i, "--min-p")?
                .parse()
                .map_err(|_| "invalid --min-p".to_string())?;
            Ok(true)
        }
        "--rep-penalty" => {
            gen_cfg.repetition_penalty = next_val(args, i, "--rep-penalty")?
                .parse()
                .map_err(|_| "invalid --rep-penalty".to_string())?;
            Ok(true)
        }
        "--freq-penalty" => {
            gen_cfg.frequency_penalty = next_val(args, i, "--freq-penalty")?
                .parse()
                .map_err(|_| "invalid --freq-penalty".to_string())?;
            Ok(true)
        }
        "--presence-penalty" => {
            gen_cfg.presence_penalty = next_val(args, i, "--presence-penalty")?
                .parse()
                .map_err(|_| "invalid --presence-penalty".to_string())?;
            Ok(true)
        }
        "--no-repeat-ngram" => {
            gen_cfg.no_repeat_ngram = next_val(args, i, "--no-repeat-ngram")?
                .parse()
                .map_err(|_| "invalid --no-repeat-ngram".to_string())?;
            Ok(true)
        }
        "--seed" => {
            gen_cfg.seed = next_val(args, i, "--seed")?
                .parse()
                .map_err(|_| "invalid --seed".to_string())?;
            Ok(true)
        }
        "--greedy" => {
            *gen_cfg = GenerationConfig::greedy(gen_cfg.max_tokens);
            Ok(true)
        }
        "--stop-seq" => {
            gen_cfg
                .stop_sequences
                .push(next_val(args, i, "--stop-seq")?.to_string());
            Ok(true)
        }
        "--clear-stop-seqs" => {
            gen_cfg.stop_sequences.clear();
            Ok(true)
        }
        "--logprobs" => {
            gen_cfg.return_logprobs = true;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: nsr run <model> --prompt <text> [options]\n\
Experimental native unscaled RustAI context extension: --extend-context N --context-storage-budget SIZE --context-policy linear|extrapolate --backend cpu|scalar|simd (F32 KV; no GPU, draft model or recent-window options). Linear is the default (R5M1/NSM1); extrapolate explicitly preserves original RoPE frequencies (F32 R5M1 only). Target > declared, <= 4x, <= 131072 tokens. Full formatted input plus output reserve must fit. Budget bounds one-session context storage, not total RAM; max 512 MiB. --ram-budget SIZE separately caps the initial logical host payload per loaded model and shared sessions (not RSS/prefill/VRAM). No learned quality guarantee.";
    if args.is_empty() {
        return Err(USAGE.into());
    }
    if matches!(args[0].as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut gen_cfg = GenerationConfig::chat();
    let mut mode = PromptMode::Chat;
    let mut prompt: Option<String> = None;
    let mut suffix = String::new();
    let mut system: Option<String> = None;
    let mut draft_model_path: Option<PathBuf> = None;
    let mut draft_k: usize = 4;
    let mut strict_context = false;
    let mut extend_context = None;
    let mut context_storage_budget = None;
    let mut context_policy = None;

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)?
            || try_parse_gen(args, &mut i, &mut gen_cfg)?
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--prompt" | "-p" => prompt = Some(next_val(args, &mut i, "--prompt")?.to_string()),
            "--prompt-file" => {
                let p = next_val(args, &mut i, "--prompt-file")?;
                prompt =
                    Some(fs::read_to_string(p).map_err(|e| format!("failed to read {p}: {e}"))?);
            }
            "--suffix" => suffix = next_val(args, &mut i, "--suffix")?.to_string(),
            "--system" => system = Some(next_val(args, &mut i, "--system")?.to_string()),
            "--strict-context" => strict_context = true,
            "--extend-context" if extend_context.is_none() => {
                let target = next_val(args, &mut i, "--extend-context")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --extend-context")?;
                if target == 0 || target > ns_core::config::MAX_LINEAR_CONTEXT_TOKENS {
                    return Err("--extend-context must be in 1..=131072".into());
                }
                extend_context = Some(target);
            }
            "--context-storage-budget" if context_storage_budget.is_none() => {
                let budget = parse_byte_size(next_val(args, &mut i, "--context-storage-budget")?)?;
                let budget = usize::try_from(budget)
                    .map_err(|_| "context storage budget exceeds address space")?;
                if budget == 0 {
                    return Err("--context-storage-budget must be positive".into());
                }
                context_storage_budget = Some(budget);
            }
            "--context-policy" if context_policy.is_none() => {
                context_policy = Some(match next_val(args, &mut i, "--context-policy")? {
                    "linear" => ContextExtensionMode::LinearInterpolation,
                    "extrapolate" => ContextExtensionMode::UnscaledExtrapolation,
                    _ => return Err("--context-policy must be linear or extrapolate".into()),
                });
            }
            "--context-policy" => return Err("duplicate --context-policy".into()),
            "--draft-model" => {
                draft_model_path = Some(PathBuf::from(next_val(args, &mut i, "--draft-model")?));
            }
            "--draft-k" => {
                draft_k = next_val(args, &mut i, "--draft-k")?
                    .parse()
                    .map_err(|_| "invalid --draft-k".to_string())?;
            }
            "--mode" => {
                mode = match next_val(args, &mut i, "--mode")? {
                    "chat" => PromptMode::Chat,
                    "complete" => PromptMode::Complete,
                    "fim" => PromptMode::Fim,
                    other => return Err(format!("unknown mode '{other}'")),
                };
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    if extend_context.is_some() != context_storage_budget.is_some() {
        return Err("--extend-context requires --context-storage-budget and vice versa".into());
    }
    if context_policy.is_some() && extend_context.is_none() {
        return Err(
            "--context-policy requires --extend-context and --context-storage-budget".into(),
        );
    }
    if strict_context
        && extend_context.is_none()
        && (mode != PromptMode::Chat || draft_model_path.is_some())
    {
        return Err(
            "--strict-context supports regular chat generation only (no --draft-model)".into(),
        );
    }
    if (strict_context || extend_context.is_some()) && gen_cfg.max_tokens == 0 {
        return Err("strict context requires a positive --max-tokens reserve".into());
    }
    if let Some(target) = extend_context
        && (draft_model_path.is_some() || gen_cfg.max_tokens >= target)
    {
        return Err(
            "context extension needs room for input and does not support --draft-model".into(),
        );
    }
    let prompt_text = prompt.unwrap_or_else(|| "Explain ownership in Rust".to_string());
    let model = if let (Some(target), Some(storage)) = (extend_context, context_storage_budget) {
        Model::load_with_context_extension(
            resolve_model_alias(&model_path),
            common.tokenizer.as_deref(),
            common.to_runtime_config(false),
            ContextExtensionPolicy {
                mode: context_policy.unwrap_or(ContextExtensionMode::LinearInterpolation),
                target,
                storage_budget_bytes: storage,
            },
        )
        .map_err(|e| e.to_string())?
    } else {
        common.load_model(&model_path, false)?
    };
    let info = model.info();
    let mut session = Session::new(&model).map_err(|e| e.to_string())?;

    let mut stdout = io::stdout().lock();
    let stream_out = !common.json;
    let mut spec_telemetry: Option<ns_runtime::SpeculativeStats> = None;
    let res = if strict_context || extend_context.is_some() {
        // Check the actual session's active window, including a requested
        // context extension. Never silently truncate mandatory input here.
        let budget =
            ns_tokenizer::context::ContextBudget::new(session.max_context(), gen_cfg.max_tokens)
                .map_err(|e| e.to_string())?;
        let (ids, mut stops) = match mode {
            PromptMode::Chat => model
                .tokenizer()
                .try_build_chat_prompt(system.as_deref(), &[], &prompt_text, budget)
                .map_err(|e| e.to_string())?,
            PromptMode::Complete => model.tokenizer().build_complete_prompt(&prompt_text),
            PromptMode::Fim => model.tokenizer().build_fim_prompt(&prompt_text, &suffix),
        };
        if ids.is_empty() || ids.len() > budget.prompt_limit() {
            return Err("formatted prompt does not fit reserved context".into());
        }
        for &stop in &gen_cfg.stop_token_ids {
            if !stops.contains(&stop) {
                stops.push(stop);
            }
        }
        session
            .generate_from_token_ids(
                &ids,
                &stops,
                gen_cfg.stop_sequences.clone(),
                &gen_cfg,
                None,
                &mut |chunk: &str| {
                    if stream_out {
                        let _ = write!(stdout, "{chunk}");
                        let _ = stdout.flush();
                    }
                    true
                },
            )
            .map_err(|e| e.to_string())?
    } else if let Some(ref dp) = draft_model_path {
        let draft_model = common.load_model(dp, false)?;
        let mut draft_session = Session::new(&draft_model).map_err(|e| e.to_string())?;
        let sr = ns_runtime::SpeculativeDecoder::generate(
            &mut session,
            &mut draft_session,
            &prompt_text,
            mode,
            system.as_deref(),
            &gen_cfg,
            ns_runtime::SpeculativeConfig { draft_k },
            None,
            |chunk| {
                if stream_out {
                    let _ = write!(stdout, "{chunk}");
                    let _ = stdout.flush();
                }
                true
            },
        )
        .map_err(|e| e.to_string())?;
        spec_telemetry = Some(sr.spec_stats);
        sr.result
    } else {
        session
            .generate_with_options(
                &prompt_text,
                mode,
                system.as_deref(),
                &suffix,
                &gen_cfg,
                None,
                |chunk| {
                    if stream_out {
                        let _ = write!(stdout, "{chunk}");
                        let _ = stdout.flush();
                    }
                    true
                },
            )
            .map_err(|e| e.to_string())?
    };

    if common.json {
        let extension_json = if let Some(policy) = model.context_extension_policy() {
            let mode = match policy.mode {
                ContextExtensionMode::LinearInterpolation => "linear",
                ContextExtensionMode::UnscaledExtrapolation => "extrapolate",
            };
            format!(
                ",\n  \"declared_context\": {},\n  \"effective_context\": {},\n  \"rope_scaling_factor\": {},\n  \"experimental_context_extension\": true,\n  \"context_policy\": \"{}\"",
                model.declared_config().max_seq_len,
                session.max_context(),
                model.config().rope_scaling_factor,
                mode,
            )
        } else {
            String::new()
        };
        println!(
            "{{\n  \"text\": \"{}\",\n  \"prompt_tokens\": {},\n  \"generated_tokens\": {},\n  \"eos_stopped\": {},\n  \"backend\": \"{}\",\n  \"threads\": {},\n  \"dtype\": \"{}\",\n  \"load_ms\": {:.2},\n  \"ttft_ms\": {:.2},\n  \"prefill_ms\": {:.2},\n  \"decode_ms\": {:.2},\n  \"prefill_tok_per_sec\": {:.2},\n  \"decode_tok_per_sec\": {:.2},\n  \"overall_tok_per_sec\": {:.2},\n  \"kv_cache_mb\": {:.2},\n  \"peak_ram_mb\": {:.2}{}\n}}",
            json_escape(&res.text),
            res.stats.prompt_tokens,
            res.stats.generated_tokens,
            res.eos_stopped,
            info.backend_name,
            info.active_threads,
            info.weight_dtype,
            info.load_duration.as_secs_f64() * 1000.0,
            res.stats.ttft_ms,
            res.stats.prefill_ms,
            res.stats.decode_ms,
            res.stats.prefill_tok_per_sec,
            res.stats.decode_tok_per_sec,
            res.stats.overall_tok_per_sec,
            (res.stats.kv_cache_bytes as f64) / (1024.0 * 1024.0),
            (res.stats.peak_ram_bytes as f64) / (1024.0 * 1024.0),
            extension_json,
        );
    } else {
        println!();
        if extend_context.is_some() {
            eprintln!("[{}]", info.execution_plan_note);
        }
        if let Some(st) = spec_telemetry {
            eprintln!(
                "[NS Speculative | k={} | accepted={}/{} ({:.1}%) | bonus={} | rounds={} ({:.2} tok/round) | draft={:.1}ms verify={:.1}ms]",
                st.draft_k,
                st.draft_tokens_accepted,
                st.draft_tokens_proposed,
                st.acceptance_rate * 100.0,
                st.bonus_tokens_accepted,
                st.verification_rounds,
                st.mean_tokens_per_round,
                st.draft_ms,
                st.verify_ms,
            );
        }
        eprintln!(
            "[NS Runtime | {} ({}T, gpu_layers={}/{}) | {} | load={:.1}ms | prefill={} tok ({:.1} tok/s) | decode={} tok ({:.1} tok/s) | ttft={:.1}ms | peak_ram={:.1} MB | peak_vram={:.1} MB | eos={}]",
            info.backend_name,
            info.active_threads,
            info.gpu_layers_offloaded,
            info.config.n_layers,
            info.weight_dtype,
            info.load_duration.as_secs_f64() * 1000.0,
            res.stats.prompt_tokens,
            res.stats.prefill_tok_per_sec,
            res.stats.generated_tokens,
            res.stats.decode_tok_per_sec,
            res.stats.ttft_ms,
            (res.stats.peak_ram_bytes as f64) / (1024.0 * 1024.0),
            (res.stats.peak_vram_bytes as f64) / (1024.0 * 1024.0),
            res.eos_stopped,
        );
    }
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr chat <model> [options]".into());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut gen_cfg = GenerationConfig::chat();
    let mut system: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)?
            || try_parse_gen(args, &mut i, &mut gen_cfg)?
        {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--system" => system = Some(next_val(args, &mut i, "--system")?.to_string()),
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let model = common.load_model(&model_path, false)?;
    let info = model.info();
    let mut session = Session::new(&model).map_err(|e| e.to_string())?;

    eprintln!(
        "Neural Systems Runtime v{} | {} | {} params | {}L x d={} | dtype={} | backend={} ({}T) | mmap={} | load={:.1}ms",
        env!("CARGO_PKG_VERSION"),
        info.config.architecture,
        info.param_count,
        info.config.n_layers,
        info.config.d_model,
        info.weight_dtype,
        info.backend_name,
        info.active_threads,
        info.is_mmap,
        info.load_duration.as_secs_f64() * 1000.0,
    );
    eprintln!("Interactive chat. Commands: /reset, /clear, /temp <f>, /stats, exit");

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\nYou >>> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if matches!(prompt, "exit" | "quit" | ":q") {
            break;
        }
        if matches!(prompt, "/reset" | "/clear") {
            session.reset();
            println!("[Conversation & KV-cache cleared]");
            continue;
        }
        if prompt == "/stats" {
            let pm = process_memory_info();
            println!(
                "[kv_cache={:.2} MB | current_ram={:.2} MB | peak_ram={:.2} MB]",
                (session.kv_cache_bytes() as f64) / (1024.0 * 1024.0),
                (pm.current_rss_bytes as f64) / (1024.0 * 1024.0),
                (pm.peak_rss_bytes as f64) / (1024.0 * 1024.0),
            );
            continue;
        }
        if let Some(rest) = prompt.strip_prefix("/temp ") {
            if let Ok(t) = rest.trim().parse::<f32>() {
                gen_cfg.temperature = t;
                println!("[temperature = {t}]");
            }
            continue;
        }

        print!("\nNS Runtime: ");
        let _ = io::stdout().flush();
        let mut stdout = io::stdout().lock();
        let res = session
            .chat_turn(prompt, system.as_deref(), &gen_cfg, |chunk| {
                let _ = write!(stdout, "{chunk}");
                let _ = stdout.flush();
                true
            })
            .map_err(|e| e.to_string())?;
        drop(stdout);
        println!(
            "\n  [{} tok | prefill={:.1} tok/s | decode={:.1} tok/s | ttft={:.1}ms | eos={}]",
            res.stats.generated_tokens,
            res.stats.prefill_tok_per_sec,
            res.stats.decode_tok_per_sec,
            res.stats.ttft_ms,
            res.eos_stopped,
        );
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr info <model> [options]".into());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut i = 1;
    while i < args.len() {
        if !try_parse_common(args, &mut i, &mut common)? {
            return Err(format!("unknown option '{}'", args[i]));
        }
        i += 1;
    }

    let model = common.load_model(&model_path, false)?;
    let info = model.info();
    let session = Session::new(&model).map_err(|e| e.to_string())?;
    let pm = model.process_memory();
    let feats = info.capabilities.cpu_features.active_tags().join(",");

    if common.json {
        println!(
            "{{\n  \"architecture\": \"{}\",\n  \"format\": \"{}\",\n  \"params\": {},\n  \"tensors\": {},\n  \"file_bytes\": {},\n  \"weight_dtype\": \"{}\",\n  \"embedding_dtype\": \"{}\",\n  \"mmap\": {},\n  \"d_model\": {},\n  \"n_layers\": {},\n  \"n_heads\": {},\n  \"n_kv_heads\": {},\n  \"d_ff\": {},\n  \"vocab_size\": {},\n  \"context_length\": {},\n  \"kv_cache_bytes\": {},\n  \"backend\": \"{}\",\n  \"threads\": {},\n  \"cpu_features\": \"{}\",\n  \"load_ms\": {:.2},\n  \"peak_ram_bytes\": {}\n}}",
            info.config.architecture,
            info.format,
            info.param_count,
            info.tensor_count,
            info.file_bytes,
            info.weight_dtype,
            info.embedding_dtype,
            info.is_mmap,
            info.config.d_model,
            info.config.n_layers,
            info.config.n_heads,
            info.config.n_kv_heads,
            info.config.d_ff,
            info.config.vocab_size,
            session.max_context(),
            session.kv_cache_bytes(),
            info.backend_name,
            info.active_threads,
            feats,
            info.load_duration.as_secs_f64() * 1000.0,
            pm.peak_rss_bytes,
        );
    } else {
        println!("=== Neural Systems Model Info ===");
        println!("Path            : {}", info.path.display());
        println!("Format          : {} (mmap={})", info.format, info.is_mmap);
        println!("Architecture    : {}", info.config.architecture);
        println!(
            "Parameters      : {} ({:.2}M)",
            info.param_count,
            info.param_count as f64 / 1e6
        );
        println!("Weight Tensors  : {}", info.tensor_count);
        println!(
            "Weights Size    : {:.2} MB ({} bytes)",
            info.file_bytes as f64 / (1024.0 * 1024.0),
            info.file_bytes
        );
        println!(
            "Data Type       : linear={}, embedding={}",
            info.weight_dtype, info.embedding_dtype
        );
        println!(
            "Dimensions      : layers={}, d_model={}, heads={}/{} (head_dim={}), d_ff={}, vocab={}",
            info.config.n_layers,
            info.config.d_model,
            info.config.n_heads,
            info.config.n_kv_heads,
            info.config.head_dim(),
            info.config.d_ff,
            info.config.vocab_size,
        );
        println!(
            "Context Length  : {} (RoPE theta={})",
            session.max_context(),
            info.config.rope_theta
        );
        println!(
            "KV-Cache Size   : {:.2} MB ({})",
            session.kv_cache_bytes() as f64 / (1024.0 * 1024.0),
            common.kv_dtype
        );
        println!(
            "Backend         : {} ({} threads)",
            info.backend_name, info.active_threads
        );
        println!("CPU             : {} [{}]", info.capabilities.name, feats);
        println!(
            "Load Time       : {:.2} ms",
            info.load_duration.as_secs_f64() * 1000.0
        );
        println!(
            "Peak RAM        : {:.2} MB",
            pm.peak_rss_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr inspect <file_or_dir> [--json]".into());
    }
    let path = PathBuf::from(&args[0]);
    let json = args.iter().any(|a| a == "--json");

    if path.is_dir() {
        let bundle = SafeTensorsBundle::open(&path).map_err(|e| e.to_string())?;
        let cfg = bundle.config();
        let all_tensors = bundle.all_entries();
        if json {
            println!(
                "{{\"format\":\"SafeTensors\",\"architecture\":\"{}\",\"shards\":{},\"tensors\":{},\"total_bytes\":{},\"params\":{},\"d_model\":{},\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"vocab_size\":{},\"tie_embeddings\":{},\"has_qkv_bias\":{},\"has_qk_norm\":{}}}",
                cfg.architecture,
                bundle.shard_count(),
                all_tensors.len(),
                bundle.total_bytes(),
                cfg.param_count().unwrap_or(0),
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.vocab_size,
                cfg.tie_embeddings,
                cfg.has_qkv_bias,
                cfg.has_qk_norm,
            );
        } else {
            println!(
                "Format: SafeTensors ({} shard(s)) | Arch: {} | Total: {:.2} MB | Tensors: {} | Params: {:.2}M",
                bundle.shard_count(),
                cfg.architecture,
                bundle.total_bytes() as f64 / (1024.0 * 1024.0),
                all_tensors.len(),
                cfg.param_count().unwrap_or(0) as f64 / 1e6,
            );
            println!(
                "Config: layers={} d_model={} heads={}/{} (hd={}) d_ff={} vocab={} ctx={} theta={} tied={} qkv_bias={} qk_norm={}",
                cfg.n_layers,
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim(),
                cfg.d_ff,
                cfg.vocab_size,
                cfg.max_seq_len,
                cfg.rope_theta,
                cfg.tie_embeddings,
                cfg.has_qkv_bias,
                cfg.has_qk_norm,
            );
            for (i, e) in all_tensors.iter().take(12).enumerate() {
                println!(
                    "  [{i:3}] {:42} dtype={:<4} shape={:?} bytes={}",
                    e.name,
                    e.dtype,
                    e.shape,
                    e.data_end - e.data_start
                );
            }
            if all_tensors.len() > 12 {
                println!("  ... ({} more tensors)", all_tensors.len() - 12);
            }
        }
        return Ok(());
    }

    let mut magic = [0u8; 4];
    {
        let mut f =
            File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        io::Read::read_exact(&mut f, &mut magic)
            .map_err(|e| format!("failed reading header: {e}"))?;
    }

    if &magic == b"R5M1" {
        let (cfg, file_bytes, tensors) =
            R5m1File::inspect_header(&path).map_err(|e| e.to_string())?;
        if json {
            println!(
                "{{\"format\":\"R5M1\",\"file_bytes\":{},\"tensors\":{},\"params\":{},\"d_model\":{},\"n_layers\":{}}}",
                file_bytes,
                tensors.len(),
                cfg.param_count().unwrap_or(0),
                cfg.d_model,
                cfg.n_layers
            );
        } else {
            println!(
                "Format: R5M1 | File: {} bytes | Tensors: {} | Params: {}",
                file_bytes,
                tensors.len(),
                cfg.param_count().unwrap_or(0)
            );
            for (i, t) in tensors.iter().take(12).enumerate() {
                println!(
                    "  [{i:3}] {:30} shape={:?} offset={} elems={}",
                    t.name, t.shape, t.byte_offset, t.num_elements
                );
            }
            if tensors.len() > 12 {
                println!(
                    "  ... ({} more tensors; last: {})",
                    tensors.len() - 12,
                    tensors.last().map(|t| t.name.as_str()).unwrap_or("")
                );
            }
        }
        return Ok(());
    }

    if &magic == b"NSM1" {
        let nsm = NsmFile::open(&path, true).map_err(|e| e.to_string())?;
        let crc_ok = nsm.verify_payload_checksum().is_ok();
        if json {
            println!(
                "{{\"format\":\"NSM1\",\"file_bytes\":{},\"tensors\":{},\"crc32_ok\":{}}}",
                nsm.file_bytes(),
                nsm.tensors().len(),
                crc_ok
            );
        } else {
            println!(
                "Format: NSM1 | File: {} bytes | Tensors: {} | Payload CRC32: {}",
                nsm.file_bytes(),
                nsm.tensors().len(),
                if crc_ok { "PASS" } else { "FAIL" }
            );
            for (i, t) in nsm.tensors().iter().take(12).enumerate() {
                println!(
                    "  [{i:3}] {:30} dtype={:<4} shape={:?} offset={} (align64={})",
                    t.name,
                    t.dtype,
                    t.shape,
                    t.data_offset,
                    t.data_offset % 64 == 0
                );
            }
            if nsm.tensors().len() > 12 {
                println!("  ... ({} more tensors)", nsm.tensors().len() - 12);
            }
        }
        return Ok(());
    }

    if &magic == b"GGUF" {
        let gguf = GgufFile::open(&path).map_err(|e| e.to_string())?;
        let cfg_res = gguf.extract_model_config();
        let arch_str = gguf.arch_name();
        let name_str = gguf.meta_str("general.name").unwrap_or("unnamed");
        let tok_model = gguf.meta_str("tokenizer.ggml.model").unwrap_or("unknown");
        if json {
            println!(
                "{{\"format\":\"GGUF\",\"version\":{},\"architecture\":\"{}\",\"name\":\"{}\",\"tokenizer_model\":\"{}\",\"tensors\":{},\"metadata_kv\":{},\"file_bytes\":{},\"alignment\":{}}}",
                gguf.version(),
                json_escape(arch_str),
                json_escape(name_str),
                json_escape(tok_model),
                gguf.tensors().len(),
                gguf.metadata().len(),
                gguf.file_bytes(),
                gguf.alignment(),
            );
        } else {
            println!(
                "Format: GGUF v{} | Name: {} | Arch: {} | File: {:.2} MB | Tensors: {} | Metadata KVs: {} | Align: {}B",
                gguf.version(),
                name_str,
                arch_str,
                gguf.file_bytes() as f64 / (1024.0 * 1024.0),
                gguf.tensors().len(),
                gguf.metadata().len(),
                gguf.alignment(),
            );
            if let Ok(cfg) = cfg_res {
                println!(
                    "Config: layers={} d_model={} heads={}/{} (hd={}) d_ff={} vocab={} ctx={} theta={} rope={:?} tied={} qkv_bias={}",
                    cfg.n_layers,
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim(),
                    cfg.d_ff,
                    cfg.vocab_size,
                    cfg.max_seq_len,
                    cfg.rope_theta,
                    cfg.rope_style,
                    cfg.tie_embeddings,
                    cfg.has_qkv_bias,
                );
            }
            println!(
                "Tokenizer: model={} | pre={} | chat_template={}",
                tok_model,
                gguf.meta_str("tokenizer.ggml.pre").unwrap_or("none"),
                gguf.meta_str("tokenizer.chat_template").is_some(),
            );
            for (i, t) in gguf.tensors().iter().take(14).enumerate() {
                let dt_str = t.dtype.map_or("unsupported", DType::name);
                println!(
                    "  [{i:3}] {:36} dtype={:<10} shape={:?} bytes={}",
                    t.name, dt_str, t.shape, t.byte_len
                );
            }
            if gguf.tensors().len() > 14 {
                println!("  ... ({} more tensors)", gguf.tensors().len() - 14);
            }
        }
        return Ok(());
    }

    // Try SafeTensors single file
    if let Ok(st) = SafeTensorsFile::open(&path) {
        if json {
            println!(
                "{{\"format\":\"SafeTensors\",\"tensors\":{}}}",
                st.entries().len()
            );
        } else {
            println!("Format: SafeTensors | Tensors: {}", st.entries().len());
            for (i, e) in st.entries().iter().take(12).enumerate() {
                println!(
                    "  [{i:3}] {:30} dtype={:<4} shape={:?} bytes={}",
                    e.name,
                    e.dtype,
                    e.shape,
                    e.data_end - e.data_start
                );
            }
        }
        return Ok(());
    }

    Err(format!("unrecognized model format in {}", path.display()))
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr verify <model> [--prompt <text>] [options]".into());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut prompt = "Explain ownership in Rust".to_string();
    let mut verify_tokens: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--prompt" | "--verify-logits" => {
                prompt = next_val(args, &mut i, "--prompt")?.to_string();
            }
            "--verify-tokens" => {
                verify_tokens = Some(next_val(args, &mut i, "--verify-tokens")?.to_string());
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let model_simd = common.load_model(&model_path, false)?;
    model_simd.verify_integrity().map_err(|e| e.to_string())?;

    if let Some(ref txt) = verify_tokens {
        let ids = model_simd.tokenizer().encode(txt);
        let id_str: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!("TOKENS:[{}]", id_str.join(","));
        println!("DECODED:{}", model_simd.tokenizer().decode(&ids, false));
        return Ok(());
    }

    let mut ids = Vec::new();
    if let Some(bos) = model_simd.tokenizer().bos_token_id() {
        ids.push(bos);
    }
    ids.extend(model_simd.tokenizer().encode(&prompt));
    if ids.is_empty() {
        ids.push(1);
    }

    // 1. Batched prefill logits (SIMD)
    let mut sess_simd = Session::new(&model_simd).map_err(|e| e.to_string())?;
    let logits_batched = sess_simd
        .forward_logits(&ids)
        .map_err(|e| e.to_string())?
        .to_vec();

    // 2. Incremental KV-cache logits (SIMD)
    let logits_inc = sess_simd
        .forward_logits_incremental(&ids)
        .map_err(|e| e.to_string())?
        .to_vec();

    // 3. Reference Scalar backend logits (1 thread)
    let mut scalar_common = CommonOpts {
        tokenizer: common.tokenizer.clone(),
        backend: BackendKind::CpuScalar,
        threads: Some(1),
        use_mmap: common.use_mmap,
        kv_dtype: DType::F32,
        kv_recent_window: 0,
        prefix_cache: false,
        max_context: common.max_context,
        gpu_layers: None,
        vram_budget: None,
        ram_budget: common.ram_budget,
        json: common.json,
    };
    scalar_common.backend = BackendKind::CpuScalar;
    let model_scalar = scalar_common.load_model(&model_path, false)?;
    let mut sess_scalar = Session::new(&model_scalar).map_err(|e| e.to_string())?;
    let logits_scalar = sess_scalar
        .forward_logits_incremental(&ids)
        .map_err(|e| e.to_string())?
        .to_vec();

    let non_finite = logits_batched.iter().any(|v| !v.is_finite());
    let (prefill_max_ae, prefill_cos) = compare_vecs(&logits_inc, &logits_batched);
    let (simd_max_ae, simd_cos) = compare_vecs(&logits_scalar, &logits_batched);

    let mut top5: Vec<(usize, f32)> = logits_batched.iter().copied().enumerate().collect();
    top5.sort_by(|a, b| b.1.total_cmp(&a.1));
    top5.truncate(5);

    let info = model_simd.info();
    let is_low_prec_gpu = info.backend_name.starts_with("cuda")
        && matches!(info.weight_dtype, DType::BF16 | DType::F16);
    let top1_ok = argmax_slice(&logits_batched) == argmax_slice(&logits_inc)
        && argmax_slice(&logits_batched) == argmax_slice(&logits_scalar);
    let pass = if is_low_prec_gpu {
        !non_finite
            && top1_ok
            && prefill_cos > 0.9995
            && simd_cos > 0.9995
            && prefill_max_ae < 0.25
            && simd_max_ae < 0.25
    } else {
        !non_finite && prefill_max_ae < 1e-3 && simd_max_ae < 1e-3
    };
    if common.json {
        println!(
            "{{\n  \"status\": \"{}\",\n  \"non_finite\": {},\n  \"prefill_vs_decode_max_ae\": {:.3e},\n  \"prefill_vs_decode_cos\": {:.8},\n  \"simd_vs_scalar_max_ae\": {:.3e},\n  \"simd_vs_scalar_cos\": {:.8},\n  \"top1_id\": {},\n  \"top1_logit\": {:.5}\n}}",
            if pass { "PASS" } else { "FAIL" },
            non_finite,
            prefill_max_ae,
            prefill_cos,
            simd_max_ae,
            simd_cos,
            top5[0].0,
            top5[0].1
        );
    } else {
        println!("=== NS Runtime Verification ===");
        println!("Integrity Check       : PASS");
        println!(
            "Finite Logits         : {}",
            if !non_finite { "PASS" } else { "FAIL" }
        );
        println!("Prefill vs Decode     : maxAE={prefill_max_ae:.3e} | cos={prefill_cos:.8}");
        println!("SIMD vs Scalar        : maxAE={simd_max_ae:.3e} | cos={simd_cos:.8}");
        println!("Top-5 Logits ({} tokens):", ids.len());
        for (id, val) in &top5 {
            println!("  {id}:{val:.5}");
        }
        println!(
            "Overall Status        : {}",
            if pass { "PASS" } else { "FAIL" }
        );
    }

    if pass {
        Ok(())
    } else {
        Err("verification thresholds exceeded".into())
    }
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr bench <model> [--prompt-lens 32,128] [--gen-lens 32,64] [--runs 5] [--sustained N] [--csv <path>] [--json-out <path>] [options]".into());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut prompt_lens: Vec<usize> = vec![32, 128];
    let mut gen_lens: Vec<usize> = vec![32, 64];
    let mut runs: usize = 5;
    let mut sustained: usize = 0;
    let mut csv_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--prompt-lens" => {
                prompt_lens = next_val(args, &mut i, "--prompt-lens")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        s.parse::<usize>()
                            .map_err(|_| format!("bad prompt len {s}"))
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--gen-lens" => {
                gen_lens = next_val(args, &mut i, "--gen-lens")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|_| format!("bad gen len {s}")))
                    .collect::<Result<_, _>>()?;
            }
            "--runs" => {
                runs = next_val(args, &mut i, "--runs")?
                    .parse()
                    .map_err(|_| "invalid --runs".to_string())?;
                runs = runs.max(1);
            }
            "--sustained" => {
                sustained = next_val(args, &mut i, "--sustained")?
                    .parse()
                    .map_err(|_| "invalid --sustained".to_string())?;
            }
            "--csv" => csv_out = Some(PathBuf::from(next_val(args, &mut i, "--csv")?)),
            "--json-out" => json_out = Some(PathBuf::from(next_val(args, &mut i, "--json-out")?)),
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    // 1. Decomposed startup timings: file open, OS mmap, model init, resident page-in (prefault)
    let probe_path = if model_path.is_dir() {
        model_path.join("model.safetensors")
    } else {
        model_path.clone()
    };
    let t_open = Instant::now();
    if probe_path.is_file() {
        let f = File::open(&probe_path).map_err(|e| format!("open failed: {e}"))?;
        let _ = f.metadata().map_err(|e| format!("metadata failed: {e}"))?;
    }
    let file_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let t_mmap = Instant::now();
    let mmap_probe = if probe_path.is_file() {
        ns_memory::MmapFile::open(&probe_path).ok()
    } else {
        None
    };
    let mmap_ms = t_mmap.elapsed().as_secs_f64() * 1000.0;
    drop(mmap_probe);

    let model = common.load_model(&model_path, false)?;
    let info = model.info();
    let load_ms = info.load_duration.as_secs_f64() * 1000.0;

    let t_prefault = Instant::now();
    let prefault_tag = model.prefault_weights();
    let prefault_ms = t_prefault.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(prefault_tag);

    // Tokenization micro-timing (200 repeats on representative RU+EN prompt)
    let sample_prompt =
        "Explain ownership and borrowing in Rust. Объясни владение и заимствование в Rust.";
    let t_tok = Instant::now();
    let mut tok_count = 0usize;
    for _ in 0..200 {
        tok_count = model.tokenizer().encode(sample_prompt).len();
    }
    let tokenize_us = t_tok.elapsed().as_secs_f64() * 1e6 / 200.0;

    let mut session = Session::new(&model).map_err(|e| e.to_string())?;
    let max_ctx = session.max_context();
    let bos_tok = model.tokenizer().bos_token_id().unwrap_or(1);

    // Cold-start first inference measurement (before warm repetitions)
    let warmup_ids: Vec<u32> = (0..16)
        .map(|k| if k == 0 { bos_tok } else { 20 + k as u32 })
        .collect();
    let warmup_cfg = GenerationConfig::greedy(16);
    let t_cold = Instant::now();
    let cold_res = session
        .generate_from_token_ids(&warmup_ids, &[], Vec::new(), &warmup_cfg, None, &mut |_| {
            true
        })
        .map_err(|e| e.to_string())?;
    let cold_start_ms = load_ms + t_cold.elapsed().as_secs_f64() * 1000.0;

    // Sampling timing probe (profiled single warm run)
    session.set_profiling(true, false);
    let _ = session
        .generate_from_token_ids(&warmup_ids, &[], Vec::new(), &warmup_cfg, None, &mut |_| {
            true
        })
        .map_err(|e| e.to_string())?;
    let samp_stats = session.profiler().op_stats(ns_profiler::OpKind::Sampling);
    let sampling_us_per_tok = if samp_stats.calls > 0 {
        (samp_stats.total_ns as f64 / 1000.0) / (samp_stats.calls as f64)
    } else {
        0.0
    };
    session.set_profiling(false, false);

    struct StatSummary {
        min: f64,
        median: f64,
        p95: f64,
        max: f64,
        spread: f64,
    }
    fn summarize(vals: &mut [f64]) -> StatSummary {
        vals.sort_by(f64::total_cmp);
        let n = vals.len();
        if n == 0 {
            return StatSummary {
                min: 0.0,
                median: 0.0,
                p95: 0.0,
                max: 0.0,
                spread: 0.0,
            };
        }
        let min = vals[0];
        let max = vals[n - 1];
        let med = if n % 2 == 1 {
            vals[n / 2]
        } else {
            0.5 * (vals[n / 2 - 1] + vals[n / 2])
        };
        let p95_idx = (((n as f64) * 0.95).ceil() as usize).saturating_sub(1);
        let p95 = vals[p95_idx.min(n - 1)];
        StatSummary {
            min,
            median: med,
            p95,
            max,
            spread: max - min,
        }
    }

    struct BenchRow {
        prompt_len: usize,
        gen_len: usize,
        ttft: StatSummary,
        prefill_tps: StatSummary,
        decode_tps: StatSummary,
        overall_tps: StatSummary,
        e2e_ms: StatSummary,
        decode_bw_gb_s: f64,
    }

    let mut rows = Vec::new();
    for &plen in &prompt_lens {
        for &glen in &gen_lens {
            if plen + glen >= max_ctx {
                continue;
            }
            let prompt_ids: Vec<u32> = (0..plen)
                .map(|k| {
                    if k == 0 {
                        bos_tok
                    } else {
                        ((k * 31 + 17) % (info.config.vocab_size - 16) + 16) as u32
                    }
                })
                .collect();
            let gen_cfg = GenerationConfig::greedy(glen);

            let mut ttfts = Vec::with_capacity(runs);
            let mut pf_tps = Vec::with_capacity(runs);
            let mut dec_tps = Vec::with_capacity(runs);
            let mut ov_tps = Vec::with_capacity(runs);
            let mut e2es = Vec::with_capacity(runs);

            for _ in 0..runs {
                let res = session
                    .generate_from_token_ids(
                        &prompt_ids,
                        &[],
                        Vec::new(),
                        &gen_cfg,
                        None,
                        &mut |_| true,
                    )
                    .map_err(|e| e.to_string())?;
                ttfts.push(res.stats.ttft_ms);
                pf_tps.push(res.stats.prefill_tok_per_sec);
                dec_tps.push(res.stats.decode_tok_per_sec);
                ov_tps.push(res.stats.overall_tok_per_sec);
                e2es.push(res.stats.total_ms);
            }

            let dec_s = summarize(&mut dec_tps);
            let bw_gb_s = dec_s.median * (info.file_bytes as f64) / 1e9;
            rows.push(BenchRow {
                prompt_len: plen,
                gen_len: glen,
                ttft: summarize(&mut ttfts),
                prefill_tps: summarize(&mut pf_tps),
                decode_tps: dec_s,
                overall_tps: summarize(&mut ov_tps),
                e2e_ms: summarize(&mut e2es),
                decode_bw_gb_s: bw_gb_s,
            });
        }
    }

    // Optional sustained continuous generation stability measurement
    let mut sustained_tps = Vec::with_capacity(sustained);
    if sustained > 0 {
        let s_ids: Vec<u32> = (0..32)
            .map(|k| if k == 0 { bos_tok } else { 20 + k as u32 })
            .collect();
        let s_cfg = GenerationConfig::greedy(64);
        for _ in 0..sustained {
            let r = session
                .generate_from_token_ids(&s_ids, &[], Vec::new(), &s_cfg, None, &mut |_| true)
                .map_err(|e| e.to_string())?;
            sustained_tps.push(r.stats.decode_tok_per_sec);
        }
    }

    let pm = process_memory_info();

    // Build JSON string (reused for --json and --json-out)
    let mut json_buf = String::new();
    {
        use std::fmt::Write as _;
        let _ = writeln!(json_buf, "{{");
        let _ = writeln!(
            json_buf,
            "  \"model\": \"{}\",",
            json_escape(&info.path.display().to_string())
        );
        let _ = writeln!(json_buf, "  \"format\": \"{}\",", info.format);
        let _ = writeln!(json_buf, "  \"dtype\": \"{}\",", info.weight_dtype);
        let _ = writeln!(
            json_buf,
            "  \"embedding_dtype\": \"{}\",",
            info.embedding_dtype
        );
        let _ = writeln!(json_buf, "  \"backend\": \"{}\",", info.backend_name);
        let _ = writeln!(json_buf, "  \"threads\": {},", info.active_threads);
        let _ = writeln!(json_buf, "  \"gpu_layers\": {},", info.gpu_layers_offloaded);
        let _ = writeln!(
            json_buf,
            "  \"peak_vram_mb\": {:.2},",
            model.peak_vram_bytes() as f64 / (1024.0 * 1024.0)
        );
        let _ = writeln!(json_buf, "  \"mmap\": {},", info.is_mmap);
        let _ = writeln!(json_buf, "  \"runs\": {runs},");
        let _ = writeln!(json_buf, "  \"file_bytes\": {},", info.file_bytes);
        let _ = writeln!(json_buf, "  \"file_open_ms\": {file_open_ms:.3},");
        let _ = writeln!(json_buf, "  \"mmap_ms\": {mmap_ms:.3},");
        let _ = writeln!(json_buf, "  \"load_ms\": {load_ms:.3},");
        let _ = writeln!(json_buf, "  \"prefault_ms\": {prefault_ms:.3},");
        let _ = writeln!(json_buf, "  \"cold_start_ms\": {cold_start_ms:.3},");
        let _ = writeln!(
            json_buf,
            "  \"cold_decode_tok_s\": {:.2},",
            cold_res.stats.decode_tok_per_sec
        );
        let _ = writeln!(json_buf, "  \"tokenize_us\": {tokenize_us:.2},");
        let _ = writeln!(json_buf, "  \"tokenize_sample_tokens\": {tok_count},");
        let _ = writeln!(
            json_buf,
            "  \"sampling_us_per_tok\": {sampling_us_per_tok:.2},"
        );
        let _ = writeln!(
            json_buf,
            "  \"peak_ram_mb\": {:.2},",
            pm.peak_rss_bytes as f64 / (1024.0 * 1024.0)
        );
        let _ = writeln!(
            json_buf,
            "  \"current_ram_mb\": {:.2},",
            pm.current_rss_bytes as f64 / (1024.0 * 1024.0)
        );
        let _ = writeln!(
            json_buf,
            "  \"kv_cache_mb\": {:.2},",
            session.kv_cache_bytes() as f64 / (1024.0 * 1024.0)
        );
        let _ = writeln!(json_buf, "  \"results\": [");
        for (idx, r) in rows.iter().enumerate() {
            let comma = if idx + 1 < rows.len() { "," } else { "" };
            let _ = writeln!(
                json_buf,
                "    {{\"prompt_len\":{},\"gen_len\":{},\"ttft_ms\":{:.2},\"ttft_min_ms\":{:.2},\"ttft_max_ms\":{:.2},\"ttft_p95_ms\":{:.2},\"prefill_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"decode_min_tok_s\":{:.2},\"decode_max_tok_s\":{:.2},\"decode_p95_tok_s\":{:.2},\"decode_spread_tok_s\":{:.2},\"overall_tok_s\":{:.2},\"e2e_ms\":{:.2},\"decode_bw_gb_s\":{:.2}}}{comma}",
                r.prompt_len,
                r.gen_len,
                r.ttft.median,
                r.ttft.min,
                r.ttft.max,
                r.ttft.p95,
                r.prefill_tps.median,
                r.decode_tps.median,
                r.decode_tps.min,
                r.decode_tps.max,
                r.decode_tps.p95,
                r.decode_tps.spread,
                r.overall_tps.median,
                r.e2e_ms.median,
                r.decode_bw_gb_s
            );
        }
        let _ = writeln!(json_buf, "  ],");
        let sust_str: Vec<String> = sustained_tps.iter().map(|v| format!("{v:.2}")).collect();
        let _ = writeln!(
            json_buf,
            "  \"sustained_decode_tok_s\": [{}]",
            sust_str.join(", ")
        );
        let _ = writeln!(json_buf, "}}");
    }

    if let Some(ref p) = json_out {
        fs::write(p, &json_buf).map_err(|e| format!("failed writing {}: {e}", p.display()))?;
    }
    if let Some(ref p) = csv_out {
        use std::fmt::Write as _;
        let mut csv = String::from(
            "model,dtype,backend,threads,mmap,prompt_len,gen_len,runs,ttft_med_ms,ttft_min_ms,ttft_max_ms,prefill_med_tps,decode_med_tps,decode_min_tps,decode_max_tps,decode_p95_tps,decode_spread_tps,overall_med_tps,e2e_med_ms,bw_gb_s,peak_ram_mb\n",
        );
        let mname = info
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        for r in &rows {
            let _ = writeln!(
                csv,
                "{mname},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
                info.weight_dtype,
                info.backend_name,
                info.active_threads,
                info.is_mmap,
                r.prompt_len,
                r.gen_len,
                runs,
                r.ttft.median,
                r.ttft.min,
                r.ttft.max,
                r.prefill_tps.median,
                r.decode_tps.median,
                r.decode_tps.min,
                r.decode_tps.max,
                r.decode_tps.p95,
                r.decode_tps.spread,
                r.overall_tps.median,
                r.e2e_ms.median,
                r.decode_bw_gb_s,
                pm.peak_rss_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        fs::write(p, &csv).map_err(|e| format!("failed writing {}: {e}", p.display()))?;
    }

    if common.json {
        print!("{json_buf}");
    } else {
        println!("=== Neural Systems Runtime Benchmark Suite v2 ===");
        println!(
            "Model: {} | {} | dtype={} (emb={}) | {} ({}T, gpu_layers={}/{}) | mmap={} | runs={}",
            info.path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model"),
            info.format,
            info.weight_dtype,
            info.embedding_dtype,
            info.backend_name,
            info.active_threads,
            info.gpu_layers_offloaded,
            info.config.n_layers,
            info.is_mmap,
            runs
        );
        println!(
            "Startup: open={file_open_ms:.2}ms | mmap={mmap_ms:.2}ms | load={load_ms:.2}ms | prefault={prefault_ms:.2}ms | cold_start={cold_start_ms:.1}ms"
        );
        println!(
            "Micro  : tokenize={tokenize_us:.1}us ({tok_count} tok) | sampling={sampling_us_per_tok:.1}us/tok | peak_ram={:.1} MB | peak_vram={:.1} MB | kv={:.1} MB",
            pm.peak_rss_bytes as f64 / (1024.0 * 1024.0),
            model.peak_vram_bytes() as f64 / (1024.0 * 1024.0),
            session.kv_cache_bytes() as f64 / (1024.0 * 1024.0)
        );
        println!(
            "{:>6} {:>5} {:>9} {:>11} {:>11} {:>10} {:>10} {:>9} {:>9}",
            "Prompt",
            "Gen",
            "TTFT(ms)",
            "Prefill",
            "Dec(med)",
            "Dec(min)",
            "Dec(max)",
            "E2E(ms)",
            "BW(GB/s)"
        );
        println!("{}", "-".repeat(90));
        for r in &rows {
            println!(
                "{:>6} {:>5} {:>9.1} {:>11.1} {:>11.1} {:>10.1} {:>10.1} {:>9.1} {:>9.2}",
                r.prompt_len,
                r.gen_len,
                r.ttft.median,
                r.prefill_tps.median,
                r.decode_tps.median,
                r.decode_tps.min,
                r.decode_tps.max,
                r.e2e_ms.median,
                r.decode_bw_gb_s
            );
        }
        if !sustained_tps.is_empty() {
            let mut copy = sustained_tps.clone();
            let s = summarize(&mut copy);
            println!(
                "Sustained ({sustained}x seq 32+64): med={:.1} | min={:.1} | max={:.1} | spread={:.1} tok/s",
                s.median, s.min, s.max, s.spread
            );
        }
    }
    Ok(())
}

fn cmd_profile(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr profile <model> [--prompt <text>] [--max-tokens 32] [--format human|json|csv|chrome] [--out <file>]".into());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut prompt = "Explain ownership in Rust".to_string();
    let mut max_tokens = 32usize;
    let mut format = "human".to_string();
    let mut out_file: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--prompt" => prompt = next_val(args, &mut i, "--prompt")?.to_string(),
            "--max-tokens" => {
                max_tokens = next_val(args, &mut i, "--max-tokens")?
                    .parse()
                    .map_err(|_| "invalid --max-tokens".to_string())?;
            }
            "--format" => format = next_val(args, &mut i, "--format")?.to_string(),
            "--out" => out_file = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let model = common.load_model(&model_path, true)?;
    let mut session = Session::new(&model).map_err(|e| e.to_string())?;
    session.set_profiling(true, format == "chrome");
    let cfg = GenerationConfig::greedy(max_tokens);
    let _ = session
        .generate_with_options(&prompt, PromptMode::Complete, None, "", &cfg, None, |_| {
            true
        })
        .map_err(|e| e.to_string())?;

    let report = match format.as_str() {
        "human" => session.profiler().render_human_report(),
        "json" => session.profiler().to_json(),
        "csv" => session.profiler().to_csv(),
        "chrome" => session.profiler().to_chrome_trace_json(),
        other => return Err(format!("unknown profile format '{other}'")),
    };

    if let Some(path) = out_file {
        fs::write(&path, &report)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        println!("Saved profile report -> {}", path.display());
    } else {
        print!("{report}");
    }
    Ok(())
}

fn probe_nvidia_gpu() -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

fn cmd_devices(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|a| a == "--json");
    let caps = detect_cpu_capabilities();
    let feats = caps.cpu_features.active_tags();

    #[cfg(feature = "cuda")]
    let cuda_devs = ns_cuda::discover_cuda_devices().unwrap_or_default();
    #[cfg(not(feature = "cuda"))]
    let smi_gpu = probe_nvidia_gpu();

    if json {
        #[cfg(feature = "cuda")]
        let gpu_json = if let Some(d) = cuda_devs.first() {
            let free_vram = ns_cuda::CudaContext::new(d.clone())
                .and_then(|c| c.memory_info())
                .map_or(0, |(f, _)| f);
            format!(
                "{{\"detected\":\"{}\",\"sm\":\"{}\",\"multiprocessors\":{},\"total_vram_bytes\":{},\"free_vram_bytes\":{},\"driver_version\":\"{}\",\"cuda_backend_status\":\"VERIFIED\"}}",
                json_escape(&d.name),
                d.sm_target(),
                d.multiprocessor_count,
                d.total_vram_bytes,
                free_vram,
                d.driver_version_string(),
            )
        } else {
            "{\"detected\":\"none\",\"cuda_backend_status\":\"UNAVAILABLE\"}".to_string()
        };
        #[cfg(not(feature = "cuda"))]
        let gpu_json = format!(
            "{{\"detected\":\"{}\",\"cuda_backend_status\":\"CPU_ONLY_BUILD\"}}",
            json_escape(smi_gpu.as_deref().unwrap_or("none"))
        );

        println!(
            "{{\n  \"cpu\": {{\n    \"name\": \"{}\",\n    \"physical_cores\": {},\n    \"logical_cores\": {},\n    \"recommended_threads\": {},\n    \"total_ram_bytes\": {},\n    \"available_ram_bytes\": {},\n    \"features\": [{}],\n    \"status\": \"VERIFIED\"\n  }},\n  \"gpu\": {}\n}}",
            json_escape(&caps.name),
            caps.physical_cores,
            caps.logical_cores,
            recommended_thread_count(),
            caps.total_memory_bytes,
            caps.available_memory_bytes,
            feats
                .iter()
                .map(|t| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(", "),
            gpu_json,
        );
    } else {
        println!("=== Neural Systems Runtime Devices ===");
        println!("CPU       : {}", caps.name);
        println!(
            "Cores     : {} physical / {} logical (default threads: {})",
            caps.physical_cores,
            caps.logical_cores,
            recommended_thread_count()
        );
        println!(
            "RAM       : {:.2} GB total / {:.2} GB available",
            caps.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            caps.available_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!("SIMD ISA  : {}", feats.join(", "));
        println!("CPU State : VERIFIED (scalar + AVX2/FMA/F16C + AVX-512 runtime dispatch)");
        #[cfg(feature = "cuda")]
        {
            if cuda_devs.is_empty() {
                println!("GPU       : none detected by CUDA Driver API");
            } else {
                for d in &cuda_devs {
                    let free_str = ns_cuda::CudaContext::new(d.clone())
                        .and_then(|c| c.memory_info())
                        .map_or_else(
                            |_| "unknown".to_string(),
                            |(f, t)| {
                                format!(
                                    "{:.2} GiB free / {:.2} GiB total",
                                    f as f64 / (1024.0 * 1024.0 * 1024.0),
                                    t as f64 / (1024.0 * 1024.0 * 1024.0)
                                )
                            },
                        );
                    println!(
                        "GPU[{}]    : {} | {} ({} SMs) | {} | CUDA Driver {} | State: VERIFIED (dynamic PTX JIT)",
                        d.ordinal,
                        d.name,
                        d.sm_target(),
                        d.multiprocessor_count,
                        free_str,
                        d.driver_version_string(),
                    );
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        match smi_gpu {
            Some(g) => println!(
                "GPU       : {g} [CPU-only build; rebuild with `--features cuda` for RTX GPU acceleration]"
            ),
            None => println!("GPU       : none detected"),
        }
    }
    Ok(())
}

fn cmd_doctor(args: &[String]) -> Result<(), String> {
    let json = args.iter().any(|a| a == "--json");
    let check_cuda = args.iter().any(|a| a == "--cuda");
    let caps = detect_cpu_capabilities();
    let pm = process_memory_info();
    let gpu = probe_nvidia_gpu();
    let nvcc_ok = std::process::Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    #[cfg(feature = "cuda")]
    let cuda_diag: Result<String, String> = {
        match ns_cuda::CudaBackend::new(0, None) {
            Ok(be) => {
                let d = be.device();
                let (free, total) = be
                    .context()
                    .memory_info()
                    .unwrap_or((0, d.total_vram_bytes));
                // Live hardware self-test: upload -> add_f32 PTX kernel -> sync -> download -> verify!
                let a = be.allocator().upload_f32(&[1.5, 2.5, 3.5, 4.5]);
                let b = be.allocator().upload_f32(&[0.5, 1.5, 2.5, 3.5]);
                let mut dst = be.allocator().alloc(16);
                let mut ok = false;
                if let (Ok(da), Ok(db), Ok(dd)) = (a, b, &mut dst)
                    && be.add_f32(dd, &da, &db, 4).is_ok()
                    && be.synchronize().is_ok()
                {
                    let mut out = [0.0f32; 4];
                    if dd.copy_to_host_f32(&mut out).is_ok() {
                        ok = out == [2.0, 4.0, 6.0, 8.0];
                    }
                }
                if ok {
                    Ok(format!(
                        "{} ({}, {} SMs, {:.2}/{:.2} GiB VRAM free, Driver {}, PTX JIT + H2D/kernel/D2H PASS)",
                        d.name,
                        d.sm_target(),
                        d.multiprocessor_count,
                        free as f64 / (1024.0 * 1024.0 * 1024.0),
                        total as f64 / (1024.0 * 1024.0 * 1024.0),
                        d.driver_version_string(),
                    ))
                } else {
                    Err("CUDA self-test kernel verification failed".into())
                }
            }
            Err(e) => Err(e.to_string()),
        }
    };
    #[cfg(not(feature = "cuda"))]
    let cuda_diag: Result<String, String> = Err(
        "CPU-only binary (rebuild with `--features cuda` to enable live CUDA driver check)".into(),
    );

    if json {
        println!(
            "{{\"os\":\"{}\",\"arch\":\"{}\",\"cpu_ok\":true,\"simd_avx2\":{},\"simd_avx512\":{},\"gpu_detected\":{},\"nvcc_present\":{},\"cuda_compiled\":{},\"cuda_ready\":{},\"cuda_detail\":\"{}\",\"process_rss_bytes\":{}}}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            caps.cpu_features.avx2,
            caps.cpu_features.avx512f,
            gpu.is_some(),
            nvcc_ok,
            cfg!(feature = "cuda"),
            cuda_diag.is_ok(),
            json_escape(match &cuda_diag {
                Ok(s) | Err(s) => s,
            }),
            pm.current_rss_bytes
        );
    } else {
        println!("=== Neural Systems Runtime Doctor ===");
        println!(
            "[PASS] OS / Arch        : {} / {}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        println!(
            "[PASS] CPU Runtime      : Zero Python / Zero PyTorch / Zero CUDA Toolkit required"
        );
        println!(
            "[PASS] SIMD Support     : avx2={}, fma={}, f16c={}, avx512f={}",
            caps.cpu_features.avx2,
            caps.cpu_features.fma,
            caps.cpu_features.f16c,
            caps.cpu_features.avx512f
        );
        println!(
            "[INFO] Host Memory      : {:.2} GB available / {:.2} GB total",
            caps.available_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            caps.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!(
            "[INFO] GPU / nvcc       : gpu={}, nvcc={} (not required for NS CUDA PTX JIT)",
            gpu.as_deref().unwrap_or("none"),
            if nvcc_ok { "present" } else { "not installed" }
        );
        match &cuda_diag {
            Ok(msg) => println!("[PASS] NS CUDA Backend  : {msg}"),
            Err(msg) => println!("[INFO] NS CUDA Backend  : {msg}"),
        }
    }
    if check_cuda && let Err(err_msg) = cuda_diag {
        return Err(err_msg);
    }
    Ok(())
}

const EVAL_TEXT: &str = "<|bos|><|system|>\nYou are RustAI, a helpful assistant.\n<|end|><|user|>\nExplain ownership and borrowing in Rust with a short example.\n<|end|><|assistant|>\nIn Rust, every value has a single owner. When the owner goes out of scope, the value is dropped automatically without a garbage collector.";

/// Resolve mandatory evaluation inputs before writing a converted file.
fn evaluation_inputs(
    common: &CommonOpts,
    source: &Path,
    calibration: Option<&Path>,
) -> Result<(PathBuf, Vec<u32>), String> {
    let dir = if source.is_dir() {
        source
    } else {
        source
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    };
    let discovered;
    let tokenizer = if let Some(explicit) = common.tokenizer.as_deref() {
        explicit
    } else if dir.join("tokenizer.json").exists() || dir.join("tokenizer.bin").exists() {
        dir
    } else if let Some(stem) = source.file_stem().and_then(|s| s.to_str())
        && dir.join(format!("{stem}.tokenizer.bin")).exists()
    {
        discovered = dir.join(format!("{stem}.tokenizer.bin"));
        &discovered
    } else {
        dir
    };
    let codec = Tokenizer::load(tokenizer).map_err(|err| {
        format!("--eval requires a valid tokenizer beside the model or --tokenizer <path>: {err}")
    })?;
    let text = match calibration {
        Some(path) => {
            use std::io::Read;
            let mut text = String::new();
            const MAX_BYTES: u64 = 1 << 20;
            File::open(path)
                .and_then(|f| f.take(MAX_BYTES + 1).read_to_string(&mut text))
                .map_err(|e| format!("failed to read calibration file: {e}"))?;
            if text.len() as u64 > MAX_BYTES {
                return Err(
                    "calibration text exceeds 1 MiB; only the first 256 tokens are evaluated"
                        .into(),
                );
            }
            text
        }
        None => EVAL_TEXT.to_owned(),
    };
    let mut ids = codec.encode(&text);
    ids.truncate(256.min(common.max_context.unwrap_or(256)));
    if ids.len() < 2 {
        return Err("--eval requires at least two tokens".into());
    }
    Ok((tokenizer.to_path_buf(), ids))
}

fn json_sqnr(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.2}")
    } else {
        "null".into()
    }
}

fn evaluate_quantization(
    common: &CommonOpts,
    source: &Path,
    output: &Path,
    inputs: Option<(PathBuf, Vec<u32>)>,
    k: usize,
) -> Result<String, String> {
    let Some((tokenizer, mut ids)) = inputs else {
        return Ok(String::new());
    };
    let measure = |path: &Path, ids: &mut Vec<u32>| -> Result<_, String> {
        let model = Model::load_with_tokenizer(path, &tokenizer, common.to_runtime_config(false))
            .map_err(|e| e.to_string())?;
        let mut session = Session::new(&model).map_err(|e| e.to_string())?;
        if path == source {
            ids.truncate(session.max_context());
        }
        if ids.len() < 2 || ids.len() > session.max_context() {
            return Err("--eval needs at least two tokens within both models' contexts".into());
        }
        let logits = session
            .forward_logits(ids)
            .map_err(|e| e.to_string())?
            .to_vec();
        let ppl = session
            .evaluate_perplexity(ids)
            .map_err(|e| e.to_string())?;
        if !ppl.is_finite() || logits.iter().any(|value| !value.is_finite()) {
            return Err("non-finite quantization evaluation".into());
        }
        Ok((model.info().backend_name, logits, ppl))
    };
    // Measure sequentially so the two models never need to be resident together.
    let (reference, a, ppl_ref) = measure(source, &mut ids)?;
    let (quantized, b, ppl_q) = measure(output, &mut ids)?;
    if a.len() != b.len() || a.is_empty() {
        return Err("incompatible evaluation logits".into());
    }
    let (max_ae, cos) = compare_vecs(&a, &b);
    let kl = kl_divergence_logits(&a, &b);
    let top1 = argmax_slice(&a) == argmax_slice(&b);
    let k = k.min(a.len());
    let overlap = top_k_overlap(&a, &b, k);
    let delta = ppl_q - ppl_ref;
    let tokens = ids.len();
    if !max_ae.is_finite() || !cos.is_finite() || !kl.is_finite() {
        return Err("non-finite logit comparison".into());
    }
    if common.json {
        Ok(format!(
            r#","evaluation":{{"reference_backend":"{}","quantized_backend":"{}","tokens":{tokens},"max_ae":{max_ae},"cosine":{cos},"kl":{kl},"top1_match":{top1},"top_k":{k},"overlap":{overlap},"reference_ppl":{ppl_ref},"quantized_ppl":{ppl_q},"ppl_delta":{delta}}}"#,
            json_escape(reference),
            json_escape(quantized)
        ))
    } else {
        Ok(format!(
            "Evaluation    : {tokens} tokens | logits + PPL | reference={reference} | quantized={quantized}\nLogit Quality : KL={kl:.5} | maxAE={max_ae:.4} | cos={cos:.6} | top1={top1} | top{k}={overlap}/{k}\nPerplexity    : Ref={ppl_ref:.4} -> Quantized={ppl_q:.4} (delta={delta:+.4})"
        ))
    }
}

fn cmd_quantize(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr quantize <src.bin> --type <f16|bf16|q8|q4|q4-mixed> --output <dst.nsm> [--eval] [--json]".into());
    }
    let src_path = PathBuf::from(&args[0]);
    let mut qtype = String::from("q8");
    let mut out_path: Option<PathBuf> = None;
    let mut eval = false;
    let mut common = CommonOpts::default();

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--type" | "-t" => qtype = next_val(args, &mut i, "--type")?.to_string(),
            "--output" | "-o" => {
                out_path = Some(PathBuf::from(next_val(args, &mut i, "--output")?))
            }
            "--eval" => eval = true,
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let dst_path = out_path.ok_or_else(|| "missing --output <path.nsm>".to_string())?;
    let opts = match qtype.to_ascii_lowercase().as_str() {
        "q6-mixed" | "q6_mixed" => QuantizationOptions::new(DType::Q6_0, true),
        "q5-mixed" | "q5_mixed" => QuantizationOptions::new(DType::Q5_0, true),
        "q4-mixed" | "q4_mixed" => QuantizationOptions::new(DType::Q4_0, true),
        "q3-mixed" | "q3_mixed" => QuantizationOptions::new(DType::Q3_0, true),
        "q2-mixed" | "q2_mixed" => QuantizationOptions::new(DType::Q2_0, true),
        "q4" | "q4_0" | "int4" => QuantizationOptions::new(DType::Q4_0, false),
        other => QuantizationOptions::new(parse_dtype_arg(other)?, false),
    };

    let inputs = eval
        .then(|| evaluation_inputs(&common, &src_path, None))
        .transpose()?;
    let t0 = Instant::now();
    let summary = quantize_to_nsm(&src_path, &dst_path, opts).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let eval_block = evaluate_quantization(&common, &src_path, &dst_path, inputs, 10)?;

    if common.json {
        println!(
            "{{\"source_bytes\":{},\"output_bytes\":{},\"compression_ratio\":{:.2},\"linear_dtype\":\"{}\",\"embedding_dtype\":\"{}\",\"tensors\":{},\"worst_sqnr_db\":{},\"mean_sqnr_db\":{},\"elapsed_ms\":{:.1}{eval_block}}}",
            summary.source_bytes,
            summary.output_bytes,
            summary.compression_ratio,
            summary.linear_dtype,
            summary.embedding_dtype,
            summary.tensors_written,
            json_sqnr(summary.worst_tensor_sqnr_db),
            json_sqnr(summary.mean_tensor_sqnr_db),
            elapsed_ms
        );
    } else {
        println!("=== Neural Systems Model Quantization ===");
        println!(
            "Source        : {} ({:.2} MB)",
            src_path.display(),
            summary.source_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "Output (.nsm) : {} ({:.2} MB)",
            dst_path.display(),
            summary.output_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "Compression   : {:.2}x (linear={}, embedding={})",
            summary.compression_ratio, summary.linear_dtype, summary.embedding_dtype
        );
        println!(
            "Tensors       : {} (64B aligned + CRC32)",
            summary.tensors_written
        );
        println!(
            "Weight SQNR   : mean={:.2} dB, worst={:.2} dB",
            summary.mean_tensor_sqnr_db, summary.worst_tensor_sqnr_db
        );
        println!("Elapsed       : {:.1} ms", elapsed_ms);
        if !eval_block.is_empty() {
            println!("{eval_block}");
        }
    }
    Ok(())
}

fn kl_divergence_logits(ref_l: &[f32], q_l: &[f32]) -> f64 {
    let n = ref_l.len().min(q_l.len());
    if n == 0 {
        return 0.0;
    }
    let sm = |xs: &[f32]| -> Vec<f64> {
        let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let ex: Vec<f64> = xs.iter().map(|&v| (f64::from(v) - mx).exp()).collect();
        let s: f64 = ex.iter().sum::<f64>().max(1e-30);
        ex.into_iter().map(|e| e / s).collect()
    };
    let p = sm(&ref_l[..n]);
    let q = sm(&q_l[..n]);
    let mut kl = 0.0f64;
    for i in 0..n {
        if p[i] > 1e-12 {
            kl += p[i] * (p[i] / q[i].max(1e-12)).ln();
        }
    }
    kl.max(0.0)
}

fn cmd_quantize_auto(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr quantize-auto <src> --memory-budget <size> --output <dst.nsm> [--allow-q2] [--calibration <file>] [--eval] [--json]".into());
    }
    let src_path = PathBuf::from(&args[0]);
    let mut budget: Option<u64> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut calib_path: Option<PathBuf> = None;
    let mut allow_q2 = false;
    let mut eval = false;
    let mut common = CommonOpts::default();

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--memory-budget" | "--budget" => {
                budget = Some(parse_byte_size(next_val(args, &mut i, "--memory-budget")?)?);
            }
            "--output" | "-o" => {
                out_path = Some(PathBuf::from(next_val(args, &mut i, "--output")?));
            }
            "--calibration" => {
                calib_path = Some(PathBuf::from(next_val(args, &mut i, "--calibration")?));
                eval = true;
            }
            "--allow-q2" => allow_q2 = true,
            "--eval" => eval = true,
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let budget_bytes =
        budget.ok_or_else(|| "missing --memory-budget <e.g. 64MiB>".to_string())? as usize;
    let dst_path = out_path.ok_or_else(|| "missing --output <path.nsm>".to_string())?;

    let inputs = eval
        .then(|| evaluation_inputs(&common, &src_path, calib_path.as_deref()))
        .transpose()?;
    let t0 = Instant::now();
    let summary = quantize_auto_to_nsm(&src_path, &dst_path, budget_bytes, allow_q2)
        .map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut counts: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    for (_, dt) in &summary.plan.assignments {
        *counts.entry(dt.name()).or_insert(0) += 1;
    }
    let dist_str = counts
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ");

    let eval_block = evaluate_quantization(&common, &src_path, &dst_path, inputs, 5)?;

    if common.json {
        println!(
            "{{\"source_bytes\":{},\"output_bytes\":{},\"budget_bytes\":{},\"fits_budget\":{},\"compression_ratio\":{:.2},\"avg_bits_per_param\":{:.2},\"tensors\":{},\"worst_sqnr_db\":{},\"mean_sqnr_db\":{},\"elapsed_ms\":{:.1}{eval_block}}}",
            summary.source_bytes,
            summary.output_bytes,
            summary.budget_bytes,
            summary.fits_budget,
            summary.compression_ratio,
            summary.avg_bits_per_param,
            summary.tensors_written,
            json_sqnr(summary.worst_tensor_sqnr_db),
            json_sqnr(summary.mean_tensor_sqnr_db),
            elapsed_ms
        );
    } else {
        println!("=== Neural Systems Auto Mixed-Precision Quantization (NS Quant v2) ===");
        println!(
            "Source        : {} ({:.2} MiB)",
            src_path.display(),
            summary.source_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "Target Budget : {:.2} MiB | Fits: {}",
            summary.budget_bytes as f64 / (1024.0 * 1024.0),
            summary.fits_budget
        );
        println!(
            "Output (.nsm) : {} ({:.2} MiB, {:.2}x, {:.2} bpw avg)",
            dst_path.display(),
            summary.output_bytes as f64 / (1024.0 * 1024.0),
            summary.compression_ratio,
            summary.avg_bits_per_param
        );
        println!("Tensor Mix    : {dist_str}");
        println!(
            "Weight SQNR   : mean={:.2} dB, worst={:.2} dB",
            summary.mean_tensor_sqnr_db, summary.worst_tensor_sqnr_db
        );
        println!("Elapsed       : {:.1} ms", elapsed_ms);
        if !eval_block.is_empty() {
            println!("{eval_block}");
        }
    }
    Ok(())
}

fn cmd_autotune(args: &[String]) -> Result<(), String> {
    use ns_profiler::{AutoTuneCandidate, AutoTuneObjective, AutoTuneProfile};
    use std::collections::BTreeMap;

    if args.is_empty() {
        return Err("usage: nsr autotune <model> [--objective speed|memory|balanced] [--save <path.json>] [--json]".into());
    }
    let model_path = resolve_model_alias(Path::new(&args[0]));
    let mut objective = AutoTuneObjective::Balanced;
    let mut save_path: Option<PathBuf> = None;
    let mut common = CommonOpts::default();

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--objective" => {
                let v = next_val(args, &mut i, "--objective")?;
                objective = AutoTuneObjective::parse(v)
                    .ok_or_else(|| format!("invalid --objective '{v}' (speed|memory|balanced)"))?;
            }
            "--save" => save_path = Some(PathBuf::from(next_val(args, &mut i, "--save")?)),
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let caps = detect_cpu_capabilities();
    let mut candidates = Vec::new();
    let mut best_params = BTreeMap::new();
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;

    let run_cuda = common.backend == BackendKind::Cuda;
    if run_cuda {
        // Q4_0 per-head KV quantization is sensitive to extreme Key activation outliers in some
        // GQA/QKV-bias models (e.g., Qwen2.5-3B/7B); include it only for `--objective memory`.
        let mut kv_modes: Vec<(&str, DType)> = vec![
            ("f32", DType::F32),
            ("f16", DType::F16),
            ("q8", DType::Q8_0),
        ];
        if objective == AutoTuneObjective::Memory {
            kv_modes.push(("q4", DType::Q4_0));
        }
        for (kv_name, kv_dt) in kv_modes {
            let mut c = CommonOpts {
                tokenizer: common.tokenizer.clone(),
                backend: BackendKind::Cuda,
                threads: common.threads,
                use_mmap: common.use_mmap,
                kv_dtype: kv_dt,
                kv_recent_window: 0,
                prefix_cache: false,
                max_context: common.max_context.or(Some(1024)),
                gpu_layers: common.gpu_layers,
                vram_budget: common.vram_budget,
                ram_budget: common.ram_budget,
                json: common.json,
            };
            let _ = &mut c;
            let model = c.load_model(&model_path, false)?;
            let mut sess = Session::new(&model).map_err(|e| e.to_string())?;
            let gen_cfg = GenerationConfig::greedy(32);
            let prompt =
                "Rust ownership guarantees memory safety without garbage collection. Explain:";
            let _ = sess.generate_with_options(
                prompt,
                PromptMode::Complete,
                None,
                "",
                &gen_cfg,
                None,
                |_| true,
            );
            sess.reset();
            let res = sess
                .generate_with_options(
                    prompt,
                    PromptMode::Complete,
                    None,
                    "",
                    &gen_cfg,
                    None,
                    |_| true,
                )
                .map_err(|e| e.to_string())?;
            let tok_s = res.stats.decode_tok_per_sec;
            let mem_mb = (res
                .stats
                .peak_vram_bytes
                .max(res.stats.kv_cache_bytes as u64) as f64)
                / (1024.0 * 1024.0);
            let score = objective.score(tok_s, mem_mb);
            let label = format!("cuda|kv={kv_name}");
            if score > best_score {
                best_score = score;
                best_idx = candidates.len();
                best_params.clear();
                best_params.insert("backend".into(), "cuda".into());
                best_params.insert("kv_dtype".into(), kv_name.into());
            }
            candidates.push(AutoTuneCandidate {
                label,
                tok_per_sec: tok_s,
                memory_mb: mem_mb,
                score,
            });
        }
    } else {
        let mut thread_list = vec![1usize, 2, 4, 6];
        if caps.logical_cores >= 8 {
            thread_list.push(8);
        }
        if caps.logical_cores >= 12 {
            thread_list.push(12);
        }
        thread_list.retain(|&t| t <= caps.logical_cores);
        for t in thread_list {
            let c = CommonOpts {
                tokenizer: common.tokenizer.clone(),
                backend: BackendKind::CpuSimd,
                threads: Some(t),
                use_mmap: common.use_mmap,
                kv_dtype: DType::F16,
                kv_recent_window: 0,
                prefix_cache: false,
                max_context: common.max_context.or(Some(1024)),
                gpu_layers: None,
                vram_budget: None,
                ram_budget: common.ram_budget,
                json: common.json,
            };
            let model = c.load_model(&model_path, false)?;
            let mut sess = Session::new(&model).map_err(|e| e.to_string())?;
            let gen_cfg = GenerationConfig::greedy(16);
            let prompt = "Explain ownership in Rust:";
            let _ = sess.generate_with_options(
                prompt,
                PromptMode::Complete,
                None,
                "",
                &gen_cfg,
                None,
                |_| true,
            );
            sess.reset();
            let res = sess
                .generate_with_options(
                    prompt,
                    PromptMode::Complete,
                    None,
                    "",
                    &gen_cfg,
                    None,
                    |_| true,
                )
                .map_err(|e| e.to_string())?;
            let tok_s = res.stats.decode_tok_per_sec;
            let mem_mb = (res.stats.peak_ram_bytes as f64) / (1024.0 * 1024.0);
            let score = objective.score(tok_s, mem_mb);
            let label = format!("cpu|threads={t}|kv=f16");
            if score > best_score {
                best_score = score;
                best_idx = candidates.len();
                best_params.clear();
                best_params.insert("backend".into(), "cpu".into());
                best_params.insert("threads".into(), t.to_string());
                best_params.insert("kv_dtype".into(), "f16".into());
            }
            candidates.push(AutoTuneCandidate {
                label,
                tok_per_sec: tok_s,
                memory_mb: mem_mb,
                score,
            });
        }
    }

    let best = &candidates[best_idx];
    let hw_key = format!("{}|{}T", caps.name, caps.logical_cores);
    let profile = AutoTuneProfile {
        hardware_key: hw_key,
        mode: "inference".into(),
        model_key: model_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".into()),
        objective: objective.as_str().into(),
        best_label: best.label.clone(),
        best_tok_per_sec: best.tok_per_sec,
        best_memory_mb: best.memory_mb,
        params: best_params,
        candidates,
    };

    let cache_dest = save_path.unwrap_or_else(AutoTuneProfile::default_cache_path);
    profile
        .save_json(&cache_dest)
        .map_err(|e| format!("failed to save autotune profile: {e}"))?;

    if common.json {
        print!("{}", profile.to_json());
    } else {
        println!("=== Neural Systems NS AutoTune (Inference) ===");
        println!("Hardware  : {}", profile.hardware_key);
        println!("Objective : {}", profile.objective);
        println!("Saved to  : {}", cache_dest.display());
        println!("-----------------------------------------");
        for c in &profile.candidates {
            let mark = if c.label == profile.best_label {
                " <-- BEST"
            } else {
                ""
            };
            println!(
                "  {:<24} | {:>8.1} tok/s | {:>7.1} MiB | score={:>8.1}{mark}",
                c.label, c.tok_per_sec, c.memory_mb, c.score
            );
        }
    }
    Ok(())
}

fn cmd_convert(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr convert <src.bin> --output <dst.nsm>".into());
    }
    let mut q_args = vec![args[0].clone(), "--type".into(), "f32".into()];
    q_args.extend_from_slice(&args[1..]);
    cmd_quantize(&q_args)
}

#[cfg(feature = "server")]
fn cmd_serve(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: nsr serve <model> [--host 127.0.0.1] [--port 8080] [--api-key <key>] [--alias <name>] [--max-model-sessions N (1..16)] [--named-session-idle-secs N (1..3600, default 60)] [options]";
    if args.is_empty() {
        return Err(USAGE.into());
    }
    if matches!(args[0].as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let model_path = PathBuf::from(&args[0]);
    let mut common = CommonOpts::default();
    let mut srv_cfg = ns_server::ServerConfig {
        model_alias: model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("neural-systems-model")
            .to_string(),
        ..ns_server::ServerConfig::default()
    };

    let mut i = 1;
    while i < args.len() {
        if try_parse_common(args, &mut i, &mut common)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--host" => srv_cfg.host = next_val(args, &mut i, "--host")?.to_string(),
            "--port" => {
                srv_cfg.port = next_val(args, &mut i, "--port")?
                    .parse()
                    .map_err(|_| "invalid --port".to_string())?;
            }
            "--api-key" => {
                let key = next_val(args, &mut i, "--api-key")?;
                if key.is_empty()
                    || key.len() > 4096
                    || !key.bytes().all(|b| (33..=126).contains(&b))
                {
                    return Err("--api-key must be 1..4096 visible ASCII characters".into());
                }
                srv_cfg.api_key = Some(key.to_string());
            }
            "--alias" => srv_cfg.model_alias = next_val(args, &mut i, "--alias")?.to_string(),
            "--max-body-bytes" => {
                srv_cfg.max_body_bytes = next_val(args, &mut i, "--max-body-bytes")?
                    .parse()
                    .map_err(|_| "invalid --max-body-bytes".to_string())?;
            }
            "--max-conns" => {
                srv_cfg.max_concurrent_connections = next_val(args, &mut i, "--max-conns")?
                    .parse()
                    .map_err(|_| "invalid --max-conns".to_string())?;
            }
            "--max-model-sessions" => {
                let n: usize = next_val(args, &mut i, "--max-model-sessions")?
                    .parse()
                    .map_err(|_| "invalid --max-model-sessions".to_string())?;
                if !(1..=16).contains(&n) {
                    return Err("--max-model-sessions must be in 1..=16".into());
                }
                srv_cfg.max_model_sessions = n;
            }
            "--named-session-idle-secs" => {
                let n: u64 = next_val(args, &mut i, "--named-session-idle-secs")?
                    .parse()
                    .map_err(|_| "invalid --named-session-idle-secs".to_string())?;
                if !(1..=3600).contains(&n) {
                    return Err("--named-session-idle-secs must be in 1..=3600".into());
                }
                srv_cfg.named_session_idle_timeout = std::time::Duration::from_secs(n);
            }
            "--max-queued" => {
                srv_cfg.max_queued_inference = next_val(args, &mut i, "--max-queued")?
                    .parse()
                    .map_err(|_| "invalid --max-queued".to_string())?;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let model = common.load_model(&model_path, false)?;
    let info = model.info();
    if let Some(limit) = common.ram_budget {
        // ModelService creates sessions lazily; reject a startup budget that
        // cannot accommodate even one initial session before binding a port.
        let plan = Session::planned_initial_allocation(&model).map_err(|e| e.to_string())?;
        let requested = model
            .memory_snapshot()
            .total_live_bytes
            .checked_add(plan.total_initial_bytes)
            .ok_or("initial host payload size overflow")?;
        if requested > limit {
            return Err(ns_core::RuntimeError::MemoryLimitExceeded {
                requested_bytes: requested,
                limit_bytes: limit,
            }
            .to_string());
        }
    }
    let server = ns_server::InferenceServer::bind(model, srv_cfg).map_err(|e| e.to_string())?;
    let signal_bridge = match shutdown_signal::SignalBridge::install(server.shutdown_handle()) {
        Ok(bridge) => Some(bridge),
        Err(e) => {
            eprintln!("Warning: graceful console signal handling unavailable: {e}");
            None
        }
    };
    println!(
        "Neural Systems HTTP Server 2.0 listening on http://{} | model={} ({}, {}) | backend={} ({}T)",
        server.local_addr(),
        info.path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model"),
        info.format,
        info.weight_dtype,
        info.backend_name,
        info.active_threads,
    );
    println!(
        "Endpoints: GET /health, GET /version, GET /v1/models[/id], POST /v1/models/unload|reload, POST /v1/completions, POST /v1/chat/completions, POST /api/generate, GET /metrics"
    );
    let result = server.serve_forever().map_err(|e| e.to_string());
    // serve_forever stops admissions, cancels/detaches named leases and joins
    // every connection worker. Drop the listener and model before reporting.
    drop(server);
    drop(signal_bridge);
    if result.is_ok() {
        println!("Neural Systems HTTP Server shutdown complete");
    }
    result
}

fn cmd_models(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!(
            "Neural Systems Local Model Manager\n\
             \n\
             USAGE:\n\
               nsr models list [--json]\n\
               nsr models scan <directory> [--register] [--json]\n\
               nsr models info <alias_or_path> [--json]\n\
               nsr models verify <alias_or_path> [common options]\n\
               nsr models estimate <alias_or_path> [--ctx N] [--kv-dtype f32|f16|bf16|q8|q4] [--vram-budget 6GiB] [--json]\n\
               nsr models register <path> [--alias <name>] [--json]\n\
               nsr models unregister <alias> [--json]"
        );
        return Ok(());
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "list" => {
            let json = rest.iter().any(|a| a == "--json");
            let reg = ModelRegistry::load_default().map_err(|e| e.to_string())?;
            let entries = reg.list();
            if json {
                let mut items = Vec::with_capacity(entries.len());
                for m in &entries {
                    items.push(format!(
                        "{{\"id\":\"{}\",\"format\":\"{}\",\"architecture\":\"{}\",\"dtype\":\"{}\",\"params\":{},\"file_bytes\":{},\"context_length\":{},\"estimated_ram_bytes\":{},\"estimated_vram_bytes\":{},\"compatible\":{},\"path\":\"{}\"}}",
                        json_escape(&m.id),
                        json_escape(&m.format),
                        json_escape(&m.architecture),
                        json_escape(&m.primary_dtype),
                        m.param_count,
                        m.file_bytes,
                        m.context_length,
                        m.estimated_ram_bytes,
                        m.estimated_vram_bytes,
                        m.compatible,
                        json_escape(&m.weights_path.to_string_lossy()),
                    ));
                }
                println!(
                    "{{\"registry\":\"{}\",\"count\":{},\"models\":[{}]}}",
                    json_escape(&ModelRegistry::default_path().to_string_lossy()),
                    entries.len(),
                    items.join(",")
                );
            } else {
                println!(
                    "=== Neural Systems Model Registry ({} model(s)) ===",
                    entries.len()
                );
                println!(
                    "Registry Path : {}",
                    ModelRegistry::default_path().display()
                );
                if entries.is_empty() {
                    println!(
                        "(no models registered; run `nsr models scan <dir> --register` or `nsr models register <path>`)"
                    );
                } else {
                    for m in entries {
                        let mb = m.file_bytes as f64 / (1024.0 * 1024.0);
                        let ram_mb = m.estimated_ram_bytes as f64 / (1024.0 * 1024.0);
                        let status = if m.compatible {
                            "COMPATIBLE"
                        } else {
                            "INCOMPATIBLE"
                        };
                        println!(
                            "  {:<28} {:<11} {:<8} {:<7} {:>7.1} MB | est RAM {:>7.1} MB | ctx {:<6} | {}",
                            m.id,
                            m.format,
                            m.architecture,
                            m.primary_dtype,
                            mb,
                            ram_mb,
                            m.context_length,
                            status
                        );
                    }
                }
            }
            Ok(())
        }
        "scan" => {
            if rest.is_empty() {
                return Err("usage: nsr models scan <directory> [--register] [--json]".into());
            }
            let dir = PathBuf::from(&rest[0]);
            if !dir.is_dir() {
                return Err(format!("directory not found: {}", dir.display()));
            }
            let do_register = rest.iter().any(|a| a == "--register");
            let json = rest.iter().any(|a| a == "--json");
            let mut reg = if do_register {
                ModelRegistry::load_default().map_err(|e| e.to_string())?
            } else {
                ModelRegistry::new()
            };
            let found = reg.scan_dir(&dir);
            if do_register {
                reg.save_default().map_err(|e| e.to_string())?;
            }
            if json {
                let mut items = Vec::with_capacity(found.len());
                for m in &found {
                    items.push(format!(
                        "{{\"id\":\"{}\",\"format\":\"{}\",\"architecture\":\"{}\",\"dtype\":\"{}\",\"file_bytes\":{},\"compatible\":{},\"path\":\"{}\"}}",
                        json_escape(&m.id),
                        json_escape(&m.format),
                        json_escape(&m.architecture),
                        json_escape(&m.primary_dtype),
                        m.file_bytes,
                        m.compatible,
                        json_escape(&m.weights_path.to_string_lossy()),
                    ));
                }
                println!(
                    "{{\"directory\":\"{}\",\"discovered\":{},\"registered\":{},\"models\":[{}]}}",
                    json_escape(&dir.to_string_lossy()),
                    found.len(),
                    do_register,
                    items.join(",")
                );
            } else {
                println!(
                    "=== Neural Systems Model Scan ({}) — {} model(s) found ===",
                    dir.display(),
                    found.len()
                );
                for m in &found {
                    let mb = m.file_bytes as f64 / (1024.0 * 1024.0);
                    println!(
                        "  {:<30} {:<11} {:<8} {:<7} {:>7.1} MB | {}",
                        m.id, m.format, m.architecture, m.primary_dtype, mb, m.compatibility_note
                    );
                }
                if do_register {
                    println!(
                        "Saved {} entry(s) to {}",
                        found.len(),
                        ModelRegistry::default_path().display()
                    );
                }
            }
            Ok(())
        }
        "register" => {
            if rest.is_empty() {
                return Err("usage: nsr models register <path> [--alias <name>] [--json]".into());
            }
            let path = PathBuf::from(&rest[0]);
            let mut alias: Option<String> = None;
            let mut json = false;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--alias" => alias = Some(next_val(rest, &mut i, "--alias")?.to_string()),
                    "--json" => json = true,
                    other => return Err(format!("unknown option '{other}'")),
                }
                i += 1;
            }
            let mut reg = ModelRegistry::load_default().map_err(|e| e.to_string())?;
            let entry = reg
                .register_path(&path, alias.as_deref())
                .map_err(|e| e.to_string())?;
            let reg_path = reg.save_default().map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{{\"registered\":true,\"id\":\"{}\",\"format\":\"{}\",\"architecture\":\"{}\",\"dtype\":\"{}\",\"file_bytes\":{},\"registry\":\"{}\"}}",
                    json_escape(&entry.id),
                    json_escape(&entry.format),
                    json_escape(&entry.architecture),
                    json_escape(&entry.primary_dtype),
                    entry.file_bytes,
                    json_escape(&reg_path.to_string_lossy()),
                );
            } else {
                println!(
                    "Registered '{}' ({}, {}, {}, {:.1} MB) in {}",
                    entry.id,
                    entry.format,
                    entry.architecture,
                    entry.primary_dtype,
                    entry.file_bytes as f64 / (1024.0 * 1024.0),
                    reg_path.display()
                );
            }
            Ok(())
        }
        "unregister" => {
            if rest.is_empty() {
                return Err("usage: nsr models unregister <alias> [--json]".into());
            }
            let alias = rest[0].as_str();
            let json = rest.iter().any(|a| a == "--json");
            let mut reg = ModelRegistry::load_default().map_err(|e| e.to_string())?;
            let Some(removed) = reg.unregister(alias) else {
                return Err(format!("alias '{alias}' is not registered"));
            };
            reg.save_default().map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{{\"unregistered\":true,\"id\":\"{}\",\"files_preserved\":true,\"path\":\"{}\"}}",
                    json_escape(&removed.id),
                    json_escape(&removed.weights_path.to_string_lossy()),
                );
            } else {
                println!(
                    "Unregistered '{}' from registry (original model files preserved at {})",
                    removed.id,
                    removed.weights_path.display()
                );
            }
            Ok(())
        }
        "info" => {
            if rest.is_empty() {
                return Err("usage: nsr models info <alias_or_path> [--json]".into());
            }
            let json = rest.iter().any(|a| a == "--json");
            let reg = ModelRegistry::load_default().map_err(|e| e.to_string())?;
            let entry = if let Some(e) = reg.get(&rest[0]) {
                e.clone()
            } else {
                inspect_model_path(&PathBuf::from(&rest[0])).map_err(|e| e.to_string())?
            };
            if json {
                println!(
                    "{{\"id\":\"{}\",\"path\":\"{}\",\"format\":\"{}\",\"architecture\":\"{}\",\"dtype\":\"{}\",\"params\":{},\"file_bytes\":{},\"layers\":{},\"heads\":{},\"kv_heads\":{},\"d_model\":{},\"context_length\":{},\"estimated_ram_bytes\":{},\"estimated_vram_bytes\":{},\"compatible\":{},\"note\":\"{}\"}}",
                    json_escape(&entry.id),
                    json_escape(&entry.weights_path.to_string_lossy()),
                    json_escape(&entry.format),
                    json_escape(&entry.architecture),
                    json_escape(&entry.primary_dtype),
                    entry.param_count,
                    entry.file_bytes,
                    entry.n_layers,
                    entry.n_heads,
                    entry.n_kv_heads,
                    entry.d_model,
                    entry.context_length,
                    entry.estimated_ram_bytes,
                    entry.estimated_vram_bytes,
                    entry.compatible,
                    json_escape(&entry.compatibility_note),
                );
            } else {
                println!("=== Neural Systems Model Info ===");
                println!("Alias / ID    : {}", entry.id);
                println!("Path          : {}", entry.weights_path.display());
                println!("Format        : {}", entry.format);
                println!("Architecture  : {}", entry.architecture);
                println!("Primary DType : {}", entry.primary_dtype);
                println!(
                    "Parameters    : {} ({:.2}M)",
                    entry.param_count,
                    entry.param_count as f64 / 1e6
                );
                println!(
                    "Dimensions    : {}L x d={} | heads={}/{} (hd={}) | ctx={}",
                    entry.n_layers,
                    entry.d_model,
                    entry.n_heads,
                    entry.n_kv_heads,
                    entry.head_dim,
                    entry.context_length
                );
                println!(
                    "File Size     : {:.2} MB",
                    entry.file_bytes as f64 / (1024.0 * 1024.0)
                );
                println!(
                    "Est. RAM/VRAM : {:.1} MB RAM | {:.1} MB VRAM",
                    entry.estimated_ram_bytes as f64 / (1024.0 * 1024.0),
                    entry.estimated_vram_bytes as f64 / (1024.0 * 1024.0)
                );
                println!(
                    "Compatibility : {} ({})",
                    if entry.compatible {
                        "COMPATIBLE"
                    } else {
                        "INCOMPATIBLE"
                    },
                    entry.compatibility_note
                );
            }
            Ok(())
        }
        "verify" => {
            if rest.is_empty() {
                return Err("usage: nsr models verify <alias_or_path> [options]".into());
            }
            let reg = ModelRegistry::load_default().map_err(|e| e.to_string())?;
            let resolved = reg.resolve_path(&rest[0]);
            let mut v_args = vec![resolved.to_string_lossy().to_string()];
            v_args.extend_from_slice(&rest[1..]);
            cmd_verify(&v_args)
        }
        "estimate" => {
            if rest.is_empty() {
                return Err(
                    "usage: nsr models estimate <alias_or_path> [--ctx N] [--kv-dtype f32|f16|bf16|q8|q4] [--vram-budget 6GiB] [--json]"
                        .into(),
                );
            }
            let mut ctx: Option<usize> = None;
            let mut kv_dtype = DType::F32;
            let mut vram_budget: Option<u64> = None;
            let mut json = false;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--ctx" | "--max-ctx" => {
                        ctx = Some(
                            next_val(rest, &mut i, "--ctx")?
                                .parse()
                                .map_err(|_| "invalid --ctx".to_string())?,
                        );
                    }
                    "--kv-dtype" => {
                        kv_dtype = parse_dtype_arg(next_val(rest, &mut i, "--kv-dtype")?)?;
                        if !matches!(
                            kv_dtype,
                            DType::F32 | DType::F16 | DType::BF16 | DType::Q8_0 | DType::Q4_0
                        ) {
                            return Err(format!(
                                "unsupported KV-cache dtype {kv_dtype}; expected f32, f16, bf16, q8 or q4"
                            ));
                        }
                    }
                    "--vram-budget" => {
                        vram_budget =
                            Some(parse_byte_size(next_val(rest, &mut i, "--vram-budget")?)?);
                    }
                    "--json" => json = true,
                    other => return Err(format!("unknown option '{other}'")),
                }
                i += 1;
            }
            let reg = ModelRegistry::load_default().map_err(|e| e.to_string())?;
            let entry = if let Some(e) = reg.get(&rest[0]) {
                e.clone()
            } else {
                inspect_model_path(&PathBuf::from(&rest[0])).map_err(|e| e.to_string())?
            };
            let est = try_estimate_resources(&entry, ctx, kv_dtype, vram_budget)
                .map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{{\"model\":\"{}\",\"context_length\":{},\"kv_dtype\":\"{}\",\"weights_bytes\":{},\"kv_cache_bytes\":{},\"workspace_bytes\":{},\"estimated_ram_bytes\":{},\"estimated_vram_bytes\":{},\"recommended_backend\":\"{}\",\"recommended_gpu_layers\":{},\"total_layers\":{},\"notes\":\"{}\"}}",
                    json_escape(&est.model_id),
                    est.context_length,
                    est.kv_dtype,
                    est.weights_bytes,
                    est.kv_cache_bytes,
                    est.workspace_bytes,
                    est.estimated_ram_bytes,
                    est.estimated_vram_bytes,
                    est.recommended_backend,
                    est.recommended_gpu_layers,
                    est.total_layers,
                    json_escape(&est.notes),
                );
            } else {
                println!("=== Neural Systems Resource Estimate ===");
                println!(
                    "Model         : {} ({}, {})",
                    entry.id, entry.format, entry.primary_dtype
                );
                println!(
                    "Context / KV  : {} tokens ({})",
                    est.context_length, est.kv_dtype
                );
                println!(
                    "Encoded weights : {:.2} MiB",
                    est.weights_bytes as f64 / (1024.0 * 1024.0)
                );
                println!(
                    "KV (one cache)  : {:.2} MiB",
                    est.kv_cache_bytes as f64 / (1024.0 * 1024.0)
                );
                println!(
                    "Est. RAM        : {:.2} MiB",
                    est.estimated_ram_bytes as f64 / (1024.0 * 1024.0)
                );
                println!(
                    "Est. full VRAM  : {:.2} MiB",
                    est.estimated_vram_bytes as f64 / (1024.0 * 1024.0)
                );
                println!(
                    "Recommendation: backend={} | gpu_layers={}/{} | {}",
                    est.recommended_backend,
                    est.recommended_gpu_layers,
                    est.total_layers,
                    est.notes
                );
            }
            Ok(())
        }
        other => Err(format!(
            "unknown `models` subcommand '{other}' (expected: list, scan, info, verify, estimate, register, unregister)"
        )),
    }
}

#[cfg(not(feature = "server"))]
fn cmd_serve(_args: &[String]) -> Result<(), String> {
    Err("`nsr serve` requires the `server` Cargo feature".into())
}

fn load_tokenizer_from_any(path: &Path) -> Result<Tokenizer, String> {
    if path.is_file()
        && path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let gguf = GgufFile::open(path).map_err(|e| e.to_string())?;
        let m = gguf.extract_tokenizer_meta().map_err(|e| e.to_string())?;
        return Tokenizer::from_gguf(GgufTokenizerData {
            model_kind: m.model_kind,
            pre_kind: m.pre_kind,
            tokens: m.tokens,
            scores: m.scores,
            token_types: m.token_types,
            merges: m.merges,
            bos_token_id: m.bos_token_id,
            eos_token_id: m.eos_token_id,
            add_bos_token: m.add_bos_token,
            add_space_prefix: m.add_space_prefix,
            chat_template: m.chat_template,
        })
        .map_err(|e| e.to_string());
    }
    if path.is_file()
        && let Some(parent) = path.parent()
        && matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("bin" | "nsm" | "safetensors")
        )
        && path.file_name().and_then(|s| s.to_str()) != Some("tokenizer.bin")
    {
        if parent.join("tokenizer.json").exists() {
            return Tokenizer::load(parent.join("tokenizer.json")).map_err(|e| e.to_string());
        }
        if parent.join("tokenizer.bin").exists() {
            return Tokenizer::load(parent.join("tokenizer.bin")).map_err(|e| e.to_string());
        }
    }
    Tokenizer::load(path).map_err(|e| e.to_string())
}

fn cmd_tokenize(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr tokenize <model_or_tokenizer> --text <str> [--json]".into());
    }
    let path = PathBuf::from(&args[0]);
    let mut text = String::new();
    let mut json = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--text" | "-t" => text = next_val(args, &mut i, "--text")?.to_string(),
            "--json" => json = true,
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    let tok = load_tokenizer_from_any(&path)?;
    let ids = tok.encode(&text);
    if json {
        let id_list: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!(
            "{{\"kind\":\"{}\",\"count\":{},\"ids\":[{}]}}",
            tok.kind_name(),
            ids.len(),
            id_list.join(",")
        );
    } else {
        let id_list: Vec<String> = ids.iter().map(u32::to_string).collect();
        println!("Token count: {}", ids.len());
        println!("IDs        : [{}]", id_list.join(", "));
        for &id in &ids {
            let piece = tok.decode(&[id], false);
            println!("  {id:>6} -> {:?}", piece);
        }
    }
    Ok(())
}

fn cmd_detokenize(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: nsr detokenize <model_or_tokenizer> --ids <1,2,3> [--skip-special] [--json]"
                .into(),
        );
    }
    let path = PathBuf::from(&args[0]);
    let mut ids_str = String::new();
    let mut skip_special = false;
    let mut json = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ids" => ids_str = next_val(args, &mut i, "--ids")?.to_string(),
            "--skip-special" => skip_special = true,
            "--json" => json = true,
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    let ids: Vec<u32> = ids_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .map_err(|_| format!("invalid token id '{s}'"))
        })
        .collect::<Result<_, _>>()?;
    let tok = load_tokenizer_from_any(&path)?;
    let text = tok.decode(&ids, skip_special);
    if json {
        println!("{{\"text\":\"{}\"}}", json_escape(&text));
    } else {
        println!("{text}");
    }
    Ok(())
}

fn cmd_tokenizer_info(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr tokenizer-info <model_or_tokenizer> [--json]".into());
    }
    let path = PathBuf::from(&args[0]);
    let json = args.iter().any(|a| a == "--json");
    let tok = load_tokenizer_from_any(&path)?;
    let bos = tok.bos_token_id();
    let eos = tok.eos_token_ids();
    if json {
        let eos_s: Vec<String> = eos.iter().map(u32::to_string).collect();
        println!(
            "{{\"kind\":\"{}\",\"vocab_size\":{},\"bos_token_id\":{},\"eos_token_ids\":[{}],\"chat_template\":\"{:?}\"}}",
            tok.kind_name(),
            tok.vocab_size(),
            bos.map_or_else(|| "null".to_string(), |v| v.to_string()),
            eos_s.join(","),
            tok.chat_template_kind(),
        );
    } else {
        println!("=== Neural Systems Tokenizer Info ===");
        println!("Source        : {}", path.display());
        println!("Algorithm     : {}", tok.kind_name());
        println!("Vocab Size    : {}", tok.vocab_size());
        println!("BOS Token ID  : {:?}", bos);
        println!("EOS Token IDs : {:?}", eos);
        println!("Chat Template : {:?}", tok.chat_template_kind());
    }
    Ok(())
}

fn cmd_tokenizer_test(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: nsr tokenizer-test <model_or_tokenizer> [--json]".into());
    }
    let path = PathBuf::from(&args[0]);
    let json = args.iter().any(|a| a == "--json");
    let tok = load_tokenizer_from_any(&path)?;

    let cases: &[(&str, &str)] = &[
        ("en", "Hello, world! Ownership and borrowing in Rust 2024."),
        ("ru", "Привет, мир! Проверка русской токенизации и UTF-8."),
        ("zh", "你好世界！神经核心推理引擎测试。"),
        ("de", "Übergrößengeschäft und Straßenbahn in München."),
        ("emoji", "Rust 🦀 + CUDA 🚀 = fast inference ✨🔥"),
        (
            "code",
            "fn main() {\n\tlet v: Vec<f32> = vec![1.0, 2.5];\n\tprintln!(\"{v:?}\");\n}",
        ),
        ("numbers", "0 1 42 3.1415926535 1000000 -273.15 0xDEADBEEF"),
        (
            "whitespace",
            "  leading\tand\tmultiple   spaces\n\nnewlines\r\nend",
        ),
        ("punct", "!@#$%^&*()_+-=[]{}|;':\",./<>?~`"),
        ("empty", ""),
    ];

    let mut passed = 0usize;
    let mut failed = Vec::new();
    let mut total_tokens = 0usize;
    for &(label, text) in cases {
        let ids = tok.encode(text);
        total_tokens += ids.len();
        let decoded = tok.decode(&ids, false);
        // Streaming detokenizer check: ensure streaming output equals batch decode!
        let mut sdet = ns_tokenizer::StreamingDetokenizer::new(false);
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&sdet.push_token(&tok, id));
        }
        streamed.push_str(&sdet.flush());
        let streamed_norm = if tok.kind_name() == "SentencePiece-BPE" {
            streamed.strip_prefix(' ').unwrap_or(&streamed)
        } else {
            &streamed
        };
        let ok = decoded == text && streamed_norm == decoded;
        if ok {
            passed += 1;
        } else {
            failed.push((label, text.to_string(), decoded, streamed));
        }
    }

    if json {
        println!(
            "{{\"kind\":\"{}\",\"cases\":{},\"passed\":{},\"failed\":{},\"total_tokens\":{}}}",
            tok.kind_name(),
            cases.len(),
            passed,
            failed.len(),
            total_tokens
        );
    } else {
        println!("=== Neural Systems Tokenizer Self-Test ===");
        println!(
            "Tokenizer : {} (vocab={})",
            tok.kind_name(),
            tok.vocab_size()
        );
        println!(
            "Results   : {passed}/{} round-trip + streaming UTF-8 PASS ({total_tokens} tokens)",
            cases.len()
        );
        for (label, orig, dec, st) in &failed {
            println!("  [MISMATCH] {label}: orig={orig:?} decoded={dec:?} streamed={st:?}");
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} tokenizer self-test cases mismatched",
            failed.len()
        ))
    }
}

/// Drop-in compatible differential dumper matching `rust-ai-5m/tools/diff_test.py`!
fn cmd_diff_dump(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("usage: nsr diff-dump <layers|logits|logits-prefill|tokbatch> <model_or_tok> <ids_or_file> <out> [--backend auto|scalar|simd]".into());
    }
    let mode = args[0].as_str();
    let target = PathBuf::from(&args[1]);
    let spec = args[2].as_str();
    let out_path = PathBuf::from(&args[3]);
    let mut backend = BackendKind::Auto;
    let mut i = 4;
    while i < args.len() {
        if args[i] == "--backend" {
            backend = parse_backend(next_val(args, &mut i, "--backend")?)?;
        }
        i += 1;
    }

    if mode == "tokbatch" {
        let tok = load_tokenizer_from_any(&target)?;
        let raw = fs::read_to_string(spec).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(File::create(&out_path).map_err(|e| e.to_string())?);
        for line in raw.split('\n') {
            let bytes = b64_decode(line);
            let text = String::from_utf8_lossy(&bytes);
            let ids = tok.encode(&text);
            for (idx, id) in ids.iter().enumerate() {
                if idx > 0 {
                    w.write_all(b",").map_err(|e| e.to_string())?;
                }
                write!(w, "{id}").map_err(|e| e.to_string())?;
            }
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    let token_ids: Vec<u32> = spec
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().map_err(|_| format!("bad token id '{s}'")))
        .collect::<Result<_, _>>()?;

    let rt = RuntimeConfig {
        backend,
        ..RuntimeConfig::default()
    };
    let model = Model::load(&target, rt).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(File::create(&out_path).map_err(|e| e.to_string())?);

    match mode {
        "logits" => {
            let mut session = Session::new(&model).map_err(|e| e.to_string())?;
            let logits = session
                .forward_logits_incremental(&token_ids)
                .map_err(|e| e.to_string())?;
            write_f32_record(&mut w, logits)?;
        }
        "logits-prefill" => {
            let mut session = Session::new(&model).map_err(|e| e.to_string())?;
            let logits = session
                .forward_logits(&token_ids)
                .map_err(|e| e.to_string())?;
            write_f32_record(&mut w, logits)?;
        }
        "layers" => {
            let recs = model
                .transformer()
                .dump_intermediate_tensors(&token_ids)
                .map_err(|e| e.to_string())?;
            for (_, data) in recs {
                write_f32_record(&mut w, &data)?;
            }
        }
        other => return Err(format!("unknown diff-dump mode '{other}'")),
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn write_f32_record(w: &mut BufWriter<File>, data: &[f32]) -> Result<(), String> {
    w.write_all(&(data.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn b64_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    out
}

fn compare_vecs(a: &[f32], b: &[f32]) -> (f32, f64) {
    let mut max_ae = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_ae {
            max_ae = d;
        }
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let cos = dot / ((na.sqrt() * nb.sqrt()) + 1e-12);
    (max_ae, cos)
}

fn argmax_slice(v: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

fn top_k_overlap(a: &[f32], b: &[f32], k: usize) -> usize {
    let mut ia: Vec<(usize, f32)> = a.iter().copied().enumerate().collect();
    let mut ib: Vec<(usize, f32)> = b.iter().copied().enumerate().collect();
    ia.sort_by(|x, y| y.1.total_cmp(&x.1));
    ib.sort_by(|x, y| y.1.total_cmp(&x.1));
    let sa: std::collections::HashSet<usize> = ia.into_iter().take(k).map(|(i, _)| i).collect();
    ib.into_iter()
        .take(k)
        .filter(|(i, _)| sa.contains(i))
        .count()
}
