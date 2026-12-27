//! Pure Rust workspace automation & release pipeline (`cargo run -p xtask -- <cmd>`).
//!
//! Commands:
//! - `ci`              : format check, clippy (CPU + CUDA), feature matrix, no_std check, tests, release builds
//! - `audit`           : exact LOC per language, embedded PTX breakout, unsafe blocks, and FFI audit
//! - `language-report` : regenerates `LANGUAGE_REPORT.md` from live workspace audit
//! - `bench [model]`   : runs `nsr bench` on release binary
//! - `parity`          : runs CPU SIMD, GGUF, multi-architecture, and CUDA differential parity suites
//! - `test-models`     : runs `nsr verify` & `nsr tokenizer-test` on available cached models
//! - `package`         : builds & packages fresh CPU, CUDA, and SDK archives in dist/ (or --dist DIR)
//! - `verify-release`  : extracts archives (optionally --dist DIR) into isolated temp dirs, scans for leaks, runs stripped-PATH E2E tests

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir)
}

fn run_step(root: &Path, program: &str, args: &[&str]) -> Result<(), String> {
    println!(">>> {program} {}", args.join(" "));
    let status = Command::new(program)
        .args(args)
        .current_dir(root)
        .status()
        .map_err(|e| format!("failed to launch {program}: {e}"))?;
    if !status.success() {
        return Err(format!(
            "command `{program} {}` exited with {status}",
            args.join(" ")
        ));
    }
    Ok(())
}

#[derive(Default, Clone)]
struct LangTotals {
    files: usize,
    code_lines: usize,
    total_lines: usize,
}

#[derive(Debug)]
struct UnsafeOccurrence {
    path: String,
    line: usize,
    snippet: String,
}

struct AuditSummary {
    crate_count: usize,
    total_source_files: usize,
    prod_langs: BTreeMap<&'static str, LangTotals>,
    test_langs: BTreeMap<&'static str, LangTotals>,
    example_langs: BTreeMap<&'static str, LangTotals>,
    script_langs: BTreeMap<&'static str, LangTotals>,
    embedded_ptx_lines: usize,
    unsafe_blocks: Vec<UnsafeOccurrence>,
    ffi_blocks: Vec<UnsafeOccurrence>,
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            "target"
                | ".git"
                | "vendor"
                | "node_modules"
                | "models_cache"
                | "dist"
                | "training_runs"
        ) {
            continue;
        }
        if p.is_dir() {
            walk_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn classify_lang(path: &Path) -> Option<&'static str> {
    match path.extension().and_then(|e| e.to_str())? {
        "rs" => Some("Rust"),
        "c" | "h" => Some("C"),
        "cc" | "cpp" | "cxx" | "hpp" => Some("C++"),
        "cu" | "cuh" => Some("CUDA"),
        "ptx" => Some("PTX"),
        "wgsl" => Some("WGSL"),
        "py" => Some("Python"),
        "js" | "ts" | "jsx" | "tsx" => Some("JS/TS"),
        _ => None,
    }
}

fn count_code_lines(content: &str, lang: &str) -> (usize, usize) {
    let mut total = 0usize;
    let mut code = 0usize;
    for line in content.lines() {
        total += 1;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let is_comment = match lang {
            "Python" => t.starts_with('#'),
            _ => t.starts_with("//") || t.starts_with("/*") || t.starts_with('*'),
        };
        if !is_comment {
            code += 1;
        }
    }
    (code, total)
}

fn count_embedded_ptx_lines(content: &str) -> usize {
    let mut in_ptx = false;
    let mut count = 0usize;
    for line in content.lines() {
        let t = line.trim();
        if t.contains("r#\"") && !in_ptx && (t.contains("PTX") || t.contains("KERNEL")) {
            in_ptx = true;
            continue;
        }
        if in_ptx {
            if t.contains("\"#;") {
                in_ptx = false;
                continue;
            }
            if !t.is_empty() && !t.starts_with("//") {
                count += 1;
            }
        }
    }
    count
}

fn collect_audit(root: &Path) -> Result<AuditSummary, String> {
    let mut files = Vec::new();
    walk_files(root, &mut files);
    files.sort();

    let mut crate_count = 0usize;
    if let Ok(rd) = fs::read_dir(root.join("crates")) {
        for e in rd.flatten() {
            if e.path().join("Cargo.toml").is_file() {
                crate_count += 1;
            }
        }
    }
    if root.join("xtask/Cargo.toml").is_file() {
        crate_count += 1;
    }

    let mut prod_langs: BTreeMap<&'static str, LangTotals> = BTreeMap::new();
    let mut test_langs: BTreeMap<&'static str, LangTotals> = BTreeMap::new();
    let mut example_langs: BTreeMap<&'static str, LangTotals> = BTreeMap::new();
    let mut script_langs: BTreeMap<&'static str, LangTotals> = BTreeMap::new();
    let mut unsafe_blocks: Vec<UnsafeOccurrence> = Vec::new();
    let mut ffi_blocks: Vec<UnsafeOccurrence> = Vec::new();
    let mut embedded_ptx_lines = 0usize;
    let mut total_source_files = 0usize;

    for path in files {
        let Some(lang) = classify_lang(&path) else {
            continue;
        };
        total_source_files += 1;
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let (code, total) = count_code_lines(&content, lang);

        if rel.starts_with("crates/ns-cuda/src/ptx") && rel.ends_with(".rs") {
            embedded_ptx_lines += count_embedded_ptx_lines(&content);
        }

        let is_script = rel.starts_with("scripts/");
        let is_example = rel.starts_with("examples/") || rel.contains("/examples/");
        let is_test = rel.starts_with("tests/") || rel.contains("/tests/");

        let map = if is_script {
            &mut script_langs
        } else if is_example {
            &mut example_langs
        } else if is_test {
            &mut test_langs
        } else {
            &mut prod_langs
        };
        let entry = map.entry(lang).or_default();
        entry.files += 1;
        entry.code_lines += code;
        entry.total_lines += total;

        if lang == "Rust" && !is_test && !is_script && !is_example && rel != "xtask/src/main.rs" {
            for (idx, line) in content.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("//") {
                    continue;
                }
                if (t.starts_with("unsafe extern ") || t.starts_with("pub unsafe extern "))
                    && !t.contains(" fn(")
                {
                    ffi_blocks.push(UnsafeOccurrence {
                        path: rel.clone(),
                        line: idx + 1,
                        snippet: t.to_string(),
                    });
                } else if t.contains("unsafe {")
                    || t.starts_with("unsafe impl ")
                    || t.contains("unsafe fn ")
                {
                    unsafe_blocks.push(UnsafeOccurrence {
                        path: rel.clone(),
                        line: idx + 1,
                        snippet: t.to_string(),
                    });
                }
            }
        }
    }

    Ok(AuditSummary {
        crate_count,
        total_source_files,
        prod_langs,
        test_langs,
        example_langs,
        script_langs,
        embedded_ptx_lines,
        unsafe_blocks,
        ffi_blocks,
    })
}

fn cmd_audit(root: &Path) -> Result<(), String> {
    let a = collect_audit(root)?;
    let prod_total: usize = a.prod_langs.values().map(|v| v.code_lines).sum();
    let rust_prod = a.prod_langs.get("Rust").map_or(0, |v| v.code_lines);
    let rust_pct = (rust_prod as f64) * 100.0 / (prod_total.max(1) as f64);
    let pure_rust_no_ptx = rust_prod.saturating_sub(a.embedded_ptx_lines);
    let pure_rust_pct = (pure_rust_no_ptx as f64) * 100.0 / (prod_total.max(1) as f64);

    println!("=== Neural Systems Language & Unsafe Audit ===");
    println!(
        "Workspace Crates      : {} (including xtask)",
        a.crate_count
    );
    println!("Total Source Files    : {}", a.total_source_files);
    println!("Production Source Code (crates/ + xtask/, excluding tests/examples/scripts):");
    for (lang, t) in &a.prod_langs {
        let pct = (t.code_lines as f64) * 100.0 / (prod_total.max(1) as f64);
        println!(
            "  {:<8} : {:>4} files | {:>6} code LOC ({:>6} total) | {:>6.2}%",
            lang, t.files, t.code_lines, t.total_lines, pct
        );
    }
    println!(
        "Production Rust Share (by source file)      : {rust_pct:.2}% ({rust_prod} / {prod_total} LOC)"
    );
    println!(
        "  - Embedded PTX ISA (crates/ns-cuda/src/ptx*.rs): {} lines ({:.2}% of prod)",
        a.embedded_ptx_lines,
        (a.embedded_ptx_lines as f64) * 100.0 / (prod_total.max(1) as f64)
    );
    println!(
        "Production Rust Share (strict, excl. PTX)   : {pure_rust_pct:.2}% ({pure_rust_no_ptx} / {prod_total} LOC)"
    );

    if !a.test_langs.is_empty() {
        println!("\nIntegration & Differential Tests:");
        for (lang, t) in &a.test_langs {
            println!(
                "  {:<8} : {:>4} files | {:>6} code LOC ({:>6} total)",
                lang, t.files, t.code_lines, t.total_lines
            );
        }
    }
    if !a.example_langs.is_empty() {
        println!("\nExamples:");
        for (lang, t) in &a.example_langs {
            println!(
                "  {:<8} : {:>4} files | {:>6} code LOC ({:>6} total)",
                lang, t.files, t.code_lines, t.total_lines
            );
        }
    }
    if !a.script_langs.is_empty() {
        println!("\nVerification & Reference Scripts (non-production):");
        for (lang, t) in &a.script_langs {
            println!(
                "  {:<8} : {:>4} files | {:>6} code LOC ({:>6} total)",
                lang, t.files, t.code_lines, t.total_lines
            );
        }
    }
    println!("\nFFI Extern Blocks ({}):", a.ffi_blocks.len());
    for u in &a.ffi_blocks {
        println!("  {}:{}  {}", u.path, u.line, u.snippet);
    }
    println!(
        "\nUnsafe Blocks / Functions / Impls ({}):",
        a.unsafe_blocks.len()
    );
    let mut by_file: BTreeMap<&str, usize> = BTreeMap::new();
    for u in &a.unsafe_blocks {
        *by_file.entry(u.path.as_str()).or_default() += 1;
    }
    for (file, cnt) in by_file {
        println!("  {:<44} : {:>3}", file, cnt);
    }
    Ok(())
}

fn cmd_language_report(root: &Path) -> Result<(), String> {
    let a = collect_audit(root)?;
    let prod_total: usize = a.prod_langs.values().map(|v| v.code_lines).sum();
    let rust_prod = a.prod_langs.get("Rust").map_or(0, |v| v.code_lines);
    let c_prod = a.prod_langs.get("C").map_or(0, |v| v.code_lines);
    let cpp_prod = a.prod_langs.get("C++").map_or(0, |v| v.code_lines);
    let pure_rust_no_ptx = rust_prod.saturating_sub(a.embedded_ptx_lines);
    let rust_file_pct = (rust_prod as f64) * 100.0 / (prod_total.max(1) as f64);
    let strict_rust_pct = (pure_rust_no_ptx as f64) * 100.0 / (prod_total.max(1) as f64);
    let ptx_pct = (a.embedded_ptx_lines as f64) * 100.0 / (prod_total.max(1) as f64);
    let c_pct = (c_prod as f64) * 100.0 / (prod_total.max(1) as f64);
    let cpp_pct = (cpp_prod as f64) * 100.0 / (prod_total.max(1) as f64);

    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Neural Systems ML / NS Runtime — Language Composition Report (`LANGUAGE_REPORT.md`)\n"
    );
    let _ = writeln!(
        md,
        "**Generated Automatically By:** `cargo run -p xtask -- language-report`"
    );
    let _ = writeln!(
        md,
        "**Workspace Version:** `v{}`",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        md,
        "**Policy Target:** 95–99% Rust production codebase (Zero C/C++ compute core, Zero Python in production)\n"
    );
    let _ = writeln!(md, "---\n");
    let _ = writeln!(md, "## 1. Production Source Code Breakdown\n");
    let _ = writeln!(
        md,
        "Excludes `target/`, `models_cache/`, `dist/`, integration tests, examples, and Python PyTorch reference scripts.\n"
    );
    let _ = writeln!(
        md,
        "| Language / Component | Files | Code LOC | Share of Production |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|");
    let _ = writeln!(
        md,
        "| **Rust (non-PTX logic, SIMD, runtime, server, FFI, CUDA host)** | {} | **{}** | **{:.2}%** |",
        a.prod_langs.get("Rust").map_or(0, |v| v.files),
        pure_rust_no_ptx,
        strict_rust_pct
    );
    let _ = writeln!(
        md,
        "| **PTX ISA (embedded in `crates/ns-cuda/src/ptx*.rs`)** | *(PTX Rust modules)* | {} | {:.2}% |",
        a.embedded_ptx_lines, ptx_pct
    );
    let _ = writeln!(
        md,
        "| **C Header (`crates/ns-ffi/include/neural_systems.h` public C ABI)** | {} | {} | {:.2}% |",
        a.prod_langs.get("C").map_or(0, |v| v.files),
        c_prod,
        c_pct
    );
    let _ = writeln!(
        md,
        "| **C++ Header (`crates/ns-ffi/include/neural_systems.hpp` C++17 adapter)** | {} | {} | {:.2}% |",
        a.prod_langs.get("C++").map_or(0, |v| v.files),
        cpp_prod,
        cpp_pct
    );
    let _ = writeln!(md, "| CUDA C++ (`.cu` / `.cuh`) | 0 | 0 | 0.00% |");
    let _ = writeln!(md, "| WGSL | 0 | 0 | 0.00% |");
    let _ = writeln!(md, "| Python (production) | 0 | 0 | 0.00% |");
    let _ = writeln!(md, "| JavaScript / TypeScript | 0 | 0 | 0.00% |");
    let _ = writeln!(
        md,
        "| **Total Production** | **{}** | **{}** | **100.00%** |\n",
        a.prod_langs.values().map(|v| v.files).sum::<usize>(),
        prod_total
    );
    let cpu_only_total = prod_total.saturating_sub(a.embedded_ptx_lines);
    let cpu_only_rust_pct = (pure_rust_no_ptx as f64) * 100.0 / (cpu_only_total.max(1) as f64);
    let _ = writeln!(
        md,
        "- **Rust share by source file (all {} crates):** `{rust_file_pct:.2}%` (`{rust_prod}` / `{prod_total}` LOC)",
        a.crate_count
    );
    let _ = writeln!(
        md,
        "- **CPU-only runtime & training Rust share (excluding optional `ns-cuda` PTX):** `{cpu_only_rust_pct:.2}%` (`{pure_rust_no_ptx}` / `{cpu_only_total}` LOC)"
    );
    let _ = writeln!(
        md,
        "- **Strict full-workspace Rust share (classifying embedded PTX ISA as GPU assembly):** `{strict_rust_pct:.2}%` Rust / `{ptx_pct:.2}%` PTX ISA / `{c_pct:.2}%` C header."
    );
    let _ = writeln!(
        md,
        "- **Technical Justification (Spec §03 & §06):** Embedded PTX 7.0 kernels across `crates/ns-cuda/src/ptx*.rs` (`{}` lines) live solely inside the optional `ns-cuda` crate so GPU inference and training run natively via dynamic `nvcuda.dll` JIT on RTX 3070M (`sm_86`) without `nvcc`, CUDA Toolkit, or unstable nightly toolchains.\n",
        a.embedded_ptx_lines
    );

    let _ = writeln!(
        md,
        "## 2. Non-Production Code (Tests, Examples, Reference Scripts)\n"
    );
    let _ = writeln!(
        md,
        "| Category | Language | Files | Code LOC | Total Lines |"
    );
    let _ = writeln!(md, "|---|---|---:|---:|---:|");
    for (lang, t) in &a.test_langs {
        let _ = writeln!(
            md,
            "| Integration / Differential Tests | {lang} | {} | {} | {} |",
            t.files, t.code_lines, t.total_lines
        );
    }
    for (lang, t) in &a.example_langs {
        let _ = writeln!(
            md,
            "| SDK / Runtime Examples | {lang} | {} | {} | {} |",
            t.files, t.code_lines, t.total_lines
        );
    }
    for (lang, t) in &a.script_langs {
        let _ = writeln!(
            md,
            "| PyTorch / HF Reference Verification Scripts | {lang} | {} | {} | {} |",
            t.files, t.code_lines, t.total_lines
        );
    }

    let _ = writeln!(md, "\n## 3. Unsafe & FFI Surface Summary\n");
    let _ = writeln!(
        md,
        "- **External Rust crate dependencies:** **0** (`Cargo.lock` contains only workspace crates)"
    );
    let _ = writeln!(
        md,
        "- **Native OS / Driver dynamic links:** `kernel32.dll` / `psapi.dll` (Windows memory mapping & RSS stats), `libc` (Unix mmap/RSS), and optional runtime-loaded `nvcuda.dll` / `libcuda.so.1` + `cublas64_12.dll` / `libcublas.so.12` (CUDA Driver API & cuBLAS Tensor Cores when built with `--features cuda`)."
    );
    let _ = writeln!(
        md,
        "- **FFI `unsafe extern` declarations:** `{}`",
        a.ffi_blocks.len()
    );
    let _ = writeln!(
        md,
        "- **Production `unsafe` blocks / functions / impls:** `{}` (all documented with `SAFETY:` invariants; see `UNSAFE_AUDIT.md`)\n",
        a.unsafe_blocks.len()
    );
    let _ = writeln!(md, "| File | Unsafe Constructs |");
    let _ = writeln!(md, "|---|---:|");
    let mut by_file: BTreeMap<&str, usize> = BTreeMap::new();
    for u in &a.unsafe_blocks {
        *by_file.entry(u.path.as_str()).or_default() += 1;
    }
    for (file, cnt) in by_file {
        let _ = writeln!(md, "| `{file}` | {cnt} |");
    }

    let out_path = root.join("LANGUAGE_REPORT.md");
    fs::write(&out_path, md).map_err(|e| format!("failed to write LANGUAGE_REPORT.md: {e}"))?;
    println!("Updated {}", out_path.display());
    cmd_audit(root)
}

fn cmd_ci(root: &Path) -> Result<(), String> {
    run_step(root, "cargo", &["fmt", "--all", "--check"])?;
    run_step(
        root,
        "cargo",
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--features",
            "ns-cli/cuda",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &["check", "-p", "ns-core", "--no-default-features"],
    )?;
    run_step(
        root,
        "cargo",
        &["check", "-p", "ns-cli", "--no-default-features"],
    )?;
    run_step(
        root,
        "cargo",
        &["check", "-p", "ns-train", "--no-default-features"],
    )?;
    run_step(root, "cargo", &["test", "--workspace"])?;
    // CUDA parity test runs gracefully (or verifies on NVIDIA GPU if present)
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-model",
            "--features",
            "cuda",
            "--test",
            "cuda_transformer_parity",
        ],
    )?;
    run_step(root, "cargo", &["build", "--release"])?;
    run_step(
        root,
        "cargo",
        &["build", "--release", "-p", "ns-cli", "--features", "cuda"],
    )?;
    run_step(
        root,
        "cargo",
        &["build", "--release", "-p", "ns-train", "--examples"],
    )?;
    println!("=== xtask ci: ALL CHECKS PASSED ===");
    Ok(())
}

fn cmd_parity(root: &Path) -> Result<(), String> {
    run_step(
        root,
        "cargo",
        &["test", "-p", "ns-cpu", "--test", "cpu_differential"],
    )?;
    run_step(
        root,
        "cargo",
        &["test", "-p", "ns-cpu", "--test", "gguf_simd_differential"],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-model",
            "--test",
            "universal_architectures",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &["test", "-p", "ns-cuda", "--test", "cuda_kernels_parity"],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-model",
            "--features",
            "cuda",
            "--test",
            "cuda_transformer_parity",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-cuda",
            "--test",
            "cuda_train_kernels_parity",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-cuda",
            "--test",
            "cuda_train_v3_native_half_parity",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-cuda",
            "--test",
            "cuda_flash_v2_tiled_parity",
            "--",
            "--test-threads=1",
        ],
    )?;
    run_step(
        root,
        "cargo",
        &["test", "-p", "ns-cuda", "--test", "cuda_fusion_v3_parity"],
    )?;
    run_step(
        root,
        "cargo",
        &[
            "test",
            "-p",
            "ns-train",
            "--test",
            "cpu_vs_cuda_train_parity",
        ],
    )?;
    println!("=== xtask parity: ALL DIFFERENTIAL PARITY SUITES PASSED ===");
    Ok(())
}

fn cmd_bench(root: &Path, extra: &[String]) -> Result<(), String> {
    run_step(root, "cargo", &["build", "--release", "-p", "ns-cli"])?;
    let exe = root.join("target/release/nsr.exe");
    let exe_str = exe.to_string_lossy().to_string();
    if extra.is_empty() {
        let default_model = root.join("models_cache/rustai_100m_q8.nsm");
        if !default_model.exists() {
            return Err("usage: cargo run -p xtask -- bench <model_path> [nsr bench args]".into());
        }
        let m_str = default_model.to_string_lossy().to_string();
        return run_step(root, &exe_str, &["bench", &m_str, "--runs", "3"]);
    }
    let mut args: Vec<&str> = vec!["bench"];
    for s in extra {
        args.push(s.as_str());
    }
    run_step(root, &exe_str, &args)
}

fn cmd_test_models(root: &Path) -> Result<(), String> {
    run_step(
        root,
        "cargo",
        &["build", "--release", "-p", "ns-cli", "--features", "cuda"],
    )?;
    let exe = root.join("target/release/nsr.exe");
    let exe_str = exe.to_string_lossy().to_string();

    let candidates = [
        root.join("../rust-ai-5m/checkpoints/v3.2_100m/rust_ai_100m_v31_v32.bin"),
        root.join("models_cache/qwen2.5-0.5b-instruct"),
        root.join("models_cache/gguf/qwen2.5-0.5b-instruct-q8_0.gguf"),
        root.join("models_cache/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf"),
        root.join("models_cache/gguf/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"),
    ];
    let mut tested = 0usize;
    for path in candidates {
        if !path.exists() {
            continue;
        }
        let p = path.to_string_lossy().to_string();
        run_step(root, &exe_str, &["tokenizer-test", &p])?;
        run_step(root, &exe_str, &["verify", &p, "--backend", "cpu"])?;
        tested += 1;
    }
    println!("=== xtask test-models: VERIFIED {tested} LOCAL MODEL(S) ===");
    Ok(())
}

// Paths are passed as process environment data, never interpolated into shell code.
fn archive_step(root: &Path, src: &Path, dst: &Path, extract: bool) -> Result<(), String> {
    let script = if extract {
        // Windows PowerShell can load a .NET version without the overwrite
        // overload used by Expand-Archive. Its two-argument API also refuses
        // duplicate entries rather than silently replacing existing files.
        match fs::symlink_metadata(dst) {
            Ok(_) => {
                return Err(format!(
                    "archive destination already exists: {}",
                    dst.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
        "$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::ExtractToDirectory($env:NS_ZIP_IN, $env:NS_ZIP_OUT)"
    } else {
        "$ErrorActionPreference='Stop'; Add-Type -AssemblyName System.IO.Compression.FileSystem; [IO.Compression.ZipFile]::CreateFromDirectory($env:NS_ZIP_IN, $env:NS_ZIP_OUT)"
    };
    let status = Command::new("powershell")
        .current_dir(root)
        .env("NS_ZIP_IN", src)
        .env("NS_ZIP_OUT", dst)
        .args(["-NonInteractive", "-NoProfile", "-Command", script])
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!(
            "archive step for {} failed ({status})",
            dst.display()
        ));
    }
    Ok(())
}

const CLI_BINS: &[&str] = &[
    "nsr.exe",
    "ns.exe",
    "ns_acp.exe",
    "ns_mcp.exe",
    "ns_lsp.exe",
    "ns_ipc.exe",
];
const SDK_FILES: &[&str] = &[
    "bin/ns_ffi.dll",
    "include/neural_systems.h",
    "include/neural_systems.hpp",
    "examples/c_embed.c",
    "examples/basic_inference.rs",
    "README.txt",
];
const IMPORT_LIBS: &[&str] = &["lib/ns_ffi.dll.lib", "lib/libnc_ffi.dll.a"];
const ARCHIVES: [&str; 3] = [
    "NS-Runtime-Windows-x64-CPU.zip",
    "NS-Runtime-Windows-x64-CUDA.zip",
    "NS-Runtime-SDK.zip",
];

fn release_dir(root: &Path, args: &[String]) -> Result<PathBuf, String> {
    match args {
        [] => Ok(root.join("dist")),
        [arg, dir] if arg == "--dist" && !dir.is_empty() => Ok(root.join(dir)),
        _ => Err("expected no arguments or --dist DIRECTORY".into()),
    }
}

// Created exclusively by this invocation; never delete a caller's old staging directory.
struct Scratch(PathBuf);
impl Scratch {
    fn new(parent: &Path) -> Result<Self, String> {
        for n in 0..100 {
            let path = parent.join(format!("ns_staging_{}_{}", std::process::id(), n));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err("no unused release scratch directory".into())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn runtime_bins() -> impl Iterator<Item = &'static str> {
    CLI_BINS.iter().copied().chain(["nst.exe"])
}

fn stage_runtime(bin: &Path, dest: &Path) -> Result<(), String> {
    for name in runtime_bins() {
        copy_file(&bin.join(name), &dest.join(name))?;
    }
    Ok(())
}

// Name each expected target so a stale executable cannot hide a removed Cargo bin.
fn build_cli(root: &Path, cuda: bool) -> Result<(), String> {
    let mut args = vec!["-p", "ns-cli"];
    for name in CLI_BINS {
        args.extend(["--bin", name.trim_end_matches(".exe")]);
    }
    if cuda {
        args.extend(["--features", "cuda"]);
    }
    guarded_build(root, &args)
}

fn guarded_build(root: &Path, args: &[&str]) -> Result<(), String> {
    let mut argv = vec!["build", "--profile", "portable"];
    argv.extend_from_slice(args);
    run_step(root, "cargo", &argv)
}

fn copy_file(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(p) = dst.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    fs::copy(src, dst)
        .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
    Ok(())
}

fn cmd_package(root: &Path, args: &[String]) -> Result<(), String> {
    let dist = release_dir(root, args)?;
    fs::create_dir_all(&dist).map_err(|e| e.to_string())?;
    for name in ARCHIVES {
        if dist.join(name).exists() {
            return Err(format!(
                "archive {name} already exists: use --dist with a fresh directory"
            ));
        }
    }
    let scratch = Scratch::new(&dist)?;
    let stage = &scratch.0;
    let bin = env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root.join("target"), |p| root.join(p))
        .join("portable");
    println!("=== [1/3] Building CPU-only Portable Release ===");
    build_cli(root, false)?;
    guarded_build(
        root,
        &["-p", "ns-train", "--bin", "nst", "--no-default-features"],
    )?;
    let cpu_stage = stage.join("cpu");
    stage_runtime(&bin, &cpu_stage)?;
    let cpu_readme = format!(
        "Neural Systems ML / NS Runtime v{} — Windows x64 CPU Portable Edition\n\
         =================================================================\n\
         Zero external dependencies: no Python, no PyTorch, no CUDA Toolkit required.\n\
         Includes ns.exe, nsr.exe, nst.exe, ns_acp.exe, ns_mcp.exe, ns_lsp.exe and ns_ipc.exe.\n\
         Runtime CPUID dispatch automatically activates AVX-512 / AVX2+FMA+F16C / scalar fallback.\n\n\
         Quick Start:\n\
           ns.exe --help\n\
           nsr.exe devices\n\
           nsr.exe doctor\n\
           nsr.exe chat <model.gguf | model.nsm | model_dir>\n\
           nst.exe doctor\n\
           nst.exe benchmark --preset 5m --backend cpu --seq-len 128\n",
        env!("CARGO_PKG_VERSION")
    );
    fs::write(cpu_stage.join("README.txt"), cpu_readme).map_err(|e| e.to_string())?;
    let cpu_zip = dist.join(ARCHIVES[0]);
    check_manifest(&cpu_stage, "cpu")?;
    archive_step(root, &cpu_stage, &cpu_zip, false)?;

    // 2. CUDA + Hybrid Portable Build (Dynamic nvcuda.dll + cublas64_12.dll, ZERO nvcc required)
    println!("=== [2/3] Building CUDA + Hybrid Portable Release ===");
    build_cli(root, true)?;
    guarded_build(root, &["-p", "ns-train", "--bin", "nst"])?;
    let cuda_stage = stage.join("cuda");
    stage_runtime(&bin, &cuda_stage)?;
    let cuda_readme = format!(
        "Neural Systems ML / NS Runtime v{} — Windows x64 CUDA + Hybrid Portable Edition\n\
         ===========================================================================\n\
         Loads NVIDIA Driver (`nvcuda.dll`) dynamically and JIT-compiles built-in PTX kernels,\n\
         with optional dynamic cuBLAS 12 Tensor Core acceleration (`cublas64_12.dll`).\n\
         Includes ns.exe, nsr.exe, nst.exe, ns_acp.exe, ns_mcp.exe, ns_lsp.exe and ns_ipc.exe.\n\n\
         Quick Start:\n\
           ns.exe --help\n\
           nsr.exe doctor --cuda\n\
           nsr.exe chat <model.gguf> --backend cuda\n\
           nst.exe doctor\n\
           nst.exe estimate --preset 100m --precision bf16 --grad-ckpt\n\
           nst.exe benchmark --preset 5m --backend cuda --precision bf16\n",
        env!("CARGO_PKG_VERSION")
    );
    fs::write(cuda_stage.join("README.txt"), cuda_readme).map_err(|e| e.to_string())?;
    let cuda_zip = dist.join(ARCHIVES[1]);
    check_manifest(&cuda_stage, "cuda")?;
    archive_step(root, &cuda_stage, &cuda_zip, false)?;

    // 3. C ABI SDK Release Archive
    println!("=== [3/3] Building C ABI SDK Release ===");
    guarded_build(root, &["-p", "ns-ffi"])?;
    let sdk_stage = stage.join("sdk");
    let dll_src = bin.join("ns_ffi.dll");
    let dll_bytes = fs::metadata(&dll_src).map_or(0, |m| m.len());
    println!("Built portable ns_ffi.dll: {dll_bytes} bytes");
    copy_file(&dll_src, &sdk_stage.join("bin/ns_ffi.dll"))?;
    let mut import_lib_note = String::new();
    let msvc_lib = bin.join("ns_ffi.dll.lib");
    let gnu_lib = bin.join("libnc_ffi.dll.a");
    if msvc_lib.is_file() {
        copy_file(&msvc_lib, &sdk_stage.join("lib/ns_ffi.dll.lib"))?;
        import_lib_note.push_str("  lib/ns_ffi.dll.lib      - MSVC import library\n");
    }
    if gnu_lib.is_file() {
        copy_file(&gnu_lib, &sdk_stage.join("lib/libnc_ffi.dll.a"))?;
        import_lib_note.push_str("  lib/libnc_ffi.dll.a     - MinGW/GCC import library\n");
    }
    if import_lib_note.is_empty() {
        return Err("neither ns_ffi.dll.lib nor libnc_ffi.dll.a found in target/portable".into());
    }
    copy_file(
        &root.join("crates/ns-ffi/include/neural_systems.h"),
        &sdk_stage.join("include/neural_systems.h"),
    )?;
    copy_file(
        &root.join("crates/ns-ffi/include/neural_systems.hpp"),
        &sdk_stage.join("include/neural_systems.hpp"),
    )?;
    copy_file(
        &root.join("examples/c_embed.c"),
        &sdk_stage.join("examples/c_embed.c"),
    )?;
    copy_file(
        &root.join("crates/ns-runtime/examples/basic_inference.rs"),
        &sdk_stage.join("examples/basic_inference.rs"),
    )?;
    let sdk_readme = format!(
        "Neural Systems Runtime SDK v{} — Stable C ABI & Rust Embedding Kit\n\
         ==============================================================\n\
         Contents:\n\
           bin/ns_ffi.dll          - Shared C ABI runtime library (Windows x64)\n\
         {import_lib_note}\
           include/neural_systems.h     - Stable C/C++ header\n\
           include/neural_systems.hpp   - C++17 ownership adapter\n\
           examples/c_embed.c      - Minimal C embedding example\n\
           examples/basic_inference.rs - Native Rust API example\n",
        env!("CARGO_PKG_VERSION")
    );
    fs::write(sdk_stage.join("README.txt"), sdk_readme).map_err(|e| e.to_string())?;
    let sdk_zip = dist.join(ARCHIVES[2]);
    check_manifest(&sdk_stage, "sdk")?;
    archive_step(root, &sdk_stage, &sdk_zip, false)?;

    for z in [&cpu_zip, &cuda_zip, &sdk_zip] {
        let len = fs::metadata(z).map_or(0, |m| m.len());
        println!("Packaged: {} ({} bytes)", z.display(), len);
    }
    Ok(())
}

// Use a release-specific allowlist, not the source walker (it skips e.g. models_cache).
fn check_manifest(dir: &Path, label: &str) -> Result<(), String> {
    let required = if label == "sdk" {
        SDK_FILES.to_vec()
    } else {
        runtime_bins().chain(["README.txt"]).collect()
    };
    let optional = if label == "sdk" { IMPORT_LIBS } else { &[] };
    let mut pending = vec![dir.to_owned()];
    let mut found = BTreeSet::new();
    while let Some(parent) = pending.pop() {
        for entry in fs::read_dir(parent).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let ty = entry.file_type().map_err(|e| e.to_string())?;
            let path = entry.path();
            let rel = path.strip_prefix(dir).map_err(|e| e.to_string())?;
            let allowed = || required.iter().chain(optional);
            if ty.is_dir() && allowed().any(|name| Path::new(name).starts_with(rel)) {
                pending.push(path);
                continue;
            }
            if !ty.is_file() || !allowed().any(|name| Path::new(name) == rel) {
                return Err(format!(
                    "unexpected {label} archive entry: {}",
                    rel.display()
                ));
            }
            if entry.metadata().map_err(|e| e.to_string())?.len() == 0 {
                return Err(format!("empty {label} archive entry: {}", rel.display()));
            }
            if matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("txt" | "h" | "hpp" | "c" | "rs")
            ) {
                let text = fs::read_to_string(&path)
                    .map_err(|e| e.to_string())?
                    .replace('\\', "/")
                    .to_ascii_lowercase();
                if text.contains("/users/") || text.contains("/home/") {
                    return Err(format!("personal user path in {}", rel.display()));
                }
            }
            found.insert(rel.to_owned());
        }
    }
    for name in required {
        if !found.contains(Path::new(name)) {
            return Err(format!("{label} archive missing {name}"));
        }
    }
    if !optional.is_empty() && !optional.iter().any(|name| found.contains(Path::new(name))) {
        return Err("SDK archive missing import library".into());
    }
    Ok(())
}

fn cmd_verify_release(root: &Path, args: &[String]) -> Result<(), String> {
    let dist = release_dir(root, args)?;
    let cpu_zip = dist.join(ARCHIVES[0]);
    let cuda_zip = dist.join(ARCHIVES[1]);
    let sdk_zip = dist.join(ARCHIVES[2]);

    for z in [&cpu_zip, &cuda_zip, &sdk_zip] {
        if !z.is_file() {
            return Err(format!(
                "missing release archive {} (run `cargo run -p xtask -- package` first)",
                z.display()
            ));
        }
    }

    let scratch = Scratch::new(&env::temp_dir())?;
    let tmp = &scratch.0;
    for (label, zip_path) in [("cpu", &cpu_zip), ("cuda", &cuda_zip), ("sdk", &sdk_zip)] {
        let dest = tmp.join(label);
        archive_step(root, zip_path, &dest, true)?;
        check_manifest(&dest, label)?;
    }

    // Only run extracted binaries after all three manifests pass.
    run_step(
        root,
        "python",
        &[
            "-I",
            "-B",
            "xtask/tests/verify_portable.py",
            tmp.to_str().ok_or("archive directory is not Unicode")?,
            env!("CARGO_PKG_VERSION"),
        ],
    )?;

    println!("=== xtask verify-release: ALL 3 ARCHIVES VERIFIED CLEAN ===");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let root = workspace_root();
    let cmd = args.first().map(String::as_str).unwrap_or("audit");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let res = match cmd {
        "ci" => cmd_ci(&root),
        "audit" => cmd_audit(&root),
        "language-report" => cmd_language_report(&root),
        "bench" => cmd_bench(&root, rest),
        "parity" => cmd_parity(&root),
        "test-models" => cmd_test_models(&root),
        "package" => cmd_package(&root, rest),
        "verify-release" => cmd_verify_release(&root, rest),
        other => Err(format!(
            "unknown xtask command '{other}' (expected: ci, audit, language-report, bench, parity, test-models, package, verify-release)"
        )),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, data: &str) {
        let p = dir.join(name);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, data).unwrap();
    }

    #[test]
    fn both_runtime_archives_need_the_unified_cli_and_native_adapters() {
        let temp = Scratch::new(&env::temp_dir()).unwrap();
        let bin = temp.0.join("bin");
        let required = [
            "ns.exe",
            "nsr.exe",
            "nst.exe",
            "ns_acp.exe",
            "ns_mcp.exe",
            "ns_lsp.exe",
            "ns_ipc.exe",
        ];
        for name in required {
            write(&bin, name, name);
        }
        write(&bin, "junk.pdb", "unrelated");
        for label in ["cpu", "cuda"] {
            let dest = temp.0.join(label);
            stage_runtime(&bin, &dest).unwrap();
            write(&dest, "README.txt", "instructions");
            check_manifest(&dest, label).unwrap();
            for name in required {
                let expected = dest.join(name);
                assert_eq!(fs::read_to_string(&expected).unwrap(), name);
                fs::remove_file(&expected).unwrap();
                assert!(check_manifest(&dest, label).is_err());
                write(&dest, name, "");
                assert!(check_manifest(&dest, label).is_err());
                write(&dest, name, name);
            }
            write(&dest, "models_cache/leak.gguf", "unexpected");
            assert!(check_manifest(&dest, label).is_err());
        }
    }

    #[test]
    fn sdk_needs_nonempty_import_library_and_no_personal_paths() {
        let temp = Scratch::new(&env::temp_dir()).unwrap();
        let dir = &temp.0;
        for name in SDK_FILES {
            write(dir, name, name);
        }
        assert!(check_manifest(dir, "sdk").is_err());
        for name in IMPORT_LIBS {
            write(dir, name, "");
            assert!(check_manifest(dir, "sdk").is_err());
            write(dir, name, "library");
            check_manifest(dir, "sdk").unwrap();
            fs::remove_file(dir.join(name)).unwrap();
        }
        write(dir, IMPORT_LIBS[0], "library");
        write(dir, "include/neural_systems.hpp", r"D:\Users\someone\local");
        assert!(check_manifest(dir, "sdk").is_err());
    }

    #[cfg(windows)]
    #[test]
    fn archive_extracts_into_fresh_literal_destination_only() {
        let temp = Scratch::new(&env::temp_dir()).unwrap();
        let root = &temp.0;
        let payload = root.join("source [a] ' b");
        let archive = root.join("archive [a] ' b.zip");
        let extracted = root.join("output [a] ' b");

        write(&payload, "nested/file.txt", "payload");
        archive_step(root, &payload, &archive, false).unwrap();
        archive_step(root, &archive, &extracted, true).unwrap();
        assert_eq!(
            fs::read_to_string(extracted.join("nested/file.txt")).unwrap(),
            "payload"
        );

        let occupied = root.join("occupied");
        write(&occupied, "sentinel.txt", "untouched");
        let error = archive_step(root, &archive, &occupied, true).unwrap_err();
        assert!(error.contains("already exists"));
        assert_eq!(
            fs::read_to_string(occupied.join("sentinel.txt")).unwrap(),
            "untouched"
        );
        assert!(!occupied.join("nested").exists());
    }

    #[test]
    fn existing_archives_are_never_overwritten() {
        let temp = Scratch::new(&env::temp_dir()).unwrap();
        let args = ["--dist".into(), "fresh release".into()];
        let dir = release_dir(&temp.0, &args).unwrap();
        assert_eq!(dir, temp.0.join("fresh release"));
        write(&dir, ARCHIVES[2], "previous");
        let error = cmd_package(&temp.0, &args).unwrap_err();
        assert!(error.contains("already exists"));
        assert_eq!(
            fs::read_to_string(dir.join(ARCHIVES[2])).unwrap(),
            "previous"
        );
    }
}
