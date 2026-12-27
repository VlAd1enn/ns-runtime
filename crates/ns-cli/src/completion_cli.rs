//! Static context-aware shell completion. No daemon, file discovery, model
//! inspection, shell evaluation or permission grants performed by this module.
use super::R;
use std::collections::BTreeMap;

const COMMANDS: &[&str] = &[
    "ask",
    "chat",
    "explain",
    "review",
    "fix",
    "test",
    "models",
    "tokenize",
    "detokenize",
    "sessions",
    "memory",
    "serve",
    "doctor",
    "benchmark",
    "agent",
    "config",
    "status",
    "completion",
    "help",
];
const SESSIONS: &[&str] = &["list", "create", "close", "cancel", "export", "restore"];
const MEMORY: &[&str] = &[
    "init", "add", "edit", "delete", "get", "list", "search", "--help",
];
const CLIENT_EFFORT: &[&str] = &["instant", "low", "medium", "high"];
const TASK_EFFORT: &[&str] = &["instant", "low", "medium", "high", "extra-high", "research"];
const BACKEND: &[&str] = &["auto", "cpu", "scalar", "simd", "cuda"];
const KV: &[&str] = &["f32", "f16", "bf16", "q8", "q4"];

#[derive(Clone, Copy)]
struct OptionSpec {
    name: &'static str,
    // None for switches; Some(empty) means user-supplied value, never guessed.
    values: Option<&'static [&'static str]>,
    repeat: bool,
}
const fn flag(name: &'static str) -> OptionSpec {
    OptionSpec {
        name,
        values: None,
        repeat: false,
    }
}
const fn value(name: &'static str) -> OptionSpec {
    choice(name, &[])
}
const fn choice(name: &'static str, values: &'static [&'static str]) -> OptionSpec {
    OptionSpec {
        name,
        values: Some(values),
        repeat: false,
    }
}
const fn repeat(name: &'static str) -> OptionSpec {
    OptionSpec {
        name,
        values: Some(&[]),
        repeat: true,
    }
}
const GEN: &[OptionSpec] = &[
    value("--addr"),
    value("--model"),
    choice("--max-tokens", &["16", "32", "64", "128"]),
    choice("--effort", CLIENT_EFFORT),
    flag("--stream"),
    flag("--json"),
    flag("--jsonl"),
];
const READ: &[OptionSpec] = &[value("--addr"), flag("--json")];
const COMMON: &[OptionSpec] = &[
    value("--tokenizer"),
    choice("--backend", BACKEND),
    value("--threads"),
    flag("--no-mmap"),
    choice("--kv-dtype", KV),
    value("--kv-recent-window"),
    flag("--prefix-cache"),
    value("--max-ctx"),
    value("--gpu-layers"),
    value("--vram-budget"),
    value("--ram-budget"),
    flag("--json"),
];
const SERVE: &[OptionSpec] = &[
    choice("--host", &["127.0.0.1", "::1"]),
    value("--port"),
    value("--api-key"),
    value("--alias"),
    value("--max-body-bytes"),
    value("--max-conns"),
    value("--max-model-sessions"),
    value("--named-session-idle-secs"),
    value("--max-queued"),
];
const BENCH: &[OptionSpec] = &[
    value("--prompt-lens"),
    value("--gen-lens"),
    value("--runs"),
    value("--sustained"),
    value("--csv"),
    value("--json-out"),
];
const AGENT: &[OptionSpec] = &[
    repeat("--step"),
    value("--tokens-per-step"),
    flag("--dry-run"),
    value("--allow"),
    value("--verify-int"),
    value("--candidates"),
    choice("--effort", TASK_EFFORT),
    choice(
        "--ranking",
        &["best-score", "self-consistency", "locked-consensus"],
    ),
    value("--seed"),
    value("--temperature"),
    value("--memory-read"),
    value("--memory-hits"),
    choice("--memory-rank", &["bm25"]),
    value("--memory-project"),
    value("--memory-session"),
    value("--memory-kind"),
    value("--memory-source"),
    value("--memory-revision"),
];
const DOCTOR: &[OptionSpec] = &[flag("--json"), flag("--cuda")];

fn memory_options(op: &str) -> Vec<OptionSpec> {
    if op == "init" {
        return vec![value("--out")];
    }
    let mut options = vec![value("--store"), value("--project"), value("--session")];
    if matches!(op, "add" | "edit" | "delete") {
        options.push(value("--out"));
    }
    if matches!(op, "add" | "edit" | "delete" | "get") {
        options.push(value("--id"));
    }
    if matches!(op, "add" | "edit") {
        options.extend([value("--text"), flag("--stdin")]);
    }
    if matches!(op, "add" | "list" | "search") {
        options.extend([value("--kind"), value("--source"), value("--revision")]);
    }
    if matches!(op, "list" | "search") {
        options.push(value("--limit"));
    }
    if op == "list" {
        options.push(value("--after"));
    }
    if op == "search" {
        options.push(value("--query"));
    }
    options
}

fn starts(words: &[&'static str], prefix: &str) -> Vec<&'static str> {
    words
        .iter()
        .copied()
        .filter(|w| w.starts_with(prefix))
        .collect()
}

fn is_generation(cmd: &str) -> bool {
    matches!(cmd, "ask" | "chat" | "explain" | "review" | "fix" | "test")
}

fn available(spec: &OptionSpec, seen: &BTreeMap<&str, Option<&str>>, cmd: &str) -> bool {
    if !spec.repeat && seen.contains_key(spec.name) {
        return false;
    }
    let has = |k| seen.contains_key(k);
    if cmd == "memory" {
        return !matches!(spec.name, "--text" if has("--stdin"))
            && !matches!(spec.name, "--stdin" if has("--text"));
    }
    if is_generation(cmd) {
        let task = seen
            .get("--effort")
            .copied()
            .flatten()
            .is_some_and(|v| v != "instant");
        return match spec.name {
            "--json" => !has("--jsonl") && !has("--stream"),
            "--jsonl" => !has("--json"),
            "--stream" => !has("--json") && !task,
            "--session" => !has("--model") && !task,
            "--model" => !has("--session"),
            _ => true,
        };
    }
    true
}

fn candidates(prefix: &str, words: &[&str]) -> Vec<&'static str> {
    let Some((&cmd, mut rest)) = words.split_first() else {
        return starts(COMMANDS, prefix);
    };
    if cmd == "completion" {
        return if rest.is_empty() {
            starts(&["bash", "powershell"], prefix)
        } else {
            Vec::new()
        };
    }
    if cmd == "help" {
        return Vec::new();
    }
    let mut options = match cmd {
        "ask" | "chat" => [GEN, &[value("--session")]].concat(),
        "fix" => [GEN, &[flag("--preview")]].concat(),
        "explain" | "review" | "test" => GEN.to_vec(),
        "models" | "status" | "config" | "sessions" => READ.to_vec(),
        "tokenize" => [
            READ,
            &[
                value("--model"),
                value("--text"),
                flag("--help"),
                flag("--"),
            ],
        ]
        .concat(),
        "detokenize" => [
            READ,
            &[
                value("--model"),
                value("--ids"),
                flag("--skip-special"),
                flag("--help"),
                flag("--"),
            ],
        ]
        .concat(),
        "doctor" => DOCTOR.to_vec(),
        "memory" => {
            let Some((&op, tail)) = rest.split_first() else {
                return starts(MEMORY, prefix);
            };
            if !MEMORY.contains(&op) || op == "--help" {
                return Vec::new();
            }
            rest = tail;
            memory_options(op)
        }
        "serve" | "benchmark" | "agent" => {
            // These are forwarded to nsr, whose initial operand is the model.
            // We cannot infer model paths or peek at local directories.
            let Some((&model, tail)) = rest.split_first() else {
                return if matches!(cmd, "serve" | "agent") {
                    starts(&["--help"], prefix)
                } else {
                    Vec::new()
                };
            };
            if model.starts_with('-') {
                return Vec::new();
            }
            rest = tail;
            let specialized = match cmd {
                "serve" => SERVE,
                "benchmark" => BENCH,
                _ => AGENT,
            };
            [COMMON, specialized].concat()
        }
        _ => return Vec::new(),
    };
    // The local client's -- literal-input marker does not apply to delegated
    // nsr operations or the snapshot-specific memory parser.
    if is_generation(cmd) {
        options.push(flag("--"));
    }
    let mut seen: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    let mut positionals = Vec::new();
    let mut expecting: Option<OptionSpec> = None;
    for &word in rest {
        if let Some(spec) = expecting.take() {
            seen.insert(spec.name, Some(word));
            continue;
        }
        if word == "--" {
            return Vec::new();
        }
        if word.starts_with('-') {
            let Some(spec) = options.iter().find(|f| f.name == word).copied() else {
                return Vec::new();
            };
            if spec.values.is_some() {
                expecting = Some(spec);
            } else {
                seen.insert(spec.name, None);
            }
        } else {
            positionals.push(word);
        }
    }
    if let Some(spec) = expecting {
        let values = spec.values.unwrap_or(&[]);
        if spec.name == "--effort"
            && is_generation(cmd)
            && (seen.contains_key("--stream") || seen.contains_key("--session"))
        {
            return starts(&["instant"], prefix);
        }
        return starts(values, prefix);
    }
    let mut result = Vec::new();
    if cmd == "sessions" {
        match positionals.as_slice() {
            [] => result.extend(starts(SESSIONS, prefix)),
            [op] if SESSIONS.contains(op) => {}
            ["close" | "cancel" | "export", _] => {}
            _ => return Vec::new(),
        }
    } else if matches!(cmd, "tokenize" | "detokenize") {
        if positionals.len() > 1 {
            return Vec::new();
        }
    } else if !is_generation(cmd) && !positionals.is_empty() {
        return Vec::new();
    }
    // Do not suggest switches in the middle of prose or as session IDs.
    // An explicit switch prefix still works after a prompt argument.
    if !is_generation(cmd) || positionals.is_empty() || prefix.starts_with('-') {
        result.extend(
            options
                .iter()
                .filter(|spec| available(spec, &seen, cmd))
                .map(|spec| spec.name)
                .filter(|name| name.starts_with(prefix)),
        );
    }
    result
}

fn executable() -> R<String> {
    let path = std::env::current_exe().map_err(|e| e.to_string())?;
    let s = path
        .to_str()
        .ok_or("ns executable path must be Unicode to emit completion")?;
    if s.chars().any(|c| c.is_control()) {
        return Err("unsupported control character in executable path".into());
    }
    Ok(s.to_owned())
}
fn bash(exe: &str) -> String {
    let path = if cfg!(windows) {
        exe.replace('\\', "/")
    } else {
        exe.to_owned()
    };
    let shell_exe = format!("'{}'", path.replace('\'', "'\\''"));
    // No eval, expansion of a user command, word splitting, or globbing.
    // Each prior token is encoded as ONE argument with a fixed key prefix.
    let template = r#"# Neural Systems static completion; source manually if desired.
_neural_systems_ns_complete() {
    local cur="${COMP_WORDS[COMP_CWORD]-}" word candidate idx
    local -a argv=(completion suggest "--prefix=$cur")
    for ((idx=1; idx<COMP_CWORD; idx++)); do
        word="${COMP_WORDS[idx]}"
        argv+=("--word=$word")
    done
    COMPREPLY=()
    while IFS= read -r candidate; do
        [[ -n "$candidate" ]] && COMPREPLY+=("$candidate")
    done < <(__NS_COMPLETION_EXECUTABLE__ "${argv[@]}")
}
complete -F _neural_systems_ns_complete ns ns.exe
"#;
    template.replace("__NS_COMPLETION_EXECUTABLE__", &shell_exe)
}
fn powershell(exe: &str) -> String {
    let ps_exe = format!("'{}'", exe.replace('\'', "''"));
    let template = r#"# Neural Systems static completion; load manually in your shell if desired.
Register-ArgumentCompleter -Native -CommandName ns,ns.exe -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)
    $argsForNc = @('completion', 'suggest', "--prefix=$wordToComplete")
    $currentStart = $cursorPosition - $wordToComplete.Length
    for ($i = 1; $i -lt $commandAst.CommandElements.Count; $i++) {
        $element = $commandAst.CommandElements[$i]
        if ($element.Extent.EndOffset -gt $currentStart) { break }
        if ($element -is [System.Management.Automation.Language.StringConstantExpressionAst]) {
            $literal = $element.Value
        } elseif ($element -is [System.Management.Automation.Language.CommandParameterAst]) {
            $literal = $element.Extent.Text
        } else {
            # Never evaluate variable references, subexpressions or script blocks.
            return
        }
        $argsForNc += "--word=$literal"
    }
    & __NS_COMPLETION_EXECUTABLE__ @argsForNc | ForEach-Object {
        if ($_ -ne '') {
            $kind = if ($_.StartsWith('-')) { 'ParameterName' } else { 'ParameterValue' }
            [System.Management.Automation.CompletionResult]::new($_, $_, $kind, $_)
        }
    }
}
"#;
    template.replace("__NS_COMPLETION_EXECUTABLE__", &ps_exe)
}

pub(super) fn run(args: &[String]) -> R<()> {
    match args.first().map(String::as_str) {
        Some("bash") if args.len() == 1 => print!("{}", bash(&executable()?)),
        Some("powershell") if args.len() == 1 => print!("{}", powershell(&executable()?)),
        Some("suggest") => {
            // The shell passes only literal strings. Bound both argv count and
            // bytes; don't read stdin or inspect any ambient settings.
            if args.len() > 66 || args.iter().map(|s| s.len()).sum::<usize>() > 64 * 1024 {
                return Err("completion arguments exceed limit".into());
            }
            let prefix = args
                .get(1)
                .and_then(|s| s.strip_prefix("--prefix="))
                .ok_or("completion suggest requires --prefix=PREFIX")?;
            if prefix.len() > 256 {
                return Ok(());
            }
            let words = args[2..]
                .iter()
                .map(|s| {
                    s.strip_prefix("--word=")
                        .ok_or_else(|| "completion suggest accepts only --word=VALUE".to_owned())
                })
                .collect::<R<Vec<_>>>()?;
            for candidate in candidates(prefix, &words) {
                println!("{candidate}");
            }
        }
        _ => return Err("usage: ns completion bash|powershell".into()),
    }
    Ok(())
}
