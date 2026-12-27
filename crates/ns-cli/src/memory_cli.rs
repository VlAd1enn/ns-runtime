//! Explicit local snapshot operations; no daemon, default file, or discovery.
use super::{R, q};
use ns_runtime::retrieval::{
    LocalMemory, MAX_HITS, MAX_QUERY_BYTES, MAX_RECORD_BYTES, MAX_SNAPSHOT_BYTES, MemoryFilter,
    MemoryMetadata, MemoryScope,
};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const HELP: &str = "ns memory init --out NEW
ns memory add|edit --store FILE --out NEW --project P --session S --id N (--text TEXT | --stdin)
ns memory delete --store FILE --out NEW --project P --session S --id N
ns memory get --store FILE --project P --session S --id N
ns memory list --store FILE --project P --session S [--after ID] [--limit N]
ns memory search --store FILE --project P --session S --query TEXT [--limit N]
add accepts optional --kind, --source and --revision labels; list/search accept the same filters.
edit replaces text only. JSON output; ids are decimal strings. NEW must not exist.
Changes never overwrite an old snapshot. Use a private local directory.";

fn read_text(flags: &BTreeMap<&str, &str>) -> R<String> {
    let text = match (flags.get("--text"), flags.contains_key("--stdin")) {
        (Some(text), false) => (*text).to_owned(),
        (None, true) => {
            let mut buf = Vec::new();
            io::stdin()
                .lock()
                .take(MAX_RECORD_BYTES as u64 + 1)
                .read_to_end(&mut buf)
                .map_err(|e| e.to_string())?;
            if buf.len() > MAX_RECORD_BYTES {
                return Err("stdin record exceeds 64 KiB".into());
            }
            String::from_utf8(buf).map_err(|_| "stdin must be UTF-8".to_owned())?
        }
        _ => return Err("choose exactly one of --text and --stdin".into()),
    };
    if text.is_empty() || text.len() > MAX_RECORD_BYTES {
        return Err("record must contain 1..65536 UTF-8 bytes".into());
    }
    Ok(text)
}

fn path(s: &str) -> R<&Path> {
    if s.is_empty() || s.starts_with(r"\\") || s.starts_with("//") {
        return Err("expected an explicit local file path; UNC/device paths not supported".into());
    }
    Ok(Path::new(s))
}

fn load(s: &str) -> R<LocalMemory> {
    let path = path(s)?;
    let meta = std::fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > MAX_SNAPSHOT_BYTES {
        return Err("snapshot must be a bounded regular file, not a link or directory".into());
    }
    let file = File::open(path).map_err(|e| e.to_string())?;
    LocalMemory::read_from(BufReader::new(file)).map_err(|e| e.to_string())
}

fn save(store: &LocalMemory, s: &str) -> R<()> {
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options
        .open(path(s)?)
        .map_err(|e| format!("cannot create new snapshot: {e}"))?;
    let mut out = BufWriter::new(file);
    store
        .write_to(&mut out)
        .and_then(|_| out.flush())
        .and_then(|_| out.get_ref().sync_all())
        .map_err(|e| format!("new snapshot write failed; discard the incomplete destination: {e}"))
}

fn metadata_json(m: &MemoryMetadata) -> String {
    fn opt(s: Option<&str>) -> String {
        s.map_or_else(|| "null".to_owned(), q)
    }
    format!(
        r#""project":{},"session":{},"kind":{},"source":{},"revision":{}"#,
        q(&m.scope.project),
        q(&m.scope.session),
        opt(m.kind.as_deref()),
        opt(m.source.as_deref()),
        opt(m.revision.as_deref())
    )
}

fn number(s: &str) -> R<u64> {
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        s.parse().map_err(|_| "decimal integer exceeds u64".into())
    } else {
        Err("expected unsigned decimal integer".into())
    }
}

pub(super) fn run(args: &[String]) -> R<()> {
    let mut out = io::stdout().lock();
    let mut args = args.iter().map(String::as_str);
    let Some(op) = args.next() else {
        return writeln!(out, "{HELP}").map_err(|e| e.to_string());
    };
    if matches!(op, "-h" | "--help" | "help") && args.len() == 0 {
        return writeln!(out, "{HELP}").map_err(|e| e.to_string());
    }
    if !matches!(
        op,
        "init" | "add" | "edit" | "delete" | "list" | "get" | "search"
    ) {
        return Err("unknown memory operation; see ns memory --help".into());
    }
    let mut flags = BTreeMap::new();
    while let Some(k) = args.next() {
        let allowed = match k {
            "--out" => matches!(op, "init" | "add" | "edit" | "delete"),
            "--store" | "--project" | "--session" => op != "init",
            "--id" => matches!(op, "add" | "edit" | "delete" | "get"),
            "--text" | "--stdin" => matches!(op, "add" | "edit"),
            "--kind" | "--source" | "--revision" => matches!(op, "add" | "list" | "search"),
            "--query" => op == "search",
            "--limit" => matches!(op, "list" | "search"),
            "--after" => op == "list",
            _ => false,
        };
        if !allowed || flags.contains_key(k) {
            return Err(
                "unknown, duplicate or inapplicable memory option; see ns memory --help".into(),
            );
        }
        let v = if k == "--stdin" {
            ""
        } else {
            args.next().ok_or_else(|| format!("{k} requires a value"))?
        };
        flags.insert(k, v);
    }
    let req = |k: &str| flags.get(k).copied().ok_or_else(|| format!("{k} required"));
    if op == "init" {
        save(&LocalMemory::default(), req("--out")?)?;
        return writeln!(out, r#"{{"operation":"init"}}"#).map_err(|e| e.to_string());
    }
    let scope = MemoryScope {
        project: req("--project")?.into(),
        session: req("--session")?.into(),
    };
    let selected = MemoryFilter {
        scope: Some(scope.clone()),
        kind: flags.get("--kind").map(|v| (*v).to_owned()),
        source: flags.get("--source").map(|v| (*v).to_owned()),
        revision: flags.get("--revision").map(|v| (*v).to_owned()),
    };
    selected.validate().map_err(|e| e.to_string())?;
    let filter = if op == "add" {
        // Check index admission against the entire scope, not only the new record's labels.
        MemoryFilter {
            scope: Some(scope.clone()),
            ..Default::default()
        }
    } else {
        selected.clone()
    };
    let id = if matches!(op, "add" | "edit" | "delete" | "get") {
        number(req("--id")?)?
    } else {
        0
    };
    let limit = flags
        .get("--limit")
        .map(|v| number(v))
        .transpose()?
        .unwrap_or(10);
    if !(1..=MAX_HITS as u64).contains(&limit) {
        return Err("limit must be 1..64".into());
    }
    let after = flags.get("--after").map(|v| number(v)).transpose()?;
    let query = if op == "search" {
        let q = req("--query")?;
        if q.trim().is_empty() || q.len() > MAX_QUERY_BYTES {
            return Err("query must be nonempty and at most 1024 UTF-8 bytes".into());
        }
        Some(q)
    } else {
        None
    };
    let dest = if matches!(op, "add" | "edit" | "delete") {
        Some(req("--out")?)
    } else {
        None
    };
    let mut memory = load(req("--store")?)?;
    memory.enable_bm25(filter).map_err(|e| e.to_string())?;
    let result = match op {
        "add" => {
            memory
                .insert_scoped(
                    id,
                    &read_text(&flags)?,
                    MemoryMetadata {
                        scope,
                        kind: selected.kind,
                        source: selected.source,
                        revision: selected.revision,
                    },
                )
                .map_err(|_| {
                    "cannot add record: invalid, unavailable ID, or memory budget exceeded"
                        .to_owned()
                })?;
            format!(r#"{{"operation":"add","id":"{id}"}}"#)
        }
        "get" | "edit" | "delete" => {
            let record = memory
                .inspect()
                .find(|r| r.id == id)
                .ok_or("no such record in this scope")?;
            let metadata = record.metadata.ok_or("record outside selected scope")?;
            if op == "get" {
                format!(
                    r#"{{"id":"{id}","text":{},{}}}"#,
                    q(record.text),
                    metadata_json(metadata)
                )
            } else {
                if op == "edit" {
                    let metadata = metadata.clone();
                    memory
                        .replace(id, &read_text(&flags)?, Some(metadata))
                        .map_err(|e| e.to_string())?;
                } else {
                    memory.remove(id).ok_or("record no longer available")?;
                }
                format!(r#"{{"operation":"{op}","id":"{id}"}}"#)
            }
        }
        "list" => {
            let rows: Vec<_> = memory
                .inspect()
                .filter(|r| after.is_none_or(|n| r.id > n))
                .take(limit as usize)
                .filter_map(|r| {
                    r.metadata.map(|m| {
                        format!(
                            r#"{{"id":"{}","text_bytes":{},{}}}"#,
                            r.id,
                            r.text.len(),
                            metadata_json(m)
                        )
                    })
                })
                .collect();
            format!(r#"{{"records":[{}]}}"#, rows.join(","))
        }
        "search" => {
            let hits = memory
                .search_bm25(query.ok_or("missing query")?, limit as usize)
                .map_err(|e| e.to_string())?;
            let rows: Vec<_> = hits
                .into_iter()
                .map(|h| {
                    format!(
                        r#"{{"id":"{}","score":{},"matched_terms":{}}}"#,
                        h.id, h.score, h.matched_terms
                    )
                })
                .collect();
            format!(r#"{{"hits":[{}]}}"#, rows.join(","))
        }
        _ => return Err("unsupported memory operation".into()),
    };
    if let Some(new) = dest {
        save(&memory, new)?;
    }
    writeln!(out, "{result}").map_err(|e| e.to_string())
}
