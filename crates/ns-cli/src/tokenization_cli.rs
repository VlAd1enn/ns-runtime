//! Bounded, native resident-tokenizer client (no generation session).
use super::{ConnectionConfig, R, connection_config, q, request};
use ns_core::JsonValue as J;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Read, Write};

const TEXT: usize = 16 * 1024;
const IDS: usize = 4096;
const IDS_INPUT: usize = 64 * 1024;
const DECODED: usize = 64 * 1024;
const WIRE: usize = 512 * 1024;

#[derive(Default)]
struct Options {
    addr: Option<String>,
    model: Option<String>,
    source: Option<String>,
    json: bool,
    skip_special: bool,
}

fn set(slot: &mut Option<String>, value: String) -> R<()> {
    if slot.is_some() {
        return Err(
            "duplicate option or more than one explicit input; use one quoted argument".into(),
        );
    }
    *slot = Some(value);
    Ok(())
}
fn parse(cmd: &str, args: &[String]) -> R<Options> {
    let mut o = Options::default();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--addr" => set(
                &mut o.addr,
                it.next().ok_or("--addr requires IP:PORT")?.clone(),
            )?,
            "--model" => {
                let name = it.next().ok_or("--model requires alias")?;
                if name.trim().is_empty() || name.len() > 1024 {
                    return Err("model alias must be nonblank and at most 1024 UTF-8 bytes".into());
                }
                set(&mut o.model, name.clone())?;
            }
            "--json" if !o.json => o.json = true,
            "--skip-special" if cmd == "detokenize" && !o.skip_special => o.skip_special = true,
            "--text" if cmd == "tokenize" => {
                set(
                    &mut o.source,
                    it.next().ok_or("--text requires one value")?.clone(),
                )?;
            }
            "--ids" if cmd == "detokenize" => {
                set(
                    &mut o.source,
                    it.next().ok_or("--ids requires one value")?.clone(),
                )?;
            }
            "--" => {
                for literal in it {
                    set(&mut o.source, literal.clone())?;
                }
                break;
            }
            flag if flag.starts_with('-') => {
                return Err("unknown, duplicate or inapplicable tokenizer option; use -- before literal input".into());
            }
            _ => set(&mut o.source, arg.clone())?,
        }
    }
    Ok(o)
}

fn read_input(source: Option<String>, bound: usize) -> R<String> {
    let value = if let Some(text) = source {
        // Explicit input takes precedence. Do not mix it with redirected
        // stdin or append an implicit newline to model tokenizer data.
        text
    } else {
        if io::stdin().is_terminal() {
            return Err("provide a quoted input argument or pipe UTF-8 input to stdin".into());
        }
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .take((bound + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > bound {
            return Err("tokenizer input exceeds byte limit".into());
        }
        String::from_utf8(bytes).map_err(|_| "tokenizer stdin must be UTF-8")?
    };
    if value.is_empty() || value.len() > bound {
        return Err(format!(
            "tokenizer input must contain 1..{bound} UTF-8 bytes"
        ));
    }
    Ok(value)
}
fn token_id(j: &J) -> R<u32> {
    match j {
        J::Int(n) => {
            u32::try_from(*n).map_err(|_| "token IDs must be unsigned 32-bit integers".into())
        }
        _ => Err("token IDs must be unsigned 32-bit integer lexemes".into()),
    }
}
fn decode_ids(input: &str) -> R<Vec<u32>> {
    let input = input.trim();
    if input.starts_with('[') {
        let obj =
            J::parse_integral_unique(input).map_err(|_| "invalid integer JSON token array")?;
        let ids = obj
            .as_array()
            .filter(|a| !a.is_empty() && a.len() <= IDS)
            .ok_or("provide 1..4096 token IDs")?;
        return ids.iter().map(token_id).collect();
    }
    let mut parsed = Vec::new();
    for word in input.split(',') {
        let word = word.trim();
        if word.is_empty() || !word.bytes().all(|b| b.is_ascii_digit()) {
            return Err(
                "expected comma-separated unsigned decimal IDs or a JSON integer array".into(),
            );
        }
        if parsed.len() == IDS {
            return Err("provide at most 4096 token IDs".into());
        }
        parsed.push(
            word.parse::<u32>()
                .map_err(|_| "token ID outside unsigned 32-bit range")?,
        );
    }
    Ok(parsed)
}
fn ids_json(ids: &[u32]) -> String {
    let mut value = String::from("[");
    for (i, id) in ids.iter().enumerate() {
        if i != 0 {
            value.push(',');
        }
        let _ = write!(value, "{id}");
    }
    value.push(']');
    value
}
fn safe_json_string(text: &str) -> String {
    // The usual JSON escaping covers C0; also escape remaining literal
    // Unicode controls so JSON is safe to inspect in a terminal.
    let mut result = String::new();
    for ch in q(text).chars() {
        if ch.is_control() {
            let _ = write!(result, "\\u{:04x}", u32::from(ch));
        } else {
            result.push(ch);
        }
    }
    result
}
fn count(v: &J) -> R<usize> {
    match v.get("count") {
        Some(J::Int(n)) => usize::try_from(*n)
            .ok()
            .filter(|n| *n <= IDS)
            .ok_or_else(|| "invalid tokenizer response count".into()),
        _ => Err("missing or noninteger tokenizer response count".into()),
    }
}
fn output(value: &J, cmd: &str, alias: Option<&str>, ids_submitted: usize, json: bool) -> R<()> {
    let expected_object = if cmd == "tokenize" {
        "ns.tokens"
    } else {
        "ns.text"
    };
    if value.get("object").and_then(J::as_str) != Some(expected_object) {
        return Err("unexpected tokenizer response object".into());
    }
    let model = value
        .get("model")
        .and_then(J::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= 1024)
        .ok_or("invalid tokenizer response model alias")?;
    if alias.is_some_and(|alias| alias != model) {
        return Err("tokenizer returned a different model alias".into());
    }
    let n = count(value)?;
    let mut out = io::stdout().lock();
    if cmd == "tokenize" {
        let ids = value
            .get("ids")
            .and_then(J::as_array)
            .filter(|a| a.len() == n)
            .ok_or("inconsistent tokenizer response IDs")?;
        let ids: Vec<_> = ids.iter().map(token_id).collect::<R<_>>()?;
        let list = ids_json(&ids);
        if json {
            writeln!(
                out,
                r#"{{"object":"ns.tokens","model":{},"count":{n},"ids":{list}}}"#,
                safe_json_string(model)
            )
        } else {
            // A plain JSON integer array composes with ns detokenize on stdin.
            writeln!(out, "{list}")
        }
        .map_err(|e| e.to_string())?;
    } else {
        if n != ids_submitted {
            return Err("tokenizer returned a different ID count".into());
        }
        let text = value
            .get("text")
            .and_then(J::as_str)
            .filter(|s| s.len() <= DECODED)
            .ok_or("missing or oversized decoded text")?;
        if json {
            writeln!(
                out,
                r#"{{"object":"ns.text","model":{},"count":{n},"text":{}}}"#,
                safe_json_string(model),
                safe_json_string(text)
            )
            .map_err(|e| e.to_string())?;
        } else {
            // Preserve exact decoded UTF-8 bytes in a pipe/file. Refuse raw
            // terminal controls beyond LF/TAB rather than interpreting them.
            if out.is_terminal()
                && text
                    .chars()
                    .any(|c| c.is_control() && c != '\n' && c != '\t')
            {
                return Err("decoded text contains terminal control characters; use --json or redirect stdout".into());
            }
            out.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
            out.flush().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub(super) fn run(cmd: &str, args: &[String]) -> R<()> {
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        if cmd == "tokenize" {
            println!(
                "ns tokenize [--addr IP:PORT] [--model ALIAS] [--json] [--text TEXT | TEXT]\nOmit text to read exact UTF-8 stdin. Default output is a JSON integer array."
            );
        } else {
            println!(
                "ns detokenize [--addr IP:PORT] [--model ALIAS] [--json] [--skip-special] [--ids IDS | IDS]\nIDS is a comma-separated decimal list or JSON integer array; omit to read stdin. Default output is exact decoded text."
            );
        }
        return Ok(());
    }
    let options = parse(cmd, args)?;
    let ConnectionConfig { addr, .. } = connection_config(options.addr.as_deref())?;
    let model = options.model.as_deref();
    let alias = model.map_or_else(String::new, |m| format!(r#""model":{},"#, q(m)));
    let (path, body, ids_submitted) = if cmd == "tokenize" {
        let text = read_input(options.source, TEXT)?;
        (
            "/v1/tokenize",
            format!(r#"{{{alias}"text":{}}}"#, q(&text)),
            0,
        )
    } else {
        let ids = decode_ids(&read_input(options.source, IDS_INPUT)?)?;
        (
            "/v1/detokenize",
            format!(
                r#"{{{alias}"ids":{},"skip_special":{}}}"#,
                ids_json(&ids),
                options.skip_special
            ),
            ids.len(),
        )
    };
    let response = request(addr, "POST", path, &body)?;
    if response.mime != "application/json" {
        return Err("tokenizer endpoint did not return JSON".into());
    }
    let raw = response.body()?;
    if raw.len() > WIRE {
        return Err("tokenizer response exceeds wire limit".into());
    }
    let value = J::parse_integral_unique(&raw)
        .map_err(|_| "invalid or ambiguous tokenizer JSON response")?;
    output(&value, cmd, model, ids_submitted, options.json)
}
