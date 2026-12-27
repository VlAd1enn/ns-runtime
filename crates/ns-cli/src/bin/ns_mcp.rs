//! Local stdio adapter for pinned legacy and stateless MCP protocol subsets.
//! No daemon process is launched and no model weights are loaded by this program.
#[path = "../local_auth.rs"]
mod local_auth;

use ns_core::{JsonValue as J, json_escape};
use std::io::{self, BufRead, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const FRAME: usize = 32 * 1024;
const HEAD: usize = 8 * 1024;
const BODY: usize = 64 * 1024;
const REV: &str = "2025-11-25";
const MODERN_REV: &str = "2026-07-28";
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
const META_CLIENT_INFO: &str = "io.modelcontextprotocol/clientInfo";
const MODELS: &str = r#"{"name":"ns_models","description":"List resident model identifiers from the configured local Neural Systems daemon.","inputSchema":{"type":"object","properties":{},"additionalProperties":false}}"#;
const GENERATE: &str = r#"{"name":"ns_generate","description":"Generate a single non-streaming response with the named resident model. Prompt is limited to 4096 UTF-8 bytes.","inputSchema":{"type":"object","properties":{"model":{"type":"string","minLength":1,"maxLength":256},"prompt":{"type":"string","minLength":1,"maxLength":4096},"max_tokens":{"type":"integer","minimum":1,"maximum":64}},"required":["model","prompt","max_tokens"],"additionalProperties":false}}"#;

#[derive(Clone, Copy)]
enum Protocol {
    Legacy,
    Modern,
}

#[derive(Clone, Copy)]
struct Config {
    port: u16,
    generate: bool,
    protocol: Protocol,
}

fn config() -> Option<Config> {
    let mut args = std::env::args().skip(1);
    let mut port = None;
    let mut generate = false;
    let mut protocol = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" if port.is_none() => {
                port = Some(args.next()?.parse::<u16>().ok().filter(|v| *v != 0)?)
            }
            "--allow-generate" if !generate => generate = true,
            "--protocol" if protocol.is_none() => {
                protocol = Some(match args.next()?.as_str() {
                    REV => Protocol::Legacy,
                    MODERN_REV => Protocol::Modern,
                    _ => return None,
                });
            }
            _ => return None,
        }
    }
    Some(Config {
        port: port.unwrap_or(8080),
        generate,
        protocol: protocol.unwrap_or(Protocol::Legacy),
    })
}

fn quote(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}
fn err(id: &str, code: i32, msg: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":{code},"message":{}}}}}"#,
        quote(msg)
    )
}
fn invalid_id_error(cfg: Config, code: i32, msg: &str) -> String {
    match cfg.protocol {
        Protocol::Legacy => err("null", code, msg),
        Protocol::Modern => format!(
            r#"{{"jsonrpc":"2.0","error":{{"code":{code},"message":{}}}}}"#,
            quote(msg)
        ),
    }
}

// All fields below are assembled from fixed keys and appropriately escaped
// values. Modern response metadata is per response, never a handshake.
fn complete_result(cfg: Config, fields: &str) -> String {
    match cfg.protocol {
        Protocol::Legacy => format!("{{{fields}}}"),
        Protocol::Modern => {
            let separator = if fields.is_empty() { "" } else { "," };
            format!(
                r#"{{"resultType":"complete","_meta":{{"io.modelcontextprotocol/serverInfo":{{"name":"neural-systems-mcp","version":"{}"}}}}{separator}{fields}}}"#,
                env!("CARGO_PKG_VERSION")
            )
        }
    }
}
fn text_result(cfg: Config, text: &str, failed: bool) -> String {
    complete_result(
        cfg,
        &format!(
            r#""content":[{{"type":"text","text":{}}}],"isError":{failed}"#,
            quote(text)
        ),
    )
}
fn unsupported_version(id: &str, requested: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":-32022,"message":"Unsupported protocol version","data":{{"supported":["{MODERN_REV}"],"requested":{}}}}}}}"#,
        quote(requested)
    )
}
fn field<'a>(j: &'a J, k: &str) -> Option<&'a str> {
    j.get(k)?.as_str()
}
fn keys(j: &J, allowed: &[&str]) -> bool {
    j.as_object()
        .is_some_and(|o| o.keys().all(|k| allowed.contains(&k.as_str())))
}

// The route and method come only from the fixed call sites below. No names are resolved,
// no proxies, redirects or user-provided headers/URIs are supported.
// Only the validated local NS_API_KEY can supply a Bearer credential.
fn local_http(port: u16, route: &str, post: Option<String>) -> Result<J, &'static str> {
    let auth = local_auth::authorization_header()?;
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let end = Instant::now() + Duration::from_secs(30);
    let remaining = || {
        end.checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or("local daemon timed out")
    };
    let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .map_err(|_| "local daemon unavailable")?;
    let method = if post.is_some() { "POST" } else { "GET" };
    let body = post.as_deref().unwrap_or("");
    let request = format!(
        "{method} {route} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth}\r\n{body}",
        body.len()
    );
    let mut pending = request.as_bytes();
    while !pending.is_empty() {
        sock.set_write_timeout(Some(remaining()?))
            .map_err(|_| "local write timeout unavailable")?;
        let n = sock
            .write(pending)
            .map_err(|_| "local daemon write failed")?;
        if n == 0 {
            return Err("local daemon disconnected");
        }
        pending = &pending[n..];
    }
    let mut raw = Vec::new();
    let mut block = [0; 4096];
    let mut boundary = None;
    loop {
        sock.set_read_timeout(Some(remaining()?))
            .map_err(|_| "local read timeout unavailable")?;
        let n = sock
            .read(&mut block)
            .map_err(|_| "local daemon read failed or timed out")?;
        if n == 0 {
            break;
        }
        if raw.len() + n > HEAD + BODY {
            return Err("local daemon response too large");
        }
        let start = raw.len().saturating_sub(3);
        raw.extend_from_slice(&block[..n]);
        if boundary.is_none() {
            boundary = raw[start..]
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| start + i + 4);
            if boundary.unwrap_or(raw.len()) > HEAD {
                return Err("local daemon headers too large");
            }
        }
    }
    let boundary = boundary.ok_or("incomplete local daemon response")?;
    let headers =
        std::str::from_utf8(&raw[..boundary - 4]).map_err(|_| "invalid local daemon headers")?;
    let mut lines = headers.split("\r\n");
    let mut status = lines.next().unwrap_or("").split_ascii_whitespace();
    if status.next() != Some("HTTP/1.1") || status.next() != Some("200") {
        return Err("local daemon did not return HTTP 200");
    }
    let mut length = None;
    let mut json = false;
    for line in lines {
        let (key, value) = line.split_once(':').ok_or("invalid local daemon header")?;
        if key.eq_ignore_ascii_case("Content-Length") {
            if length.is_some() {
                return Err("duplicate local response length");
            }
            length = Some(
                value
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid local response length")?,
            );
        } else if key.eq_ignore_ascii_case("Transfer-Encoding") {
            return Err("unsupported local response transfer encoding");
        } else if key.eq_ignore_ascii_case("Content-Type") {
            if json
                || !value
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            {
                return Err("invalid local response content type");
            }
            json = true;
        }
    }
    let payload = &raw[boundary..];
    if !json || length != Some(payload.len()) || payload.len() > BODY {
        return Err("invalid local daemon payload");
    }
    let s = std::str::from_utf8(payload).map_err(|_| "invalid local daemon UTF-8")?;
    J::parse(s).map_err(|_| "invalid local daemon JSON")
}

fn models(cfg: Config) -> Result<String, &'static str> {
    let j = local_http(cfg.port, "/v1/models", None)?;
    if field(&j, "object") != Some("list") {
        return Err("invalid model catalog");
    }
    let list = j
        .get("data")
        .and_then(J::as_array)
        .ok_or("invalid model catalog")?;
    let mut names = Vec::new();
    for m in list {
        let id = field(m, "id")
            .filter(|s| !s.is_empty() && s.len() <= 256)
            .ok_or("invalid resident model identifier")?;
        names.push(quote(id));
    }
    Ok(format!("[{}]", names.join(",")))
}
fn generate(
    cfg: Config,
    model: &str,
    prompt: &str,
    max_tokens: i64,
) -> Result<String, &'static str> {
    let body = format!(
        r#"{{"model":{},"messages":[{{"role":"user","content":{}}}],"max_tokens":{max_tokens},"temperature":0,"stream":false}}"#,
        quote(model),
        quote(prompt)
    );
    let j = local_http(cfg.port, "/v1/chat/completions", Some(body))?;
    if field(&j, "object") != Some("chat.completion") || field(&j, "model") != Some(model) {
        return Err("unexpected completion model or type");
    }
    let usage = j
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(J::as_i64);
    if !usage.is_some_and(|n| (0..=max_tokens).contains(&n)) {
        return Err("invalid completion token accounting");
    }
    let [c] = j
        .get("choices")
        .and_then(J::as_array)
        .ok_or("invalid completion choices")?
    else {
        return Err("expected one completion");
    };
    if !matches!(field(c, "finish_reason"), Some("stop" | "length")) {
        return Err("generation did not finish normally");
    }
    let message = c.get("message").ok_or("missing completion message")?;
    if field(message, "role") != Some("assistant") {
        return Err("invalid completion role");
    }
    field(message, "content")
        .map(str::to_owned)
        .ok_or("missing completion text")
}

#[derive(PartialEq)]
enum Phase {
    New,
    Waiting,
    Ready,
}
type Fault = (i32, &'static str);
const PARAMS: Fault = (-32602, "Invalid parameters");
fn call(cfg: Config, p: &J) -> Result<String, Fault> {
    if !keys(p, &["name", "arguments", "_meta"]) {
        return Err(PARAMS);
    }
    let empty = J::Object(Default::default());
    let a = p.get("arguments").unwrap_or(&empty);
    let outcome = match field(p, "name").ok_or(PARAMS)? {
        "ns_models" => {
            if !keys(a, &[]) {
                return Err(PARAMS);
            }
            models(cfg)
        }
        "ns_generate" if cfg.generate => {
            if !keys(a, &["model", "prompt", "max_tokens"]) {
                return Err(PARAMS);
            }
            let model = field(a, "model")
                .filter(|s| !s.trim().is_empty() && s.len() <= 256)
                .ok_or(PARAMS)?;
            let prompt = field(a, "prompt")
                .filter(|s| !s.trim().is_empty() && s.len() <= 4096)
                .ok_or(PARAMS)?;
            let Some(J::Int(max)) = a.get("max_tokens") else {
                return Err(PARAMS);
            };
            if !(1..=64).contains(max) {
                return Err(PARAMS);
            }
            generate(cfg, model, prompt, *max)
        }
        _ => return Err((-32602, "Unknown or disabled tool")),
    };
    Ok(match outcome {
        Ok(t) => text_result(cfg, &t, false),
        Err(t) => text_result(cfg, t, true),
    })
}
fn list_tools(cfg: Config, p: &J) -> Result<String, Fault> {
    if !keys(p, &["_meta"]) {
        return Err(PARAMS);
    }
    let opt = if cfg.generate {
        format!(",{GENERATE}")
    } else {
        String::new()
    };
    // Permission-based configuration is private. Do not retain a tool
    // catalog across processes/credential contexts; no pagination needed.
    let cache = match cfg.protocol {
        Protocol::Legacy => "",
        Protocol::Modern => r#","ttlMs":0,"cacheScope":"private""#,
    };
    Ok(complete_result(
        cfg,
        &format!(r#""tools":[{MODELS}{opt}]{cache}"#),
    ))
}
fn request(cfg: Config, phase: &mut Phase, m: &str, p: &J) -> Result<String, Fault> {
    match m {
        "initialize" if *phase == Phase::New => {
            let client = p.get("clientInfo").ok_or(PARAMS)?;
            if field(client, "name").is_none()
                || field(client, "version").is_none()
                || field(p, "protocolVersion").is_none()
                || !p
                    .get("capabilities")
                    .is_some_and(|j| j.as_object().is_some())
            {
                return Err(PARAMS);
            }
            *phase = Phase::Waiting;
            Ok(format!(
                r#"{{"protocolVersion":"{REV}","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"neural-systems-mcp","version":"{}"}}}}"#,
                env!("CARGO_PKG_VERSION")
            ))
        }
        "initialize" => Err((-32600, "Already initialized")),
        "ping" => Ok("{}".into()),
        "tools/list" | "tools/call" if *phase != Phase::Ready => {
            Err((-32002, "Server not initialized"))
        }
        "tools/list" => list_tools(cfg, p),
        "tools/call" => call(cfg, p),
        _ => Err((-32601, "Method not found")),
    }
}

// Unlike the legacy lifecycle, this path never reads or changes Phase.
// Validate the envelope of EVERY request before any local daemon access.
fn modern_version(p: &J) -> Result<&str, Fault> {
    let meta = p.get("_meta").ok_or(PARAMS)?;
    let version = field(meta, META_VERSION).ok_or(PARAMS)?;
    if !meta
        .get(META_CAPABILITIES)
        .is_some_and(|j| j.as_object().is_some())
        || meta.get(META_CLIENT_INFO).is_some_and(|client| {
            field(client, "name").is_none() || field(client, "version").is_none()
        })
    {
        return Err(PARAMS);
    }
    Ok(version)
}

fn modern_request(cfg: Config, m: &str, p: &J) -> Result<String, Fault> {
    match m {
        "server/discover" if keys(p, &["_meta"]) => Ok(complete_result(
            cfg,
            &format!(
                r#""supportedVersions":["{MODERN_REV}"],"capabilities":{{"tools":{{"listChanged":false}}}},"ttlMs":0,"cacheScope":"private""#
            ),
        )),
        "ping" if keys(p, &["_meta"]) => Ok(complete_result(cfg, "")),
        "server/discover" | "ping" => Err(PARAMS),
        "tools/list" => list_tools(cfg, p),
        "tools/call" => call(cfg, p),
        _ => Err((-32601, "Method not found")),
    }
}

fn dispatch(cfg: Config, phase: &mut Phase, input: &[u8]) -> Option<String> {
    let Some(j) = std::str::from_utf8(input)
        .ok()
        .and_then(|s| J::parse(s).ok())
    else {
        return Some(invalid_id_error(cfg, -32700, "Parse error"));
    };
    let id = match j.get("id") {
        Some(J::String(s)) => Some(quote(s)),
        Some(J::Int(n)) => Some(n.to_string()),
        None => None,
        _ => return Some(invalid_id_error(cfg, -32600, "Invalid request identifier")),
    };
    let Some(method) = field(&j, "method").filter(|_| {
        field(&j, "jsonrpc") == Some("2.0") && j.get("result").is_none() && j.get("error").is_none()
    }) else {
        return Some(match id.as_deref() {
            Some(id) => err(id, -32600, "Invalid request"),
            None => invalid_id_error(cfg, -32600, "Invalid request"),
        });
    };
    let empty = J::Object(Default::default());
    let p = j.get("params").unwrap_or(&empty);
    let valid_params =
        p.as_object().is_some() && p.get("_meta").is_none_or(|j| j.as_object().is_some());
    let Some(id) = id else {
        if matches!(cfg.protocol, Protocol::Legacy)
            && valid_params
            && method == "notifications/initialized"
            && *phase == Phase::Waiting
        {
            *phase = Phase::Ready;
        }
        return None;
    };
    if !valid_params {
        return Some(err(&id, -32602, "Invalid parameters"));
    }
    let result = match cfg.protocol {
        Protocol::Legacy => request(cfg, phase, method, p),
        Protocol::Modern => {
            if method == "initialize" {
                return Some(err(
                    &id,
                    -32601,
                    "This adapter is configured for MCP 2026-07-28; use server/discover",
                ));
            }
            match modern_version(p) {
                Ok(version) if version == MODERN_REV => modern_request(cfg, method, p),
                Ok(version) => return Some(unsupported_version(&id, version)),
                Err(fault) => Err(fault),
            }
        }
    };
    Some(match result {
        Ok(result) => format!(r#"{{"jsonrpc":"2.0","id":{id},"result":{result}}}"#),
        Err((code, msg)) => err(&id, code, msg),
    })
}

fn serve(cfg: Config, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let mut phase = Phase::New;
    let mut frame = Vec::new();
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            if !frame.is_empty() {
                writeln!(
                    output,
                    "{}",
                    invalid_id_error(cfg, -32700, "Missing newline delimiter")
                )?;
            }
            return Ok(());
        }
        let newline = buf.iter().position(|b| *b == b'\n');
        let n = newline.unwrap_or(buf.len());
        // Fail closed rather than buffering or draining an arbitrarily large unterminated frame.
        if frame.len() + n > FRAME {
            writeln!(
                output,
                "{}",
                invalid_id_error(cfg, -32600, "Frame exceeds 32 KiB")
            )?;
            return Ok(());
        }
        frame.extend_from_slice(&buf[..n]);
        input.consume(n + usize::from(newline.is_some()));
        if newline.is_some() {
            if let Some(reply) = dispatch(cfg, &mut phase, &frame) {
                writeln!(output, "{reply}")?;
                output.flush()?;
            }
            frame.clear();
        }
    }
}

fn main() -> ExitCode {
    let Some(cfg) = config() else {
        eprintln!(
            "usage: ns_mcp [--port 1..65535] [--allow-generate] [--protocol {REV}|{MODERN_REV}]"
        );
        return ExitCode::from(2);
    };
    match serve(cfg, io::stdin().lock(), io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(_) => {
            eprintln!("MCP stdio I/O failed");
            ExitCode::FAILURE
        }
    }
}
