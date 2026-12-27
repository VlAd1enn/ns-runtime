//! ACP v1 stdio interoperability subset for a trusted local Neural Systems daemon.
//! Only model-backed conversation, no filesystem, subprocesses or external URLs.
#[path = "../local_auth.rs"]
mod local_auth;

use ns_core::{JsonValue as J, json_escape};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::Path;
use std::process::ExitCode;
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const FRAME: usize = 32 * 1024;
const HEAD: usize = 8 * 1024;
const BODY: usize = 64 * 1024;
const WIRE: usize = 256 * 1024;
const MAX_PROMPT: usize = 4096;
const MAX_TEXT: usize = 8192;
const MAX_SESSIONS: usize = 4;
type Fault = (i32, &'static str);
const PARAMS: Fault = (-32602, "Invalid or unsupported parameters");
const MISSING: Fault = (-32002, "Unknown session");
const BUSY: Fault = (-32603, "Another turn is active");
const DAEMON: Fault = (-32603, "Local daemon operation failed or outcome unknown");

#[derive(Clone, Copy)]
struct Config {
    port: u16,
    max_tokens: usize,
}

fn config() -> Option<Config> {
    let mut args = std::env::args().skip(1);
    let mut port = None;
    let mut limit = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" if port.is_none() => {
                port = Some(args.next()?.parse::<u16>().ok().filter(|v| *v != 0)?);
            }
            "--max-tokens" if limit.is_none() => {
                limit = Some(
                    args.next()?
                        .parse::<usize>()
                        .ok()
                        .filter(|v| (1..=64).contains(v))?,
                );
            }
            _ => return None,
        }
    }
    Some(Config {
        port: port.unwrap_or(8080),
        max_tokens: limit.unwrap_or(64),
    })
}

fn quote(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}
fn field<'a>(j: &'a J, k: &str) -> Option<&'a str> {
    j.get(k)?.as_str()
}
fn keys(j: &J, allowed: &[&str]) -> bool {
    j.as_object()
        .is_some_and(|o| o.keys().all(|k| allowed.contains(&k.as_str())))
}
fn valid_meta(j: &J) -> bool {
    j.get("_meta")
        .is_none_or(|v| matches!(v, J::Null | J::Object(_)))
}
fn error(out: &mut impl Write, id: &str, (code, message): Fault) -> io::Result<()> {
    writeln!(
        out,
        r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":{code},"message":{}}}}}"#,
        quote(message)
    )?;
    out.flush()
}
fn reply(out: &mut impl Write, id: &str, result: &str) -> io::Result<()> {
    writeln!(out, r#"{{"jsonrpc":"2.0","id":{id},"result":{result}}}"#)?;
    out.flush()
}

// Bound each LF-delimited line before extending the vector. EOF without LF
// is invalid; never drain an arbitrary stream after an oversized message.
fn line(reader: &mut impl BufRead, limit: usize) -> io::Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    loop {
        let b = reader.fill_buf()?;
        if b.is_empty() {
            if out.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unterminated frame",
            ));
        }
        let end = b.iter().position(|v| *v == b'\n');
        let n = end.map_or(b.len(), |i| i + 1);
        if out.len() + n > limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized frame",
            ));
        }
        out.extend_from_slice(&b[..n]);
        reader.consume(n);
        if end.is_some() {
            return Ok(Some(out));
        }
    }
}

struct DeadlineStream {
    socket: TcpStream,
    deadline: Instant,
}
fn remaining(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|t| !t.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "local timeout"))
}
impl Read for DeadlineStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.socket
            .set_read_timeout(Some(remaining(self.deadline)?))?;
        self.socket.read(buf)
    }
}
struct Response {
    reader: BufReader<DeadlineStream>,
    status: u16,
    mime: String,
    length: Option<usize>,
}

// Only fixed method/path call sites and checked numeric IDs. Numeric IPv4
// loopback, no DNS, redirects, proxies, caller headers or external URLs.
// The only optional credential is the validated local NS_API_KEY.
fn http(
    cfg: Config,
    method: &str,
    path: &str,
    body: &str,
    timeout: Duration,
) -> Result<Response, Fault> {
    let auth = local_auth::authorization_header().map_err(|message| (-32603, message))?;
    let deadline = Instant::now() + timeout;
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, cfg.port));
    let mut sock = TcpStream::connect_timeout(&address, Duration::from_secs(2).min(timeout))
        .map_err(|_| DAEMON)?;
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth}\r\n{body}",
        body.len()
    );
    let mut pending = request.as_bytes();
    while !pending.is_empty() {
        sock.set_write_timeout(Some(remaining(deadline).map_err(|_| DAEMON)?))
            .map_err(|_| DAEMON)?;
        let n = sock.write(pending).map_err(|_| DAEMON)?;
        if n == 0 {
            return Err(DAEMON);
        }
        pending = &pending[n..];
    }
    let mut reader = BufReader::new(DeadlineStream {
        socket: sock,
        deadline,
    });
    let mut header_len = 0;
    let mut next = || -> Result<String, Fault> {
        let bytes = line(&mut reader, HEAD.saturating_sub(header_len))
            .map_err(|_| DAEMON)?
            .ok_or(DAEMON)?;
        header_len += bytes.len();
        let s = std::str::from_utf8(&bytes).map_err(|_| DAEMON)?;
        Ok(s.strip_suffix("\r\n").ok_or(DAEMON)?.to_owned())
    };
    let first = next()?;
    let mut parts = first.split_ascii_whitespace();
    if parts.next() != Some("HTTP/1.1") {
        return Err(DAEMON);
    }
    let status = parts
        .next()
        .and_then(|v| v.parse::<u16>().ok())
        .ok_or(DAEMON)?;
    let mut mime = None;
    let mut length = None;
    loop {
        let row = next()?;
        if row.is_empty() {
            break;
        }
        let (key, value) = row.split_once(':').ok_or(DAEMON)?;
        if key.eq_ignore_ascii_case("Content-Length") {
            if length.is_some() {
                return Err(DAEMON);
            }
            length = Some(
                value
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n <= BODY)
                    .ok_or(DAEMON)?,
            );
        } else if key.eq_ignore_ascii_case("Content-Type") {
            if mime.is_some() {
                return Err(DAEMON);
            }
            mime = Some(
                value
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase(),
            );
        } else if key.eq_ignore_ascii_case("Transfer-Encoding") {
            return Err(DAEMON);
        }
    }
    Ok(Response {
        reader,
        status,
        mime: mime.ok_or(DAEMON)?,
        length,
    })
}
fn json_response(mut response: Response) -> Result<(u16, J), Fault> {
    if response.mime != "application/json" {
        return Err(DAEMON);
    }
    let mut raw = vec![0; response.length.ok_or(DAEMON)?];
    response.reader.read_exact(&mut raw).map_err(|_| DAEMON)?;
    let mut extra = [0];
    if response.reader.read(&mut extra).map_err(|_| DAEMON)? != 0 {
        return Err(DAEMON);
    }
    let value = J::parse(std::str::from_utf8(&raw).map_err(|_| DAEMON)?).map_err(|_| DAEMON)?;
    Ok((response.status, value))
}
fn create(cfg: Config) -> Result<u64, Fault> {
    let (status, obj) = json_response(http(
        cfg,
        "POST",
        "/v1/sessions",
        "{}",
        Duration::from_secs(30),
    )?)?;
    if status != 201 || field(&obj, "object") != Some("session") {
        return Err(DAEMON);
    }
    let id = field(&obj, "id")
        .and_then(|s| s.strip_prefix("s-"))
        .ok_or(DAEMON)?;
    if id.starts_with('0') || !id.bytes().all(|b| b.is_ascii_digit()) {
        return Err(DAEMON);
    }
    id.parse().map_err(|_| DAEMON)
}
fn delete(cfg: Config, id: u64) -> Result<(), Fault> {
    let (status, obj) = json_response(http(
        cfg,
        "DELETE",
        &format!("/v1/sessions/s-{id}"),
        "",
        Duration::from_secs(3),
    )?)?;
    if status == 404
        && field(obj.get("error").unwrap_or(&J::Null), "code") == Some("session_not_found")
    {
        return Ok(());
    }
    if status != 200
        || field(&obj, "id") != Some(&format!("s-{id}"))
        || obj.get("deleted").and_then(J::as_bool) != Some(true)
    {
        return Err(DAEMON);
    }
    Ok(())
}
fn cancel(cfg: Config, id: u64) -> Result<(), Fault> {
    let (status, obj) = json_response(http(
        cfg,
        "POST",
        &format!("/v1/sessions/s-{id}/cancel"),
        "{}",
        Duration::from_secs(3),
    )?)?;
    if status != 200
        || field(&obj, "id") != Some(&format!("s-{id}"))
        || obj.get("cancelled").and_then(J::as_bool).is_none()
    {
        return Err(DAEMON);
    }
    // A false acknowledgement may be a race with completed generation.
    // Only the terminal stream result proves whether this turn cancelled.
    Ok(())
}

#[derive(Clone, Copy)]
enum TurnEnd {
    Complete(usize),
    Cancelled,
}
enum Event {
    Frame(Vec<u8>),
    InputEnd(Option<Fault>),
    Started,
    Delta(String),
    Done(Result<TurnEnd, Fault>),
}

fn stream_turn(
    cfg: Config,
    daemon_id: u64,
    prompt: &str,
    tx: &SyncSender<Event>,
) -> Result<TurnEnd, Fault> {
    let sid = format!("s-{daemon_id}");
    let body = format!(
        r#"{{"prompt":{},"max_tokens":{}}}"#,
        quote(prompt),
        cfg.max_tokens
    );
    let response = http(
        cfg,
        "POST",
        &format!("/v1/sessions/{sid}/stream"),
        &body,
        Duration::from_secs(45),
    )?;
    if response.status != 200 || response.mime != "text/event-stream" || response.length.is_some() {
        // Pre-admission error cannot be reported as a successful turn.
        return Err(DAEMON);
    }
    // Daemon sends SSE headers only after marking the private turn active.
    tx.send(Event::Started).map_err(|_| DAEMON)?;
    let mut reader = response.reader;
    let mut wire = 0;
    let mut text = String::new();
    let mut terminal = None;
    loop {
        let raw = line(&mut reader, BODY).map_err(|_| DAEMON)?.ok_or(DAEMON)?;
        wire += raw.len();
        if wire > WIRE {
            return Err(DAEMON);
        }
        let s = std::str::from_utf8(&raw)
            .map_err(|_| DAEMON)?
            .trim_end_matches(['\r', '\n']);
        if s.is_empty() {
            continue;
        }
        let data = s.strip_prefix("data: ").ok_or(DAEMON)?;
        // The native daemon emits single-data-line SSE events terminated
        // by a blank line. Do not treat a truncated event as committed,
        // especially if a connection closes midway through [DONE].
        let delimiter = line(&mut reader, 2).map_err(|_| DAEMON)?.ok_or(DAEMON)?;
        wire += delimiter.len();
        if wire > WIRE || !matches!(delimiter.as_slice(), b"\n" | b"\r\n") {
            return Err(DAEMON);
        }
        if data == "[DONE]" {
            let count = terminal.ok_or(DAEMON)?;
            return Ok(TurnEnd::Complete(count));
        }
        if terminal.is_some() {
            return Err(DAEMON);
        }
        let obj = J::parse(data).map_err(|_| DAEMON)?;
        if let Some(e) = obj.get("error") {
            return if field(e, "code") == Some("session_cancelled") {
                Ok(TurnEnd::Cancelled)
            } else {
                Err(DAEMON)
            };
        }
        match field(&obj, "object") {
            Some("session.turn.chunk") => {
                if field(&obj, "id") != Some(&sid) {
                    return Err(DAEMON);
                }
                let [choice] = obj.get("choices").and_then(J::as_array).ok_or(DAEMON)? else {
                    return Err(DAEMON);
                };
                let chunk = field(choice.get("delta").ok_or(DAEMON)?, "content").ok_or(DAEMON)?;
                if text.len() + chunk.len() > MAX_TEXT {
                    return Err(DAEMON);
                }
                text.push_str(chunk);
                if !chunk.is_empty() {
                    tx.send(Event::Delta(chunk.to_string()))
                        .map_err(|_| DAEMON)?;
                }
            }
            Some("session.turn.result") => {
                let result = obj.get("result").ok_or(DAEMON)?;
                if field(result, "id") != Some(&sid) || field(result, "text") != Some(&text) {
                    return Err(DAEMON);
                }
                let usage = result.get("usage").ok_or(DAEMON)?;
                let Some(J::Int(count)) = usage.get("completion_tokens") else {
                    return Err(DAEMON);
                };
                terminal = Some(
                    usize::try_from(*count)
                        .ok()
                        .filter(|n| *n <= cfg.max_tokens)
                        .ok_or(DAEMON)?,
                );
            }
            _ => return Err(DAEMON),
        }
    }
}

struct Active {
    rpc_id: String,
    session: String,
    daemon_id: u64,
    serial: u64,
    started: bool,
    cancel_requested: bool,
    cancel_sent: bool,
    close_rpc: Option<String>,
    worker: JoinHandle<()>,
}
impl Active {
    fn signal_if_admitted(&mut self, cfg: Config) {
        if self.started && self.cancel_requested && !self.cancel_sent {
            self.cancel_sent = true;
            // stderr only; actual terminal outcome decides success/cancellation.
            if cancel(cfg, self.daemon_id).is_err() {
                eprintln!("ACP: cancellation not confirmed");
            }
        }
    }
}
struct Agent {
    cfg: Config,
    initialized: bool,
    serial: u64,
    sessions: BTreeMap<String, u64>,
    active: Option<Active>,
}
impl Drop for Agent {
    fn drop(&mut self) {
        // EOF, broken stdout, invalid oversized frame: detach only our own
        // sessions. Delete signals active work; daemon retains lease until done.
        for id in self.sessions.values().copied() {
            if delete(self.cfg, id).is_err() {
                eprintln!("ACP: session cleanup not confirmed");
            }
        }
    }
}
impl Agent {
    fn serial(&mut self) -> Result<u64, Fault> {
        self.serial = self.serial.checked_add(1).ok_or(DAEMON)?;
        Ok(self.serial)
    }
    fn close(&mut self, session: &str) -> Result<(), Fault> {
        let daemon_id = *self.sessions.get(session).ok_or(MISSING)?;
        delete(self.cfg, daemon_id)?;
        self.sessions.remove(session);
        Ok(())
    }
    fn prompt(&mut self, tx: &SyncSender<Event>, rpc_id: &str, p: &J) -> Result<(), Fault> {
        if !keys(p, &["sessionId", "prompt", "_meta"]) {
            return Err(PARAMS);
        }
        if self.active.is_some() {
            return Err(BUSY);
        }
        let session = field(p, "sessionId").ok_or(PARAMS)?.to_string();
        let daemon_id = *self.sessions.get(&session).ok_or(MISSING)?;
        let prompt = text_prompt(p)?;
        let cfg = self.cfg;
        let serial = self.serial()?;
        let tx = tx.clone();
        let worker = thread::Builder::new()
            .name("ns-acp-turn".into())
            .spawn(move || {
                let result = stream_turn(cfg, daemon_id, &prompt, &tx);
                let _ = tx.send(Event::Done(result));
            })
            .map_err(|_| DAEMON)?;
        self.active = Some(Active {
            rpc_id: rpc_id.to_string(),
            session,
            daemon_id,
            serial,
            started: false,
            cancel_requested: false,
            cancel_sent: false,
            close_rpc: None,
            worker,
        });
        Ok(())
    }
    fn request(
        &mut self,
        tx: &SyncSender<Event>,
        rpc_id: &str,
        m: &str,
        p: &J,
    ) -> Result<Option<String>, Fault> {
        if m == "initialize" {
            if self.initialized {
                return Err((-32600, "Already initialized"));
            }
            if !keys(
                p,
                &[
                    "protocolVersion",
                    "clientCapabilities",
                    "clientInfo",
                    "_meta",
                ],
            ) || !matches!(p.get("protocolVersion"), Some(J::Int(n)) if *n > 0 && *n <= i64::from(u16::MAX))
                || p.get("clientCapabilities")
                    .is_some_and(|x| x.as_object().is_none())
                || p.get("clientInfo").is_some_and(|v| {
                    !matches!(v, J::Null)
                        && (field(v, "name").is_none() || field(v, "version").is_none())
                })
            {
                return Err(PARAMS);
            }
            self.initialized = true;
            return Ok(Some(format!(
                r#"{{"protocolVersion":1,"agentCapabilities":{{"loadSession":false,"promptCapabilities":{{"image":false,"audio":false,"embeddedContext":false}},"mcpCapabilities":{{"http":false,"sse":false}},"sessionCapabilities":{{"close":{{}}}}}},"agentInfo":{{"name":"neural-systems-acp","version":"{}"}},"authMethods":[]}}"#,
                env!("CARGO_PKG_VERSION")
            )));
        }
        if !self.initialized {
            return Err((-32600, "Initialize first"));
        }
        match m {
            "session/new" => {
                if !keys(p, &["cwd", "mcpServers", "_meta"])
                    || !field(p, "cwd")
                        .is_some_and(|s| s.len() <= 4096 && Path::new(s).is_absolute())
                    || !p
                        .get("mcpServers")
                        .and_then(J::as_array)
                        .is_some_and(<[J]>::is_empty)
                {
                    return Err(PARAMS);
                }
                if self.active.is_some() {
                    return Err(BUSY);
                }
                if self.sessions.len() >= MAX_SESSIONS {
                    return Err((-32603, "Session capacity reached"));
                }
                let id = format!("acp-{}-{}", std::process::id(), self.serial()?);
                let daemon_id = create(self.cfg)?;
                self.sessions.insert(id.clone(), daemon_id);
                Ok(Some(format!(r#"{{"sessionId":{}}}"#, quote(&id))))
            }
            "session/prompt" => {
                self.prompt(tx, rpc_id, p)?;
                Ok(None)
            }
            "session/close" => {
                if !keys(p, &["sessionId", "_meta"]) {
                    return Err(PARAMS);
                }
                let id = field(p, "sessionId").ok_or(PARAMS)?;
                if let Some(active) = self.active.as_mut() {
                    if active.session != id || active.close_rpc.is_some() {
                        return Err(BUSY);
                    }
                    active.close_rpc = Some(rpc_id.to_string());
                    active.cancel_requested = true;
                    active.signal_if_admitted(self.cfg);
                    return Ok(None);
                }
                self.close(id)?;
                Ok(Some("{}".into()))
            }
            _ => Err((-32601, "Method not found")),
        }
    }
    fn input(
        &mut self,
        tx: &SyncSender<Event>,
        out: &mut impl Write,
        raw: &[u8],
    ) -> io::Result<()> {
        let Some(j) = std::str::from_utf8(raw).ok().and_then(|s| J::parse(s).ok()) else {
            return error(out, "null", (-32700, "Parse error"));
        };
        let id = match j.get("id") {
            Some(J::Int(n)) => Some(n.to_string()),
            Some(J::String(s)) => Some(quote(s)),
            None => None,
            _ => return error(out, "null", (-32600, "Invalid request identifier")),
        };
        let Some(m) = field(&j, "method").filter(|_| {
            field(&j, "jsonrpc") == Some("2.0")
                && j.get("error").is_none()
                && j.get("result").is_none()
        }) else {
            return error(
                out,
                id.as_deref().unwrap_or("null"),
                (-32600, "Invalid request"),
            );
        };
        let empty = J::Object(Default::default());
        let p = j.get("params").unwrap_or(&empty);
        let valid = p.as_object().is_some() && valid_meta(p);
        let Some(id) = id else {
            if self.initialized
                && valid
                && m == "session/cancel"
                && keys(p, &["sessionId", "_meta"])
                && let Some(a) = self.active.as_mut()
                && field(p, "sessionId") == Some(&a.session)
            {
                a.cancel_requested = true;
                a.signal_if_admitted(self.cfg);
            }
            return Ok(());
        };
        if !valid {
            return error(out, &id, PARAMS);
        }
        if self
            .active
            .as_ref()
            .is_some_and(|a| a.rpc_id == id || a.close_rpc.as_ref() == Some(&id))
        {
            return error(out, &id, (-32600, "Request ID already in flight"));
        }
        match self.request(tx, &id, m, p) {
            Ok(Some(result)) => reply(out, &id, &result),
            Ok(None) => Ok(()),
            Err(f) => error(out, &id, f),
        }
    }
    fn done(&mut self, out: &mut impl Write, result: Result<TurnEnd, Fault>) -> io::Result<()> {
        let Some(active) = self.active.take() else {
            return Ok(());
        };
        let worker_ok = active.worker.join().is_ok();
        let outcome = match result {
            Ok(TurnEnd::Complete(n)) if worker_ok => {
                let reason = if n == self.cfg.max_tokens {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                reply(
                    out,
                    &active.rpc_id,
                    &format!(r#"{{"stopReason":"{reason}"}}"#),
                )
            }
            Ok(TurnEnd::Cancelled) if worker_ok && active.cancel_requested => {
                reply(out, &active.rpc_id, r#"{"stopReason":"cancelled"}"#)
            }
            _ => error(out, &active.rpc_id, DAEMON),
        };
        // On unconfirmed state, retire this context rather than retrying a
        // possibly committed turn. No cancelled/failed turn is auto-replayed.
        let retire = !worker_ok
            || result.is_err()
            || matches!(result, Ok(TurnEnd::Cancelled)) && !active.cancel_requested;
        let close_result = if active.close_rpc.is_some() || retire {
            self.close(&active.session)
        } else {
            Ok(())
        };
        outcome?;
        if let Some(id) = active.close_rpc {
            match close_result {
                Ok(()) => reply(out, &id, "{}"),
                Err(f) => error(out, &id, f),
            }?;
        } else if close_result.is_err() {
            // End the adapter (Drop retries cleanup) rather than admitting
            // another turn whose previous commit state could not be resolved.
            return Err(io::Error::other("session retirement not confirmed"));
        }
        Ok(())
    }
}

fn text_prompt(p: &J) -> Result<String, Fault> {
    let blocks = p
        .get("prompt")
        .and_then(J::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or(PARAMS)?;
    let mut out = String::new();
    for block in blocks {
        if !valid_meta(block) {
            return Err(PARAMS);
        }
        match field(block, "type") {
            Some("text") if keys(block, &["type", "text", "annotations", "_meta"]) => {
                out.push_str(field(block, "text").ok_or(PARAMS)?);
            }
            Some("resource_link")
                if keys(
                    block,
                    &[
                        "type",
                        "uri",
                        "name",
                        "title",
                        "mimeType",
                        "description",
                        "size",
                        "annotations",
                        "_meta",
                    ],
                ) =>
            {
                let name = field(block, "name")
                    .filter(|s| !s.is_empty())
                    .ok_or(PARAMS)?;
                let uri = field(block, "uri")
                    .filter(|s| !s.is_empty())
                    .ok_or(PARAMS)?;
                // Accept the user-provided reference as literal metadata, never
                // fetch/read it. Model is told explicitly contents are absent.
                out.push_str(&format!(
                    "\n[Unopened resource reference name={} uri={}; contents unavailable]\n",
                    quote(name),
                    quote(uri)
                ));
            }
            _ => return Err(PARAMS),
        }
        if out.len() > MAX_PROMPT {
            return Err(PARAMS);
        }
    }
    if out.trim().is_empty() {
        return Err(PARAMS);
    }
    Ok(out)
}

fn serve(cfg: Config, mut out: impl Write) -> io::Result<()> {
    let (tx, rx) = mpsc::sync_channel(16);
    let reader = tx.clone();
    // Input reader is separate from network and the output owner; bounded
    // queue applies backpressure instead of accumulating arbitrary requests.
    let _reader = thread::Builder::new()
        .name("ns-acp-stdin".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                match line(&mut stdin, FRAME) {
                    Ok(Some(raw)) => {
                        if reader.send(Event::Frame(raw)).is_err() {
                            return;
                        }
                    }
                    Ok(None) => {
                        let _ = reader.send(Event::InputEnd(None));
                        return;
                    }
                    Err(_) => {
                        let _ = reader.send(Event::InputEnd(Some((
                            -32600,
                            "Invalid, oversized or unterminated frame",
                        ))));
                        return;
                    }
                }
            }
        })?;
    let mut agent = Agent {
        cfg,
        initialized: false,
        serial: 0,
        sessions: BTreeMap::new(),
        active: None,
    };
    while let Ok(event) = rx.recv() {
        match event {
            Event::Frame(raw) => agent.input(&tx, &mut out, &raw)?,
            Event::InputEnd(fault) => {
                if let Some(f) = fault {
                    error(&mut out, "null", f)?;
                }
                break;
            }
            Event::Started => {
                if let Some(a) = agent.active.as_mut() {
                    a.started = true;
                    a.signal_if_admitted(cfg);
                }
            }
            Event::Delta(text) => {
                if let Some(a) = agent.active.as_ref() {
                    writeln!(
                        out,
                        r#"{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":{},"update":{{"sessionUpdate":"agent_message_chunk","messageId":"m-{}","content":{{"type":"text","text":{}}}}}}}}}"#,
                        quote(&a.session),
                        a.serial,
                        quote(&text)
                    )?;
                    out.flush()?;
                }
            }
            Event::Done(result) => agent.done(&mut out, result)?,
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let Some(cfg) = config() else {
        eprintln!("usage: ns_acp [--port 1..65535] [--max-tokens 1..64]");
        return ExitCode::from(2);
    };
    match serve(cfg, io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(_) => {
            eprintln!("ACP stdio I/O failed");
            ExitCode::FAILURE
        }
    }
}
