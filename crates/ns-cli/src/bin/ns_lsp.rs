//! LSP 3.18 completion subset. Local in-memory editor data and resident daemon.
#[path = "../local_auth.rs"]
mod local_auth;

use ns_core::{JsonValue as J, json_escape};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const HEADER: usize = 8192;
const FRAME: usize = 256 * 1024;
const DOC: usize = 32 * 1024;
const DOC_TOTAL: usize = 128 * 1024;
const DOC_COUNT: usize = 8;
const PREFIX: usize = 4096;
const OUTPUT: usize = 4096;
const SSE_LINE: usize = 64 * 1024;
const SSE_WIRE: usize = 256 * 1024;
type Fault = (i32, &'static str);
const PARAMETERS: Fault = (
    -32602,
    "Invalid parameters or document no longer synchronized",
);
const FAILED: Fault = (-32803, "Local model completion failed");
const CANCELLED: Fault = (-32800, "Request cancelled");

#[derive(Clone, Copy)]
struct Config {
    port: u16,
    max_tokens: usize,
}
fn config() -> Option<Config> {
    let mut args = std::env::args().skip(1);
    let mut port = None;
    let mut max_tokens = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" if port.is_none() => {
                port = Some(args.next()?.parse::<u16>().ok().filter(|v| *v != 0)?)
            }
            "--max-tokens" if max_tokens.is_none() => {
                max_tokens = Some(
                    args.next()?
                        .parse::<usize>()
                        .ok()
                        .filter(|v| (1..=64).contains(v))?,
                )
            }
            _ => return None,
        }
    }
    Some(Config {
        port: port.unwrap_or(8080),
        max_tokens: max_tokens.unwrap_or(64),
    })
}
fn quote(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}
fn field<'a>(j: &'a J, k: &str) -> Option<&'a str> {
    j.get(k)?.as_str()
}
fn integer(j: &J, k: &str) -> Option<i32> {
    match j.get(k)? {
        J::Int(n) => i32::try_from(*n).ok(),
        _ => None,
    }
}
fn id(j: &J) -> Option<String> {
    match j {
        J::Int(n) => Some(i32::try_from(*n).ok()?.to_string()),
        J::String(s) => Some(quote(s)),
        _ => None,
    }
}
fn bad_frame() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid or oversized frame")
}
fn line(reader: &mut impl BufRead, limit: usize) -> io::Result<Option<Vec<u8>>> {
    let mut raw = Vec::new();
    loop {
        let b = reader.fill_buf()?;
        if b.is_empty() {
            return if raw.is_empty() {
                Ok(None)
            } else {
                Err(bad_frame())
            };
        }
        let end = b.iter().position(|v| *v == b'\n');
        let n = end.map_or(b.len(), |i| i + 1);
        if raw.len() + n > limit {
            return Err(bad_frame());
        }
        raw.extend_from_slice(&b[..n]);
        reader.consume(n);
        if end.is_some() {
            return Ok(Some(raw));
        }
    }
}
fn ascii_header(raw: &[u8]) -> io::Result<&str> {
    if !raw.is_ascii() {
        return Err(bad_frame());
    }
    std::str::from_utf8(raw)
        .map_err(|_| bad_frame())?
        .strip_suffix("\r\n")
        .ok_or_else(bad_frame)
}
fn content_type(value: &str) -> bool {
    let mut parts = value.split(';');
    let Some(mime) = parts.next() else {
        return false;
    };
    if !mime
        .trim()
        .eq_ignore_ascii_case("application/vscode-jsonrpc")
    {
        return false;
    }
    let mut seen = false;
    for part in parts {
        let Some((key, value)) = part.split_once('=') else {
            return false;
        };
        if seen
            || !key.trim().eq_ignore_ascii_case("charset")
            || !matches!(value.trim().to_ascii_lowercase().as_str(), "utf-8" | "utf8")
        {
            return false;
        }
        seen = true;
    }
    true
}
fn frame(reader: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut used = 0usize;
    let mut length = None;
    let mut mime = false;
    loop {
        let Some(raw) = line(reader, HEADER - used)? else {
            return if used == 0 {
                Ok(None)
            } else {
                Err(bad_frame())
            };
        };
        used += raw.len();
        let s = ascii_header(&raw)?;
        if s.is_empty() {
            break;
        }
        let (key, value) = s.split_once(':').ok_or_else(bad_frame)?;
        if key.eq_ignore_ascii_case("Content-Length") && length.is_none() {
            let value = value.trim();
            if !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(bad_frame());
            }
            length = Some(
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|v| *v > 0 && *v <= FRAME)
                    .ok_or_else(bad_frame)?,
            );
        } else if key.eq_ignore_ascii_case("Content-Type") && !mime && content_type(value.trim()) {
            mime = true;
        } else {
            return Err(bad_frame());
        }
    }
    let mut body = vec![0; length.ok_or_else(bad_frame)?];
    reader.read_exact(&mut body)?;
    Ok(Some(body))
}
fn write_frame(out: &mut impl Write, body: &str) -> io::Result<()> {
    write!(out, "Content-Length: {}\r\n\r\n{body}", body.len())?;
    out.flush()
}
fn reply(out: &mut impl Write, id: &str, body: &str) -> io::Result<()> {
    write_frame(
        out,
        &format!(r#"{{"jsonrpc":"2.0","id":{id},"result":{body}}}"#),
    )
}
fn error(out: &mut impl Write, id: &str, (code, message): Fault) -> io::Result<()> {
    write_frame(
        out,
        &format!(
            r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":{code},"message":{}}}}}"#,
            quote(message)
        ),
    )
}

#[derive(Clone, Copy)]
enum Encoding {
    Utf8,
    Utf16,
}
impl Encoding {
    fn name(self) -> &'static str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Utf16 => "utf-16",
        }
    }
    fn units(self, c: char) -> usize {
        match self {
            Self::Utf8 => c.len_utf8(),
            Self::Utf16 => c.len_utf16(),
        }
    }
}
fn negotiate(params: &J) -> Result<Encoding, Fault> {
    let caps = params
        .get("capabilities")
        .filter(|j| j.as_object().is_some())
        .ok_or(PARAMETERS)?;
    if let Some(encodings) = caps.get("general").and_then(|j| j.get("positionEncodings")) {
        let entries = encodings.as_array().ok_or(PARAMETERS)?;
        if entries.iter().any(|e| e.as_str().is_none()) {
            return Err(PARAMETERS);
        }
        if entries.iter().any(|e| e.as_str() == Some("utf-8")) {
            return Ok(Encoding::Utf8);
        }
    }
    Ok(Encoding::Utf16)
}
/// LSP recognizes LF, CRLF and CR as line endings; no position may split a
/// scalar or point between CR and LF. Excess character columns clamp to EOL.
fn position(text: &str, line_index: usize, column: usize, enc: Encoding) -> Option<(usize, usize)> {
    let b = text.as_bytes();
    let mut start = 0;
    for _ in 0..line_index {
        let n = b
            .get(start..)?
            .iter()
            .position(|v| matches!(v, b'\r' | b'\n'))?
            + start;
        start = n + if b.get(n..n + 2) == Some(b"\r\n") {
            2
        } else {
            1
        };
    }
    let end = b
        .get(start..)?
        .iter()
        .position(|v| matches!(v, b'\r' | b'\n'))
        .map_or(b.len(), |i| start + i);
    let mut units = 0;
    for (offset, c) in text.get(start..end)?.char_indices() {
        if units == column {
            return Some((start + offset, units));
        }
        units += enc.units(c);
        if units > column {
            return None;
        }
    }
    Some((end, units))
}
fn extract_prefix(text: &str, pos: usize) -> &str {
    let mut start = pos.saturating_sub(PREFIX);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..pos]
}
fn uri(j: &J) -> Option<&str> {
    field(j.get("textDocument")?, "uri").filter(|s| !s.is_empty() && s.len() <= 2048)
}

// Each worker has its own loopback socket. Polling permits cancellation while
// waiting for a header/first token or inside a fragmented event without
// relying on a server-specific hard abort or spawning more model processes.
struct PollRead {
    socket: TcpStream,
    cancel: Arc<AtomicBool>,
    deadline: Instant,
}
fn left(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "local timeout"))
}
fn cancelled(flag: &AtomicBool) -> io::Result<()> {
    if flag.load(Ordering::Acquire) {
        Err(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            "request cancelled",
        ))
    } else {
        Ok(())
    }
}
impl Read for PollRead {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            cancelled(&self.cancel)?;
            self.socket
                .set_read_timeout(Some(left(self.deadline)?.min(Duration::from_millis(100))))?;
            match self.socket.read(buf) {
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                    ) =>
                {
                    continue;
                }
                result => return result,
            }
        }
    }
}
fn complete(cfg: Config, prompt: &str, cancel: Arc<AtomicBool>) -> Result<String, Fault> {
    cancelled(&cancel).map_err(|_| CANCELLED)?;
    let auth = local_auth::authorization_header().map_err(|message| (-32803, message))?;
    let deadline = Instant::now() + Duration::from_secs(30);
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, cfg.port));
    let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).map_err(|_| FAILED)?;
    let body = format!(
        r#"{{"prompt":{},"temperature":0,"max_tokens":{},"stream":true,"stream_options":{{"include_usage":true}}}}"#,
        quote(prompt),
        cfg.max_tokens
    );
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n{auth}\r\n{body}",
        body.len()
    );
    let mut pending = req.as_bytes();
    while !pending.is_empty() {
        cancelled(&cancel).map_err(|_| CANCELLED)?;
        sock.set_write_timeout(Some(
            left(deadline)
                .map_err(|_| FAILED)?
                .min(Duration::from_millis(100)),
        ))
        .map_err(|_| FAILED)?;
        match sock.write(pending) {
            Ok(0) => return Err(FAILED),
            Ok(n) => pending = &pending[n..],
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                continue;
            }
            Err(_) => return Err(FAILED),
        }
    }
    let mut reader = BufReader::new(PollRead {
        socket: sock,
        cancel,
        deadline,
    });
    let status = line(&mut reader, HEADER)
        .map_err(|_| FAILED)?
        .ok_or(FAILED)?;
    let mut words = ascii_header(&status)
        .map_err(|_| FAILED)?
        .split_ascii_whitespace();
    if words.next() != Some("HTTP/1.1") || words.next() != Some("200") {
        return Err(FAILED);
    }
    let mut head = status.len();
    let mut event_type = false;
    loop {
        let raw = line(&mut reader, HEADER - head)
            .map_err(|_| FAILED)?
            .ok_or(FAILED)?;
        head += raw.len();
        let s = ascii_header(&raw).map_err(|_| FAILED)?;
        if s.is_empty() {
            break;
        }
        let (name, value) = s.split_once(':').ok_or(FAILED)?;
        if name.eq_ignore_ascii_case("Content-Type") {
            if event_type
                || !value
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("text/event-stream")
            {
                return Err(FAILED);
            }
            event_type = true;
        } else if name.eq_ignore_ascii_case("Content-Length")
            || name.eq_ignore_ascii_case("Transfer-Encoding")
        {
            return Err(FAILED);
        }
    }
    if !event_type {
        return Err(FAILED);
    }
    let mut text = String::new();
    let mut identity: Option<(String, String)> = None;
    let mut finished = false;
    let mut usage = false;
    let mut wire = 0;
    loop {
        let raw = line(&mut reader, SSE_LINE)
            .map_err(|_| FAILED)?
            .ok_or(FAILED)?;
        wire += raw.len();
        if wire > SSE_WIRE {
            return Err(FAILED);
        }
        let s = std::str::from_utf8(&raw)
            .map_err(|_| FAILED)?
            .trim_end_matches(['\r', '\n']);
        if s.is_empty() {
            continue;
        }
        let data = s.strip_prefix("data: ").ok_or(FAILED)?;
        let delimiter = line(&mut reader, 2).map_err(|_| FAILED)?.ok_or(FAILED)?;
        wire += delimiter.len();
        if wire > SSE_WIRE || !matches!(delimiter.as_slice(), b"\n" | b"\r\n") {
            return Err(FAILED);
        }
        if data == "[DONE]" {
            if !(finished && usage) {
                return Err(FAILED);
            }
            return Ok(text.replace("\r\n", "\n").replace('\r', "\n"));
        }
        let obj = J::parse(data).map_err(|_| FAILED)?;
        if obj.get("error").is_some() || field(&obj, "object") != Some("text_completion") {
            return Err(FAILED);
        }
        let new_id = field(&obj, "id")
            .filter(|s| !s.is_empty() && s.len() <= 256)
            .ok_or(FAILED)?;
        let model = field(&obj, "model")
            .filter(|s| !s.is_empty() && s.len() <= 1024)
            .ok_or(FAILED)?;
        if let Some((a, b)) = &identity {
            if a != new_id || b != model {
                return Err(FAILED);
            }
        } else {
            identity = Some((new_id.to_owned(), model.to_owned()));
        }
        let choices = obj.get("choices").and_then(J::as_array).ok_or(FAILED)?;
        match choices {
            [] if finished && !usage => {
                let count =
                    integer(obj.get("usage").ok_or(FAILED)?, "completion_tokens").ok_or(FAILED)?;
                if count < 0 || usize::try_from(count).map_err(|_| FAILED)? > cfg.max_tokens {
                    return Err(FAILED);
                }
                usage = true;
            }
            [choice] if !finished => {
                if integer(choice, "index") != Some(0) {
                    return Err(FAILED);
                }
                let part = field(choice, "text").ok_or(FAILED)?;
                if part
                    .chars()
                    .any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n'))
                    || text.len() + part.len() > OUTPUT
                {
                    return Err(FAILED);
                }
                text.push_str(part);
                match choice.get("finish_reason") {
                    Some(J::Null) => {}
                    Some(J::String(reason)) if matches!(reason.as_str(), "stop" | "length") => {
                        finished = true
                    }
                    _ => return Err(FAILED),
                }
            }
            _ => return Err(FAILED),
        }
    }
}

struct Document {
    text: String,
    version: i32,
}
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    New,
    Waiting,
    Ready,
    Shutting,
    Shutdown,
}
enum Event {
    Input(Vec<u8>),
    End(bool),
    Done(Result<String, Fault>),
}
#[derive(Clone, Copy)]
enum Invalidation {
    Stale,
    Client,
}
struct Active {
    id: String,
    uri: String,
    line: usize,
    column: usize,
    version: i32,
    invalid: Option<Invalidation>,
    cancel: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}
impl Active {
    fn invalidate(&mut self, reason: Invalidation) {
        if self.invalid.is_none() || matches!(reason, Invalidation::Client) {
            self.invalid = Some(reason);
        }
        self.cancel.store(true, Ordering::Release);
    }
}
impl Drop for Active {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}
struct Server {
    cfg: Config,
    phase: Phase,
    enc: Encoding,
    docs: BTreeMap<String, Document>,
    active: Option<Active>,
    shutdown_id: Option<String>,
}
impl Server {
    fn replace(&mut self, uri: &str, doc: Option<Document>) {
        if let Some(active) = self.active.as_mut().filter(|a| a.uri == uri) {
            active.invalidate(Invalidation::Stale);
        }
        self.docs.remove(uri);
        if let Some(doc) = doc {
            let total: usize = self.docs.values().map(|d| d.text.len()).sum();
            if doc.text.len() <= DOC
                && self.docs.len() < DOC_COUNT
                && total + doc.text.len() <= DOC_TOTAL
            {
                self.docs.insert(uri.to_owned(), doc);
            }
        }
    }
    fn notification(&mut self, m: &str, p: &J) {
        if m == "initialized" && self.phase == Phase::Waiting {
            self.phase = Phase::Ready;
            return;
        }
        if self.phase != Phase::Ready {
            return;
        }
        if m == "$/cancelRequest" {
            if let Some(active) = self
                .active
                .as_mut()
                .filter(|a| p.get("id").and_then(id).as_ref() == Some(&a.id))
            {
                active.invalidate(Invalidation::Client);
            }
            return;
        }
        let Some(uri) = uri(p) else {
            return;
        };
        match m {
            "textDocument/didOpen" => {
                let doc = if self.docs.contains_key(uri) {
                    None
                } else {
                    p.get("textDocument").and_then(|d| {
                        Some(Document {
                            text: field(d, "text")?.to_owned(),
                            version: integer(d, "version")?,
                        })
                    })
                };
                self.replace(uri, doc);
            }
            "textDocument/didChange" => {
                let Some(old) = self.docs.get(uri) else {
                    return;
                };
                let doc = (|| {
                    let version = integer(p.get("textDocument")?, "version")?;
                    if version <= old.version {
                        return None;
                    }
                    let [change] = p.get("contentChanges")?.as_array()? else {
                        return None;
                    };
                    if change.get("range").is_some() || change.get("rangeLength").is_some() {
                        return None;
                    }
                    Some(Document {
                        text: field(change, "text")?.to_owned(),
                        version,
                    })
                })();
                self.replace(uri, doc);
            }
            "textDocument/didClose" => self.replace(uri, None),
            _ => {}
        }
    }
    fn request(
        &mut self,
        tx: &SyncSender<Event>,
        rid: &str,
        m: &str,
        p: &J,
    ) -> Result<Option<String>, Fault> {
        if m == "initialize" && self.phase == Phase::New {
            self.enc = negotiate(p)?;
            self.phase = Phase::Waiting;
            return Ok(Some(format!(
                r#"{{"capabilities":{{"positionEncoding":"{}","textDocumentSync":{{"openClose":true,"change":1}},"completionProvider":{{"resolveProvider":false}}}},"serverInfo":{{"name":"neural-systems-lsp","version":"{}"}}}}"#,
                self.enc.name(),
                env!("CARGO_PKG_VERSION")
            )));
        }
        if matches!(self.phase, Phase::New | Phase::Waiting) {
            return Err((-32002, "Server not initialized"));
        }
        if self.phase != Phase::Ready {
            return Err((-32600, "Server shutting down"));
        }
        if m == "shutdown" {
            if let Some(a) = self.active.as_mut() {
                a.invalidate(Invalidation::Client);
                self.phase = Phase::Shutting;
                self.shutdown_id = Some(rid.to_string());
                return Ok(None);
            }
            self.phase = Phase::Shutdown;
            self.docs.clear();
            return Ok(Some("null".into()));
        }
        if m != "textDocument/completion" {
            return Err((-32601, "Method not found"));
        }
        if let Some(context) = p.get("context") {
            match integer(context, "triggerKind") {
                Some(1) => {}
                Some(2 | 3) => return Ok(Some("[]".into())),
                _ => return Err(PARAMETERS),
            }
        }
        let uri = uri(p).ok_or(PARAMETERS)?.to_owned();
        let doc = self.docs.get(&uri).ok_or(PARAMETERS)?;
        let pos = p.get("position").ok_or(PARAMETERS)?;
        let row =
            usize::try_from(integer(pos, "line").ok_or(PARAMETERS)?).map_err(|_| PARAMETERS)?;
        let column = usize::try_from(integer(pos, "character").ok_or(PARAMETERS)?)
            .map_err(|_| PARAMETERS)?;
        let (offset, column) = position(&doc.text, row, column, self.enc).ok_or(PARAMETERS)?;
        let prefix = extract_prefix(&doc.text, offset);
        if prefix.trim().is_empty() || self.active.is_some() {
            return Ok(Some("[]".into()));
        }
        let prompt = prefix.to_owned();
        let version = doc.version;
        let cfg = self.cfg;
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let tx = tx.clone();
        let worker = thread::Builder::new()
            .name("ns-lsp-completion".into())
            .spawn(move || {
                let result = complete(cfg, &prompt, flag);
                let _ = tx.send(Event::Done(result));
            })
            .map_err(|_| FAILED)?;
        self.active = Some(Active {
            id: rid.to_owned(),
            uri,
            line: row,
            column,
            version,
            invalid: None,
            cancel,
            worker: Some(worker),
        });
        Ok(None)
    }
    fn input(
        &mut self,
        tx: &SyncSender<Event>,
        out: &mut impl Write,
        raw: &[u8],
    ) -> io::Result<Option<bool>> {
        let Some(j) = std::str::from_utf8(raw).ok().and_then(|s| J::parse(s).ok()) else {
            error(out, "null", (-32700, "Parse error"))?;
            return Ok(None);
        };
        let request_id = match j.get("id") {
            Some(j) => match id(j) {
                Some(v) => Some(v),
                None => {
                    error(out, "null", (-32600, "Invalid request identifier"))?;
                    return Ok(None);
                }
            },
            None => None,
        };
        let Some(method) = field(&j, "method").filter(|_| {
            field(&j, "jsonrpc") == Some("2.0")
                && j.get("result").is_none()
                && j.get("error").is_none()
        }) else {
            error(
                out,
                request_id.as_deref().unwrap_or("null"),
                (-32600, "Invalid request"),
            )?;
            return Ok(None);
        };
        let empty = J::Object(Default::default());
        let params = j.get("params").unwrap_or(&empty);
        if let Some(rid) = request_id {
            if self.active.as_ref().is_some_and(|a| a.id == rid)
                || self.shutdown_id.as_ref() == Some(&rid)
            {
                error(out, "null", (-32600, "Request ID already in flight"))?;
            } else if params.as_object().is_none()
                && !(method == "shutdown" && matches!(params, J::Null))
            {
                error(out, &rid, PARAMETERS)?;
            } else {
                match self.request(tx, &rid, method, params) {
                    Ok(Some(body)) => reply(out, &rid, &body)?,
                    Ok(None) => {}
                    Err(f) => error(out, &rid, f)?,
                }
            }
        } else if method == "exit" {
            return Ok(Some(self.phase == Phase::Shutdown));
        } else if params.as_object().is_some() {
            self.notification(method, params);
        }
        Ok(None)
    }
    fn done(&mut self, out: &mut impl Write, result: Result<String, Fault>) -> io::Result<()> {
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };
        // The socket has already been dropped before the worker sent Done.
        // Join before responding/admitting another prompt.
        let result = if active
            .worker
            .take()
            .is_some_and(|worker| worker.join().is_ok())
        {
            result
        } else {
            Err(FAILED)
        };
        let stale = self
            .docs
            .get(&active.uri)
            .is_none_or(|d| d.version != active.version);
        match (active.invalid, stale, result) {
            (Some(Invalidation::Client), _, _) => error(out, &active.id, CANCELLED)?,
            (Some(Invalidation::Stale), _, _) | (_, true, _) => reply(out, &active.id, "[]")?,
            (_, _, Ok(text)) => {
                if let Some(label) = text.lines().map(str::trim).find(|line| !line.is_empty()) {
                    let label: String = label.chars().take(80).collect();
                    let point = format!(
                        r#"{{"line":{},"character":{}}}"#,
                        active.line, active.column
                    );
                    let body = format!(
                        r#"[{{"label":{},"kind":1,"detail":"Neural Systems local suggestion","insertTextFormat":1,"textEdit":{{"range":{{"start":{point},"end":{point}}},"newText":{}}}}}]"#,
                        quote(&label),
                        quote(&text)
                    );
                    reply(out, &active.id, &body)?;
                } else {
                    reply(out, &active.id, "[]")?;
                }
            }
            (_, _, Err(f)) => error(out, &active.id, f)?,
        }
        if let Some(rid) = self.shutdown_id.take() {
            self.docs.clear();
            self.phase = Phase::Shutdown;
            reply(out, &rid, "null")?;
        }
        Ok(())
    }
}
fn serve(cfg: Config, mut out: impl Write) -> io::Result<bool> {
    let (tx, rx) = mpsc::sync_channel(8);
    let input = tx.clone();
    let _reader = thread::Builder::new()
        .name("ns-lsp-input".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                match frame(&mut stdin) {
                    Ok(Some(raw)) => {
                        if input.send(Event::Input(raw)).is_err() {
                            return;
                        }
                    }
                    Ok(None) => {
                        let _ = input.send(Event::End(false));
                        return;
                    }
                    Err(_) => {
                        let _ = input.send(Event::End(true));
                        return;
                    }
                }
            }
        })?;
    let mut server = Server {
        cfg,
        phase: Phase::New,
        enc: Encoding::Utf16,
        docs: BTreeMap::new(),
        active: None,
        shutdown_id: None,
    };
    while let Ok(event) = rx.recv() {
        match event {
            Event::Input(raw) => {
                if let Some(ok) = server.input(&tx, &mut out, &raw)? {
                    return Ok(ok);
                }
            }
            Event::End(invalid) => {
                if invalid {
                    error(
                        &mut out,
                        "null",
                        (-32600, "Invalid, oversized or truncated frame"),
                    )?;
                }
                return Ok(false);
            }
            Event::Done(result) => server.done(&mut out, result)?,
        }
    }
    Ok(false)
}
fn main() -> ExitCode {
    let Some(cfg) = config() else {
        eprintln!("usage: ns_lsp [--port 1..65535] [--max-tokens 1..64]");
        return ExitCode::from(2);
    };
    match serve(cfg, io::stdout().lock()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::FAILURE,
        Err(_) => {
            eprintln!("LSP stdio I/O failed");
            ExitCode::FAILURE
        }
    }
}
