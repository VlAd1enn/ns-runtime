//! Local-only command-line client of the shared Neural Systems daemon.
#[path = "../completion_cli.rs"]
mod completion_cli;
#[path = "../local_auth.rs"]
mod local_auth;
#[path = "../memory_cli.rs"]
mod memory_cli;
#[path = "../tokenization_cli.rs"]
mod tokenization_cli;
#[cfg(windows)]
#[path = "ns_ipc/windows_pipe.rs"]
mod windows_pipe;

use ns_core::{JsonValue, json_escape};
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;
const INPUT: usize = 64 * 1024;
const RESPONSE: usize = 2 * 1024 * 1024;
const HEADERS: usize = 16 * 1024;
const USAGE: &str = "ns COMMAND [options] [--] [prompt]
  ask | chat | explain | review | fix --preview | test
    [--addr IP:PORT] [--model ALIAS] [--max-tokens N]
    [--effort instant|low|medium|high] [--stream] [--json | --jsonl]
    [--session s-N] (ask/chat only); input can also be piped on stdin
  chat                  interactive session when run on a terminal without a prompt
  sessions [list | create | close s-N | cancel s-N | export s-N | restore (stdin)]
  status | models | config
  tokenize [--model ALIAS] [--json] [--text TEXT | TEXT]
  detokenize [--model ALIAS] [--json] [--skip-special] [--ids IDS | IDS]
    Omit text or IDs to read bounded UTF-8 stdin. Uses the resident local tokenizer.
  memory --help         inspect, search and manage explicit local snapshots (no daemon)
  serve | doctor | benchmark | agent   (sibling nsr serve/doctor/bench/task)
  completion bash|powershell
NS_ADDR defaults to 127.0.0.1:8080; NS_API_KEY optionally authenticates local requests.
On Unix, NS_UNIX_SOCKET=/private/socket connects to an explicitly running ns_ipc bridge.
On Windows, NS_WINDOWS_PIPE=NAME connects to an explicitly running local ns_ipc bridge.
fix and test only generate suggestions; neither applies edits nor executes code.";

fn q(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}
fn obj(s: &str) -> R<JsonValue> {
    JsonValue::parse(s).map_err(|e| e.to_string())
}
fn field<'a>(v: &'a JsonValue, k: &str) -> R<&'a str> {
    v.get(k)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("daemon response missing string field {k}"))
}
fn loopback(s: &str) -> R<SocketAddr> {
    let a: SocketAddr = s
        .parse()
        .map_err(|_| "address must be a numeric loopback IP:PORT (no URL or DNS)")?;
    if !a.ip().is_loopback() || a.port() == 0 {
        return Err("only loopback addresses with nonzero port are allowed".into());
    }
    Ok(a)
}
fn sid(s: &str) -> R<&str> {
    if s.strip_prefix("s-")
        .is_some_and(|n| !n.is_empty() && n.len() <= 20 && n.bytes().all(|b| b.is_ascii_digit()))
    {
        Ok(s)
    } else {
        Err("expected local session ID s-N".into())
    }
}

// Each socket read observes the same absolute deadline, even when a peer drips bytes.
enum LocalStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
    #[cfg(windows)]
    Pipe(windows_pipe::PipeStream),
}
impl LocalStream {
    fn set_read_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.set_read_timeout(timeout),
            #[cfg(unix)]
            Self::Unix(s) => s.set_read_timeout(timeout),
            #[cfg(windows)]
            Self::Pipe(s) => s.set_read_timeout(timeout),
        }
    }
    fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.set_write_timeout(timeout),
            #[cfg(unix)]
            Self::Unix(s) => s.set_write_timeout(timeout),
            #[cfg(windows)]
            Self::Pipe(s) => s.set_write_timeout(timeout),
        }
    }
}
impl Read for LocalStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
            #[cfg(windows)]
            Self::Pipe(s) => s.read(buf),
        }
    }
}
impl Write for LocalStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
            #[cfg(windows)]
            Self::Pipe(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
            #[cfg(windows)]
            Self::Pipe(s) => s.flush(),
        }
    }
}
fn pipe_name(raw: &std::ffi::OsStr) -> R<&str> {
    raw.to_str().filter(|s| !s.is_empty() && s.len() <= 64 && !matches!(*s, "." | "..") && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')))
        .ok_or_else(|| "NS_WINDOWS_PIPE must be a local NAME (1..64 ASCII letters, digits, dot, underscore or hyphen)".into())
}
fn local_connection(addr: SocketAddr) -> R<(LocalStream, String)> {
    if let Some(raw) = std::env::var_os("NS_WINDOWS_PIPE") {
        let name = pipe_name(&raw)?;
        #[cfg(windows)]
        {
            let stream = windows_pipe::PipeStream::connect(name, Duration::from_secs(3))
                .map_err(|e| format!("cannot connect to local Windows named pipe: {e}"))?;
            return Ok((LocalStream::Pipe(stream), "localhost".into()));
        }
        #[cfg(not(windows))]
        {
            let _ = name;
            return Err("NS_WINDOWS_PIPE is not supported on this target".into());
        }
    }
    if let Some(raw) = std::env::var_os("NS_UNIX_SOCKET") {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            let path = std::path::Path::new(&raw);
            if !path.is_absolute()
                || !std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
            {
                return Err(
                    "NS_UNIX_SOCKET must name an existing absolute local Unix socket".into(),
                );
            }
            let stream = std::os::unix::net::UnixStream::connect(path)
                .map_err(|e| format!("cannot connect to local Unix socket: {e}"))?;
            return Ok((LocalStream::Unix(stream), "localhost".into()));
        }
        #[cfg(not(unix))]
        {
            let _ = raw;
            return Err("NS_UNIX_SOCKET is not supported on this target".into());
        }
    }
    let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
        .map_err(|e| format!("cannot connect to local daemon at {addr}: {e}"))?;
    Ok((LocalStream::Tcp(stream), addr.to_string()))
}
struct ConnectionConfig {
    addr: SocketAddr,
    unix_socket: Option<std::ffi::OsString>,
    windows_pipe: Option<std::ffi::OsString>,
}
fn connection_config(explicit: Option<&str>) -> R<ConnectionConfig> {
    let unix_socket = std::env::var_os("NS_UNIX_SOCKET");
    let windows_pipe = std::env::var_os("NS_WINDOWS_PIPE");
    if (unix_socket.is_some() && windows_pipe.is_some())
        || ((unix_socket.is_some() || windows_pipe.is_some())
            && (explicit.is_some() || std::env::var_os("NS_ADDR").is_some()))
    {
        return Err(
            "choose exactly one of NS_UNIX_SOCKET, NS_WINDOWS_PIPE or numeric loopback address"
                .into(),
        );
    }
    if let Some(raw) = windows_pipe.as_ref() {
        pipe_name(raw)?;
        if !cfg!(windows) {
            return Err("NS_WINDOWS_PIPE is not supported on this target".into());
        }
    }
    let address =
        explicit
            .map(str::to_owned)
            .map(Ok)
            .unwrap_or_else(|| match std::env::var("NS_ADDR") {
                Ok(s) => Ok(s),
                Err(std::env::VarError::NotPresent) => Ok("127.0.0.1:8080".to_owned()),
                Err(_) => Err("NS_ADDR is not Unicode"),
            })?;
    Ok(ConnectionConfig {
        addr: loopback(&address)?,
        unix_socket,
        windows_pipe,
    })
}
struct Deadline {
    stream: LocalStream,
    end: Instant,
}
impl Read for Deadline {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self
            .end
            .checked_duration_since(Instant::now())
            .filter(|t| !t.is_zero())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::TimedOut, "daemon response deadline exceeded")
            })?;
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buf)
    }
}
fn line(reader: &mut impl BufRead, remaining: &mut usize) -> R<Option<String>> {
    let mut bytes = Vec::new();
    let n = reader
        .take((*remaining as u64) + 1)
        .read_until(b'\n', &mut bytes)
        .map_err(|e| e.to_string())?;
    if n > *remaining {
        return Err("input exceeds byte limit".into());
    }
    *remaining -= n;
    if n == 0 {
        return Ok(None);
    }
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| "invalid UTF-8".into())
}
struct Reply {
    reader: BufReader<Deadline>,
    len: Option<usize>,
    mime: String,
}
impl Reply {
    fn body(mut self) -> R<String> {
        let mut v = Vec::new();
        (&mut self.reader)
            .take(self.len.unwrap_or(RESPONSE + 1) as u64)
            .read_to_end(&mut v)
            .map_err(|e| e.to_string())?;
        if v.len() > RESPONSE || self.len.is_some_and(|n| n != v.len()) {
            return Err("oversized or truncated response body".into());
        }
        String::from_utf8(v).map_err(|_| "response body was not UTF-8".into())
    }
    fn json(self) -> R<(String, JsonValue)> {
        if self.mime != "application/json" {
            return Err("daemon did not return application/json".into());
        }
        let raw = self.body()?;
        let value = obj(&raw)?;
        Ok((raw, value))
    }
}
fn request(addr: SocketAddr, method: &str, path: &str, body: &str) -> R<Reply> {
    let auth = local_auth::authorization_header()?;
    let (mut s, authority) = local_connection(addr)?;
    s.set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    let header = format!(
        "{method} {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth}\r\n",
        body.len()
    );
    s.write_all(header.as_bytes())
        .and_then(|_| s.write_all(body.as_bytes()))
        .map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(Deadline {
        stream: s,
        end: Instant::now() + Duration::from_secs(120),
    });
    let mut budget = HEADERS;
    let status = line(&mut reader, &mut budget)?.ok_or("missing HTTP status")?;
    let mut parts = status.split_ascii_whitespace();
    if !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) {
        return Err("invalid HTTP version".into());
    }
    let code: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or("invalid HTTP status")?;
    let mut len = None;
    let mut mime = String::new();
    loop {
        let h = line(&mut reader, &mut budget)?.ok_or("truncated HTTP headers")?;
        if h == "\r\n" || h == "\n" {
            break;
        }
        let (k, v) = h.split_once(':').ok_or("malformed HTTP header")?;
        if k.eq_ignore_ascii_case("content-length") {
            let n = v
                .trim()
                .parse::<usize>()
                .map_err(|_| "invalid response length")?;
            if len.is_some() || n > RESPONSE {
                return Err("duplicate or oversized Content-Length".into());
            }
            len = Some(n);
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err("unsupported HTTP transfer encoding".into());
        } else if k.eq_ignore_ascii_case("content-type") {
            mime = v
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        }
    }
    let reply = Reply { reader, len, mime };
    if !(200..300).contains(&code) {
        let s = reply.body()?;
        let detail = obj(&s)
            .ok()
            .and_then(|v| Some(v.get("error")?.get("message")?.as_str()?.to_owned()))
            .unwrap_or_else(|| "request rejected".to_owned());
        return Err(format!(
            "local daemon HTTP {code}: {}",
            detail
                .chars()
                .take(400)
                .map(|c| if c.is_control() { ' ' } else { c })
                .collect::<String>()
        ));
    }
    Ok(reply)
}

#[derive(Default)]
struct Options {
    addr: Option<String>,
    model: Option<String>,
    session: Option<String>,
    tokens: Option<usize>,
    effort: Option<String>,
    json: bool,
    jsonl: bool,
    stream: bool,
    preview: bool,
    words: Vec<String>,
}
fn options(args: &[String]) -> R<Options> {
    let mut o = Options::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--" => {
                o.words.extend(it.cloned());
                break;
            }
            "--addr" => o.addr = Some(it.next().ok_or("--addr needs IP:PORT")?.clone()),
            "--session" => {
                o.session = Some(sid(it.next().ok_or("--session needs s-N")?)?.to_owned())
            }
            "--model" => {
                let m = it.next().ok_or("--model needs an alias")?;
                if m.trim().is_empty() || m.len() > 1024 {
                    return Err("invalid model alias".into());
                }
                o.model = Some(m.clone())
            }
            "--effort" => o.effort = Some(it.next().ok_or("--effort needs a tier")?.clone()),
            "--max-tokens" => {
                let n = it
                    .next()
                    .ok_or("--max-tokens needs an integer")?
                    .parse()
                    .map_err(|_| "invalid --max-tokens")?;
                if !(1..=4096).contains(&n) {
                    return Err("--max-tokens must be 1..4096".into());
                }
                o.tokens = Some(n)
            }
            "--json" => o.json = true,
            "--jsonl" => o.jsonl = true,
            "--preview" => o.preview = true,
            "--stream" => o.stream = true,
            x if x.starts_with('-') => {
                return Err(format!("unknown option {x}; use -- before literal input"));
            }
            _ => o.words.push(a.clone()),
        }
    }
    if o.json && o.jsonl {
        return Err("choose --json or --jsonl".into());
    }
    Ok(o)
}
fn input(words: &[String]) -> R<String> {
    let mut s = words.join(" ");
    if s.len() > INPUT {
        return Err("prompt exceeds 64 KiB".into());
    }
    if !io::stdin().is_terminal() {
        let mut v = Vec::new();
        io::stdin()
            .lock()
            .take((INPUT - s.len() + 1) as u64)
            .read_to_end(&mut v)
            .map_err(|e| e.to_string())?;
        if !v.is_empty() {
            let separator = usize::from(!s.is_empty());
            if separator + v.len() > INPUT - s.len() {
                return Err("prompt exceeds 64 KiB".into());
            }
            if separator != 0 {
                s.push('\n')
            }
            s.push_str(std::str::from_utf8(&v).map_err(|_| "stdin must be UTF-8")?);
        }
    }
    if s.trim().is_empty() {
        return Err("supply a prompt or pipe UTF-8 text to stdin".into());
    }
    Ok(s)
}
fn print_result(raw: &str, text: &str, o: &Options) -> R<()> {
    let mut out = io::stdout().lock();
    if o.json {
        writeln!(out, "{raw}")
    } else if o.jsonl {
        writeln!(out, "{{\"text\":{}}}", q(text))
    } else {
        writeln!(out, "{text}")
    }
    .map_err(|e| e.to_string())
}
fn stream(mut reply: Reply, jsonl: bool) -> R<()> {
    if reply.mime != "text/event-stream" || reply.len.is_some() {
        return Err("expected daemon close-delimited SSE".into());
    }
    let mut budget = RESPONSE;
    let mut out = io::stdout().lock();
    loop {
        let l = line(&mut reply.reader, &mut budget)?.ok_or("stream ended before [DONE]")?;
        let Some(data) = l.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            if jsonl {
                writeln!(out, "{{\"done\":true}}")
            } else {
                writeln!(out)
            }
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        let v = obj(data)?;
        if let Some(err) = v.get("error") {
            return Err(format!("stream error: {}", field(err, "message")?));
        }
        let choices = v
            .get("choices")
            .and_then(JsonValue::as_array)
            .ok_or("missing SSE choices")?;
        if let Some(chunk) = choices
            .first()
            .and_then(|x| x.get("delta"))
            .and_then(|x| x.get("content"))
            .and_then(JsonValue::as_str)
        {
            if jsonl {
                writeln!(out, "{{\"delta\":{}}}", q(chunk))
            } else {
                write!(out, "{chunk}")
            }
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
        }
    }
}
fn named_stream(mut reply: Reply, id: &str, jsonl: bool) -> R<()> {
    if reply.mime != "text/event-stream" || reply.len.is_some() {
        return Err("expected daemon close-delimited named SSE".into());
    }
    let mut budget = RESPONSE;
    let mut out = io::stdout().lock();
    let mut received = String::new();
    let mut terminal = false;
    loop {
        let l = line(&mut reply.reader, &mut budget)?.ok_or("named stream ended before [DONE]")?;
        let Some(data) = l.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            if !terminal {
                return Err("named stream ended before committed result".into());
            }
            if jsonl {
                writeln!(out, "{{\"done\":true}}")
            } else {
                writeln!(out)
            }
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        let v = obj(data)?;
        if let Some(err) = v.get("error") {
            return Err(format!("named stream error: {}", field(err, "message")?));
        }
        if terminal {
            return Err("unexpected named-stream event after committed result".into());
        }
        match field(&v, "object")? {
            "session.turn.chunk" => {
                if field(&v, "id")? != id {
                    return Err("named-stream session ID mismatch".into());
                }
                let content = v
                    .get("choices")
                    .and_then(JsonValue::as_array)
                    .and_then(|a| a.first())
                    .and_then(|x| x.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(JsonValue::as_str)
                    .ok_or("invalid named stream delta")?;
                received.push_str(content);
                if jsonl {
                    writeln!(out, "{{\"delta\":{}}}", q(content))
                } else {
                    write!(out, "{content}")
                }
                .and_then(|_| out.flush())
                .map_err(|e| e.to_string())?;
            }
            "session.turn.result" => {
                let result = v
                    .get("result")
                    .ok_or("missing committed named stream result")?;
                if field(result, "id")? != id || field(result, "text")? != received {
                    return Err("named stream committed result mismatch".into());
                }
                if result
                    .get("turns")
                    .and_then(JsonValue::as_usize)
                    .is_none_or(|x| x == 0)
                    || result
                        .get("usage")
                        .and_then(|u| u.get("prompt_tokens"))
                        .and_then(JsonValue::as_usize)
                        .is_none()
                    || result
                        .get("usage")
                        .and_then(|u| u.get("completion_tokens"))
                        .and_then(JsonValue::as_usize)
                        .is_none()
                {
                    return Err("invalid named stream accounting".into());
                }
                terminal = true;
                if jsonl {
                    writeln!(out, "{data}")
                        .and_then(|_| out.flush())
                        .map_err(|e| e.to_string())?;
                }
            }
            _ => return Err("unexpected named stream event".into()),
        }
    }
}
fn session_turn(addr: SocketAddr, id: &str, prompt: &str, tokens: usize) -> R<(String, String)> {
    let data = format!("{{\"prompt\":{},\"max_tokens\":{tokens}}}", q(prompt));
    let (raw, v) = request(addr, "POST", &format!("/v1/sessions/{id}/turn"), &data)?.json()?;
    Ok((raw, field(&v, "text")?.to_owned()))
}
fn repl(addr: SocketAddr, tokens: usize) -> R<()> {
    let (_, v) = request(addr, "POST", "/v1/sessions", "{}")?.json()?;
    let id = sid(field(&v, "id")?)?;
    eprintln!("Session {id}. Enter /quit or EOF to close.");
    let run = (|| {
        let mut stdin = io::stdin().lock();
        loop {
            eprint!("ns> ");
            io::stderr().flush().map_err(|e| e.to_string())?;
            let mut limit = INPUT;
            let Some(l) = line(&mut stdin, &mut limit)? else {
                break;
            };
            let l = l.trim_end_matches(['\r', '\n']);
            if l == "/quit" {
                break;
            }
            if l.trim().is_empty() {
                continue;
            }
            let (_, t) = session_turn(addr, id, l, tokens)?;
            writeln!(io::stdout().lock(), "{t}").map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    let close = request(addr, "DELETE", &format!("/v1/sessions/{id}"), "").and_then(Reply::json);
    run.and(close.map(|_| ()))
}
fn generate(cmd: &str, o: &Options, addr: SocketAddr) -> R<()> {
    if (cmd == "fix") != o.preview {
        return Err("fix requires --preview; --preview is only valid for fix".into());
    }
    let candidates = match o.effort.as_deref().unwrap_or("instant") {
        "instant" => 1,
        "low" => 2,
        "medium" => 4,
        "high" => 8,
        _ => {
            return Err(
                "daemon supports instant, low, medium, high; use nsr task for other tiers".into(),
            );
        }
    };
    let tokens = o.tokens.unwrap_or(128);
    if o.session.is_some()
        && (!matches!(cmd, "ask" | "chat") || candidates != 1 || o.model.is_some())
    {
        return Err("--session supports instant ask/chat against the resident model".into());
    }
    if o.stream && (candidates != 1 || o.json) {
        return Err("streaming supports instant effort and text or --jsonl".into());
    }
    if cmd == "chat" && o.words.is_empty() && io::stdin().is_terminal() {
        if candidates != 1
            || o.stream
            || o.json
            || o.jsonl
            || o.session.is_some()
            || o.model.is_some()
        {
            return Err("interactive chat accepts --addr and --max-tokens only; supply a prompt for one-shot mode".into());
        }
        return repl(addr, tokens);
    }
    let p = input(&o.words)?;
    if let Some(id) = &o.session {
        if o.stream {
            let data = format!("{{\"prompt\":{},\"max_tokens\":{tokens}}}", q(&p));
            return named_stream(
                request(addr, "POST", &format!("/v1/sessions/{id}/stream"), &data)?,
                id,
                o.jsonl,
            );
        }
        let (raw, t) = session_turn(addr, id, &p, tokens)?;
        return print_result(&raw, &t, o);
    }
    let instruction = match cmd {
        "explain" => "Explain the supplied material. Identify the cause if it is a diagnostic.",
        "review" => {
            "Review the supplied code or diff and report concrete findings; do not make changes."
        }
        "fix" => "Preview a proposed fix as a diff only. Do not apply edits or invoke tools.",
        "test" => "Suggest tests for the supplied material. Do not execute anything.",
        _ => "Answer the user's request.",
    };
    let m = o
        .model
        .as_deref()
        .map(|m| format!("\"model\":{},", q(m)))
        .unwrap_or_default();
    if candidates > 1 {
        if tokens > 256 || tokens * candidates > 1024 {
            return Err("task supports at most 256 tokens per candidate and 1024 in total".into());
        }
        let task = format!("{instruction}\n\n{p}");
        if task.len() > 16 * 1024 {
            return Err("task instruction exceeds 16 KiB".into());
        }
        let body = format!(
            "{{{m}\"steps\":[{{\"instruction\":{},\"max_tokens\":{tokens},\"candidates\":{candidates}}}],\"temperature\":0.7}}",
            q(&task)
        );
        let (raw, v) = request(addr, "POST", "/v1/tasks", &body)?.json()?;
        return print_result(&raw, field(&v, "text")?, o);
    }
    let body = format!(
        "{{{m}\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"stream\":{},\"max_completion_tokens\":{tokens}}}",
        q(instruction),
        q(&p),
        o.stream
    );
    let response = request(addr, "POST", "/v1/chat/completions", &body)?;
    if o.stream {
        return stream(response, o.jsonl);
    }
    let (raw, v) = response.json()?;
    let msg = v
        .get("choices")
        .and_then(JsonValue::as_array)
        .and_then(|x| x.first())
        .and_then(|x| x.get("message"))
        .ok_or("missing chat message")?;
    print_result(&raw, field(msg, "content")?, o)
}
fn run() -> R<()> {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| {
            a.into_string()
                .map_err(|_| "arguments must be Unicode".to_owned())
        })
        .collect::<R<_>>()?;
    let Some((cmd, rest)) = args.split_first() else {
        println!("{USAGE}");
        return Ok(());
    };
    if matches!(cmd.as_str(), "help" | "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    if cmd == "memory" {
        return memory_cli::run(rest);
    }
    if let Some(delegate) = match cmd.as_str() {
        "serve" => Some("serve"),
        "doctor" => Some("doctor"),
        "benchmark" => Some("bench"),
        "agent" => Some("task"),
        _ => None,
    } {
        if cmd == "serve" {
            for (i, s) in rest.iter().enumerate() {
                if s == "--host"
                    && !rest.get(i + 1).is_some_and(|x| {
                        x.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback())
                    })
                {
                    return Err("ns serve accepts numeric loopback hosts only".into());
                }
            }
        }
        let path = std::env::current_exe()
            .map_err(|e| e.to_string())?
            .with_file_name(format!("nsr{}", std::env::consts::EXE_SUFFIX));
        let status = Command::new(path)
            .arg(delegate)
            .args(rest)
            .status()
            .map_err(|e| format!("cannot launch sibling nsr: {e}"))?;
        return if status.success() {
            Ok(())
        } else {
            Err(format!("nsr {delegate} exited {status}"))
        };
    }
    if cmd == "completion" {
        return completion_cli::run(rest);
    }
    if matches!(cmd.as_str(), "tokenize" | "detokenize") {
        return tokenization_cli::run(cmd, rest);
    }
    let o = options(rest)?;
    let ConnectionConfig {
        addr,
        unix_socket,
        windows_pipe,
    } = connection_config(o.addr.as_deref())?;
    if matches!(
        cmd.as_str(),
        "ask" | "chat" | "explain" | "review" | "fix" | "test"
    ) {
        return generate(cmd, &o, addr);
    }
    if o.stream
        || o.preview
        || o.model.is_some()
        || o.effort.is_some()
        || o.tokens.is_some()
        || o.session.is_some()
        || o.jsonl
    {
        return Err("generation option not valid for this command".into());
    }
    let words: Vec<_> = o.words.iter().map(String::as_str).collect();
    if cmd == "sessions" && words.as_slice() == ["restore"] {
        if io::stdin().is_terminal() {
            return Err("pipe an exported JSON transcript into ns sessions restore".into());
        }
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.is_empty() || bytes.len() > 1024 * 1024 {
            return Err("session snapshot must be 1..1 MiB".into());
        }
        let body = std::str::from_utf8(&bytes).map_err(|_| "snapshot must be UTF-8")?;
        let (raw, _) = request(addr, "POST", "/v1/sessions/restore", body)?.json()?;
        return writeln!(io::stdout().lock(), "{raw}").map_err(|e| e.to_string());
    }
    let (method, path, payload) = match (cmd.as_str(), words.as_slice()) {
        ("config", []) => {
            let socket = unix_socket
                .as_ref()
                .map(|p| {
                    p.to_str()
                        .map(q)
                        .ok_or("NS_UNIX_SOCKET path must be Unicode to display config")
                })
                .transpose()?
                .unwrap_or_else(|| "null".to_owned());
            let pipe = windows_pipe
                .as_ref()
                .map(|name| pipe_name(name).map(q))
                .transpose()?
                .unwrap_or_else(|| "null".to_owned());
            let address = if unix_socket.is_some() || windows_pipe.is_some() {
                "null".to_owned()
            } else {
                q(&addr.to_string())
            };
            println!(
                "{{\"addr\":{address},\"unix_socket\":{socket},\"windows_pipe\":{pipe},\"effort\":\"instant\",\"max_tokens\":128,\"input_limit_bytes\":{INPUT},\"read_deadline_seconds\":120}}"
            );
            return Ok(());
        }
        ("status", []) => ("GET", "/health".to_owned(), ""),
        ("models", []) => ("GET", "/v1/models".to_owned(), ""),
        ("sessions", [] | ["list"]) => ("GET", "/v1/sessions".to_owned(), ""),
        ("sessions", ["create"]) => ("POST", "/v1/sessions".to_owned(), "{}"),
        ("sessions", ["export", id]) => ("GET", format!("/v1/sessions/{}/snapshot", sid(id)?), ""),
        ("sessions", ["close", id]) => ("DELETE", format!("/v1/sessions/{}", sid(id)?), ""),
        ("sessions", ["cancel", id]) => ("POST", format!("/v1/sessions/{}/cancel", sid(id)?), "{}"),
        _ => {
            return Err(format!(
                "unknown command or arguments: {cmd}; see ns --help"
            ));
        }
    };
    let (raw, _) = request(addr, method, &path, payload)?.json()?;
    writeln!(io::stdout().lock(), "{raw}").map_err(|e| e.to_string())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ns: {e}");
            ExitCode::FAILURE
        }
    }
}
