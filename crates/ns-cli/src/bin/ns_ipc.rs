//! Explicit Unix-domain socket transport bridge to an already-running local Neural Systems daemon.
//! No service installation, remote upstream, model load, or user configuration change.
#[cfg(any(unix, windows))]
mod wire {
    use std::io::{self, BufRead, BufReader, Read};
    const HEADER: usize = 32 * 1024;
    const BODY: usize = 2 * 1024 * 1024;
    pub(super) const RESPONSE: usize = BODY + HEADER;
    fn invalid(msg: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, msg)
    }
    pub(super) fn request(stream: impl Read) -> io::Result<Vec<u8>> {
        let mut reader = BufReader::new(stream);
        let mut bytes = Vec::new();
        let mut content = None;
        let mut host = false;
        let mut first = true;
        loop {
            let mut line = Vec::new();
            let allowance = HEADER
                .checked_sub(bytes.len())
                .ok_or_else(|| invalid("IPC header too large"))?;
            let n = (&mut reader)
                .take((allowance + 1) as u64)
                .read_until(b'\n', &mut line)?;
            if n == 0 || n > allowance || !line.ends_with(b"\r\n") {
                return Err(invalid("incomplete or oversized IPC header"));
            }
            if first {
                let text =
                    std::str::from_utf8(&line).map_err(|_| invalid("invalid request line"))?;
                if text[..text.len() - 2]
                    .bytes()
                    .any(|b| b < 0x20 || b == 0x7f)
                {
                    return Err(invalid("invalid IPC request control character"));
                }
                let fields: Vec<_> = text.split_ascii_whitespace().collect();
                if fields.len() != 3
                    || !matches!(fields[0], "GET" | "POST" | "DELETE" | "OPTIONS")
                    || !fields[1].starts_with('/')
                    || fields[1].starts_with("//")
                    || fields[2] != "HTTP/1.1"
                {
                    return Err(invalid("expected one local origin-form HTTP/1.1 request"));
                }
                first = false;
            } else if line != b"\r\n" {
                let text =
                    std::str::from_utf8(&line).map_err(|_| invalid("invalid header UTF-8"))?;
                if text[..text.len() - 2]
                    .bytes()
                    .any(|b| b < 0x20 && b != 9 || b == 0x7f)
                {
                    return Err(invalid("invalid IPC header control character"));
                }
                let (name, value) = text
                    .split_once(':')
                    .ok_or_else(|| invalid("invalid header"))?;
                if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                {
                    return Err(invalid("invalid IPC header name"));
                }
                if name.eq_ignore_ascii_case("transfer-encoding") {
                    return Err(invalid("transfer encoding not supported"));
                }
                if name.eq_ignore_ascii_case("content-length") {
                    if content.is_some() {
                        return Err(invalid("duplicate Content-Length"));
                    }
                    let n = value
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| invalid("invalid Content-Length"))?;
                    if n > BODY {
                        return Err(invalid("request body too large"));
                    }
                    content = Some(n);
                }
                if name.eq_ignore_ascii_case("host") {
                    if host || !value.trim().eq_ignore_ascii_case("localhost") {
                        return Err(invalid("IPC Host must be exactly localhost"));
                    }
                    host = true;
                }
            }
            let blank = line == b"\r\n";
            bytes.extend_from_slice(&line);
            if blank {
                break;
            }
        }
        if !host {
            return Err(invalid("missing local Host"));
        }
        let end = bytes.len();
        bytes.resize(end + content.unwrap_or(0), 0);
        reader.read_exact(&mut bytes[end..])?;
        Ok(bytes)
    }
}
#[cfg(windows)]
#[path = "ns_ipc/windows_server.rs"]
mod windows_server;
#[cfg(unix)]
mod unix {
    use super::wire::{RESPONSE, request};
    use std::fs;
    use std::io::{self, Read, Write};
    use std::net::{Shutdown, SocketAddr, TcpStream};
    use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant};
    const WORKERS: usize = 8;
    const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
    const RESPONSE_TIMEOUT: Duration = Duration::from_secs(120);
    struct Cleanup {
        path: PathBuf,
        dev: u64,
        ino: u64,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            // Refuse to remove a replacement path or non-socket.
            if fs::symlink_metadata(&self.path).is_ok_and(|m| {
                m.file_type().is_socket() && m.dev() == self.dev && m.ino() == self.ino
            }) {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
    fn invalid(msg: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, msg)
    }
    fn left(deadline: Instant) -> io::Result<Duration> {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "IPC deadline exceeded"))
    }
    struct TimedUnix<'a> {
        stream: &'a mut UnixStream,
        deadline: Instant,
    }
    impl Read for TimedUnix<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.stream.set_read_timeout(Some(left(self.deadline)?))?;
            self.stream.read(buf)
        }
    }
    fn handle(mut client: UnixStream, upstream: SocketAddr) -> io::Result<()> {
        let req = match request(TimedUnix {
            stream: &mut client,
            deadline: Instant::now() + REQUEST_TIMEOUT,
        }) {
            Ok(r) => r,
            Err(e) => {
                let _ = client.set_write_timeout(Some(Duration::from_secs(1)));
                let _ = client.write_all(
                    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                return Err(e);
            }
        };
        let mut peer = TcpStream::connect_timeout(&upstream, Duration::from_secs(3))?;
        peer.set_write_timeout(Some(Duration::from_secs(5)))?;
        peer.write_all(&req)?;
        let deadline = Instant::now() + RESPONSE_TIMEOUT;
        let mut total = 0usize;
        let mut buf = [0u8; 8192];
        loop {
            peer.set_read_timeout(Some(left(deadline)?))?;
            let n = peer.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total = total
                .checked_add(n)
                .ok_or_else(|| invalid("response overflow"))?;
            if total > RESPONSE {
                return Err(invalid("IPC response too large"));
            }
            client.set_write_timeout(Some(left(deadline)?.min(Duration::from_secs(5))))?;
            if let Err(e) = client.write_all(&buf[..n]).and_then(|_| client.flush()) {
                let _ = peer.shutdown(Shutdown::Both);
                return Err(e);
            }
        }
        Ok(())
    }
    fn private_path(path: &Path) -> io::Result<PathBuf> {
        if !path.is_absolute() {
            return Err(invalid("--socket must be an absolute path"));
        }
        let name = path
            .file_name()
            .ok_or_else(|| invalid("socket needs a name"))?;
        let parent = path
            .parent()
            .ok_or_else(|| invalid("socket needs a parent"))?
            .canonicalize()?;
        let md = fs::metadata(&parent)?;
        // Socket is inaccessible to other principals even before any connection;
        // require an existing private directory, not /tmp or a shared parent.
        if !md.is_dir() || md.permissions().mode() & 0o077 != 0 {
            return Err(invalid(
                "socket parent must be an existing private directory (mode 0700)",
            ));
        }
        let result = parent.join(name);
        match fs::symlink_metadata(&result) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(result),
            Ok(_) => Err(invalid(
                "socket path already exists; refusing to replace it",
            )),
            Err(e) => Err(e),
        }
    }
    pub fn run() -> io::Result<()> {
        let mut args = std::env::args_os().skip(1);
        let mut path = None;
        let mut upstream = None;
        let mut max = None;
        while let Some(a) = args.next() {
            match a.to_str() {
                Some("--socket") if path.is_none() => {
                    path = Some(PathBuf::from(
                        args.next().ok_or_else(|| invalid("missing socket"))?,
                    ))
                }
                Some("--upstream") if upstream.is_none() => {
                    let a: SocketAddr = args
                        .next()
                        .and_then(|s| s.into_string().ok())
                        .and_then(|s| s.parse().ok())
                        .filter(|a: &SocketAddr| a.ip().is_loopback() && a.port() != 0)
                        .ok_or_else(|| invalid("upstream must be numeric loopback IP:PORT"))?;
                    upstream = Some(a);
                }
                Some("--max-connections") if max.is_none() => {
                    max = Some(
                        args.next()
                            .and_then(|x| x.into_string().ok())
                            .and_then(|x| x.parse::<usize>().ok())
                            .filter(|n| (1..=1024).contains(n))
                            .ok_or_else(|| invalid("max connections must be 1..1024"))?,
                    )
                }
                _ => {
                    return Err(invalid(
                        "usage: ns_ipc --socket /private/path --upstream 127.0.0.1:8080 [--max-connections N]",
                    ));
                }
            }
        }
        let path = private_path(&path.ok_or_else(|| invalid("missing socket"))?)?;
        let upstream = upstream.ok_or_else(|| invalid("missing upstream"))?;
        let listener = UnixListener::bind(&path)?;
        let md = fs::symlink_metadata(&path)?;
        if !md.file_type().is_socket() {
            return Err(invalid("bound path is not a socket"));
        }
        let _cleanup = Cleanup {
            path: path.clone(),
            dev: md.dev(),
            ino: md.ino(),
        };
        listener.set_nonblocking(true)?;
        println!(
            "Neural Systems local Unix socket bridge ready at {}",
            path.display()
        );
        let mut workers: Vec<thread::JoinHandle<()>> = Vec::new();
        let mut accepted = 0usize;
        while max.is_none_or(|n| accepted < n) {
            let mut running = Vec::new();
            for worker in workers.drain(..) {
                if worker.is_finished() {
                    let _ = worker.join();
                } else {
                    running.push(worker)
                }
            }
            workers = running;
            match listener.accept() {
                Ok((mut client, _)) => {
                    accepted += 1;
                    if workers.len() >= WORKERS {
                        let _ = client.set_write_timeout(Some(Duration::from_secs(1)));
                        let _=client.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    } else {
                        workers.push(thread::spawn(move || {
                            let _ = handle(client, upstream);
                        }));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(e),
            }
        }
        for worker in workers {
            let _ = worker.join();
        }
        Ok(())
    }
}
fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    {
        match unix::run() {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ns_ipc: {e}");
                std::process::ExitCode::FAILURE
            }
        }
    }
    #[cfg(windows)]
    {
        match windows_server::run() {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ns_ipc: {e}");
                std::process::ExitCode::FAILURE
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        eprintln!("ns_ipc: local socket and Windows pipe bridges unavailable on this target");
        std::process::ExitCode::FAILURE
    }
}
