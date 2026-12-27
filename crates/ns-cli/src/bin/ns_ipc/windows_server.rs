//! Single-instance current-user local named pipe relay; bounded request and response.
#[path = "windows_common.rs"]
mod common;
use common::{RawPipe, TokenSid, invalid, limit, owned, pipe_name, raw};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::ptr::null_mut;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{
    ERROR_NO_DATA, ERROR_PIPE_CONNECTED, ERROR_PIPE_NOT_CONNECTED, LocalFree,
};
use windows_sys::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX,
};
use windows_sys::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
    PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
};

const FRAME: usize = 8192;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(120);
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

struct LocalPtr(*mut std::ffi::c_void);
impl Drop for LocalPtr {
    fn drop(&mut self) {
        // SAFETY: Windows conversion functions transfer LocalAlloc-owned memory to us exactly once.
        unsafe {
            LocalFree(self.0);
        }
    }
}

fn server_pipe(name: &str) -> io::Result<RawPipe> {
    let path = pipe_name(name)?;
    let owner = TokenSid::current()?;
    let mut sid = null_mut();
    // SAFETY: current TokenUser SID valid and live; writable PWSTR out parameter.
    if unsafe { ConvertSidToStringSidW(owner.sid(), &mut sid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let _free_sid = LocalPtr(sid.cast());
    let mut len = 0usize;
    loop {
        // SAFETY: successful ConvertSidToStringSidW returns a NUL-terminated UTF-16
        // string; scan until first terminator, with a conservative SID string bound.
        if unsafe { *sid.add(len) } == 0 {
            break;
        }
        len += 1;
        if len >= 256 {
            return Err(invalid("unexpected SID string length"));
        }
    }
    // SAFETY: len was obtained by scanning this live allocation to its terminator.
    let sid_string = String::from_utf16(unsafe { std::slice::from_raw_parts(sid, len) })
        .map_err(|_| invalid("invalid SID string"))?;
    // Explicit protected DACL: deny network logons, grant access only to process TokenUser.
    // No default inherited ACL, Everyone, built-in Users, or anonymous allowance.
    let sddl: Vec<u16> = format!("D:P(D;;GA;;;NU)(A;;GA;;;{sid_string})")
        .encode_utf16()
        .chain([0])
        .collect();
    let mut descriptor = null_mut();
    // SAFETY: NUL-terminated generated SDDL; conversion returns LocalAlloc-owned descriptor.
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let _free_descriptor = LocalPtr(descriptor);
    let attrs = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: descriptor,
        bInheritHandle: 0,
    };
    // SAFETY: valid NUL-terminated local name, ACL and attributes live through creation;
    // new overlapped noninheritable handle, one instance, first-instance protection,
    // OS rejects remote clients. The kernel copies the security descriptor.
    let handle = unsafe {
        owned(CreateNamedPipeW(
            path.as_ptr(),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            1,
            16 * 1024,
            16 * 1024,
            1000,
            &attrs,
        ))
    }?;
    Ok(RawPipe(handle))
}

fn accept(pipe: &mut RawPipe) -> io::Result<()> {
    // SAFETY: valid server pipe, one exclusive outstanding connection operation.
    // No peer admitted yet; waiting for a connection is intentionally unbounded.
    let result = unsafe {
        pipe.operation(None, |h, op| {
            if ConnectNamedPipe(h, op) == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        })
    };
    match result {
        Err(e) if e.raw_os_error() == Some(ERROR_PIPE_CONNECTED as i32) => Ok(()),
        other => other.map(|_| ()),
    }
}

fn disconnect(pipe: &RawPipe) -> io::Result<()> {
    // SAFETY: pipe owned; all outstanding ops were completed/cancelled/drained.
    if unsafe { DisconnectNamedPipe(raw(&pipe.0)) } == 0 {
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(ERROR_PIPE_NOT_CONNECTED as i32) {
            return Err(e);
        }
    }
    Ok(())
}

struct TimedPipe<'a> {
    pipe: &'a mut RawPipe,
    deadline: Instant,
}
impl Read for TimedPipe<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.pipe.read(buf, Some(self.deadline))
    }
}
fn send(pipe: &mut RawPipe, mut bytes: &[u8], end: Instant) -> io::Result<()> {
    while !bytes.is_empty() {
        let n = pipe.write(bytes, Some(end))?;
        if n == 0 {
            return Err(io::Error::from(io::ErrorKind::WriteZero));
        }
        bytes = &bytes[n..];
    }
    Ok(())
}
fn frame(pipe: &mut RawPipe, bytes: &[u8], deadline: Instant) -> io::Result<()> {
    if bytes.len() > FRAME {
        return Err(invalid("pipe frame exceeds limit"));
    }
    let end = limit(WRITE_TIMEOUT)?.min(deadline);
    send(pipe, &(bytes.len() as u32).to_le_bytes(), end)?;
    send(pipe, bytes, end)
}

fn finish(pipe: &mut RawPipe, deadline: Instant) -> io::Result<()> {
    frame(pipe, &[], deadline)?;
    // Wait a bounded interval for the peer to close after receiving final frame.
    // Never use FlushFileBuffers: an idle peer could block it indefinitely.
    let end = limit(WRITE_TIMEOUT)?.min(deadline);
    if pipe.read(&mut [0u8; 1], Some(end))? != 0 {
        return Err(invalid("only one request per pipe connection"));
    }
    Ok(())
}
fn reject(pipe: &mut RawPipe) {
    if let Ok(end) = limit(WRITE_TIMEOUT) {
        let msg = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = frame(pipe, msg, end).and_then(|_| finish(pipe, end));
    }
}
fn handle(pipe: &mut RawPipe, upstream: SocketAddr) -> io::Result<()> {
    let req = match super::wire::request(TimedPipe {
        pipe,
        deadline: limit(REQUEST_TIMEOUT)?,
    }) {
        Ok(r) => r,
        Err(e) => {
            reject(pipe);
            return Err(e);
        }
    };
    let mut peer = TcpStream::connect_timeout(&upstream, Duration::from_secs(3))?;
    let write_end = limit(WRITE_TIMEOUT)?;
    let mut request = req.as_slice();
    while !request.is_empty() {
        let left = write_end
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(common::timed_out)?;
        peer.set_write_timeout(Some(left))?;
        let n = peer.write(request)?;
        if n == 0 {
            return Err(io::Error::from(io::ErrorKind::WriteZero));
        }
        request = &request[n..];
    }
    let end = limit(RESPONSE_TIMEOUT)?;
    let mut total = 0usize;
    let mut buf = [0u8; FRAME];
    loop {
        let left = end
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(common::timed_out)?;
        peer.set_read_timeout(Some(left))?;
        let n = peer.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total
            .checked_add(n)
            .ok_or_else(|| invalid("pipe response size overflow"))?;
        if total > super::wire::RESPONSE {
            return Err(invalid("pipe response too large"));
        }
        frame(pipe, &buf[..n], end)?;
    }
    finish(pipe, end)
}
pub(super) fn run() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut name = None;
    let mut upstream = None;
    let mut max = None;
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--pipe") if name.is_none() => {
                let v = args
                    .next()
                    .and_then(|s| s.into_string().ok())
                    .ok_or_else(|| invalid("missing pipe name"))?;
                pipe_name(&v)?;
                name = Some(v);
            }
            Some("--upstream") if upstream.is_none() => {
                upstream = Some(
                    args.next()
                        .and_then(|s| s.into_string().ok())
                        .and_then(|s| s.parse::<SocketAddr>().ok())
                        .filter(|a| a.ip().is_loopback() && a.port() != 0)
                        .ok_or_else(|| invalid("upstream must be numeric loopback IP:PORT"))?,
                );
            }
            Some("--max-connections") if max.is_none() => {
                max = Some(
                    args.next()
                        .and_then(|s| s.into_string().ok())
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|n| (1..=1024).contains(n))
                        .ok_or_else(|| invalid("max connections must be 1..1024"))?,
                );
            }
            _ => {
                return Err(invalid(
                    "usage: ns_ipc --pipe NAME --upstream 127.0.0.1:8080 [--max-connections N]",
                ));
            }
        }
    }
    let name = name.ok_or_else(|| invalid("missing pipe name"))?;
    let upstream = upstream.ok_or_else(|| invalid("missing upstream"))?;
    let mut pipe = server_pipe(&name)?;
    println!("Neural Systems local Windows named pipe bridge ready: {name}");
    io::stdout().flush()?;
    let mut accepted = 0usize;
    while max.is_none_or(|n| accepted < n) {
        match accept(&mut pipe) {
            Ok(()) => {}
            Err(e) if e.raw_os_error() == Some(ERROR_NO_DATA as i32) => {
                // Client opened and closed before ConnectNamedPipe.
                disconnect(&pipe)?;
                accepted += 1;
                continue;
            }
            Err(e) => return Err(e),
        }
        accepted = accepted.saturating_add(1);
        // Client-specific protocol/I/O failures do not terminate the local service.
        // Never log arbitrary request text or authorization headers.
        let _ = handle(&mut pipe, upstream);
        disconnect(&pipe)?;
    }
    Ok(())
}
