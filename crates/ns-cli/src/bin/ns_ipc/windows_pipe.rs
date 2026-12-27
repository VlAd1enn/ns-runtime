//! Windows client endpoint for ns_ipc. Request is raw HTTP; replies are
//! framed to provide EOF without the unbounded pipe FlushFileBuffers call.
#[path = "windows_common.rs"]
mod common;
use common::{RawPipe, TokenSid, invalid, limit, millis_left, owned, pipe_name, raw};
use std::io::{self, Read, Write};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{
    ERROR_FILE_NOT_FOUND, ERROR_PIPE_BUSY, GENERIC_READ, GENERIC_WRITE,
};
use windows_sys::Win32::Security::EqualSid;
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAG_OVERLAPPED, OPEN_EXISTING, SECURITY_IDENTIFICATION,
    SECURITY_SQOS_PRESENT,
};
use windows_sys::Win32::System::Pipes::GetNamedPipeServerProcessId;
use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};

const FRAME: usize = 8192;

fn authenticate(pipe: &RawPipe) -> io::Result<()> {
    let mut pid = 0u32;
    // SAFETY: valid connected local pipe and writable u32 PID.
    if unsafe { GetNamedPipeServerProcessId(raw(&pipe.0), &mut pid) } == 0 || pid == 0 {
        return Err(io::Error::other(
            "cannot authenticate named pipe server process",
        ));
    }
    // SAFETY: OpenProcess returns a new noninheritable handle or null. Read-only token query access.
    let server = unsafe { owned(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)) }?;
    // SAFETY: process handle is owned, valid and lives through the token query.
    let peer = unsafe { TokenSid::for_process(raw(&server)) }?;
    let me = TokenSid::current()?;
    // SAFETY: both SIDs remain live in their aligned Windows-populated token buffers.
    if unsafe { EqualSid(peer.sid(), me.sid()) } == 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "named pipe server user differs from current user",
        ));
    }
    Ok(())
}

pub(super) struct PipeStream {
    pipe: RawPipe,
    read_timeout: Duration,
    write_timeout: Duration,
    remaining: usize,
    eof: bool,
    failed: bool,
}
impl PipeStream {
    pub(super) fn connect(name: &str, timeout: Duration) -> io::Result<Self> {
        let path = pipe_name(name)?;
        let end = limit(timeout)?;
        loop {
            let ms = millis_left(Some(end))?;
            // SAFETY: validated local, NUL-terminated pipe name. No inheritable handles,
            // no remote namespace; OPEN_EXISTING only; identification cannot impersonate.
            let handle = unsafe {
                owned(CreateFileW(
                    path.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                    null_mut(),
                ))
            };
            match handle {
                Ok(h) => {
                    let pipe = RawPipe(h);
                    authenticate(&pipe)?;
                    millis_left(Some(end))?;
                    return Ok(Self {
                        pipe,
                        read_timeout: Duration::from_secs(120),
                        write_timeout: Duration::from_secs(5),
                        remaining: 0,
                        eof: false,
                        failed: false,
                    });
                }
                Err(e)
                    if matches!(
                        e.raw_os_error().map(|n| n as u32),
                        Some(ERROR_PIPE_BUSY | ERROR_FILE_NOT_FOUND)
                    ) =>
                {
                    // CreateFile is tried non-blocking for unavailable pipe instances.
                    std::thread::sleep(Duration::from_millis(u64::from(ms.min(10))));
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub(super) fn set_read_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.read_timeout = timeout
            .filter(|t| !t.is_zero())
            .ok_or_else(|| invalid("nonzero finite read timeout required"))?;
        Ok(())
    }
    pub(super) fn set_write_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.write_timeout = timeout
            .filter(|t| !t.is_zero())
            .ok_or_else(|| invalid("nonzero finite write timeout required"))?;
        Ok(())
    }

    fn exact(&mut self, mut buf: &mut [u8], end: Instant) -> io::Result<()> {
        while !buf.is_empty() {
            let n = self.pipe.read(buf, Some(end))?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "pipe closed before complete response frame",
                ));
            }
            buf = &mut buf[n..];
        }
        Ok(())
    }

    fn read_framed(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.eof || buf.is_empty() {
            return Ok(0);
        }
        let end = limit(self.read_timeout)?;
        if self.remaining == 0 {
            let mut size = [0u8; 4];
            self.exact(&mut size, end)?;
            self.remaining = u32::from_le_bytes(size) as usize;
            if self.remaining > FRAME {
                return Err(invalid("oversized pipe response frame"));
            }
            if self.remaining == 0 {
                self.eof = true;
                return Ok(0);
            }
        }
        let n = self.remaining.min(buf.len());
        self.exact(&mut buf[..n], end)?;
        self.remaining -= n;
        Ok(n)
    }
}
impl Read for PipeStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::Error::other("named pipe no longer usable"));
        }
        let result = self.read_framed(buf);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
impl Write for PipeStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::Error::other("named pipe no longer usable"));
        }
        let result = self.pipe.write(buf, Some(limit(self.write_timeout)?));
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    fn flush(&mut self) -> io::Result<()> {
        // Writes complete before return; FlushFileBuffers can block without any deadline.
        Ok(())
    }
}
