//! Shared local Windows pipe primitives (Win32, overlapped I/O only).
use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{
    ERROR_BROKEN_PIPE, ERROR_INSUFFICIENT_BUFFER, ERROR_IO_PENDING, ERROR_NO_DATA,
    ERROR_PIPE_NOT_CONNECTED, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::{GetTokenInformation, PSID, TOKEN_QUERY, TOKEN_USER, TokenUser};
use windows_sys::Win32::Storage::FileSystem::{ReadFile, WriteFile};
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, INFINITE, OpenProcessToken, WaitForSingleObject,
};

pub(super) fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s)
}
pub(super) fn timed_out() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "named pipe deadline exceeded")
}
pub(super) fn pipe_name(name: &str) -> io::Result<Vec<u16>> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        || matches!(name, "." | "..")
    {
        return Err(invalid(
            "pipe name must be 1..64 ASCII letters, digits, dot, underscore or hyphen",
        ));
    }
    Ok(format!(r"\\.\pipe\{name}")
        .encode_utf16()
        .chain([0])
        .collect())
}

/// Caller must transfer unique ownership of a newly acquired closable handle
/// (or a null/invalid failure sentinel). Never pass a pseudo-handle here.
pub(super) unsafe fn owned(handle: HANDLE) -> io::Result<OwnedHandle> {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: enforced by the caller's ownership contract; neither failure sentinel is adopted.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}
pub(super) fn raw(handle: &OwnedHandle) -> HANDLE {
    handle.as_raw_handle()
}

/// Aligned token buffer owns TOKEN_USER and the SID pointed to by its interior field.
pub(super) struct TokenSid(Vec<usize>);
impl TokenSid {
    /// Caller supplies a valid process handle for the duration of this call.
    pub(super) unsafe fn for_process(process: HANDLE) -> io::Result<Self> {
        let mut token: HANDLE = null_mut();
        // SAFETY: valid process handle from caller, TOKEN_QUERY only, writable out parameter.
        if unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut token) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: OpenProcessToken succeeded, transfers newly owned handle.
        let token = unsafe { owned(token) }?;
        let mut len = 0u32;
        // SAFETY: null buffer with zero size is the documented length query.
        if unsafe { GetTokenInformation(raw(&token), TokenUser, null_mut(), 0, &mut len) } != 0
            || io::Error::last_os_error().raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32)
            || (len as usize) < std::mem::size_of::<TOKEN_USER>()
            || len > 64 * 1024
        {
            return Err(invalid("cannot obtain bounded TokenUser size"));
        }
        let mut storage = vec![0usize; (len as usize).div_ceil(std::mem::size_of::<usize>())];
        // SAFETY: token valid; storage is aligned, holds len bytes, and never resized thereafter.
        if unsafe {
            GetTokenInformation(
                raw(&token),
                TokenUser,
                storage.as_mut_ptr().cast(),
                len,
                &mut len,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(storage))
    }

    pub(super) fn current() -> io::Result<Self> {
        // SAFETY: process pseudo-handle is always valid for process token query; not adopted.
        unsafe { Self::for_process(GetCurrentProcess()) }
    }

    /// The returned SID is borrowed from self; caller must retain self while using it.
    pub(super) fn sid(&self) -> PSID {
        // SAFETY: successful TokenUser query populated aligned TOKEN_USER at the start.
        unsafe { (*(self.0.as_ptr().cast::<TOKEN_USER>())).User.Sid }
    }
}

pub(super) fn millis_left(deadline: Option<Instant>) -> io::Result<u32> {
    let Some(end) = deadline else {
        return Ok(INFINITE);
    };
    let left = end
        .checked_duration_since(Instant::now())
        .filter(|t| !t.is_zero())
        .ok_or_else(timed_out)?;
    Ok(left
        .as_millis()
        .saturating_add(1)
        .min(u128::from(INFINITE - 1)) as u32)
}
pub(super) fn limit(timeout: Duration) -> io::Result<Instant> {
    if timeout.is_zero() {
        return Err(invalid("named pipe timeout must be nonzero"));
    }
    Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| invalid("named pipe timeout overflow"))
}

pub(super) struct RawPipe(pub(super) OwnedHandle);
impl RawPipe {
    /// Start exactly one overlapped Win32 operation. The callback must return
    /// status (last OS error for FALSE), retaining no pointers except through
    /// that pending operation. Buffers must remain alive through this call.
    pub(super) unsafe fn operation(
        &mut self,
        deadline: Option<Instant>,
        start: impl FnOnce(HANDLE, *mut OVERLAPPED) -> io::Result<()>,
    ) -> io::Result<usize> {
        millis_left(deadline)?;
        // SAFETY: new unnamed manual-reset event; null security attributes, noninheritable.
        let event = unsafe { owned(CreateEventW(null(), 1, 0, null())) }?;
        let mut op = OVERLAPPED {
            hEvent: raw(&event),
            ..Default::default()
        };
        let h = raw(&self.0);
        let op = &raw mut op;
        let pending = match start(h, op) {
            Ok(()) => false,
            Err(e) if e.raw_os_error() == Some(ERROR_IO_PENDING as i32) => true,
            Err(e) => return Err(e),
        };
        let mut bytes = 0u32;
        if pending {
            let wait = millis_left(deadline).and_then(|ms| {
                // SAFETY: dedicated event remains open and OVERLAPPED storage remains valid.
                match unsafe { WaitForSingleObject(raw(&event), ms) } {
                    WAIT_OBJECT_0 => Ok(()),
                    WAIT_TIMEOUT => Err(timed_out()),
                    _ => Err(io::Error::last_os_error()),
                }
            });
            if let Err(e) = wait {
                // SAFETY: cancel only our exact in-flight OVERLAPPED; drain completion even
                // if cancellation raced normal completion. Storage/event/buffer may not
                // be released until completion has been collected. No detached worker.
                unsafe {
                    CancelIoEx(h, op);
                    GetOverlappedResult(h, op, &mut bytes, 1);
                }
                return Err(e);
            }
        }
        // SAFETY: immediate completion or operation-specific event signaled; wait for its
        // result before any borrowing buffer, event or OVERLAPPED can leave scope.
        if unsafe { GetOverlappedResult(h, op, &mut bytes, 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(bytes as usize)
    }

    pub(super) fn read(&mut self, buf: &mut [u8], deadline: Option<Instant>) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let size = u32::try_from(buf.len()).map_err(|_| invalid("oversized pipe read"))?;
        // SAFETY: RawPipe owns a local overlapped handle; buffer is uniquely borrowed and
        // remains alive until operation completes or cancellation has drained.
        let result = unsafe {
            self.operation(deadline, |h, op| {
                if ReadFile(h, buf.as_mut_ptr(), size, null_mut(), op) == 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(())
                }
            })
        };
        match result {
            Err(e)
                if matches!(
                    e.raw_os_error().map(|n| n as u32),
                    Some(ERROR_BROKEN_PIPE | ERROR_NO_DATA | ERROR_PIPE_NOT_CONNECTED)
                ) =>
            {
                Ok(0)
            }
            other => other,
        }
    }

    pub(super) fn write(&mut self, buf: &[u8], deadline: Option<Instant>) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let size = u32::try_from(buf.len()).map_err(|_| invalid("oversized pipe write"))?;
        // SAFETY: immutable borrowed buffer and owned overlapped pipe remain live until
        // completed/cancelled/drained; kernel only reads the specified bytes.
        unsafe {
            self.operation(deadline, |h, op| {
                if WriteFile(h, buf.as_ptr(), size, null_mut(), op) == 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(())
                }
            })
        }
    }
}
