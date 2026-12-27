//! Process-local bridge from console/termination signals to InferenceServer's
//! existing cooperative shutdown handle. Never invoke runtime code in a handler.
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

static SIGNALLED: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);

#[derive(Debug)]
pub(crate) struct SignalBridge {
    registration: Option<platform::Registration>,
    stop: Arc<AtomicBool>,
    monitor: Option<JoinHandle<()>>,
}

impl SignalBridge {
    pub(crate) fn install(shutdown: Arc<AtomicBool>) -> io::Result<Self> {
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "signal bridge already installed",
            ));
        }
        SIGNALLED.store(false, Ordering::Relaxed);
        let registration = match platform::Registration::install() {
            Ok(value) => value,
            Err(error) => {
                INSTALLED.store(false, Ordering::Release);
                return Err(error);
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);
        let monitor = match thread::Builder::new()
            .name("nc-server-signal".into())
            .spawn(move || {
                while !stop_worker.load(Ordering::Acquire) {
                    if SIGNALLED.load(Ordering::Relaxed) {
                        shutdown.store(true, Ordering::Release);
                        return;
                    }
                    thread::park_timeout(Duration::from_millis(10));
                }
            }) {
            Ok(worker) => worker,
            Err(error) => {
                drop(registration);
                INSTALLED.store(false, Ordering::Release);
                return Err(error);
            }
        };
        Ok(Self {
            registration: Some(registration),
            stop,
            monitor: Some(monitor),
        })
    }
}

impl Drop for SignalBridge {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.monitor.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
        // Callback storage is process-static even if OS delivery races removal.
        drop(self.registration.take());
        INSTALLED.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use windows_sys::Win32::System::Console::{
        CTRL_BREAK_EVENT, CTRL_C_EVENT, SetConsoleCtrlHandler,
    };

    unsafe extern "system" fn handler(kind: u32) -> i32 {
        if matches!(kind, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
            SIGNALLED.store(true, Ordering::Relaxed);
            1
        } else {
            // Leave console close/logoff/shutdown to the normal OS behavior.
            0
        }
    }

    #[derive(Debug)]
    pub(super) struct Registration;

    impl Registration {
        pub(super) fn install() -> io::Result<Self> {
            // SAFETY: handler has the exact PHANDLER_ROUTINE ABI and remains
            // valid for the process lifetime. Its only effect is a static atomic.
            if unsafe { SetConsoleCtrlHandler(Some(handler), 1) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self)
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            // SAFETY: this registration owns one successful registration of
            // exactly this callback; remove the same function pointer once.
            if unsafe { SetConsoleCtrlHandler(Some(handler), 0) } == 0 {
                eprintln!("Warning: could not remove console signal handler");
            }
        }
    }
}

// Keep the direct C binding limited to the validated deployment ABI. On
// Linux x86_64 (SysV/glibc and musl), libc's signal() takes and returns a
// pointer-sized code address in the same integer-class registers as a data
// pointer. A raw pointer transports previous handler values INCLUDING the
// distinguished SIG_ERR (-1), SIG_DFL (0) and SIG_IGN (1) without constructing
// an invalid Rust function pointer or dereferencing any of them.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod platform {
    use super::*;
    use std::ffi::c_int;

    // Linux x86_64 signal numbers, not portable across arbitrary Unix ABIs.
    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;

    #[link(name = "c")]
    unsafe extern "C" {
        fn signal(sig: c_int, handler: *const ()) -> *const ();
    }

    extern "C" fn handler(_number: c_int) {
        // Async-signal-safe on the supported x86_64 ABI: Rust's lock-free
        // byte atomic store, no mutex, allocation, I/O, or runtime calls.
        SIGNALLED.store(true, Ordering::Relaxed);
    }

    fn failed(value: *const ()) -> bool {
        value.addr() == usize::MAX
    }

    #[derive(Debug)]
    pub(super) struct Registration {
        old_int: *const (),
        old_term: *const (),
    }

    impl Registration {
        pub(super) fn install() -> io::Result<Self> {
            let callback = handler as *const ();
            // SAFETY: Linux x86_64 System V signal code-pointer carrier;
            // callback is a valid C-ABI process-lifetime function, no data
            // pointers are dereferenced and the error sentinel stays raw.
            let old_int = unsafe { signal(SIGINT, callback) };
            if failed(old_int) {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: same exact ABI and process-static handler as SIGINT.
            let old_term = unsafe { signal(SIGTERM, callback) };
            if failed(old_term) {
                let error = io::Error::last_os_error();
                // SAFETY: restore the previous raw handler/disposition
                // returned by a successful SIGINT registration; not SIG_ERR.
                let _ = unsafe { signal(SIGINT, old_int) };
                return Err(error);
            }
            Ok(Self { old_int, old_term })
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            // SAFETY: restore each previously accepted signal disposition
            // verbatim, not a dereference or call. No SIG_ERR values stored.
            let term = unsafe { signal(SIGTERM, self.old_term) };
            // SAFETY: same ownership and raw pointer representation.
            let int = unsafe { signal(SIGINT, self.old_int) };
            if failed(term) || failed(int) {
                eprintln!("Warning: could not restore process signal handlers");
            }
        }
    }
}

#[cfg(not(any(
    windows,
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    )
)))]
mod platform {
    use super::*;

    #[derive(Debug)]
    pub(super) struct Registration;

    impl Registration {
        pub(super) fn install() -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "console signal bridge not implemented for this platform",
            ))
        }
    }
}
