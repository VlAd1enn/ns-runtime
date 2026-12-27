//! Stable C ABI (`extern "C"`) bindings for NeuroCore Runtime (`nc-ffi`).
//!
//! Enables zero-Python embedding from C, C++, Swift, Android JNI, and other native languages.
//! Matching header: `crates/nc-ffi/include/neurocore.h`.
//!
//! Model/session operations contain runtime panics at the ABI boundary. Accessors expose only
//! borrowed bytes from a live opaque handle. Callers must uphold each pointer lifetime contract.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use nc_core::{GenerationConfig, RuntimeConfig};
use nc_runtime::{Model, PromptMode, Session};

/// C ABI return status codes.
pub const NC_OK: i32 = 0;
pub const NC_ERR_NULL_PTR: i32 = -1;
pub const NC_ERR_INVALID_UTF8: i32 = -2;
pub const NC_ERR_RUNTIME: i32 = -3;
pub const NC_ERR_BUFFER_TOO_SMALL: i32 = -4;
pub const NC_ERR_PANIC: i32 = -5;

/// Opaque C handle owning a loaded [`Model`].
#[allow(missing_debug_implementations)]
pub struct NcModel {
    inner: Model,
}

/// Opaque C handle owning an isolated [`Session`].
#[allow(missing_debug_implementations)]
pub struct NcSession {
    inner: Session,
}

/// An owned generation result. Independent of the session that produced it.
#[derive(Debug)]
pub struct NcText {
    inner: String,
}

static VERSION_CSTR: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    if let Ok(cs) = CString::new(s) {
        LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(cs));
    }
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

/// Returns static null-terminated NeuroCore Runtime version string.
#[unsafe(no_mangle)]
pub extern "C" fn nc_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Returns a thread-local null-terminated error description from the last failed FFI call
/// on this thread (or an empty string `""` if no error occurred). Valid until the next FFI call
/// on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn nc_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
        Some(cs) => cs.as_ptr(),
        None => EMPTY_CSTR.as_ptr().cast::<c_char>(),
    })
}

/// Loads a model and tokenizer into an opaque `NcModel*`.
///
/// # Safety
/// `weights_path` must be a valid null-terminated UTF-8 C string; `tokenizer_path` may be null
/// (auto-discovery) or a valid null-terminated UTF-8 C string; `out_model` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_model_load(
    weights_path: *const c_char,
    tokenizer_path: *const c_char,
    num_threads: usize,
    out_model: *mut *mut NcModel,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_model.is_null() {
            // SAFETY: Caller guarantees a writable, non-aliasing output slot.
            unsafe {
                out_model.write(ptr::null_mut());
            }
        }
        if weights_path.is_null() || out_model.is_null() {
            set_last_error("weights_path or out_model pointer is null");
            return NC_ERR_NULL_PTR;
        }
        // SAFETY: Caller guarantees `weights_path` is a valid null-terminated C string.
        let Ok(w_str) = (unsafe { CStr::from_ptr(weights_path) }).to_str() else {
            set_last_error("weights_path is not valid UTF-8");
            return NC_ERR_INVALID_UTF8;
        };
        let rt = RuntimeConfig {
            num_threads: if num_threads == 0 {
                None
            } else {
                Some(num_threads)
            },
            ..RuntimeConfig::default()
        };
        let loaded = if tokenizer_path.is_null() {
            Model::load(w_str, rt)
        } else {
            // SAFETY: Checked non-null; caller guarantees valid null-terminated C string.
            let Ok(t_str) = (unsafe { CStr::from_ptr(tokenizer_path) }).to_str() else {
                set_last_error("tokenizer_path is not valid UTF-8");
                return NC_ERR_INVALID_UTF8;
            };
            Model::load_with_tokenizer(w_str, t_str, rt)
        };
        match loaded {
            Ok(model) => {
                let boxed = Box::into_raw(Box::new(NcModel { inner: model }));
                // SAFETY: Caller guarantees `out_model` is valid and aligned.
                unsafe {
                    ptr::write(out_model, boxed);
                }
                NC_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                NC_ERR_RUNTIME
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("internal panic caught at FFI boundary");
        NC_ERR_PANIC
    })
}

/// Frees an `NcModel*` allocated by [`nc_model_load`].
///
/// # Safety
/// `model` must be null or a pointer returned by [`nc_model_load`] not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_model_free(model: *mut NcModel) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !model.is_null() {
            // SAFETY: Reclaims Box created via `Box::into_raw` in `nc_model_load`.
            unsafe {
                drop(Box::from_raw(model));
            }
        }
    }));
}

/// Creates a new isolated `NcSession*` referencing `model`.
///
/// # Safety
/// `model` must be a valid live `NcModel*` and `out_session` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_session_create(
    model: *const NcModel,
    out_session: *mut *mut NcSession,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_session.is_null() {
            // SAFETY: Caller guarantees a writable, non-aliasing output slot.
            unsafe {
                out_session.write(ptr::null_mut());
            }
        }
        if model.is_null() || out_session.is_null() {
            set_last_error("model or out_session pointer is null");
            return NC_ERR_NULL_PTR;
        }
        // SAFETY: Caller guarantees `model` is valid for the duration of this call.
        let model_ref = unsafe { &*model };
        match Session::new(&model_ref.inner) {
            Ok(sess) => {
                let boxed = Box::into_raw(Box::new(NcSession { inner: sess }));
                // SAFETY: `out_session` checked non-null and guaranteed writable by caller.
                unsafe {
                    ptr::write(out_session, boxed);
                }
                NC_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                NC_ERR_RUNTIME
            }
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("internal panic caught at FFI boundary");
        NC_ERR_PANIC
    })
}

/// Resets session KV-cache and conversation history.
///
/// # Safety
/// `session` must be a valid live mutable `NcSession*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_session_reset(session: *mut NcSession) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() {
            set_last_error("session pointer is null");
            return NC_ERR_NULL_PTR;
        }
        // SAFETY: Caller guarantees exclusive mutable access to `session`.
        unsafe {
            (*session).inner.reset();
        }
        NC_OK
    }));
    res.unwrap_or_else(|_| {
        set_last_error("internal panic caught at FFI boundary");
        NC_ERR_PANIC
    })
}

fn generate_text(
    session: &mut NcSession,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
) -> Result<String, String> {
    if !temperature.is_finite() {
        return Err("temperature must be finite".into());
    }
    let cfg = if temperature <= 0.0 {
        GenerationConfig::greedy(max_tokens)
    } else {
        let mut cfg = GenerationConfig::chat();
        cfg.max_tokens = max_tokens;
        cfg.temperature = temperature;
        cfg
    };
    session
        .inner
        .generate_with_options(prompt, PromptMode::Chat, None, "", &cfg, None, |_| true)
        .map(|result| result.text)
        .map_err(|error| error.to_string())
}

/// Generates once and transfers ownership of the complete UTF-8 output to the caller.
/// Unlike the fixed-buffer API, no estimation or repeated generation is required.
///
/// # Safety
/// `out_text` must point to a writable handle slot; it is set to null on failure.
/// `session` must be live and exclusively accessible, and `prompt` must be a live
/// NUL-terminated UTF-8 string not overlapping the output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_session_generate_text(
    session: *mut NcSession,
    prompt: *const c_char,
    max_tokens: usize,
    temperature: f32,
    out_text: *mut *mut NcText,
) -> i32 {
    clear_last_error();
    catch_unwind(AssertUnwindSafe(|| {
        if out_text.is_null() {
            set_last_error("out_text pointer is null");
            return NC_ERR_NULL_PTR;
        }
        // SAFETY: Caller promises a writable output slot.
        unsafe {
            out_text.write(ptr::null_mut());
        }
        if session.is_null() || prompt.is_null() {
            set_last_error("session or prompt pointer is null");
            return NC_ERR_NULL_PTR;
        }
        // SAFETY: Caller promises a NUL-terminated input string.
        let Ok(prompt) = (unsafe { CStr::from_ptr(prompt) }).to_str() else {
            set_last_error("prompt is not valid UTF-8");
            return NC_ERR_INVALID_UTF8;
        };
        // SAFETY: Caller promises exclusive access to a valid session.
        match generate_text(unsafe { &mut *session }, prompt, max_tokens, temperature) {
            Ok(inner) => {
                let handle = Box::into_raw(Box::new(NcText { inner }));
                // SAFETY: Caller promises a writable output slot.
                unsafe {
                    out_text.write(handle);
                }
                NC_OK
            }
            Err(error) => {
                set_last_error(error);
                NC_ERR_RUNTIME
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("internal panic caught at FFI boundary");
        NC_ERR_PANIC
    })
}

/// Borrows the exact UTF-8 bytes; they are length-delimited, not NUL-terminated.
/// Null input yields null and length zero. Empty text is valid.
///
/// # Safety
/// `text` must be null or a live result handle. Optional `out_len` must be writable and
/// not alias `text`. The bytes are immutable and remain valid only until `nc_text_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_text_data(text: *const NcText, out_len: *mut usize) -> *const u8 {
    // SAFETY: A non-null handle is required to remain live for the borrow.
    let bytes = unsafe { text.as_ref() }.map(|t| t.inner.as_bytes());
    if !out_len.is_null() {
        // SAFETY: Caller promises the non-null length slot is writable.
        unsafe {
            out_len.write(bytes.map_or(0, <[u8]>::len));
        }
    }
    bytes.map_or(ptr::null(), <[u8]>::as_ptr)
}

/// Releases an owned result (null is a no-op).
///
/// # Safety
/// `text` must be null or a live handle returned by `nc_session_generate_text`. Free once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_text_free(text: *mut NcText) {
    if !text.is_null() {
        // SAFETY: Reclaim the handle allocated in nc_session_generate_text.
        unsafe {
            drop(Box::from_raw(text));
        }
    }
}

/// Runs generation on `session` and writes null-terminated UTF-8 output into `out_buf`.
///
/// # Safety
/// `session` must be valid, `prompt` must be a valid null-terminated UTF-8 string,
/// and `out_buf` must point to at least `out_buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_session_generate(
    session: *mut NcSession,
    prompt: *const c_char,
    max_tokens: usize,
    temperature: f32,
    out_buf: *mut c_char,
    out_buf_len: usize,
    out_written: *mut usize,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if session.is_null() || prompt.is_null() || out_buf.is_null() || out_buf_len == 0 {
            set_last_error("null pointer or zero out_buf_len");
            return NC_ERR_NULL_PTR;
        }
        // SAFETY: Caller guarantees `prompt` is a valid null-terminated C string.
        let Ok(prompt_str) = (unsafe { CStr::from_ptr(prompt) }).to_str() else {
            set_last_error("prompt is not valid UTF-8");
            return NC_ERR_INVALID_UTF8;
        };
        // SAFETY: Caller guarantees exclusive access to the live session.
        let text = match generate_text(
            unsafe { &mut *session },
            prompt_str,
            max_tokens,
            temperature,
        ) {
            Ok(text) => text,
            Err(error) => {
                set_last_error(error);
                return NC_ERR_RUNTIME;
            }
        };

        let bytes = text.as_bytes();
        // Truncate cleanly at a valid UTF-8 char boundary if buffer is too small
        let mut copy_len = bytes.len().min(out_buf_len - 1);
        while copy_len > 0 && !text.is_char_boundary(copy_len) {
            copy_len -= 1;
        }
        // SAFETY: `out_buf` has at least `out_buf_len` writable bytes, and `copy_len + 1 <= out_buf_len`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), copy_len);
            *out_buf.add(copy_len) = 0;
            if !out_written.is_null() {
                ptr::write(out_written, copy_len);
            }
        }
        if bytes.len() >= out_buf_len {
            set_last_error("output truncated: buffer too small");
            NC_ERR_BUFFER_TOO_SMALL
        } else {
            NC_OK
        }
    }));
    res.unwrap_or_else(|_| {
        set_last_error("internal panic caught at FFI boundary");
        NC_ERR_PANIC
    })
}

/// Frees an `NcSession*` allocated by [`nc_session_create`].
///
/// # Safety
/// `session` must be null or a pointer returned by [`nc_session_create`] not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nc_session_free(session: *mut NcSession) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !session.is_null() {
            // SAFETY: Reclaims Box created via `Box::into_raw` in `nc_session_create`.
            unsafe {
                drop(Box::from_raw(session));
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_bytes_preserve_embedded_nul_and_unicode() {
        let expected = "hello\0世界";
        let handle = Box::into_raw(Box::new(NcText {
            inner: expected.to_owned(),
        }));
        let mut len = 0;
        // SAFETY: handle and out_len are live throughout, and the handle is freed exactly once.
        unsafe {
            let bytes = nc_text_data(handle, &mut len);
            assert_eq!(std::slice::from_raw_parts(bytes, len), expected.as_bytes());
            assert_eq!(nc_text_data(handle, ptr::null_mut()), bytes);
            nc_text_free(handle);
            assert!(nc_text_data(ptr::null(), &mut len).is_null());
            assert_eq!(len, 0);
            nc_text_free(ptr::null_mut());
        }
    }

    #[test]
    fn failure_clears_all_output_handle_slots() {
        let mut model = ptr::dangling_mut::<NcModel>();
        let mut session = ptr::dangling_mut::<NcSession>();
        let mut text = ptr::dangling_mut::<NcText>();
        // SAFETY: Null inputs request failure; every output slot is writable.
        unsafe {
            assert_eq!(
                nc_model_load(ptr::null(), ptr::null(), 0, &mut model),
                NC_ERR_NULL_PTR
            );
            assert_eq!(
                nc_session_create(ptr::null(), &mut session),
                NC_ERR_NULL_PTR
            );
            assert_eq!(
                nc_session_generate_text(ptr::null_mut(), ptr::null(), 1, 0.0, &mut text),
                NC_ERR_NULL_PTR
            );
        }
        assert!(model.is_null() && session.is_null() && text.is_null());
    }

    #[test]
    fn c_abi_version_and_null_guards() {
        let ver = unsafe { CStr::from_ptr(nc_version()) }.to_str().unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
        assert_eq!(
            unsafe { nc_model_load(ptr::null(), ptr::null(), 0, ptr::null_mut()) },
            NC_ERR_NULL_PTR
        );
        let err = unsafe { CStr::from_ptr(nc_last_error()) }.to_str().unwrap();
        assert!(!err.is_empty());
        assert_eq!(
            unsafe { nc_session_reset(ptr::null_mut()) },
            NC_ERR_NULL_PTR
        );
        // Non-existent model file sets error message and returns NC_ERR_RUNTIME
        let bad_path = CString::new("nonexistent_nc_ffi_model_file.bin").unwrap();
        let mut model_ptr: *mut NcModel = ptr::null_mut();
        assert_eq!(
            unsafe { nc_model_load(bad_path.as_ptr(), ptr::null(), 1, &mut model_ptr) },
            NC_ERR_RUNTIME
        );
        assert!(model_ptr.is_null());
        let err2 = unsafe { CStr::from_ptr(nc_last_error()) }.to_str().unwrap();
        assert!(!err2.is_empty());
        // Freeing null pointers is a safe no-op
        unsafe {
            nc_model_free(ptr::null_mut());
            nc_session_free(ptr::null_mut());
        }
    }
}
