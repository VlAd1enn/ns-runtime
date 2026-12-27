//! Cross-platform read-only memory-mapped file abstraction without external C dependencies.

use std::fs::File;
use std::path::Path;
use std::slice;

use ns_core::FormatError;

/// Read-only memory-mapped file view for zero-copy model weight loading.
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut core::ffi::c_void,
    _file: File,
}

// SAFETY: `MmapFile` exposes an immutable read-only OS virtual memory mapping.
// Sharing immutable references across threads is safe provided the backing file is not truncated
// externally while mapped (standard mmap safety contract).
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl std::fmt::Debug for MmapFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapFile").field("len", &self.len).finish()
    }
}

#[cfg(windows)]
mod sys {
    use core::ffi::c_void;

    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;

    unsafe extern "system" {
        pub fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;

        pub fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;

        pub fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        pub fn CloseHandle(h_object: *mut c_void) -> i32;
    }
}

#[cfg(unix)]
mod sys {
    use core::ffi::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }
}

impl MmapFile {
    /// Opens `path` and maps its entire contents read-only into process address space.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let file = File::open(path.as_ref())?;
        let meta = file.metadata()?;
        let len_u64 = meta.len();
        if len_u64 == 0 {
            return Err(FormatError::UnexpectedEof {
                context: "cannot memory-map empty file".into(),
            });
        }
        let len = usize::try_from(len_u64).map_err(|_| {
            FormatError::InvalidHeader(format!("file size {len_u64} exceeds addressable usize"))
        })?;

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let raw_handle = file.as_raw_handle();
            // SAFETY: `raw_handle` is a valid open Windows file handle owned by `file`.
            // Creating a read-only file mapping with max size 0 maps the full file size.
            let mapping_handle = unsafe {
                sys::CreateFileMappingW(
                    raw_handle,
                    core::ptr::null(),
                    sys::PAGE_READONLY,
                    0,
                    0,
                    core::ptr::null(),
                )
            };
            if mapping_handle.is_null() {
                return Err(FormatError::Io(format!(
                    "CreateFileMappingW failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            // SAFETY: `mapping_handle` is a valid non-null mapping handle created above.
            let view = unsafe { sys::MapViewOfFile(mapping_handle, sys::FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let err = std::io::Error::last_os_error();
                // SAFETY: Closing our own mapping handle on error cleanup.
                unsafe {
                    sys::CloseHandle(mapping_handle);
                }
                return Err(FormatError::Io(format!("MapViewOfFile failed: {err}")));
            }
            Ok(Self {
                ptr: view.cast::<u8>(),
                len,
                mapping_handle,
                _file: file,
            })
        }

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = file.as_raw_fd();
            // SAFETY: `fd` is an open file descriptor with length `len > 0`.
            // Requesting read-only private mapping from offset 0.
            let view = unsafe {
                sys::mmap(
                    core::ptr::null_mut(),
                    len,
                    sys::PROT_READ,
                    sys::MAP_PRIVATE,
                    fd,
                    0,
                )
            };
            if view == sys::MAP_FAILED || view.is_null() {
                return Err(FormatError::Io(format!(
                    "mmap failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(Self {
                ptr: view.cast::<u8>(),
                len,
                _file: file,
            })
        }

        #[cfg(not(any(windows, unix)))]
        {
            let _ = (file, len);
            Err(FormatError::Io(
                "memory mapping is unsupported on this platform".into(),
            ))
        }
    }

    /// Returns the entire mapped file as a byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to a valid read-only OS mapping of `self.len` bytes
        // kept alive until `Drop`.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Returns mapped byte length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns true if length is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Attempts a zero-copy `&[f32]` view over `[byte_offset .. byte_offset + count * 4]`
    /// on little-endian targets when properly aligned.
    #[must_use]
    pub fn f32_slice_if_aligned(&self, byte_offset: usize, count: usize) -> Option<&[f32]> {
        if !cfg!(target_endian = "little") {
            return None;
        }
        let byte_len = count.checked_mul(4)?;
        let end = byte_offset.checked_add(byte_len)?;
        if end > self.len {
            return None;
        }
        // SAFETY: `byte_offset <= self.len`, so pointer arithmetic stays within the mapping.
        let p = unsafe { self.ptr.add(byte_offset) };
        if !(p as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            return None;
        }
        // SAFETY: Pointer is 4-byte aligned, within bounds of the read-only mapping,
        // and any 4-byte sequence is a valid `f32` bit pattern on IEEE 754 little-endian hosts.
        Some(unsafe { slice::from_raw_parts(p.cast::<f32>(), count) })
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            // SAFETY: `self.ptr` and `self.mapping_handle` were successfully acquired in `open`
            // and are released exactly once on drop.
            unsafe {
                sys::UnmapViewOfFile(self.ptr.cast());
                sys::CloseHandle(self.mapping_handle);
            }
        }
        #[cfg(unix)]
        {
            // SAFETY: `self.ptr` was returned by `mmap` with length `self.len`.
            unsafe {
                sys::munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mmap_roundtrip_and_zero_copy_f32() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("ns_mmap_test_{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&[0u8; 44]).unwrap(); // 44-byte header like R5M1
            for v in [1.5f32, -2.25, 3.75, 0.0] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let mmap = MmapFile::open(&path).unwrap();
        assert_eq!(mmap.len(), 60);
        let floats = mmap.f32_slice_if_aligned(44, 4).unwrap();
        assert_eq!(floats, &[1.5, -2.25, 3.75, 0.0]);
        drop(mmap);
        let _ = std::fs::remove_file(&path);
    }
}
