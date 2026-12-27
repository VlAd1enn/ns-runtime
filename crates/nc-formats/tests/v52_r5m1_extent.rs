//! Public loader checks using an independently sized one-layer grouped-query model.

use nc_core::{FormatError, ModelError};
use nc_formats::R5m1File;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture(PathBuf);

impl Fixture {
    fn write(label: &str, values: u16) -> Self {
        let path = std::env::temp_dir().join(format!(
            "nc-r5m1-extent-{}-{}-{label}.bin",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut f = fs::File::create_new(&path).unwrap();
        f.write_all(b"R5M1").unwrap();
        // version, vocab, width, layers, query/KV heads, FF width, max context
        for field in [1u32, 3, 4, 1, 2, 1, 3, 16] {
            f.write_all(&field.to_le_bytes()).unwrap();
        }
        for field in [10_000.0f32, 1e-6] {
            f.write_all(&field.to_le_bytes()).unwrap();
        }
        for i in 0..values {
            f.write_all(&f32::from(i).to_le_bytes()).unwrap();
        }
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn exact_gqa_extent_preserves_all_tensor_values_on_both_paths() {
    // Independent of the loader's parameter-count and tensor-count helpers.
    let lengths = [12, 4, 16, 8, 8, 16, 4, 12, 12, 12, 4];
    let f = Fixture::write("exact", 108);
    let (_, bytes, desc) = R5m1File::inspect_header(&f.0).unwrap();
    assert_eq!(bytes, 476);
    assert_eq!(desc.len(), lengths.len());
    for mmap in [false, true] {
        let model = R5m1File::open(&f.0, mmap).unwrap();
        assert_eq!(model.tensors(), desc);
        let mut first = 0u16;
        for (i, &len) in lengths.iter().enumerate() {
            let end = first + len;
            let expected: Vec<_> = (first..end).map(f32::from).collect();
            assert_eq!(model.tensor_f32_owned(i).unwrap(), expected);
            first = end;
        }
        assert_eq!(first, 108);
    }
}

#[test]
fn rejects_truncated_and_trailing_weights_at_preflight() {
    for (count, bytes) in [(107, 472), (109, 480)] {
        let f = Fixture::write("wrong", count);
        for error in [
            R5m1File::inspect_header(&f.0).unwrap_err(),
            R5m1File::open(&f.0, false).unwrap_err(),
            R5m1File::open(&f.0, true).unwrap_err(),
        ] {
            assert_eq!(
                error,
                ModelError::Format(FormatError::InvalidHeader(format!(
                    "R5M1 extent mismatch: expected 476 bytes, file is {bytes} bytes"
                )))
            );
        }
    }
}
