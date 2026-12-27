//! Regression: loading GGUF metadata must not silently replace SWA with full attention.
use nc_core::{FormatError, ModelError};
use nc_formats::GgufFile;
use std::io::Write;

fn put_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

#[test]
fn rejects_active_and_invalid_window_metadata() {
    // Real GGUF v3 metadata encoding, minimal valid Llama geometry; tensor data
    // are not required to test the config loader.
    let cases = [
        ("missing", None, true),
        ("disabled", Some((4u32, 0u32.to_le_bytes())), true),
        ("active", Some((4, 4u32.to_le_bytes())), false),
        ("pattern", Some((4, 2u32.to_le_bytes())), false),
        ("negative", Some((5, (-1i32).to_le_bytes())), false),
        ("fractional", Some((6, 0.25f32.to_le_bytes())), false),
    ];
    for (tag, window, accepted) in cases {
        let path = std::env::temp_dir().join(format!(
            "nc_stabilize_gguf_window_{}_{tag}.gguf",
            std::process::id()
        ));
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(7u64 + u64::from(window.is_some())).to_le_bytes());
        put_string(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        put_string(&mut out, "llama");
        for (key, value) in [
            ("llama.block_count", 1u32),
            ("llama.embedding_length", 16),
            ("llama.attention.head_count", 2),
            ("llama.feed_forward_length", 32),
            ("llama.vocab_size", 8),
            ("llama.context_length", 32),
        ] {
            put_string(&mut out, key);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        if let Some((kind, value)) = window {
            let key = if tag == "pattern" {
                "llama.attention.sliding_window_pattern"
            } else {
                "llama.attention.sliding_window"
            };
            put_string(&mut out, key);
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&value);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        std::fs::File::create_new(&path)
            .unwrap()
            .write_all(&out)
            .unwrap();
        let file = GgufFile::open(&path).unwrap();
        let config = file.extract_model_config();
        drop(file);
        std::fs::remove_file(path).unwrap();
        if accepted {
            assert!(config.unwrap().sliding_window.is_none(), "{tag}");
        } else {
            assert!(
                matches!(config, Err(ModelError::InvalidConfig(ref reason))
                if reason.contains("GGUF sliding-window")),
                "{tag}: {config:?}"
            );
        }
    }
}

#[test]
fn duplicate_metadata_cannot_disable_an_active_window() {
    let path = std::env::temp_dir().join(format!(
        "nc_stabilize_gguf_duplicate_{}.gguf",
        std::process::id()
    ));
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    for window in [4u32, 0] {
        put_string(&mut out, "llama.attention.sliding_window");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&window.to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(32), 0);
    std::fs::File::create_new(&path)
        .unwrap()
        .write_all(&out)
        .unwrap();
    let error = GgufFile::open(&path).unwrap_err();
    std::fs::remove_file(path).unwrap();
    assert!(matches!(error, FormatError::InvalidHeader(ref reason)
        if reason.contains("duplicate GGUF metadata key")));
}
