//! Check the GGUF execution geometry contract, independently of tensor payloads.
use nc_core::{ModelConfig, ModelError};
use nc_formats::GgufFile;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

enum Meta<'a> {
    U32(u32),
    F32(f32),
    Text(&'a str),
}

fn string(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
}

/// Real v3 metadata encoding. The production loader extracts config before
/// resolving any weight anyway; no synthetic inference is claimed here.
fn config(extra: &[(&str, Meta<'_>)]) -> Result<ModelConfig, ModelError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "nc_s2_gguf_geometry_{}_{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let base = [
        ("general.architecture", Meta::Text("qwen2")),
        ("qwen2.block_count", Meta::U32(1)),
        ("qwen2.embedding_length", Meta::U32(16)),
        ("qwen2.attention.head_count", Meta::U32(2)),
        ("qwen2.feed_forward_length", Meta::U32(32)),
        ("qwen2.vocab_size", Meta::U32(8)),
        ("qwen2.context_length", Meta::U32(32)),
    ];
    let mut data = b"GGUF".to_vec();
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    data.extend_from_slice(&((base.len() + extra.len()) as u64).to_le_bytes());
    for (key, value) in base.iter().chain(extra) {
        string(&mut data, key);
        match value {
            Meta::U32(n) => {
                data.extend_from_slice(&4u32.to_le_bytes());
                data.extend_from_slice(&n.to_le_bytes());
            }
            Meta::F32(f) => {
                data.extend_from_slice(&6u32.to_le_bytes());
                data.extend_from_slice(&f.to_le_bytes());
            }
            Meta::Text(s) => {
                data.extend_from_slice(&8u32.to_le_bytes());
                string(&mut data, s);
            }
        }
    }
    data.resize(data.len().next_multiple_of(32), 0);
    std::fs::File::create_new(&path)
        .unwrap()
        .write_all(&data)
        .unwrap();
    let result = GgufFile::open(&path).unwrap().extract_model_config();
    std::fs::remove_file(path).unwrap();
    result
}

#[test]
fn accepts_implicit_and_explicit_full_head_and_linear_rope() {
    assert_eq!(config(&[]).unwrap().head_dim(), 8);
    let cfg = config(&[
        ("qwen2.attention.key_length", Meta::U32(6)),
        ("qwen2.attention.value_length", Meta::U32(6)),
        ("qwen2.rope.dimension_count", Meta::U32(6)),
        ("qwen2.rope.scaling.type", Meta::Text("linear")),
        ("qwen2.rope.scaling.factor", Meta::F32(2.0)),
    ])
    .unwrap();
    assert_eq!(cfg.head_dim(), 6);
    assert_eq!(cfg.rope_scaling_factor, 2.0);
    // Both unscaled and legacy factor-only headers retain their behavior.
    let plain = config(&[("qwen2.rope.scaling.type", Meta::Text("none"))]).unwrap();
    assert_eq!(plain.rope_scaling_factor, 1.0);
    let old = config(&[("qwen2.rope.scaling.factor", Meta::F32(1.5))]).unwrap();
    assert_eq!(old.rope_scaling_factor, 1.5);
}

#[test]
fn rejects_partial_rotary_asymmetric_values_and_mistyped_widths() {
    for key in ["qwen2.attention.value_length", "qwen2.rope.dimension_count"] {
        for value in [Meta::U32(4), Meta::U32(0), Meta::F32(8.0)] {
            assert!(
                matches!(config(&[(key, value)]), Err(ModelError::InvalidConfig(s)) if s.contains(key))
            );
        }
    }
    for value in [Meta::U32(0), Meta::Text("8")] {
        assert!(
            matches!(config(&[("qwen2.attention.key_length", value)]), Err(ModelError::InvalidConfig(s)) if s.contains("qwen2.attention.key_length"))
        );
    }
}

#[test]
fn rejects_unimplemented_or_invalid_rope_policies_instead_of_using_linear() {
    for value in [Meta::Text("yarn"), Meta::Text("longrope"), Meta::U32(1)] {
        assert!(
            matches!(config(&[("qwen2.rope.scaling.type", value)]), Err(ModelError::InvalidConfig(s)) if s.contains("qwen2.rope.scaling.type"))
        );
    }
    for value in [Meta::F32(0.0), Meta::F32(f32::NAN), Meta::Text("2")] {
        assert!(
            matches!(config(&[("qwen2.rope.scaling.factor", value)]), Err(ModelError::InvalidConfig(s)) if s.contains("qwen2.rope.scaling.factor"))
        );
    }
    assert!(matches!(config(&[
        ("qwen2.rope.scaling.type", Meta::Text("none")),
        ("qwen2.rope.scaling.factor", Meta::F32(2.0)),
    ]), Err(ModelError::InvalidConfig(s)) if s.contains("qwen2.rope.scaling.type")));
}
