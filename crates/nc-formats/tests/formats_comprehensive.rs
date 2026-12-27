//! Comprehensive format validation & corruption tests for `nc-formats`:
//! R5M1, NCM1 (header aliasing, byte_len mismatch, CRC, mixed precision),
//! SafeTensors (OOB, DoS header limit, shape mismatch, Unicode), and GGUF v2/v3.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use nc_core::{DType, FormatError, ModelArchitecture, ModelConfig, ModelError};
use nc_formats::{NcmFile, NcmWriteTensor, NcmWriter, R5m1File, SafeTensorsFile, inspect_gguf};

fn tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("nc_fmt_{name}_{}", std::process::id()))
}

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 64,
        d_model: 32,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 128,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    }
}

#[test]
fn ncm_mixed_precision_roundtrip_all_dtypes() {
    let path = tmp_path("mixed.ncm");
    let cfg = tiny_cfg();
    let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.05).collect();
    let mut f32_bytes = Vec::new();
    for &v in &vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let f16_bytes = vec![0x00u8; 64 * 2];
    let bf16_bytes = vec![0x80u8; 64 * 2];
    let q8_bytes = vec![0x01u8; (64 / 32) * 36];
    let q4_bytes = vec![0x88u8; (64 / 32) * 20];

    NcmWriter::write_file(
        &path,
        &cfg,
        &[
            NcmWriteTensor {
                name: "t_f32",
                dtype: DType::F32,
                shape: vec![2, 32],
                data: &f32_bytes,
            },
            NcmWriteTensor {
                name: "t_f16",
                dtype: DType::F16,
                shape: vec![2, 32],
                data: &f16_bytes,
            },
            NcmWriteTensor {
                name: "t_bf16",
                dtype: DType::BF16,
                shape: vec![2, 32],
                data: &bf16_bytes,
            },
            NcmWriteTensor {
                name: "t_q8",
                dtype: DType::Q8_0,
                shape: vec![2, 32],
                data: &q8_bytes,
            },
            NcmWriteTensor {
                name: "t_q4",
                dtype: DType::Q4_0,
                shape: vec![2, 32],
                data: &q4_bytes,
            },
        ],
    )
    .unwrap();

    for use_mmap in [true, false] {
        let f = NcmFile::open(&path, use_mmap).unwrap();
        f.verify_payload_checksum().unwrap();
        assert_eq!(f.tensors().len(), 5);
        for t in f.tensors() {
            assert_eq!(t.data_offset % 64, 0, "tensor {} not 64B aligned", t.name);
        }
        assert_eq!(f.tensor_f32_zero_copy("t_f32").unwrap(), vals.as_slice());
        assert_eq!(f.tensor_bytes("t_q8").unwrap().1, q8_bytes.as_slice());
        assert_eq!(f.tensor_bytes("t_q4").unwrap().1, q4_bytes.as_slice());
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ncm_writer_rejects_mismatched_tensor_byte_len() {
    let path = tmp_path("bad_write.ncm");
    let cfg = tiny_cfg();
    let res = NcmWriter::write_file(
        &path,
        &cfg,
        &[NcmWriteTensor {
            name: "bad",
            dtype: DType::F32,
            shape: vec![4],
            data: &[0u8; 12], // expected 16 bytes
        }],
    );
    assert!(res.is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ncm_rejects_header_aliasing_and_byte_len_mismatch_and_bad_crc() {
    let path = tmp_path("corrupt_hdr.ncm");
    let cfg = tiny_cfg();
    NcmWriter::write_file(
        &path,
        &cfg,
        &[NcmWriteTensor {
            name: "w",
            dtype: DType::F32,
            shape: vec![4],
            data: &[0u8; 16],
        }],
    )
    .unwrap();

    // Flip 1 byte in header -> header CRC failure
    let mut bytes = std::fs::read(&path).unwrap();
    let orig = bytes.clone();
    bytes[16] ^= 0x01;
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        NcmFile::open(&path, false),
        Err(ModelError::Format(FormatError::ChecksumMismatch { .. }))
    ));

    // Craft header with data_offset = 0 (aliasing header!) AND recompute header CRC -> must STILL reject!
    let mut alias = orig.clone();
    // Tensor 0 entry starts at byte 64: 2B name_len + 1B "w" + 1B dtype + 1B rank + 8B dim0 = 13 bytes -> data_offset at 77..85
    let off_pos = 64 + 2 + 1 + 1 + 1 + 8;
    alias[off_pos..off_pos + 8].copy_from_slice(&0u64.to_le_bytes());
    let payload_start = 128usize; // aligned up from 64 + 29 = 93
    alias[56..60].copy_from_slice(&0u32.to_le_bytes());
    let crc = nc_formats::crc32::crc32_ieee(&alias[..payload_start]);
    alias[56..60].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&path, &alias).unwrap();
    assert!(matches!(
        NcmFile::open(&path, false),
        Err(ModelError::Format(FormatError::InvalidOffset { .. }))
    ));

    // Craft header with byte_len = 8 for shape [4] F32 (expected 16) + valid CRC -> must reject!
    let mut mismatch = orig;
    let bl_pos = off_pos + 8;
    mismatch[bl_pos..bl_pos + 8].copy_from_slice(&8u64.to_le_bytes());
    mismatch[56..60].copy_from_slice(&0u32.to_le_bytes());
    let crc2 = nc_formats::crc32::crc32_ieee(&mismatch[..payload_start]);
    mismatch[56..60].copy_from_slice(&crc2.to_le_bytes());
    std::fs::write(&path, &mismatch).unwrap();
    assert!(NcmFile::open(&path, false).is_err());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn ncm_rejects_bad_magic_and_version_and_truncated() {
    let path = tmp_path("bad_magic.ncm");
    std::fs::write(&path, b"SHORT").unwrap();
    assert!(NcmFile::open(&path, false).is_err());

    let mut hdr = vec![0u8; 64];
    hdr[0..4].copy_from_slice(b"XXXX");
    std::fs::write(&path, &hdr).unwrap();
    assert!(NcmFile::open(&path, false).is_err());

    hdr[0..4].copy_from_slice(b"NCM1");
    hdr[4..8].copy_from_slice(&99u32.to_le_bytes());
    std::fs::write(&path, &hdr).unwrap();
    assert!(matches!(
        NcmFile::open(&path, false),
        Err(ModelError::Format(FormatError::UnsupportedVersion(99)))
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn r5m1_rejects_invalid_config_and_truncated_payload() {
    let path = tmp_path("bad_r5m1.bin");
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"R5M1");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&64u32.to_le_bytes()); // vocab
    hdr.extend_from_slice(&32u32.to_le_bytes()); // d_model
    hdr.extend_from_slice(&1u32.to_le_bytes()); // n_layers
    hdr.extend_from_slice(&3u32.to_le_bytes()); // n_heads=3 (not dividing 32!)
    hdr.extend_from_slice(&2u32.to_le_bytes()); // n_kv_heads=2
    hdr.extend_from_slice(&64u32.to_le_bytes());
    hdr.extend_from_slice(&128u32.to_le_bytes());
    hdr.extend_from_slice(&10000.0f32.to_le_bytes());
    hdr.extend_from_slice(&1e-6f32.to_le_bytes());
    std::fs::write(&path, &hdr).unwrap();
    assert!(R5m1File::open(&path, false).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn safetensors_rejects_dos_header_oob_inverted_and_size_mismatch() {
    let path = tmp_path("bad.safetensors");

    // 1. Header len = 0
    std::fs::write(&path, 0u64.to_le_bytes()).unwrap();
    assert!(SafeTensorsFile::open(&path).is_err());

    // 2. Header len > 100 MB (DoS guard)
    std::fs::write(&path, (200u64 * 1024 * 1024).to_le_bytes()).unwrap();
    assert!(SafeTensorsFile::open(&path).is_err());

    // 3. OOB data_offsets
    let hdr_oob = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,32]}}"#;
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr_oob.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_oob.as_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
    }
    assert!(SafeTensorsFile::open(&path).is_err());

    // 4. Inverted offsets [16, 0]
    let hdr_inv = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[16,0]}}"#;
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr_inv.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_inv.as_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
    }
    assert!(SafeTensorsFile::open(&path).is_err());

    // 5. Byte length mismatch vs declared shape*dtype (shape [2,2] F32 = 16B, offsets say 8B)
    let hdr_sz = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#;
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&(hdr_sz.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_sz.as_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
    }
    assert!(SafeTensorsFile::open(&path).is_err());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn gguf_v2_valid_and_invalid_magic_or_version_rejected() {
    let path = tmp_path("v2.gguf");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&10u64.to_le_bytes()).unwrap();
        f.write_all(&5u64.to_le_bytes()).unwrap();
    }
    let info = inspect_gguf(&path).unwrap();
    assert_eq!(info.version, 2);
    assert_eq!(info.tensor_count, 10);

    // Unsupported version 1
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
    }
    assert!(matches!(
        inspect_gguf(&path),
        Err(FormatError::UnsupportedVersion(1))
    ));

    // Bad magic
    std::fs::write(&path, b"NOPE\x03\x00\x00\x000000000000000000").unwrap();
    assert!(matches!(
        inspect_gguf(&path),
        Err(FormatError::InvalidMagic { .. })
    ));

    let _ = std::fs::remove_file(&path);
}
