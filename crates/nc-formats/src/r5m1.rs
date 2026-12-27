//! Validated RustAI `R5M1` v1 binary weight file loader with zero-copy mmap support.
//!
//! A v1 file is a 44-byte header followed by exactly one little-endian FP32
//! value per unique parameter. Inspection and both load modes check this length
//! before building a tensor table; the owned loader also checks it before
//! allocating its weight buffer. An exact length is not a checksum or evidence
//! that a checkpoint yields correct model outputs.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use nc_core::{FormatError, ModelArchitecture, ModelConfig, ModelError};
use nc_memory::{AlignedBuffer, MmapFile};

/// Exact byte length of an `R5M1` v1 binary header.
pub const R5M1_HEADER_BYTES: usize = 44;

/// Byte range of a single FP32 tensor inside an `R5M1` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct R5m1TensorLayout {
    pub name: String,
    pub byte_offset: usize,
    pub num_elements: usize,
    pub shape: Vec<usize>,
}

#[derive(Debug)]
enum Backing {
    Mmap(Arc<MmapFile>),
    Owned(AlignedBuffer),
}

/// Loaded and validated RustAI `R5M1` binary model file.
#[derive(Debug)]
pub struct R5m1File {
    config: ModelConfig,
    backing: Backing,
    tensors: Vec<R5m1TensorLayout>,
    file_bytes: usize,
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, FormatError> {
    let end = off.checked_add(4).ok_or(FormatError::UnexpectedEof {
        context: "u32 offset overflow".into(),
    })?;
    let slice = bytes.get(off..end).ok_or(FormatError::UnexpectedEof {
        context: "R5M1 header truncated".into(),
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32, FormatError> {
    Ok(f32::from_bits(read_u32_le(bytes, off)?))
}

impl R5m1File {
    /// Opens and validates an `R5M1` weight file, using zero-copy mmap when `use_mmap` is true.
    pub fn open<P: AsRef<Path>>(path: P, use_mmap: bool) -> Result<Self, ModelError> {
        if use_mmap && let Ok(map) = MmapFile::open(path.as_ref()) {
            let raw = map.as_bytes();
            let (config, tensors) = parse_and_validate_header(raw)?;
            return Ok(Self {
                config,
                tensors,
                file_bytes: raw.len(),
                backing: Backing::Mmap(Arc::new(map)),
            });
        }

        // Validate first, then allocate/read the owned payload from the same
        // file handle. This also applies when memory mapping is unavailable.
        let mut file = File::open(path.as_ref()).map_err(FormatError::from)?;
        let (hdr, file_bytes) = read_header(&mut file)?;
        let (config, tensors) = parse_header_with_len(&hdr, file_bytes)?;
        let mut buf =
            AlignedBuffer::alloc_zeroed(file_bytes).map_err(|e| FormatError::Io(e.to_string()))?;
        let (prefix, payload) = buf.as_bytes_mut().split_at_mut(R5M1_HEADER_BYTES);
        prefix.copy_from_slice(&hdr);
        file.read_exact(payload).map_err(FormatError::from)?;
        Ok(Self {
            config,
            backing: Backing::Owned(buf),
            tensors,
            file_bytes,
        })
    }

    /// Parses and validates an `R5M1` header only (fast metadata inspection without reading weights).
    pub fn inspect_header<P: AsRef<Path>>(
        path: P,
    ) -> Result<(ModelConfig, usize, Vec<R5m1TensorLayout>), ModelError> {
        let mut f = File::open(path.as_ref()).map_err(FormatError::from)?;
        let (hdr, file_bytes) = read_header(&mut f)?;
        let (cfg, tensors) = parse_header_with_len(&hdr, file_bytes)?;
        Ok((cfg, file_bytes, tensors))
    }

    /// Model configuration parsed from header.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Returns whether this file is backed by zero-copy memory mapping.
    #[must_use]
    pub const fn is_mmap(&self) -> bool {
        matches!(self.backing, Backing::Mmap(_))
    }

    /// Total file size in bytes.
    #[must_use]
    pub const fn file_bytes(&self) -> usize {
        self.file_bytes
    }

    /// Ordered tensor table inside the file.
    #[must_use]
    pub fn tensors(&self) -> &[R5m1TensorLayout] {
        &self.tensors
    }

    /// Returns a zero-copy `&[f32]` slice for `tensor_index` when aligned on little-endian hosts,
    /// or `None` if an endianness/alignment copy is required.
    #[must_use]
    pub fn tensor_f32_zero_copy(&self, tensor_index: usize) -> Option<&[f32]> {
        let desc = self.tensors.get(tensor_index)?;
        match &self.backing {
            Backing::Mmap(m) => m.f32_slice_if_aligned(desc.byte_offset, desc.num_elements),
            Backing::Owned(buf) => {
                if !cfg!(target_endian = "little") {
                    return None;
                }
                let full = buf.as_f32_slice().ok()?;
                if !desc.byte_offset.is_multiple_of(4) {
                    return None;
                }
                let elem_off = desc.byte_offset / 4;
                full.get(elem_off..elem_off + desc.num_elements)
            }
        }
    }

    /// Copies tensor `tensor_index` into a newly allocated `Vec<f32>` (fallback for unaligned/BE).
    pub fn tensor_f32_owned(&self, tensor_index: usize) -> Result<Vec<f32>, FormatError> {
        let desc = self.tensors.get(tensor_index).ok_or_else(|| {
            FormatError::InvalidHeader(format!("bad tensor index {tensor_index}"))
        })?;
        let raw = match &self.backing {
            Backing::Mmap(m) => m.as_bytes(),
            Backing::Owned(b) => b.as_bytes(),
        };
        let byte_len = desc
            .num_elements
            .checked_mul(4)
            .ok_or(FormatError::InvalidHeader(
                "tensor byte size overflow".into(),
            ))?;
        let end = desc
            .byte_offset
            .checked_add(byte_len)
            .ok_or(FormatError::InvalidHeader("tensor offset overflow".into()))?;
        let slice = raw
            .get(desc.byte_offset..end)
            .ok_or(FormatError::InvalidOffset {
                offset: desc.byte_offset as u64,
                len: byte_len as u64,
                file_len: raw.len() as u64,
            })?;
        let mut out = Vec::with_capacity(desc.num_elements);
        for &c in slice.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }
}

fn read_header(file: &mut File) -> Result<([u8; R5M1_HEADER_BYTES], usize), FormatError> {
    let len_u64 = file.metadata()?.len();
    let len = usize::try_from(len_u64).map_err(|_| {
        FormatError::InvalidHeader(format!("file size {len_u64} exceeds addressable memory"))
    })?;
    let mut hdr = [0u8; R5M1_HEADER_BYTES];
    file.read_exact(&mut hdr).map_err(|e| match e.kind() {
        std::io::ErrorKind::UnexpectedEof => FormatError::UnexpectedEof {
            context: "R5M1 44-byte header".into(),
        },
        _ => FormatError::from(e),
    })?;
    Ok((hdr, len))
}

fn parse_and_validate_header(
    raw: &[u8],
) -> Result<(ModelConfig, Vec<R5m1TensorLayout>), ModelError> {
    if raw.len() < R5M1_HEADER_BYTES {
        return Err(FormatError::UnexpectedEof {
            context: format!(
                "file size {} is smaller than 44-byte R5M1 header",
                raw.len()
            ),
        }
        .into());
    }
    parse_header_with_len(&raw[..R5M1_HEADER_BYTES], raw.len())
}

fn parse_header_with_len(
    hdr: &[u8],
    file_bytes: usize,
) -> Result<(ModelConfig, Vec<R5m1TensorLayout>), ModelError> {
    if &hdr[0..4] != b"R5M1" {
        return Err(FormatError::InvalidMagic {
            expected: "R5M1".into(),
            actual: String::from_utf8_lossy(&hdr[0..4]).into_owned(),
        }
        .into());
    }
    let version = read_u32_le(hdr, 4)?;
    if version != 1 {
        return Err(FormatError::UnsupportedVersion(version).into());
    }

    let cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: read_u32_le(hdr, 8)? as usize,
        d_model: read_u32_le(hdr, 12)? as usize,
        n_layers: read_u32_le(hdr, 16)? as usize,
        n_heads: read_u32_le(hdr, 20)? as usize,
        n_kv_heads: read_u32_le(hdr, 24)? as usize,
        d_ff: read_u32_le(hdr, 28)? as usize,
        max_seq_len: read_u32_le(hdr, 32)? as usize,
        rope_theta: read_f32_le(hdr, 36)?,
        rms_norm_eps: read_f32_le(hdr, 40)?,
        tie_embeddings: true,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    // R5M1 v1 has tied FP32 embeddings and no optional tensors or padding.
    // A validated config alone does not establish that its weights exist.
    // Check the whole extent before reserving even the tensor descriptors.
    let expected = cfg
        .param_count()
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .and_then(|n| n.checked_add(R5M1_HEADER_BYTES))
        .ok_or_else(|| FormatError::InvalidHeader("R5M1 file size overflow".into()))?;
    if expected != file_bytes {
        return Err(FormatError::InvalidHeader(format!(
            "R5M1 extent mismatch: expected {expected} bytes, file is {file_bytes} bytes"
        ))
        .into());
    }

    let d = cfg.d_model;
    let kv = cfg.kv_dim();
    let ff = cfg.d_ff;

    let mut tensors = Vec::new();
    tensors.try_reserve_exact(cfg.tensor_count()).map_err(|e| {
        FormatError::InvalidHeader(format!("cannot reserve R5M1 tensor descriptors: {e}"))
    })?;
    let mut offset = R5M1_HEADER_BYTES;

    let mut push_tensor = |name: String, shape: Vec<usize>| -> Result<(), FormatError> {
        let mut num_elements = 1usize;
        for &dim in &shape {
            num_elements = num_elements
                .checked_mul(dim)
                .ok_or_else(|| FormatError::InvalidHeader(format!("overflow in tensor {name}")))?;
        }
        let byte_len = num_elements
            .checked_mul(4)
            .ok_or_else(|| FormatError::InvalidHeader(format!("byte overflow in {name}")))?;
        let end = offset
            .checked_add(byte_len)
            .ok_or(FormatError::InvalidOffset {
                offset: offset as u64,
                len: byte_len as u64,
                file_len: file_bytes as u64,
            })?;
        if end > file_bytes {
            return Err(FormatError::InvalidOffset {
                offset: offset as u64,
                len: byte_len as u64,
                file_len: file_bytes as u64,
            });
        }
        tensors.push(R5m1TensorLayout {
            name,
            byte_offset: offset,
            num_elements,
            shape,
        });
        offset = end;
        Ok(())
    };

    push_tensor("tok_emb.weight".into(), vec![cfg.vocab_size, d])?;
    for i in 0..cfg.n_layers {
        push_tensor(format!("layers.{i}.attn_norm.weight"), vec![d])?;
        push_tensor(format!("layers.{i}.attn.wq.weight"), vec![d, d])?;
        push_tensor(format!("layers.{i}.attn.wk.weight"), vec![kv, d])?;
        push_tensor(format!("layers.{i}.attn.wv.weight"), vec![kv, d])?;
        push_tensor(format!("layers.{i}.attn.wo.weight"), vec![d, d])?;
        push_tensor(format!("layers.{i}.ffn_norm.weight"), vec![d])?;
        push_tensor(format!("layers.{i}.ffn.w_gate.weight"), vec![ff, d])?;
        push_tensor(format!("layers.{i}.ffn.w_up.weight"), vec![ff, d])?;
        push_tensor(format!("layers.{i}.ffn.w_down.weight"), vec![d, ff])?;
    }
    push_tensor("final_norm.weight".into(), vec![d])?;

    if offset != file_bytes {
        return Err(FormatError::InvalidHeader(format!(
            "R5M1 trailing or missing bytes: expected {offset} bytes, file is {file_bytes} bytes"
        ))
        .into());
    }

    Ok((cfg, tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_corrupted_magic_version_and_truncated_file() {
        assert!(parse_and_validate_header(b"BAD!").is_err());
        let mut fake = vec![0u8; 44];
        fake[0..4].copy_from_slice(b"R5M1");
        fake[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse_and_validate_header(&fake).is_err());
    }
}
