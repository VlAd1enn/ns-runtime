//! Neural Systems Model Format v1 (`.nsm`): 64-byte aligned, CRC32-verified container
//! supporting mixed-precision and quantized weights (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use ns_core::{DType, FormatError, ModelArchitecture, ModelConfig, ModelError};
use ns_memory::{AlignedBuffer, MmapFile};

use crate::crc32::{Crc32, crc32_ieee};

const NSM_MAGIC: &[u8; 4] = b"NSM1";
const NSM_VERSION: u32 = 1;
/// Native NSM1 tensor alignment in bytes.
pub const NSM_PAYLOAD_ALIGN: usize = 64;

/// Metadata for a single tensor stored in a `.nsm` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NsmTensorDesc {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_offset: usize,
    pub byte_len: usize,
}

/// Input tensor entry for [`NsmWriter`].
#[derive(Debug)]
pub struct NsmWriteTensor<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

/// Writes validated, 64-byte aligned, CRC32-checksummed `.nsm` v1 model files.
#[derive(Debug)]
pub struct NsmWriter;

impl NsmWriter {
    /// Exact aligned start of tensor payload, using only names and ranks.
    /// The same metadata layout is used by the writer; no tensor data required.
    pub fn payload_start_for_metadata<'a>(
        metadata: impl IntoIterator<Item = (&'a str, usize)>,
    ) -> Result<usize, FormatError> {
        let mut end = 64usize;
        let mut count = 0u32;
        for (name, rank) in metadata {
            count = count
                .checked_add(1)
                .ok_or_else(|| FormatError::InvalidHeader("too many NSM tensors".into()))?;
            u16::try_from(name.len())
                .map_err(|_| FormatError::InvalidHeader("tensor name too long".into()))?;
            u8::try_from(rank)
                .map_err(|_| FormatError::InvalidHeader("tensor rank > 255".into()))?;
            // name length, name, dtype, rank, shape, offset, length.
            end = end
                .checked_add(20)
                .and_then(|n| n.checked_add(name.len()))
                .and_then(|n| rank.checked_mul(8).and_then(|shape| n.checked_add(shape)))
                .ok_or_else(|| FormatError::InvalidHeader("NSM directory size overflow".into()))?;
        }
        checked_align(end)
    }

    /// Exact file length given the actual aligned payload start and ordered
    /// tensor byte lengths. The last tensor is not padded at end of file.
    pub fn serialized_size(
        payload_start: usize,
        tensor_lengths: impl IntoIterator<Item = usize>,
    ) -> Result<usize, FormatError> {
        if payload_start < 64 || !payload_start.is_multiple_of(NSM_PAYLOAD_ALIGN) {
            return Err(FormatError::InvalidHeader(
                "invalid NSM payload start".into(),
            ));
        }
        let mut cur = payload_start;
        for len in tensor_lengths {
            cur = checked_align(cur)?
                .checked_add(len)
                .ok_or_else(|| FormatError::InvalidHeader("NSM payload size overflow".into()))?;
        }
        Ok(cur)
    }

    /// Serializes with alignment and CRC32 tags. Legacy callers explicitly
    /// choosing this method may replace an existing file.
    pub fn write_file<P: AsRef<Path>>(
        path: P,
        config: &ModelConfig,
        tensors: &[NsmWriteTensor<'_>],
    ) -> Result<usize, ModelError> {
        Self::write_file_inner(path.as_ref(), config, tensors, false)
    }

    /// Creates a new NSM file, atomically refusing an existing destination,
    /// including symlinks/hardlinks/aliases. A write failure may leave only
    /// the partially written newly created file; existing files are untouched.
    pub fn write_file_new<P: AsRef<Path>>(
        path: P,
        config: &ModelConfig,
        tensors: &[NsmWriteTensor<'_>],
    ) -> Result<usize, ModelError> {
        Self::write_file_inner(path.as_ref(), config, tensors, true)
    }

    fn write_file_inner(
        path: &Path,
        config: &ModelConfig,
        tensors: &[NsmWriteTensor<'_>],
        exclusive: bool,
    ) -> Result<usize, ModelError> {
        config.validate()?;
        // NSM1 has a fixed 64-byte header. Reject execution semantics that it
        // cannot preserve instead of producing a valid-looking different model.
        let implicit_head = config.d_model.is_multiple_of(config.n_heads)
            && config.head_dim() == config.d_model / config.n_heads;
        if !implicit_head
            || config.rope_style != ns_core::RopeStyle::HalfSplit
            || config.rope_scaling_factor != 1.0
            || config.sliding_window.is_some()
        {
            return Err(ModelError::InvalidConfig(
                "NSM1 cannot represent non-default head width, RoPE layout/scaling, or sliding-window attention".into(),
            ));
        }
        for field in [
            config.vocab_size,
            config.d_model,
            config.n_layers,
            config.n_heads,
            config.n_kv_heads,
            config.d_ff,
            config.max_seq_len,
            tensors.len(),
        ] {
            u32::try_from(field)
                .map_err(|_| FormatError::InvalidHeader("NSM1 header field exceeds u32".into()))?;
        }

        // Validate every tensor's byte length matches its declared shape & dtype before writing
        for t in tensors {
            let numel = checked_shape_numel(&t.shape)?;
            let expected = t
                .dtype
                .storage_bytes(numel)
                .map_err(|e| FormatError::InvalidHeader(format!("tensor '{}': {e}", t.name)))?;
            if t.data.len() != expected {
                return Err(FormatError::InvalidHeader(format!(
                    "tensor '{}' byte length mismatch: expected {expected} for {} {:?}, got {}",
                    t.name,
                    t.dtype.name(),
                    t.shape,
                    t.data.len()
                ))
                .into());
            }
        }

        // Plan checked metadata and tensor offsets before opening the destination.
        let payload_start =
            Self::payload_start_for_metadata(tensors.iter().map(|t| (t.name, t.shape.len())))?;
        let total_size =
            Self::serialized_size(payload_start, tensors.iter().map(|t| t.data.len()))?;
        let mut cur = payload_start;
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut payload_crc = Crc32::new();
        let zero_pad = [0u8; NSM_PAYLOAD_ALIGN];
        for t in tensors {
            let off = checked_align(cur)?;
            offsets.push(off);
            // CRC covers alignment padding too. Process existing slices directly,
            // rather than duplicating the full packed payload in another Vec.
            payload_crc.update(&zero_pad[..off - cur]);
            payload_crc.update(t.data);
            cur = off
                .checked_add(t.data.len())
                .ok_or_else(|| FormatError::InvalidHeader("NSM payload size overflow".into()))?;
        }
        debug_assert_eq!(cur, total_size);
        let payload_crc = payload_crc.finish();

        // Build header + directory buffer (bytes 0..raw_header_end)
        let mut hdr = Vec::with_capacity(payload_start);
        hdr.extend_from_slice(NSM_MAGIC);
        hdr.extend_from_slice(&NSM_VERSION.to_le_bytes());
        let arch_id: u32 = match config.architecture {
            ModelArchitecture::RustAi => 0,
            ModelArchitecture::Llama => 1,
            ModelArchitecture::Qwen => 2,
            ModelArchitecture::Unknown => 255,
        };
        hdr.extend_from_slice(&arch_id.to_le_bytes());
        let flags: u32 = u32::from(config.tie_embeddings)
            | (u32::from(config.has_qkv_bias) << 1)
            | (u32::from(config.has_qk_norm) << 2);
        hdr.extend_from_slice(&flags.to_le_bytes());
        hdr.extend_from_slice(&(config.vocab_size as u32).to_le_bytes());
        hdr.extend_from_slice(&(config.d_model as u32).to_le_bytes());
        hdr.extend_from_slice(&(config.n_layers as u32).to_le_bytes());
        hdr.extend_from_slice(&(config.n_heads as u32).to_le_bytes());
        hdr.extend_from_slice(&(config.n_kv_heads as u32).to_le_bytes());
        hdr.extend_from_slice(&(config.d_ff as u32).to_le_bytes());
        hdr.extend_from_slice(&(config.max_seq_len as u32).to_le_bytes());
        hdr.extend_from_slice(&config.rope_theta.to_le_bytes());
        hdr.extend_from_slice(&config.rms_norm_eps.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // placeholder for header_crc32 at [56..60]
        hdr.extend_from_slice(&payload_crc.to_le_bytes()); // payload_crc32 at [60..64]

        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            let name_bytes = t.name.as_bytes();
            let name_len = u16::try_from(name_bytes.len())
                .map_err(|_| FormatError::InvalidHeader("tensor name too long".into()))?;
            let rank = u8::try_from(t.shape.len())
                .map_err(|_| FormatError::InvalidHeader("tensor rank > 255".into()))?;
            hdr.extend_from_slice(&name_len.to_le_bytes());
            hdr.extend_from_slice(name_bytes);
            hdr.push(t.dtype.tag());
            hdr.push(rank);
            for &d in &t.shape {
                hdr.extend_from_slice(&(d as u64).to_le_bytes());
            }
            hdr.extend_from_slice(&(off as u64).to_le_bytes());
            hdr.extend_from_slice(&(t.data.len() as u64).to_le_bytes());
        }
        hdr.resize(payload_start, 0);

        // Compute header CRC32 with bytes [56..60] zeroed, then patch it in
        let header_crc = crc32_ieee(&hdr);
        hdr[56..60].copy_from_slice(&header_crc.to_le_bytes());

        let file = if exclusive {
            File::create_new(path)
        } else {
            File::create(path)
        }
        .map_err(FormatError::from)?;
        let mut w = BufWriter::new(file);
        w.write_all(&hdr).map_err(FormatError::from)?;
        let mut cur = payload_start;
        for (t, &off) in tensors.iter().zip(&offsets) {
            w.write_all(&zero_pad[..off - cur])
                .map_err(FormatError::from)?;
            w.write_all(t.data).map_err(FormatError::from)?;
            // Already checked when offsets were planned.
            cur = off + t.data.len();
        }
        w.flush().map_err(FormatError::from)?;
        Ok(total_size)
    }
}

#[derive(Debug)]
enum NsmBacking {
    Mmap(Arc<MmapFile>),
    Owned(AlignedBuffer),
}

/// Loaded `.nsm` v1 model file supporting zero-copy aligned tensor reads and CRC32 integrity checks.
#[derive(Debug)]
pub struct NsmFile {
    config: ModelConfig,
    backing: NsmBacking,
    tensors: Vec<NsmTensorDesc>,
    payload_start: usize,
    payload_crc32: u32,
}

impl NsmFile {
    /// Opens and validates a `.nsm` v1 file.
    pub fn open<P: AsRef<Path>>(path: P, use_mmap: bool) -> Result<Self, ModelError> {
        let backing = if use_mmap {
            match MmapFile::open(path.as_ref()) {
                Ok(m) => NsmBacking::Mmap(Arc::new(m)),
                Err(_) => NsmBacking::Owned(read_all_aligned(path.as_ref())?),
            }
        } else {
            NsmBacking::Owned(read_all_aligned(path.as_ref())?)
        };

        let raw = match &backing {
            NsmBacking::Mmap(m) => m.as_bytes(),
            NsmBacking::Owned(b) => b.as_bytes(),
        };
        if raw.len() < 64 {
            return Err(FormatError::UnexpectedEof {
                context: "NSM1 64-byte header".into(),
            }
            .into());
        }
        if &raw[0..4] != NSM_MAGIC {
            return Err(FormatError::InvalidMagic {
                expected: "NSM1".into(),
                actual: String::from_utf8_lossy(&raw[0..4]).into_owned(),
            }
            .into());
        }
        let version = u32_at(raw, 4)?;
        if version != NSM_VERSION {
            return Err(FormatError::UnsupportedVersion(version).into());
        }
        let arch = match u32_at(raw, 8)? {
            0 => ModelArchitecture::RustAi,
            1 => ModelArchitecture::Llama,
            2 => ModelArchitecture::Qwen,
            _ => ModelArchitecture::Unknown,
        };
        let flags = u32_at(raw, 12)?;
        let config = ModelConfig {
            architecture: arch,
            vocab_size: u32_at(raw, 16)? as usize,
            d_model: u32_at(raw, 20)? as usize,
            n_layers: u32_at(raw, 24)? as usize,
            n_heads: u32_at(raw, 28)? as usize,
            n_kv_heads: u32_at(raw, 32)? as usize,
            d_ff: u32_at(raw, 36)? as usize,
            max_seq_len: u32_at(raw, 40)? as usize,
            rope_theta: f32::from_bits(u32_at(raw, 44)?),
            rms_norm_eps: f32::from_bits(u32_at(raw, 48)?),
            tie_embeddings: (flags & 1) != 0,
            has_qkv_bias: (flags & 2) != 0,
            has_qk_norm: (flags & 4) != 0,
            ..ModelConfig::default()
        };
        config.validate()?;

        let tensor_count = u32_at(raw, 52)? as usize;
        let expected_hdr_crc = u32_at(raw, 56)?;
        let payload_crc32 = u32_at(raw, 60)?;

        let mut cursor = 64usize;
        let mut tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            if cursor + 2 > raw.len() {
                return Err(FormatError::UnexpectedEof {
                    context: "NSM tensor name_len".into(),
                }
                .into());
            }
            let name_len = u16::from_le_bytes([raw[cursor], raw[cursor + 1]]) as usize;
            cursor += 2;
            if cursor + name_len + 2 > raw.len() {
                return Err(FormatError::UnexpectedEof {
                    context: "NSM tensor entry".into(),
                }
                .into());
            }
            let name = std::str::from_utf8(&raw[cursor..cursor + name_len])
                .map_err(|_| FormatError::InvalidHeader("non-UTF8 tensor name".into()))?
                .to_string();
            cursor += name_len;
            let dtype = DType::from_tag(raw[cursor]).ok_or_else(|| {
                FormatError::InvalidHeader(format!("unknown dtype tag {}", raw[cursor]))
            })?;
            let rank = raw[cursor + 1] as usize;
            cursor += 2;
            let dims_bytes = rank
                .checked_mul(8)
                .and_then(|v| v.checked_add(16))
                .ok_or_else(|| FormatError::InvalidHeader("rank overflow".into()))?;
            if cursor + dims_bytes > raw.len() {
                return Err(FormatError::UnexpectedEof {
                    context: "NSM tensor dims/offsets".into(),
                }
                .into());
            }
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                let d = u64_at(raw, cursor)?;
                cursor += 8;
                shape.push(usize::try_from(d).map_err(|_| {
                    FormatError::InvalidHeader(format!("dimension {d} overflows usize"))
                })?);
            }
            let data_offset_u64 = u64_at(raw, cursor)?;
            cursor += 8;
            let byte_len_u64 = u64_at(raw, cursor)?;
            cursor += 8;

            let end_u64 =
                data_offset_u64
                    .checked_add(byte_len_u64)
                    .ok_or(FormatError::InvalidOffset {
                        offset: data_offset_u64,
                        len: byte_len_u64,
                        file_len: raw.len() as u64,
                    })?;
            if end_u64 > raw.len() as u64 {
                return Err(FormatError::InvalidOffset {
                    offset: data_offset_u64,
                    len: byte_len_u64,
                    file_len: raw.len() as u64,
                }
                .into());
            }
            tensors.push(NsmTensorDesc {
                name,
                dtype,
                shape,
                data_offset: data_offset_u64 as usize,
                byte_len: byte_len_u64 as usize,
            });
        }

        let payload_start = align_up(cursor, NSM_PAYLOAD_ALIGN);
        if payload_start > raw.len() {
            return Err(FormatError::UnexpectedEof {
                context: "NSM header alignment padding".into(),
            }
            .into());
        }

        // Reject any tensor whose offset aliases the header/directory or whose byte_len disagrees with shape/dtype
        for t in &tensors {
            if t.data_offset < payload_start {
                return Err(FormatError::InvalidOffset {
                    offset: t.data_offset as u64,
                    len: t.byte_len as u64,
                    file_len: raw.len() as u64,
                }
                .into());
            }
            let numel = checked_shape_numel(&t.shape)?;
            let expected = t
                .dtype
                .storage_bytes(numel)
                .map_err(|e| FormatError::InvalidHeader(format!("tensor '{}': {e}", t.name)))?;
            if t.byte_len != expected {
                return Err(FormatError::InvalidHeader(format!(
                    "tensor '{}' byte_len {} does not match {} {:?} (expected {expected})",
                    t.name,
                    t.byte_len,
                    t.dtype.name(),
                    t.shape
                ))
                .into());
            }
        }

        // Verify header CRC32 immediately on open
        let mut hdr_copy = raw[..payload_start].to_vec();
        hdr_copy[56..60].copy_from_slice(&0u32.to_le_bytes());
        let actual_hdr_crc = crc32_ieee(&hdr_copy);
        if actual_hdr_crc != expected_hdr_crc {
            return Err(FormatError::ChecksumMismatch {
                expected: expected_hdr_crc,
                actual: actual_hdr_crc,
            }
            .into());
        }

        Ok(Self {
            config,
            backing,
            tensors,
            payload_start,
            payload_crc32,
        })
    }

    /// Verifies full payload CRC32 integrity checksum across all tensor weights.
    pub fn verify_payload_checksum(&self) -> Result<(), FormatError> {
        let raw = self.raw_bytes();
        let actual = crc32_ieee(&raw[self.payload_start..]);
        if actual != self.payload_crc32 {
            return Err(FormatError::ChecksumMismatch {
                expected: self.payload_crc32,
                actual,
            });
        }
        Ok(())
    }

    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[must_use]
    pub fn tensors(&self) -> &[NsmTensorDesc] {
        &self.tensors
    }

    #[must_use]
    pub fn file_bytes(&self) -> usize {
        self.raw_bytes().len()
    }

    #[must_use]
    pub const fn is_mmap(&self) -> bool {
        matches!(self.backing, NsmBacking::Mmap(_))
    }

    #[must_use]
    fn raw_bytes(&self) -> &[u8] {
        match &self.backing {
            NsmBacking::Mmap(m) => m.as_bytes(),
            NsmBacking::Owned(b) => b.as_bytes(),
        }
    }

    /// Looks up a tensor descriptor and raw byte slice by exact tensor name.
    #[must_use]
    pub fn tensor_bytes(&self, name: &str) -> Option<(&NsmTensorDesc, &[u8])> {
        let desc = self.tensors.iter().find(|t| t.name == name)?;
        let raw = self.raw_bytes();
        Some((
            desc,
            &raw[desc.data_offset..desc.data_offset + desc.byte_len],
        ))
    }

    /// Zero-copy `&[f32]` view for an `F32` tensor by name (guaranteed 64-byte aligned in `.nsm`).
    #[must_use]
    pub fn tensor_f32_zero_copy(&self, name: &str) -> Option<&[f32]> {
        let desc = self.tensors.iter().find(|t| t.name == name)?;
        if desc.dtype != DType::F32 || !desc.byte_len.is_multiple_of(4) {
            return None;
        }
        let count = desc.byte_len / 4;
        match &self.backing {
            NsmBacking::Mmap(m) => m.f32_slice_if_aligned(desc.data_offset, count),
            NsmBacking::Owned(buf) => {
                if !cfg!(target_endian = "little") || !desc.data_offset.is_multiple_of(4) {
                    return None;
                }
                let full = buf.as_f32_slice().ok()?;
                let start = desc.data_offset / 4;
                full.get(start..start + count)
            }
        }
    }
}

fn checked_align(value: usize) -> Result<usize, FormatError> {
    value
        .checked_add(NSM_PAYLOAD_ALIGN - 1)
        .map(|v| v & !(NSM_PAYLOAD_ALIGN - 1))
        .ok_or_else(|| FormatError::InvalidHeader("NSM alignment overflow".into()))
}

fn align_up(v: usize, align: usize) -> usize {
    (v + (align - 1)) & !(align - 1)
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize, FormatError> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FormatError::InvalidHeader("tensor shape element count overflow".into()))
    })
}

fn u32_at(b: &[u8], off: usize) -> Result<u32, FormatError> {
    let s = b.get(off..off + 4).ok_or(FormatError::UnexpectedEof {
        context: "NSM u32".into(),
    })?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn u64_at(b: &[u8], off: usize) -> Result<u64, FormatError> {
    let s = b.get(off..off + 8).ok_or(FormatError::UnexpectedEof {
        context: "NSM u64".into(),
    })?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_all_aligned(path: &Path) -> Result<AlignedBuffer, FormatError> {
    use std::io::Read;
    let mut f = File::open(path)?;
    let len = usize::try_from(f.metadata()?.len())
        .map_err(|_| FormatError::InvalidHeader("NSM file size overflows usize".into()))?;
    let mut buf = AlignedBuffer::alloc_zeroed(len).map_err(|e| FormatError::Io(e.to_string()))?;
    f.read_exact(buf.as_bytes_mut())?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nsm_write_read_checksum_and_corruption_detection() {
        let cfg = ModelConfig {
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
        };
        let path = std::env::temp_dir().join(format!("ns_test_{}.nsm", std::process::id()));
        let w = [1.0f32, -2.0, 3.5, 4.25];
        let mut raw_w = Vec::new();
        for v in w {
            raw_w.extend_from_slice(&v.to_le_bytes());
        }
        NsmWriter::write_file(
            &path,
            &cfg,
            &[NsmWriteTensor {
                name: "test.weight",
                dtype: DType::F32,
                shape: vec![4],
                data: &raw_w,
            }],
        )
        .unwrap();

        let loaded = NsmFile::open(&path, true).unwrap();
        loaded.verify_payload_checksum().unwrap();
        assert_eq!(loaded.tensor_f32_zero_copy("test.weight").unwrap(), &w);
        assert_eq!(loaded.tensors()[0].data_offset % 64, 0);
        drop(loaded);

        // Corrupt 1 byte in payload and verify checksum failure
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        let loaded_bad = NsmFile::open(&path, false).unwrap();
        assert!(loaded_bad.verify_payload_checksum().is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn exact_metadata_and_streamed_padding_crc_match() {
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 64,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            d_ff: 64,
            max_seq_len: 128,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let path = std::env::temp_dir().join(format!(
            "ns_stream_{}_{}.nsm",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let x = 1.0f32.to_le_bytes();
        let y = [0xA5; 20];
        let tensors = [
            NsmWriteTensor {
                name: "a",
                dtype: DType::F32,
                shape: vec![1],
                data: &x,
            },
            NsmWriteTensor {
                name: "b",
                dtype: DType::Q4_0,
                shape: vec![1, 32],
                data: &y,
            },
        ];
        let start =
            NsmWriter::payload_start_for_metadata(tensors.iter().map(|t| (t.name, t.shape.len())))
                .unwrap();
        let exact = NsmWriter::serialized_size(start, [x.len(), y.len()]).unwrap();
        assert_eq!(exact, start + 64 + y.len());
        assert_eq!(NsmWriter::write_file(&path, &cfg, &tensors).unwrap(), exact);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), exact as u64);
        let file = NsmFile::open(&path, false).unwrap();
        file.verify_payload_checksum().unwrap();
        assert_eq!(file.tensor_bytes("a").unwrap().1, &x);
        assert_eq!(file.tensor_bytes("b").unwrap().1, &y);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[start + 4..start + 64], &[0; 60]);
        assert_eq!(u32_at(&bytes, 60).unwrap(), crc32_ieee(&bytes[start..]));
        drop(file);
        let _ = std::fs::remove_file(&path);
        assert!(NsmWriter::serialized_size(64, [usize::MAX]).is_err());
        assert!(NsmWriter::payload_start_for_metadata([("x", 256)]).is_err());
    }
}
