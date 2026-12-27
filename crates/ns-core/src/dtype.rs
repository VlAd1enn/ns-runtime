//! Data type definitions for Neural Systems tensors and quantized formats.

use core::fmt;

use crate::error::TensorError;

/// Element data type supported by Neural Systems Runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 floating point (reference precision).
    F32,
    /// 16-bit IEEE 754 half-precision floating point.
    F16,
    /// 16-bit Brain Floating Point.
    BF16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Unsigned 32-bit integer.
    U32,
    /// Neural Systems NSM1 block-wise symmetric 8-bit quantization (32 elements/block: 4B f32 scale + 32B i8 = 36B).
    Q8_0,
    /// Neural Systems NSM1 block-wise symmetric 4-bit quantization (32 elements/block: 4B f32 scale + 16B packed = 20B).
    Q4_0,
    /// Neural Systems NSM1 v2 block-wise symmetric 6-bit quantization (32 elements/block: 4B f32 scale + 24B packed = 28B, 7.0 bpw).
    Q6_0,
    /// Neural Systems NSM1 v2 block-wise symmetric 5-bit quantization (32 elements/block: 4B f32 scale + 4B qh + 16B ql = 24B, 6.0 bpw).
    Q5_0,
    /// Neural Systems NSM1 v2 block-wise symmetric 3-bit quantization (32 elements/block: 4B f32 scale + 12B packed = 16B, 4.0 bpw).
    Q3_0,
    /// Neural Systems NSM1 v2 EXPERIMENTAL block-wise asymmetric 2-bit quantization (32 elements/block: 2B f16 scale + 2B f16 min + 8B packed = 12B, 3.0 bpw).
    Q2_0,
    /// GGUF `Q8_0` (32 elements/block: 2B f16 scale + 32B i8 = 34B).
    GgufQ8_0,
    /// GGUF `Q4_0` (32 elements/block: 2B f16 scale + 16B split-half nibbles = 18B).
    GgufQ4_0,
    /// GGUF `Q4_1` (32 elements/block: 2B f16 d + 2B f16 m + 16B split-half nibbles = 20B).
    GgufQ4_1,
    /// GGUF `Q5_0` (32 elements/block: 2B f16 d + 4B qh + 16B qs = 22B).
    GgufQ5_0,
    /// GGUF `Q5_1` (32 elements/block: 2B f16 d + 2B f16 m + 4B qh + 16B qs = 24B).
    GgufQ5_1,
    /// GGUF `Q2_K` (256 elements/superblock: 84B).
    GgufQ2K,
    /// GGUF `Q3_K` (256 elements/superblock: 110B).
    GgufQ3K,
    /// GGUF `Q4_K` (256 elements/superblock: 144B).
    GgufQ4K,
    /// GGUF `Q5_K` (256 elements/superblock: 176B).
    GgufQ5K,
    /// GGUF `Q6_K` (256 elements/superblock: 210B).
    GgufQ6K,
    /// GGUF `Q8_K` (256 elements/superblock: 292B).
    GgufQ8K,
}

impl DType {
    /// Human-readable canonical type name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q6_0 => "q6_0",
            Self::Q5_0 => "q5_0",
            Self::Q3_0 => "q3_0",
            Self::Q2_0 => "q2_0",
            Self::GgufQ8_0 => "gguf_q8_0",
            Self::GgufQ4_0 => "gguf_q4_0",
            Self::GgufQ4_1 => "gguf_q4_1",
            Self::GgufQ5_0 => "gguf_q5_0",
            Self::GgufQ5_1 => "gguf_q5_1",
            Self::GgufQ2K => "gguf_q2_k",
            Self::GgufQ3K => "gguf_q3_k",
            Self::GgufQ4K => "gguf_q4_k",
            Self::GgufQ5K => "gguf_q5_k",
            Self::GgufQ6K => "gguf_q6_k",
            Self::GgufQ8K => "gguf_q8_k",
        }
    }

    /// Number of scalar elements per quantization block (`1` for non-quantized types).
    #[must_use]
    pub const fn block_size(self) -> usize {
        match self {
            Self::Q8_0
            | Self::Q4_0
            | Self::Q6_0
            | Self::Q5_0
            | Self::Q3_0
            | Self::Q2_0
            | Self::GgufQ8_0
            | Self::GgufQ4_0
            | Self::GgufQ4_1
            | Self::GgufQ5_0
            | Self::GgufQ5_1 => 32,
            Self::GgufQ2K
            | Self::GgufQ3K
            | Self::GgufQ4K
            | Self::GgufQ5K
            | Self::GgufQ6K
            | Self::GgufQ8K => 256,
            _ => 1,
        }
    }

    /// Size in bytes of one storage block (equals element byte size for non-quantized types).
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 => 1,
            Self::Q8_0 => 36,
            Self::Q4_0 => 20,
            Self::Q6_0 => 28,
            Self::Q5_0 => 24,
            Self::Q3_0 => 16,
            Self::Q2_0 => 12,
            Self::GgufQ8_0 => 34,
            Self::GgufQ4_0 => 18,
            Self::GgufQ4_1 => 20,
            Self::GgufQ5_0 => 22,
            Self::GgufQ5_1 => 24,
            Self::GgufQ2K => 84,
            Self::GgufQ3K => 110,
            Self::GgufQ4K => 144,
            Self::GgufQ5K => 176,
            Self::GgufQ6K => 210,
            Self::GgufQ8K => 292,
        }
    }

    /// Returns `Some(bytes)` for dense unquantized scalar types, or `None` for block-quantized types.
    #[must_use]
    pub const fn element_bytes(self) -> Option<usize> {
        if self.is_quantized() {
            None
        } else {
            Some(self.block_bytes())
        }
    }

    /// Whether this data type uses block quantization.
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        matches!(
            self,
            Self::Q8_0
                | Self::Q4_0
                | Self::Q6_0
                | Self::Q5_0
                | Self::Q3_0
                | Self::Q2_0
                | Self::GgufQ8_0
                | Self::GgufQ4_0
                | Self::GgufQ4_1
                | Self::GgufQ5_0
                | Self::GgufQ5_1
                | Self::GgufQ2K
                | Self::GgufQ3K
                | Self::GgufQ4K
                | Self::GgufQ5K
                | Self::GgufQ6K
                | Self::GgufQ8K
        )
    }

    /// Whether this data type is a floating-point representation.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Computes total storage size in bytes for `numel` elements, checking for overflow
    /// and block-size alignment.
    pub fn storage_bytes(self, numel: usize) -> Result<usize, TensorError> {
        let bs = self.block_size();
        if !numel.is_multiple_of(bs) {
            return Err(TensorError::InvalidQuantBlockAlignment {
                dtype: self,
                numel,
                block_size: bs,
            });
        }
        let blocks = numel / bs;
        blocks
            .checked_mul(self.block_bytes())
            .ok_or(TensorError::SizeOverflow)
    }

    /// Numeric identifier used in `.nsm` binary serialization.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::BF16 => 2,
            Self::I8 => 3,
            Self::U8 => 4,
            Self::I16 => 5,
            Self::I32 => 6,
            Self::U32 => 7,
            Self::Q8_0 => 8,
            Self::Q4_0 => 9,
            Self::GgufQ8_0 => 10,
            Self::GgufQ4_0 => 11,
            Self::GgufQ4_1 => 12,
            Self::GgufQ5_0 => 13,
            Self::GgufQ5_1 => 14,
            Self::GgufQ2K => 15,
            Self::GgufQ3K => 16,
            Self::GgufQ4K => 17,
            Self::GgufQ5K => 18,
            Self::GgufQ6K => 19,
            Self::GgufQ8K => 20,
            Self::Q6_0 => 21,
            Self::Q5_0 => 22,
            Self::Q3_0 => 23,
            Self::Q2_0 => 24,
        }
    }

    /// Reconstructs a `DType` from its `.nsm` binary tag.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::BF16),
            3 => Some(Self::I8),
            4 => Some(Self::U8),
            5 => Some(Self::I16),
            6 => Some(Self::I32),
            7 => Some(Self::U32),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q4_0),
            10 => Some(Self::GgufQ8_0),
            11 => Some(Self::GgufQ4_0),
            12 => Some(Self::GgufQ4_1),
            13 => Some(Self::GgufQ5_0),
            14 => Some(Self::GgufQ5_1),
            15 => Some(Self::GgufQ2K),
            16 => Some(Self::GgufQ3K),
            17 => Some(Self::GgufQ4K),
            18 => Some(Self::GgufQ5K),
            19 => Some(Self::GgufQ6K),
            20 => Some(Self::GgufQ8K),
            21 => Some(Self::Q6_0),
            22 => Some(Self::Q5_0),
            23 => Some(Self::Q3_0),
            24 => Some(Self::Q2_0),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_storage_bytes_and_tags() {
        assert_eq!(DType::F32.storage_bytes(10).unwrap(), 40);
        assert_eq!(DType::F16.storage_bytes(10).unwrap(), 20);
        assert_eq!(DType::Q8_0.storage_bytes(64).unwrap(), 72);
        assert_eq!(DType::Q4_0.storage_bytes(64).unwrap(), 40);
        assert_eq!(DType::Q6_0.storage_bytes(64).unwrap(), 56);
        assert_eq!(DType::Q5_0.storage_bytes(64).unwrap(), 48);
        assert_eq!(DType::Q3_0.storage_bytes(64).unwrap(), 32);
        assert_eq!(DType::Q2_0.storage_bytes(64).unwrap(), 24);
        assert!(DType::Q8_0.storage_bytes(33).is_err());

        for tag in 0..=24 {
            let dt = DType::from_tag(tag).unwrap();
            assert_eq!(dt.tag(), tag);
        }
        assert!(DType::from_tag(99).is_none());
    }
}
