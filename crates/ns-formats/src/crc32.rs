//! Standard IEEE 802.3 CRC-32 checksum (pure Rust, zero dependencies).

/// Incremental IEEE CRC, allowing aligned payloads to be checksummed without a
/// second full-size allocation. The state is finalized only after all chunks.
pub(crate) struct Crc32(u32);

impl Crc32 {
    pub(crate) const fn new() -> Self {
        Self(0xFFFF_FFFF)
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.0 ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (self.0 & 1).wrapping_neg();
                self.0 = (self.0 >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }

    pub(crate) const fn finish(self) -> u32 {
        !self.0
    }
}

/// Computes IEEE 802.3 CRC-32 over `data`.
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = Crc32::new();
    crc.update(data);
    crc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        let mut crc = Crc32::new();
        crc.update(b"123");
        crc.update(b"");
        crc.update(b"456789");
        assert_eq!(crc.finish(), 0xCBF4_3926);
    }
}
