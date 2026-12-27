//! UTF-8 safe streaming detokenizer that never splits multi-byte codepoints across chunks.

use nc_core::TokenizerProvider;

/// Buffers raw bytes from incremental byte-level BPE tokens and emits only complete valid UTF-8.
#[derive(Debug, Default, Clone)]
pub struct StreamingDetokenizer {
    pending: Vec<u8>,
    skip_special: bool,
}

impl StreamingDetokenizer {
    /// Creates a new streaming detokenizer.
    #[must_use]
    pub const fn new(skip_special: bool) -> Self {
        Self {
            pending: Vec::new(),
            skip_special,
        }
    }

    /// Clears buffered partial UTF-8 bytes.
    pub fn reset(&mut self) {
        self.pending.clear();
    }

    /// Pushes the next generated token ID and returns any newly completed valid UTF-8 string.
    ///
    /// Multi-byte characters (such as Cyrillic or emoji) that span multiple BPE tokens are held
    /// until their final continuation byte arrives, preventing UTF-8 corruption.
    pub fn push_token<T: TokenizerProvider + ?Sized>(
        &mut self,
        tokenizer: &T,
        token_id: u32,
    ) -> String {
        let bytes = tokenizer.decode_token_bytes(token_id, self.skip_special);
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        self.drain_valid_utf8()
    }

    /// Flushes any trailing bytes at end-of-stream using lossy UTF-8 conversion if incomplete.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut emitted = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            emitted.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        // Definitely invalid UTF-8 byte sequence (not an incomplete prefix)
                        emitted.push('\u{FFFD}');
                        self.pending.drain(..invalid_len);
                    } else {
                        // Incomplete multi-byte UTF-8 suffix — wait for subsequent token(s)
                        break;
                    }
                }
            }
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BpeTokenizer;
    use crate::bpe::TokenEntry;
    use std::collections::HashMap;

    #[test]
    fn streaming_detokenizer_handles_split_cyrillic_and_emoji() {
        // Construct byte-only vocab (ids 0..256 map 1:1 to byte value)
        let vocab: Vec<TokenEntry> = (0u8..=255)
            .map(|b| TokenEntry {
                is_special: false,
                bytes: vec![b],
            })
            .collect();
        let mut byte_to_id = [0u32; 256];
        for (i, slot) in byte_to_id.iter_mut().enumerate() {
            *slot = i as u32;
        }
        let tok = BpeTokenizer::from_parts(vocab, byte_to_id, HashMap::new());
        let text = "Привет, мир! 🦀";
        let ids = tok.encode(text);

        let mut detok = StreamingDetokenizer::new(true);
        let mut reconstructed = String::new();
        for &id in &ids {
            let chunk = detok.push_token(&tok, id);
            assert!(!chunk.contains('\u{FFFD}'));
            reconstructed.push_str(&chunk);
        }
        reconstructed.push_str(&detok.flush());
        assert_eq!(reconstructed, text);
    }
}
