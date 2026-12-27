//! RustAI `R5TK` Byte-level BPE tokenizer implementation with strict binary validation.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use ns_core::{FormatError, TokenizerError, TokenizerProvider};

/// Standard RustAI special token IDs.
pub const PAD_ID: u32 = 0;
pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const SYSTEM_ID: u32 = 3;
pub const USER_ID: u32 = 4;
pub const ASSISTANT_ID: u32 = 5;
pub const END_ID: u32 = 6;
pub const FIM_PREFIX_ID: u32 = 7;
pub const FIM_SUFFIX_ID: u32 = 8;
pub const FIM_MIDDLE_ID: u32 = 9;

/// Single vocabulary entry storing raw UTF-8/byte sequence and special-token flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenEntry {
    pub is_special: bool,
    pub bytes: Vec<u8>,
}

/// Rust-native Byte-level BPE tokenizer compatible with RustAI `R5TK` v1 binary files.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: Vec<TokenEntry>,
    byte_to_id: [u32; 256],
    /// `(left_id, right_id) -> (merge_rank, merged_id)`
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens sorted by descending byte length for greedy longest-prefix match.
    special_tokens: Vec<(Vec<u8>, u32)>,
}

fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8], ctx: &str) -> Result<(), FormatError> {
    r.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            FormatError::UnexpectedEof {
                context: ctx.to_string(),
            }
        } else {
            FormatError::Io(e.to_string())
        }
    })
}

fn read_u8(r: &mut impl Read, ctx: &str) -> Result<u8, FormatError> {
    let mut b = [0u8; 1];
    read_exact_or_eof(r, &mut b, ctx)?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read, ctx: &str) -> Result<u16, FormatError> {
    let mut b = [0u8; 2];
    read_exact_or_eof(r, &mut b, ctx)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32(r: &mut impl Read, ctx: &str) -> Result<u32, FormatError> {
    let mut b = [0u8; 4];
    read_exact_or_eof(r, &mut b, ctx)?;
    Ok(u32::from_le_bytes(b))
}

impl BpeTokenizer {
    /// Loads a `R5TK` v1 binary tokenizer file from disk with full corruption checks.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let file = File::open(path.as_ref()).map_err(FormatError::from)?;
        let mut r = BufReader::new(file);
        Self::from_reader(&mut r)
    }

    /// Parses a `R5TK` v1 tokenizer from any `Read` stream.
    pub fn from_reader(r: &mut impl Read) -> Result<Self, TokenizerError> {
        let mut magic = [0u8; 4];
        read_exact_or_eof(r, &mut magic, "tokenizer magic")?;
        if &magic != b"R5TK" {
            return Err(FormatError::InvalidMagic {
                expected: "R5TK".into(),
                actual: String::from_utf8_lossy(&magic).into_owned(),
            }
            .into());
        }

        let version = read_u32(r, "tokenizer version")?;
        if version != 1 {
            return Err(FormatError::UnsupportedVersion(version).into());
        }

        let vocab_size = read_u32(r, "vocab_size")? as usize;
        let _n_special = read_u32(r, "n_special")? as usize;
        let n_merges = read_u32(r, "n_merges")? as usize;

        if vocab_size == 0 || vocab_size > 2_000_000 {
            return Err(TokenizerError::InvalidVocab(format!(
                "vocab_size {vocab_size} out of sane bounds"
            )));
        }
        if n_merges > 10_000_000 {
            return Err(TokenizerError::InvalidVocab(format!(
                "n_merges {n_merges} out of sane bounds"
            )));
        }

        let mut byte_to_id = [0u32; 256];
        for slot in &mut byte_to_id {
            let id = read_u32(r, "byte_to_id")?;
            if (id as usize) >= vocab_size {
                return Err(TokenizerError::InvalidTokenId { id, vocab_size });
            }
            *slot = id;
        }

        let mut vocab = Vec::with_capacity(vocab_size);
        let mut special_tokens = Vec::new();
        for id in 0..vocab_size {
            let is_special = read_u8(r, "token is_special")? != 0;
            let len = read_u16(r, "token byte length")? as usize;
            let mut bytes = vec![0u8; len];
            read_exact_or_eof(r, &mut bytes, "token bytes")?;
            if is_special && !bytes.is_empty() {
                special_tokens.push((bytes.clone(), id as u32));
            }
            vocab.push(TokenEntry { is_special, bytes });
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::with_capacity(n_merges);
        for rank in 0..n_merges {
            let left = read_u32(r, "merge left")?;
            let right = read_u32(r, "merge right")?;
            let merged = read_u32(r, "merge merged")?;
            if (left as usize) >= vocab_size
                || (right as usize) >= vocab_size
                || (merged as usize) >= vocab_size
            {
                return Err(TokenizerError::InvalidVocab(format!(
                    "merge rank {rank} references out-of-range token id"
                )));
            }
            merges.insert((left, right), (rank as u32, merged));
        }

        Ok(Self {
            vocab,
            byte_to_id,
            merges,
            special_tokens,
        })
    }

    /// Returns total vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns number of BPE merge rules.
    #[must_use]
    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// Returns vocabulary entries.
    #[must_use]
    pub fn vocab(&self) -> &[TokenEntry] {
        &self.vocab
    }

    /// Encodes `text` into token IDs, matching the reference RustAI BPE tokenizer identically.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2 + 8);
        let mut i = 0;
        let mut plain_start = 0;

        while i < bytes.len() {
            let mut matched_special: Option<(usize, u32)> = None;
            if bytes[i] == b'<' {
                for (pat, id) in &self.special_tokens {
                    if bytes[i..].starts_with(pat) {
                        matched_special = Some((pat.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched_special {
                if plain_start < i {
                    self.encode_plain(&bytes[plain_start..i], &mut out);
                }
                out.push(id);
                i += len;
                plain_start = i;
            } else {
                i += 1;
            }
        }
        if plain_start < bytes.len() {
            self.encode_plain(&bytes[plain_start..], &mut out);
        }
        out
    }

    /// Counts how many tokens `text` encodes to.
    #[must_use]
    pub fn count_tokens(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    /// Exact pre-tokenizer matching HF `Split(Regex(r"\n|[ \t]+"), behavior="isolated")`
    /// followed by `ByteLevel(add_prefix_space=False, use_regex=False)`.
    fn encode_plain(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut i = 0;
        let n = bytes.len();
        while i < n {
            let b = bytes[i];
            let end = if b == b'\n' {
                i + 1
            } else if b == b' ' || b == b'\t' {
                let mut j = i + 1;
                while j < n && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                j
            } else {
                let mut j = i + 1;
                while j < n && bytes[j] != b'\n' && bytes[j] != b' ' && bytes[j] != b'\t' {
                    j += 1;
                }
                j
            };
            self.encode_chunk(&bytes[i..end], out);
            i = end;
        }
    }

    fn encode_chunk(&self, chunk: &[u8], out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = chunk.iter().map(|&b| self.byte_to_id[b as usize]).collect();

        let mut next = Vec::with_capacity(ids.len());
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);
            let mut best_merged = 0u32;

            for w in ids.windows(2) {
                if let Some(&(rank, merged)) = self.merges.get(&(w[0], w[1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = (w[0], w[1]);
                    best_merged = merged;
                }
            }
            if best_rank == u32::MAX {
                break;
            }

            next.clear();
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            std::mem::swap(&mut ids, &mut next);
        }

        out.extend_from_slice(&ids);
    }

    /// Decodes a sequence of token IDs into UTF-8 text.
    #[must_use]
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if let Some(entry) = self.vocab.get(id as usize) {
                if skip_special && entry.is_special {
                    continue;
                }
                raw.extend_from_slice(&entry.bytes);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Returns raw byte slice for a single token ID.
    #[must_use]
    pub fn decode_token_bytes(&self, id: u32, skip_special: bool) -> &[u8] {
        if let Some(entry) = self.vocab.get(id as usize) {
            if skip_special && entry.is_special {
                return &[];
            }
            return &entry.bytes;
        }
        &[]
    }

    /// Constructs a synthetic in-memory tokenizer for unit tests.
    #[must_use]
    pub fn from_parts(
        vocab: Vec<TokenEntry>,
        byte_to_id: [u32; 256],
        merges: HashMap<(u32, u32), (u32, u32)>,
    ) -> Self {
        let mut special_tokens = Vec::new();
        for (id, entry) in vocab.iter().enumerate() {
            if entry.is_special && !entry.bytes.is_empty() {
                special_tokens.push((entry.bytes.clone(), id as u32));
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        Self {
            vocab,
            byte_to_id,
            merges,
            special_tokens,
        }
    }
}

static R5TK_EOS_IDS: [u32; 2] = [EOS_ID, END_ID];

impl TokenizerProvider for BpeTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        Self::encode(self, text)
    }

    fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        Self::decode(self, ids, skip_special)
    }

    fn decode_token_bytes(&self, token_id: u32, skip_special: bool) -> &[u8] {
        Self::decode_token_bytes(self, token_id, skip_special)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(BOS_ID)
    }

    fn eos_token_ids(&self) -> &[u32] {
        &R5TK_EOS_IDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rejects_bad_magic_and_truncated_stream() {
        let mut bad = Cursor::new(b"NOPE\x01\x00\x00\x00");
        assert!(BpeTokenizer::from_reader(&mut bad).is_err());

        let mut trunc = Cursor::new(b"R5TK\x01\x00");
        assert!(BpeTokenizer::from_reader(&mut trunc).is_err());
    }
}
