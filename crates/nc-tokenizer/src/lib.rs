//! Rust-native universal tokenization engine (`nc-tokenizer`):
//! - RustAI `R5TK` Byte-level BPE tokenizer
//! - Hugging Face `tokenizer.json` (ByteLevel BPE, SentencePiece/Metaspace BPE, Unigram)
//! - GGUF embedded tokenizer metadata
//! - Universal chat templates (`RustAI`, `ChatML`, `Zephyr`, `Llama3`, `Llama2`, `Raw`)
//! - UTF-8 safe streaming detokenizer

use std::fs::File;
use std::io::Read;
use std::path::Path;

use nc_core::{ChatTemplateKind, FormatError, TokenizerError, TokenizerProvider};

pub mod bpe;
pub mod context;
pub mod hf;
pub mod streaming;
pub mod template;

pub use bpe::{
    ASSISTANT_ID, BOS_ID, BpeTokenizer, END_ID, EOS_ID, FIM_MIDDLE_ID, FIM_PREFIX_ID,
    FIM_SUFFIX_ID, PAD_ID, SYSTEM_ID, TokenEntry, USER_ID,
};
pub use hf::{
    GgufTokenizerData, PreTokenizerKind, TokenizerAlgo, UniversalTokenizer, bytes_to_unicode_table,
    split_pretokenizer,
};
pub use streaming::StreamingDetokenizer;
pub use template::{
    ChatMessage, ChatRole, DEFAULT_SYSTEM_EN, DEFAULT_SYSTEM_RU, PromptMode, build_complete_ids,
    build_fim_ids, build_multiturn_chat_ids, format_universal_chat_text,
};

/// Unified tokenizer enum supporting RustAI `R5TK`, Hugging Face `tokenizer.json`, and GGUF models.
#[derive(Debug, Clone)]
pub enum Tokenizer {
    R5tk(Box<BpeTokenizer>),
    Universal(Box<UniversalTokenizer>),
}

impl Tokenizer {
    /// Loads a tokenizer from either a file (`tokenizer.bin` `R5TK` or `tokenizer.json` HF)
    /// or a model directory containing `tokenizer.json` / `tokenizer.bin`.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let p = path.as_ref();
        if p.is_dir() {
            let hf = p.join("tokenizer.json");
            if hf.exists() {
                return Ok(Self::Universal(Box::new(
                    UniversalTokenizer::from_hf_json_file(hf)?,
                )));
            }
            let r5 = p.join("tokenizer.bin");
            if r5.exists() {
                return Ok(Self::R5tk(Box::new(BpeTokenizer::load(r5)?)));
            }
            return Err(TokenizerError::InvalidVocab(format!(
                "no tokenizer.json or tokenizer.bin found in {}",
                p.display()
            )));
        }

        let mut magic = [0u8; 4];
        {
            let mut f = File::open(p).map_err(FormatError::from)?;
            let _ = f.read(&mut magic).map_err(FormatError::from)?;
        }
        if &magic == b"R5TK" {
            Ok(Self::R5tk(Box::new(BpeTokenizer::load(p)?)))
        } else {
            Ok(Self::Universal(Box::new(
                UniversalTokenizer::from_hf_json_file(p)?,
            )))
        }
    }

    /// Constructs a unified tokenizer from GGUF embedded vocabulary metadata.
    pub fn from_gguf(data: GgufTokenizerData) -> Result<Self, TokenizerError> {
        Ok(Self::Universal(Box::new(
            UniversalTokenizer::from_gguf_data(data)?,
        )))
    }

    /// Returns human-readable tokenizer backend description.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::R5tk(_) => "R5TK-ByteBPE",
            Self::Universal(u) => match u.algo() {
                TokenizerAlgo::ByteLevelBpe => "HF/GGUF-ByteLevelBPE",
                TokenizerAlgo::SentencePieceBpe => "SentencePiece-BPE",
                TokenizerAlgo::Unigram => "Unigram",
            },
        }
    }

    /// Returns detected chat template style.
    #[must_use]
    pub fn chat_template_kind(&self) -> ChatTemplateKind {
        match self {
            Self::R5tk(_) => ChatTemplateKind::RustAi,
            Self::Universal(u) => u.chat_template_kind(),
        }
    }

    /// Builds chat prompt token IDs and default stop token IDs using the tokenizer's native chat template.
    #[must_use]
    pub fn build_chat_prompt(
        &self,
        system_override: Option<&str>,
        turns: &[(String, String)],
        current_user: &str,
        max_prompt_tokens: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        match self {
            Self::R5tk(bpe) => build_multiturn_chat_ids(
                bpe,
                system_override,
                turns,
                current_user,
                max_prompt_tokens,
            ),
            Self::Universal(u) => {
                let kind = u.chat_template_kind();
                // Trim oldest turns if exceeding budget
                let mut start_turn = 0usize;
                let mut ids;
                loop {
                    let text = format_universal_chat_text(
                        kind,
                        system_override,
                        &turns[start_turn..],
                        current_user,
                    );
                    let mut cur = Vec::new();
                    if u.add_bos_token()
                        && let Some(bos) = u.bos_token_id()
                    {
                        cur.push(bos);
                    }
                    cur.extend(u.encode(&text));
                    ids = cur;
                    if ids.len() <= max_prompt_tokens || start_turn >= turns.len() {
                        break;
                    }
                    start_turn += 1;
                }
                let stops = u.eos_token_ids().to_vec();
                (ids, stops)
            }
        }
    }

    /// Builds completion prompt token IDs and default stop token IDs.
    #[must_use]
    pub fn build_complete_prompt(&self, prompt: &str) -> (Vec<u32>, Vec<u32>) {
        match self {
            Self::R5tk(bpe) => build_complete_ids(bpe, prompt),
            Self::Universal(u) => {
                let mut ids = Vec::new();
                if u.add_bos_token()
                    && let Some(bos) = u.bos_token_id()
                {
                    ids.push(bos);
                }
                ids.extend(u.encode(prompt));
                (ids, u.eos_token_ids().to_vec())
            }
        }
    }

    /// Builds Fill-in-the-Middle prompt token IDs and stop IDs.
    #[must_use]
    pub fn build_fim_prompt(&self, prefix: &str, suffix: &str) -> (Vec<u32>, Vec<u32>) {
        match self {
            Self::R5tk(bpe) => build_fim_ids(bpe, prefix, suffix),
            Self::Universal(u) => {
                let text = format!("<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>");
                (u.encode(&text), u.eos_token_ids().to_vec())
            }
        }
    }

    /// Convenience passthrough to `TokenizerProvider::vocab_size`.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        TokenizerProvider::vocab_size(self)
    }

    /// Sorted gaps inside the tokenizer's ID extent, not including padding
    /// rows beyond that extent. R5TK and GGUF declare every ID by table index.
    #[must_use]
    pub fn undefined_token_ids(&self) -> &[usize] {
        match self {
            Self::R5tk(_) => &[],
            Self::Universal(u) => u.undefined_token_ids(),
        }
    }

    /// Whether a token ID was declared by this tokenizer.
    #[must_use]
    pub fn has_token_id(&self, id: u32) -> bool {
        let id = id as usize;
        id < self.vocab_size() && self.undefined_token_ids().binary_search(&id).is_err()
    }

    /// Convenience passthrough to `TokenizerProvider::encode`.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        TokenizerProvider::encode(self, text)
    }

    /// Convenience passthrough to `TokenizerProvider::decode`.
    #[must_use]
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        TokenizerProvider::decode(self, ids, skip_special)
    }

    /// Convenience passthrough to `TokenizerProvider::decode_token_bytes`.
    #[must_use]
    pub fn decode_token_bytes(&self, token_id: u32, skip_special: bool) -> &[u8] {
        TokenizerProvider::decode_token_bytes(self, token_id, skip_special)
    }
}

impl TokenizerProvider for Tokenizer {
    fn vocab_size(&self) -> usize {
        match self {
            Self::R5tk(b) => b.vocab_size(),
            Self::Universal(u) => u.vocab_size(),
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::R5tk(b) => b.encode(text),
            Self::Universal(u) => u.encode(text),
        }
    }

    fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        match self {
            Self::R5tk(b) => b.decode(ids, skip_special),
            Self::Universal(u) => u.decode(ids, skip_special),
        }
    }

    fn decode_token_bytes(&self, token_id: u32, skip_special: bool) -> &[u8] {
        match self {
            Self::R5tk(b) => b.decode_token_bytes(token_id, skip_special),
            Self::Universal(u) => u.decode_token_bytes(token_id, skip_special),
        }
    }

    fn bos_token_id(&self) -> Option<u32> {
        match self {
            Self::R5tk(b) => b.bos_token_id(),
            Self::Universal(u) => u.bos_token_id(),
        }
    }

    fn eos_token_ids(&self) -> &[u32] {
        match self {
            Self::R5tk(b) => b.eos_token_ids(),
            Self::Universal(u) => u.eos_token_ids(),
        }
    }
}
