//! Universal Rust-native tokenizer supporting Hugging Face `tokenizer.json`
//! (Byte-level BPE, SentencePiece/Metaspace BPE, Unigram) and GGUF embedded vocabularies.
//!
//! Zero external dependencies: implements GPT-2 byte-to-unicode mapping, exact pure-Rust
//! Qwen2 / Llama-3 / GPT-2 pre-tokenizers, rank- and score-based BPE merges, `<0xXX>` byte
//! fallback, special/added token matching, and O(1) raw-byte decoding for UTF-8 safe streaming.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use ns_core::{ChatTemplateKind, FormatError, JsonValue, TokenizerError, TokenizerProvider};

/// Pre-tokenization splitting rule auto-detected from `tokenizer.json` or GGUF metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// Qwen2 / Qwen2.5 / Qwen3 regex (single-digit `\p{N}`, contractions, Unicode letters/punct/ws).
    Qwen2,
    /// Llama 3 regex (1-3 digit `\p{N}{1,3}`, contractions, Unicode letters/punct/ws).
    Llama3,
    /// Classic GPT-2 regex (`'s|'t|...`, optional space before word/digits/punct).
    Gpt2,
    /// SentencePiece / Metaspace (`' '` -> `'▁'`, optional leading `'▁'`).
    Metaspace { add_prefix_space: bool },
    /// No pre-tokenization splitting.
    None,
}

/// Core subword tokenization algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerAlgo {
    ByteLevelBpe,
    SentencePieceBpe,
    Unigram,
}

/// Metadata used to construct a [`UniversalTokenizer`] directly from GGUF KV fields.
#[derive(Debug, Clone)]
pub struct GgufTokenizerData {
    pub model_kind: String,
    pub pre_kind: Option<String>,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub merges: Vec<String>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_space_prefix: bool,
    pub chat_template: Option<String>,
}

/// Universal Rust-native tokenizer for Hugging Face `tokenizer.json` and GGUF models.
#[derive(Debug, Clone)]
pub struct UniversalTokenizer {
    algo: TokenizerAlgo,
    pre: PreTokenizerKind,
    use_nfc: bool,
    /// Whether a whole byte-level BPE pre-token may bypass its ranked merge table.
    ignore_merges: bool,
    vocab_size: usize,
    /// Sorted IDs missing from a sparse HF vocabulary, including added-token gaps.
    undefined_token_ids: Vec<usize>,
    /// Raw UTF-8 / arbitrary byte payload for each token ID (pre-decoded for O(1) streaming!).
    token_bytes: Vec<Vec<u8>>,
    /// Original vocabulary string (e.g. with `Ġ` or `▁`) for inspection.
    token_pieces: Vec<String>,
    /// Whether token ID is special (skipped when `skip_special == true`).
    is_special: Vec<bool>,
    /// Lookup from encoded piece string (ByteLevel unicode or Metaspace piece) to token ID.
    piece_to_id: HashMap<String, u32>,
    /// Rank-ordered BPE merges: `(left_id, right_id) -> (rank, merged_id)`.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// SentencePiece / Unigram per-token scores (used when `merges` is empty).
    scores: Vec<f32>,
    /// Byte fallback token IDs (`<0x00>` .. `<0xFF>`), if present in vocab.
    byte_fallback_ids: [Option<u32>; 256],
    /// Single-byte token IDs for ByteLevel BPE (`bytes_to_unicode[b] -> id`).
    byte_level_ids: [Option<u32>; 256],
    /// Added/special tokens matched verbatim before pre-tokenization (sorted longest-first).
    added_tokens: Vec<(String, u32)>,
    /// Optional BOS token ID.
    bos_id: Option<u32>,
    /// Stop / EOS token IDs.
    eos_ids: Vec<u32>,
    /// Whether BOS should be prepended automatically by default.
    add_bos_token: bool,
    /// Detected chat template kind.
    chat_template_kind: ChatTemplateKind,
    /// Raw Jinja chat template string (if present).
    raw_chat_template: Option<String>,
}

impl UniversalTokenizer {
    /// Loads a Hugging Face `tokenizer.json` (plus optional sibling `tokenizer_config.json`).
    pub fn from_hf_json_file<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let p = path.as_ref();
        let text = fs::read_to_string(p).map_err(FormatError::from)?;
        let config_json = p
            .parent()
            .map(|d| d.join("tokenizer_config.json"))
            .filter(|cp| cp.exists())
            .and_then(|cp| fs::read_to_string(cp).ok());
        Self::from_hf_json_str(&text, config_json.as_deref())
    }

    /// Parses a Hugging Face `tokenizer.json` string (and optional `tokenizer_config.json` string).
    pub fn from_hf_json_str(
        json_str: &str,
        config_json_str: Option<&str>,
    ) -> Result<Self, TokenizerError> {
        let root = JsonValue::parse(json_str)
            .map_err(|e| TokenizerError::InvalidVocab(format!("invalid tokenizer.json: {e}")))?;

        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::InvalidVocab("tokenizer.json missing 'model'".into()))?;
        let model_type = model
            .get("type")
            .and_then(JsonValue::as_str)
            .unwrap_or("BPE");

        let use_nfc = root
            .get("normalizer")
            .and_then(|n| n.get("type"))
            .and_then(JsonValue::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("NFC"));

        // Detect pre-tokenizer and algorithm
        let (algo, pre) = detect_hf_algo_and_pre(&root, model_type);
        let ignore_merges = match (algo, model.get("ignore_merges")) {
            (TokenizerAlgo::ByteLevelBpe, Some(value)) => value.as_bool().ok_or_else(|| {
                TokenizerError::InvalidVocab("BPE ignore_merges must be a boolean".into())
            })?,
            _ => false,
        };

        // Parse base vocab (BPE: object {piece: id}; Unigram: array [[piece, score], ...])
        let mut max_id = 0usize;
        let mut entries: Vec<(u32, String, f32)> = Vec::new();
        if let Some(vocab_obj) = model.get("vocab").and_then(JsonValue::as_object) {
            entries.reserve(vocab_obj.len());
            for (piece, id_val) in vocab_obj {
                let id = id_val.as_usize().ok_or_else(|| {
                    TokenizerError::InvalidVocab(format!("non-integer vocab id for '{piece}'"))
                })?;
                if id > max_id {
                    max_id = id;
                }
                entries.push((id as u32, piece.clone(), 0.0));
            }
        } else if let Some(vocab_arr) = model.get("vocab").and_then(JsonValue::as_array) {
            entries.reserve(vocab_arr.len());
            for (idx, item) in vocab_arr.iter().enumerate() {
                if let Some(pair) = item.as_array()
                    && pair.len() >= 2
                {
                    let piece = pair[0].as_str().unwrap_or("").to_string();
                    let score = pair[1].as_f32().unwrap_or(0.0);
                    if idx > max_id {
                        max_id = idx;
                    }
                    entries.push((idx as u32, piece, score));
                }
            }
        } else {
            return Err(TokenizerError::InvalidVocab(
                "tokenizer.json model missing 'vocab'".into(),
            ));
        }

        // Collect added_tokens
        let mut added_raw: Vec<(u32, String, bool)> = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(JsonValue::as_array) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(JsonValue::as_usize),
                    item.get("content").and_then(JsonValue::as_str),
                ) {
                    let special = item
                        .get("special")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    if id > max_id {
                        max_id = id;
                    }
                    added_raw.push((id as u32, content.to_string(), special));
                }
            }
        }

        let vocab_size = if entries.is_empty() && added_raw.is_empty() {
            0
        } else {
            max_id + 1
        };

        let mut assigned = vec![false; vocab_size];
        let mut token_pieces = vec![String::new(); vocab_size];
        let mut token_bytes = vec![Vec::new(); vocab_size];
        let mut is_special = vec![false; vocab_size];
        let mut scores = vec![0.0f32; vocab_size];
        let mut piece_to_id = HashMap::with_capacity(vocab_size);

        let u2b = unicode_to_bytes_map();
        for (id, piece, score) in entries {
            let i = id as usize;
            assigned[i] = true;
            let decoded = decode_piece_to_bytes(&piece, algo, &u2b);
            piece_to_id.insert(piece.clone(), id);
            token_pieces[i] = piece;
            token_bytes[i] = decoded;
            scores[i] = score;
        }

        let mut added_tokens: Vec<(String, u32)> = Vec::with_capacity(added_raw.len());
        for (id, content, special) in added_raw {
            let i = id as usize;
            assigned[i] = true;
            token_pieces[i] = content.clone();
            token_bytes[i] = content.as_bytes().to_vec();
            is_special[i] = special;
            piece_to_id.insert(content.clone(), id);
            if !content.is_empty() {
                added_tokens.push((content, id));
            }
        }
        let undefined_token_ids = assigned
            .into_iter()
            .enumerate()
            .filter_map(|(id, present)| (!present).then_some(id))
            .collect();

        // Sort longest first for greedy matching
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        // Parse BPE merges (supports both `"a b"` strings and `["a", "b"]` arrays in HF tokenizer.json v1.0!)
        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get("merges").and_then(JsonValue::as_array) {
            merges.reserve(merge_arr.len());
            for (rank, m) in merge_arr.iter().enumerate() {
                let pair_opt = if let Some(s) = m.as_str() {
                    s.split_once(' ')
                } else if let Some(arr) = m.as_array()
                    && arr.len() == 2
                {
                    match (arr[0].as_str(), arr[1].as_str()) {
                        (Some(a), Some(b)) => Some((a, b)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((a, b)) = pair_opt
                    && let (Some(&la), Some(&rb)) = (piece_to_id.get(a), piece_to_id.get(b))
                {
                    let mut merged = String::with_capacity(a.len() + b.len());
                    merged.push_str(a);
                    merged.push_str(b);
                    if let Some(&mid) = piece_to_id.get(&merged) {
                        merges.entry((la, rb)).or_insert((rank as u32, mid));
                    }
                }
            }
        }

        // Byte tables
        let (byte_level_ids, byte_fallback_ids) = build_byte_tables(&piece_to_id);

        // Parse optional tokenizer_config.json for BOS/EOS/chat_template
        let mut bos_id = None;
        let mut bos_explicitly_null = false;
        let mut eos_ids = Vec::new();
        let mut add_bos_token = matches!(algo, TokenizerAlgo::SentencePieceBpe);
        let mut raw_chat_template = None;

        if let Some(cfg_str) = config_json_str
            && let Ok(cfg) = JsonValue::parse(cfg_str)
        {
            if let Some(ab) = cfg.get("add_bos_token").and_then(JsonValue::as_bool) {
                add_bos_token = ab;
            }
            if let Some(bos_val) = cfg.get("bos_token") {
                if matches!(bos_val, JsonValue::Null) {
                    bos_explicitly_null = true;
                } else if let Some(bos_s) = extract_token_content(Some(bos_val))
                    && let Some(&id) = piece_to_id.get(bos_s)
                {
                    bos_id = Some(id);
                }
            }
            if let Some(eos_s) = extract_token_content(cfg.get("eos_token"))
                && let Some(&id) = piece_to_id.get(eos_s)
            {
                eos_ids.push(id);
            }
            if let Some(tpl) = cfg.get("chat_template").and_then(JsonValue::as_str) {
                raw_chat_template = Some(tpl.to_string());
            }
        }

        // Fallback BOS/EOS detection strictly among actual special tokens
        if bos_id.is_none() && !bos_explicitly_null {
            for cand in ["<|begin_of_text|>", "<s>", "<|bos|>"] {
                if let Some(&id) = piece_to_id.get(cand)
                    && is_special.get(id as usize).copied().unwrap_or(false)
                {
                    bos_id = Some(id);
                    break;
                }
            }
        }
        for cand in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|endoftext|>",
            "</s>",
            "<|eos|>",
        ] {
            if let Some(&id) = piece_to_id.get(cand)
                && is_special.get(id as usize).copied().unwrap_or(false)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }

        let chat_template_kind =
            detect_chat_template_kind(raw_chat_template.as_deref(), &piece_to_id);

        Ok(Self {
            algo,
            pre,
            use_nfc,
            ignore_merges,
            vocab_size,
            undefined_token_ids,
            token_bytes,
            token_pieces,
            is_special,
            piece_to_id,
            merges,
            scores,
            byte_fallback_ids,
            byte_level_ids,
            added_tokens,
            bos_id,
            eos_ids,
            add_bos_token,
            chat_template_kind,
            raw_chat_template,
        })
    }

    /// Builds a [`UniversalTokenizer`] directly from GGUF embedded tokenizer metadata.
    pub fn from_gguf_data(data: GgufTokenizerData) -> Result<Self, TokenizerError> {
        let vocab_size = data.tokens.len();
        if vocab_size == 0 {
            return Err(TokenizerError::InvalidVocab(
                "GGUF tokenizer has 0 tokens".into(),
            ));
        }

        let is_gpt2 = data.model_kind.eq_ignore_ascii_case("gpt2");
        let algo = if is_gpt2 {
            TokenizerAlgo::ByteLevelBpe
        } else {
            TokenizerAlgo::SentencePieceBpe
        };

        let pre = if is_gpt2 {
            match data.pre_kind.as_deref().unwrap_or("qwen2") {
                "llama3" | "llama-bpe" => PreTokenizerKind::Llama3,
                "gpt-2" | "gpt2" => PreTokenizerKind::Gpt2,
                _ => PreTokenizerKind::Qwen2,
            }
        } else {
            PreTokenizerKind::Metaspace {
                add_prefix_space: data.add_space_prefix,
            }
        };

        let u2b = unicode_to_bytes_map();
        let mut token_bytes = Vec::with_capacity(vocab_size);
        let mut is_special = vec![false; vocab_size];
        let mut undefined_token_ids = Vec::new();
        let mut piece_to_id = HashMap::with_capacity(vocab_size);
        let mut added_tokens = Vec::new();

        for (idx, piece) in data.tokens.iter().enumerate() {
            let ttype = data.token_types.get(idx).copied().unwrap_or(1);
            // GGUF token types: 1=normal, 2=unknown, 3=control(special), 4=user_defined, 5=unused, 6=byte
            if ttype == 5 {
                undefined_token_ids.push(idx);
                token_bytes.push(Vec::new());
                continue;
            }
            let special = ttype == 3;
            is_special[idx] = special;
            let bytes = if special || ttype == 4 {
                piece.as_bytes().to_vec()
            } else {
                decode_piece_to_bytes(piece, algo, &u2b)
            };
            token_bytes.push(bytes);
            piece_to_id.insert(piece.clone(), idx as u32);
            if (special || ttype == 4) && !piece.is_empty() {
                added_tokens.push((piece.clone(), idx as u32));
            }
        }
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merges = HashMap::with_capacity(data.merges.len());
        for (rank, m) in data.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ')
                && let (Some(&la), Some(&rb)) = (piece_to_id.get(a), piece_to_id.get(b))
            {
                let mut merged = String::with_capacity(a.len() + b.len());
                merged.push_str(a);
                merged.push_str(b);
                if let Some(&mid) = piece_to_id.get(&merged) {
                    merges.entry((la, rb)).or_insert((rank as u32, mid));
                }
            }
        }

        let mut scores = data.scores;
        if scores.len() < vocab_size {
            scores.resize(vocab_size, 0.0);
        }

        let (byte_level_ids, byte_fallback_ids) = build_byte_tables(&piece_to_id);
        let mut eos_ids = Vec::new();
        if let Some(e) = data.eos_token_id {
            eos_ids.push(e);
        }
        for cand in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>"] {
            if let Some(&id) = piece_to_id.get(cand)
                && !eos_ids.contains(&id)
            {
                eos_ids.push(id);
            }
        }

        let chat_template_kind =
            detect_chat_template_kind(data.chat_template.as_deref(), &piece_to_id);

        Ok(Self {
            algo,
            pre,
            use_nfc: is_gpt2,
            // GGUF uses its existing pre-token policy, not Hugging Face JSON flags.
            ignore_merges: true,
            vocab_size,
            undefined_token_ids,
            token_bytes,
            token_pieces: data.tokens,
            is_special,
            piece_to_id,
            merges,
            scores,
            byte_fallback_ids,
            byte_level_ids,
            added_tokens,
            bos_id: data.bos_token_id,
            eos_ids,
            add_bos_token: data.add_bos_token,
            chat_template_kind,
            raw_chat_template: data.chat_template,
        })
    }

    /// Sorted undeclared IDs inside the tokenizer ID extent. An explicitly
    /// declared empty/special piece is not a gap.
    #[must_use]
    pub fn undefined_token_ids(&self) -> &[usize] {
        &self.undefined_token_ids
    }

    #[must_use]
    pub const fn algo(&self) -> TokenizerAlgo {
        self.algo
    }

    #[must_use]
    pub const fn pre_tokenizer(&self) -> PreTokenizerKind {
        self.pre
    }

    #[must_use]
    pub const fn chat_template_kind(&self) -> ChatTemplateKind {
        self.chat_template_kind
    }

    #[must_use]
    pub const fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    #[must_use]
    pub fn raw_chat_template(&self) -> Option<&str> {
        self.raw_chat_template.as_deref()
    }

    #[must_use]
    pub fn piece_of(&self, id: u32) -> Option<&str> {
        self.token_pieces.get(id as usize).map(String::as_str)
    }

    #[must_use]
    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    #[must_use]
    pub fn is_special_token(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    #[must_use]
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    /// Encodes `text` into token IDs (matching added/special tokens verbatim, then pre-tokenizing + BPE).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut rest = text;
        let mut is_start = true;
        while !rest.is_empty() {
            if let Some((pos, len, special_id)) = self.find_earliest_added(rest) {
                if pos > 0 {
                    self.encode_normal_segment(&rest[..pos], is_start, &mut out);
                }
                out.push(special_id);
                rest = &rest[pos + len..];
                // After a special token, SentencePiece does not add a second leading space unless followed by text
                is_start = false;
            } else {
                self.encode_normal_segment(rest, is_start, &mut out);
                break;
            }
        }
        out
    }

    fn find_earliest_added(&self, text: &str) -> Option<(usize, usize, u32)> {
        if self.added_tokens.is_empty() {
            return None;
        }
        // Fast scan: check if any added token occurs in `text`, choosing earliest position (tie-break longest)
        let mut best: Option<(usize, usize, u32)> = None;
        for (tok, id) in &self.added_tokens {
            if let Some(pos) = text.find(tok.as_str()) {
                let len = tok.len();
                let replace = match best {
                    None => true,
                    Some((bp, bl, _)) => pos < bp || (pos == bp && len > bl),
                };
                if replace {
                    best = Some((pos, len, *id));
                    if pos == 0 {
                        // Since `added_tokens` is sorted longest-first, first match at pos 0 is maximal
                        return best;
                    }
                }
            }
        }
        best
    }

    fn encode_normal_segment(&self, raw_seg: &str, is_start: bool, out: &mut Vec<u32>) {
        let owned;
        let seg = if self.use_nfc {
            owned = basic_nfc_normalize(raw_seg);
            owned.as_str()
        } else {
            raw_seg
        };

        match self.algo {
            TokenizerAlgo::ByteLevelBpe => {
                let b2u = bytes_to_unicode_table();
                let chunks = split_pretokenizer(seg, self.pre);
                let mut ids_buf: Vec<u32> = Vec::with_capacity(64);
                for chunk in chunks {
                    ids_buf.clear();
                    // A vocab entry is not proof the ranked merges can produce it.
                    if self.ignore_merges {
                        let mut encoded = String::with_capacity(chunk.len());
                        for &b in chunk.as_bytes() {
                            encoded.push(b2u[b as usize]);
                        }
                        if let Some(&whole_id) = self.piece_to_id.get(&encoded) {
                            out.push(whole_id);
                            continue;
                        }
                    }
                    for &b in chunk.as_bytes() {
                        if let Some(id) = self.byte_level_ids[b as usize] {
                            ids_buf.push(id);
                        }
                    }
                    self.apply_rank_bpe_merges(&mut ids_buf);
                    out.extend_from_slice(&ids_buf);
                }
            }
            TokenizerAlgo::SentencePieceBpe => {
                let add_prefix = match self.pre {
                    PreTokenizerKind::Metaspace { add_prefix_space } => {
                        add_prefix_space && is_start
                    }
                    _ => false,
                };
                let mut escaped = String::with_capacity(seg.len() + 8);
                if add_prefix {
                    escaped.push('\u{2581}');
                }
                for ch in seg.chars() {
                    if ch == ' ' {
                        escaped.push('\u{2581}');
                    } else {
                        escaped.push(ch);
                    }
                }
                if !self.merges.is_empty() {
                    let mut ids = self.chars_to_sp_ids(&escaped);
                    self.apply_rank_bpe_merges(&mut ids);
                    out.extend(ids);
                } else {
                    self.encode_sp_score_bpe(&escaped, out);
                }
            }
            TokenizerAlgo::Unigram => {
                let add_prefix = match self.pre {
                    PreTokenizerKind::Metaspace { add_prefix_space } => {
                        add_prefix_space && is_start
                    }
                    _ => false,
                };
                let mut escaped = String::with_capacity(seg.len() + 8);
                if add_prefix {
                    escaped.push('\u{2581}');
                }
                for ch in seg.chars() {
                    if ch == ' ' {
                        escaped.push('\u{2581}');
                    } else {
                        escaped.push(ch);
                    }
                }
                self.encode_unigram_viterbi(&escaped, out);
            }
        }
    }

    fn chars_to_sp_ids(&self, s: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(s.len());
        let mut tmp = [0u8; 4];
        for ch in s.chars() {
            let cs = ch.encode_utf8(&mut tmp);
            if let Some(&id) = self.piece_to_id.get(cs) {
                ids.push(id);
            } else {
                for &b in cs.as_bytes() {
                    if let Some(bid) = self.byte_fallback_ids[b as usize] {
                        ids.push(bid);
                    }
                }
            }
        }
        ids
    }

    fn apply_rank_bpe_merges(&self, ids: &mut Vec<u32>) {
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_merged = 0u32;
            let mut best_pos = usize::MAX;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_merged = merged;
                    best_pos = i;
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_merged;
            ids.remove(best_pos + 1);
        }
    }

    /// SentencePiece score-ordered BPE merge (used by TinyLlama / Llama-2 GGUF where merges are driven by `scores`).
    fn encode_sp_score_bpe(&self, escaped: &str, out: &mut Vec<u32>) {
        // Start with UTF-8 character spans in `escaped`
        let mut spans: Vec<(usize, usize)> = escaped
            .char_indices()
            .map(|(i, c)| (i, i + c.len_utf8()))
            .collect();
        while spans.len() >= 2 {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = usize::MAX;
            for i in 0..spans.len() - 1 {
                let merged_str = &escaped[spans[i].0..spans[i + 1].1];
                if let Some(&id) = self.piece_to_id.get(merged_str) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            spans[best_idx].1 = spans[best_idx + 1].1;
            spans.remove(best_idx + 1);
        }
        for (a, b) in spans {
            let piece = &escaped[a..b];
            if let Some(&id) = self.piece_to_id.get(piece) {
                out.push(id);
            } else {
                for &byte in piece.as_bytes() {
                    if let Some(bid) = self.byte_fallback_ids[byte as usize] {
                        out.push(bid);
                    }
                }
            }
        }
    }

    /// Unigram Viterbi dynamic programming segmentation.
    fn encode_unigram_viterbi(&self, escaped: &str, out: &mut Vec<u32>) {
        let n = escaped.len();
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut prev_pos = vec![0usize; n + 1];
        let mut chosen_id = vec![None::<u32>; n + 1];
        best_score[0] = 0.0;

        for start in 0..n {
            if !escaped.is_char_boundary(start) || !best_score[start].is_finite() {
                continue;
            }
            let max_end = (start + 64).min(n);
            let mut found_any = false;
            for end in (start + 1)..=max_end {
                if !escaped.is_char_boundary(end) {
                    continue;
                }
                if let Some(&id) = self.piece_to_id.get(&escaped[start..end]) {
                    let cand = best_score[start] + self.scores[id as usize];
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        prev_pos[end] = start;
                        chosen_id[end] = Some(id);
                    }
                    found_any = true;
                }
            }
            if !found_any {
                let ch_len = escaped[start..].chars().next().map_or(1, char::len_utf8);
                let end = start + ch_len;
                let cand = best_score[start] - 100.0;
                if cand > best_score[end] {
                    best_score[end] = cand;
                    prev_pos[end] = start;
                    chosen_id[end] = None;
                }
            }
        }

        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let p = prev_pos[cur];
            if let Some(id) = chosen_id[cur] {
                rev.push(id);
            } else {
                for &b in escaped.as_bytes()[p..cur].iter().rev() {
                    if let Some(bid) = self.byte_fallback_ids[b as usize] {
                        rev.push(bid);
                    }
                }
            }
            cur = p;
        }
        rev.reverse();
        out.extend(rev);
    }
}

impl TokenizerProvider for UniversalTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        Self::encode(self, text)
    }

    fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(self.decode_token_bytes(id, skip_special));
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        if matches!(
            self.pre,
            PreTokenizerKind::Metaspace {
                add_prefix_space: true
            }
        ) && let Some(stripped) = s.strip_prefix(' ')
        {
            return stripped.to_string();
        }
        s
    }

    fn decode_token_bytes(&self, token_id: u32, skip_special: bool) -> &[u8] {
        let idx = token_id as usize;
        if idx >= self.token_bytes.len() {
            return &[];
        }
        if skip_special && self.is_special[idx] {
            return &[];
        }
        &self.token_bytes[idx]
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

// =========================================================================
// Byte-to-Unicode & Pre-Tokenizer Helpers
// =========================================================================

/// Standard GPT-2 / Qwen2 / Llama-3 injective mapping from 256 byte values to printable Unicode chars.
#[must_use]
pub fn bytes_to_unicode_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    is_direct[33..=126].fill(true);
    is_direct[161..=172].fill(true);
    is_direct[174..=255].fill(true);
    let mut extra = 256u32;
    for b in 0usize..256 {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap_or('?');
        } else {
            table[b] = char::from_u32(extra).unwrap_or('?');
            extra += 1;
        }
    }
    table
}

fn unicode_to_bytes_map() -> HashMap<char, u8> {
    let t = bytes_to_unicode_table();
    let mut map = HashMap::with_capacity(256);
    for (b, ch) in t.into_iter().enumerate() {
        map.insert(ch, b as u8);
    }
    map
}

fn decode_piece_to_bytes(piece: &str, algo: TokenizerAlgo, u2b: &HashMap<char, u8>) -> Vec<u8> {
    match algo {
        TokenizerAlgo::ByteLevelBpe => {
            let mut out = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if let Some(&b) = u2b.get(&ch) {
                    out.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            out
        }
        TokenizerAlgo::SentencePieceBpe | TokenizerAlgo::Unigram => {
            if let Some(b) = parse_hex_byte_token(piece) {
                return vec![b];
            }
            let mut out = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    out.push(b' ');
                } else {
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            out
        }
    }
}

fn parse_hex_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn build_byte_tables(
    piece_to_id: &HashMap<String, u32>,
) -> ([Option<u32>; 256], [Option<u32>; 256]) {
    let b2u = bytes_to_unicode_table();
    let mut byte_level = [None; 256];
    let mut byte_fallback = [None; 256];
    let mut tmp = [0u8; 4];
    for b in 0usize..256 {
        let s = b2u[b].encode_utf8(&mut tmp);
        byte_level[b] = piece_to_id.get(s).copied();
        let hex = format!("<0x{b:02X}>");
        byte_fallback[b] = piece_to_id.get(&hex).copied();
    }
    (byte_level, byte_fallback)
}

fn extract_token_content(val: Option<&JsonValue>) -> Option<&str> {
    let v = val?;
    v.as_str()
        .or_else(|| v.get("content").and_then(JsonValue::as_str))
}

fn detect_hf_algo_and_pre(root: &JsonValue, model_type: &str) -> (TokenizerAlgo, PreTokenizerKind) {
    if model_type.eq_ignore_ascii_case("Unigram") {
        return (
            TokenizerAlgo::Unigram,
            PreTokenizerKind::Metaspace {
                add_prefix_space: true,
            },
        );
    }

    let mut is_byte_level = root
        .get("decoder")
        .and_then(|d| d.get("type"))
        .and_then(JsonValue::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("ByteLevel"));

    let mut split_regex: Option<&str> = None;
    let mut metaspace_prefix: Option<bool> = None;

    if let Some(pt) = root.get("pre_tokenizer") {
        inspect_pre_tokenizer(
            pt,
            &mut is_byte_level,
            &mut split_regex,
            &mut metaspace_prefix,
        );
    }

    if is_byte_level {
        let pre = match split_regex {
            Some(re) if re.contains("\\p{N}{1,3}") => PreTokenizerKind::Llama3,
            Some(re) if re.contains("[^\\r\\n\\p{L}\\p{N}]?") => PreTokenizerKind::Qwen2,
            Some(_) => PreTokenizerKind::Gpt2,
            None => PreTokenizerKind::Qwen2,
        };
        (TokenizerAlgo::ByteLevelBpe, pre)
    } else if let Some(add_prefix) = metaspace_prefix {
        (
            TokenizerAlgo::SentencePieceBpe,
            PreTokenizerKind::Metaspace {
                add_prefix_space: add_prefix,
            },
        )
    } else {
        (
            TokenizerAlgo::SentencePieceBpe,
            PreTokenizerKind::Metaspace {
                add_prefix_space: true,
            },
        )
    }
}

fn inspect_pre_tokenizer<'a>(
    pt: &'a JsonValue,
    is_byte_level: &mut bool,
    split_regex: &mut Option<&'a str>,
    metaspace_prefix: &mut Option<bool>,
) {
    let ty = pt.get("type").and_then(JsonValue::as_str).unwrap_or("");
    match ty {
        "Sequence" => {
            if let Some(arr) = pt.get("pretokenizers").and_then(JsonValue::as_array) {
                for sub in arr {
                    inspect_pre_tokenizer(sub, is_byte_level, split_regex, metaspace_prefix);
                }
            }
        }
        "ByteLevel" => {
            *is_byte_level = true;
            if pt.get("use_regex").and_then(JsonValue::as_bool) == Some(true)
                && split_regex.is_none()
            {
                *split_regex = Some("gpt2");
            }
        }
        "Split" => {
            if let Some(re) = pt
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(JsonValue::as_str)
            {
                *split_regex = Some(re);
            }
        }
        "Metaspace" => {
            let add_p = pt
                .get("add_prefix_space")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            *metaspace_prefix = Some(add_p);
        }
        _ => {}
    }
}

fn detect_chat_template_kind(
    raw_tpl: Option<&str>,
    piece_to_id: &HashMap<String, u32>,
) -> ChatTemplateKind {
    if let Some(tpl) = raw_tpl {
        if tpl.contains("<|im_start|>") {
            return ChatTemplateKind::ChatMl;
        }
        if tpl.contains("<|start_header_id|>") {
            return ChatTemplateKind::Llama3;
        }
        if tpl.contains("<|user|>") && tpl.contains("</s>") {
            return ChatTemplateKind::Zephyr;
        }
        if tpl.contains("[INST]") {
            return ChatTemplateKind::Llama2;
        }
    }
    if piece_to_id.contains_key("<|im_start|>") {
        ChatTemplateKind::ChatMl
    } else if piece_to_id.contains_key("<|start_header_id|>") {
        ChatTemplateKind::Llama3
    } else if piece_to_id.contains_key("</s>") {
        ChatTemplateKind::Zephyr
    } else {
        ChatTemplateKind::Raw
    }
}

/// Pure-Rust exact implementation of Qwen2 / Llama-3 / GPT-2 regex pre-tokenizers.
#[must_use]
pub fn split_pretokenizer(text: &str, kind: PreTokenizerKind) -> Vec<&str> {
    match kind {
        PreTokenizerKind::Qwen2 => split_cl100k_family(text, 1),
        PreTokenizerKind::Llama3 => split_cl100k_family(text, 3),
        PreTokenizerKind::Gpt2 => split_gpt2(text),
        PreTokenizerKind::Metaspace { .. } | PreTokenizerKind::None => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![text]
            }
        }
    }
}

#[inline]
fn is_unicode_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_unicode_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Exact deterministic state machine matching:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max_digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_cl100k_family(text: &str, max_digits: usize) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |idx: usize| -> usize { if idx < n { chars[idx].0 } else { text.len() } };

    let mut out = Vec::with_capacity(n / 3 + 4);
    let mut i = 0usize;
    while i < n {
        let start = i;
        let c0 = chars[i].1;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(&text[byte_at(start)..byte_at(i + 2)]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')
                {
                    out.push(&text[byte_at(start)..byte_at(i + 3)]);
                    i += 3;
                    continue;
                }
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if is_unicode_letter(c0) {
            i += 1;
            while i < n && is_unicode_letter(chars[i].1) {
                i += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }
        if !is_crlf(c0) && !is_unicode_number(c0) && i + 1 < n && is_unicode_letter(chars[i + 1].1)
        {
            i += 2;
            while i < n && is_unicode_letter(chars[i].1) {
                i += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // Branch 3: \p{N}{1,max_digits}
        if is_unicode_number(c0) {
            let mut cnt = 1usize;
            i += 1;
            while i < n && cnt < max_digits && is_unicode_number(chars[i].1) {
                i += 1;
                cnt += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let is_punct =
            |c: char| !c.is_whitespace() && !is_unicode_letter(c) && !is_unicode_number(c);
        if is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            if c0 == ' ' {
                i += 1;
            }
            while i < n && is_punct(chars[i].1) {
                i += 1;
            }
            while i < n && is_crlf(chars[i].1) {
                i += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if c0.is_whitespace() {
            let mut ws_end = i;
            let mut last_nl: Option<usize> = None;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                if is_crlf(chars[ws_end].1) {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            // Branch 5: \s*[\r\n]+ matches up to and including last \r/\n in this whitespace run
            if let Some(nl_idx) = last_nl {
                i = nl_idx + 1;
                out.push(&text[byte_at(start)..byte_at(i)]);
                continue;
            }
            // Branch 6: \s+(?!\S) — if followed by non-whitespace and run len >= 2, take len - 1
            if ws_end < n && ws_end - start >= 2 {
                i = ws_end - 1;
                out.push(&text[byte_at(start)..byte_at(i)]);
                continue;
            }
            // Otherwise at EOF (Branch 6 takes all) or single space before \S (Branch 7 takes 1)
            i = ws_end;
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // Fallback safety progress
        i += 1;
        out.push(&text[byte_at(start)..byte_at(i)]);
    }
    out
}

/// Classic GPT-2 pre-tokenizer regex: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn split_gpt2(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |idx: usize| if idx < n { chars[idx].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = i;
        let c0 = chars[i].1;
        if c0 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1;
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(&text[byte_at(start)..byte_at(i + 2)]);
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1;
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')
                {
                    out.push(&text[byte_at(start)..byte_at(i + 3)]);
                    i += 3;
                    continue;
                }
            }
        }
        if is_unicode_letter(c0) || (c0 == ' ' && i + 1 < n && is_unicode_letter(chars[i + 1].1)) {
            if c0 == ' ' {
                i += 1;
            }
            while i < n && is_unicode_letter(chars[i].1) {
                i += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }
        if is_unicode_number(c0) || (c0 == ' ' && i + 1 < n && is_unicode_number(chars[i + 1].1)) {
            if c0 == ' ' {
                i += 1;
            }
            while i < n && is_unicode_number(chars[i].1) {
                i += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }
        let is_punct =
            |c: char| !c.is_whitespace() && !is_unicode_letter(c) && !is_unicode_number(c);
        if is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            if c0 == ' ' {
                i += 1;
            }
            while i < n && is_punct(chars[i].1) {
                i += 1;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }
        if c0.is_whitespace() {
            let mut ws_end = i;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                ws_end += 1;
            }
            if ws_end < n && ws_end - start >= 2 {
                i = ws_end - 1;
            } else {
                i = ws_end;
            }
            out.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }
        i += 1;
        out.push(&text[byte_at(start)..byte_at(i)]);
    }
    out
}

/// Lightweight NFC composition for common Cyrillic & Latin combining marks (covers decomposed Russian й/ё and European accents).
fn basic_nfc_normalize(s: &str) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(&next) = chars.peek() {
            let composed = match (c, next) {
                // Cyrillic NFC pairs
                ('и', '\u{0306}') => Some('й'),
                ('И', '\u{0306}') => Some('Й'),
                ('е', '\u{0308}') => Some('ё'),
                ('Е', '\u{0308}') => Some('Ё'),
                // Common Latin NFC pairs (German/French/Spanish)
                ('a', '\u{0308}') => Some('ä'),
                ('A', '\u{0308}') => Some('Ä'),
                ('o', '\u{0308}') => Some('ö'),
                ('O', '\u{0308}') => Some('Ö'),
                ('u', '\u{0308}') => Some('ü'),
                ('U', '\u{0308}') => Some('Ü'),
                ('e', '\u{0301}') => Some('é'),
                ('E', '\u{0301}') => Some('É'),
                ('e', '\u{0300}') => Some('è'),
                ('a', '\u{0301}') => Some('á'),
                ('a', '\u{0300}') => Some('à'),
                ('n', '\u{0303}') => Some('ñ'),
                ('c', '\u{0327}') => Some('ç'),
                _ => None,
            };
            if let Some(comp) = composed {
                chars.next();
                out.push(comp);
                continue;
            }
        }
        out.push(c);
    }
    out
}
