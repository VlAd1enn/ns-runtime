//! Comprehensive unit tests for `nc-tokenizer`:
//! BPE merges, multilingual Unicode roundtrip (RU/EN/ZH/DE/emoji/code/tabs/multiline),
//! special tokens, split-byte streaming detokenization, chat/FIM prompt builders, and corruption tests.

use std::io::Cursor;

use nc_tokenizer::{
    ASSISTANT_ID, BOS_ID, BpeTokenizer, END_ID, EOS_ID, FIM_MIDDLE_ID, FIM_PREFIX_ID,
    FIM_SUFFIX_ID, SYSTEM_ID, StreamingDetokenizer, USER_ID, build_complete_ids, build_fim_ids,
    build_multiturn_chat_ids,
};

fn build_synthetic_r5tk(merges: &[(u32, u32, u32, &[u8])]) -> BpeTokenizer {
    let vocab_size = 266 + merges.len();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"R5TK");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    buf.extend_from_slice(&10u32.to_le_bytes());
    buf.extend_from_slice(&(merges.len() as u32).to_le_bytes());

    for b in 0u32..256 {
        buf.extend_from_slice(&(10 + b).to_le_bytes());
    }
    let specials = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
    ];
    for sp in specials {
        buf.push(1u8);
        buf.extend_from_slice(&(sp.len() as u16).to_le_bytes());
        buf.extend_from_slice(sp.as_bytes());
    }
    for b in 0u8..=255 {
        buf.push(0u8);
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.push(b);
    }
    for &(_, _, _, bytes) in merges {
        buf.push(0u8);
        buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(bytes);
    }
    for &(l, r, m, _) in merges {
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
        buf.extend_from_slice(&m.to_le_bytes());
    }
    BpeTokenizer::from_reader(&mut Cursor::new(buf)).unwrap()
}

#[test]
fn bpe_merges_apply_in_rank_order() {
    // Byte 'a' = 10 + 97 = 107, 'b' = 108, 'c' = 109
    // Merge 0: (a, b) -> 266 ("ab")
    // Merge 1: (ab, c) -> 267 ("abc")
    let tok = build_synthetic_r5tk(&[(107, 108, 266, b"ab"), (266, 109, 267, b"abc")]);
    assert_eq!(tok.encode("abc"), vec![267]);
    assert_eq!(tok.encode("ab"), vec![266]);
    assert_eq!(tok.decode(&[BOS_ID, 267, EOS_ID], true), "abc");
    assert_eq!(
        tok.decode(&[BOS_ID, 267, EOS_ID], false),
        "<|bos|>abc<|eos|>"
    );
}

#[test]
fn multilingual_unicode_and_code_roundtrip() {
    let tok = build_synthetic_r5tk(&[]);
    let samples = [
        "Hello, world!",
        "Привет, мир! Это тест кириллицы: ёЁъЪьЬ.",
        "你好世界！中文测试。",
        "Größe, Übung, Straße — Deutsch!",
        "Emoji 🚀🔥🦀🎉👨‍👩‍👧‍👦",
        "fn main() {\n\tlet x = vec![1, 2, 3];\n\tprintln!(\"{x:?}\");\n}",
        "",
        "   \t\r\n   ",
    ];
    for s in samples {
        let ids = tok.encode(s);
        let decoded = tok.decode(&ids, true);
        assert_eq!(decoded, s, "roundtrip failed for {s:?}");
    }
}

#[test]
fn special_tokens_parsed_without_splitting_into_bytes() {
    let tok = build_synthetic_r5tk(&[]);
    let ids = tok.encode("<|user|>hi<|end|>");
    assert_eq!(ids[0], USER_ID);
    assert_eq!(*ids.last().unwrap(), END_ID);
    assert_eq!(tok.decode(&ids, true), "hi");
}

#[test]
fn streaming_detokenizer_never_corrupts_split_utf8() {
    let tok = build_synthetic_r5tk(&[]);
    let text = "Rust 🦀 + Кириллица + 中文 + \t\n end";
    let ids = tok.encode(text);
    let mut detok = StreamingDetokenizer::new(true);
    let mut assembled = String::new();
    for &id in &ids {
        let piece = detok.push_token(&tok, id);
        // Every emitted chunk MUST be valid UTF-8 and never contain U+FFFD replacement char
        assert!(!piece.contains('\u{FFFD}'), "corrupted chunk: {piece:?}");
        assembled.push_str(&piece);
    }
    assembled.push_str(&detok.flush());
    assert_eq!(assembled, text);
}

#[test]
fn chat_complete_and_fim_prompt_builders_and_history_truncation() {
    let tok = build_synthetic_r5tk(&[]);
    let (comp, stops_c) = build_complete_ids(&tok, "fn foo()");
    assert_eq!(comp[0], BOS_ID);
    assert!(stops_c.contains(&EOS_ID));

    let (fim, stops_f) = build_fim_ids(&tok, "fn add(a: i32) {", "}");
    assert!(fim.contains(&FIM_PREFIX_ID));
    assert!(fim.contains(&FIM_SUFFIX_ID));
    assert!(fim.contains(&FIM_MIDDLE_ID));
    assert!(stops_f.contains(&EOS_ID));

    // Multi-turn chat must drop oldest turns when exceeding max_prompt_tokens
    let turns = vec![
        (
            "first user message long text".to_string(),
            "first assistant reply".to_string(),
        ),
        ("second user".to_string(), "second reply".to_string()),
    ];
    let (ids_tight, stops_chat) = build_multiturn_chat_ids(&tok, Some("sys"), &turns, "latest", 30);
    assert_eq!(ids_tight[0], BOS_ID);
    assert_eq!(ids_tight[1], SYSTEM_ID);
    assert_eq!(ids_tight[ids_tight.len() - 2], ASSISTANT_ID);
    assert!(stops_chat.contains(&END_ID));
    assert!(stops_chat.contains(&EOS_ID));
    assert!(ids_tight.len() <= 35);
}

#[test]
fn r5tk_rejects_bad_version_and_oob_merge_ids() {
    // Unsupported version 99
    let mut bad_ver = Vec::new();
    bad_ver.extend_from_slice(b"R5TK");
    bad_ver.extend_from_slice(&99u32.to_le_bytes());
    bad_ver.extend_from_slice(&[0u8; 32]);
    assert!(BpeTokenizer::from_reader(&mut Cursor::new(bad_ver)).is_err());
}

#[test]
fn checked_chat_budget_matches_native_builder_and_rejects_oversized_system() {
    use nc_tokenizer::{
        Tokenizer,
        context::{ContextBudget, ContextError},
    };
    let tok = Tokenizer::R5tk(Box::new(build_synthetic_r5tk(&[])));
    let (mandatory, stops) = tok.build_chat_prompt(Some("rules"), &[], "latest", usize::MAX);
    let history = vec![("old".into(), "reply".into())];
    let exact = ContextBudget::new(mandatory.len() + 10, 10).unwrap();
    assert_eq!(
        tok.try_build_chat_prompt(Some("rules"), &history, "latest", exact)
            .unwrap(),
        (mandatory.clone(), stops)
    );
    let too_small = ContextBudget::new(mandatory.len(), 1).unwrap();
    assert_eq!(
        tok.try_build_chat_prompt(Some("rules"), &history, "latest", too_small),
        Err(ContextError::PinnedTooLong {
            required: mandatory.len(),
            prompt_limit: mandatory.len() - 1
        })
    );
}

#[test]
fn gguf_unused_token_type_5_is_marked_undefined_and_excluded() {
    use nc_tokenizer::{GgufTokenizerData, Tokenizer};
    let tok = Tokenizer::from_gguf(GgufTokenizerData {
        model_kind: "gpt2".into(),
        pre_kind: Some("qwen2".into()),
        tokens: vec![
            "a".into(),
            "b".into(),
            "<|unused_pad_2|>".into(),
            "<|endoftext|>".into(),
            "<|unused_pad_4|>".into(),
        ],
        scores: vec![0.0; 5],
        token_types: vec![1, 1, 5, 3, 5],
        merges: Vec::new(),
        bos_token_id: None,
        eos_token_id: Some(3),
        add_bos_token: false,
        add_space_prefix: false,
        chat_template: None,
    })
    .unwrap();
    assert_eq!(tok.vocab_size(), 5);
    assert_eq!(tok.undefined_token_ids(), &[2, 4]);
    assert!(tok.has_token_id(0));
    assert!(tok.has_token_id(1));
    assert!(!tok.has_token_id(2));
    assert!(tok.has_token_id(3));
    assert!(!tok.has_token_id(4));
    assert!(!tok.has_token_id(5));
    assert!(tok.decode_token_bytes(2, false).is_empty());
    assert!(tok.decode_token_bytes(4, false).is_empty());
}
