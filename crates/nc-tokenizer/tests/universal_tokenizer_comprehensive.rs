//! Comprehensive tests for `UniversalTokenizer` (HF ByteLevel BPE, SentencePiece BPE,
//! Unigram Viterbi, NFC normalization, special/added tokens, and universal chat templates).

use nc_core::{ChatTemplateKind, TokenizerProvider};
use nc_tokenizer::{
    GgufTokenizerData, PreTokenizerKind, StreamingDetokenizer, Tokenizer, UniversalTokenizer,
    format_universal_chat_text, split_pretokenizer,
};

#[test]
fn qwen2_llama3_gpt2_pretokenizer_rules() {
    let q2 = split_pretokenizer("Hello, I'm 2026!", PreTokenizerKind::Qwen2);
    assert_eq!(
        q2,
        vec!["Hello", ",", " I", "'m", " ", "2", "0", "2", "6", "!"]
    );

    let l3 = split_pretokenizer("Hello, I'm 2026!", PreTokenizerKind::Llama3);
    assert_eq!(l3, vec!["Hello", ",", " I", "'m", " ", "202", "6", "!"]);

    let gpt2 = split_pretokenizer("Hello, world! 42", PreTokenizerKind::Gpt2);
    assert_eq!(gpt2, vec!["Hello", ",", " world", "!", " 42"]);
}

#[test]
fn hf_byte_level_bpe_roundtrip_and_special_tokens() {
    // Build minimal byte-level HF tokenizer.json with all 256 byte pieces + merges + special tokens
    let b2u = nc_tokenizer::bytes_to_unicode_table();
    let mut vocab_entries = Vec::new();
    for (b, &ch) in b2u.iter().enumerate() {
        let escaped = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        };
        vocab_entries.push(format!("\"{escaped}\":{b}"));
    }
    vocab_entries.push("\"he\":256".to_string());
    vocab_entries.push("\"ll\":257".to_string());
    vocab_entries.push("\"hello\":258".to_string());
    vocab_entries.push("\"hell\":259".to_string());

    let json = format!(
        r#"{{
            "normalizer": {{"type": "NFC"}},
            "pre_tokenizer": {{
                "type": "Sequence",
                "pretokenizers": [
                    {{"type": "Split", "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}}},
                    {{"type": "ByteLevel", "add_prefix_space": false}}
                ]
            }},
            "added_tokens": [
                {{"id": 260, "content": "<|im_start|>", "special": true}},
                {{"id": 261, "content": "<|im_end|>", "special": true}}
            ],
            "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": ["h e", "l l", "he ll", "hell o"]
            }}
        }}"#,
        vocab_entries.join(",")
    );
    let cfg = r#"{"bos_token": null, "eos_token": "<|im_end|>"}"#;
    let tok = UniversalTokenizer::from_hf_json_str(&json, Some(cfg)).unwrap();
    assert_eq!(tok.bos_token_id(), None);
    assert_eq!(tok.eos_token_ids(), &[261]);
    assert_eq!(tok.chat_template_kind(), ChatTemplateKind::ChatMl);

    let ids = tok.encode("<|im_start|>hello Привет 🦀<|im_end|>");
    assert_eq!(ids[0], 260);
    assert_eq!(ids[1], 258); // merged "hello"
    assert_eq!(*ids.last().unwrap(), 261);
    assert_eq!(
        tok.decode(&ids, false),
        "<|im_start|>hello Привет 🦀<|im_end|>"
    );
    assert_eq!(tok.decode(&ids, true), "hello Привет 🦀");

    // NFC normalization test: e + combining acute == é
    let nfd = tok.encode("e\u{0301}");
    let nfc = tok.encode("\u{00E9}");
    assert_eq!(nfd, nfc);
}

#[test]
fn gguf_sentencepiece_score_bpe_byte_fallback_and_streaming() {
    let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let mut scores = vec![0.0f32, 0.0, 0.0];
    let mut types = vec![2i32, 3, 3];
    // Add <0x00>..<0xFF> byte fallback tokens
    for b in 0u8..=255 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(-10.0);
        types.push(6);
    }
    // Add basic characters + merged words
    for (p, sc) in [
        ("\u{2581}", -5.0),
        ("h", -5.0),
        ("i", -5.0),
        ("!", -5.0),
        ("\u{2581}h", -2.0),
        ("\u{2581}hi", -1.0),
    ] {
        tokens.push(p.to_string());
        scores.push(sc);
        types.push(1);
    }

    let data = GgufTokenizerData {
        model_kind: "llama".to_string(),
        pre_kind: None,
        tokens,
        scores,
        token_types: types,
        merges: Vec::new(),
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        add_bos_token: true,
        add_space_prefix: true,
        chat_template: Some("<|user|>\n{{ msg }}</s>".to_string()),
    };
    let tok = Tokenizer::from_gguf(data).unwrap();
    assert_eq!(tok.chat_template_kind(), ChatTemplateKind::Zephyr);
    assert_eq!(tok.bos_token_id(), Some(1));
    assert_eq!(tok.eos_token_ids(), &[2]);

    let ids = tok.encode("hi! 🦀");
    assert_eq!(tok.decode(&ids, false), "hi! 🦀");

    // Verify streaming detokenizer never produces U+FFFD on split 4-byte emoji
    let mut det = StreamingDetokenizer::new(true);
    let mut streamed = String::new();
    for &id in &ids {
        let piece = det.push_token(&tok, id);
        assert!(!piece.contains('\u{FFFD}'));
        streamed.push_str(&piece);
    }
    streamed.push_str(&det.flush());
    assert_eq!(streamed.strip_prefix(' ').unwrap_or(&streamed), "hi! 🦀");
}

#[test]
fn unigram_viterbi_picks_highest_score_segmentation() {
    let json = r#"{
        "pre_tokenizer": {"type": "Metaspace", "add_prefix_space": true},
        "model": {
            "type": "Unigram",
            "vocab": [
                ["<unk>", 0.0],
                ["▁", -5.0],
                ["a", -3.0],
                ["b", -3.0],
                ["▁ab", -1.0],
                ["ab", -4.0]
            ]
        }
    }"#;
    let tok = UniversalTokenizer::from_hf_json_str(json, None).unwrap();
    let ids = tok.encode("ab");
    assert_eq!(ids, vec![4]); // single "▁ab" beats "▁" + "a" + "b"
    assert_eq!(tok.decode(&ids, false), "ab");
}

#[test]
fn universal_chat_templates_format_all_families() {
    let turns = vec![("Hi".to_string(), "Hello!".to_string())];
    let chatml = format_universal_chat_text(ChatTemplateKind::ChatMl, Some("Sys"), &turns, "Q?");
    assert!(chatml.contains("<|im_start|>system\nSys<|im_end|>"));
    assert!(chatml.ends_with("<|im_start|>assistant\n"));

    let zephyr = format_universal_chat_text(ChatTemplateKind::Zephyr, Some("Sys"), &turns, "Q?");
    assert!(zephyr.contains("<|system|>\nSys</s>"));
    assert!(zephyr.ends_with("<|assistant|>\n"));

    let llama3 = format_universal_chat_text(ChatTemplateKind::Llama3, Some("Sys"), &turns, "Q?");
    assert!(llama3.contains("<|start_header_id|>system<|end_header_id|>"));
    assert!(llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

    let llama2 = format_universal_chat_text(ChatTemplateKind::Llama2, Some("Sys"), &turns, "Q?");
    assert!(llama2.contains("[INST]"));
}
