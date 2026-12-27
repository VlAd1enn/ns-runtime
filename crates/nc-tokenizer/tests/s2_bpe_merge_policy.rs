//! HF ByteLevel BPE must honor merge rank even when a whole word is in the vocabulary.
use nc_tokenizer::UniversalTokenizer;

fn tokenizer(flag: &str) -> Result<UniversalTokenizer, nc_core::TokenizerError> {
    let json = format!(
        r#"{{"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false}},
            "model":{{"type":"BPE", {flag}
                "vocab":{{"a":0,"b":1,"c":2,"ab":3,"bc":4,"abc":5}},
                "merges":["b c","a b","ab c"]}}}}"#
    );
    UniversalTokenizer::from_hf_json_str(&json, None)
}

#[test]
fn ranked_pairs_win_unless_hf_explicitly_ignores_merges() {
    // b+c precedes a+b. Since a+bc does not exist, the legal result is [a, bc],
    // even though abc appears in the vocabulary and ab+c exists.
    for flag in ["", r#""ignore_merges":false,"#] {
        let t = tokenizer(flag).unwrap();
        assert_eq!(t.encode("abc"), [0, 4]);
        assert_eq!(t.encode("ab"), [3]);
    }
    let explicit = tokenizer(r#""ignore_merges":true,"#).unwrap();
    assert_eq!(explicit.encode("abc"), [5]);
    // No whole-word entry: still apply ranked pairs when ignore_merges is enabled.
    assert_eq!(explicit.encode("abcc"), [0, 4, 2]);
}

#[test]
fn invalid_hf_byte_bpe_merge_policy_is_not_silently_accepted() {
    assert!(tokenizer(r#""ignore_merges":"false","#).is_err());
}
