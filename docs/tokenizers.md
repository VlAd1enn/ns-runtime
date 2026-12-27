# Universal Rust-Native Tokenizer (`docs/tokenizers.md`)

`crates/ns-tokenizer` provides a pure-Rust, zero-dependency tokenization engine supporting both legacy RustAI `R5TK` binaries and modern HuggingFace / GGUF tokenizers.

## Supported Algorithms & Features
- **RustAI `R5TK` Byte-Level BPE** (`crates/ns-tokenizer/src/bpe.rs`)
- **HuggingFace `tokenizer.json` & GGUF Embedded Tokenizers** (`crates/ns-tokenizer/src/hf.rs`):
  - **GPT-2 / Qwen Byte-Level BPE** (exact GPT-2 byte-to-unicode bijection + Qwen2/GPT-4 regex-equivalent Unicode category pre-tokenizer: contractions, letters, single digits, punctuation, newline-aware whitespace)
  - **SentencePiece BPE** (`▁` Metaspace pre-tokenizer with prefix space handling + `<0xXX>` byte fallback, verified on `TinyLlama-1.1B`)
  - **Unigram / Viterbi** scoring support
  - **Special & Added Tokens** (longest-match splitting before pre-tokenization; distinguishes real special tokens from plain vocabulary strings like HTML `"<s>"`)
  - **Unicode NFC Normalization** & full UTF-8 safety for Russian, English, Chinese, German, Emoji, code, tabs, and CRLF newlines
- **Streaming UTF-8 Detokenizer (`StreamingDetokenizer`):** Buffers incomplete multi-byte UTF-8 sequences across token boundaries so Cyrillic, CJK, and 4-byte emoji NEVER corrupt into replacement characters (``) during streaming.
- **Chat Templates:** `RustAi`, `ChatML` (`<|im_start|>...<|im_end|>`), `Llama2Inst`, `Llama3`, `Zephyr`, and `Raw`.

## Verified Differential Parity
- **`Qwen2.5-0.5B-Instruct` (`tokenizer.json` AND GGUF embedded):** Tested across **1,050 diverse multilingual/code/emoji/whitespace/edge-case strings (29,845 total tokens)** against official HuggingFace `tokenizers 1.0.0` (`scripts/diff_test_hf_tokenizer.py`, `reports/hf_tokenizer_parity_qwen25.json`) → **1,050 / 1,050 (100.00%) exact token-ID match!**
- **`TinyLlama-1.1B-Chat` (GGUF SentencePiece):** `10/10` multilingual round-trip & streaming detokenizer parity PASS (`nsr tokenizer-test`).

## CLI Commands
```powershell
nsr tokenize       <model_or_tokenizer> --text "Привет, Rust 🦀!"
nsr detokenize     <model_or_tokenizer> --ids 151644,8948,198
nsr tokenizer-info <model_or_tokenizer> [--json]
nsr tokenizer-test <model_or_tokenizer> [--json]
```
