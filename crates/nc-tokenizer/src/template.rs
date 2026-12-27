//! Chat prompt formatting, RU/EN auto-routing, FIM, and raw completion prompt builders
//! matching `RustAI-100M v3.2` templates identically.

use crate::bpe::{
    ASSISTANT_ID, BOS_ID, BpeTokenizer, END_ID, EOS_ID, FIM_MIDDLE_ID, FIM_PREFIX_ID,
    FIM_SUFFIX_ID, SYSTEM_ID, USER_ID,
};

/// Default Russian neutral system prompt (matching `RustAI-100M v3.2` `chat_template.json`).
pub const DEFAULT_SYSTEM_RU: &str = "Ты — RustAI, полезный русскоязычный ассистент. Отвечай кратко, понятно и по делу. Пиши программный код только тогда, когда пользователь об этом просит.";

/// Default English neutral system prompt (matching `RustAI-100M v3.2` `chat_template.json`).
pub const DEFAULT_SYSTEM_EN: &str = "You are RustAI, a helpful assistant. Answer concisely and clearly. Write source code only when the user asks for it.";

/// Prompt formatting mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptMode {
    #[default]
    Chat,
    Complete,
    Fim,
}

/// Role in a multi-turn conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

/// Single conversation message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

fn has_cyrillic(s: &str) -> bool {
    s.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

/// Selects default RU/EN system prompt using v3.2 most-recent-turn language routing.
#[must_use]
pub fn select_default_system<'a>(turns: &[(String, String)], current_user: &str) -> &'a str {
    let is_ru = std::iter::once(current_user)
        .chain(turns.iter().rev().map(|(u, _)| u.as_str()))
        .find_map(|s| {
            if has_cyrillic(s) {
                Some(true)
            } else if s.chars().any(|c| c.is_ascii_alphabetic()) {
                Some(false)
            } else {
                None
            }
        })
        .unwrap_or(false);
    if is_ru {
        DEFAULT_SYSTEM_RU
    } else {
        DEFAULT_SYSTEM_EN
    }
}

/// Builds token IDs and stop token IDs for RustAI multi-turn chat, fitting history within budget.
#[must_use]
pub fn build_multiturn_chat_ids(
    tok: &BpeTokenizer,
    system_override: Option<&str>,
    turns: &[(String, String)],
    current_user: &str,
    max_prompt_tokens: usize,
) -> (Vec<u32>, Vec<u32>) {
    let sys = system_override.unwrap_or_else(|| select_default_system(turns, current_user));

    let mut sys_ids = vec![BOS_ID, SYSTEM_ID];
    sys_ids.extend(tok.encode(&format!("\n{}\n", sys.trim())));
    sys_ids.push(END_ID);

    let mut cur_ids = vec![USER_ID];
    cur_ids.extend(tok.encode(&format!("\n{}\n", current_user.trim())));
    cur_ids.push(END_ID);
    cur_ids.push(ASSISTANT_ID);
    cur_ids.extend(tok.encode("\n"));

    let budget = max_prompt_tokens.saturating_sub(sys_ids.len() + cur_ids.len());
    let mut history_chunks: Vec<Vec<u32>> = Vec::new();
    let mut used = 0usize;
    for (u, a) in turns.iter().rev() {
        let mut chunk = vec![USER_ID];
        chunk.extend(tok.encode(&format!("\n{}\n", u.trim())));
        chunk.push(END_ID);
        chunk.push(ASSISTANT_ID);
        chunk.extend(tok.encode(&format!("\n{}\n", a.trim())));
        chunk.push(END_ID);
        if used + chunk.len() > budget {
            break;
        }
        used += chunk.len();
        history_chunks.push(chunk);
    }
    history_chunks.reverse();

    let mut ids = sys_ids;
    for chunk in history_chunks {
        ids.extend(chunk);
    }
    ids.extend(cur_ids);
    (ids, vec![END_ID, EOS_ID, USER_ID, SYSTEM_ID])
}

/// Builds token IDs for raw text / code completion mode.
#[must_use]
pub fn build_complete_ids(tok: &BpeTokenizer, prompt: &str) -> (Vec<u32>, Vec<u32>) {
    let mut ids = vec![BOS_ID];
    ids.extend(tok.encode(prompt));
    (ids, vec![EOS_ID])
}

/// Builds token IDs for Fill-in-the-Middle (FIM) code completion mode.
#[must_use]
pub fn build_fim_ids(tok: &BpeTokenizer, prefix: &str, suffix: &str) -> (Vec<u32>, Vec<u32>) {
    let mut ids = vec![BOS_ID, FIM_PREFIX_ID];
    ids.extend(tok.encode(prefix));
    ids.push(FIM_SUFFIX_ID);
    ids.extend(tok.encode(suffix));
    ids.push(FIM_MIDDLE_ID);
    (ids, vec![EOS_ID, END_ID])
}

/// Formats a multi-turn conversation string according to `kind` (`ChatMl`, `Zephyr`, `Llama3`, `Llama2`, `Raw`).
#[must_use]
pub fn format_universal_chat_text(
    kind: nc_core::ChatTemplateKind,
    system_override: Option<&str>,
    turns: &[(String, String)],
    current_user: &str,
) -> String {
    use nc_core::ChatTemplateKind;
    let default_sys = "You are a helpful assistant.";
    let sys = system_override.unwrap_or(default_sys).trim();
    let mut out = String::new();
    match kind {
        ChatTemplateKind::ChatMl => {
            out.push_str("<|im_start|>system\n");
            out.push_str(sys);
            out.push_str("<|im_end|>\n");
            for (u, a) in turns {
                out.push_str("<|im_start|>user\n");
                out.push_str(u.trim());
                out.push_str("<|im_end|>\n<|im_start|>assistant\n");
                out.push_str(a.trim());
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>user\n");
            out.push_str(current_user.trim());
            out.push_str("<|im_end|>\n<|im_start|>assistant\n");
        }
        ChatTemplateKind::Zephyr => {
            out.push_str("<|system|>\n");
            out.push_str(sys);
            out.push_str("</s>\n");
            for (u, a) in turns {
                out.push_str("<|user|>\n");
                out.push_str(u.trim());
                out.push_str("</s>\n<|assistant|>\n");
                out.push_str(a.trim());
                out.push_str("</s>\n");
            }
            out.push_str("<|user|>\n");
            out.push_str(current_user.trim());
            out.push_str("</s>\n<|assistant|>\n");
        }
        ChatTemplateKind::Llama3 => {
            out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            out.push_str(sys);
            out.push_str("<|eot_id|>");
            for (u, a) in turns {
                out.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
                out.push_str(u.trim());
                out.push_str("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
                out.push_str(a.trim());
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
            out.push_str(current_user.trim());
            out.push_str("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatTemplateKind::Llama2 => {
            for (idx, (u, a)) in turns.iter().enumerate() {
                if idx == 0 {
                    out.push_str("[INST] <<SYS>>\n");
                    out.push_str(sys);
                    out.push_str("\n<</SYS>>\n\n");
                } else {
                    out.push_str("[INST] ");
                }
                out.push_str(u.trim());
                out.push_str(" [/INST] ");
                out.push_str(a.trim());
                out.push_str(" </s>");
            }
            if turns.is_empty() {
                out.push_str("[INST] <<SYS>>\n");
                out.push_str(sys);
                out.push_str("\n<</SYS>>\n\n");
            } else {
                out.push_str("[INST] ");
            }
            out.push_str(current_user.trim());
            out.push_str(" [/INST]");
        }
        ChatTemplateKind::RustAi | ChatTemplateKind::Raw => {
            out.push_str(current_user);
        }
    }
    out
}
