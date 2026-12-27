//! Attention, RoPE, and KV-cache engine for Neural Systems Runtime (`ns-attention`).

pub mod gqa;
pub mod kv_cache;
pub mod paged_kv;
pub mod rope;

pub use gqa::{decode_attention_layer, prefill_attention_layer, prefill_attention_layer_with_pool};
pub use kv_cache::KvCache;
pub use paged_kv::{KvPage, PagedKvCache, PrefixCache, PrefixKvSnapshot};
pub use rope::RopeCache;
