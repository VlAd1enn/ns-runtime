//! Paged/Block KV-Cache (`PagedKvCache`) & Session-Isolated Prefix Cache (`PrefixCache`) — Spec §11.
//!
//! - [`PagedKvCache`]: allocates fixed-size pages (`page_size` tokens, default 16) lazily on demand
//!   rather than eagerly reserving `max_seq_len` per session, supports `Arc` copy-on-write page
//!   sharing across sessions sharing a common prompt prefix, and recycles pages via a free list.
//! - [`PrefixCache`]: bounded insertion-order store of immutable [`PrefixKvSnapshot`] entries keyed by
//!   exact token prefix, ensuring strict isolation between concurrent sessions.

use std::collections::VecDeque;
use std::sync::Arc;

use ns_core::{ModelConfig, ModelError};
use ns_quant::{f16_bits_to_f32, f32_to_f16_bits};

/// Fixed-size KV page holding `page_size` tokens across all layers in compact `F16` storage.
#[derive(Debug, Clone)]
pub struct KvPage {
    pub page_size: usize,
    pub n_layers: usize,
    pub kv_dim: usize,
    /// `[n_layers * page_size * kv_dim]` packed IEEE 754 `f16` bits.
    pub k: Vec<u16>,
    pub v: Vec<u16>,
}

impl KvPage {
    /// Allocates a page, panicking if the requested page is not representable or
    /// available. Prefer [`Self::try_new`] for externally supplied dimensions.
    #[must_use]
    pub fn new(n_layers: usize, page_size: usize, kv_dim: usize) -> Self {
        Self::try_new(n_layers, page_size, kv_dim).expect("invalid or unavailable KV page")
    }

    fn checked_len(n_layers: usize, page_size: usize, kv_dim: usize) -> Result<usize, ModelError> {
        n_layers
            .checked_mul(page_size)
            .and_then(|n| n.checked_mul(kv_dim))
            .filter(|&n| n <= isize::MAX as usize / size_of::<u16>())
            .ok_or_else(|| ModelError::InvalidConfig("KV page size overflow".into()))
    }

    /// Fallible payload allocation; a failed second allocation drops the first.
    pub fn try_new(n_layers: usize, page_size: usize, kv_dim: usize) -> Result<Self, ModelError> {
        let len = Self::checked_len(n_layers, page_size, kv_dim)?;
        let zeros = || -> Result<Vec<u16>, ModelError> {
            let mut values = Vec::new();
            values.try_reserve_exact(len).map_err(|_| {
                ModelError::InvalidConfig("cannot allocate FP16 KV page payload".into())
            })?;
            values.resize(len, 0);
            Ok(values)
        };
        Ok(Self {
            page_size,
            n_layers,
            kv_dim,
            k: zeros()?,
            v: zeros()?,
        })
    }

    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        (self.k.capacity() + self.v.capacity()) * size_of::<u16>()
    }
}

/// Block-allocated Paged KV-Cache with zero upfront max-context waste & copy-on-write prefix sharing.
#[derive(Debug)]
pub struct PagedKvCache {
    n_layers: usize,
    kv_dim: usize,
    page_size: usize,
    max_seq_len: usize,
    seq_len: usize,
    pages: Vec<Arc<KvPage>>,
    free_pool: Vec<KvPage>,
}

impl Clone for PagedKvCache {
    fn clone(&self) -> Self {
        // Live pages are shared; idle capacity is not session data.
        self.fork_shared_prefix()
    }
}

impl PagedKvCache {
    /// Creates an empty paged KV-cache (`0` pages allocated until tokens are written!).
    pub fn new(
        cfg: &ModelConfig,
        max_seq_len: usize,
        page_size: usize,
    ) -> Result<Self, ModelError> {
        cfg.validate()?;
        let page_size = page_size.max(1);
        KvPage::checked_len(cfg.n_layers, page_size, cfg.kv_dim())?;
        Ok(Self {
            n_layers: cfg.n_layers,
            kv_dim: cfg.kv_dim(),
            page_size,
            max_seq_len: max_seq_len.min(cfg.max_seq_len),
            seq_len: 0,
            pages: Vec::new(),
            free_pool: Vec::new(),
        })
    }

    #[must_use]
    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    #[must_use]
    pub fn num_allocated_pages(&self) -> usize {
        self.pages.len()
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Allocated K/V payload reachable by this cache, including reusable idle pages.
    /// Shared pages are counted once *per cache*: do not sum this across forks.
    /// Does not include allocator, Arc/Vec metadata, or process RSS.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.live_page_bytes() + self.idle_page_bytes()
    }

    #[must_use]
    pub fn live_page_bytes(&self) -> usize {
        self.pages.iter().map(|p| p.memory_bytes()).sum()
    }

    #[must_use]
    pub fn idle_page_bytes(&self) -> usize {
        self.free_pool.iter().map(KvPage::memory_bytes).sum()
    }

    /// Releases excess idle K/V allocations without touching any live or shared
    /// page. Returns released payload capacity in bytes, not an OS RSS delta.
    pub fn trim_free_pages(&mut self, keep: usize) -> usize {
        let keep = keep.min(self.free_pool.len());
        self.free_pool.drain(keep..).map(|p| p.memory_bytes()).sum()
    }

    /// Writes `(k_vec, v_vec)` for `layer` at `pos`, allocating pages lazily & applying CoW if shared.
    pub fn write_token(
        &mut self,
        layer: usize,
        pos: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> Result<(), ModelError> {
        if pos >= self.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                pos,
                max_seq_len: self.max_seq_len,
            });
        }
        if layer >= self.n_layers || k_vec.len() < self.kv_dim || v_vec.len() < self.kv_dim {
            return Err(ModelError::InvalidConfig(
                "paged KV write bounds error".into(),
            ));
        }
        let page_idx = pos / self.page_size;
        let slot = pos % self.page_size;
        while self.pages.len() <= page_idx {
            let page = match self.free_pool.pop() {
                Some(recycled) => recycled,
                None => KvPage::try_new(self.n_layers, self.page_size, self.kv_dim)?,
            };
            self.pages.push(Arc::new(page));
        }
        // Copy-on-write guarantees strict session isolation when sharing read-only prefix pages!
        let page = Arc::make_mut(&mut self.pages[page_idx]);
        let off = (layer * self.page_size + slot) * self.kv_dim;
        for i in 0..self.kv_dim {
            page.k[off + i] = f32_to_f16_bits(k_vec[i]);
            page.v[off + i] = f32_to_f16_bits(v_vec[i]);
        }
        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    /// Reads one complete K/V row. Invalid coordinates or short outputs return
    /// false without modifying either destination.
    pub fn read_token(
        &self,
        layer: usize,
        pos: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> bool {
        if layer >= self.n_layers
            || pos >= self.seq_len
            || k_out.len() < self.kv_dim
            || v_out.len() < self.kv_dim
        {
            return false;
        }
        let page_idx = pos / self.page_size;
        let slot = pos % self.page_size;
        let Some(page) = self.pages.get(page_idx) else {
            return false;
        };
        let off = (layer * self.page_size + slot) * self.kv_dim;
        for i in 0..self.kv_dim {
            k_out[i] = f16_bits_to_f32(page.k[off + i]);
            v_out[i] = f16_bits_to_f32(page.v[off + i]);
        }
        true
    }

    /// Forks a zero-copy prefix-shared session over full pages (`0..prefix_len`).
    /// Any subsequent writes into either parent or fork trigger Copy-on-Write (`Arc::make_mut`).
    #[must_use]
    pub fn fork_shared_prefix(&self) -> Self {
        Self {
            n_layers: self.n_layers,
            kv_dim: self.kv_dim,
            page_size: self.page_size,
            max_seq_len: self.max_seq_len,
            seq_len: self.seq_len,
            pages: self.pages.clone(),
            free_pool: Vec::new(),
        }
    }

    /// Releases pages back to the internal free-list for reuse without OS deallocation.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        for arc_p in self.pages.drain(..) {
            if let Ok(mut page) = Arc::try_unwrap(arc_p) {
                page.k.fill(0);
                page.v.fill(0);
                self.free_pool.push(page);
            }
        }
    }
}

/// Immutable per-prefix KV snapshot shared safely across isolated inference sessions.
#[derive(Debug, Clone)]
pub struct PrefixKvSnapshot {
    pub token_ids: Vec<u32>,
    pub n_layers: usize,
    pub kv_dim: usize,
    pub layers_k: Vec<Vec<f32>>,
    pub layers_v: Vec<Vec<f32>>,
}

impl PrefixKvSnapshot {
    #[must_use]
    pub fn len(&self) -> usize {
        self.token_ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let kv: usize = self
            .layers_k
            .iter()
            .zip(&self.layers_v)
            .map(|(k, v)| (k.len() + v.len()) * 4)
            .sum();
        kv + self.token_ids.len() * 4
    }
}

/// Bounded session-isolated prefix KV cache supporting longest-prefix matching.
#[derive(Debug)]
pub struct PrefixCache {
    max_entries: usize,
    entries: VecDeque<Arc<PrefixKvSnapshot>>,
}

impl PrefixCache {
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: VecDeque::new(),
        }
    }

    /// Inserts an immutable prefix snapshot (evicting oldest entry if capacity exceeded).
    pub fn insert(&mut self, snap: PrefixKvSnapshot) {
        if snap.is_empty() {
            return;
        }
        self.entries.retain(|e| e.token_ids != snap.token_ids);
        if self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(Arc::new(snap));
    }

    /// Finds the longest cached prefix strictly matching the start of `prompt_tokens`
    /// (leaving at least 1 token to run forward so logits are produced cleanly).
    #[must_use]
    pub fn find_longest_prefix(&self, prompt_tokens: &[u32]) -> Option<Arc<PrefixKvSnapshot>> {
        if prompt_tokens.len() <= 1 {
            return None;
        }
        let max_match = prompt_tokens.len() - 1;
        let mut best: Option<Arc<PrefixKvSnapshot>> = None;
        let mut best_len = 0usize;
        for entry in &self.entries {
            let n = entry.token_ids.len();
            if n <= max_match && n > best_len && prompt_tokens[..n] == entry.token_ids[..] {
                best = Some(Arc::clone(entry));
                best_len = n;
            }
        }
        best
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KvCache;
    use ns_core::DType;

    fn test_cfg() -> ModelConfig {
        ModelConfig {
            vocab_size: 128,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 128,
            max_seq_len: 256,
            ..ModelConfig::default()
        }
    }

    #[test]
    fn compressed_kv_dtypes_memory_and_accuracy() {
        let cfg = test_cfg();
        let k_ref: Vec<f32> = (0..cfg.kv_dim())
            .map(|i| ((i as f32) * 0.21).sin() * 1.3)
            .collect();
        let v_ref: Vec<f32> = (0..cfg.kv_dim())
            .map(|i| ((i as f32) * 0.17).cos() * 0.9)
            .collect();

        let b_f32 = KvCache::new(&cfg, 256, DType::F32).unwrap().memory_bytes();
        let b_f16 = KvCache::new(&cfg, 256, DType::F16).unwrap().memory_bytes();
        let b_bf16 = KvCache::new(&cfg, 256, DType::BF16).unwrap().memory_bytes();
        let b_q8 = KvCache::new(&cfg, 256, DType::Q8_0).unwrap().memory_bytes();
        let b_q4 = KvCache::new(&cfg, 256, DType::Q4_0).unwrap().memory_bytes();

        assert_eq!(b_f16 * 2, b_f32);
        assert_eq!(b_bf16, b_f16);
        assert!(
            b_q8 < b_f16,
            "Q8 ({b_q8}) must be smaller than F16 ({b_f16})"
        );
        assert!(b_q4 < b_q8, "Q4 ({b_q4}) must be smaller than Q8 ({b_q8})");

        // Verify accuracy & mixed-precision recent_window exactness on Q4
        for (dt, tol) in [
            (DType::F32, 1e-6f32),
            (DType::F16, 2e-3),
            (DType::BF16, 2e-2),
            (DType::Q8_0, 2e-2),
            (DType::Q4_0, 0.25),
        ] {
            let mut kv = KvCache::new(&cfg, 64, dt).unwrap();
            kv.write_token(0, 5, &k_ref, &v_ref).unwrap();
            let mut ko = vec![0.0f32; cfg.head_dim()];
            let mut vo = vec![0.0f32; cfg.head_dim()];
            kv.read_k_head(0, 5, 0, &mut ko);
            kv.read_v_head(0, 5, 0, &mut vo);
            for i in 0..cfg.head_dim() {
                assert!((ko[i] - k_ref[i]).abs() < tol, "{dt} K err at {i}");
                assert!((vo[i] - v_ref[i]).abs() < tol, "{dt} V err at {i}");
            }
        }

        // Mixed-precision Q4 + recent_window=4: recent token must be bit-exact FP32!
        let mut mixed = KvCache::new_with_recent_window(&cfg, 64, DType::Q4_0, 4).unwrap();
        mixed.write_token(0, 10, &k_ref, &v_ref).unwrap();
        let mut ko = vec![0.0f32; cfg.head_dim()];
        mixed.read_k_head(0, 10, 0, &mut ko);
        assert_eq!(&ko[..], &k_ref[..cfg.head_dim()]);
    }

    #[test]
    fn paged_kv_lazy_alloc_cow_isolation_and_prefix_cache() {
        let cfg = test_cfg();
        let mut p1 = PagedKvCache::new(&cfg, 256, 16).unwrap();
        assert_eq!(p1.num_allocated_pages(), 0);

        let k1 = vec![1.0f32; cfg.kv_dim()];
        let v1 = vec![2.0f32; cfg.kv_dim()];
        p1.write_token(0, 0, &k1, &v1).unwrap();
        assert_eq!(p1.num_allocated_pages(), 1);

        // Fork shared prefix and mutate fork -> parent MUST remain isolated!
        let mut p2 = p1.fork_shared_prefix();
        let k2 = vec![-3.0f32; cfg.kv_dim()];
        let v2 = vec![-4.0f32; cfg.kv_dim()];
        p2.write_token(0, 0, &k2, &v2).unwrap();

        let mut rk1 = vec![0.0f32; cfg.kv_dim()];
        let mut rv1 = vec![0.0f32; cfg.kv_dim()];
        let mut rk2 = vec![0.0f32; cfg.kv_dim()];
        let mut rv2 = vec![0.0f32; cfg.kv_dim()];
        assert!(p1.read_token(0, 0, &mut rk1, &mut rv1));
        assert!(p2.read_token(0, 0, &mut rk2, &mut rv2));
        assert!((rk1[0] - 1.0).abs() < 1e-3);
        assert!((rk2[0] + 3.0).abs() < 1e-3);

        // PrefixCache snapshot + longest-prefix lookup
        let mut kv = KvCache::new(&cfg, 64, DType::F16).unwrap();
        kv.write_token(0, 0, &k1, &v1).unwrap();
        kv.write_token(0, 1, &k2, &v2).unwrap();
        kv.set_seq_len(2).unwrap();
        let snap = kv.snapshot_prefix(&[10, 20]).unwrap();
        let mut pc = PrefixCache::new(4);
        pc.insert(snap);
        let hit = pc.find_longest_prefix(&[10, 20, 30, 40]).unwrap();
        assert_eq!(hit.len(), 2);
        assert!(pc.find_longest_prefix(&[10, 20]).is_none()); // leaves >= 1 token
    }
}
