//! Compressed & Mixed-Precision Preallocated Per-Layer KV-Cache (`nc-attention::kv_cache` — Spec §11).
//!
//! Supported storage precisions:
//! - `F32`  — exact 4 bytes/elem reference parity
//! - `F16`  — 2 bytes/elem (2.0× smaller)
//! - `BF16` — 2 bytes/elem (2.0× smaller, full FP32 dynamic range)
//! - `Q8_0` — per-head symmetric `i8` + `f32` scale (`hd + 4` bytes/head, ~3.76× smaller for hd=64)
//! - `Q4_0` — per-head symmetric 4-bit packed nibbles + `f32` scale (`hd/2 + 4` bytes/head, ~7.11× smaller for hd=64)
//!
//! Optional **Mixed-Precision Recent Window**: keeps the most recent `recent_window` tokens in
//! exact `F32` ring storage while older context tokens stay compressed in `F16`/`BF16`/`Q8_0`/`Q4_0`!

use nc_core::{DType, ModelConfig, ModelError};
use nc_quant::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

fn try_vec<T>(capacity: usize) -> Result<Vec<T>, ModelError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ModelError::InvalidConfig("cannot allocate KV-cache payload".into()))?;
    Ok(values)
}

fn try_filled<T: Copy>(len: usize, value: T) -> Result<Vec<T>, ModelError> {
    let mut values = try_vec(len)?;
    values.resize(len, value);
    Ok(values)
}

#[derive(Debug, Clone)]
enum LayerStorage {
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    BF16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    /// Per-(pos, kv_head) symmetric 8-bit: `k_q[pos * kv_dim + h*hd + d]` (`i8`) & `k_s[pos * n_kv_heads + h]` (`f32`).
    Q8 {
        k_q: Vec<i8>,
        k_s: Vec<f32>,
        v_q: Vec<i8>,
        v_s: Vec<f32>,
    },
    /// Per-(pos, kv_head) symmetric 4-bit: `k_q[pos * (kv_dim/2) + h*(hd/2) + d/2]` (`u8` nibbles +8) & `k_s[pos * n_kv_heads + h]` (`f32`).
    Q4 {
        k_q: Vec<u8>,
        k_s: Vec<f32>,
        v_q: Vec<u8>,
        v_s: Vec<f32>,
    },
}

impl LayerStorage {
    fn payload_bytes(&self) -> usize {
        match self {
            Self::F32 { k, v } => (k.capacity() + v.capacity()) * size_of::<f32>(),
            Self::F16 { k, v } | Self::BF16 { k, v } => {
                (k.capacity() + v.capacity()) * size_of::<u16>()
            }
            Self::Q8 { k_q, k_s, v_q, v_s } => {
                k_q.capacity()
                    + v_q.capacity()
                    + (k_s.capacity() + v_s.capacity()) * size_of::<f32>()
            }
            Self::Q4 { k_q, k_s, v_q, v_s } => {
                k_q.capacity()
                    + v_q.capacity()
                    + (k_s.capacity() + v_s.capacity()) * size_of::<f32>()
            }
        }
    }
}

/// Optional exact-FP32 ring buffer keeping the latest `W` tokens uncompressed for mixed-precision KV!
#[derive(Debug, Clone)]
struct RecentWindowF32 {
    window: usize,
    pos_tags: Vec<usize>, // usize::MAX = empty
    k: Vec<f32>,          // [window, kv_dim]
    v: Vec<f32>,          // [window, kv_dim]
}

impl RecentWindowF32 {
    fn new(window: usize, kv_dim: usize) -> Result<Self, ModelError> {
        let elems = window
            .checked_mul(kv_dim)
            .ok_or_else(|| ModelError::InvalidConfig("KV-cache recent size overflow".into()))?;
        Ok(Self {
            window,
            pos_tags: try_filled(window, usize::MAX)?,
            k: try_filled(elems, 0.0f32)?,
            v: try_filled(elems, 0.0f32)?,
        })
    }

    fn reset(&mut self) {
        self.pos_tags.fill(usize::MAX);
    }

    fn write(&mut self, pos: usize, kv_dim: usize, k_vec: &[f32], v_vec: &[f32]) {
        let slot = pos % self.window;
        self.pos_tags[slot] = pos;
        let off = slot * kv_dim;
        self.k[off..off + kv_dim].copy_from_slice(&k_vec[..kv_dim]);
        self.v[off..off + kv_dim].copy_from_slice(&v_vec[..kv_dim]);
    }

    #[inline]
    fn read_k(&self, pos: usize, kv_dim: usize, head_off: usize, dst: &mut [f32]) -> bool {
        let slot = pos % self.window;
        if self.pos_tags[slot] == pos {
            let base = slot * kv_dim + head_off;
            dst.copy_from_slice(&self.k[base..base + dst.len()]);
            true
        } else {
            false
        }
    }

    #[inline]
    fn read_v(&self, pos: usize, kv_dim: usize, head_off: usize, dst: &mut [f32]) -> bool {
        let slot = pos % self.window;
        if self.pos_tags[slot] == pos {
            let base = slot * kv_dim + head_off;
            dst.copy_from_slice(&self.v[base..base + dst.len()]);
            true
        } else {
            false
        }
    }

    fn memory_bytes(&self) -> usize {
        self.pos_tags.capacity() * size_of::<usize>()
            + (self.k.capacity() + self.v.capacity()) * size_of::<f32>()
    }
}

/// Independent per-session KV-cache preallocated for `0..max_seq_len` positions across all layers.
#[derive(Debug, Clone)]
pub struct KvCache {
    n_layers: usize,
    max_seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    dtype: DType,
    seq_len: usize,
    recent_window: usize,
    layers: Vec<LayerStorage>,
    recent_layers: Vec<RecentWindowF32>,
}

impl KvCache {
    /// Preallocates KV-cache storage for `cfg` with `dtype` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`).
    pub fn new(cfg: &ModelConfig, max_seq_len: usize, dtype: DType) -> Result<Self, ModelError> {
        Self::new_with_recent_window(cfg, max_seq_len, dtype, 0)
    }

    /// Preallocates compressed KV-cache with an optional exact-`F32` `recent_window` (mixed-precision KV!).
    pub fn new_with_recent_window(
        cfg: &ModelConfig,
        max_seq_len: usize,
        dtype: DType,
        recent_window: usize,
    ) -> Result<Self, ModelError> {
        cfg.validate()?;
        let max_seq_len = max_seq_len.min(cfg.max_seq_len);
        let n_kv_heads = cfg.n_kv_heads;
        let head_dim = cfg.head_dim();
        let kv_dim = cfg.kv_dim();
        let elems_per_layer = max_seq_len
            .checked_mul(kv_dim)
            .ok_or_else(|| ModelError::InvalidConfig("KV-cache size overflow".into()))?;
        let heads_per_layer = max_seq_len
            .checked_mul(n_kv_heads)
            .ok_or_else(|| ModelError::InvalidConfig("KV-cache head scale overflow".into()))?;

        let eff_recent = if dtype == DType::F32 {
            0
        } else {
            recent_window.min(max_seq_len)
        };
        // Check the aggregate footprint before touching memory. A valid
        // element count alone does not imply a representable byte allocation.
        // Keep this check specific to KV storage: complete session admission
        // (including other buffers and user budgets) belongs to MemoryPlanner.
        let overflow = || ModelError::InvalidConfig("KV-cache byte size overflow".into());
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(overflow);
        let add = |a: usize, b: usize| a.checked_add(b).ok_or_else(overflow);
        let base_bytes = match dtype {
            DType::F32 => mul(elems_per_layer, 8)?,
            DType::F16 | DType::BF16 => mul(elems_per_layer, 4)?,
            DType::Q8_0 => add(mul(elems_per_layer, 2)?, mul(heads_per_layer, 8)?)?,
            DType::Q4_0 => {
                if !head_dim.is_multiple_of(2) {
                    return Err(ModelError::InvalidConfig(
                        "Q4 KV-cache requires even head_dim".into(),
                    ));
                }
                add(elems_per_layer, mul(heads_per_layer, 8)?)?
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported KV-cache dtype {other} (supported: f32, f16, bf16, q8_0, q4_0)"
                )));
            }
        };
        let recent_bytes = if eff_recent > 0 {
            // Count both exact K/V rows, position tags, and ring descriptors.
            let payload = add(
                mul(mul(eff_recent, kv_dim)?, 8)?,
                mul(eff_recent, size_of::<usize>())?,
            )?;
            add(payload, size_of::<RecentWindowF32>())?
        } else {
            0
        };
        let per_layer = add(add(base_bytes, recent_bytes)?, size_of::<LayerStorage>())?;
        if mul(per_layer, cfg.n_layers)? > isize::MAX as usize {
            return Err(overflow());
        }

        let mut layers = try_vec(cfg.n_layers)?;
        match dtype {
            DType::F32 => {
                for _ in 0..cfg.n_layers {
                    layers.push(LayerStorage::F32 {
                        k: try_filled(elems_per_layer, 0.0f32)?,
                        v: try_filled(elems_per_layer, 0.0f32)?,
                    });
                }
            }
            DType::F16 => {
                for _ in 0..cfg.n_layers {
                    layers.push(LayerStorage::F16 {
                        k: try_filled(elems_per_layer, 0u16)?,
                        v: try_filled(elems_per_layer, 0u16)?,
                    });
                }
            }
            DType::BF16 => {
                for _ in 0..cfg.n_layers {
                    layers.push(LayerStorage::BF16 {
                        k: try_filled(elems_per_layer, 0u16)?,
                        v: try_filled(elems_per_layer, 0u16)?,
                    });
                }
            }
            DType::Q8_0 => {
                for _ in 0..cfg.n_layers {
                    layers.push(LayerStorage::Q8 {
                        k_q: try_filled(elems_per_layer, 0i8)?,
                        k_s: try_filled(heads_per_layer, 0.0f32)?,
                        v_q: try_filled(elems_per_layer, 0i8)?,
                        v_s: try_filled(heads_per_layer, 0.0f32)?,
                    });
                }
            }
            DType::Q4_0 => {
                let packed_per_layer = elems_per_layer / 2;
                for _ in 0..cfg.n_layers {
                    layers.push(LayerStorage::Q4 {
                        k_q: try_filled(packed_per_layer, 0u8)?,
                        k_s: try_filled(heads_per_layer, 0.0f32)?,
                        v_q: try_filled(packed_per_layer, 0u8)?,
                        v_s: try_filled(heads_per_layer, 0.0f32)?,
                    });
                }
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported KV-cache dtype {other} (supported: f32, f16, bf16, q8_0, q4_0)"
                )));
            }
        }

        let mut recent_layers = try_vec(if eff_recent > 0 { cfg.n_layers } else { 0 })?;
        if eff_recent > 0 {
            for _ in 0..cfg.n_layers {
                recent_layers.push(RecentWindowF32::new(eff_recent, kv_dim)?);
            }
        }

        Ok(Self {
            n_layers: cfg.n_layers,
            max_seq_len,
            n_kv_heads,
            head_dim,
            kv_dim,
            dtype,
            seq_len: 0,
            recent_window: eff_recent,
            layers,
            recent_layers,
        })
    }

    /// Resets logical sequence length to 0 without deallocating backing buffers.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        for layer in &mut self.layers {
            match layer {
                LayerStorage::F32 { k, v } => {
                    k.fill(0.0);
                    v.fill(0.0);
                }
                LayerStorage::F16 { k, v } | LayerStorage::BF16 { k, v } => {
                    k.fill(0);
                    v.fill(0);
                }
                LayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    k_q.fill(0);
                    k_s.fill(0.0);
                    v_q.fill(0);
                    v_s.fill(0.0);
                }
                LayerStorage::Q4 { k_q, k_s, v_q, v_s } => {
                    k_q.fill(0);
                    k_s.fill(0.0);
                    v_q.fill(0);
                    v_s.fill(0.0);
                }
            }
        }
        for r in &mut self.recent_layers {
            r.reset();
        }
    }

    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn set_seq_len(&mut self, len: usize) -> Result<(), ModelError> {
        if len > self.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                pos: len,
                max_seq_len: self.max_seq_len,
            });
        }
        self.seq_len = len;
        Ok(())
    }

    /// Truncates logical KV length to `new_len` (used for speculative decoding rollback)
    /// and invalidates any cached entries `>= new_len` in the optional FP32 recent ring.
    /// Exact values evicted from the retained prefix by discarded writes
    /// cannot be restored by truncation. Exact rollback requires no recent ring.
    pub fn truncate(&mut self, new_len: usize) {
        let clamped = new_len.min(self.seq_len);
        self.seq_len = clamped;
        for ring in &mut self.recent_layers {
            for tag in &mut ring.pos_tags {
                if *tag != usize::MAX && *tag >= clamped {
                    *tag = usize::MAX;
                }
            }
        }
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    #[must_use]
    pub const fn recent_window(&self) -> usize {
        self.recent_window
    }

    /// Actual backing vector capacities for K, V, scales and optional recent ring.
    /// Excludes layer descriptors, allocator metadata and process RSS.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let base_bytes: usize = self.layers.iter().map(LayerStorage::payload_bytes).sum();
        let recent_bytes: usize = self
            .recent_layers
            .iter()
            .map(RecentWindowF32::memory_bytes)
            .sum();
        base_bytes + recent_bytes
    }

    /// Bytes stored per token across all layers (K + V, excluding optional fixed-size recent ring).
    #[must_use]
    pub fn bytes_per_token(&self) -> usize {
        match self.dtype {
            DType::F32 => self.n_layers * 2 * self.kv_dim * 4,
            DType::F16 | DType::BF16 => self.n_layers * 2 * self.kv_dim * 2,
            DType::Q8_0 => self.n_layers * 2 * (self.kv_dim + self.n_kv_heads * 4),
            DType::Q4_0 => self.n_layers * 2 * (self.kv_dim / 2 + self.n_kv_heads * 4),
            _ => self.n_layers * 2 * self.kv_dim * 4,
        }
    }

    /// Writes `k` and `v` vectors (`len >= kv_dim`) for `layer` at position `pos`.
    pub fn write_token(
        &mut self,
        layer: usize,
        pos: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> Result<(), ModelError> {
        if layer >= self.n_layers {
            return Err(ModelError::InvalidConfig(format!(
                "KV-cache layer {layer} out of range (n_layers={})",
                self.n_layers
            )));
        }
        if pos >= self.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                pos,
                max_seq_len: self.max_seq_len,
            });
        }
        if k_vec.len() < self.kv_dim || v_vec.len() < self.kv_dim {
            return Err(ModelError::InvalidConfig(format!(
                "KV vector length mismatch: expected >= {}, got k={} v={}",
                self.kv_dim,
                k_vec.len(),
                v_vec.len()
            )));
        }

        if let Some(ring) = self.recent_layers.get_mut(layer) {
            ring.write(pos, self.kv_dim, k_vec, v_vec);
        }

        let off = pos * self.kv_dim;
        let hd = self.head_dim;
        let n_kvh = self.n_kv_heads;
        match &mut self.layers[layer] {
            LayerStorage::F32 { k, v } => {
                k[off..off + self.kv_dim].copy_from_slice(&k_vec[..self.kv_dim]);
                v[off..off + self.kv_dim].copy_from_slice(&v_vec[..self.kv_dim]);
            }
            LayerStorage::F16 { k, v } => {
                for i in 0..self.kv_dim {
                    k[off + i] = f32_to_f16_bits(k_vec[i]);
                    v[off + i] = f32_to_f16_bits(v_vec[i]);
                }
            }
            LayerStorage::BF16 { k, v } => {
                for i in 0..self.kv_dim {
                    k[off + i] = f32_to_bf16_bits(k_vec[i]);
                    v[off + i] = f32_to_bf16_bits(v_vec[i]);
                }
            }
            LayerStorage::Q8 { k_q, k_s, v_q, v_s } => {
                let s_base = pos * n_kvh;
                for h in 0..n_kvh {
                    let ho = h * hd;
                    let mut km = 0.0f32;
                    let mut vm = 0.0f32;
                    for d in 0..hd {
                        km = km.max(k_vec[ho + d].abs());
                        vm = vm.max(v_vec[ho + d].abs());
                    }
                    let ks = km / 127.0;
                    let vs = vm / 127.0;
                    k_s[s_base + h] = ks;
                    v_s[s_base + h] = vs;
                    let ik = if ks > 0.0 { 1.0 / ks } else { 0.0 };
                    let iv = if vs > 0.0 { 1.0 / vs } else { 0.0 };
                    for d in 0..hd {
                        k_q[off + ho + d] = (k_vec[ho + d] * ik).round().clamp(-127.0, 127.0) as i8;
                        v_q[off + ho + d] = (v_vec[ho + d] * iv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            LayerStorage::Q4 { k_q, k_s, v_q, v_s } => {
                let s_base = pos * n_kvh;
                let half_hd = hd / 2;
                let p_off = pos * (self.kv_dim / 2);
                for h in 0..n_kvh {
                    let ho = h * hd;
                    let pho = h * half_hd;
                    let mut km = 0.0f32;
                    let mut vm = 0.0f32;
                    for d in 0..hd {
                        km = km.max(k_vec[ho + d].abs());
                        vm = vm.max(v_vec[ho + d].abs());
                    }
                    let ks = km / 7.0;
                    let vs = vm / 7.0;
                    k_s[s_base + h] = ks;
                    v_s[s_base + h] = vs;
                    let ik = if ks > 0.0 { 1.0 / ks } else { 0.0 };
                    let iv = if vs > 0.0 { 1.0 / vs } else { 0.0 };
                    for j in 0..half_hd {
                        let k0 =
                            ((k_vec[ho + j * 2] * ik).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        let k1 = ((k_vec[ho + j * 2 + 1] * ik).round().clamp(-8.0, 7.0) as i32 + 8)
                            as u8;
                        k_q[p_off + pho + j] = (k0 & 0xF) | ((k1 & 0xF) << 4);
                        let v0 =
                            ((v_vec[ho + j * 2] * iv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        let v1 = ((v_vec[ho + j * 2 + 1] * iv).round().clamp(-8.0, 7.0) as i32 + 8)
                            as u8;
                        v_q[p_off + pho + j] = (v0 & 0xF) | ((v1 & 0xF) << 4);
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate only geometry used by the hot path, before computing strides or
    /// creating any per-worker output slices. The cache's own shape was validated
    /// at construction; callers may have supplied a different ModelConfig.
    pub(crate) fn validate_attention_geometry(
        &self,
        cfg: &ModelConfig,
        layer: usize,
    ) -> Result<(), ModelError> {
        if cfg.n_heads == 0
            || cfg.n_kv_heads != self.n_kv_heads
            || !cfg.n_heads.is_multiple_of(self.n_kv_heads)
            || cfg.head_dim() != self.head_dim
            || cfg.n_heads.checked_mul(self.head_dim).is_none()
            || layer >= cfg.n_layers
            || layer >= self.n_layers
        {
            return Err(ModelError::InvalidConfig(
                "attention head or layer geometry is incompatible with KV-cache".into(),
            ));
        }
        Ok(())
    }

    /// Direct immutable slices for F32 KV-cache fast path.
    #[must_use]
    pub fn layer_f32(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        match self.layers.get(layer)? {
            LayerStorage::F32 { k, v } => Some((k.as_slice(), v.as_slice())),
            _ => None,
        }
    }

    /// Dequantizes one K head vector (`[head_dim]`) from `layer` at `pos` into `dst` (any dtype + recent FP32 ring!).
    #[inline]
    pub fn read_k_head(&self, layer: usize, pos: usize, head_off: usize, dst: &mut [f32]) {
        if let Some(ring) = self.recent_layers.get(layer)
            && ring.read_k(pos, self.kv_dim, head_off, dst)
        {
            return;
        }
        let len = dst.len();
        match self.layers.get(layer) {
            Some(LayerStorage::F32 { k, .. }) => {
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = k.get(base..base + len) {
                    dst.copy_from_slice(src);
                }
            }
            Some(LayerStorage::F16 { k, .. }) => {
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = k.get(base..base + len) {
                    for (d, &bits) in dst.iter_mut().zip(src) {
                        *d = f16_bits_to_f32(bits);
                    }
                }
            }
            Some(LayerStorage::BF16 { k, .. }) => {
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = k.get(base..base + len) {
                    for (d, &bits) in dst.iter_mut().zip(src) {
                        *d = bf16_bits_to_f32(bits);
                    }
                }
            }
            Some(LayerStorage::Q8 { k_q, k_s, .. }) => {
                let kv_h = head_off / self.head_dim;
                let scale = k_s[pos * self.n_kv_heads + kv_h];
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = k_q.get(base..base + len) {
                    for (d, &q) in dst.iter_mut().zip(src) {
                        *d = f32::from(q) * scale;
                    }
                }
            }
            Some(LayerStorage::Q4 { k_q, k_s, .. }) => {
                let kv_h = head_off / self.head_dim;
                let scale = k_s[pos * self.n_kv_heads + kv_h];
                let p_base = pos * (self.kv_dim / 2) + head_off / 2;
                let half_len = len / 2;
                if let Some(src) = k_q.get(p_base..p_base + half_len) {
                    for (j, &packed) in src.iter().enumerate() {
                        dst[j * 2] = ((i32::from(packed & 0xF) - 8) as f32) * scale;
                        dst[j * 2 + 1] = ((i32::from(packed >> 4) - 8) as f32) * scale;
                    }
                }
            }
            None => {}
        }
    }

    /// Dequantizes one V head vector (`[head_dim]`) from `layer` at `pos` into `dst` (any dtype + recent FP32 ring!).
    #[inline]
    pub fn read_v_head(&self, layer: usize, pos: usize, head_off: usize, dst: &mut [f32]) {
        if let Some(ring) = self.recent_layers.get(layer)
            && ring.read_v(pos, self.kv_dim, head_off, dst)
        {
            return;
        }
        let len = dst.len();
        match self.layers.get(layer) {
            Some(LayerStorage::F32 { v, .. }) => {
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = v.get(base..base + len) {
                    dst.copy_from_slice(src);
                }
            }
            Some(LayerStorage::F16 { v, .. }) => {
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = v.get(base..base + len) {
                    for (d, &bits) in dst.iter_mut().zip(src) {
                        *d = f16_bits_to_f32(bits);
                    }
                }
            }
            Some(LayerStorage::BF16 { v, .. }) => {
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = v.get(base..base + len) {
                    for (d, &bits) in dst.iter_mut().zip(src) {
                        *d = bf16_bits_to_f32(bits);
                    }
                }
            }
            Some(LayerStorage::Q8 { v_q, v_s, .. }) => {
                let kv_h = head_off / self.head_dim;
                let scale = v_s[pos * self.n_kv_heads + kv_h];
                let base = pos * self.kv_dim + head_off;
                if let Some(src) = v_q.get(base..base + len) {
                    for (d, &q) in dst.iter_mut().zip(src) {
                        *d = f32::from(q) * scale;
                    }
                }
            }
            Some(LayerStorage::Q4 { v_q, v_s, .. }) => {
                let kv_h = head_off / self.head_dim;
                let scale = v_s[pos * self.n_kv_heads + kv_h];
                let p_base = pos * (self.kv_dim / 2) + head_off / 2;
                let half_len = len / 2;
                if let Some(src) = v_q.get(p_base..p_base + half_len) {
                    for (j, &packed) in src.iter().enumerate() {
                        dst[j * 2] = ((i32::from(packed & 0xF) - 8) as f32) * scale;
                        dst[j * 2 + 1] = ((i32::from(packed >> 4) - 8) as f32) * scale;
                    }
                }
            }
            None => {}
        }
    }

    /// Backwards-compatible alias for [`Self::read_k_head`].
    #[inline]
    pub fn read_k_head_f16(&self, layer: usize, pos: usize, head_off: usize, dst: &mut [f32]) {
        self.read_k_head(layer, pos, head_off, dst);
    }

    /// Backwards-compatible alias for [`Self::read_v_head`].
    #[inline]
    pub fn read_v_head_f16(&self, layer: usize, pos: usize, head_off: usize, dst: &mut [f32]) {
        self.read_v_head(layer, pos, head_off, dst);
    }

    /// Clones positions `0..prefix_len` into a compact immutable [`crate::PrefixKvSnapshot`].
    pub fn snapshot_prefix(
        &self,
        token_ids: &[u32],
    ) -> Result<crate::PrefixKvSnapshot, ModelError> {
        let len = token_ids.len();
        if len > self.seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "cannot snapshot prefix len {len} > populated seq_len {}",
                self.seq_len
            )));
        }
        let mut layers_k = Vec::with_capacity(self.n_layers);
        let mut layers_v = Vec::with_capacity(self.n_layers);
        let mut tmp_k = vec![0.0f32; self.head_dim];
        let mut tmp_v = vec![0.0f32; self.head_dim];
        for l in 0..self.n_layers {
            let mut lk = vec![0.0f32; len * self.kv_dim];
            let mut lv = vec![0.0f32; len * self.kv_dim];
            for pos in 0..len {
                for h in 0..self.n_kv_heads {
                    let ho = h * self.head_dim;
                    self.read_k_head(l, pos, ho, &mut tmp_k);
                    self.read_v_head(l, pos, ho, &mut tmp_v);
                    let dst_off = pos * self.kv_dim + ho;
                    lk[dst_off..dst_off + self.head_dim].copy_from_slice(&tmp_k);
                    lv[dst_off..dst_off + self.head_dim].copy_from_slice(&tmp_v);
                }
            }
            layers_k.push(lk);
            layers_v.push(lv);
        }
        Ok(crate::PrefixKvSnapshot {
            token_ids: token_ids.to_vec(),
            n_layers: self.n_layers,
            kv_dim: self.kv_dim,
            layers_k,
            layers_v,
        })
    }

    /// Restores a cached [`crate::PrefixKvSnapshot`] into this isolated session cache (`0..snap.len()`).
    pub fn restore_prefix(&mut self, snap: &crate::PrefixKvSnapshot) -> Result<(), ModelError> {
        if snap.n_layers != self.n_layers || snap.kv_dim != self.kv_dim {
            return Err(ModelError::InvalidConfig(
                "prefix snapshot dimensions mismatch KV-cache".into(),
            ));
        }
        let len = snap.token_ids.len();
        if len > self.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                pos: len,
                max_seq_len: self.max_seq_len,
            });
        }
        // A public snapshot can be constructed outside this crate. Check every
        // layer before resetting the current session, not while copying it.
        let expected = len
            .checked_mul(self.kv_dim)
            .ok_or_else(|| ModelError::InvalidConfig("prefix snapshot size overflow".into()))?;
        if snap.layers_k.len() != self.n_layers
            || snap.layers_v.len() != self.n_layers
            || snap
                .layers_k
                .iter()
                .chain(&snap.layers_v)
                .any(|l| l.len() != expected)
        {
            return Err(ModelError::InvalidConfig(
                "prefix snapshot layer payloads do not match token count and KV width".into(),
            ));
        }
        self.reset();
        for l in 0..self.n_layers {
            for pos in 0..len {
                let off = pos * self.kv_dim;
                self.write_token(
                    l,
                    pos,
                    &snap.layers_k[l][off..off + self.kv_dim],
                    &snap.layers_v[l][off..off + self.kv_dim],
                )?;
            }
        }
        self.seq_len = len;
        Ok(())
    }
}
