//! Precomputed half-split Rotary Positional Embedding (`RoPE`) tables.

use ns_core::{ModelConfig, ModelError};

/// Precomputed cosine and sine tables of shape `[max_seq_len, head_dim / 2]`.
#[derive(Debug, Clone)]
pub struct RopeCache {
    max_seq_len: usize,
    half_dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeCache {
    /// Precomputes exact half-split RoPE tables matching PyTorch `precompute_rope_cache`.
    pub fn new(cfg: &ModelConfig) -> Result<Self, ModelError> {
        cfg.validate()?;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let mut inv_freq = Vec::new();
        inv_freq
            .try_reserve_exact(half)
            .map_err(|_| ModelError::InvalidConfig("cannot allocate RoPE frequencies".into()))?;
        for i in 0..half {
            let exp = (2 * i) as f32 / (hd as f32);
            inv_freq.push(1.0f32 / cfg.rope_theta.powf(exp));
        }
        let entries = cfg
            .max_seq_len
            .checked_mul(half)
            .ok_or_else(|| ModelError::InvalidConfig("RoPE table size overflow".into()))?;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        cos.try_reserve_exact(entries)
            .map_err(|_| ModelError::InvalidConfig("cannot allocate RoPE cosine table".into()))?;
        sin.try_reserve_exact(entries)
            .map_err(|_| ModelError::InvalidConfig("cannot allocate RoPE sine table".into()))?;
        let inv_scale = 1.0f32 / cfg.rope_scaling_factor;
        for pos in 0..cfg.max_seq_len {
            let p = (pos as f32) * inv_scale;
            for &f in &inv_freq {
                let angle = p * f;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Ok(Self {
            max_seq_len: cfg.max_seq_len,
            half_dim: half,
            cos,
            sin,
        })
    }

    /// Returns `(cos_row, sin_row)` slices of length `head_dim / 2` for sequence position `pos`.
    pub fn slice_at(&self, pos: usize) -> Result<(&[f32], &[f32]), ModelError> {
        if pos >= self.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                pos,
                max_seq_len: self.max_seq_len,
            });
        }
        let start = pos * self.half_dim;
        let end = start + self.half_dim;
        Ok((&self.cos[start..end], &self.sin[start..end]))
    }

    /// Maximum cached sequence length.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Half head dimension (`head_dim / 2`).
    #[must_use]
    pub const fn half_dim(&self) -> usize {
        self.half_dim
    }
}
