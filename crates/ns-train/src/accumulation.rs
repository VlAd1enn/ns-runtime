//! Shared CPU/CUDA accounting and normalization for one gradient accumulation window.
use crate::config::TrainError;
use ns_data::TokenBatch;

#[derive(Default)]
pub(crate) struct Window {
    pub(crate) samples: usize,
    pub(crate) tokens: usize,
    pub(crate) non_pad: usize,
    pub(crate) supervised: usize,
    active: usize,
}

impl Window {
    pub(crate) fn inspect(
        batches: &[TokenBatch],
        vocab_size: usize,
        max_seq_len: usize,
    ) -> Result<Self, TrainError> {
        let mut w = Self::default();
        for (i, b) in batches.iter().enumerate() {
            b.validate()
                .map_err(|e| TrainError::Config(format!("invalid microbatch {i}: {e}")))?;
            if b.seq_len > max_seq_len {
                return Err(TrainError::Config(format!(
                    "microbatch {i}: sequence length {} exceeds capacity {max_seq_len}",
                    b.seq_len
                )));
            }
            if b.input_ids.iter().any(|&id| id as usize >= vocab_size)
                || b.targets
                    .iter()
                    .any(|&id| id != -100 && id as usize >= vocab_size)
            {
                return Err(TrainError::Config(format!(
                    "microbatch {i}: input or target outside vocabulary {vocab_size}"
                )));
            }
            let add = |a: usize, n: usize| {
                a.checked_add(n)
                    .ok_or_else(|| TrainError::Config("accumulation window size overflow".into()))
            };
            w.samples = add(w.samples, b.bsz)?;
            w.tokens = add(w.tokens, b.all_tokens)?;
            w.non_pad = add(w.non_pad, b.non_pad_tokens)?;
            w.supervised = add(w.supervised, b.supervised_tokens)?;
            w.active = add(w.active, usize::from(b.supervised_tokens != 0))?;
        }
        Ok(w)
    }

    pub(crate) fn gradient_scale(&self, scale: f32, valid: usize, global: bool) -> f32 {
        if self.supervised == 0 || valid == 0 {
            return 0.0;
        }
        let denom = if global {
            self.supervised as f64
        } else {
            // Do not multiply usize values: a long/heterogeneous window can overflow.
            (valid as f64) * (self.active as f64)
        };
        (f64::from(scale) / denom) as f32
    }
}
