//! Decoupled token sampling engine (`ns-sampling`).
//!
//! Features:
//! - Zero-heap-allocation decode sampling via preallocated `SamplingWorkspace`
//! - Greedy, Temperature, Top-K, Top-P (nucleus), Min-P
//! - Repetition, Frequency, and Presence penalties + No-repeat n-gram blocking
//! - Deterministic seeded XorShift64* RNG
//! - Log-probability extraction and UTF-8 safe streaming stop sequence detection

pub mod reasoning;
pub mod verification;

use ns_core::GenerationConfig;

/// Deterministic XorShift64* pseudo-random number generator (exact match with RustAI RNG).
#[derive(Debug, Clone)]
pub struct SamplerRng {
    state: u64,
}

impl SamplerRng {
    /// Creates a new RNG seeded with `seed` (0 remapped to Weyl constant).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Generates next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Generates uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Output of sampling one token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleOutput {
    pub token_id: u32,
    pub logprob: Option<f32>,
}

/// Preallocated reusable buffers enabling zero heap allocations inside the sampling hot loop.
#[derive(Debug, Clone)]
pub struct SamplingWorkspace {
    scores: Vec<f32>,
    candidates: Vec<(usize, f32)>,
    seen_epoch: Vec<u32>,
    count_epoch: Vec<u32>,
    counts: Vec<u32>,
    touched: Vec<usize>,
    epoch: u32,
}

impl SamplingWorkspace {
    /// Allocates workspace sized for `vocab_size` once before generation begins.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            scores: vec![0.0; vocab_size],
            candidates: Vec::with_capacity(vocab_size),
            seen_epoch: vec![0; vocab_size],
            count_epoch: vec![0; vocab_size],
            counts: vec![0; vocab_size],
            touched: Vec::with_capacity(256),
            epoch: 1,
        }
    }

    /// Current buffer payload via actual vector capacities; excludes Vec metadata.
    /// The touched-index buffer may grow after construction.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.scores.capacity() * std::mem::size_of::<f32>()
            + self.candidates.capacity() * std::mem::size_of::<(usize, f32)>()
            + self.seen_epoch.capacity() * std::mem::size_of::<u32>()
            + self.count_epoch.capacity() * std::mem::size_of::<u32>()
            + self.counts.capacity() * std::mem::size_of::<u32>()
            + self.touched.capacity() * std::mem::size_of::<usize>()
    }

    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.count_epoch.fill(0);
            self.epoch = 1;
        }
    }

    fn ensure_vocab(&mut self, vocab_size: usize) {
        if self.scores.len() != vocab_size {
            self.scores.resize(vocab_size, 0.0);
            self.seen_epoch.resize(vocab_size, 0);
            self.count_epoch.resize(vocab_size, 0);
            self.counts.resize(vocab_size, 0);
        }
        if self.candidates.capacity() < vocab_size {
            self.candidates
                .reserve(vocab_size - self.candidates.capacity());
        }
    }

    /// Samples the next token ID from `logits` with zero heap allocations after warmup.
    /// Falls back to token `0` if no finite candidate remains; callers that must reject
    /// empty/non-finite distributions should use [`Self::try_sample`].
    pub fn sample(
        &mut self,
        logits: &[f32],
        recent_tokens: &[u32],
        generated_tokens: &[u32],
        cfg: &GenerationConfig,
        rng: &mut SamplerRng,
    ) -> SampleOutput {
        self.try_sample(logits, recent_tokens, generated_tokens, cfg, rng)
            .unwrap_or(SampleOutput {
                token_id: 0,
                logprob: None,
            })
    }

    /// Samples the next token ID from `logits`, returning `None` if no finite candidate remains.
    pub fn try_sample(
        &mut self,
        logits: &[f32],
        recent_tokens: &[u32],
        generated_tokens: &[u32],
        cfg: &GenerationConfig,
        rng: &mut SamplerRng,
    ) -> Option<SampleOutput> {
        let vocab_size = logits.len();
        if vocab_size == 0 {
            return None;
        }

        self.ensure_vocab(vocab_size);
        self.scores.copy_from_slice(logits);
        self.bump_epoch();
        let cur_epoch = self.epoch;

        // 1. Multiplicative repetition penalty on recent window (last 128 tokens)
        if (cfg.repetition_penalty - 1.0).abs() > 1e-6 {
            let start = recent_tokens.len().saturating_sub(128);
            for &tok in &recent_tokens[start..] {
                let idx = tok as usize;
                if idx < vocab_size && self.seen_epoch[idx] != cur_epoch {
                    self.seen_epoch[idx] = cur_epoch;
                    let s = &mut self.scores[idx];
                    if *s > 0.0 {
                        *s /= cfg.repetition_penalty;
                    } else {
                        *s *= cfg.repetition_penalty;
                    }
                }
            }
        }

        // 2. Additive frequency & presence penalties on generated tokens
        if (cfg.frequency_penalty.abs() > 1e-6 || cfg.presence_penalty.abs() > 1e-6)
            && !generated_tokens.is_empty()
        {
            self.touched.clear();
            for &tok in generated_tokens {
                let idx = tok as usize;
                if idx < vocab_size {
                    if self.count_epoch[idx] != cur_epoch {
                        self.count_epoch[idx] = cur_epoch;
                        self.counts[idx] = 1;
                        self.touched.push(idx);
                    } else {
                        self.counts[idx] += 1;
                    }
                }
            }
            for &idx in &self.touched {
                let cnt = self.counts[idx] as f32;
                self.scores[idx] -= cfg.presence_penalty + cfg.frequency_penalty * cnt;
            }
        }

        // 3. No-repeat n-gram blocking on generated tokens
        if cfg.no_repeat_ngram >= 2 && generated_tokens.len() + 1 >= cfg.no_repeat_ngram {
            let n = cfg.no_repeat_ngram;
            let prefix = &generated_tokens[generated_tokens.len() - (n - 1)..];
            for w in generated_tokens.windows(n) {
                if &w[..n - 1] == prefix {
                    let banned = w[n - 1] as usize;
                    if banned < vocab_size {
                        self.scores[banned] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        // 4. Greedy fast path
        if cfg.temperature <= 0.0 {
            let mut best: Option<(usize, f32)> = None;
            for (i, &v) in self.scores.iter().enumerate() {
                if v.is_finite() && best.is_none_or(|(_, best_val)| v > best_val) {
                    best = Some((i, v));
                }
            }
            let (best_id, best_val) = best?;
            let logprob = if cfg.return_logprobs {
                Some(greedy_logprob(&self.scores, best_val))
            } else {
                None
            };
            return Some(SampleOutput {
                token_id: best_id as u32,
                logprob,
            });
        }

        // 5. Positive temperature preserves order. Select on original finite
        // logits so scaling cannot overflow or collapse distinct candidates.
        self.candidates.clear();
        for (i, &s) in self.scores.iter().enumerate() {
            if s.is_finite() {
                self.candidates.push((i, s));
            }
        }
        if self.candidates.is_empty() {
            return None;
        }

        // 6. Top-K selection: partial select when k < n, then in-place unstable sort (0 heap allocs!)
        let cmp_desc = |a: &(usize, f32), b: &(usize, f32)| {
            if a.1 == b.1 {
                // In particular -0.0 and +0.0 tie just as in greedy selection.
                a.0.cmp(&b.0)
            } else {
                b.1.total_cmp(&a.1)
            }
        };
        if cfg.top_k > 0 && cfg.top_k < self.candidates.len() {
            let k = cfg.top_k;
            self.candidates.select_nth_unstable_by(k - 1, cmp_desc);
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(cmp_desc);

        // At the exact min-p endpoint, filter in logit space before
        // exponentiation can round distinct probabilities to the same f32.
        if cfg.min_p == 1.0 {
            let best = self.candidates[0].1;
            let cut = self
                .candidates
                .iter()
                .position(|(_, score)| *score != best)
                .unwrap_or(self.candidates.len());
            self.candidates.truncate(cut);
        }

        // 7. Numerically stable softmax over candidates
        let max_logit = f64::from(self.candidates[0].1);
        let inv_temp = 1.0 / f64::from(cfg.temperature);
        let mut sum = 0.0f32;
        for &mut (_, ref mut val) in &mut self.candidates {
            // In f64, even opposite f32 extremes and a subnormal temperature
            // have finite centered scaled logits. Underflow to zero mass is OK.
            let centered = (f64::from(*val) - max_logit) * inv_temp;
            *val = (centered as f32).exp();
            sum += *val;
        }
        let inv_sum = 1.0f32 / sum;
        for &mut (_, ref mut p) in &mut self.candidates {
            *p *= inv_sum;
        }

        // 8. Min-P is a fraction of the highest probability. The exact
        // endpoint at 1.0 was handled before softmax. Zero disables it.
        if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
            let thresh = self.candidates[0].1 * cfg.min_p;
            let cut = self
                .candidates
                .iter()
                .position(|(_, p)| *p < thresh)
                .unwrap_or(self.candidates.len())
                .max(1);
            self.candidates.truncate(cut);
            let renorm: f32 = self.candidates.iter().map(|(_, p)| *p).sum();
            let inv_renorm = 1.0f32 / renorm;
            for &mut (_, ref mut p) in &mut self.candidates {
                *p *= inv_renorm;
            }
        }

        // 9. Top-P (nucleus) filtering
        if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cut = self.candidates.len();
            for (i, &(_, p)) in self.candidates.iter().enumerate() {
                cum += p;
                if cum >= cfg.top_p {
                    cut = i + 1;
                    break;
                }
            }
            self.candidates.truncate(cut.max(1));
            let renorm: f32 = self.candidates.iter().map(|(_, p)| *p).sum();
            let inv_renorm = 1.0f32 / renorm;
            for &mut (_, ref mut p) in &mut self.candidates {
                *p *= inv_renorm;
            }
        }

        // 10. Draw from CDF
        let r = rng.next_f32();
        let mut cdf = 0.0f32;
        let mut chosen = self.candidates.last().copied().unwrap_or((0, 1.0));
        for &(id, p) in &self.candidates {
            cdf += p;
            if r <= cdf {
                chosen = (id, p);
                break;
            }
        }
        let logprob = if cfg.return_logprobs {
            Some(chosen.1.max(f32::MIN_POSITIVE).ln())
        } else {
            None
        };
        Some(SampleOutput {
            token_id: chosen.0 as u32,
            logprob,
        })
    }
}

fn greedy_logprob(scores: &[f32], best_val: f32) -> f32 {
    if !best_val.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut sum_exp = 0.0f32;
    for &v in scores {
        if v.is_finite() {
            sum_exp += (v - best_val).exp();
        }
    }
    // The chosen logit equals best_val: its centered score is exactly zero.
    // Adding the (small) logarithm to the uncentered score would lose it.
    -sum_exp.ln()
}

/// Streaming stop-sequence detector that buffers only the tail needed to prevent emitting
/// a stop sequence prematurely, preserving UTF-8 character boundaries.
#[derive(Debug, Clone)]
pub struct StopSequenceFilter {
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    full_text: String,
    emitted_len: usize,
}

impl StopSequenceFilter {
    /// Creates a new filter for `stop_sequences`.
    #[must_use]
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let max_stop_len = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.len())
            .max()
            .unwrap_or(0);
        Self {
            stop_sequences,
            max_stop_len,
            full_text: String::new(),
            emitted_len: 0,
        }
    }

    /// Feeds newly decoded UTF-8 text and returns `(delta_to_emit, matched_stop_sequence)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if !piece.is_empty() {
            self.full_text.push_str(piece);
        }
        if self.max_stop_len == 0 {
            if self.full_text.len() > self.emitted_len {
                let delta = self.full_text[self.emitted_len..].to_string();
                self.emitted_len = self.full_text.len();
                return (delta, false);
            }
            return (String::new(), false);
        }

        let mut hit_pos: Option<usize> = None;
        for seq in &self.stop_sequences {
            if !seq.is_empty()
                && let Some(idx) = self.full_text.find(seq.as_str())
            {
                hit_pos = Some(hit_pos.map_or(idx, |cur| cur.min(idx)));
            }
        }
        if let Some(cut) = hit_pos {
            let delta = if cut > self.emitted_len {
                self.full_text[self.emitted_len..cut].to_string()
            } else {
                String::new()
            };
            self.full_text.truncate(cut);
            self.emitted_len = self.full_text.len();
            return (delta, true);
        }

        let mut safe_end = self.full_text.len().saturating_sub(self.max_stop_len);
        while safe_end > self.emitted_len && !self.full_text.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        if safe_end > self.emitted_len {
            let delta = self.full_text[self.emitted_len..safe_end].to_string();
            self.emitted_len = safe_end;
            (delta, false)
        } else {
            (String::new(), false)
        }
    }

    /// Flushes remaining buffered tail when generation ends without a stop sequence hit.
    pub fn finish(&mut self) -> String {
        if self.full_text.len() > self.emitted_len {
            let delta = self.full_text[self.emitted_len..].to_string();
            self.emitted_len = self.full_text.len();
            delta
        } else {
            String::new()
        }
    }

    /// Returns accumulated output text (excluding any matched stop sequence).
    #[must_use]
    pub fn text(&self) -> &str {
        &self.full_text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_determinism() {
        let logits = [0.1f32, 2.5, 1.9, -0.4, 2.4];
        let mut ws = SamplingWorkspace::new(logits.len());
        let mut rng1 = SamplerRng::new(123);
        let mut rng2 = SamplerRng::new(123);

        let greedy = GenerationConfig::greedy(10);
        let out = ws.sample(&logits, &[], &[], &greedy, &mut rng1);
        assert_eq!(out.token_id, 1);

        let mut stoch = GenerationConfig::chat();
        stoch.temperature = 0.8;
        stoch.return_logprobs = true;
        let a = ws.sample(&logits, &[1], &[1], &stoch, &mut rng1);
        let b = ws.sample(&logits, &[1], &[1], &stoch, &mut rng2);
        assert_eq!(a.token_id, b.token_id);
        assert!(a.logprob.unwrap().is_finite());
    }

    #[test]
    fn no_repeat_ngram_blocks_loop() {
        let logits = [0.0f32, 10.0, 1.0, 0.0];
        let mut ws = SamplingWorkspace::new(4);
        let mut rng = SamplerRng::new(1);
        let mut cfg = GenerationConfig::greedy(10);
        cfg.no_repeat_ngram = 3;
        // Sequence [0, 2, 1, 0, 2] has prefix [0, 2], which previously led to 1 -> must ban 1!
        let out = ws.sample(&logits, &[], &[0, 2, 1, 0, 2], &cfg, &mut rng);
        assert_eq!(out.token_id, 2);
    }

    #[test]
    fn stop_sequence_filter_cuts_cleanly_with_cyrillic() {
        let mut f = StopSequenceFilter::new(vec!["\nПользователь:".into()]);
        let mut streamed = String::new();
        for piece in ["Привет", "!\nПольз", "ователь: тест"] {
            let (d, stopped) = f.push(piece);
            streamed.push_str(&d);
            if stopped {
                break;
            }
        }
        assert_eq!(streamed, "Привет!");
        assert_eq!(f.text(), "Привет!");
    }

    #[test]
    fn try_sample_rejects_all_nonfinite_and_ignores_pos_inf_in_greedy() {
        let mut ws = SamplingWorkspace::new(4);
        let mut rng = SamplerRng::new(7);
        let greedy = GenerationConfig::greedy(4);
        let mut stoch = GenerationConfig::chat();
        stoch.temperature = 0.8;

        for bad in [
            [f32::NAN; 4],
            [f32::NEG_INFINITY; 4],
            [f32::INFINITY; 4],
            [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::NAN],
        ] {
            assert!(ws.try_sample(&bad, &[], &[], &greedy, &mut rng).is_none());
            assert!(ws.try_sample(&bad, &[], &[], &stoch, &mut rng).is_none());
        }
        let mixed = [f32::INFINITY, -2.0, 1.5, f32::NAN];
        assert_eq!(
            ws.try_sample(&mixed, &[], &[], &greedy, &mut rng)
                .unwrap()
                .token_id,
            2
        );
    }
}
