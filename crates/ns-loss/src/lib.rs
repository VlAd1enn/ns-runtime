//! Loss functions (`ns-loss`) for Neural Systems ML:
//! - [`CrossEntropyLoss`], [`NllLoss`], [`MseLoss`], [`BceWithLogitsLoss`]
//! - [`AssistantSftLoss`] with exact supervised-token counting for gradient accumulation
//! - [`FusedChunkedLinearCrossEntropy`] computing LM-head projection + Cross-Entropy forward &
//!   backward in token chunks WITHOUT materializing the `[B, S, V]` logits tensor!

use ns_autograd::{AutogradError, GradTensor};

/// Loss reduction strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    #[default]
    Mean,
    Sum,
}

/// Cross-Entropy Loss supporting `ignore_index` (default `-100`), label smoothing, and reduction.
#[derive(Debug, Clone, Copy)]
pub struct CrossEntropyLoss {
    pub ignore_index: i64,
    pub label_smoothing: f32,
    pub reduction: Reduction,
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self {
            ignore_index: -100,
            label_smoothing: 0.0,
            reduction: Reduction::Mean,
        }
    }
}

impl CrossEntropyLoss {
    #[must_use]
    pub const fn new(ignore_index: i64, label_smoothing: f32, reduction: Reduction) -> Self {
        Self {
            ignore_index,
            label_smoothing,
            reduction,
        }
    }

    pub fn forward(
        &self,
        logits: &GradTensor,
        targets: &[i64],
    ) -> Result<(GradTensor, usize), AutogradError> {
        let valid = targets.iter().filter(|&&t| t != self.ignore_index).count();
        let loss = GradTensor::cross_entropy(
            logits,
            targets,
            self.ignore_index,
            self.label_smoothing,
            matches!(self.reduction, Reduction::Sum),
        )?;
        Ok((loss, valid))
    }
}

/// Negative Log-Likelihood loss over log-probabilities (`[N, C]` or `[B, S, C]`).
#[derive(Debug, Clone, Copy)]
pub struct NllLoss {
    pub ignore_index: i64,
    pub reduction: Reduction,
}

impl Default for NllLoss {
    fn default() -> Self {
        Self {
            ignore_index: -100,
            reduction: Reduction::Mean,
        }
    }
}

impl NllLoss {
    pub fn forward(
        &self,
        log_probs: &GradTensor,
        targets: &[i64],
    ) -> Result<(GradTensor, usize), AutogradError> {
        let shape = log_probs.shape();
        if shape.len() < 2 {
            return Err(AutogradError::ShapeMismatch(format!(
                "NllLoss expects rank >= 2, got {shape:?}"
            )));
        }
        let classes = *shape.last().unwrap();
        if classes == 0 {
            return Err(AutogradError::ShapeMismatch(
                "NllLoss requires a nonzero class dimension".into(),
            ));
        }
        let rows = log_probs.numel() / classes;
        if targets.len() != rows {
            return Err(AutogradError::ShapeMismatch(format!(
                "NllLoss targets {} != rows {rows}",
                targets.len()
            )));
        }
        let flat = log_probs.reshape(vec![log_probs.numel()])?;
        // Gather only scored targets. A dense multiplication mask would
        // evaluate 0 * -infinity on valid zero-probability classes and
        // contaminate otherwise finite NLL, including entirely ignored rows.
        let mut indices = Vec::with_capacity(rows);
        for (r, &t) in targets.iter().enumerate() {
            if t == self.ignore_index {
                continue;
            }
            let Ok(column) = usize::try_from(t) else {
                return Err(AutogradError::InvalidArgument(format!(
                    "NllLoss target {t} out of range [0, {classes})"
                )));
            };
            if column >= classes {
                return Err(AutogradError::InvalidArgument(format!(
                    "NllLoss target {t} out of range [0, {classes})"
                )));
            }
            indices.push(r * classes + column);
        }
        let valid = indices.len();
        let selected = flat.gather(0, &[valid], &indices)?.neg();
        // Empty gather + sum/mean stays connected to the graph: backward
        // scatter has no indices and yields an exactly zero input gradient.
        let loss = match self.reduction {
            Reduction::Sum => selected.sum_all(),
            Reduction::Mean => selected.mean_all(),
        };
        Ok((loss, valid))
    }
}

/// Mean Squared Error loss (`(pred - target)^2`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MseLoss {
    pub reduction: Reduction,
}

impl MseLoss {
    #[must_use]
    pub const fn new(reduction: Reduction) -> Self {
        Self { reduction }
    }

    pub fn forward(
        &self,
        pred: &GradTensor,
        target: &GradTensor,
    ) -> Result<GradTensor, AutogradError> {
        let diff = pred.sub(target)?;
        let sq = diff.mul(&diff)?;
        Ok(match self.reduction {
            Reduction::Mean => sq.mean_all(),
            Reduction::Sum => sq.sum_all(),
        })
    }
}

/// Numerically stable Binary Cross-Entropy with Logits:
/// `max(x, 0) - x * y + log(1 + exp(-|x|))`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BceWithLogitsLoss {
    pub reduction: Reduction,
}

impl BceWithLogitsLoss {
    pub fn forward(
        &self,
        logits: &GradTensor,
        targets: &GradTensor,
    ) -> Result<GradTensor, AutogradError> {
        if logits.shape() != targets.shape() {
            return Err(AutogradError::ShapeMismatch(format!(
                "BceWithLogits shape mismatch: {:?} vs {:?}",
                logits.shape(),
                targets.shape()
            )));
        }
        // Select the nonnegative branch even at signed zero. Differentiating
        // independent ReLUs would assign zero derivatives to both max(x,0)
        // and |x| at x=0, incorrectly losing BCE's +1/2 derivative.
        // These piecewise masks are detached; both smooth BCE branches have
        // the same derivative at the boundary.
        let signs: Vec<f32> = logits
            .data_vec()
            .iter()
            .map(|&x| if x < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let positive: Vec<f32> = signs.iter().map(|&s| (s + 1.0) * 0.5).collect();
        let sign = logits.graph().tensor(logits.shape(), signs, false)?;
        let nonnegative = logits.graph().tensor(logits.shape(), positive, false)?;
        let pos = logits.mul(&nonnegative)?;
        let abs_x = logits.mul(&sign)?;
        let term_xy = logits.mul(targets)?;
        let log_term = abs_x.neg().exp().add_scalar(1.0).log();
        let per_elem = pos.sub(&term_xy)?.add(&log_term)?;
        Ok(match self.reduction {
            Reduction::Mean => per_elem.mean_all(),
            Reduction::Sum => per_elem.sum_all(),
        })
    }
}

/// Causal / Assistant-only SFT loss returning `(sum_loss, mean_loss_value, valid_token_count)`
/// so gradient accumulation divides strictly by total supervised tokens across the entire window!
#[derive(Debug, Clone, Copy)]
pub struct AssistantSftLoss {
    pub ignore_index: i64,
    pub label_smoothing: f32,
}

impl Default for AssistantSftLoss {
    fn default() -> Self {
        Self {
            ignore_index: -100,
            label_smoothing: 0.0,
        }
    }
}

impl AssistantSftLoss {
    /// Evaluates sum-reduced loss over non-ignored targets so multi-microbatch accumulation
    /// can normalize strictly by total supervised tokens across all microbatches!
    pub fn forward_sum(
        &self,
        logits: &GradTensor,
        targets: &[i64],
    ) -> Result<(GradTensor, usize), AutogradError> {
        let ce = CrossEntropyLoss::new(self.ignore_index, self.label_smoothing, Reduction::Sum);
        ce.forward(logits, targets)
    }
}

/// Result of [`FusedChunkedLinearCrossEntropy::forward_and_backward`].
#[derive(Debug, Clone)]
pub struct ChunkedCeOutput {
    /// Exact scalar loss (mean or sum over valid targets).
    pub loss: f32,
    /// Number of non-ignored target tokens.
    pub valid_tokens: usize,
    /// Analytical gradient w.r.t. `hidden` (`[N, D]`).
    pub grad_hidden: Vec<f32>,
    /// Analytical gradient w.r.t. `lm_head_weight` (`[V, D]`).
    pub grad_weight: Vec<f32>,
}

/// Memory-efficient **Fused Chunked Linear Cross-Entropy**.
///
/// Computes `logits = hidden @ lm_head^T` and `CrossEntropy(logits, targets)` in chunks of
/// `chunk_size` tokens, immediately producing exact analytical `grad_hidden` and `grad_weight`
/// while holding only `[chunk_size, vocab]` floats in memory instead of `[B * S, vocab]`!
#[derive(Debug, Clone, Copy)]
pub struct FusedChunkedLinearCrossEntropy {
    pub chunk_size: usize,
    pub ignore_index: i64,
    pub label_smoothing: f32,
    pub sum_reduction: bool,
}

impl Default for FusedChunkedLinearCrossEntropy {
    fn default() -> Self {
        Self {
            chunk_size: 128,
            ignore_index: -100,
            label_smoothing: 0.0,
            sum_reduction: false,
        }
    }
}

impl FusedChunkedLinearCrossEntropy {
    #[must_use]
    pub fn new(
        chunk_size: usize,
        ignore_index: i64,
        label_smoothing: f32,
        sum_reduction: bool,
    ) -> Self {
        Self {
            chunk_size: chunk_size.max(1),
            ignore_index,
            label_smoothing,
            sum_reduction,
        }
    }

    /// Computes exact forward loss and backward gradients `(grad_hidden, grad_weight)` on CPU
    /// without ever allocating `[N, V]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_backward(
        &self,
        hidden: &[f32],
        lm_weight: &[f32],
        n_tokens: usize,
        d_model: usize,
        vocab_size: usize,
        targets: &[i64],
        grad_scale: f32,
    ) -> Result<ChunkedCeOutput, AutogradError> {
        if self.chunk_size == 0 || d_model == 0 || vocab_size == 0 {
            return Err(AutogradError::InvalidArgument(
                "chunked CE requires nonzero chunk, model width and vocabulary".into(),
            ));
        }
        let hidden_len = n_tokens.checked_mul(d_model).ok_or_else(|| {
            AutogradError::ShapeMismatch("chunked CE hidden extent overflow".into())
        })?;
        let weight_len = vocab_size.checked_mul(d_model).ok_or_else(|| {
            AutogradError::ShapeMismatch("chunked CE weight extent overflow".into())
        })?;
        if hidden.len() != hidden_len {
            return Err(AutogradError::ShapeMismatch(format!(
                "hidden len {} != {n_tokens}*{d_model}",
                hidden.len()
            )));
        }
        if lm_weight.len() != weight_len {
            return Err(AutogradError::ShapeMismatch(format!(
                "lm_weight len {} != {vocab_size}*{d_model}",
                lm_weight.len()
            )));
        }
        if targets.len() != n_tokens {
            return Err(AutogradError::ShapeMismatch(format!(
                "targets len {} != n_tokens {n_tokens}",
                targets.len()
            )));
        }

        let valid_tokens = targets.iter().filter(|&&t| t != self.ignore_index).count();
        // Validate targets and chunk extent before allocating gradient buffers.
        if let Some(&tgt) = targets
            .iter()
            .find(|&&t| t != self.ignore_index && (t < 0 || (t as usize) >= vocab_size))
        {
            return Err(AutogradError::InvalidArgument(format!(
                "chunked CE target {tgt} out of bounds [0, {vocab_size})"
            )));
        }
        let chunk_len = self
            .chunk_size
            .min(n_tokens)
            .checked_mul(vocab_size)
            .ok_or_else(|| {
                AutogradError::ShapeMismatch("chunked CE logits extent overflow".into())
            })?;
        let mut grad_hidden = vec![0.0f32; hidden_len];
        let mut grad_weight = vec![0.0f32; weight_len];
        if valid_tokens == 0 {
            return Ok(ChunkedCeOutput {
                loss: 0.0,
                valid_tokens: 0,
                grad_hidden,
                grad_weight,
            });
        }

        let divisor = if self.sum_reduction {
            1.0f64
        } else {
            valid_tokens as f64
        };
        let eff_scale = f64::from(grad_scale) / divisor;
        let eps = f64::from(self.label_smoothing.clamp(0.0, 0.999));

        let mut total_loss = 0.0f64;
        let mut chunk_logits = vec![0.0f32; chunk_len];

        let mut start = 0usize;
        while start < n_tokens {
            let end = start.saturating_add(self.chunk_size).min(n_tokens);
            let c_len = end - start;

            // 1. Forward GEMM for chunk: logits_c [c_len, V] = hidden[start..end, D] @ lm_weight[V, D]^T
            for i in 0..c_len {
                let tok_idx = start + i;
                if targets[tok_idx] == self.ignore_index {
                    continue;
                }
                let h_row = &hidden[tok_idx * d_model..(tok_idx + 1) * d_model];
                let l_row = &mut chunk_logits[i * vocab_size..(i + 1) * vocab_size];
                for v in 0..vocab_size {
                    let w_row = &lm_weight[v * d_model..(v + 1) * d_model];
                    let mut acc = 0.0f32;
                    for d in 0..d_model {
                        acc += h_row[d] * w_row[d];
                    }
                    l_row[v] = acc;
                }
            }

            // 2. Softmax + Loss + d_logits in-place inside `chunk_logits`
            for i in 0..c_len {
                let tok_idx = start + i;
                let tgt = targets[tok_idx];
                if tgt == self.ignore_index {
                    continue;
                }
                if tgt < 0 || (tgt as usize) >= vocab_size {
                    return Err(AutogradError::InvalidArgument(format!(
                        "chunked CE target {tgt} out of bounds [0, {vocab_size})"
                    )));
                }
                let l_row = &mut chunk_logits[i * vocab_size..(i + 1) * vocab_size];
                let mx = l_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f64;
                for &v in l_row.iter() {
                    sum_exp += (f64::from(v) - f64::from(mx)).exp();
                }
                // Center logits before applying the normalizer, including in
                // the fused gradient; restoring a huge offset erases log_sum.
                let log_sum = sum_exp.ln();
                let log_p = |v: f32| (f64::from(v) - f64::from(mx)) - log_sum;
                let nll = -log_p(l_row[tgt as usize]);
                if eps > 0.0 {
                    let mean_lp =
                        l_row.iter().copied().map(log_p).sum::<f64>() / (vocab_size as f64);
                    total_loss += (1.0 - eps) * nll - eps * mean_lp;
                } else {
                    total_loss += nll;
                }

                // Replace logits row with d_logits row
                let smooth_sub = eps / (vocab_size as f64);
                for (v, slot) in l_row.iter_mut().enumerate() {
                    let prob = log_p(*slot).exp();
                    let mut g = prob - smooth_sub;
                    if v == tgt as usize {
                        g -= 1.0 - eps;
                    }
                    *slot = (g * eff_scale) as f32;
                }

                // 3. Accumulate d_hidden[tok_idx] += d_logits_row @ lm_weight
                //    and        d_weight[v]      += d_logits_row[v] * hidden[tok_idx]
                let h_row = &hidden[tok_idx * d_model..(tok_idx + 1) * d_model];
                let gh_row = &mut grad_hidden[tok_idx * d_model..(tok_idx + 1) * d_model];
                for (v, &dl) in l_row.iter().enumerate() {
                    if dl == 0.0 {
                        continue;
                    }
                    let w_row = &lm_weight[v * d_model..(v + 1) * d_model];
                    let gw_row = &mut grad_weight[v * d_model..(v + 1) * d_model];
                    for d in 0..d_model {
                        gh_row[d] += dl * w_row[d];
                        gw_row[d] += dl * h_row[d];
                    }
                }
            }

            start = end;
        }

        Ok(ChunkedCeOutput {
            loss: (total_loss / divisor) as f32,
            valid_tokens,
            grad_hidden,
            grad_weight,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ns_autograd::{GradCheckConfig, Graph, check_gradients};

    #[test]
    fn fused_chunked_linear_ce_exact_parity_with_standard_autograd() {
        let n = 10usize;
        let d = 6usize;
        let v = 13usize;
        let h_data: Vec<f32> = (0..n * d)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.8)
            .collect();
        let w_data: Vec<f32> = (0..v * d)
            .map(|i| ((i as f32 * 0.53).cos()) * 0.5)
            .collect();
        let targets = vec![2i64, -100, 12, 0, 7, -100, 5, 11, 3, 1];

        for (ls, sum_red, chunk) in [(0.0, false, 3), (0.1, false, 4), (0.0, true, 2)] {
            // Standard autograd: logits = hidden @ W^T, loss = CE(logits, targets)
            let g = Graph::new();
            let th = g.tensor(vec![n, d], h_data.clone(), true).unwrap();
            let tw = g.tensor(vec![v, d], w_data.clone(), true).unwrap();
            let logits = th.linear(&tw, None).unwrap();
            let (loss_t, valid) = CrossEntropyLoss::new(
                -100,
                ls,
                if sum_red {
                    Reduction::Sum
                } else {
                    Reduction::Mean
                },
            )
            .forward(&logits, &targets)
            .unwrap();
            let grads = loss_t.backward().unwrap();
            let gh_ref = grads.get(th.id).unwrap();
            let gw_ref = grads.get(tw.id).unwrap();

            // Fused chunked linear CE
            let fused = FusedChunkedLinearCrossEntropy::new(chunk, -100, ls, sum_red);
            let out = fused
                .forward_and_backward(&h_data, &w_data, n, d, v, &targets, 1.0)
                .unwrap();

            assert_eq!(out.valid_tokens, valid);
            assert!(
                (out.loss - loss_t.item().unwrap()).abs() < 1e-5,
                "loss mismatch: {} vs {}",
                out.loss,
                loss_t.item().unwrap()
            );
            let max_gh = out
                .grad_hidden
                .iter()
                .zip(gh_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_gw = out
                .grad_weight
                .iter()
                .zip(gw_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_gh < 1e-5, "grad_hidden max err {max_gh}");
            assert!(max_gw < 1e-5, "grad_weight max err {max_gw}");
        }
    }

    #[test]
    fn mse_nll_bce_gradchecks() {
        let cfg = GradCheckConfig::default();
        let x: Vec<f32> = (0..12).map(|i| -0.9 + 0.17 * i as f32).collect();
        let y: Vec<f32> = (0..12)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();

        let rep_mse = check_gradients(&[(vec![3, 4], x.clone())], cfg, |g, ins| {
            let ty = g.tensor(vec![3, 4], y.clone(), false)?;
            MseLoss::default().forward(&ins[0], &ty)
        })
        .unwrap();
        assert!(
            rep_mse.passed,
            "MSE gradcheck failed: {}",
            rep_mse.worst_detail
        );

        let rep_bce = check_gradients(&[(vec![3, 4], x.clone())], cfg, |g, ins| {
            let ty = g.tensor(vec![3, 4], y.clone(), false)?;
            BceWithLogitsLoss::default().forward(&ins[0], &ty)
        })
        .unwrap();
        assert!(
            rep_bce.passed,
            "BCE gradcheck failed: {}",
            rep_bce.worst_detail
        );

        let rep_nll = check_gradients(&[(vec![3, 4], x)], cfg, |_g, ins| {
            let lp = ins[0].log_softmax(1)?;
            let (loss, _) = NllLoss::default().forward(&lp, &[2, -100, 0])?;
            Ok(loss)
        })
        .unwrap();
        assert!(
            rep_nll.passed,
            "NLL gradcheck failed: {}",
            rep_nll.worst_detail
        );
    }
}

/// Group-relative policy optimization and deterministic-verdict rewards.
pub mod grpo;

/// Stable direct preference optimization and bounded rejection sampling.
pub mod preference;
