//! CPU reference objective for group-relative policy optimization with verifiable rewards.
//!
//! Each call handles rollouts for **one prompt**; old/reference log probabilities and
//! scalar rewards are detached. Only the sampled response token's log probability
//! is required, not the full vocabulary. The loss is the mean over completions of
//! their mean unmasked-token losses (unequal lengths do not change completion weight).
//! This module does not generate rollouts or judge the truth of a response.

use ns_autograd::AutogradError;

/// One completion, including optional prompt/padding positions marked false.
#[derive(Debug, Clone, Copy)]
pub struct Completion<'a> {
    pub policy_logp: &'a [f32],
    pub old_logp: &'a [f32],
    pub reference_logp: Option<&'a [f32]>,
    pub response_mask: &'a [bool],
    pub reward: f32,
}

/// Map a deterministic external verifier's verdict to a binary RLVR reward.
#[must_use]
pub const fn verified_reward(passed: bool) -> f32 {
    if passed { 1.0 } else { 0.0 }
}

/// Clipped PPO surrogate around ratio 1 and optional sampled reverse-KL penalty.
#[derive(Debug, Clone, Copy)]
pub struct GrpoConfig {
    /// Symmetric clipping width in (0, 1).
    pub clip_epsilon: f32,
    /// Nonnegative coefficient of exp(ref - policy) - (ref - policy) - 1.
    pub kl_beta: f32,
    /// Floor on group population standard deviation for reward normalization.
    pub std_floor: f32,
}
impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            clip_epsilon: 0.2,
            kl_beta: 0.0,
            std_floor: 1e-6,
        }
    }
}

/// Resource bounds include prompt/padding positions; checked before allocating.
pub const MAX_GROUP_SIZE: usize = 4096;
pub const MAX_TOKEN_POSITIONS: usize = 1 << 20;

/// Analytical gradient is laid out in completion order, including zeros for masked
/// positions. For a graph tensor containing these sampled token log probabilities,
/// use `tensor.graph().backward_with_grad(&tensor, &out.grad_logp, false)`.
#[derive(Debug, Clone)]
pub struct GrpoOutput {
    pub loss: f64,
    pub advantages: Vec<f32>,
    pub grad_logp: Vec<f32>,
    pub scored_tokens: usize,
    /// Count of scored positions where clipping actually changed the surrogate.
    pub clipped_tokens: usize,
}

/// Group-level statistics before the optimizer update, not held-out metrics.
#[derive(Debug, Clone, Copy)]
pub struct GrpoDiagnostics {
    /// Mean of the supplied completion rewards (not a token-weighted mean).
    pub reward_mean: f64,
    /// Population standard deviation before applying the normalization floor.
    pub reward_std: f64,
    pub clipped_tokens: usize,
    /// Mean over completions of their mean unmasked sampled k3 terms
    /// exp(ref - policy) - (ref - policy) - 1, without the KL coefficient.
    /// This is not exact full-vocabulary KL. On replay, samples are from the
    /// stored behavior policy. None when reference scores were not measured
    /// for the whole group; absence of evidence must not be reported as zero.
    pub sampled_kl: Option<f64>,
}

fn invalid(message: &'static str) -> AutogradError {
    AutogradError::InvalidArgument(message.into())
}

impl GrpoConfig {
    /// Forward and analytical backward of the GRPO loss for one group.
    ///
    /// Rejects empty/fully masked completions, invalid configurations and
    /// non-representable results. NaN sentinels in masked positions are not read.
    /// If clipping is exactly on its boundary the unclipped subgradient is used.
    pub fn evaluate(&self, group: &[Completion<'_>]) -> Result<GrpoOutput, AutogradError> {
        self.evaluate_inner(group, false).map(|(out, _)| out)
    }

    /// As `evaluate`, also measure reference divergence when reference scores
    /// exist for every completion, even if the KL penalty is disabled.
    pub fn evaluate_with_diagnostics(
        &self,
        group: &[Completion<'_>],
    ) -> Result<(GrpoOutput, GrpoDiagnostics), AutogradError> {
        self.evaluate_inner(group, true)
    }

    fn evaluate_inner(
        &self,
        group: &[Completion<'_>],
        monitor_reference: bool,
    ) -> Result<(GrpoOutput, GrpoDiagnostics), AutogradError> {
        if !(self.clip_epsilon > 0.0
            && self.clip_epsilon < 1.0
            && self.kl_beta.is_finite()
            && self.kl_beta >= 0.0
            && self.std_floor.is_finite()
            && self.std_floor > 0.0)
        {
            return Err(invalid("invalid GRPO configuration"));
        }
        if !(2..=MAX_GROUP_SIZE).contains(&group.len()) {
            return Err(invalid(
                "GRPO needs 2..=MAX_GROUP_SIZE completions for one prompt",
            ));
        }
        let (mut npos, mut mean, mut m2) = (0usize, 0.0f64, 0.0f64);
        for (i, c) in group.iter().enumerate() {
            let n = c.policy_logp.len();
            npos = npos
                .checked_add(n)
                .filter(|&n| n <= MAX_TOKEN_POSITIONS)
                .ok_or_else(|| invalid("GRPO token budget exceeded"))?;
            if c.old_logp.len() != n
                || c.response_mask.len() != n
                || c.reference_logp.is_some_and(|r| r.len() != n)
            {
                return Err(AutogradError::ShapeMismatch(
                    "GRPO logp/mask lengths differ".into(),
                ));
            }
            if self.kl_beta > 0.0 && c.reference_logp.is_none() {
                return Err(invalid(
                    "GRPO KL penalty requires reference log probabilities",
                ));
            }
            if !c.reward.is_finite() {
                return Err(invalid("non-finite GRPO reward"));
            }
            let value = f64::from(c.reward);
            let d = value - mean;
            mean += d / (i + 1) as f64;
            m2 += d * (value - mean);
        }
        let g = group.len() as f64;
        let reward_std = (m2.max(0.0) / g).sqrt();
        let std = reward_std.max(f64::from(self.std_floor));
        let eps = f64::from(self.clip_epsilon);
        let log_lower = (-eps).ln_1p();
        let log_upper = eps.ln_1p();
        let beta = f64::from(self.kl_beta);
        let measure_kl =
            beta > 0.0 || (monitor_reference && group.iter().all(|c| c.reference_logp.is_some()));
        let mut sampled_kl = 0.0;
        let (mut loss, mut scored_tokens, mut clipped_tokens) = (0.0f64, 0usize, 0usize);
        let mut grad_logp = Vec::with_capacity(npos);
        let mut advantages = Vec::with_capacity(group.len());
        let lp = |x: f32| {
            if x.is_finite() && x <= 0.0 {
                Ok(f64::from(x))
            } else {
                Err(invalid("expected a finite nonpositive log probability"))
            }
        };
        for c in group {
            let valid = c.response_mask.iter().filter(|&&m| m).count();
            if valid == 0 {
                return Err(invalid("GRPO completion has no response tokens"));
            }
            scored_tokens += valid;
            let scale = 1.0 / (valid as f64 * g);
            let a = (f64::from(c.reward) - mean) / std;
            advantages.push(a as f32);
            for (i, &active) in c.response_mask.iter().enumerate() {
                if !active {
                    grad_logp.push(0.0);
                    continue;
                }
                let p = lp(c.policy_logp[i])?;
                let logr = p - lp(c.old_logp[i])?;
                // Compare in log space before exponentiation to avoid overflow
                // on a saturated favorable update. Clipping is sign-dependent.
                let (surrogate, d_surrogate) = if a == 0.0 {
                    (0.0, 0.0)
                } else if a > 0.0 && logr > log_upper {
                    clipped_tokens += 1;
                    ((1.0 + eps) * a, 0.0)
                } else if a < 0.0 && logr < log_lower {
                    clipped_tokens += 1;
                    ((1.0 - eps) * a, 0.0)
                } else {
                    let s = logr.exp() * a;
                    (s, s)
                };
                let (kl, d_kl) = if measure_kl {
                    let reference = c
                        .reference_logp
                        .ok_or_else(|| invalid("missing reference"))?;
                    let d = lp(reference[i])? - p;
                    let delta = d.exp_m1();
                    // expm1(d) - d loses the quadratic signal near equality.
                    let k3 = if d.abs() < 1e-4 {
                        d * d * (0.5 + d * (1.0 / 6.0 + d / 24.0))
                    } else {
                        delta - d
                    };
                    sampled_kl += k3 * scale;
                    if !sampled_kl.is_finite() {
                        return Err(invalid("GRPO sampled KL overflow"));
                    }
                    (beta * k3, -beta * delta)
                } else {
                    (0.0, 0.0)
                };
                let grad = ((d_kl - d_surrogate) * scale) as f32;
                loss += (kl - surrogate) * scale;
                if !grad.is_finite() || !loss.is_finite() {
                    return Err(invalid("GRPO loss/gradient overflow"));
                }
                grad_logp.push(grad);
            }
        }
        Ok((
            GrpoOutput {
                loss,
                advantages,
                grad_logp,
                scored_tokens,
                clipped_tokens,
            },
            GrpoDiagnostics {
                reward_mean: mean,
                reward_std,
                clipped_tokens,
                sampled_kl: measure_kl.then_some(sampled_kl),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c<'a>(p: &'a [f32], old: &'a [f32], mask: &'a [bool], reward: f32) -> Completion<'a> {
        Completion {
            policy_logp: p,
            old_logp: old,
            reference_logp: None,
            response_mask: mask,
            reward,
        }
    }

    #[test]
    fn binary_reward_masked_and_completion_weighted() {
        let a = c(
            &[-1., f32::NAN, -2.],
            &[-1., f32::NAN, -2.],
            &[true, false, true],
            verified_reward(true),
        );
        let b = c(&[-2.], &[-2.], &[true], verified_reward(false));
        let result = GrpoConfig::default().evaluate(&[a, b]).unwrap();
        assert_eq!(result.advantages, [1., -1.]);
        assert_eq!(result.grad_logp, [-0.25, 0., -0.25, 0.5]);
        assert_eq!(result.scored_tokens, 3);
        assert_eq!(result.loss, 0.);
    }

    #[test]
    fn clipping_is_one_sided_by_advantage_sign() {
        let cfg = GrpoConfig::default();
        let favorable_positive = c(&[-1.], &[-1000.], &[true], 1.);
        let favorable_negative = c(&[-1000.], &[-1.], &[true], 0.);
        let out = cfg
            .evaluate(&[favorable_positive, favorable_negative])
            .unwrap();
        assert_eq!(out.grad_logp, [0., 0.]);
        assert_eq!(out.clipped_tokens, 2);
        assert!((out.loss + 0.2).abs() < 1e-6);
        let unfavorable_positive = c(&[-2.], &[-1.], &[true], 1.);
        let unfavorable_negative = c(&[-1.], &[-2.], &[true], 0.);
        let out = cfg
            .evaluate(&[unfavorable_positive, unfavorable_negative])
            .unwrap();
        assert_eq!(out.clipped_tokens, 0);
        assert!(out.grad_logp[0] < 0. && out.grad_logp[1] > 0.);
    }

    #[test]
    fn kl_and_policy_gradient_match_central_difference() {
        let cfg = GrpoConfig {
            kl_beta: 0.2,
            ..Default::default()
        };
        let eval = |x: f32| {
            let v = [x];
            let mut a = c(&v, &[-1.], &[true], 1.);
            let mut b = c(&[-1.2], &[-1.2], &[true], 0.);
            a.reference_logp = Some(&[-1.3]);
            b.reference_logp = Some(&[-1.4]);
            cfg.evaluate(&[a, b]).unwrap()
        };
        let x = -1.05f32;
        let h = 1e-3f32;
        let numerical = (eval(x + h).loss - eval(x - h).loss) / f64::from((x + h) - (x - h));
        assert!((numerical - f64::from(eval(x).grad_logp[0])).abs() < 1e-5);
    }

    #[test]
    fn constant_rewards_are_zero_and_bad_inputs_fail() {
        let cfg = GrpoConfig::default();
        let a = c(&[-1.], &[-1.], &[true], 7.);
        let r = cfg.evaluate(&[a, a]).unwrap();
        assert_eq!(r.loss, 0.);
        assert_eq!(r.grad_logp, [0., 0.]);
        assert!(cfg.evaluate(&[a]).is_err());
        assert!(
            cfg.evaluate(&[
                a,
                Completion {
                    response_mask: &[false],
                    ..a
                }
            ])
            .is_err()
        );
        assert!(
            cfg.evaluate(&[a, Completion { old_logp: &[], ..a }])
                .is_err()
        );
        assert!(
            cfg.evaluate(&[
                a,
                Completion {
                    reward: f32::NAN,
                    ..a
                }
            ])
            .is_err()
        );
        assert!(
            cfg.evaluate(&[
                a,
                Completion {
                    policy_logp: &[0.01],
                    ..a
                }
            ])
            .is_err()
        );
        assert!(GrpoConfig { kl_beta: 1., ..cfg }.evaluate(&[a, a]).is_err());
        assert!(
            GrpoConfig {
                clip_epsilon: f32::NAN,
                ..cfg
            }
            .evaluate(&[a, a])
            .is_err()
        );
        assert!(cfg.evaluate(&vec![a; MAX_GROUP_SIZE + 1]).is_err());
    }
    #[test]
    fn response_gradient_seeds_native_autograd() {
        let graph = ns_autograd::Graph::new();
        let logits = graph.tensor(vec![2], vec![0., 0.], true).unwrap();
        let logp = logits.log_softmax(0).unwrap();
        let values = logp.data_vec();
        let a = c(&values[..1], &values[..1], &[true], 1.);
        let b = c(&values[1..], &values[1..], &[true], 0.);
        let out = GrpoConfig::default().evaluate(&[a, b]).unwrap();
        let gradients = graph
            .backward_with_grad(&logp, &out.grad_logp, false)
            .unwrap();
        assert_eq!(gradients.get(logits.id).unwrap(), &[-0.5, 0.5]);
    }

    #[test]
    fn monitoring_is_masked_completion_weighted_and_independent_of_penalty() {
        let a = Completion {
            reference_logp: Some(&[-2., f32::NAN, -2.]),
            ..c(
                &[-1., f32::NAN, -1.],
                &[-1., f32::NAN, -1.],
                &[true, false, true],
                3.,
            )
        };
        let b = Completion {
            reference_logp: Some(&[-1.]),
            ..c(&[-1.], &[-1.], &[true], 1.)
        };
        let cfg = GrpoConfig::default();
        let plain = cfg.evaluate(&[a, b]).unwrap();
        let (monitored, diag) = cfg.evaluate_with_diagnostics(&[a, b]).unwrap();
        assert_eq!(plain.loss, monitored.loss);
        assert_eq!(plain.grad_logp, monitored.grad_logp);
        assert_eq!(diag.reward_mean, 2.);
        assert_eq!(diag.reward_std, 1.);
        assert_eq!(diag.clipped_tokens, 0);
        assert_eq!(monitored.scored_tokens, 3);
        assert!((diag.sampled_kl.unwrap() - 0.5 * (-1.0f64).exp()).abs() < 1e-14);
        let penalized = GrpoConfig {
            kl_beta: 0.5,
            ..cfg
        }
        .evaluate(&[a, b])
        .unwrap();
        assert!((penalized.loss - plain.loss - 0.5 * diag.sampled_kl.unwrap()).abs() < 1e-14);
        let (_, missing) = cfg
            .evaluate_with_diagnostics(&[
                a,
                Completion {
                    reference_logp: None,
                    ..b
                },
            ])
            .unwrap();
        assert_eq!(missing.sampled_kl, None);
        let (_, constant) = cfg.evaluate_with_diagnostics(&[b, b]).unwrap();
        assert_eq!(constant.sampled_kl, Some(0.));
        assert_eq!(constant.reward_std, 0.);
    }
}
