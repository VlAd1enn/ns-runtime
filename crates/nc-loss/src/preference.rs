//! Direct preference optimization over response-only summed log probabilities.
//!
//! The reference scores are detached; no reference gradients are returned. The
//! caller supplies sums over the response (not prompt or padding) under both
//! policy and reference for the same preferred/rejected pair. This module does
//! not assume independence between the two policy scores or run the models.
use nc_autograd::AutogradError;

/// One human- or verifier-labelled pair for a common prompt. All scores are
/// summed sequence log probabilities, not logits, rewards or token averages.
#[derive(Clone, Copy, Debug)]
pub struct PreferencePair {
    pub policy_preferred: f32,
    pub policy_rejected: f32,
    pub reference_preferred: f32,
    pub reference_rejected: f32,
}

/// Bound per-call allocation for the gradient and sampling result buffers.
pub const MAX_EXAMPLES: usize = 1 << 16;

/// The objective averages the loss over pairs. The gradients already include
/// this reduction, and can seed backward on [preferred, rejected] policy score
/// tensors; the two reference scores remain fixed.
#[derive(Clone, Debug)]
pub struct DpoOutput {
    pub loss: f64,
    pub policy_gradients: Vec<[f32; 2]>,
}

fn invalid(message: &'static str) -> AutogradError {
    AutogradError::InvalidArgument(message.into())
}

/// Mean negative log-sigmoid of the beta-scaled difference of policy/reference
/// preference margins. Branch-stable softplus and sigmoid avoid exp overflow.
///
/// Uses f64 intermediates even for an extreme finite f32 margin. Beta must
/// be positive and scores must be finite log probabilities (zero allowed).
pub fn dpo_loss(beta: f32, pairs: &[PreferencePair]) -> Result<DpoOutput, AutogradError> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(invalid("DPO beta must be finite and positive"));
    }
    if pairs.is_empty() || pairs.len() > MAX_EXAMPLES {
        return Err(invalid("DPO batch size outside 1..=MAX_EXAMPLES"));
    }
    let beta = f64::from(beta);
    let inv_n = 1.0 / pairs.len() as f64;
    let mut total = 0.0;
    let mut gradients = Vec::with_capacity(pairs.len());
    for p in pairs {
        if [
            p.policy_preferred,
            p.policy_rejected,
            p.reference_preferred,
            p.reference_rejected,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v > 0.0)
        {
            return Err(invalid(
                "DPO scores must be finite response log probabilities",
            ));
        }
        let pref = f64::from(p.policy_preferred) - f64::from(p.reference_preferred);
        let rej = f64::from(p.policy_rejected) - f64::from(p.reference_rejected);
        let z = beta * (pref - rej);
        let e = (-z.abs()).exp();
        total += (-z).max(0.0) + e.ln_1p();
        let sigma_neg = if z >= 0.0 {
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + e)
        };
        let g = (-beta * sigma_neg * inv_n) as f32;
        gradients.push([g, -g]);
    }
    Ok(DpoOutput {
        loss: total * inv_n,
        policy_gradients: gradients,
    })
}

/// Rejection-sample the first accepted proposal, in input order. For a proposal
/// from q supply its log(target_weight / q_weight), a valid log-envelope upper
/// bound, and an independent uniform draw in [0,1). Replay the same draws for
/// deterministic results. A bound exceeded by any weight is an error, even
/// after an earlier would-be acceptance. -infinity denotes exact zero weight;
/// it is never accepted, including when a uniform draw is zero.
pub fn rejection_sample(
    log_weights: &[f64],
    log_bound: f64,
    uniforms: &[f64],
) -> Result<Option<usize>, AutogradError> {
    if !log_bound.is_finite()
        || log_weights.len() != uniforms.len()
        || log_weights.len() > MAX_EXAMPLES
    {
        return Err(invalid(
            "invalid rejection sampler bound, lengths or capacity",
        ));
    }
    let mut selected = None;
    for (i, (&w, &u)) in log_weights.iter().zip(uniforms).enumerate() {
        if w.is_nan() || w > log_bound || !(0.0..1.0).contains(&u) {
            return Err(invalid(
                "invalid rejection sampler weight, envelope or uniform",
            ));
        }
        if selected.is_none() && w != f64::NEG_INFINITY && (u == 0.0 || u.ln() < w - log_bound) {
            selected = Some(i);
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair() -> PreferencePair {
        PreferencePair {
            policy_preferred: -2.,
            policy_rejected: -4.,
            reference_preferred: -3.,
            reference_rejected: -6.,
        }
    }

    #[test]
    fn neutral_policy_loss_and_gradients() {
        let p = PreferencePair {
            policy_preferred: -3.,
            policy_rejected: -6.,
            ..pair()
        };
        let out = dpo_loss(0.4, &[p, p]).unwrap();
        assert!((out.loss - std::f64::consts::LN_2).abs() < 1e-14);
        assert_eq!(out.policy_gradients, vec![[-0.1, 0.1]; 2]);
    }

    #[test]
    fn both_batch_gradients_match_central_differences() {
        let base = [
            pair(),
            PreferencePair {
                policy_preferred: -0.5,
                ..pair()
            },
        ];
        let out = dpo_loss(0.75, &base).unwrap();
        let h = 1.0f32 / 4096.0;
        for i in 0..base.len() {
            for (j, &expected) in out.policy_gradients[i].iter().enumerate() {
                let (mut plus, mut minus) = (base, base);
                if j == 0 {
                    plus[i].policy_preferred += h;
                    minus[i].policy_preferred -= h;
                } else {
                    plus[i].policy_rejected += h;
                    minus[i].policy_rejected -= h;
                }
                let numerical = (dpo_loss(0.75, &plus).unwrap().loss
                    - dpo_loss(0.75, &minus).unwrap().loss)
                    / (2.0 * f64::from(h));
                assert!((numerical - f64::from(expected)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn extreme_margins_and_invalid_examples() {
        let p = PreferencePair {
            policy_preferred: f32::MIN,
            policy_rejected: 0.,
            reference_preferred: 0.,
            reference_rejected: 0.,
        };
        let bad = dpo_loss(1.0, &[p]).unwrap();
        assert_eq!(bad.loss, -f64::from(f32::MIN));
        assert_eq!(bad.policy_gradients[0], [-1., 1.]);
        let good = dpo_loss(
            1.0,
            &[PreferencePair {
                policy_preferred: 0.,
                policy_rejected: f32::MIN,
                ..p
            }],
        )
        .unwrap();
        assert_eq!(good.loss, 0.);
        assert_eq!(good.policy_gradients[0], [0., 0.]);
        assert!(dpo_loss(0., &[p]).is_err());
        assert!(dpo_loss(1., &[]).is_err());
        assert!(
            dpo_loss(
                1.,
                &[PreferencePair {
                    reference_preferred: f32::NAN,
                    ..p
                }]
            )
            .is_err()
        );
    }

    #[test]
    fn reproducible_rejection_checks_all_proposals() {
        assert_eq!(
            rejection_sample(&[f64::NEG_INFINITY, -2., -0.1], 0., &[0., 0.9, 0.5]).unwrap(),
            Some(2)
        );
        assert_eq!(rejection_sample(&[-2.], 0., &[0.9]).unwrap(), None);
        assert_eq!(rejection_sample(&[-1000.], 0., &[0.]).unwrap(), Some(0));
        assert!(rejection_sample(&[0., 2.], 0., &[0.5, 0.5]).is_err());
        assert!(rejection_sample(&[0.], 0., &[1.]).is_err());
        assert!(rejection_sample(&[0.], 0., &[]).is_err());
    }
}
