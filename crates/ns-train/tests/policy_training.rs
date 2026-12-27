use ns_loss::grpo::GrpoConfig;
use ns_train::policy_trainer::{RolloutConfig, score_response};
use ns_train::prelude::*;

fn trainer() -> CpuTransformerTrainer {
    let model_config = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 8,
        d_model: 8,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 16,
        max_seq_len: 12,
        ..ModelConfig::default()
    };
    let model = CausalLanguageModel::new(model_config.clone(), 0.1, 7).unwrap();
    let cfg = TrainingConfig {
        model_config,
        precision: Precision::Fp32,
        max_lr: 0.01,
        min_lr: 0.01,
        lr_schedule: "constant".into(),
        warmup_steps: 0,
        weight_decay: 0.,
        grad_clip: 0.,
        ..TrainingConfig::default()
    };
    CpuTransformerTrainer::new(model, cfg, 8).unwrap()
}
fn sum(v: Vec<f32>) -> f32 {
    v.iter().sum()
}

#[test]
fn native_dpo_updates_transformer_preference_margin_with_frozen_reference() {
    let mut policy = trainer();
    let mut reference = trainer().model;
    let original = policy.model.state_dict();
    let reference_before = reference.state_dict();
    let prompt = [1, 2];
    let preferred = [3, 0];
    let rejected = [4, 0];
    let before = sum(score_response(&mut policy.model, &prompt, &preferred).unwrap())
        - sum(score_response(&mut policy.model, &prompt, &rejected).unwrap());
    assert!(policy.model.is_training());
    let pair = policy
        .prepare_dpo_pair(&mut reference, &prompt, &preferred, &rejected)
        .unwrap();
    let step = policy.dpo_step(std::slice::from_ref(&pair), 1.).unwrap();
    assert!(step.applied && step.grad_norm > 0. && step.grad_norm.is_finite());
    assert!((step.loss - std::f64::consts::LN_2).abs() < 1e-6);
    let after = sum(score_response(&mut policy.model, &prompt, &preferred).unwrap())
        - sum(score_response(&mut policy.model, &prompt, &rejected).unwrap());
    assert!(after > before);
    assert_ne!(original, policy.model.state_dict());
    assert_eq!(reference_before, reference.state_dict());
    assert_eq!(policy.progress.global_step, 1);
    assert_eq!(policy.progress.scheduler_step, 1);
    assert_eq!(policy.progress.supervised_tokens_seen, 4);
    assert!(policy.dpo_step(&[pair], 1.).unwrap().loss < step.loss);
}

#[test]
fn native_grpo_rollouts_replay_and_raise_verified_response_probability() {
    let mut policy = trainer();
    let mut reference = trainer().model;
    let original = policy.model.state_dict();
    let reference_before = reference.state_dict();
    let prompt = [1, 2];
    let plan = RolloutConfig {
        candidates: 64,
        max_new_tokens: 4,
        eos: 0,
        seed: 33,
    };
    // First derive a known nonempty completed answer from deterministic
    // sampling, then use it as an externally supplied reference on replay.
    // This verifies the actual native RLVR machinery, not reasoning quality.
    let probe = policy.rollout_exact(&prompt, &[1], plan, None).unwrap();
    let candidate = probe
        .rollouts()
        .iter()
        .find(|r| r.ended() && r.tokens().len() > 1)
        .expect("fixed-seed mixed sample");
    let expected = &candidate.tokens()[..candidate.tokens().len() - 1];
    let a = policy
        .rollout_exact(&prompt, expected, plan, Some(&mut reference))
        .unwrap();
    let b = policy
        .rollout_exact(&prompt, expected, plan, Some(&mut reference))
        .unwrap();
    assert_eq!(a, b);
    assert!(a.mean_reward() > 0. && a.mean_reward() < 1.);
    for r in a.rollouts() {
        let lp = score_response(&mut policy.model, &prompt, r.tokens()).unwrap();
        assert_eq!(lp.len(), r.old_logp().len());
        assert!(
            lp.iter()
                .zip(r.old_logp())
                .all(|(x, y)| (x - y).abs() < 1e-4)
        );
        assert_eq!(
            r.reward(),
            if r.ended() && &r.tokens()[..r.tokens().len() - 1] == expected {
                1.
            } else {
                0.
            }
        );
    }
    let verified = a.rollouts().iter().find(|r| r.reward() == 1.).unwrap();
    let before = sum(score_response(&mut policy.model, &prompt, verified.tokens()).unwrap());
    let step = policy
        .grpo_step(
            &a,
            GrpoConfig {
                kl_beta: 0.01,
                ..GrpoConfig::default()
            },
        )
        .unwrap();
    let after = sum(score_response(&mut policy.model, &prompt, verified.tokens()).unwrap());
    assert!(step.applied && step.grad_norm > 0.);
    assert!(after > before);
    assert_ne!(original, policy.model.state_dict());
    assert_eq!(reference_before, reference.state_dict());
    assert_eq!(policy.progress.global_step, 1);
    assert_eq!(
        policy.progress.supervised_tokens_seen,
        step.scored_tokens as u64
    );
    assert!(policy.model.is_training());
    // The old log probabilities survive update and support a second replay.
    assert_eq!(a, b);
    assert!(
        policy
            .grpo_step(&a, GrpoConfig::default())
            .unwrap()
            .loss
            .is_finite()
    );
}

#[test]
fn invalid_policy_batch_is_transactional_and_zero_signal_does_not_update() {
    let mut policy = trainer();
    let mut reference = trainer().model;
    let before = policy.model.state_dict();
    assert!(
        policy
            .prepare_dpo_pair(&mut reference, &[1], &[8], &[4])
            .is_err()
    );
    let plan = RolloutConfig {
        candidates: 8,
        max_new_tokens: 1,
        eos: 0,
        seed: 9,
    };
    assert!(policy.rollout_exact(&[1], &[2], plan, None).is_err());
    let valid = RolloutConfig {
        max_new_tokens: 2,
        ..plan
    };
    let group = policy.rollout_exact(&[1], &[2], valid, None).unwrap();
    assert!(
        policy
            .grpo_step(
                &group,
                GrpoConfig {
                    kl_beta: 1.,
                    ..GrpoConfig::default()
                }
            )
            .is_err()
    );
    assert_eq!(policy.progress.attempted_steps, 0);
    assert_eq!(policy.model.state_dict(), before);
    // Find an expected token not present in any sampled complete answer.
    let unused = (1..8)
        .find(|&token| {
            group
                .rollouts()
                .iter()
                .all(|r| !(r.ended() && r.tokens() == [token, 0]))
        })
        .unwrap();
    let zero = policy.rollout_exact(&[1], &[unused], valid, None).unwrap();
    assert_eq!(zero.mean_reward(), 0.);
    let result = policy.grpo_step(&zero, GrpoConfig::default()).unwrap();
    assert!(!result.applied && !result.skipped_overflow);
    assert_eq!(policy.progress.global_step, 0);
    assert_eq!(policy.progress.scheduler_step, 0);
    assert_eq!(policy.model.state_dict(), before);
}

#[test]
fn rejection_sampling_real_rollouts_form_only_verified_dpo_pair() {
    let mut policy = trainer();
    let mut reference = trainer().model;
    let before = policy.model.state_dict();
    let reference_before = reference.state_dict();
    let prompt = [1, 2];
    let plan = RolloutConfig {
        candidates: 64,
        max_new_tokens: 4,
        eos: 0,
        seed: 33,
    };
    // Mechanics fixture: freeze one complete nonempty answer from a replayable
    // initial policy. This is not a reasoning-quality corpus.
    let probe = policy.rollout_exact(&prompt, &[1], plan, None).unwrap();
    let good = probe
        .rollouts()
        .iter()
        .find(|r| r.ended() && r.tokens().len() > 1)
        .unwrap();
    let expected = &good.tokens()[..good.tokens().len() - 1];
    let found = policy
        .rejection_preference_exact(&mut reference, &prompt, expected, plan)
        .unwrap();
    let again = policy
        .rejection_preference_exact(&mut reference, &prompt, expected, plan)
        .unwrap();
    assert_eq!(found.group(), again.group());
    assert_eq!(found.preferred_index(), again.preferred_index());
    assert_eq!(found.rejected_index(), again.rejected_index());
    let p = found.preferred_index().expect("eligible preferred");
    let r = found.rejected_index().expect("eligible rejected");
    let rows = found.group().rollouts();
    assert_eq!(
        Some(p),
        rows.iter().position(|v| v.ended() && v.reward() == 1.)
    );
    assert_eq!(
        Some(r),
        rows.iter().position(|v| v.ended() && v.reward() == 0.)
    );
    assert_ne!(p, r);
    assert_eq!(&rows[p].tokens()[..rows[p].tokens().len() - 1], expected);
    assert_ne!(&rows[r].tokens()[..rows[r].tokens().len() - 1], expected);
    assert_eq!(policy.model.state_dict(), before);
    assert_eq!(reference.state_dict(), reference_before);
    assert_eq!(policy.progress.attempted_steps, 0);
    let margin_before = sum(score_response(&mut policy.model, &prompt, rows[p].tokens()).unwrap())
        - sum(score_response(&mut policy.model, &prompt, rows[r].tokens()).unwrap());
    let step = policy
        .dpo_step(std::slice::from_ref(found.pair().unwrap()), 1.)
        .unwrap();
    let margin_after = sum(score_response(&mut policy.model, &prompt, rows[p].tokens()).unwrap())
        - sum(score_response(&mut policy.model, &prompt, rows[r].tokens()).unwrap());
    assert!(step.applied && step.grad_norm > 0. && margin_after > margin_before);
    assert_ne!(policy.model.state_dict(), before);
    assert_eq!(reference.state_dict(), reference_before);
}

#[test]
fn rejection_sampling_missing_class_returns_no_pair_without_label_fabrication() {
    let mut policy = trainer();
    let mut reference = trainer().model;
    let before = policy.model.state_dict();
    let reference_before = reference.state_dict();
    let prompt = [1];
    let plan = RolloutConfig {
        candidates: 2,
        max_new_tokens: 2,
        eos: 0,
        seed: 9,
    };
    let probe = policy.rollout_exact(&prompt, &[1], plan, None).unwrap();
    let unused = (1..8)
        .find(|&token| {
            probe
                .rollouts()
                .iter()
                .all(|r| !(r.ended() && r.tokens() == [token, 0]))
        })
        .unwrap();
    let missing = policy
        .rejection_preference_exact(&mut reference, &prompt, &[unused], plan)
        .unwrap();
    assert!(missing.preferred_index().is_none() && missing.pair().is_none());
    if let Some(i) = missing.rejected_index() {
        let r = &missing.group().rollouts()[i];
        assert!(r.ended() && r.reward() == 0.);
    }
    assert_eq!(policy.model.state_dict(), before);
    assert_eq!(reference.state_dict(), reference_before);
    assert_eq!(policy.progress.attempted_steps, 0);
    assert_eq!(policy.progress.global_step, 0);
}

#[test]
fn rejection_sft_matches_accepted_response_token_nll_and_updates_native_weights() {
    let mut policy = trainer();
    let prompt = [1, 2];
    let plan = RolloutConfig {
        candidates: 64,
        max_new_tokens: 4,
        eos: 0,
        seed: 33,
    };
    let probe = policy.rollout_exact(&prompt, &[1], plan, None).unwrap();
    let candidate = probe
        .rollouts()
        .iter()
        .find(|r| r.ended() && r.tokens().len() > 1)
        .unwrap();
    let answer = &candidate.tokens()[..candidate.tokens().len() - 1];
    let group = policy.rollout_exact(&prompt, answer, plan, None).unwrap();
    let mut accepted_tokens = 0;
    let mut nll = 0.0;
    for r in group
        .rollouts()
        .iter()
        .filter(|r| r.ended() && r.reward() == 1.)
    {
        assert!(r.reference_logp().is_none());
        let lps = score_response(&mut policy.model, &prompt, r.tokens()).unwrap();
        accepted_tokens += lps.len();
        nll -= lps.into_iter().map(f64::from).sum::<f64>();
    }
    let before = policy.model.state_dict();
    let step = policy.rejection_sft_step(&group).unwrap().unwrap();
    assert!(step.applied && !step.skipped_overflow);
    assert_eq!(step.scored_tokens, accepted_tokens);
    assert!((step.loss - nll / accepted_tokens as f64).abs() < 1e-6);
    assert_ne!(before, policy.model.state_dict());
    let after = score_response(&mut policy.model, &prompt, candidate.tokens()).unwrap();
    let after_nll = -after.iter().copied().map(f64::from).sum::<f64>() / after.len() as f64;
    assert!(after_nll < step.loss);
}
