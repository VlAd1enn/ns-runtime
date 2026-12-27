//! Native FP32 one-decision GRPO/RLVR over two externally supplied allowed
//! token actions. This is a conditional categorical policy, NOT unconstrained
//! autoregressive text GRPO; each action terminates the task by definition.
use crate::{
    TrainError,
    lora_policy::{
        LORA_DPO_MAX_CONTEXT, LORA_DPO_MAX_ROWS, LORA_DPO_TRAINABLE_PARAMS, LoraDpoAdmission,
        adapter_config, max_diff, state_equal, valid_moments,
    },
};
use nc_autograd::{GradTensor, Graph};
use nc_core::ModelConfig;
use nc_loss::grpo::{Completion, GrpoConfig, verified_reward};
use nc_nn::{CausalLanguageModel, LoraConfig, LoraTransformer, Module, Rng, StateDict};
use nc_optim::{AdamW, AdamWConfig, Optimizer};
use std::collections::BTreeSet;
use std::time::Instant;

pub const MAX_CHOICE_CANDIDATES: usize = 64;
const ZERO_RNG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
fn invalid(s: &str) -> TrainError {
    TrainError::Config(s.into())
}

#[derive(Debug, Clone)]
pub struct ChoiceRow {
    pub prompt: Vec<usize>,
    /// Two distinct legal action token IDs. Never derive from the sampled output.
    pub actions: [usize; 2],
    /// Verified external exact answer token, one of the two supplied actions.
    pub correct: usize,
}
#[derive(Debug, Clone, Copy)]
pub struct ChoiceOptions {
    pub seed: u64,
    pub lr: f64,
    pub ram_budget_mib: u64,
    pub candidates: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct ChoiceAdmission(LoraDpoAdmission);
impl ChoiceAdmission {
    pub fn new(cfg: &ModelConfig, options: ChoiceOptions) -> Result<Self, TrainError> {
        if !(2..=MAX_CHOICE_CANDIDATES).contains(&options.candidates)
            || options
                .seed
                .checked_add((LORA_DPO_MAX_ROWS - 1) as u64)
                .is_none_or(|last| (options.seed..=last).contains(&ZERO_RNG_SEED))
        {
            return Err(invalid("invalid choice group size or RNG seed range"));
        }
        // Exactly the same conservative 5M adapter/activation envelope as DPO;
        // at most one graph for a prompt, regardless of number of sampled actions.
        Ok(Self(LoraDpoAdmission::for_adapter(
            cfg,
            options.lr,
            options.ram_budget_mib,
        )?))
    }
    pub const fn required_bytes(self) -> u64 {
        self.0.required_bytes()
    }
}

pub fn validate_choice_rows(cfg: &ModelConfig, rows: &[ChoiceRow]) -> Result<(), TrainError> {
    if rows.is_empty() || rows.len() > LORA_DPO_MAX_ROWS {
        return Err(invalid("choice GRPO requires 1..8 rows"));
    }
    let mut seen = BTreeSet::new();
    for row in rows {
        if row.prompt.is_empty()
            || row
                .prompt
                .len()
                .checked_add(1)
                .is_none_or(|n| n > LORA_DPO_MAX_CONTEXT || n > cfg.max_seq_len)
            || row
                .prompt
                .iter()
                .chain(&row.actions)
                .any(|&id| id >= cfg.vocab_size)
            || row.actions[0] == row.actions[1]
            || !row.actions.contains(&row.correct)
            || !seen.insert(row.prompt.as_slice())
        {
            return Err(invalid(
                "invalid/duplicate choice row, context, action or verifier label",
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ChoiceGroup {
    pub actions: [usize; 2],
    pub correct: usize,
    pub seed: u64,
    pub samples: Vec<usize>,
    pub rewards: Vec<u8>,
    pub reference_logp: [f32; 2],
    pub policy_logp: [f32; 2],
    pub reward_mean: f64,
    pub reward_std: f64,
    pub sampled_kl: f64,
    pub loss: f64,
    pub action_gradient: [f32; 2],
    pub grad_norm: f64,
    pub adapter_max_change: f32,
    pub applied: bool,
    pub prompt_tokens: usize,
}
#[derive(Debug)]
pub struct ChoiceArtifact {
    pub adapter_config: LoraConfig,
    pub adapter_state: StateDict,
    pub merged_state: StateDict,
    pub changed_target_tensors: usize,
    pub merged_logit_max_abs: f32,
}
#[derive(Debug)]
pub struct ChoiceOutcome {
    pub config: ModelConfig,
    pub groups: Vec<ChoiceGroup>,
    pub artifact: Option<ChoiceArtifact>,
    pub applied_updates: usize,
    pub original_params: usize,
    pub trainable_params: usize,
    pub optimizer_moment_cells: usize,
    pub initial_score_max_abs: f32,
    pub training_seconds: f64,
}

fn conditional(
    logits: GradTensor,
    prompt_len: usize,
    actions: &[usize; 2],
) -> Result<GradTensor, TrainError> {
    Ok(logits
        .slice(1, prompt_len - 1, prompt_len)?
        .gather(2, &[1, 1, 2], actions)?
        .log_softmax(2)?)
}
fn logps(t: &GradTensor) -> Result<[f32; 2], TrainError> {
    let p: [f32; 2] = t
        .data_vec()
        .try_into()
        .map_err(|_| invalid("choice policy score shape"))?;
    let mass = p.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
    if p.iter().any(|&x| !x.is_finite() || x > 0.) || (mass - 1.).abs() > 1e-5 {
        return Err(invalid("invalid conditional log probabilities"));
    }
    Ok(p)
}
fn probability_a(lp: [f32; 2]) -> f64 {
    let a = f64::from(lp[0]).exp();
    a / (a + f64::from(lp[1]).exp())
}
fn sample(lp: [f32; 2], seed: u64, count: usize) -> Vec<usize> {
    let threshold = probability_a(lp);
    let mut rng = Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| usize::from(rng.next_f64() >= threshold))
        .collect()
}

fn objective(
    lp: [f32; 2],
    reference: [f32; 2],
    choices: &[usize],
    correct_index: usize,
) -> Result<
    (
        nc_loss::grpo::GrpoOutput,
        nc_loss::grpo::GrpoDiagnostics,
        [f32; 2],
    ),
    TrainError,
> {
    let group: Vec<_> = choices
        .iter()
        .map(|&i| Completion {
            policy_logp: std::slice::from_ref(&lp[i]),
            old_logp: std::slice::from_ref(&lp[i]),
            reference_logp: Some(std::slice::from_ref(&reference[i])),
            response_mask: &[true],
            reward: verified_reward(i == correct_index),
        })
        .collect();
    // Exactly one on-policy update per group. Ratio starts at one, KL monitored
    // but no penalty. Repeated actions share the same graph nodes, so sum the
    // actual per-sampled-action analytical gradients before native backward.
    let (out, stats) = GrpoConfig::default().evaluate_with_diagnostics(&group)?;
    let mut grad = [0f32; 2];
    for (&i, &g) in choices.iter().zip(&out.grad_logp) {
        grad[i] += g;
    }
    if out.scored_tokens != choices.len()
        || stats.clipped_tokens != 0
        || grad.iter().any(|v| !v.is_finite())
    {
        return Err(invalid("invalid one-step GRPO objective"));
    }
    Ok((out, stats, grad))
}

/// Train only adapters in a bounded one-decision policy. In a group with
/// constant verifier reward, no optimizer attempt or artifact delta occurs.
/// The external caller must not mutate shared base weights during this call.
pub fn train_lora_choice(
    base: &mut CausalLanguageModel,
    rows: &[ChoiceRow],
    opts: ChoiceOptions,
) -> Result<ChoiceOutcome, TrainError> {
    ChoiceAdmission::new(&base.config, opts)?;
    validate_choice_rows(&base.config, rows)?;
    train_impl(base, rows, opts, LORA_DPO_TRAINABLE_PARAMS)
}
fn train_impl(
    base: &mut CausalLanguageModel,
    rows: &[ChoiceRow],
    opts: ChoiceOptions,
    expected: usize,
) -> Result<ChoiceOutcome, TrainError> {
    let was = base.is_training();
    base.eval();
    let result = train_inner(base, rows, opts, expected);
    base.set_training(was);
    result
}

fn train_inner(
    base: &mut CausalLanguageModel,
    rows: &[ChoiceRow],
    opts: ChoiceOptions,
    expected: usize,
) -> Result<ChoiceOutcome, TrainError> {
    let original = base.state_dict();
    let orig_count = original.values().map(|(_, v)| v.len()).sum::<usize>();
    if original
        .values()
        .flat_map(|(_, v)| v)
        .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite original weights"));
    }
    let cfg = adapter_config();
    let mut policy = LoraTransformer::from_model(base, cfg.clone(), opts.seed)?;
    policy.eval();
    let store = policy.param_store();
    let base_ids: Vec<_> = base.parameters().iter().map(|p| p.id).collect();
    if store.trainable_param_count() != expected
        || store.params().iter().any(|p| {
            !p.requires_grad
                || base_ids.contains(&p.id)
                || !(p.name.ends_with(".lora_a") || p.name.ends_with(".lora_b"))
        })
    {
        return Err(invalid("adapter-only store verification failed"));
    }
    let mut references = Vec::new();
    let mut initial = 0.0f32;
    for row in rows {
        let r = logps(&conditional(
            base.forward(&Graph::inference_mode(), &row.prompt, 1, row.prompt.len())?,
            row.prompt.len(),
            &row.actions,
        )?)?;
        let p = logps(&conditional(
            policy.forward(&Graph::inference_mode(), 1, row.prompt.len(), &row.prompt)?,
            row.prompt.len(),
            &row.actions,
        )?)?;
        initial = initial.max(max_diff(&r, &p)?);
        references.push(r);
    }
    if initial > 1e-4 {
        return Err(invalid("zero-adapter conditional logp parity failed"));
    }
    let mut opt = AdamW::new(AdamWConfig {
        lr: opts.lr,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.,
        decoupled_weight_decay: true,
    });
    let start = Instant::now();
    let mut groups = Vec::new();
    let mut updates = 0usize;
    for (i, (row, &reference)) in rows.iter().zip(&references).enumerate() {
        let g = Graph::new();
        let tensor = conditional(
            policy.forward(&g, 1, row.prompt.len(), &row.prompt)?,
            row.prompt.len(),
            &row.actions,
        )?;
        let lp = logps(&tensor)?;
        let seed = opts.seed + i as u64;
        let sampled = sample(lp, seed, opts.candidates);
        let correct_index = usize::from(row.correct == row.actions[1]);
        let rewards: Vec<_> = sampled
            .iter()
            .map(|&v| u8::from(v == correct_index))
            .collect();
        let mixed = rewards.contains(&0) && rewards.contains(&1);
        let (obj, stats, grad) = objective(lp, reference, &sampled, correct_index)?;
        let mut norm = 0.0f64;
        let mut change = 0.0f32;
        if mixed {
            if grad.iter().all(|&x| x == 0.) {
                return Err(invalid("mixed rewards with zero objective gradient"));
            }
            let grads = g.backward_with_grad(&tensor, &grad, false)?;
            if base_ids.iter().any(|&id| grads.get(id).is_some()) {
                return Err(invalid("unexpected frozen original gradient"));
            }
            let mut norm2 = 0f64;
            for param in store.params() {
                let values = grads
                    .get(param.id)
                    .ok_or_else(|| invalid("missing adapter gradients"))?;
                if values.len() != param.numel() || values.iter().any(|v| !v.is_finite()) {
                    return Err(invalid("invalid adapter gradients"));
                }
                norm2 += values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            }
            if !norm2.is_finite() || norm2 <= 0. {
                return Err(invalid("nonfinite/zero native adapter gradient"));
            }
            norm = norm2.sqrt();
            let before = policy.state_dict();
            opt.zero_grad(&store);
            store.accumulate_from(&grads, 1.);
            opt.step(&store);
            updates += 1;
            if opt.global_step() != updates as u64
                || store.params().iter().any(|p| {
                    opt.moments(&p.name).is_none_or(|(m, v, s)| {
                        s != updates as u64 || !valid_moments(m, v, p.numel())
                    })
                })
            {
                return Err(invalid("optimizer ownership or moment validity failed"));
            }
            let after = policy.state_dict();
            for (name, (_, v)) in &before {
                change = change.max(max_diff(v, &after[name].1)?);
            }
            if change <= 0. {
                return Err(invalid("no actual adapter update"));
            }
        } else if grad.iter().any(|&x| x != 0.) {
            return Err(invalid(
                "constant-reward group unexpectedly nonzero gradient",
            ));
        }
        groups.push(ChoiceGroup {
            actions: row.actions,
            correct: row.correct,
            seed,
            samples: sampled.into_iter().map(|idx| row.actions[idx]).collect(),
            rewards,
            reference_logp: reference,
            policy_logp: lp,
            reward_mean: stats.reward_mean,
            reward_std: stats.reward_std,
            sampled_kl: stats
                .sampled_kl
                .ok_or_else(|| invalid("missing sampled KL"))?,
            loss: obj.loss,
            action_gradient: grad,
            grad_norm: norm,
            adapter_max_change: change,
            applied: mixed,
            prompt_tokens: row.prompt.len(),
        });
    }
    let seconds = start.elapsed().as_secs_f64();
    let moments = opt.state_dict(&store);
    let cells = moments
        .params
        .iter()
        .map(|s| s.exp_avg.len() + s.exp_avg_sq.len())
        .sum::<usize>();
    if !state_equal(&original, &base.state_dict())
        || moments.global_step != updates as u64
        || (if updates == 0 {
            cells != 0 || !moments.params.is_empty()
        } else {
            cells != 2 * expected || moments.params.len() != store.params().len()
        })
    {
        return Err(invalid(
            "original state or optimizer ownership invariant failed",
        ));
    }
    let artifact = if updates == 0 {
        None
    } else {
        let mut merged = policy.merge_into_model()?;
        merged.eval();
        let merged_state = merged.state_dict();
        if original.len() != merged_state.len() {
            return Err(invalid("merged tensor schema mismatch"));
        }
        let mut changed = 0usize;
        for (name, (shape, v)) in &original {
            let (s, w) = merged_state
                .get(name)
                .ok_or_else(|| invalid("missing merged tensor"))?;
            if shape != s || v.len() != w.len() {
                return Err(invalid("merged tensor shape mismatch"));
            }
            if v.iter().zip(w).any(|(x, y)| x.to_bits() != y.to_bits()) {
                if !(name.ends_with(".wv.weight") || name.ends_with(".wo.weight")) {
                    return Err(invalid("non-target tensor changed"));
                }
                changed += 1;
            }
        }
        if changed == 0 || !state_equal(&original, &base.state_dict()) {
            return Err(invalid("missing merged delta or original changed"));
        }
        let p = &rows[0].prompt;
        let actual = policy
            .forward(&Graph::inference_mode(), 1, p.len(), p)?
            .data_vec();
        let folded = merged
            .forward(&Graph::inference_mode(), p, 1, p.len())?
            .data_vec();
        let error = max_diff(&actual, &folded)?;
        if error > 5e-3 {
            return Err(invalid("merged logit parity failed"));
        }
        Some(ChoiceArtifact {
            adapter_config: cfg,
            adapter_state: policy.state_dict(),
            merged_state,
            changed_target_tensors: changed,
            merged_logit_max_abs: error,
        })
    };
    Ok(ChoiceOutcome {
        config: base.config.clone(),
        groups,
        artifact,
        applied_updates: updates,
        original_params: orig_count,
        trainable_params: expected,
        optimizer_moment_cells: cells,
        initial_score_max_abs: initial,
        training_seconds: seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_nn::presets;
    fn opts() -> ChoiceOptions {
        ChoiceOptions {
            seed: 52980,
            lr: 0.0005,
            ram_budget_mib: 1024,
            candidates: 32,
        }
    }
    fn micro() -> ModelConfig {
        ModelConfig {
            vocab_size: 8,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            d_ff: 16,
            max_seq_len: 12,
            ..Default::default()
        }
    }
    #[test]
    fn exact_geometry_bounds_and_seed() {
        let c = presets::rustai_5m();
        assert_eq!(
            ChoiceAdmission::new(&c, opts()).unwrap().required_bytes(),
            803589120
        );
        assert!(ChoiceAdmission::new(&micro(), opts()).is_err());
        assert!(
            ChoiceAdmission::new(
                &c,
                ChoiceOptions {
                    seed: ZERO_RNG_SEED,
                    ..opts()
                }
            )
            .is_err()
        );
        assert!(
            ChoiceAdmission::new(
                &c,
                ChoiceOptions {
                    seed: u64::MAX,
                    ..opts()
                }
            )
            .is_err()
        );
        assert!(
            ChoiceAdmission::new(
                &c,
                ChoiceOptions {
                    candidates: 65,
                    ..opts()
                }
            )
            .is_err()
        );
        let row = ChoiceRow {
            prompt: vec![1, 2],
            actions: [3, 4],
            correct: 5,
        };
        assert!(validate_choice_rows(&c, &[row]).is_err());
        let row = ChoiceRow {
            prompt: vec![1, 2],
            actions: [3, 4],
            correct: 3,
        };
        assert!(validate_choice_rows(&c, &[row.clone(), row]).is_err());
    }
    #[test]
    fn constant_and_mixed_verified_groups() {
        let lp = [-2f32.ln(); 2];
        for samples in [&[0, 0, 0][..], &[1, 1, 1]] {
            let (_, stats, g) = objective(lp, lp, samples, 0).unwrap();
            assert_eq!(stats.reward_std, 0.);
            assert_eq!(g, [0.; 2]);
        }
        let (_, stats, g) = objective(lp, lp, &[0, 1, 1, 0], 0).unwrap();
        assert_eq!(stats.reward_mean, 0.5);
        assert_eq!(stats.reward_std, 0.5);
        assert_eq!(g, [-0.5, 0.5]);
        assert_eq!(sample(lp, 52980, 32), sample(lp, 52980, 32));
    }
    #[test]
    fn native_constant_reward_skips_without_artifact() {
        // Artificial zero-logit fixture; fixed seed 1 draws action 0 twice.
        // Never used in the real pretrained study.
        let mut base = CausalLanguageModel::new(micro(), 0., 7).unwrap();
        for p in base.parameters() {
            p.set_data(vec![0.; p.numel()]).unwrap();
        }
        let row = ChoiceRow {
            prompt: vec![1, 2],
            actions: [3, 4],
            correct: 4,
        };
        let result = train_impl(
            &mut base,
            &[row],
            ChoiceOptions {
                seed: 1,
                candidates: 2,
                ..opts()
            },
            112,
        )
        .unwrap();
        assert_eq!(result.groups[0].samples, [3, 3]);
        assert_eq!(result.groups[0].rewards, [0, 0]);
        assert_eq!(result.applied_updates, 0);
        assert_eq!(result.optimizer_moment_cells, 0);
        assert!(result.artifact.is_none());
    }

    #[test]
    fn real_tiny_native_choice_update() {
        // Deterministic random tiny-model *fixture*, never claimed real pretrained results.
        let mut base = CausalLanguageModel::new(micro(), 0., 7).unwrap();
        let original = base.state_dict();
        let rows = [
            ChoiceRow {
                prompt: vec![1, 2],
                actions: [3, 4],
                correct: 3,
            },
            ChoiceRow {
                prompt: vec![1, 6],
                actions: [4, 5],
                correct: 5,
            },
        ];
        validate_choice_rows(&base.config, &rows).unwrap();
        let result = train_impl(&mut base, &rows, opts(), 112).unwrap();
        assert_eq!(result.groups.len(), 2);
        assert!(result.applied_updates > 0);
        assert!(result.artifact.is_some());
        assert!(result.groups.iter().all(|g| {
            g.samples
                .iter()
                .zip(&g.rewards)
                .all(|(&action, &reward)| reward == u8::from(action == g.correct))
        }));
        assert!(state_equal(&original, &base.state_dict()));
        assert!(base.is_training());
    }
}
