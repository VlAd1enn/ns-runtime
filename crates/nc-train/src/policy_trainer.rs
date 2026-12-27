//! Bounded native CPU policy training over an actual causal transformer.
//!
//! Rollouts are sampled autoregressively from the unmodified categorical model
//! policy (temperature 1, no filtering). The stored behavior log probabilities
//! remain detached across GRPO updates. DPO pairs retain detached reference
//! scores. For both objectives gradients flow through response-only log-softmax
//! and gather into the transformer, then the existing CPU optimizer, scaler and
//! scheduler. No model files are read or written by these methods.
//!
//! Dropout is disabled for consistent scoring and restored afterward. This is
//! a CPU reference implementation consumed by the `nct policy` subcommand.

use nc_autograd::{GradTensor, GradientStore, Graph, ParameterStore};
use nc_loss::grpo::{Completion, GrpoConfig, GrpoDiagnostics, verified_reward};
use nc_loss::preference::{PreferencePair, dpo_loss, rejection_sample};
use nc_nn::{CausalLanguageModel, Module, Rng};
use nc_optim::Optimizer;
use nc_scheduler::LrScheduler;

use crate::{CpuTransformerTrainer, TrainError};

pub const MAX_GROUP: usize = 64;
pub const MAX_RESPONSE: usize = 128;
pub const MAX_CONTEXT: usize = 512;
pub const MAX_SCORE_CELLS: usize = 2_097_152;
pub const MAX_WORK_CELLS: usize = 16_777_216;
pub const MAX_POLICY_PARAMS: usize = 25_000_000;

/// Dedicated offline DPO research envelope. This does not change standard
/// rollout, reference-model, or general scoring limits.
pub const DPO25_CONTEXT: usize = 64;
pub const DPO25_MAX_BUDGET_MIB: u64 = 4096;

#[derive(Clone, Copy, Debug)]
pub struct Dpo25Admission {
    weights: u64,
    activations: u64,
    required: u64,
}

impl Dpo25Admission {
    /// Preflight exact RustAI-25M v2.5 geometry before constructing the model.
    /// Charges full 64-token capacity even for short input; one model, one
    /// pair/update, sequential response/backward graphs, FP32 AdamW. These are
    /// conservative admission charges, not measurements or hard OS RAM limits.
    pub fn new(cfg: &nc_core::ModelConfig, budget_mib: u64) -> Result<Self, TrainError> {
        if cfg != &nc_nn::presets::rustai_25m()
            || cfg.param_count() != Some(25_176_960)
            || !(1..=DPO25_MAX_BUDGET_MIB).contains(&budget_mib)
        {
            return Err(invalid("unsupported DPO25 geometry or RAM budget"));
        }
        let bytes = |n: usize| {
            u64::try_from(n)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| invalid("DPO25 byte overflow"))
        };
        let weights = bytes(
            cfg.param_count()
                .ok_or_else(|| invalid("DPO25 count overflow"))?,
        )?;
        // Everything below has passed the exact geometry comparison above.
        let s = DPO25_CONTEXT;
        let activation_floats = cfg.n_layers
            * (
                64 * s * (cfg.d_model + cfg.d_ff) // taped activations, gradients and op temporaries
            + 4 * cfg.n_heads * s * s // conservative dense attention work
            + 4 * cfg.max_seq_len * cfg.head_dim()
                // full RoPE tables and copies
            )
            + 16 * s * cfg.vocab_size; // logits, log-softmax and backwards
        let activations = bytes(activation_floats)?;
        // 16 FP32-equivalent weight payloads cover optimizer/grad stores, loader
        // or checkpoint snapshots and serialization growth; see admission note.
        let required = weights
            .checked_mul(16)
            .and_then(|n| n.checked_add(activations))
            .and_then(|n| n.checked_add(256 << 20))
            .ok_or_else(|| invalid("DPO25 admission estimate overflow"))?;
        if required > budget_mib * (1 << 20) {
            return Err(TrainError::Config(format!(
                "DPO25 requires {required} estimated bytes; budget {budget_mib} MiB"
            )));
        }
        Ok(Self {
            weights,
            activations,
            required,
        })
    }

    pub const fn weight_bytes(self) -> u64 {
        self.weights
    }
    pub const fn activation_reserve_bytes(self) -> u64 {
        self.activations
    }
    pub const fn required_bytes(self) -> u64 {
        self.required
    }
}

fn invalid(m: &str) -> TrainError {
    TrainError::Config(m.into())
}

/// Fixed autoregressive sampling bounds and independent replay seed.
#[derive(Clone, Copy, Debug)]
pub struct RolloutConfig {
    pub candidates: usize,
    /// Includes the EOS token, when sampled.
    pub max_new_tokens: usize,
    pub eos: usize,
    pub seed: u64,
}

/// One generated completion; IDs include EOS if it was actually sampled.
#[derive(Clone, Debug, PartialEq)]
pub struct Rollout {
    tokens: Vec<usize>,
    old_logp: Vec<f32>,
    reference_logp: Option<Vec<f32>>,
    ended: bool,
    reward: f32,
}
impl Rollout {
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }
    pub fn old_logp(&self) -> &[f32] {
        &self.old_logp
    }
    pub fn reference_logp(&self) -> Option<&[f32]> {
        self.reference_logp.as_deref()
    }
    pub fn ended(&self) -> bool {
        self.ended
    }
    pub fn reward(&self) -> f32 {
        self.reward
    }
}

/// A group produced by rollout sampling for a single prompt. Its behavior
/// policy and verifiable rewards remain fixed through later optimizer steps.
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutGroup {
    prompt: Vec<usize>,
    rollouts: Vec<Rollout>,
}
impl RolloutGroup {
    pub fn prompt(&self) -> &[usize] {
        &self.prompt
    }
    pub fn rollouts(&self) -> &[Rollout] {
        &self.rollouts
    }
    pub fn mean_reward(&self) -> f32 {
        self.rollouts.iter().map(|r| r.reward).sum::<f32>() / self.rollouts.len() as f32
    }
}

/// A preference pair with a permanently detached reference score for each
/// response. Use a separate frozen reference model to prepare these pairs.
#[derive(Clone, Debug)]
pub struct DpoPair {
    prompt: Vec<usize>,
    preferred: Vec<usize>,
    rejected: Vec<usize>,
    admission: Option<Dpo25Admission>,
    reference_preferred: f32,
    reference_rejected: f32,
}

/// Actual model rollouts and their exact-verifier rejection-sampling result.
/// Indices refer to the unchanged group. A missing class means no pair and no
/// fabricated label. The pair is ready for DPO with detached reference scores.
#[derive(Clone, Debug)]
pub struct RejectionPreference {
    group: RolloutGroup,
    preferred_index: Option<usize>,
    rejected_index: Option<usize>,
    pair: Option<DpoPair>,
}

impl RejectionPreference {
    pub fn group(&self) -> &RolloutGroup {
        &self.group
    }
    pub fn preferred_index(&self) -> Option<usize> {
        self.preferred_index
    }
    pub fn rejected_index(&self) -> Option<usize> {
        self.rejected_index
    }
    pub fn pair(&self) -> Option<&DpoPair> {
        self.pair.as_ref()
    }
}

/// Report one actual attempted CPU optimizer update. Zero objective gradients
/// do not advance the optimizer, scheduler or scaler (including weight decay).
#[derive(Clone, Copy, Debug)]
pub struct PolicyStep {
    pub loss: f64,
    pub grad_norm: f32,
    pub applied: bool,
    pub skipped_overflow: bool,
    pub scored_tokens: usize,
}

fn validate_model(model: &CausalLanguageModel) -> Result<(), TrainError> {
    if model.config.vocab_size < 2
        || model
            .config
            .param_count()
            .is_none_or(|n| n > MAX_POLICY_PARAMS)
    {
        return Err(invalid(
            "policy model exceeds CPU reference parameter bound",
        ));
    }
    Ok(())
}
fn validate_context(
    model: &CausalLanguageModel,
    prompt: &[usize],
    response_len: usize,
) -> Result<usize, TrainError> {
    validate_scoped_context(model, prompt, response_len, None)
}

fn validate_scoped_context(
    model: &CausalLanguageModel,
    prompt: &[usize],
    response_len: usize,
    admission: Option<Dpo25Admission>,
) -> Result<usize, TrainError> {
    let context_cap = if admission.is_some() {
        if model.config != nc_nn::presets::rustai_25m() {
            return Err(invalid(
                "DPO25 admission cannot be used with a different geometry",
            ));
        }
        DPO25_CONTEXT
    } else {
        validate_model(model)?;
        MAX_CONTEXT
    };
    if prompt.is_empty() || !(1..=MAX_RESPONSE).contains(&response_len) {
        return Err(invalid("empty prompt or invalid response length"));
    }
    let len = prompt
        .len()
        .checked_add(response_len)
        .filter(|&n| n <= context_cap && n <= model.config.max_seq_len)
        .ok_or_else(|| invalid("policy context exceeds model/reference limit"))?
        - 1;
    if prompt.iter().any(|&id| id >= model.config.vocab_size) {
        return Err(invalid("prompt token outside vocabulary"));
    }
    len.checked_mul(model.config.vocab_size)
        .filter(|&n| n <= MAX_SCORE_CELLS)
        .ok_or_else(|| invalid("policy score tensor exceeds bound"))
}
fn validate_response(
    model: &CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
) -> Result<usize, TrainError> {
    validate_scoped_response(model, prompt, response, None)
}
fn validate_scoped_response(
    model: &CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
    admission: Option<Dpo25Admission>,
) -> Result<usize, TrainError> {
    let cells = validate_scoped_context(model, prompt, response.len(), admission)?;
    if response.iter().any(|&id| id >= model.config.vocab_size) {
        return Err(invalid("response token outside vocabulary"));
    }
    Ok(cells)
}
fn add_work(work: &mut usize, amount: usize) -> Result<(), TrainError> {
    *work = work
        .checked_add(amount)
        .filter(|&n| n <= MAX_WORK_CELLS)
        .ok_or_else(|| invalid("policy aggregate score-work budget exceeded"))?;
    Ok(())
}
fn validate_reference(
    policy: &CausalLanguageModel,
    reference: &CausalLanguageModel,
) -> Result<(), TrainError> {
    validate_model(reference)?;
    if policy.config.vocab_size != reference.config.vocab_size {
        return Err(invalid("policy/reference vocabulary mismatch"));
    }
    // A reference with shared Parameter storage is not frozen independently.
    let p = policy.parameters();
    if reference
        .parameters()
        .iter()
        .any(|r| p.iter().any(|a| a.id == r.id))
    {
        return Err(invalid("reference must not share policy parameters"));
    }
    Ok(())
}

fn in_eval<T>(
    model: &mut CausalLanguageModel,
    f: impl FnOnce(&CausalLanguageModel) -> Result<T, TrainError>,
) -> Result<T, TrainError> {
    let was_training = model.is_training();
    model.eval();
    let result = f(model);
    model.set_training(was_training);
    result
}

/// One target log probability per response token; excludes all prompt targets.
fn response_tensor(
    model: &CausalLanguageModel,
    graph: &Graph,
    prompt: &[usize],
    response: &[usize],
    admission: Option<Dpo25Admission>,
) -> Result<GradTensor, TrainError> {
    validate_scoped_response(model, prompt, response, admission)?;
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(&response[..response.len() - 1]);
    let logits = model.forward(graph, &ids, 1, ids.len())?;
    let selected = logits
        .slice(1, prompt.len() - 1, ids.len())?
        .log_softmax(2)?
        .gather(2, &[1, response.len(), 1], response)?;
    Ok(selected)
}
fn score(
    model: &CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
) -> Result<Vec<f32>, TrainError> {
    score_scoped(model, prompt, response, None)
}
fn score_scoped(
    model: &CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
    admission: Option<Dpo25Admission>,
) -> Result<Vec<f32>, TrainError> {
    let graph = Graph::inference_mode();
    let values = response_tensor(model, &graph, prompt, response, admission)?.data_vec();
    if values.iter().any(|&v| !v.is_finite() || v > 0.) {
        return Err(invalid("invalid response log probability"));
    }
    Ok(values)
}

/// Score a response without mutating parameters, with teacher forcing and a
/// bounded context. Useful for evaluation and detached reference preparation.
pub fn score_response(
    model: &mut CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
) -> Result<Vec<f32>, TrainError> {
    in_eval(model, |m| score(m, prompt, response))
}

/// Read-only, 64-token score only after explicit RustAI-25M admission.
pub fn score_dpo25_response(
    model: &mut CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
    admission: Dpo25Admission,
) -> Result<Vec<f32>, TrainError> {
    in_eval(model, |m| {
        score_scoped(m, prompt, response, Some(admission))
    })
}

fn sample_one(
    model: &CausalLanguageModel,
    prefix: &[usize],
    rng: &mut Rng,
) -> Result<(usize, f32), TrainError> {
    let graph = Graph::inference_mode();
    let logits = model.forward(&graph, prefix, 1, prefix.len())?;
    let logp = logits
        .slice(1, prefix.len() - 1, prefix.len())?
        .log_softmax(2)?
        .data_vec();
    if logp.iter().any(|&v| !v.is_finite() || v > 0.) {
        return Err(invalid("invalid rollout categorical log probabilities"));
    }
    let total: f64 = logp.iter().map(|&v| f64::from(v).exp()).sum();
    if !total.is_finite() || total <= 0. {
        return Err(invalid("invalid rollout categorical mass"));
    }
    let mut draw = rng.next_f64() * total;
    // Rounding at the end of the cumulative sum is handled by last_positive.
    let mut last_positive = None;
    for (i, &v) in logp.iter().enumerate() {
        let w = f64::from(v).exp();
        if w > 0. {
            last_positive = Some((i, v));
            if draw < w {
                return Ok((i, v));
            }
            draw -= w;
        }
    }
    last_positive.ok_or_else(|| invalid("empty rollout categorical mass"))
}

fn sum_lp(lp: &[f32]) -> Result<f32, TrainError> {
    let total = lp.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    if total.is_finite() && total <= 0. {
        Ok(total)
    } else {
        Err(invalid("invalid sequence log probability"))
    }
}

// Keep only parameter gradients in a local accumulator until all objective
// validation and backward passes succeed. No partially accumulated trainer
// gradients or optimizer state on error.
fn backward(
    model: &CausalLanguageModel,
    store: &ParameterStore,
    totals: &mut GradientStore,
    input: (&[usize], &[usize], Option<Dpo25Admission>),
    seed: &[f32],
    scale: f32,
) -> Result<(), TrainError> {
    let g = Graph::new();
    let (prompt, response, admission) = input;
    let response_t = response_tensor(model, &g, prompt, response, admission)?;
    accumulate_response_gradient(store, totals, &response_t, seed, scale)
}

fn accumulate_response_gradient(
    store: &ParameterStore,
    totals: &mut GradientStore,
    response_t: &GradTensor,
    seed: &[f32],
    scale: f32,
) -> Result<(), TrainError> {
    let scaled: Vec<_> = seed.iter().map(|&x| x * scale).collect();
    let grads = response_t
        .graph()
        .backward_with_grad(response_t, &scaled, false)?;
    for p in store.params() {
        if p.requires_grad
            && let Some((shape, grad)) = grads.get_with_shape(p.id)
        {
            totals.add_grad(p.id, shape, grad);
        }
    }
    Ok(())
}

impl CpuTransformerTrainer {
    /// Generate a real on-policy group. The answer reference excludes EOS;
    /// only an exact, complete match receives 1. Truncation and malformed
    /// completions receive 0; EOS itself participates in policy gradients.
    /// Optional reference scoring uses a distinct frozen model.
    pub fn rollout_exact(
        &mut self,
        prompt: &[usize],
        expected: &[usize],
        plan: RolloutConfig,
        mut reference: Option<&mut CausalLanguageModel>,
    ) -> Result<RolloutGroup, TrainError> {
        if !(2..=MAX_GROUP).contains(&plan.candidates)
            || !(1..=MAX_RESPONSE).contains(&plan.max_new_tokens)
            || plan.eos >= self.model.config.vocab_size
            || expected.is_empty()
            || expected.len() >= plan.max_new_tokens
            || expected
                .iter()
                .any(|&t| t == plan.eos || t >= self.model.config.vocab_size)
        {
            return Err(invalid("invalid rollout bounds or expected answer"));
        }
        let max_cells = validate_context(&self.model, prompt, plan.max_new_tokens)?;
        let mut work = 0;
        add_work(
            &mut work,
            max_cells
                .checked_mul(plan.candidates * plan.max_new_tokens)
                .ok_or_else(|| invalid("rollout work overflow"))?,
        )?;
        if let Some(r) = reference.as_ref() {
            validate_reference(&self.model, r)?;
            let cells = validate_context(r, prompt, plan.max_new_tokens)?;
            add_work(&mut work, cells * plan.candidates)?;
        }
        let mut rng = Rng::seed_from_u64(if plan.seed == 0x9E37_79B9_7F4A_7C15 {
            0
        } else {
            plan.seed
        });
        let rollouts = in_eval(&mut self.model, |m| {
            let mut out = Vec::with_capacity(plan.candidates);
            for _ in 0..plan.candidates {
                let mut prefix = prompt.to_vec();
                let mut tokens = Vec::new();
                let mut old_logp = Vec::new();
                let mut ended = false;
                for _ in 0..plan.max_new_tokens {
                    let (token, lp) = sample_one(m, &prefix, &mut rng)?;
                    tokens.push(token);
                    old_logp.push(lp);
                    if token == plan.eos {
                        ended = true;
                        break;
                    }
                    prefix.push(token);
                }
                let reward = verified_reward(ended && tokens[..tokens.len() - 1] == *expected);
                let reference_logp = if let Some(r) = reference.as_deref_mut() {
                    Some(score_response(r, prompt, &tokens)?)
                } else {
                    None
                };
                out.push(Rollout {
                    tokens,
                    old_logp,
                    reference_logp,
                    ended,
                    reward,
                });
            }
            Ok(out)
        })?;
        Ok(RolloutGroup {
            prompt: prompt.to_vec(),
            rollouts,
        })
    }

    /// Generate a bounded real model candidate pool, then rejection-sample one
    /// exact complete answer and one complete incorrect answer. For behavior q
    /// the two unnormalized target distributions are q*I(correct, EOS) and
    /// q*I(incorrect, EOS). Thus their explicit log(target/q) is 0 for eligible
    /// completions and -infinity otherwise, with log envelope 0. Independent
    /// seeded uniform draws use the native rejection-sampling primitive.
    ///
    /// The caller supplies the trusted exact answer (without EOS); truncated
    /// candidates are not used as either preference label. If either class is
    /// absent, return no pair and leave the policy/reference parameters intact.
    /// No optimizer step or checkpoint write occurs here. The selected pair
    /// can be passed to `dpo_step`.
    pub fn rejection_preference_exact(
        &mut self,
        reference: &mut CausalLanguageModel,
        prompt: &[usize],
        expected: &[usize],
        plan: RolloutConfig,
    ) -> Result<RejectionPreference, TrainError> {
        let group = self.rollout_exact(prompt, expected, plan, Some(reference))?;
        let mut good = Vec::with_capacity(group.rollouts.len());
        let mut bad = Vec::with_capacity(group.rollouts.len());
        for r in &group.rollouts {
            good.push(if r.ended && r.reward == 1. {
                0.
            } else {
                f64::NEG_INFINITY
            });
            bad.push(if r.ended && r.reward == 0. {
                0.
            } else {
                f64::NEG_INFINITY
            });
        }
        // Independent random stream from the categorical rollout generator.
        let seed = plan.seed ^ 0xD1B5_4A32_D192_ED03;
        let mut rng = Rng::seed_from_u64(if seed == 0x9E37_79B9_7F4A_7C15 {
            0
        } else {
            seed
        });
        let ug: Vec<_> = (0..good.len()).map(|_| rng.next_f64()).collect();
        let ub: Vec<_> = (0..bad.len()).map(|_| rng.next_f64()).collect();
        let preferred_index = rejection_sample(&good, 0., &ug)?;
        let rejected_index = rejection_sample(&bad, 0., &ub)?;
        let pair = match (preferred_index, rejected_index) {
            (Some(i), Some(j)) => {
                let p = &group.rollouts[i];
                let r = &group.rollouts[j];
                let p_ref = p
                    .reference_logp
                    .as_deref()
                    .ok_or_else(|| invalid("missing preferred reference score"))?;
                let r_ref = r
                    .reference_logp
                    .as_deref()
                    .ok_or_else(|| invalid("missing rejected reference score"))?;
                Some(DpoPair {
                    prompt: prompt.to_vec(),
                    preferred: p.tokens.clone(),
                    rejected: r.tokens.clone(),
                    admission: None,
                    reference_preferred: sum_lp(p_ref)?,
                    reference_rejected: sum_lp(r_ref)?,
                })
            }
            _ => None,
        };
        Ok(RejectionPreference {
            group,
            preferred_index,
            rejected_index,
            pair,
        })
    }

    /// Supervised fine-tuning on the sampled completions which passed the
    /// exact verifier. Unlike rejection-DPO, no negative or reference policy
    /// is needed. The loss is the mean negative log probability over accepted
    /// response tokens including EOS. No optimizer attempt is counted if
    /// sampling produced no positives; a missing signal is never fabricated.
    pub fn rejection_sft_step(
        &mut self,
        group: &RolloutGroup,
    ) -> Result<Option<PolicyStep>, TrainError> {
        let accepted: Vec<_> = group
            .rollouts
            .iter()
            .filter(|r| r.ended && r.reward == 1.)
            .collect();
        if accepted.is_empty() {
            return Ok(None);
        }
        let (mut scored, mut all, mut work) = (0, 0, 0);
        for r in &accepted {
            add_work(
                &mut work,
                2 * validate_response(&self.model, &group.prompt, &r.tokens)?,
            )?;
            scored += r.tokens.len();
            all += group.prompt.len() + r.tokens.len();
        }
        let seed = -1.0 / scored as f32;
        let scale = self.scaler.scale();
        let store = &self.store;
        let (loss, totals) = in_eval(&mut self.model, |m| {
            let mut nll = 0.0;
            let mut totals = GradientStore::new();
            for r in &accepted {
                let graph = Graph::new();
                let t = response_tensor(m, &graph, &group.prompt, &r.tokens, None)?;
                for lp in t.data_vec() {
                    if !lp.is_finite() || lp > 0.0 {
                        return Err(invalid("invalid rejection-SFT log probability"));
                    }
                    nll -= f64::from(lp);
                }
                accumulate_response_gradient(
                    store,
                    &mut totals,
                    &t,
                    &vec![seed; r.tokens.len()],
                    scale,
                )?;
            }
            Ok((nll / scored as f64, totals))
        })?;
        self.finish_policy_step(loss, totals, true, scored, all)
            .map(Some)
    }

    /// Replay one frozen rollout group through the current policy and update
    /// the actual transformer parameters. KL requires reference-scored rollouts.
    pub fn grpo_step(
        &mut self,
        group: &RolloutGroup,
        objective: GrpoConfig,
    ) -> Result<PolicyStep, TrainError> {
        self.grpo_step_inner(group, objective, false)
            .map(|(step, _)| step)
    }

    /// Also return pre-update rollout diagnostics. Unpenalized frozen-reference
    /// monitoring requires passing the reference when collecting the group.
    pub fn grpo_step_with_diagnostics(
        &mut self,
        group: &RolloutGroup,
        objective: GrpoConfig,
    ) -> Result<(PolicyStep, GrpoDiagnostics), TrainError> {
        self.grpo_step_inner(group, objective, true)
    }

    fn grpo_step_inner(
        &mut self,
        group: &RolloutGroup,
        objective: GrpoConfig,
        monitor_reference: bool,
    ) -> Result<(PolicyStep, GrpoDiagnostics), TrainError> {
        let mut work = 0;
        let mut scored = 0usize;
        let mut all = 0usize;
        for r in &group.rollouts {
            let n = validate_response(&self.model, &group.prompt, &r.tokens)?;
            add_work(&mut work, 2 * n)?;
            if objective.kl_beta > 0. && r.reference_logp.is_none() {
                return Err(invalid("GRPO KL requires detached reference scores"));
            }
            scored += r.tokens.len();
            all += group.prompt.len() + r.tokens.len();
        }
        let scale = self.scaler.scale();
        let store = &self.store;
        let (loss, totals, signal, diagnostics) = in_eval(&mut self.model, |m| {
            let policies: Vec<_> = group
                .rollouts
                .iter()
                .map(|r| score(m, &group.prompt, &r.tokens))
                .collect::<Result<_, _>>()?;
            let masks: Vec<_> = policies.iter().map(|p| vec![true; p.len()]).collect();
            let completions: Vec<_> = group
                .rollouts
                .iter()
                .zip(&policies)
                .zip(&masks)
                .map(|((r, p), mask)| Completion {
                    policy_logp: p,
                    old_logp: &r.old_logp,
                    reference_logp: r
                        .reference_logp
                        .as_deref()
                        .filter(|_| monitor_reference || objective.kl_beta > 0.),
                    response_mask: mask,
                    reward: r.reward,
                })
                .collect();
            let (result, diagnostics) = objective.evaluate_with_diagnostics(&completions)?;
            let mut totals = GradientStore::new();
            let signal = result.grad_logp.iter().any(|&x| x != 0.);
            let mut offset = 0;
            if signal {
                for r in &group.rollouts {
                    let end = offset + r.tokens.len();
                    backward(
                        m,
                        store,
                        &mut totals,
                        (&group.prompt, &r.tokens, None),
                        &result.grad_logp[offset..end],
                        scale,
                    )?;
                    offset = end;
                }
            }
            Ok((result.loss, totals, signal, diagnostics))
        })?;
        let step = self.finish_policy_step(loss, totals, signal, scored, all)?;
        Ok((step, diagnostics))
    }

    /// Prepare a labelled preference pair; reference log probabilities are
    /// evaluated once and detached. Reference must own independent parameters.
    pub fn prepare_dpo_pair(
        &self,
        reference: &mut CausalLanguageModel,
        prompt: &[usize],
        preferred: &[usize],
        rejected: &[usize],
    ) -> Result<DpoPair, TrainError> {
        if preferred == rejected {
            return Err(invalid(
                "DPO requires different preferred/rejected responses",
            ));
        }
        validate_reference(&self.model, reference)?;
        validate_response(&self.model, prompt, preferred)?;
        validate_response(&self.model, prompt, rejected)?;
        validate_response(reference, prompt, preferred)?;
        validate_response(reference, prompt, rejected)?;
        let p = sum_lp(&score_response(reference, prompt, preferred)?)?;
        let r = sum_lp(&score_response(reference, prompt, rejected)?)?;
        Ok(DpoPair {
            prompt: prompt.to_vec(),
            preferred: preferred.to_vec(),
            rejected: rejected.to_vec(),
            admission: None,
            reference_preferred: p,
            reference_rejected: r,
        })
    }

    /// Cache reference log-probabilities directly from the initial policy. All
    /// fixed-label pairs are prepared before the first attempted update.
    /// Never constructs a duplicate model or retains the scoring graph.
    pub fn prepare_initial_dpo_pair(
        &mut self,
        prompt: &[usize],
        preferred: &[usize],
        rejected: &[usize],
        admission: Option<Dpo25Admission>,
    ) -> Result<DpoPair, TrainError> {
        if self.progress.attempted_steps != 0
            || self.progress.global_step != 0
            || self.optimizer.global_step() != 0
        {
            return Err(invalid(
                "DPO initial-reference scores must precede all optimizer attempts",
            ));
        }
        if preferred == rejected {
            return Err(invalid(
                "DPO requires different preferred/rejected responses",
            ));
        }
        validate_scoped_response(&self.model, prompt, preferred, admission)?;
        validate_scoped_response(&self.model, prompt, rejected, admission)?;
        let (p, r) = in_eval(&mut self.model, |m| {
            Ok((
                sum_lp(&score_scoped(m, prompt, preferred, admission)?)?,
                sum_lp(&score_scoped(m, prompt, rejected, admission)?)?,
            ))
        })?;
        Ok(DpoPair {
            prompt: prompt.to_vec(),
            preferred: preferred.to_vec(),
            rejected: rejected.to_vec(),
            reference_preferred: p,
            reference_rejected: r,
            admission,
        })
    }

    /// DPO with a mean over labelled pairs and full sequence response logp sums.
    /// Gradients propagate through both preferred and rejected completions.
    pub fn dpo_step(&mut self, pairs: &[DpoPair], beta: f32) -> Result<PolicyStep, TrainError> {
        if pairs.is_empty() || pairs.len() > MAX_GROUP || !beta.is_finite() || beta <= 0. {
            return Err(invalid("invalid DPO batch or beta"));
        }
        let mut work = 0;
        let mut scored = 0;
        let mut all = 0;
        for p in pairs {
            if p.admission.is_some()
                && (pairs.len() != 1
                    || self.progress.attempted_steps >= 8
                    || self.param_count() != 25_176_960
                    || self.cfg.optimizer_8bit
                    || self.cfg.precision != nc_amp::Precision::Fp32)
            {
                return Err(invalid(
                    "DPO25 requires actual 25M parameters, one pair, at most eight attempts and FP32 AdamW",
                ));
            }
            for response in [&p.preferred, &p.rejected] {
                add_work(
                    &mut work,
                    2 * validate_scoped_response(&self.model, &p.prompt, response, p.admission)?,
                )?;
                scored += response.len();
                all += p.prompt.len() + response.len();
            }
        }
        let store = &self.store;
        let scale = self.scaler.scale();
        let (loss, totals, signal) = in_eval(&mut self.model, |m| {
            let mut batch = Vec::with_capacity(pairs.len());
            for p in pairs {
                batch.push(PreferencePair {
                    policy_preferred: sum_lp(&score_scoped(
                        m,
                        &p.prompt,
                        &p.preferred,
                        p.admission,
                    )?)?,
                    policy_rejected: sum_lp(&score_scoped(
                        m,
                        &p.prompt,
                        &p.rejected,
                        p.admission,
                    )?)?,
                    reference_preferred: p.reference_preferred,
                    reference_rejected: p.reference_rejected,
                });
            }
            let out = dpo_loss(beta, &batch)?;
            let signal = out.policy_gradients.iter().flatten().any(|&x| x != 0.);
            let mut totals = GradientStore::new();
            if signal {
                for (p, g) in pairs.iter().zip(out.policy_gradients) {
                    backward(
                        m,
                        store,
                        &mut totals,
                        (&p.prompt, &p.preferred, p.admission),
                        &vec![g[0]; p.preferred.len()],
                        scale,
                    )?;
                    backward(
                        m,
                        store,
                        &mut totals,
                        (&p.prompt, &p.rejected, p.admission),
                        &vec![g[1]; p.rejected.len()],
                        scale,
                    )?;
                }
            }
            Ok((out.loss, totals, signal))
        })?;
        self.finish_policy_step(loss, totals, signal, scored, all)
    }

    fn finish_policy_step(
        &mut self,
        loss: f64,
        totals: GradientStore,
        signal: bool,
        scored: usize,
        all: usize,
    ) -> Result<PolicyStep, TrainError> {
        // Reserve all possible counters before changing optimizer or trainer state.
        let inc = |x: u64, n: u64| {
            x.checked_add(n)
                .ok_or_else(|| invalid("policy progress counter overflow"))
        };
        let attempted = inc(self.progress.attempted_steps, 1)?;
        let next_global = inc(self.progress.global_step, 1)?;
        let next_success = inc(self.progress.successful_optimizer_steps, 1)?;
        let next_skipped = inc(self.progress.skipped_steps, 1)?;
        let next_tokens = inc(self.progress.tokens_seen, all as u64)?;
        let next_sup = inc(self.progress.supervised_tokens_seen, scored as u64)?;
        inc(self.scheduler.current_step(), 1)?;
        inc(self.optimizer.global_step(), 1)?;
        let lr = self.scheduler.lr_at(self.progress.scheduler_step);
        if !lr.is_finite() || lr < 0. || !loss.is_finite() {
            return Err(invalid("invalid optimizer learning rate or objective"));
        }
        self.optimizer.zero_grad(&self.store);
        self.store.accumulate_from(&totals, 1.);
        let ok = !signal || self.scaler.unscale_and_check(&self.store);
        let norm = if ok && signal {
            self.store.clip_grad_norm(self.cfg.grad_clip)
        } else {
            0.
        };
        let finite = ok && norm.is_finite();
        let applied = finite && signal && norm > 0.;
        if applied {
            self.optimizer.set_lr(lr);
            self.optimizer.step(&self.store);
            self.scheduler.step();
        }
        if signal {
            self.scaler.update(finite);
        }
        self.optimizer.zero_grad(&self.store);
        self.progress.attempted_steps = attempted;
        if applied {
            self.progress.global_step = next_global;
            self.progress.successful_optimizer_steps = next_success;
        } else {
            self.progress.skipped_steps = next_skipped;
        }
        self.progress.scheduler_step = self.scheduler.current_step();
        self.progress.current_lr = lr;
        self.progress.tokens_seen = next_tokens;
        self.progress.supervised_tokens_seen = next_sup;
        self.progress.last_train_loss = loss;
        Ok(PolicyStep {
            loss,
            grad_norm: norm,
            applied,
            skipped_overflow: !finite,
            scored_tokens: scored,
        })
    }
}
