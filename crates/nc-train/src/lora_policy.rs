//! Small, explicit native FP32 LoRA-DPO research envelope.
//! Reference scores are cached from the frozen original *before* all updates.
//! Only adapter gradients/moments are retained; each response graph is freed
//! before constructing the next. No file or network operations in this module.
use crate::{TrainError, policy_trainer::score_response};
use nc_autograd::{GradTensor, GradientStore, Graph, ParameterStore};
use nc_core::ModelConfig;
use nc_loss::preference::{PreferencePair, dpo_loss};
use nc_nn::{CausalLanguageModel, LoraConfig, LoraTransformer, Module, StateDict, presets};
use nc_optim::{AdamW, AdamWConfig, Optimizer};
use std::collections::BTreeSet;
use std::time::Instant;

pub const LORA_DPO_MAX_ROWS: usize = 8;
pub const LORA_DPO_MAX_CONTEXT: usize = 128;
pub const LORA_DPO_MAX_RESPONSE: usize = 32;
pub const LORA_DPO_MAX_BUDGET_MIB: u64 = 1024;
pub const LORA_DPO_BASE_PARAMS: usize = 5_029_824;
pub const LORA_DPO_TRAINABLE_PARAMS: usize = 26_880;
pub const LORA_DPO25_MAX_ROWS: usize = 4;
pub const LORA_DPO25_MAX_CONTEXT: usize = 64;
pub const LORA_DPO25_MAX_BUDGET_MIB: u64 = 3072;
pub const LORA_DPO25_BASE_PARAMS: usize = 25_176_960;
pub const LORA_DPO25_TRAINABLE_PARAMS: usize = 71_680;

#[derive(Debug, Clone)]
pub struct LoraDpoRow {
    pub prompt: Vec<usize>,
    pub preferred: Vec<usize>,
    pub rejected: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct LoraDpoOptions {
    pub seed: u64,
    pub lr: f64,
    pub beta: f32,
    pub ram_budget_mib: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct LoraDpoAdmission {
    required_bytes: u64,
}

impl LoraDpoAdmission {
    /// Charge the exact known 5M geometry, full 128 token activation capacity,
    /// base/verification/export copies, adapter moments/temporaries, and
    /// runtime headroom before the CLI allocates weights. Not an OS hard cap.
    pub fn new(cfg: &ModelConfig, options: LoraDpoOptions) -> Result<Self, TrainError> {
        if !options.beta.is_finite() || !(0. < options.beta && options.beta <= 10.) {
            return Err(invalid("unsupported LoRA-DPO beta"));
        }
        Self::for_adapter(cfg, options.lr, options.ram_budget_mib)
    }

    pub(crate) fn for_adapter(
        cfg: &ModelConfig,
        lr: f64,
        ram_budget_mib: u64,
    ) -> Result<Self, TrainError> {
        if cfg != &presets::rustai_5m()
            || cfg.param_count() != Some(LORA_DPO_BASE_PARAMS)
            || !(1..=LORA_DPO_MAX_BUDGET_MIB).contains(&ram_budget_mib)
            || !lr.is_finite()
            || !(0. < lr && lr <= 0.01)
        {
            return Err(invalid(
                "unsupported 5M adapter geometry, budget or learning rate",
            ));
        }
        let s = LORA_DPO_MAX_CONTEXT as u64;
        let (l, d, ff, h, window, hd, v) = (
            cfg.n_layers as u64,
            cfg.d_model as u64,
            cfg.d_ff as u64,
            cfg.n_heads as u64,
            cfg.max_seq_len as u64,
            cfg.head_dim() as u64,
            cfg.vocab_size as u64,
        );
        // All arithmetic follows exact model comparison above.
        let graph = 4 * (l * (64 * s * (d + ff) + 4 * h * s * s + 4 * window * hd) + 16 * s * v);
        let required_bytes = 12 * 4 * LORA_DPO_BASE_PARAMS as u64
            + 24 * LORA_DPO_TRAINABLE_PARAMS as u64
            + graph
            + 256 * (1 << 20);
        if required_bytes > ram_budget_mib * (1 << 20) {
            return Err(TrainError::Config(format!(
                "LoRA-DPO needs {required_bytes} estimated bytes"
            )));
        }
        Ok(Self { required_bytes })
    }

    pub const fn required_bytes(self) -> u64 {
        self.required_bytes
    }
}

/// Separate explicit 25M native FP32 adapter-only admission. No broadened
/// full-parameter or choice-policy limits. One response graph at a time,
/// 64-token capacity, four fixed pairs and at most four optimizer updates.
#[derive(Debug, Clone, Copy)]
pub struct LoraDpo25Admission {
    required_bytes: u64,
}
impl LoraDpo25Admission {
    pub fn new(cfg: &ModelConfig, options: LoraDpoOptions) -> Result<Self, TrainError> {
        if cfg != &presets::rustai_25m()
            || cfg.param_count() != Some(LORA_DPO25_BASE_PARAMS)
            || !(1..=LORA_DPO25_MAX_BUDGET_MIB).contains(&options.ram_budget_mib)
            || !options.lr.is_finite()
            || !(0. < options.lr && options.lr <= 0.01)
            || !options.beta.is_finite()
            || !(0. < options.beta && options.beta <= 10.)
        {
            return Err(invalid(
                "unsupported exact 25M adapter geometry, budget or hyperparameter",
            ));
        }
        let s = LORA_DPO25_MAX_CONTEXT as u64;
        let (l, d, ff, h, window, hd, v) = (
            cfg.n_layers as u64,
            cfg.d_model as u64,
            cfg.d_ff as u64,
            cfg.n_heads as u64,
            cfg.max_seq_len as u64,
            cfg.head_dim() as u64,
            cfg.vocab_size as u64,
        );
        // Arithmetic is bounded by the exact equality check above. Graph is
        // sequential per response; the original is shared frozen with no full optimizer.
        let graph = 4 * (l * (64 * s * (d + ff) + 4 * h * s * s + 4 * window * hd) + 16 * s * v);
        let required_bytes = 12 * 4 * LORA_DPO25_BASE_PARAMS as u64
            + 24 * LORA_DPO25_TRAINABLE_PARAMS as u64
            + graph
            + 256 * (1 << 20);
        if required_bytes > options.ram_budget_mib * (1 << 20) {
            return Err(TrainError::Config(format!(
                "LoRA-DPO25 needs {required_bytes} estimated bytes"
            )));
        }
        Ok(Self { required_bytes })
    }
    pub const fn required_bytes(self) -> u64 {
        self.required_bytes
    }
}

/// Same row checks as the 5M route, plus the narrower independent 25M envelope.
pub fn validate_lora_dpo25_rows(cfg: &ModelConfig, rows: &[LoraDpoRow]) -> Result<(), TrainError> {
    if cfg != &presets::rustai_25m() || rows.len() > LORA_DPO25_MAX_ROWS {
        return Err(invalid(
            "LoRA-DPO25 requires exact 25M geometry, one to four rows",
        ));
    }
    validate_lora_dpo_rows(cfg, rows)?;
    for row in rows {
        if [&row.preferred, &row.rejected]
            .iter()
            .any(|r| row.prompt.len() + r.len() > LORA_DPO25_MAX_CONTEXT)
        {
            return Err(invalid("LoRA-DPO25 context exceeds 64 combined tokens"));
        }
    }
    Ok(())
}

fn invalid(message: &str) -> TrainError {
    TrainError::Config(message.into())
}

pub fn validate_lora_dpo_rows(cfg: &ModelConfig, rows: &[LoraDpoRow]) -> Result<(), TrainError> {
    if rows.is_empty() || rows.len() > LORA_DPO_MAX_ROWS {
        return Err(invalid("LoRA-DPO requires 1..8 distinct preference rows"));
    }
    let mut prompts = BTreeSet::new();
    for row in rows {
        if row.prompt.is_empty()
            || row.preferred == row.rejected
            || !prompts.insert(row.prompt.as_slice())
        {
            return Err(invalid(
                "empty or duplicate prompt, or identical preferences",
            ));
        }
        for r in [&row.preferred, &row.rejected] {
            if !(1..=LORA_DPO_MAX_RESPONSE).contains(&r.len())
                || row
                    .prompt
                    .len()
                    .checked_add(r.len())
                    .is_none_or(|n| n > LORA_DPO_MAX_CONTEXT || n > cfg.max_seq_len)
                || row.prompt.iter().chain(r).any(|&id| id >= cfg.vocab_size)
            {
                return Err(invalid("LoRA-DPO response, token or context outside bound"));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct LoraDpoStep {
    pub loss: f64,
    pub reference_preferred: f32,
    pub reference_rejected: f32,
    pub policy_preferred: f32,
    pub policy_rejected: f32,
    pub grad_norm: f64,
    pub adapter_max_change: f32,
    pub response_tokens: usize,
    pub input_tokens: usize,
}

#[derive(Debug)]
pub struct LoraDpoOutcome {
    pub config: ModelConfig,
    pub adapter_config: LoraConfig,
    pub adapter_state: StateDict,
    pub merged_state: StateDict,
    pub steps: Vec<LoraDpoStep>,
    pub trainable_params: usize,
    pub original_params: usize,
    pub optimizer_moment_cells: usize,
    pub changed_target_tensors: usize,
    pub initial_score_max_abs: f32,
    pub merged_logit_max_abs: f32,
    pub training_seconds: f64,
}

pub(crate) fn adapter_config() -> LoraConfig {
    LoraConfig {
        rank: 4,
        alpha: 8.,
        dropout: 0.,
        target_modules: vec!["wv".into(), "wo".into()],
        quantize_base: None,
    }
}

fn response_tensor(
    model: &LoraTransformer,
    g: &Graph,
    prompt: &[usize],
    response: &[usize],
) -> Result<GradTensor, TrainError> {
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(&response[..response.len() - 1]);
    Ok(model
        .forward(g, 1, ids.len(), &ids)?
        .slice(1, prompt.len() - 1, ids.len())?
        .log_softmax(2)?
        .gather(2, &[1, response.len(), 1], response)?)
}

fn sum_lp(p: &[f32]) -> Result<f32, TrainError> {
    if p.iter().any(|v| !v.is_finite() || *v > 0.) {
        return Err(invalid("invalid response log probabilities"));
    }
    let sum = p.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    if !sum.is_finite() || sum > 0. {
        return Err(invalid("invalid sequence log probability"));
    }
    Ok(sum)
}

// Internal exact-25M frozen-original scorer. The public 25M entry
// verifies geometry, data and RAM before reaching this. No duplicate model,
// no full-parameter update, no change to the ordinary full-policy scorer cap.
fn original_score(
    base: &mut CausalLanguageModel,
    prompt: &[usize],
    response: &[usize],
) -> Result<f32, TrainError> {
    if base.config != presets::rustai_25m() {
        return sum_lp(&score_response(base, prompt, response)?);
    }
    if prompt.is_empty()
        || response.is_empty()
        || prompt.len() + response.len() > LORA_DPO25_MAX_CONTEXT
    {
        return Err(invalid("invalid bounded 25M original score context"));
    }
    let g = Graph::inference_mode();
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(&response[..response.len() - 1]);
    let logits = base.forward(&g, &ids, 1, ids.len())?;
    let selected = logits
        .slice(1, prompt.len() - 1, ids.len())?
        .log_softmax(2)?
        .gather(2, &[1, response.len(), 1], response)?;
    sum_lp(&selected.data_vec())
}

fn adapter_score(
    model: &LoraTransformer,
    prompt: &[usize],
    response: &[usize],
) -> Result<f32, TrainError> {
    sum_lp(&response_tensor(model, &Graph::inference_mode(), prompt, response)?.data_vec())
}

fn accumulate(
    model: &LoraTransformer,
    store: &ParameterStore,
    base_ids: &[nc_autograd::TensorId],
    totals: &mut GradientStore,
    row: (&[usize], &[usize]),
    seed: f32,
) -> Result<(), TrainError> {
    let g = Graph::new();
    let t = response_tensor(model, &g, row.0, row.1)?;
    let grads = g.backward_with_grad(&t, &vec![seed; row.1.len()], false)?;
    if base_ids.iter().any(|&id| grads.get(id).is_some()) {
        return Err(invalid("unexpected frozen original gradient"));
    }
    for p in store.params() {
        let (shape, grad) = grads
            .get_with_shape(p.id)
            .ok_or_else(|| invalid("disconnected adapter parameter"))?;
        if grad.len() != p.numel() || grad.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid adapter gradient"));
        }
        totals.add_grad(p.id, shape, grad);
    }
    Ok(())
}

pub(crate) fn max_diff(a: &[f32], b: &[f32]) -> Result<f32, TrainError> {
    if a.len() != b.len() || a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(invalid("invalid tensor extent or values"));
    }
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max))
}
pub(crate) fn valid_moments(m: &[f32], v: &[f32], count: usize) -> bool {
    m.len() == count
        && v.len() == count
        && m.iter().all(|x| x.is_finite())
        && v.iter().all(|x| x.is_finite() && *x >= 0.)
}

pub(crate) fn state_equal(a: &StateDict, b: &StateDict) -> bool {
    a.len() == b.len()
        && a.iter().all(|(name, (shape, v))| {
            b.get(name).is_some_and(|(s, w)| {
                shape == s
                    && v.len() == w.len()
                    && v.iter().zip(w).all(|(x, y)| x.to_bits() == y.to_bits())
            })
        })
}

/// Train one pass in fixed order; original base parameter values are never
/// optimizer-owned. The caller must not mutate shared model parameters during
/// this call. No CUDA, quantized base, mixed precision, rollout, or resume path.
pub fn train_lora_dpo(
    base: &mut CausalLanguageModel,
    rows: &[LoraDpoRow],
    options: LoraDpoOptions,
) -> Result<LoraDpoOutcome, TrainError> {
    LoraDpoAdmission::new(&base.config, options)?;
    validate_lora_dpo_rows(&base.config, rows)?;
    train_impl(base, rows, options, LORA_DPO_TRAINABLE_PARAMS)
}

/// Separate exact 25M adapter-only SDK path: one fixed pass, max four
/// distinct pairs. Caller must perform preflight before allocating base if
/// loading from file, and reserve RAM with the external resource guard.
pub fn train_lora_dpo25(
    base: &mut CausalLanguageModel,
    rows: &[LoraDpoRow],
    options: LoraDpoOptions,
) -> Result<LoraDpoOutcome, TrainError> {
    LoraDpo25Admission::new(&base.config, options)?;
    validate_lora_dpo25_rows(&base.config, rows)?;
    train_impl(base, rows, options, LORA_DPO25_TRAINABLE_PARAMS)
}

fn train_impl(
    base: &mut CausalLanguageModel,
    rows: &[LoraDpoRow],
    options: LoraDpoOptions,
    expected: usize,
) -> Result<LoraDpoOutcome, TrainError> {
    let was_training = base.is_training();
    base.eval();
    let result = train_inner(base, rows, options, expected);
    base.set_training(was_training);
    result
}

fn train_inner(
    base: &mut CausalLanguageModel,
    rows: &[LoraDpoRow],
    options: LoraDpoOptions,
    expected: usize,
) -> Result<LoraDpoOutcome, TrainError> {
    let original = base.state_dict();
    let original_params = original.values().map(|(_, v)| v.len()).sum::<usize>();
    if original
        .values()
        .flat_map(|(_, v)| v)
        .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite original weights"));
    }
    let cfg = adapter_config();
    let mut policy = LoraTransformer::from_model(base, cfg.clone(), options.seed)?;
    policy.eval(); // deterministic scorers and autograd; dropout is zero.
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
    // Reference scores from original, never from a later trainable policy.
    let mut refs = Vec::with_capacity(rows.len());
    let mut initial_score_max_abs = 0.0f32;
    for row in rows {
        let p = original_score(base, &row.prompt, &row.preferred)?;
        let n = original_score(base, &row.prompt, &row.rejected)?;
        let init_p = adapter_score(&policy, &row.prompt, &row.preferred)?;
        let init_n = adapter_score(&policy, &row.prompt, &row.rejected)?;
        initial_score_max_abs = initial_score_max_abs
            .max((p - init_p).abs())
            .max((n - init_n).abs());
        refs.push((p, n));
    }
    if initial_score_max_abs > 1e-4 {
        return Err(invalid("initial adapter/reference score parity failed"));
    }
    let mut optimizer = AdamW::new(AdamWConfig {
        lr: options.lr,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.,
        decoupled_weight_decay: true,
    });
    let started = Instant::now();
    let mut steps = Vec::with_capacity(rows.len());
    for (row, &(rp, rn)) in rows.iter().zip(&refs) {
        let p = adapter_score(&policy, &row.prompt, &row.preferred)?;
        let n = adapter_score(&policy, &row.prompt, &row.rejected)?;
        let objective = dpo_loss(
            options.beta,
            &[PreferencePair {
                policy_preferred: p,
                policy_rejected: n,
                reference_preferred: rp,
                reference_rejected: rn,
            }],
        )?;
        let [gp, gn] = objective.policy_gradients[0];
        let mut totals = GradientStore::new();
        accumulate(
            &policy,
            &store,
            &base_ids,
            &mut totals,
            (&row.prompt, &row.preferred),
            gp,
        )?;
        accumulate(
            &policy,
            &store,
            &base_ids,
            &mut totals,
            (&row.prompt, &row.rejected),
            gn,
        )?;
        let mut norm2 = 0.0f64;
        for param in store.params() {
            let g = totals
                .get(param.id)
                .ok_or_else(|| invalid("missing combined adapter gradients"))?;
            if g.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite combined adapter gradients"));
            }
            norm2 += g.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        }
        if !norm2.is_finite() || norm2 <= 0. {
            return Err(invalid("zero or invalid DPO signal"));
        }
        let before = policy.state_dict();
        optimizer.zero_grad(&store);
        store.accumulate_from(&totals, 1.);
        optimizer.step(&store);
        if store.params().iter().any(|p| {
            optimizer.moments(&p.name).is_none_or(|(m, v, step)| {
                step != (steps.len() + 1) as u64 || !valid_moments(m, v, p.numel())
            })
        }) {
            return Err(invalid("invalid or overflowed adapter optimizer moments"));
        }
        let after = policy.state_dict();
        let mut change = 0.0f32;
        for (name, (_, v)) in &before {
            change = change.max(max_diff(v, &after[name].1)?);
        }
        if change <= 0. || optimizer.global_step() != (steps.len() + 1) as u64 {
            return Err(invalid("no actual adapter update"));
        }
        steps.push(LoraDpoStep {
            loss: objective.loss,
            reference_preferred: rp,
            reference_rejected: rn,
            policy_preferred: p,
            policy_rejected: n,
            grad_norm: norm2.sqrt(),
            adapter_max_change: change,
            response_tokens: row.preferred.len() + row.rejected.len(),
            input_tokens: 2 * row.prompt.len() + row.preferred.len() + row.rejected.len() - 2,
        });
    }
    let training_seconds = started.elapsed().as_secs_f64();
    let moments = optimizer.state_dict(&store);
    let optimizer_moment_cells = moments
        .params
        .iter()
        .map(|s| s.exp_avg.len() + s.exp_avg_sq.len())
        .sum();
    if moments.params.len() != store.params().len()
        || optimizer_moment_cells != 2 * expected
        || moments.params.iter().any(|s| s.step != steps.len() as u64)
        || !state_equal(&original, &base.state_dict())
    {
        return Err(invalid(
            "frozen-original or optimizer ownership invariant failed",
        ));
    }
    let mut merged = policy.merge_into_model()?;
    merged.eval();
    let merged_state = merged.state_dict();
    if original.len() != merged_state.len() {
        return Err(invalid("merged tensor schema mismatch"));
    }
    let mut changed_target_tensors = 0;
    for (name, (shape, v)) in &original {
        let (s, w) = merged_state
            .get(name)
            .ok_or_else(|| invalid("missing merged tensor"))?;
        if shape != s || v.len() != w.len() {
            return Err(invalid("merged tensor shape mismatch"));
        }
        if v.iter().zip(w).any(|(x, y)| x.to_bits() != y.to_bits()) {
            if !(name.ends_with(".wv.weight") || name.ends_with(".wo.weight")) {
                return Err(invalid("non-target tensor changed on merge"));
            }
            changed_target_tensors += 1;
        }
    }
    if changed_target_tensors == 0 || !state_equal(&original, &base.state_dict()) {
        return Err(invalid("missing merge delta or original changed"));
    }
    let probe = &rows[0].prompt;
    let active = policy
        .forward(&Graph::inference_mode(), 1, probe.len(), probe)?
        .data_vec();
    let folded = merged
        .forward(&Graph::inference_mode(), probe, 1, probe.len())?
        .data_vec();
    let merged_logit_max_abs = max_diff(&active, &folded)?;
    if merged_logit_max_abs > 5e-3 {
        return Err(invalid("merged logit parity failed"));
    }
    Ok(LoraDpoOutcome {
        config: base.config.clone(),
        adapter_config: cfg,
        adapter_state: policy.state_dict(),
        merged_state,
        steps,
        trainable_params: expected,
        original_params,
        optimizer_moment_cells,
        changed_target_tensors,
        initial_score_max_abs,
        merged_logit_max_abs,
        training_seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn options() -> LoraDpoOptions {
        LoraDpoOptions {
            seed: 52960,
            lr: 0.0005,
            beta: 0.1,
            ram_budget_mib: 1024,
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
    fn row() -> LoraDpoRow {
        LoraDpoRow {
            prompt: vec![1, 2],
            preferred: vec![3, 0],
            rejected: vec![4, 0],
        }
    }
    #[test]
    fn exact_admission_and_invalid_rows() {
        let cfg = presets::rustai_5m();
        let plan = LoraDpoAdmission::new(&cfg, options()).unwrap();
        assert_eq!(plan.required_bytes(), 803_589_120);
        let mib = plan.required_bytes().div_ceil(1 << 20);
        assert!(
            LoraDpoAdmission::new(
                &cfg,
                LoraDpoOptions {
                    ram_budget_mib: mib,
                    ..options()
                }
            )
            .is_ok()
        );
        assert!(
            LoraDpoAdmission::new(
                &cfg,
                LoraDpoOptions {
                    ram_budget_mib: mib - 1,
                    ..options()
                }
            )
            .is_err()
        );
        assert!(LoraDpoAdmission::new(&micro(), options()).is_err());
        assert!(validate_lora_dpo_rows(&cfg, &[row(), row()]).is_err());
        let mut bad = row();
        bad.rejected = bad.preferred.clone();
        assert!(validate_lora_dpo_rows(&cfg, &[bad]).is_err());
        let mut bad = row();
        bad.rejected[0] = cfg.vocab_size;
        assert!(validate_lora_dpo_rows(&cfg, &[bad]).is_err());
        let mut bad = row();
        bad.prompt = vec![0; 128];
        assert!(validate_lora_dpo_rows(&cfg, &[bad]).is_err());
    }
    #[test]
    fn exact_25m_adapter_admission_and_context_limits() {
        let cfg = presets::rustai_25m();
        let opts = LoraDpoOptions {
            ram_budget_mib: 2048,
            ..options()
        };
        let plan = LoraDpo25Admission::new(&cfg, opts).unwrap();
        assert_eq!(plan.required_bytes(), 1_855_350_784);
        assert_eq!(
            14 * 4 * (384 + 128 + 384 + 384),
            LORA_DPO25_TRAINABLE_PARAMS
        );
        let min = plan.required_bytes().div_ceil(1 << 20);
        assert!(
            LoraDpo25Admission::new(
                &cfg,
                LoraDpoOptions {
                    ram_budget_mib: min,
                    ..opts
                }
            )
            .is_ok()
        );
        assert!(
            LoraDpo25Admission::new(
                &cfg,
                LoraDpoOptions {
                    ram_budget_mib: min - 1,
                    ..opts
                }
            )
            .is_err()
        );
        assert!(LoraDpoAdmission::new(&cfg, opts).is_err());
        assert!(LoraDpo25Admission::new(&presets::rustai_5m(), opts).is_err());
        assert!(LoraDpo25Admission::new(&presets::rustai_100m(), opts).is_err());
        let mut larger = cfg.clone();
        larger.d_ff += 1;
        assert!(LoraDpo25Admission::new(&larger, opts).is_err());
        let mut r = row();
        r.prompt = vec![0; 62];
        assert!(validate_lora_dpo25_rows(&cfg, &[r.clone()]).is_ok());
        r.prompt.push(1);
        assert!(validate_lora_dpo25_rows(&cfg, &[r]).is_err());
        let five = (0..5)
            .map(|i| LoraDpoRow {
                prompt: vec![1, i],
                preferred: vec![6],
                rejected: vec![7],
            })
            .collect::<Vec<_>>();
        assert!(validate_lora_dpo25_rows(&cfg, &five).is_err());
    }

    #[test]
    fn refuses_overflowed_or_invalid_moments() {
        assert!(valid_moments(&[0., -1.], &[0., 1.], 2));
        assert!(!valid_moments(&[f32::INFINITY], &[0.], 1));
        assert!(!valid_moments(&[0.], &[f32::NAN], 1));
        assert!(!valid_moments(&[0.], &[-1.], 1));
        assert!(!valid_moments(&[0.], &[0.], 2));
    }

    #[test]
    fn tiny_real_dpo_adapter_update_and_immutable_reference() {
        let mut base = CausalLanguageModel::new(micro(), 0.0, 7).unwrap();
        let before = base.state_dict();
        let rows = [
            row(),
            LoraDpoRow {
                prompt: vec![1, 5],
                preferred: vec![6, 0],
                rejected: vec![7, 0],
            },
        ];
        validate_lora_dpo_rows(&base.config, &rows).unwrap();
        let actual = train_impl(&mut base, &rows, options(), 112).unwrap();
        assert_eq!(actual.steps.len(), 2);
        assert!((actual.steps[0].loss - 2f64.ln()).abs() < 1e-5);
        assert_eq!(actual.optimizer_moment_cells, 224);
        assert!(
            actual
                .steps
                .iter()
                .all(|s| s.grad_norm > 0. && s.adapter_max_change > 0.)
        );
        assert!(state_equal(&before, &base.state_dict()));
        assert!(base.is_training());
        // Public SDK still rejects unadmitted geometries.
        assert!(train_lora_dpo(&mut base, &rows, options()).is_err());
    }
}
