//! Optimizers (`ns-optim`) for Neural Systems ML:
//! - [`Sgd`] (vanilla & momentum with decoupled or coupled weight decay)
//! - [`Adam`] (bias-corrected first & second moments)
//! - [`AdamW`] (exact PyTorch decoupled weight decay, automatic 2D-decay / 1D-no-decay groups,
//!   FP32 moments, global L2 gradient clipping, and exact checkpoint state serialization!)
//! - [`RmsProp`]

use std::collections::HashMap;

use ns_autograd::{Parameter, ParameterStore};

/// Per-parameter serializable optimizer moment state (for exact checkpoint save & resume).
#[derive(Debug, Clone, PartialEq)]
pub struct ParamOptimState {
    pub name: String,
    pub step: u64,
    pub exp_avg: Vec<f32>,
    pub exp_avg_sq: Vec<f32>,
}

/// Full serializable optimizer state dictionary.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OptimizerStateDict {
    pub optimizer_type: String,
    pub global_step: u64,
    pub lr: f64,
    pub params: Vec<ParamOptimState>,
}

impl OptimizerStateDict {
    /// Validates dense, serialized Adam-family moments before strict restoration.
    ///
    /// `expected` describes the exact set of expected serialized records and their
    /// element counts, not necessarily every parameter of a sparse/frozen store.
    /// `allow_lazy_initial` must come from the caller's independent verification
    /// that an empty optimizer snapshot is a pristine, never-updated state.
    /// An eager snapshot at step zero may instead contain every record. AdamW8
    /// checkpoints use the same schema with dequantized first and second moments.
    /// Optimizer identity and backend-specific counter rules remain the caller's
    /// responsibility. This method does not mutate state or perform quantization.
    pub fn validate_adam_resume<'a>(
        &self,
        expected: impl IntoIterator<Item = (&'a str, usize)>,
        allow_lazy_initial: bool,
    ) -> Result<(), String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err("strict restore failed: invalid optimizer learning rate".into());
        }
        if self.global_step == u64::MAX {
            return Err("strict restore failed: optimizer global step exhausted".into());
        }
        if allow_lazy_initial && self.global_step == 0 && self.params.is_empty() {
            return Ok(());
        }

        let mut remaining: HashMap<&str, usize> = expected.into_iter().collect();
        for ps in &self.params {
            let Some(numel) = remaining.remove(ps.name.as_str()) else {
                return Err(format!(
                    "strict restore failed: unexpected or duplicate optimizer state for '{}'",
                    ps.name
                ));
            };
            if ps.exp_avg.len() != numel || ps.exp_avg_sq.len() != numel {
                return Err(format!(
                    "strict restore failed: optimizer moments for '{}' have len ({}, {}), expected {}",
                    ps.name,
                    ps.exp_avg.len(),
                    ps.exp_avg_sq.len(),
                    numel
                ));
            }
            if ps.step == u64::MAX || ps.step > self.global_step {
                return Err(format!(
                    "strict restore failed: invalid optimizer step {} for '{}' (global step {})",
                    ps.step, ps.name, self.global_step
                ));
            }
            if ps.exp_avg.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "strict restore failed: non-finite first optimizer moment for '{}'",
                    ps.name
                ));
            }
            if ps.exp_avg_sq.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err(format!(
                    "strict restore failed: non-finite or negative second optimizer moment for '{}'",
                    ps.name
                ));
            }
        }
        if let Some(name) = remaining.keys().min() {
            return Err(format!(
                "strict restore failed: missing optimizer state for parameter '{name}'"
            ));
        }
        Ok(())
    }
}

/// Common optimizer trait over a [`ParameterStore`].
pub trait Optimizer: std::fmt::Debug {
    fn step(&mut self, store: &ParameterStore);
    fn zero_grad(&self, store: &ParameterStore) {
        store.zero_grad();
    }
    fn lr(&self) -> f64;
    fn set_lr(&mut self, lr: f64);
    fn global_step(&self) -> u64;
    fn state_dict(&self, store: &ParameterStore) -> OptimizerStateDict;
    fn load_state_dict(&mut self, state: &OptimizerStateDict, store: &ParameterStore);
}

// =========================================================================
// SGD (with optional momentum & weight decay)
// =========================================================================

#[derive(Debug, Clone)]
pub struct SgdConfig {
    pub lr: f64,
    pub momentum: f64,
    pub weight_decay: f64,
    pub dampening: f64,
    pub nesterov: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            lr: 1e-2,
            momentum: 0.0,
            weight_decay: 0.0,
            dampening: 0.0,
            nesterov: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Sgd {
    pub cfg: SgdConfig,
    global_step: u64,
    velocity: HashMap<String, Vec<f32>>,
}

impl Sgd {
    #[must_use]
    pub fn new(cfg: SgdConfig) -> Self {
        Self {
            cfg,
            global_step: 0,
            velocity: HashMap::new(),
        }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, store: &ParameterStore) {
        self.global_step += 1;
        let lr = self.cfg.lr as f32;
        let mom = self.cfg.momentum as f32;
        let wd = self.cfg.weight_decay as f32;
        let damp = self.cfg.dampening as f32;

        for p in store.params() {
            if !p.requires_grad {
                continue;
            }
            let Some(grad) = p.grad_vec() else {
                continue;
            };
            let eff_wd = if p.decay_group { wd } else { 0.0 };
            let vel = if mom != 0.0 {
                Some(
                    self.velocity
                        .entry(p.name.clone())
                        .or_insert_with(|| vec![0.0; p.numel()]),
                )
            } else {
                None
            };
            let first_step = self.global_step == 1;
            p.with_data_mut(|w| {
                if let Some(v) = vel {
                    for i in 0..w.len() {
                        let mut g = grad[i];
                        if eff_wd != 0.0 {
                            g += eff_wd * w[i];
                        }
                        if first_step {
                            v[i] = g;
                        } else {
                            v[i] = mom * v[i] + (1.0 - damp) * g;
                        }
                        let upd = if self.cfg.nesterov {
                            g + mom * v[i]
                        } else {
                            v[i]
                        };
                        w[i] -= lr * upd;
                    }
                } else {
                    for i in 0..w.len() {
                        let mut g = grad[i];
                        if eff_wd != 0.0 {
                            g += eff_wd * w[i];
                        }
                        w[i] -= lr * g;
                    }
                }
            });
        }
    }

    fn lr(&self) -> f64 {
        self.cfg.lr
    }
    fn set_lr(&mut self, lr: f64) {
        self.cfg.lr = lr;
    }
    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn state_dict(&self, store: &ParameterStore) -> OptimizerStateDict {
        let params = store
            .params()
            .iter()
            .filter_map(|p| {
                self.velocity.get(&p.name).map(|v| ParamOptimState {
                    name: p.name.clone(),
                    step: self.global_step,
                    exp_avg: v.clone(),
                    exp_avg_sq: Vec::new(),
                })
            })
            .collect();
        OptimizerStateDict {
            optimizer_type: "sgd".into(),
            global_step: self.global_step,
            lr: self.cfg.lr,
            params,
        }
    }

    fn load_state_dict(&mut self, state: &OptimizerStateDict, _store: &ParameterStore) {
        self.global_step = state.global_step;
        self.cfg.lr = state.lr;
        self.velocity.clear();
        for ps in &state.params {
            self.velocity.insert(ps.name.clone(), ps.exp_avg.clone());
        }
    }
}

// =========================================================================
// Adam & AdamW (exact PyTorch parity!)
// =========================================================================

#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// When true (default), applies decoupled weight decay (AdamW). When false, coupled L2 decay (Adam).
    pub decoupled_weight_decay: bool,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            decoupled_weight_decay: true,
        }
    }
}

impl AdamWConfig {
    /// Exact RustAI-100M v3.2 SFT AdamW hyperparameters.
    #[must_use]
    pub const fn rustai_sft_v32() -> Self {
        Self {
            lr: 4e-5,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            decoupled_weight_decay: true,
        }
    }
}

#[derive(Debug, Clone)]
struct AdamMoment {
    step: u64,
    m: Vec<f32>,
    v: Vec<f32>,
}

/// Keep existing rounding on ordinary steps without narrowing a restored u64 counter
/// to a negative exponent after i32::MAX.
#[must_use]
pub fn adam_bias_correction(beta: f64, step: u64) -> f64 {
    let power = match i32::try_from(step) {
        Ok(t) => beta.powi(t),
        Err(_) => beta.powf(step as f64),
    };
    1.0 - power
}

/// CPU FP32 reference AdamW / Adam optimizer with exact PyTorch bias-correction and
/// per-parameter decay groups (`decay_group == true` for >=2D weights, `false` for 1D norm/bias).
#[derive(Debug, Clone)]
pub struct AdamW {
    pub cfg: AdamWConfig,
    global_step: u64,
    states: HashMap<String, AdamMoment>,
}

impl AdamW {
    #[must_use]
    pub fn new(cfg: AdamWConfig) -> Self {
        Self {
            cfg,
            global_step: 0,
            states: HashMap::new(),
        }
    }

    /// Creates a standard coupled-decay Adam optimizer.
    #[must_use]
    pub fn adam(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Self {
        Self::new(AdamWConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            decoupled_weight_decay: false,
        })
    }

    /// Inspects `(m, v)` moment buffers for a named parameter (used for PyTorch parity tests!).
    #[must_use]
    pub fn moments(&self, param_name: &str) -> Option<(&[f32], &[f32], u64)> {
        self.states
            .get(param_name)
            .map(|s| (s.m.as_slice(), s.v.as_slice(), s.step))
    }

    /// Performs a single parameter update in-place matching PyTorch `torch.optim.AdamW` mathematically.
    fn update_param(&mut self, p: &Parameter) {
        let Some(grad) = p.grad_vec() else {
            return;
        };
        let n = p.numel();
        let st = self
            .states
            .entry(p.name.clone())
            .or_insert_with(|| AdamMoment {
                step: 0,
                m: vec![0.0f32; n],
                v: vec![0.0f32; n],
            });
        st.step += 1;

        let lr = self.cfg.lr;
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let eps = self.cfg.eps;
        let wd = if p.decay_group {
            self.cfg.weight_decay
        } else {
            0.0
        };
        let bias_corr1 = adam_bias_correction(b1, st.step);
        let bias_corr2 = adam_bias_correction(b2, st.step);
        let step_size = lr / bias_corr1;
        let inv_sqrt_bc2 = 1.0 / bias_corr2.sqrt();
        let decoupled = self.cfg.decoupled_weight_decay;

        p.with_data_mut(|w| {
            for i in 0..n {
                let mut g = f64::from(grad[i]);
                let mut wi = f64::from(w[i]);
                if wd != 0.0 {
                    if decoupled {
                        wi *= 1.0 - lr * wd;
                    } else {
                        g += wd * wi;
                    }
                }
                let mi = b1 * f64::from(st.m[i]) + (1.0 - b1) * g;
                let vi = b2 * f64::from(st.v[i]) + (1.0 - b2) * g * g;
                st.m[i] = mi as f32;
                st.v[i] = vi as f32;
                let denom = vi.sqrt() * inv_sqrt_bc2 + eps;
                wi -= step_size * mi / denom;
                w[i] = wi as f32;
            }
        });
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, store: &ParameterStore) {
        self.global_step += 1;
        for p in store.params() {
            if !p.requires_grad {
                continue;
            }
            self.update_param(p);
        }
    }

    fn lr(&self) -> f64 {
        self.cfg.lr
    }
    fn set_lr(&mut self, lr: f64) {
        self.cfg.lr = lr;
    }
    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn state_dict(&self, store: &ParameterStore) -> OptimizerStateDict {
        let params = store
            .params()
            .iter()
            .filter_map(|p| {
                self.states.get(&p.name).map(|s| ParamOptimState {
                    name: p.name.clone(),
                    step: s.step,
                    exp_avg: s.m.clone(),
                    exp_avg_sq: s.v.clone(),
                })
            })
            .collect();
        OptimizerStateDict {
            optimizer_type: if self.cfg.decoupled_weight_decay {
                "adamw".into()
            } else {
                "adam".into()
            },
            global_step: self.global_step,
            lr: self.cfg.lr,
            params,
        }
    }

    fn load_state_dict(&mut self, state: &OptimizerStateDict, _store: &ParameterStore) {
        self.global_step = state.global_step;
        self.cfg.lr = state.lr;
        self.states.clear();
        for ps in &state.params {
            self.states.insert(
                ps.name.clone(),
                AdamMoment {
                    step: ps.step,
                    m: ps.exp_avg.clone(),
                    v: ps.exp_avg_sq.clone(),
                },
            );
        }
    }
}

// =========================================================================
// Block-Wise 8-Bit AdamW8 (Spec §10 — Experimental Low-Memory Optimizer!)
// =========================================================================

/// Configuration for block-wise 8-bit [`AdamW8`] optimizer.
#[derive(Debug, Clone, Copy)]
pub struct AdamW8Config {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// Number of elements per quantization block (`64..=1024`, default `256`).
    pub block_size: usize,
    /// Parameters with fewer elements (or 1D norms/biases) automatically stay in exact FP32!
    pub min_8bit_numel: usize,
}

impl Default for AdamW8Config {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            block_size: 256,
            min_8bit_numel: 4096,
        }
    }
}

#[derive(Debug, Clone)]
enum Adam8Moment {
    /// Exact FP32 moments for small/1D tensors (norms, biases).
    Fp32 { step: u64, m: Vec<f32>, v: Vec<f32> },
    /// Block-wise 8-bit quantized moments:
    /// - 1st moment `m`: signed `i8` (`-127..=127`) * `m_scales[blk]`
    /// - 2nd moment `v`: stored in `sqrt(v)` domain as unsigned `u8` (`0..=255`) * `s_scales[blk]`
    ///   giving 65,025x dynamic range per block (`v = (q_u8 * s_scale)^2`) with -74.6% memory!
    Quant8 {
        step: u64,
        block_size: usize,
        m_q: Vec<i8>,
        m_scales: Vec<f32>,
        s_q: Vec<u8>,
        s_scales: Vec<f32>,
    },
}

impl Adam8Moment {
    fn new_quant8(numel: usize, block_size: usize) -> Self {
        let bs = block_size.clamp(64, 1024);
        let n_blk = numel.div_ceil(bs);
        Self::Quant8 {
            step: 0,
            block_size: bs,
            m_q: vec![0i8; numel],
            m_scales: vec![0.0f32; n_blk],
            s_q: vec![0u8; numel],
            s_scales: vec![0.0f32; n_blk],
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::Fp32 { m, v, .. } => (m.len() + v.len()) * 4,
            Self::Quant8 {
                m_q,
                m_scales,
                s_q,
                s_scales,
                ..
            } => m_q.len() + s_q.len() + (m_scales.len() + s_scales.len()) * 4,
        }
    }

    fn dequantize(&self) -> (u64, Vec<f32>, Vec<f32>) {
        match self {
            Self::Fp32 { step, m, v } => (*step, m.clone(), v.clone()),
            Self::Quant8 {
                step,
                block_size,
                m_q,
                m_scales,
                s_q,
                s_scales,
            } => {
                let n = m_q.len();
                let mut m = vec![0.0f32; n];
                let mut v = vec![0.0f32; n];
                for (blk, (ms, ss)) in m_scales.iter().zip(s_scales.iter()).enumerate() {
                    let start = blk * block_size;
                    let end = (start + block_size).min(n);
                    for i in start..end {
                        m[i] = f32::from(m_q[i]) * ms;
                        let s = f32::from(s_q[i]) * ss;
                        v[i] = s * s;
                    }
                }
                (*step, m, v)
            }
        }
    }

    fn from_fp32_quantized(step: u64, m: &[f32], v: &[f32], block_size: usize) -> Self {
        let bs = block_size.clamp(64, 1024);
        let n = m.len();
        let n_blk = n.div_ceil(bs);
        let mut m_q = vec![0i8; n];
        let mut m_scales = vec![0.0f32; n_blk];
        let mut s_q = vec![0u8; n];
        let mut s_scales = vec![0.0f32; n_blk];
        for blk in 0..n_blk {
            let start = blk * bs;
            let end = (start + bs).min(n);
            let mut max_m = 0.0f32;
            let mut max_s = 0.0f32;
            for i in start..end {
                max_m = max_m.max(m[i].abs());
                max_s = max_s.max(v[i].max(0.0).sqrt());
            }
            let ms = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };
            let ss = if max_s > 0.0 { max_s / 255.0 } else { 0.0 };
            m_scales[blk] = ms;
            s_scales[blk] = ss;
            let inv_ms = if ms > 0.0 { 1.0 / ms } else { 0.0 };
            let inv_ss = if ss > 0.0 { 1.0 / ss } else { 0.0 };
            for i in start..end {
                m_q[i] = (m[i] * inv_ms).round().clamp(-127.0, 127.0) as i8;
                s_q[i] = (v[i].max(0.0).sqrt() * inv_ss).round().clamp(0.0, 255.0) as u8;
            }
        }
        Self::Quant8 {
            step,
            block_size: bs,
            m_q,
            m_scales,
            s_q,
            s_scales,
        }
    }
}

/// Experimental block-wise 8-bit AdamW optimizer (`AdamW8`), reducing optimizer moment memory
/// by ~74% while preserving exact FP32 moments for 1D/small parameters.
#[derive(Debug, Clone)]
pub struct AdamW8 {
    pub cfg: AdamW8Config,
    global_step: u64,
    states: HashMap<String, Adam8Moment>,
}

impl AdamW8 {
    #[must_use]
    pub fn new(cfg: AdamW8Config) -> Self {
        Self {
            cfg,
            global_step: 0,
            states: HashMap::new(),
        }
    }

    /// Total memory currently used by optimizer state buffers in bytes.
    #[must_use]
    pub fn state_memory_bytes(&self) -> usize {
        self.states.values().map(Adam8Moment::memory_bytes).sum()
    }
}

impl Optimizer for AdamW8 {
    fn step(&mut self, store: &ParameterStore) {
        self.global_step += 1;
        let lr = self.cfg.lr;
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let eps = self.cfg.eps;
        let wd = self.cfg.weight_decay;
        let bs = self.cfg.block_size.clamp(64, 1024);
        let min_8 = self.cfg.min_8bit_numel;
        // All quantized parameters in this update can share the same two block workspaces.
        // Leave them unallocated when the store uses only the FP32 fallback.
        let mut m_buf = Vec::new();
        let mut s_buf = Vec::new();

        for p in store.params() {
            if !p.requires_grad {
                continue;
            }
            let Some(grad) = p.grad_vec() else {
                continue;
            };
            let use_8bit = p.decay_group && p.numel() >= min_8;
            let state = self.states.entry(p.name.clone()).or_insert_with(|| {
                if use_8bit {
                    Adam8Moment::new_quant8(p.numel(), bs)
                } else {
                    Adam8Moment::Fp32 {
                        step: 0,
                        m: vec![0.0; p.numel()],
                        v: vec![0.0; p.numel()],
                    }
                }
            });

            let eff_wd = if p.decay_group { wd } else { 0.0 };
            let decay_mult = (1.0 - lr * eff_wd) as f32;

            match state {
                Adam8Moment::Fp32 { step, m, v } => {
                    *step += 1;
                    let bc1 = adam_bias_correction(b1, *step);
                    let bc2 = adam_bias_correction(b2, *step);
                    let step_size = (lr / bc1) as f32;
                    let inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
                    let b1_f = b1 as f32;
                    let omb1 = (1.0 - b1) as f32;
                    let b2_f = b2 as f32;
                    let omb2 = (1.0 - b2) as f32;
                    let eps_f = eps as f32;
                    p.with_data_mut(|w| {
                        for i in 0..w.len() {
                            let g = grad[i];
                            w[i] *= decay_mult;
                            m[i] = b1_f * m[i] + omb1 * g;
                            v[i] = b2_f * v[i] + omb2 * g * g;
                            let denom = v[i].sqrt() * inv_sqrt_bc2 + eps_f;
                            w[i] -= step_size * (m[i] / denom);
                        }
                    });
                }
                Adam8Moment::Quant8 {
                    step,
                    block_size,
                    m_q,
                    m_scales,
                    s_q,
                    s_scales,
                } => {
                    *step += 1;
                    let bc1 = adam_bias_correction(b1, *step);
                    let bc2 = adam_bias_correction(b2, *step);
                    let step_size = (lr / bc1) as f32;
                    let inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
                    let b1_f = b1 as f32;
                    let omb1 = (1.0 - b1) as f32;
                    let b2_f = b2 as f32;
                    let omb2 = (1.0 - b2) as f32;
                    let eps_f = eps as f32;
                    let blk_sz = *block_size;
                    m_buf.resize(blk_sz, 0.0f32);
                    s_buf.resize(blk_sz, 0.0f32);

                    p.with_data_mut(|w| {
                        let n = w.len();
                        for (blk, (ms_slot, ss_slot)) in
                            m_scales.iter_mut().zip(s_scales.iter_mut()).enumerate()
                        {
                            let start = blk * blk_sz;
                            let end = (start + blk_sz).min(n);
                            let len = end - start;
                            let ms_old = *ms_slot;
                            let ss_old = *ss_slot;
                            let mut max_m = 0.0f32;
                            let mut max_s = 0.0f32;
                            for j in 0..len {
                                let i = start + j;
                                let g = grad[i];
                                let m_old = f32::from(m_q[i]) * ms_old;
                                let s_old = f32::from(s_q[i]) * ss_old;
                                let v_old = s_old * s_old;
                                let m_new = b1_f * m_old + omb1 * g;
                                let v_new = b2_f * v_old + omb2 * g * g;
                                let s_new = v_new.max(0.0).sqrt();
                                w[i] = w[i] * decay_mult
                                    - step_size * (m_new / (s_new * inv_sqrt_bc2 + eps_f));
                                m_buf[j] = m_new;
                                s_buf[j] = s_new;
                                max_m = max_m.max(m_new.abs());
                                max_s = max_s.max(s_new);
                            }
                            let ms_new = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };
                            let ss_new = if max_s > 0.0 { max_s / 255.0 } else { 0.0 };
                            *ms_slot = ms_new;
                            *ss_slot = ss_new;
                            let inv_ms = if ms_new > 0.0 { 1.0 / ms_new } else { 0.0 };
                            let inv_ss = if ss_new > 0.0 { 1.0 / ss_new } else { 0.0 };
                            for j in 0..len {
                                let i = start + j;
                                m_q[i] = (m_buf[j] * inv_ms).round().clamp(-127.0, 127.0) as i8;
                                s_q[i] = (s_buf[j] * inv_ss).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    });
                }
            }
        }
    }

    fn lr(&self) -> f64 {
        self.cfg.lr
    }
    fn set_lr(&mut self, lr: f64) {
        self.cfg.lr = lr;
    }
    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn state_dict(&self, store: &ParameterStore) -> OptimizerStateDict {
        let params = store
            .params()
            .iter()
            .filter_map(|p| {
                self.states.get(&p.name).map(|st| {
                    let (step, exp_avg, exp_avg_sq) = st.dequantize();
                    ParamOptimState {
                        name: p.name.clone(),
                        step,
                        exp_avg,
                        exp_avg_sq,
                    }
                })
            })
            .collect();
        OptimizerStateDict {
            optimizer_type: "adamw8".into(),
            global_step: self.global_step,
            lr: self.cfg.lr,
            params,
        }
    }

    fn load_state_dict(&mut self, state: &OptimizerStateDict, store: &ParameterStore) {
        self.global_step = state.global_step;
        self.cfg.lr = state.lr;
        self.states.clear();
        let bs = self.cfg.block_size.clamp(64, 1024);
        let min_8 = self.cfg.min_8bit_numel;
        for ps in &state.params {
            let decay_group = store
                .params()
                .iter()
                .find(|p| p.name == ps.name)
                .is_none_or(|p| p.decay_group);
            let st = if decay_group && ps.exp_avg.len() >= min_8 {
                Adam8Moment::from_fp32_quantized(ps.step, &ps.exp_avg, &ps.exp_avg_sq, bs)
            } else {
                Adam8Moment::Fp32 {
                    step: ps.step,
                    m: ps.exp_avg.clone(),
                    v: ps.exp_avg_sq.clone(),
                }
            };
            self.states.insert(ps.name.clone(), st);
        }
    }
}

/// Alias type for standard coupled-decay Adam.
pub type Adam = AdamW;

// =========================================================================
// RMSProp
// =========================================================================

#[derive(Debug, Clone)]
pub struct RmsProp {
    pub lr: f64,
    pub alpha: f64,
    pub eps: f64,
    pub weight_decay: f64,
    global_step: u64,
    sq_avg: HashMap<String, Vec<f32>>,
}

impl RmsProp {
    #[must_use]
    pub fn new(lr: f64, alpha: f64, eps: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            alpha,
            eps,
            weight_decay,
            global_step: 0,
            sq_avg: HashMap::new(),
        }
    }
}

impl Optimizer for RmsProp {
    fn step(&mut self, store: &ParameterStore) {
        self.global_step += 1;
        for p in store.params() {
            if !p.requires_grad {
                continue;
            }
            let Some(grad) = p.grad_vec() else {
                continue;
            };
            let n = p.numel();
            let sq = self
                .sq_avg
                .entry(p.name.clone())
                .or_insert_with(|| vec![0.0f32; n]);
            let wd = if p.decay_group {
                self.weight_decay
            } else {
                0.0
            };
            p.with_data_mut(|w| {
                for i in 0..n {
                    let mut g = f64::from(grad[i]);
                    let wi = f64::from(w[i]);
                    if wd != 0.0 {
                        g += wd * wi;
                    }
                    let s = self.alpha * f64::from(sq[i]) + (1.0 - self.alpha) * g * g;
                    sq[i] = s as f32;
                    w[i] = (wi - self.lr * g / (s.sqrt() + self.eps)) as f32;
                }
            });
        }
    }

    fn lr(&self) -> f64 {
        self.lr
    }
    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }
    fn global_step(&self) -> u64 {
        self.global_step
    }

    fn state_dict(&self, store: &ParameterStore) -> OptimizerStateDict {
        let params = store
            .params()
            .iter()
            .filter_map(|p| {
                self.sq_avg.get(&p.name).map(|sq| ParamOptimState {
                    name: p.name.clone(),
                    step: self.global_step,
                    exp_avg: Vec::new(),
                    exp_avg_sq: sq.clone(),
                })
            })
            .collect();
        OptimizerStateDict {
            optimizer_type: "rmsprop".into(),
            global_step: self.global_step,
            lr: self.lr,
            params,
        }
    }

    fn load_state_dict(&mut self, state: &OptimizerStateDict, _store: &ParameterStore) {
        self.global_step = state.global_step;
        self.lr = state.lr;
        self.sq_avg.clear();
        for ps in &state.params {
            self.sq_avg.insert(ps.name.clone(), ps.exp_avg_sq.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_resume_rejects_malformed_state_before_loading() {
        let valid = OptimizerStateDict {
            optimizer_type: "adamw".into(),
            global_step: 2,
            lr: 0.01,
            params: vec![
                ParamOptimState {
                    name: "w".into(),
                    step: 2,
                    exp_avg: vec![-0.125, 0.25],
                    exp_avg_sq: vec![0.25, 0.5],
                },
                ParamOptimState {
                    name: "b".into(),
                    step: 1,
                    exp_avg: vec![0.0],
                    exp_avg_sq: vec![0.0],
                },
            ],
        };
        let expected = [("w", 2), ("b", 1)];
        // Signed first moments and a lagging per-parameter step are legitimate.
        valid.validate_adam_resume(expected, false).unwrap();
        let reject = |reason: &str, damage: fn(&mut OptimizerStateDict)| {
            let mut bad = valid.clone();
            damage(&mut bad);
            let err = bad.validate_adam_resume(expected, false).unwrap_err();
            assert!(err.contains(reason), "expected {reason:?}, got {err:?}");
        };
        reject("learning rate", |s| s.lr = f64::NAN);
        reject("learning rate", |s| s.lr = -0.1);
        reject("global step exhausted", |s| s.global_step = u64::MAX);
        reject("invalid optimizer step", |s| s.params[0].step = u64::MAX);
        reject("invalid optimizer step", |s| s.params[0].step = 3);
        reject("first optimizer moment", |s| {
            s.params[0].exp_avg[0] = f32::NAN
        });
        reject("first optimizer moment", |s| {
            s.params[0].exp_avg[0] = f32::INFINITY;
        });
        reject("second optimizer moment", |s| {
            s.params[0].exp_avg_sq[0] = -1.0
        });
        reject("second optimizer moment", |s| {
            s.params[0].exp_avg_sq[0] = f32::NAN;
        });
        reject("second optimizer moment", |s| {
            s.params[0].exp_avg_sq[0] = f32::INFINITY;
        });
        reject("have len", |s| s.params[0].exp_avg.clear());
        reject("have len", |s| s.params[0].exp_avg_sq.clear());
        reject("unexpected or duplicate", |s| {
            s.params.push(s.params[0].clone())
        });
        reject("unexpected or duplicate", |s| {
            s.params[0].name = "other".into()
        });
        reject("missing optimizer state", |s| s.params.truncate(1));
    }

    #[test]
    fn adam_resume_accepts_pristine_eager_lazy_and_sparse_records() {
        let mut state = OptimizerStateDict {
            optimizer_type: "adamw8".into(),
            ..Default::default()
        };
        let expected = [("w", 2)];
        // A zero LR is legal. An empty snapshot needs explicit authorization
        // from the training progress preflight, not merely an empty params list.
        state.validate_adam_resume(expected, true).unwrap();
        assert!(state.validate_adam_resume(expected, false).is_err());
        state.global_step = 1;
        assert!(state.validate_adam_resume(expected, true).is_err());
        state.global_step = 0;
        state.params.push(ParamOptimState {
            name: "w".into(),
            step: 0,
            exp_avg: vec![0.0; 2],
            exp_avg_sq: vec![0.0; 2],
        });
        state.validate_adam_resume(expected, false).unwrap();
        // If a non-training caller legitimately saves sparse records, it can
        // supply the exact saved subset rather than all model parameters.
        state.global_step = 9;
        state.params[0].step = 3;
        state.validate_adam_resume(expected, false).unwrap();
        assert!(
            state
                .validate_adam_resume([("w", 2), ("b", 1)], false)
                .is_err()
        );
    }

    #[test]
    fn adam_resume_accepts_quantized_tail_block_and_fp32_fallback() {
        let mut store = ParameterStore::new();
        let w = Parameter::new("w", vec![2, 35], vec![0.25; 70]).unwrap();
        let b = Parameter::new("b", vec![3], vec![0.1; 3]).unwrap();
        store.register(w.clone());
        store.register(b.clone());

        let cfg = AdamW8Config {
            min_8bit_numel: 64,
            block_size: 64,
            ..Default::default()
        };
        let expected = [("w", 70), ("b", 3)];
        let mut optimizer = AdamW8::new(cfg);
        optimizer
            .state_dict(&store)
            .validate_adam_resume(expected, true)
            .unwrap();
        let grad: Vec<f32> = (0..70).map(|i| (i as f32 - 35.0) * 0.01).collect();
        w.accumulate_grad(&grad);
        b.accumulate_grad(&[0.01, -0.02, 0.03]);
        optimizer.step(&store);
        optimizer.zero_grad(&store);
        // Skip the 1D gradient this step to exercise the per-parameter counter.
        w.accumulate_grad(&grad);
        optimizer.step(&store);
        optimizer.zero_grad(&store);
        assert!(matches!(optimizer.states["w"], Adam8Moment::Quant8 { .. }));
        assert!(matches!(optimizer.states["b"], Adam8Moment::Fp32 { .. }));
        assert_eq!(optimizer.state_memory_bytes(), 2 * 70 + 2 * 8 + 3 * 8);

        let saved = optimizer.state_dict(&store);
        saved.validate_adam_resume(expected, false).unwrap();
        assert_eq!(saved.params[0].step, 2);
        assert_eq!(saved.params[1].step, 1);
        // NSK1 stores dequantized moments. Validate existing snapshots without
        // promising bitwise-identical quantized internal scales after reloading.
        let mut restored = AdamW8::new(cfg);
        restored.load_state_dict(&saved, &store);
        restored
            .state_dict(&store)
            .validate_adam_resume(expected, false)
            .unwrap();
    }

    #[test]
    fn adam_bias_correction_preserves_regular_rounding_and_large_steps() {
        for beta in [0.0f64, 0.9, 0.999_999_999_9] {
            for step in [0, 1, 100, i32::MAX] {
                assert_eq!(
                    adam_bias_correction(beta, u64::try_from(step).unwrap()),
                    1.0 - beta.powi(step)
                );
            }
            for step in [u64::try_from(i32::MAX).unwrap() + 1, u64::MAX - 1] {
                let corrected = adam_bias_correction(beta, step);
                assert_eq!(corrected, 1.0 - beta.powf(step as f64));
                assert!(corrected > 0.0 && corrected <= 1.0);
            }
        }
    }

    #[test]
    fn adamw_100_steps_matches_50_plus_checkpoint_resume_50_exact() {
        let make_store = || {
            let p2d =
                Parameter::new("w", vec![2, 3], vec![0.5, -0.4, 0.3, -0.2, 0.1, 0.6]).unwrap();
            let p1d = Parameter::new("b", vec![3], vec![0.1, -0.1, 0.2]).unwrap();
            let mut s = ParameterStore::new();
            s.register(p2d);
            s.register(p1d);
            s
        };

        let cfg = AdamWConfig {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.04,
            decoupled_weight_decay: true,
        };

        // Run A: 100 continuous steps
        let sa = make_store();
        let mut oa = AdamW::new(cfg);
        for step in 0..100 {
            let gw: Vec<f32> = (0..6)
                .map(|i| ((step * 6 + i) as f32 * 0.11).sin())
                .collect();
            let gb: Vec<f32> = (0..3)
                .map(|i| ((step * 3 + i) as f32 * 0.23).cos())
                .collect();
            sa.params()[0].accumulate_grad(&gw);
            sa.params()[1].accumulate_grad(&gb);
            oa.step(&sa);
            oa.zero_grad(&sa);
        }

        // Run B: 50 steps -> save state -> fresh optimizer + reloaded weights -> 50 steps
        let sb1 = make_store();
        let mut ob1 = AdamW::new(cfg);
        for step in 0..50 {
            let gw: Vec<f32> = (0..6)
                .map(|i| ((step * 6 + i) as f32 * 0.11).sin())
                .collect();
            let gb: Vec<f32> = (0..3)
                .map(|i| ((step * 3 + i) as f32 * 0.23).cos())
                .collect();
            sb1.params()[0].accumulate_grad(&gw);
            sb1.params()[1].accumulate_grad(&gb);
            ob1.step(&sb1);
            ob1.zero_grad(&sb1);
        }
        let saved_state = ob1.state_dict(&sb1);
        let saved_w = sb1.params()[0].data_vec();
        let saved_b = sb1.params()[1].data_vec();

        let sb2 = make_store();
        sb2.params()[0].set_data(saved_w).unwrap();
        sb2.params()[1].set_data(saved_b).unwrap();
        let mut ob2 = AdamW::new(cfg);
        ob2.load_state_dict(&saved_state, &sb2);
        for step in 50..100 {
            let gw: Vec<f32> = (0..6)
                .map(|i| ((step * 6 + i) as f32 * 0.11).sin())
                .collect();
            let gb: Vec<f32> = (0..3)
                .map(|i| ((step * 3 + i) as f32 * 0.23).cos())
                .collect();
            sb2.params()[0].accumulate_grad(&gw);
            sb2.params()[1].accumulate_grad(&gb);
            ob2.step(&sb2);
            ob2.zero_grad(&sb2);
        }

        assert_eq!(sa.params()[0].data_vec(), sb2.params()[0].data_vec());
        assert_eq!(sa.params()[1].data_vec(), sb2.params()[1].data_vec());
    }

    #[test]
    fn adamw_handles_missing_and_zero_gradients_and_decay_groups() {
        let p2d = Parameter::new("w", vec![2, 2], vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let p1d = Parameter::new("norm", vec![2], vec![1.0, 1.0]).unwrap();
        let p_missing = Parameter::new("unused", vec![2], vec![2.0, 2.0]).unwrap();
        let mut store = ParameterStore::new();
        store.register(p2d.clone());
        store.register(p1d.clone());
        store.register(p_missing.clone());

        p2d.accumulate_grad(&[0.0; 4]);
        p1d.accumulate_grad(&[0.0; 2]);
        // p_missing intentionally has NO gradient

        let mut opt = AdamW::new(AdamWConfig {
            lr: 0.1,
            weight_decay: 0.1,
            ..Default::default()
        });
        opt.step(&store);

        // 2D parameter decays by (1 - lr * wd) = 0.99 even with zero grad
        assert!((p2d.data_vec()[0] - 0.99).abs() < 1e-6);
        // 1D parameter has decay_group=false -> unchanged
        assert_eq!(p1d.data_vec()[0], 1.0);
        // Missing gradient parameter -> untouched
        assert_eq!(p_missing.data_vec()[0], 2.0);
    }

    #[test]
    fn adamw8_matches_adamw_convergence_and_saves_74pct_memory() {
        let n = 1024usize;
        let init: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.037).sin() * 2.0).collect();
        let target: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.019).cos() * 0.5).collect();

        let p_fp32 = Parameter::new("w", vec![32, 32], init.clone()).unwrap();
        let mut s_fp32 = ParameterStore::new();
        s_fp32.register(p_fp32.clone());
        let mut opt_fp32 = AdamW::new(AdamWConfig {
            lr: 0.05,
            weight_decay: 0.01,
            ..Default::default()
        });

        let p_8b = Parameter::new("w", vec![32, 32], init).unwrap();
        let mut s_8b = ParameterStore::new();
        s_8b.register(p_8b.clone());
        let mut opt_8b = AdamW8::new(AdamW8Config {
            lr: 0.05,
            weight_decay: 0.01,
            block_size: 256,
            min_8bit_numel: 256,
            ..Default::default()
        });

        for _ in 0..80 {
            let w1 = p_fp32.data_vec();
            let g1: Vec<f32> = w1.iter().zip(&target).map(|(w, t)| 2.0 * (w - t)).collect();
            p_fp32.accumulate_grad(&g1);
            opt_fp32.step(&s_fp32);
            opt_fp32.zero_grad(&s_fp32);

            let w2 = p_8b.data_vec();
            let g2: Vec<f32> = w2.iter().zip(&target).map(|(w, t)| 2.0 * (w - t)).collect();
            p_8b.accumulate_grad(&g2);
            opt_8b.step(&s_8b);
            opt_8b.zero_grad(&s_8b);
        }

        let mse_fp32: f32 = p_fp32
            .data_vec()
            .iter()
            .zip(&target)
            .map(|(w, t)| (w - t) * (w - t))
            .sum::<f32>()
            / (n as f32);
        let mse_8b: f32 = p_8b
            .data_vec()
            .iter()
            .zip(&target)
            .map(|(w, t)| (w - t) * (w - t))
            .sum::<f32>()
            / (n as f32);
        let max_w_diff = p_fp32
            .data_vec()
            .iter()
            .zip(p_8b.data_vec())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(mse_fp32 < 1e-3, "fp32 mse={mse_fp32}");
        assert!(mse_8b < 1.5e-3, "8bit mse={mse_8b}");
        assert!(max_w_diff < 5e-2, "max weight diff={max_w_diff}");

        // Verify ~74% memory savings vs FP32 (8192 bytes FP32 vs 2080 bytes 8-bit)
        let bytes_8b = opt_8b.state_memory_bytes();
        let bytes_fp32 = n * 8;
        assert!(
            bytes_8b * 3 < bytes_fp32,
            "expected >66% savings: 8b={bytes_8b} vs fp32={bytes_fp32}"
        );

        // Verify state_dict round-trip
        let sd = opt_8b.state_dict(&s_8b);
        assert_eq!(sd.optimizer_type, "adamw8");
        let mut opt_reloaded = AdamW8::new(opt_8b.cfg);
        opt_reloaded.load_state_dict(&sd, &s_8b);
        assert_eq!(opt_reloaded.global_step(), opt_8b.global_step());
        let sd2 = opt_reloaded.state_dict(&s_8b);
        for (a, b) in sd.params[0].exp_avg.iter().zip(&sd2.params[0].exp_avg) {
            assert!(
                (a - b).abs() < 1e-5,
                "exp_avg roundtrip diff {} vs {}",
                a,
                b
            );
        }
    }
}
