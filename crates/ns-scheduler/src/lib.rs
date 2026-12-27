//! Learning rate schedulers (`ns-scheduler`) for Neural Systems ML.
//!
//! Supports step-based and token-based scheduling, exact checkpoint state serialization,
//! and bit-exact parity with RustAI's cosine warmup schedule.

pub mod resources;

use std::f64::consts::PI;

/// Common interface for step-based learning rate schedules.
pub trait LrScheduler: std::fmt::Debug {
    /// Computes the learning rate at `step` without mutating internal state.
    fn lr_at(&self, step: u64) -> f64;
    /// Advances the internal step counter by 1 and returns the learning rate for the new step.
    fn step(&mut self) -> f64;
    /// Returns the learning rate at the current step.
    fn current_lr(&self) -> f64;
    /// Returns the current step index.
    fn current_step(&self) -> u64;
    /// Restores the internal step index (used when resuming from checkpoints).
    fn set_step(&mut self, step: u64);
    /// Human-readable schedule name.
    fn name(&self) -> &'static str;
}

/// Constant learning rate.
#[derive(Debug, Clone)]
pub struct ConstantLr {
    pub lr: f64,
    pub step: u64,
}

impl ConstantLr {
    #[must_use]
    pub const fn new(lr: f64) -> Self {
        Self { lr, step: 0 }
    }
}

impl LrScheduler for ConstantLr {
    fn lr_at(&self, _step: u64) -> f64 {
        self.lr
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr
    }
    fn current_lr(&self) -> f64 {
        self.lr
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "constant"
    }
}

/// Linear decay from `start_lr` to `end_lr` over `total_steps`.
#[derive(Debug, Clone)]
pub struct LinearLr {
    pub start_lr: f64,
    pub end_lr: f64,
    pub total_steps: u64,
    pub step: u64,
}

impl LinearLr {
    #[must_use]
    pub fn new(start_lr: f64, end_lr: f64, total_steps: u64) -> Self {
        Self {
            start_lr,
            end_lr,
            total_steps: total_steps.max(1),
            step: 0,
        }
    }
}

impl LrScheduler for LinearLr {
    fn lr_at(&self, step: u64) -> f64 {
        let p = (step as f64 / self.total_steps as f64).clamp(0.0, 1.0);
        self.start_lr + (self.end_lr - self.start_lr) * p
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr_at(self.step)
    }
    fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "linear"
    }
}

/// Linear warmup from `0` to `peak_lr` over `warmup_steps`, then holds `peak_lr`.
#[derive(Debug, Clone)]
pub struct LinearWarmup {
    pub peak_lr: f64,
    pub warmup_steps: u64,
    pub step: u64,
}

impl LinearWarmup {
    #[must_use]
    pub const fn new(peak_lr: f64, warmup_steps: u64) -> Self {
        Self {
            peak_lr,
            warmup_steps,
            step: 0,
        }
    }
}

impl LrScheduler for LinearWarmup {
    fn lr_at(&self, step: u64) -> f64 {
        if self.warmup_steps == 0 || step >= self.warmup_steps {
            self.peak_lr
        } else {
            self.peak_lr * ((step + 1) as f64 / self.warmup_steps as f64)
        }
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr_at(self.step)
    }
    fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "linear_warmup"
    }
}

/// Pure cosine annealing from `max_lr` down to `min_lr` over `total_steps`.
#[derive(Debug, Clone)]
pub struct CosineDecay {
    pub max_lr: f64,
    pub min_lr: f64,
    pub total_steps: u64,
    pub step: u64,
}

impl CosineDecay {
    #[must_use]
    pub fn new(max_lr: f64, min_lr: f64, total_steps: u64) -> Self {
        Self {
            max_lr,
            min_lr,
            total_steps: total_steps.max(1),
            step: 0,
        }
    }
}

impl LrScheduler for CosineDecay {
    fn lr_at(&self, step: u64) -> f64 {
        let p = (step as f64 / self.total_steps as f64).clamp(0.0, 1.0);
        let coeff = 0.5 * (1.0 + (PI * p).cos());
        self.min_lr + coeff * (self.max_lr - self.min_lr)
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr_at(self.step)
    }
    fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "cosine"
    }
}

/// Linear warmup followed by cosine decay — exact match to RustAI `cosine_lr(step, warmup, total, max_lr, min_lr)`.
#[derive(Debug, Clone)]
pub struct CosineWithWarmup {
    pub max_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub step: u64,
}

impl CosineWithWarmup {
    #[must_use]
    pub fn new(max_lr: f64, min_lr: f64, warmup_steps: u64, total_steps: u64) -> Self {
        Self {
            max_lr,
            min_lr,
            warmup_steps,
            total_steps: total_steps.max(1),
            step: 0,
        }
    }
}

impl LrScheduler for CosineWithWarmup {
    fn lr_at(&self, step: u64) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.max_lr * ((step + 1) as f64 / self.warmup_steps as f64);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let denom = self.total_steps.saturating_sub(self.warmup_steps).max(1) as f64;
        let progress = ((step - self.warmup_steps) as f64 / denom).clamp(0.0, 1.0);
        let coeff = 0.5 * (1.0 + (PI * progress).cos());
        self.min_lr + coeff * (self.max_lr - self.min_lr)
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr_at(self.step)
    }
    fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "cosine_with_warmup"
    }
}

/// Exponential decay `base_lr * gamma^step` floored at `min_lr`.
#[derive(Debug, Clone)]
pub struct ExponentialDecay {
    pub base_lr: f64,
    pub gamma: f64,
    pub min_lr: f64,
    pub step: u64,
}

impl ExponentialDecay {
    #[must_use]
    pub const fn new(base_lr: f64, gamma: f64, min_lr: f64) -> Self {
        Self {
            base_lr,
            gamma,
            min_lr,
            step: 0,
        }
    }
}

impl LrScheduler for ExponentialDecay {
    fn lr_at(&self, step: u64) -> f64 {
        (self.base_lr * self.gamma.powf(step as f64)).max(self.min_lr)
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr_at(self.step)
    }
    fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "exponential"
    }
}

/// Polynomial decay from `base_lr` to `min_lr` with exponent `power`.
#[derive(Debug, Clone)]
pub struct PolynomialDecay {
    pub base_lr: f64,
    pub min_lr: f64,
    pub total_steps: u64,
    pub power: f64,
    pub step: u64,
}

impl PolynomialDecay {
    #[must_use]
    pub fn new(base_lr: f64, min_lr: f64, total_steps: u64, power: f64) -> Self {
        Self {
            base_lr,
            min_lr,
            total_steps: total_steps.max(1),
            power,
            step: 0,
        }
    }
}

impl LrScheduler for PolynomialDecay {
    fn lr_at(&self, step: u64) -> f64 {
        let p = (step as f64 / self.total_steps as f64).clamp(0.0, 1.0);
        self.min_lr + (self.base_lr - self.min_lr) * (1.0 - p).powf(self.power)
    }
    fn step(&mut self) -> f64 {
        self.step += 1;
        self.lr_at(self.step)
    }
    fn current_lr(&self) -> f64 {
        self.lr_at(self.step)
    }
    fn current_step(&self) -> u64 {
        self.step
    }
    fn set_step(&mut self, step: u64) {
        self.step = step;
    }
    fn name(&self) -> &'static str {
        "polynomial"
    }
}

/// Metric-driven plateau scheduler: multiplies LR by `factor` after `patience` evaluations without improvement.
#[derive(Debug, Clone)]
pub struct ReduceOnPlateau {
    pub lr: f64,
    pub min_lr: f64,
    pub factor: f64,
    pub patience: u64,
    pub threshold: f64,
    pub best_metric: f64,
    pub num_bad_epochs: u64,
}

impl ReduceOnPlateau {
    #[must_use]
    pub const fn new(lr: f64, min_lr: f64, factor: f64, patience: u64) -> Self {
        Self {
            lr,
            min_lr,
            factor,
            patience,
            threshold: 1e-4,
            best_metric: f64::INFINITY,
            num_bad_epochs: 0,
        }
    }

    /// Observes a validation loss (lower is better) and returns the active LR.
    pub fn observe(&mut self, metric: f64) -> f64 {
        if metric < self.best_metric - self.threshold {
            self.best_metric = metric;
            self.num_bad_epochs = 0;
        } else {
            self.num_bad_epochs += 1;
            if self.num_bad_epochs > self.patience {
                self.lr = (self.lr * self.factor).max(self.min_lr);
                self.num_bad_epochs = 0;
            }
        }
        self.lr
    }
}

/// Token-based schedule adapter mapping `tokens_seen` to any step-based schedule.
#[derive(Debug, Clone)]
pub struct TokenBasedSchedule<S: LrScheduler> {
    pub inner: S,
    pub tokens_per_step: u64,
    pub tokens_seen: u64,
}

impl<S: LrScheduler> TokenBasedSchedule<S> {
    #[must_use]
    pub fn new(inner: S, tokens_per_step: u64) -> Self {
        Self {
            inner,
            tokens_per_step: tokens_per_step.max(1),
            tokens_seen: 0,
        }
    }

    pub fn advance_tokens(&mut self, delta_tokens: u64) -> f64 {
        self.tokens_seen = self.tokens_seen.saturating_add(delta_tokens);
        let eff_step = self.tokens_seen / self.tokens_per_step;
        self.inner.set_step(eff_step);
        self.inner.current_lr()
    }
}

/// Config-driven scheduler enum supporting all standard schedules + checkpoint resume.
#[derive(Debug, Clone)]
pub enum AnyScheduler {
    Constant(ConstantLr),
    Linear(LinearLr),
    LinearWarmup(LinearWarmup),
    Cosine(CosineDecay),
    CosineWithWarmup(CosineWithWarmup),
    Exponential(ExponentialDecay),
    Polynomial(PolynomialDecay),
}

impl AnyScheduler {
    #[must_use]
    pub fn from_name(
        name: &str,
        max_lr: f64,
        min_lr: f64,
        warmup_steps: u64,
        total_steps: u64,
    ) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "constant" => Self::Constant(ConstantLr::new(max_lr)),
            "linear" => Self::Linear(LinearLr::new(max_lr, min_lr, total_steps)),
            "linear_warmup" | "warmup" => {
                Self::LinearWarmup(LinearWarmup::new(max_lr, warmup_steps))
            }
            "cosine_decay" => Self::Cosine(CosineDecay::new(max_lr, min_lr, total_steps)),
            "exponential" | "exp" => Self::Exponential(ExponentialDecay::new(max_lr, 0.99, min_lr)),
            "polynomial" | "poly" => {
                Self::Polynomial(PolynomialDecay::new(max_lr, min_lr, total_steps, 1.0))
            }
            _ => Self::CosineWithWarmup(CosineWithWarmup::new(
                max_lr,
                min_lr,
                warmup_steps,
                total_steps,
            )),
        }
    }
}

impl LrScheduler for AnyScheduler {
    fn lr_at(&self, step: u64) -> f64 {
        match self {
            Self::Constant(s) => s.lr_at(step),
            Self::Linear(s) => s.lr_at(step),
            Self::LinearWarmup(s) => s.lr_at(step),
            Self::Cosine(s) => s.lr_at(step),
            Self::CosineWithWarmup(s) => s.lr_at(step),
            Self::Exponential(s) => s.lr_at(step),
            Self::Polynomial(s) => s.lr_at(step),
        }
    }
    fn step(&mut self) -> f64 {
        match self {
            Self::Constant(s) => s.step(),
            Self::Linear(s) => s.step(),
            Self::LinearWarmup(s) => s.step(),
            Self::Cosine(s) => s.step(),
            Self::CosineWithWarmup(s) => s.step(),
            Self::Exponential(s) => s.step(),
            Self::Polynomial(s) => s.step(),
        }
    }
    fn current_lr(&self) -> f64 {
        match self {
            Self::Constant(s) => s.current_lr(),
            Self::Linear(s) => s.current_lr(),
            Self::LinearWarmup(s) => s.current_lr(),
            Self::Cosine(s) => s.current_lr(),
            Self::CosineWithWarmup(s) => s.current_lr(),
            Self::Exponential(s) => s.current_lr(),
            Self::Polynomial(s) => s.current_lr(),
        }
    }
    fn current_step(&self) -> u64 {
        match self {
            Self::Constant(s) => s.current_step(),
            Self::Linear(s) => s.current_step(),
            Self::LinearWarmup(s) => s.current_step(),
            Self::Cosine(s) => s.current_step(),
            Self::CosineWithWarmup(s) => s.current_step(),
            Self::Exponential(s) => s.current_step(),
            Self::Polynomial(s) => s.current_step(),
        }
    }
    fn set_step(&mut self, step: u64) {
        match self {
            Self::Constant(s) => s.set_step(step),
            Self::Linear(s) => s.set_step(step),
            Self::LinearWarmup(s) => s.set_step(step),
            Self::Cosine(s) => s.set_step(step),
            Self::CosineWithWarmup(s) => s.set_step(step),
            Self::Exponential(s) => s.set_step(step),
            Self::Polynomial(s) => s.set_step(step),
        }
    }
    fn name(&self) -> &'static str {
        match self {
            Self::Constant(s) => s.name(),
            Self::Linear(s) => s.name(),
            Self::LinearWarmup(s) => s.name(),
            Self::Cosine(s) => s.name(),
            Self::CosineWithWarmup(s) => s.name(),
            Self::Exponential(s) => s.name(),
            Self::Polynomial(s) => s.name(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_with_warmup_matches_rustai_v32_curve() {
        // Exact RustAI-100M v3.2 SFT schedule: warmup=61, total=1236, max=4e-5, min=3e-6
        let mut sched = CosineWithWarmup::new(4e-5, 3e-6, 61, 1236);
        assert!((sched.lr_at(0) - 4e-5 / 61.0).abs() < 1e-12);
        assert!((sched.lr_at(60) - 4e-5).abs() < 1e-12);
        assert!((sched.lr_at(61) - 4e-5).abs() < 1e-12);
        // Midpoint of decay
        let mid = 61 + (1236 - 61) / 2;
        assert!((sched.lr_at(mid) - 2.15e-5).abs() < 1e-6);
        assert!((sched.lr_at(1236) - 3e-6).abs() < 1e-12);
        assert!((sched.lr_at(2000) - 3e-6).abs() < 1e-12);

        // Resume at step 500
        sched.set_step(500);
        assert_eq!(sched.current_step(), 500);
        assert!((sched.current_lr() - sched.lr_at(500)).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_and_token_based_schedules() {
        let mut rop = ReduceOnPlateau::new(1e-3, 1e-5, 0.5, 2);
        assert_eq!(rop.observe(2.0), 1e-3);
        assert_eq!(rop.observe(1.5), 1e-3);
        assert_eq!(rop.observe(1.6), 1e-3);
        assert_eq!(rop.observe(1.6), 1e-3);
        assert!((rop.observe(1.6) - 5e-4).abs() < 1e-12);

        let mut tok = TokenBasedSchedule::new(LinearLr::new(1e-3, 0.0, 10), 1000);
        let lr5 = tok.advance_tokens(5000);
        assert!((lr5 - 5e-4).abs() < 1e-12);
    }
}
