//! Automatic Mixed Precision (`nc-amp`) — FP32, FP16, and BF16 training policies,
//! dynamic/static [`GradScaler`], non-finite overflow detection, and conversion utilities.

use std::fmt;

use nc_autograd::ParameterStore;

/// Active training compute precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    /// Full IEEE-754 single precision (`f32`).
    #[default]
    Fp32,
    /// IEEE-754 half precision (`f16`) with FP32 master weights, FP32 accumulations, and loss scaling.
    Fp16,
    /// Brain floating point (`bf16`) with FP32 master weights & FP32 optimizer states (no loss scaling needed).
    Bf16,
}

impl Precision {
    /// Parses a precision name (`fp32`/`f32`, `fp16`/`f16`, `bf16`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" | "float32" => Some(Self::Fp32),
            "fp16" | "f16" | "float16" => Some(Self::Fp16),
            "bf16" | "bfloat16" => Some(Self::Bf16),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
        }
    }

    #[must_use]
    pub const fn requires_loss_scaling(self) -> bool {
        matches!(self, Self::Fp16)
    }

    /// Selects the optimal precision for a CUDA compute capability (`major.minor`), or `Fp32` on CPU.
    #[must_use]
    pub const fn auto_select(cuda_sm_major: Option<i32>) -> Self {
        match cuda_sm_major {
            Some(m) if m >= 8 => Self::Bf16, // Ampere+ (RTX 3070M sm_86) supports native BF16 Tensor Cores
            Some(m) if m >= 7 => Self::Fp16, // Volta/Turing FP16 Tensor Cores
            _ => Self::Fp32,
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Precision policy specifying which operators remain in FP32 for numerical stability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmpPolicy {
    pub compute_precision: Precision,
    pub master_weights_fp32: bool,
    pub optimizer_states_fp32: bool,
    pub keep_norms_fp32: bool,
    pub keep_softmax_fp32: bool,
    pub keep_loss_fp32: bool,
    pub allow_tf32: bool,
}

impl AmpPolicy {
    #[must_use]
    pub const fn for_precision(precision: Precision) -> Self {
        Self {
            compute_precision: precision,
            master_weights_fp32: true,
            optimizer_states_fp32: true,
            keep_norms_fp32: true,
            keep_softmax_fp32: true,
            keep_loss_fp32: true,
            allow_tf32: matches!(precision, Precision::Bf16 | Precision::Fp16),
        }
    }
}

/// Serializable state of [`GradScaler`] for exact checkpoint save/resume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradScalerState {
    pub scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: u64,
    pub growth_tracker: u64,
    pub dynamic: bool,
    pub enabled: bool,
    pub overflow_count: u64,
    pub skipped_steps: u64,
}

const MIN_LOSS_SCALE: f32 = 1.0;
const MAX_DYNAMIC_LOSS_SCALE: f32 = 16_777_216.0;

impl GradScalerState {
    /// Validates persisted scaler state before a strict training restore.
    /// FP32 and BF16 use a disabled scaler; FP16 requires an enabled scaler.
    /// Overflow telemetry can be nonzero even when loss scaling is disabled.
    pub fn validate_for_precision(&self, precision: Precision) -> Result<(), &'static str> {
        if self.enabled != precision.requires_loss_scaling() {
            return Err("loss scaling does not match training precision");
        }
        if !self.scale.is_finite() || self.scale < MIN_LOSS_SCALE {
            return Err("scale must be finite and at least 1");
        }
        if !self.enabled && self.scale != MIN_LOSS_SCALE {
            return Err("disabled scaler must have unit scale");
        }
        if self.enabled && self.dynamic && self.scale > MAX_DYNAMIC_LOSS_SCALE {
            return Err("scale exceeds the dynamic scaler limit");
        }
        if !self.growth_factor.is_finite() || self.growth_factor < 1.0 {
            return Err("growth factor must be finite and at least 1");
        }
        if !(0.0 < self.backoff_factor && self.backoff_factor <= 1.0) {
            return Err("backoff factor must be finite and in (0, 1]");
        }
        if self.growth_interval == 0 || self.growth_tracker >= self.growth_interval {
            return Err("growth tracker must be below a positive growth interval");
        }
        if (!self.enabled || !self.dynamic) && self.growth_tracker != 0 {
            return Err("inactive growth tracker must be zero");
        }
        Ok(())
    }
}

/// Dynamic or static loss scaler for FP16 mixed-precision training (no-op when disabled / FP32 / BF16).
#[derive(Debug, Clone)]
pub struct GradScaler {
    scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: u64,
    growth_tracker: u64,
    min_scale: f32,
    max_scale: f32,
    dynamic: bool,
    enabled: bool,
    overflow_count: u64,
    skipped_steps: u64,
}

impl GradScaler {
    /// Creates a dynamic FP16 GradScaler (default initial scale `65536.0`, growth `2.0`, backoff `0.5`, interval `2000`).
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            scale: if enabled { 65536.0 } else { 1.0 },
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            growth_tracker: 0,
            min_scale: MIN_LOSS_SCALE,
            max_scale: MAX_DYNAMIC_LOSS_SCALE,
            dynamic: true,
            enabled,
            overflow_count: 0,
            skipped_steps: 0,
        }
    }

    /// Creates a static GradScaler with a fixed scale factor.
    #[must_use]
    pub fn static_scale(scale: f32) -> Self {
        Self {
            scale: scale.max(MIN_LOSS_SCALE),
            growth_factor: 1.0,
            backoff_factor: 1.0,
            growth_interval: u64::MAX,
            growth_tracker: 0,
            min_scale: MIN_LOSS_SCALE,
            max_scale: scale.max(MIN_LOSS_SCALE),
            dynamic: false,
            enabled: true,
            overflow_count: 0,
            skipped_steps: 0,
        }
    }

    /// Configures dynamic growth/backoff parameters.
    #[must_use]
    pub fn with_params(
        mut self,
        init_scale: f32,
        growth_factor: f32,
        backoff_factor: f32,
        growth_interval: u64,
    ) -> Self {
        if self.enabled {
            self.scale = init_scale.clamp(self.min_scale, self.max_scale);
        }
        self.growth_factor = growth_factor;
        self.backoff_factor = backoff_factor;
        self.growth_interval = growth_interval.max(1);
        self
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn scale(&self) -> f32 {
        if self.enabled { self.scale } else { 1.0 }
    }

    #[must_use]
    pub const fn overflow_count(&self) -> u64 {
        self.overflow_count
    }

    #[must_use]
    pub const fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Unscales every gradient in `store` by `1.0 / scale` and returns `true` if ALL gradients are finite
    /// (safe to take an optimizer step), or `false` if any `NaN`/`Inf` was detected (must skip step!).
    pub fn unscale_and_check(&mut self, store: &ParameterStore) -> bool {
        let inv_scale = if self.enabled { 1.0 / self.scale } else { 1.0 };
        let mut all_finite = true;
        for p in store.params() {
            if !p.requires_grad {
                continue;
            }
            let _ = p.with_grad_mut(|g| {
                for v in g.iter_mut() {
                    if self.enabled {
                        *v *= inv_scale;
                    }
                    if !v.is_finite() {
                        all_finite = false;
                    }
                }
            });
        }
        if !all_finite {
            self.overflow_count = self.overflow_count.saturating_add(1);
            self.skipped_steps = self.skipped_steps.saturating_add(1);
        }
        all_finite
    }

    /// Checks a standalone gradient slice (e.g. GPU-unscaled grad norm) for finiteness.
    pub fn check_finite_scalar(&mut self, grad_norm: f32) -> bool {
        if grad_norm.is_finite() {
            true
        } else {
            self.overflow_count = self.overflow_count.saturating_add(1);
            self.skipped_steps = self.skipped_steps.saturating_add(1);
            false
        }
    }

    /// Updates dynamic scale factor based on whether an overflow occurred on this step.
    pub fn update(&mut self, step_was_finite: bool) {
        if !self.enabled || !self.dynamic {
            return;
        }
        if !step_was_finite {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.growth_tracker = 0;
        } else {
            self.growth_tracker = self.growth_tracker.saturating_add(1);
            if self.growth_tracker >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.growth_tracker = 0;
            }
        }
    }

    #[must_use]
    pub const fn state(&self) -> GradScalerState {
        GradScalerState {
            scale: self.scale,
            growth_factor: self.growth_factor,
            backoff_factor: self.backoff_factor,
            growth_interval: self.growth_interval,
            growth_tracker: self.growth_tracker,
            dynamic: self.dynamic,
            enabled: self.enabled,
            overflow_count: self.overflow_count,
            skipped_steps: self.skipped_steps,
        }
    }

    /// Restores trusted scaler state. For persisted/untrusted state, call
    /// [`GradScalerState::validate_for_precision`] before restoring any model state.
    pub fn load_state(&mut self, s: GradScalerState) {
        self.scale = s.scale;
        self.growth_factor = s.growth_factor;
        self.backoff_factor = s.backoff_factor;
        self.growth_interval = s.growth_interval.max(1);
        self.growth_tracker = s.growth_tracker;
        self.min_scale = MIN_LOSS_SCALE;
        self.max_scale = if s.dynamic {
            MAX_DYNAMIC_LOSS_SCALE
        } else {
            s.scale.max(MIN_LOSS_SCALE)
        };
        self.dynamic = s.dynamic;
        self.enabled = s.enabled;
        self.overflow_count = s.overflow_count;
        self.skipped_steps = s.skipped_steps;
    }
}

/// Rounds an `f32` to IEEE-754 BF16 (round-to-nearest-even) and returns raw `u16` bits.
#[inline]
#[must_use]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16; // quiet NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Expands raw BF16 `u16` bits back to `f32`.
#[inline]
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Quantizes `v` to BF16 precision and returns the rounded `f32` value.
#[inline]
#[must_use]
pub fn round_to_bf16(v: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(v))
}

/// Converts `f32` to IEEE-754 FP16 `u16` bits (round-to-nearest-even).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        // Test the entire discarded field. Pre-shifting the significand drops
        // sticky bits and can mistake the next f32 above a midpoint for a tie.
        let mant = frac | 0x0080_0000;
        let shift = 14 - new_exp;
        let half = 1u32 << (shift - 1);
        let q = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        return sign | ((q + u32::from(rem > half || (rem == half && q & 1 != 0))) as u16);
    }
    let round_bit = 1u32 << 12;
    let mut half_frac = frac >> 13;
    if (frac & round_bit) != 0 && ((frac & (round_bit - 1)) != 0 || (half_frac & 1) != 0) {
        half_frac += 1;
        if half_frac == 0x0400 {
            let e = new_exp + 1;
            if e >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((e as u16) << 10);
        }
    }
    sign | ((new_exp as u16) << 10) | (half_frac as u16)
}

/// Converts IEEE-754 FP16 `u16` bits to `f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        let f32_frac = if frac == 0 {
            0
        } else {
            0x0040_0000 | (frac << 13)
        };
        return f32::from_bits(sign | 0x7F80_0000 | f32_frac);
    }
    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

/// Quantizes `v` to FP16 precision and returns the rounded `f32` value.
#[inline]
#[must_use]
pub fn round_to_f16(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nc_autograd::Parameter;

    #[test]
    fn fp16_subnormal_midpoints_include_all_discarded_bits() {
        // Exact adjacent binary16 values in the subnormal range differ by 2^-24.
        let step = 2.0_f32.powi(-24);
        for lower in 0..1024_u16 {
            let midpoint = (f32::from(lower) + 0.5) * step;
            for (value, nearest) in [
                (midpoint.next_down(), lower),
                (midpoint, lower + (lower & 1)),
                (midpoint.next_up(), lower + 1),
            ] {
                assert_eq!(f32_to_f16_bits(value), nearest);
                assert_eq!(f32_to_f16_bits(-value), 0x8000 | nearest);
            }
        }
    }

    #[test]
    fn grad_scaler_overflow_backoff_and_growth() {
        let mut scaler = GradScaler::new(true).with_params(1024.0, 2.0, 0.5, 3);
        let p = Parameter::new("w", vec![2], vec![1.0, 2.0]).unwrap();
        let mut store = ParameterStore::new();
        store.register(p.clone());

        // Finite scaled grads -> unscaled cleanly, grows after 3 steps
        for _ in 0..3 {
            p.zero_grad();
            p.accumulate_grad(&[1024.0 * 0.25, 1024.0 * -0.5]);
            assert!(scaler.unscale_and_check(&store));
            let g = p.grad_vec().unwrap();
            assert!((g[0] - 0.25).abs() < 1e-6);
            assert!((g[1] + 0.5).abs() < 1e-6);
            scaler.update(true);
        }
        assert_eq!(scaler.scale(), 2048.0);
        assert_eq!(scaler.overflow_count(), 0);

        // Inject Inf -> skips step & backs off to 1024.0
        p.zero_grad();
        p.accumulate_grad(&[f32::INFINITY, 1.0]);
        assert!(!scaler.unscale_and_check(&store));
        scaler.update(false);
        assert_eq!(scaler.scale(), 1024.0);
        assert_eq!(scaler.overflow_count(), 1);
        assert_eq!(scaler.skipped_steps(), 1);

        // Save/restore roundtrip
        let st = scaler.state();
        let mut scaler2 = GradScaler::new(false);
        scaler2.load_state(st);
        assert_eq!(scaler2.state(), st);
    }

    #[test]
    fn persisted_scaler_state_validates_before_strict_restore() {
        let valid = GradScaler::new(true).state();
        valid.validate_for_precision(Precision::Fp16).unwrap();
        GradScaler::static_scale(2.0)
            .state()
            .validate_for_precision(Precision::Fp16)
            .unwrap();
        let disabled = GradScalerState {
            overflow_count: 7,
            skipped_steps: 7,
            ..GradScaler::new(false).state()
        };
        for precision in [Precision::Fp32, Precision::Bf16] {
            disabled.validate_for_precision(precision).unwrap();
            assert!(valid.validate_for_precision(precision).is_err());
            assert!(
                GradScalerState {
                    scale: 2.0,
                    ..disabled
                }
                .validate_for_precision(precision)
                .is_err()
            );
            assert!(
                GradScalerState {
                    growth_tracker: 1,
                    ..disabled
                }
                .validate_for_precision(precision)
                .is_err()
            );
        }
        assert!(disabled.validate_for_precision(Precision::Fp16).is_err());
        for st in [
            GradScalerState {
                scale: 0.0,
                ..valid
            },
            GradScalerState {
                scale: f32::NAN,
                ..valid
            },
            GradScalerState {
                scale: f32::INFINITY,
                ..valid
            },
            GradScalerState {
                scale: MAX_DYNAMIC_LOSS_SCALE * 2.0,
                ..valid
            },
            GradScalerState {
                growth_factor: 0.0,
                ..valid
            },
            GradScalerState {
                growth_factor: f32::INFINITY,
                ..valid
            },
            GradScalerState {
                backoff_factor: 0.0,
                ..valid
            },
            GradScalerState {
                backoff_factor: 1.5,
                ..valid
            },
            GradScalerState {
                backoff_factor: f32::NAN,
                ..valid
            },
            GradScalerState {
                growth_interval: 0,
                ..valid
            },
            GradScalerState {
                growth_tracker: valid.growth_interval,
                ..valid
            },
            GradScalerState {
                growth_tracker: u64::MAX,
                ..valid
            },
            GradScalerState {
                dynamic: false,
                growth_tracker: 1,
                ..valid
            },
        ] {
            assert!(
                st.validate_for_precision(Precision::Fp16).is_err(),
                "accepted invalid state {st:?}"
            );
        }
    }

    #[test]
    fn restored_dynamic_scaler_uses_its_own_growth_bound() {
        let mut reference = GradScaler::new(true).with_params(128.0, 2.0, 0.5, 2);
        reference.update(true);
        let mut restored = GradScaler::static_scale(2.0);
        restored.load_state(reference.state());
        assert_eq!(restored.state(), reference.state());
        for finite in [true, false, true, true] {
            restored.update(finite);
            reference.update(finite);
            assert_eq!(restored.state(), reference.state());
        }
        assert_eq!(restored.scale(), 256.0);
    }

    #[test]
    fn scaler_counters_saturate_and_do_not_panic() {
        let mut scaler = GradScaler::new(true);
        let state = GradScalerState {
            overflow_count: u64::MAX,
            skipped_steps: u64::MAX,
            // Deliberately inject malformed trusted state to cover the
            // growth-counter arithmetic independently of restore validation.
            growth_tracker: u64::MAX,
            growth_interval: u64::MAX,
            ..scaler.state()
        };
        scaler.load_state(state);
        let p = Parameter::new("w", vec![1], vec![1.0]).unwrap();
        let mut store = ParameterStore::new();
        store.register(p.clone());
        p.accumulate_grad(&[f32::INFINITY]);
        assert!(!scaler.unscale_and_check(&store));
        assert!(!scaler.check_finite_scalar(f32::NAN));
        assert_eq!(scaler.overflow_count(), u64::MAX);
        assert_eq!(scaler.skipped_steps(), u64::MAX);
        scaler.update(true);
        assert_eq!(scaler.scale(), 2.0 * state.scale);
        assert_eq!(scaler.state().growth_tracker, 0);
    }

    #[test]
    fn bf16_and_f16_roundtrip_accuracy() {
        for &v in &[0.0f32, -0.0, 1.0, -3.5, 2.0f32.powi(-13), 65504.0, 1e-3] {
            let b = round_to_bf16(v);
            assert!(
                (b - v).abs() <= v.abs() * 0.01 + 1e-6,
                "bf16 mismatch for {v}: {b}"
            );
            let h = round_to_f16(v);
            assert!(
                (h - v).abs() <= v.abs() * 0.002 + 1e-6,
                "f16 mismatch for {v}: {h}"
            );
        }
        assert_eq!(Precision::auto_select(Some(8)), Precision::Bf16);
        assert_eq!(Precision::auto_select(Some(7)), Precision::Fp16);
        assert_eq!(Precision::auto_select(None), Precision::Fp32);
    }
}
