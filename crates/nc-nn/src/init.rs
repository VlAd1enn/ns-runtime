//! Deterministic cross-platform PRNG and neural network parameter initializers (`nc-nn::init`).

use std::f64::consts::TAU;

/// Deterministic splitmix64 / xorshift64* generator for reproducible weight initialization & dropout.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    #[must_use]
    pub const fn seed_from_u64(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform float in `[low, high)`.
    #[inline]
    pub fn uniform_f32(&mut self, low: f32, high: f32) -> f32 {
        (f64::from(low) + self.next_f64() * (f64::from(high) - f64::from(low))) as f32
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn normal_f32(&mut self, mean: f32, std: f32) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let z0 = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        (f64::from(mean) + f64::from(std) * z0) as f32
    }

    /// Generates a Bernoulli keep-mask (`1` with probability `1 - p`, `0` with probability `p`).
    pub fn dropout_mask(&mut self, len: usize, p: f32) -> Vec<u8> {
        let pf = f64::from(p);
        (0..len).map(|_| u8::from(self.next_f64() >= pf)).collect()
    }
}

/// Supported parameter initialization schemes (Spec §11).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InitScheme {
    Zeros,
    Ones,
    Uniform {
        low: f32,
        high: f32,
    },
    Normal {
        mean: f32,
        std: f32,
    },
    XavierUniform,
    XavierNormal,
    KaimingUniform,
    KaimingNormal,
    /// RustAI / GPT-2 style `N(0, 0.02)` with optional residual projection scaling `0.02 / sqrt(2 * n_layers)`.
    RustAi {
        std: f32,
        residual_layers: Option<usize>,
    },
}

/// Generates initialized FP32 weights for `shape` using `scheme` and deterministic `rng`.
#[must_use]
pub fn initialize_weights(shape: &[usize], scheme: InitScheme, rng: &mut Rng) -> Vec<f32> {
    let numel: usize = shape.iter().product();
    let fan_in = if shape.len() >= 2 {
        shape[1]
    } else {
        shape.first().copied().unwrap_or(1)
    }
    .max(1) as f32;
    let fan_out = shape.first().copied().unwrap_or(1).max(1) as f32;

    match scheme {
        InitScheme::Zeros => vec![0.0f32; numel],
        InitScheme::Ones => vec![1.0f32; numel],
        InitScheme::Uniform { low, high } => {
            (0..numel).map(|_| rng.uniform_f32(low, high)).collect()
        }
        InitScheme::Normal { mean, std } => (0..numel).map(|_| rng.normal_f32(mean, std)).collect(),
        InitScheme::XavierUniform => {
            let bound = (6.0 / (fan_in + fan_out)).sqrt();
            (0..numel).map(|_| rng.uniform_f32(-bound, bound)).collect()
        }
        InitScheme::XavierNormal => {
            let std = (2.0 / (fan_in + fan_out)).sqrt();
            (0..numel).map(|_| rng.normal_f32(0.0, std)).collect()
        }
        InitScheme::KaimingUniform => {
            let bound = (6.0 / fan_in).sqrt();
            (0..numel).map(|_| rng.uniform_f32(-bound, bound)).collect()
        }
        InitScheme::KaimingNormal => {
            let std = (2.0 / fan_in).sqrt();
            (0..numel).map(|_| rng.normal_f32(0.0, std)).collect()
        }
        InitScheme::RustAi {
            std,
            residual_layers,
        } => {
            let eff_std = match residual_layers {
                Some(n) if n > 0 => std / ((2 * n) as f32).sqrt(),
                _ => std,
            };
            (0..numel).map(|_| rng.normal_f32(0.0, eff_std)).collect()
        }
    }
}
