//! Offline weight calibration for the native NSM Q4_0 layout (not GGUF Q4_0).

use crate::{Q4_0_BLOCK_BYTES, QUANT_BLOCK_SIZE, quantize_q4_0};
use ns_core::TensorError;

const N: usize = QUANT_BLOCK_SIZE;
type Bytes = [u8; Q4_0_BLOCK_BYTES];

fn code(b: &Bytes, i: usize) -> i8 {
    let v = b[4 + i / 2];
    let nibble = if i.is_multiple_of(2) { v & 15 } else { v >> 4 };
    nibble as i8 - 8
}

fn scale_of(b: &Bytes) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

// Evaluate precisely the f32 product returned by the existing NSM decoder.
// Accumulate its error in f64 so large finite input and very small weights are comparable.
fn loss(block: &[f32; N], b: &Bytes) -> f64 {
    let scale = scale_of(b);
    block
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let d = f64::from(v) - f64::from(f32::from(code(b, i)) * scale);
            d * d
        })
        .sum()
}

fn candidate(block: &[f32; N], scale: f32) -> Bytes {
    let mut b = [0; Q4_0_BLOCK_BYTES];
    b[..4].copy_from_slice(&scale.to_le_bytes());
    let nibble = |v: f32| {
        let q = if scale > 0.0 {
            (f64::from(v) / f64::from(scale)).round().clamp(-8.0, 7.0) as i8
        } else {
            0
        };
        (q + 8) as u8
    };
    for (out, pair) in b[4..].iter_mut().zip(block.as_chunks::<2>().0) {
        *out = nibble(pair[0]) | (nibble(pair[1]) << 4);
    }
    b
}

/// Calibrates each 32-weight block at conversion time. Legacy max-abs codes are
/// the first candidate; keep them on an error tie. Test a signed-extrema scale
/// and a least-squares refinement from each seed, keeping only strictly smaller
/// squared error measured through the actual decoder. This proxy optimizes weight
/// reconstruction, not language-model perplexity or activation-weighted error.
/// File size, format, positive scale convention and inference kernels are unchanged.
pub fn quantize_q4_0_calibrated(src: &[f32]) -> Result<Vec<u8>, TensorError> {
    if !src.iter().all(|v| v.is_finite()) {
        return Err(TensorError::NumericalError(
            "Q4 calibration requires finite weights".into(),
        ));
    }
    let mut encoded = quantize_q4_0(src)?;
    for (block, bytes) in src
        .as_chunks::<N>()
        .0
        .iter()
        .zip(encoded.as_chunks_mut::<Q4_0_BLOCK_BYTES>().0)
    {
        let original = *bytes;
        let mut best = loss(block, &original);
        let extrema = block
            .iter()
            .map(|&v| if v < 0.0 { -v / 8.0 } else { v / 7.0 })
            .fold(0.0_f32, f32::max);
        let asymmetric = candidate(block, extrema);
        let mut consider = |b: Bytes| {
            let error = loss(block, &b);
            if error < best {
                *bytes = b;
                best = error;
            }
        };
        consider(asymmetric);
        for seed in [&original, &asymmetric] {
            let (mut numerator, mut denominator) = (0.0, 0.0);
            for (i, &v) in block.iter().enumerate() {
                let q = f64::from(code(seed, i));
                numerator += f64::from(v) * q;
                denominator += q * q;
            }
            if denominator > 0.0 {
                consider(candidate(block, (numerator / denominator) as f32));
            }
        }
        // At the finite f32 limits a rounded scale times a code can overflow.
        // MAX/8 is power-of-two scaled and safe for every signed nibble.
        if !best.is_finite() {
            *bytes = candidate(block, extrema.min(f32::MAX / 8.0));
        }
    }
    Ok(encoded)
}
