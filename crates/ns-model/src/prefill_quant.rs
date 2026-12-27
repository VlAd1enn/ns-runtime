//! Explicit opt-in, bounded native quantized prefill panel expansion.
//! A panel is decoded once for all activation rows, then consumed by the
//! existing CPU FP32 GEMM. No full model or full-matrix cache is retained.
use ns_core::{DType, DeviceError, RuntimeError};
use ns_cpu::{CpuBackend, WeightMatrixRef};
use ns_quant::{Q6_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QUANT_BLOCK_SIZE};

pub(super) const MAX_BYTES: usize = 512 * 1024;
const MAX_GGUF_BYTES: usize = 4 * 1024 * 1024;
const MIN_BYTES: usize = 4096;
const MAX_ROWS: usize = 64;
const MAX_GGUF_ROWS: usize = 256;
const MIN_BATCH: usize = 8;

#[derive(Debug, Clone)]
pub(super) struct QuantPanel {
    data: Box<[f32]>,
    calls: usize,
    gguf: bool,
}

impl QuantPanel {
    pub(super) fn new(bytes: usize) -> Result<Self, RuntimeError> {
        Self::new_impl(bytes, false)
    }

    pub(super) fn new_gguf(bytes: usize) -> Result<Self, RuntimeError> {
        Self::new_impl(bytes, true)
    }

    fn new_impl(bytes: usize, gguf: bool) -> Result<Self, RuntimeError> {
        let max = if gguf { MAX_GGUF_BYTES } else { MAX_BYTES };
        if !(MIN_BYTES..=max).contains(&bytes) || !bytes.is_multiple_of(4) {
            return Err(RuntimeError::InvalidConfig(format!(
                "quantized prefill panel budget must be {MIN_BYTES}..{max} bytes, multiple of 4"
            )));
        }
        let count = bytes / 4;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| DeviceError::OutOfMemory {
                requested_bytes: bytes,
            })?;
        data.resize(count, 0.0);
        Ok(Self {
            data: data.into_boxed_slice(),
            calls: 0,
            gguf,
        })
    }

    pub(super) fn is_gguf(&self) -> bool {
        self.gguf
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.data.as_ref())
    }

    pub(super) fn calls(&self) -> usize {
        self.calls
    }
}

/// Expand exactly one already validated panel. Native Q6_0 is 32 codes in
/// eight groups of four packed in three little-endian bytes. Native Q8_0
/// has signed codes. Both carry an FP32 scale, unlike GGUF formats.
fn decode(dtype: DType, src: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::Q8_0 => {
            for (input, output) in src
                .as_chunks::<Q8_0_BLOCK_BYTES>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<QUANT_BLOCK_SIZE>().0.iter_mut())
            {
                let scale = f32::from_le_bytes(input[..4].try_into().unwrap());
                for (value, &code) in output.iter_mut().zip(&input[4..]) {
                    *value = f32::from(code as i8) * scale;
                }
            }
        }
        DType::Q6_0 => {
            for (input, output) in src
                .as_chunks::<Q6_0_BLOCK_BYTES>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<QUANT_BLOCK_SIZE>().0.iter_mut())
            {
                let scale = f32::from_le_bytes(input[..4].try_into().unwrap());
                for (tri, target) in input[4..]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(output.as_chunks_mut::<4>().0.iter_mut())
                {
                    let [a, b, c] = [tri[0], tri[1], tri[2]];
                    let codes = [
                        a & 63,
                        (a >> 6) | ((b & 15) << 2),
                        (b >> 4) | ((c & 3) << 4),
                        c >> 2,
                    ];
                    for (dst, code) in target.iter_mut().zip(codes) {
                        *dst = (f32::from(code) - 32.0) * scale;
                    }
                }
            }
        }
        DType::GgufQ5_0 => ns_quant::dequantize_gguf_q5_0(src, dst),
        DType::GgufQ8_0 => ns_quant::dequantize_gguf_q8_0(src, dst),
        DType::GgufQ4K => ns_quant::dequantize_gguf_q4_k(src, dst),
        DType::GgufQ6K => ns_quant::dequantize_gguf_q6_k(src, dst),
        _ => unreachable!("only validated supported panel representations"),
    }
}

pub(super) fn matmul(
    backend: &CpuBackend,
    panel: &mut Option<QuantPanel>,
    out: &mut [f32],
    x: &[f32],
    w: WeightMatrixRef<'_>,
    [m, n, k]: [usize; 3],
) -> Result<(), RuntimeError> {
    let Some(panel) = panel else {
        return backend.matmul_nt_weight(out, x, w, m, n, k);
    };
    let (dtype, data) = match w {
        WeightMatrixRef::Q8_0(data) => (DType::Q8_0, data),
        WeightMatrixRef::Gguf {
            dtype: DType::Q6_0,
            data,
        } => (DType::Q6_0, data),
        WeightMatrixRef::Gguf { dtype, data }
            if panel.gguf
                && matches!(
                    dtype,
                    DType::GgufQ5_0 | DType::GgufQ8_0 | DType::GgufQ4K | DType::GgufQ6K
                ) =>
        {
            (dtype, data)
        }
        _ => return backend.matmul_nt_weight(out, x, w, m, n, k),
    };
    let block_size = dtype.block_size();
    let block_bytes = dtype.block_bytes();
    // Preserve all existing shape validation/error paths when ineligible.
    let Some(stride) = (k / block_size).checked_mul(block_bytes) else {
        return backend.matmul_nt_weight(out, x, w, m, n, k);
    };
    let Some(panel_row) = m.checked_add(k) else {
        return backend.matmul_nt_weight(out, x, w, m, n, k);
    };
    if m < MIN_BATCH
        || n == 0
        || k == 0
        || !k.is_multiple_of(block_size)
        || m.checked_mul(n).is_none_or(|v| v > out.len())
        || m.checked_mul(k).is_none_or(|v| v > x.len())
        || n.checked_mul(stride).is_none_or(|v| v > data.len())
    {
        return backend.matmul_nt_weight(out, x, w, m, n, k);
    }
    let cap = if panel.gguf { MAX_GGUF_ROWS } else { MAX_ROWS };
    // When all GGUF weight rows fit, the destination already has the
    // contiguous [m, n] layout required by GEMM. Decode once, write into
    // out directly, and don't reserve/copy a second [m, n] result tile.
    // Native NSM's adaptive panel policy and small-row fallback stay intact.
    if panel.gguf
        && (4..=cap).contains(&n)
        && let Some(len) = n.checked_mul(k)
        && len <= panel.data.len()
    {
        let weights = &mut panel.data[..len];
        decode(dtype, &data[..n * stride], weights);
        backend.matmul_nt_weight(out, x, WeightMatrixRef::F32(weights), m, n, k)?;
        panel.calls = panel.calls.saturating_add(1);
        return Ok(());
    }
    let rows = n.min(cap).min(panel.data.len() / panel_row);
    if rows < 4 {
        return backend.matmul_nt_weight(out, x, w, m, n, k);
    }
    // The fixed single storage reservation covers both weight expansion and
    // contiguous [m, rows] output. Its bound is independent of model size.
    let (weights, result) = panel.data.split_at_mut(rows * k);
    let result = &mut result[..rows * m];
    for start in (0..n).step_by(rows) {
        let count = (n - start).min(rows);
        let packed = &data[start * stride..(start + count) * stride];
        let weights = &mut weights[..count * k];
        let result = &mut result[..count * m];
        decode(dtype, packed, weights);
        backend.matmul_nt_weight(result, x, WeightMatrixRef::F32(weights), m, count, k)?;
        for (src, dst) in result
            .chunks_exact(count)
            .zip(out[..m * n].chunks_exact_mut(n))
        {
            dst[start..start + count].copy_from_slice(src);
        }
    }
    panel.calls = panel.calls.saturating_add(1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ns_core::BackendKind;
    use ns_quant::{dequantize_q6_0, dequantize_q8_0, quantize_q6_0, quantize_q8_0};

    #[test]
    fn native_panel_parity_odd_rows_and_batches() {
        let (m, n, k) = (9, 65, 96);
        let source: Vec<f32> = (0..n * k)
            .map(|i| (((i * 17) % 193) as f32 - 96.0) / 128.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13) % 127) as f32 - 63.0) / 128.0)
            .collect();
        let q6 = quantize_q6_0(&source).unwrap();
        let q8 = quantize_q8_0(&source).unwrap();
        let mut scratch = Some(QuantPanel::new(4096).unwrap()); // several bounded tiles
        let backend = CpuBackend::new(BackendKind::CpuSimd, Some(1));
        for w in [
            WeightMatrixRef::Q8_0(&q8),
            WeightMatrixRef::Gguf {
                dtype: DType::Q6_0,
                data: &q6,
            },
        ] {
            let reference = if w.dtype() == DType::Q8_0 {
                dequantize_q8_0(&q8).unwrap()
            } else {
                dequantize_q6_0(&q6).unwrap()
            };
            let mut out = vec![0.0; m * n];
            let mut legacy = vec![0.0; m * n];
            matmul(&backend, &mut scratch, &mut out, &x, w, [m, n, k]).unwrap();
            backend
                .matmul_nt_weight(&mut legacy, &x, w, m, n, k)
                .unwrap();
            for ((a, b), exact) in out.iter().zip(&legacy).zip(x.chunks_exact(k).flat_map(|x| {
                reference.chunks_exact(k).map(move |w| {
                    x.iter()
                        .zip(w)
                        .map(|(&x, &w)| f64::from(x) * f64::from(w))
                        .sum::<f64>()
                })
            })) {
                assert!(
                    (f64::from(*a) - exact).abs() < 2e-5,
                    "panel {a}, reference {exact}"
                );
                assert!((a - b).abs() < 4e-5, "panel {a}, direct {b}");
            }
        }
        let before = scratch.as_ref().unwrap();
        assert_eq!(before.calls(), 2);
        assert_eq!(before.bytes(), 4096);
        let mut y = vec![0.0; n];
        matmul(
            &backend,
            &mut scratch,
            &mut y,
            &x[..k],
            WeightMatrixRef::Q8_0(&q8),
            [1, n, k],
        )
        .unwrap();
        assert_eq!(scratch.as_ref().unwrap().calls(), 2);
        assert!(
            matmul(
                &backend,
                &mut scratch,
                &mut y,
                &x,
                WeightMatrixRef::Q8_0(&q8),
                [m, n, k]
            )
            .is_err()
        );
        assert!(QuantPanel::new(MAX_BYTES + 4).is_err());
        assert!(QuantPanel::new(1024).is_err());
    }

    #[test]
    fn gguf_full_panel_reuses_destination_at_exact_weight_budget() {
        let (m, n, k) = (17, 4, 256);
        let x: Vec<_> = (0..m * k).map(|i| (i % 23) as f32 - 11.0).collect();
        let stride = (k / 32) * DType::GgufQ8_0.block_bytes();
        let mut packed = vec![0; n * stride];
        let mut dense = Vec::with_capacity(n * k);
        for (i, block) in packed.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // scale 0.5
            for (j, code) in block[2..].iter_mut().enumerate() {
                let v = ((i * 13 + j) % 97) as i8 - 48;
                *code = v as u8;
                dense.push(f32::from(v) * 0.5);
            }
        }
        let backend = CpuBackend::new(BackendKind::CpuSimd, Some(2));
        let mut expected = vec![0.0; m * n];
        backend
            .matmul_nt_weight(&mut expected, &x, WeightMatrixRef::F32(&dense), m, n, k)
            .unwrap();
        let mut panel = Some(QuantPanel::new_gguf(n * k * 4).unwrap());
        let w = WeightMatrixRef::Gguf {
            dtype: DType::GgufQ8_0,
            data: &packed,
        };
        let mut out = vec![1234567.0; m * n + 3];
        matmul(&backend, &mut panel, &mut out, &x, w, [m, n, k]).unwrap();
        assert_eq!(&out[..m * n], expected);
        assert_eq!(&out[m * n..], &[1234567.0; 3]);
        assert_eq!(panel.as_ref().unwrap().calls(), 1);
        assert_eq!(panel.as_ref().unwrap().bytes(), 4096);

        // Seven tokens are below the prefill threshold. No panel operation.
        matmul(&backend, &mut panel, &mut out, &x, w, [7, n, k]).unwrap();
        assert_eq!(panel.as_ref().unwrap().calls(), 1);

        // Native Q8_0 adaptive panels still require scratch for result staging;
        // four weights fit at this budget but fewer than four result rows do.
        let mut native = Some(QuantPanel::new(n * k * 4).unwrap());
        let qw = quantize_q8_0(&dense).unwrap();
        let w = WeightMatrixRef::Q8_0(&qw);
        backend
            .matmul_nt_weight(&mut expected, &x, w, m, n, k)
            .unwrap();
        matmul(&backend, &mut native, &mut out, &x, w, [m, n, k]).unwrap();
        assert_eq!(&out[..m * n], expected);
        assert_eq!(native.as_ref().unwrap().calls(), 0);
    }

    #[test]
    fn gguf_panels_are_independent_opt_in_and_match_direct_dots() {
        let (m, n, k) = (9, 65, 256);
        let x: Vec<_> = (0..m * k)
            .map(|i| (((i * 13) % 127) as f32 - 63.0) / 128.0)
            .collect();
        let backend = CpuBackend::new(BackendKind::CpuSimd, Some(2));
        let mut gguf = Some(QuantPanel::new_gguf(64 * 1024).unwrap());
        let mut native = Some(QuantPanel::new(64 * 1024).unwrap());
        for dtype in [
            DType::GgufQ5_0,
            DType::GgufQ8_0,
            DType::GgufQ4K,
            DType::GgufQ6K,
        ] {
            let stride = k / dtype.block_size() * dtype.block_bytes();
            let mut packed: Vec<u8> = (0..n * stride)
                .map(|i| ((i * 73 + 17) % 256) as u8)
                .collect();
            for block in packed.chunks_exact_mut(dtype.block_bytes()) {
                if dtype == DType::GgufQ6K {
                    block[208..210].copy_from_slice(&0x3000u16.to_le_bytes());
                } else {
                    block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
                    if dtype == DType::GgufQ4K {
                        block[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
                    }
                }
            }
            let w = WeightMatrixRef::Gguf {
                dtype,
                data: &packed,
            };
            let mut a = vec![0.0; m * n];
            let mut b = vec![0.0; m * n];
            matmul(&backend, &mut native, &mut a, &x, w, [m, n, k]).unwrap();
            matmul(&backend, &mut gguf, &mut b, &x, w, [m, n, k]).unwrap();
            let mut row = vec![0.0; k];
            for r in 0..n {
                ns_quant::dequantize_row_to_f32(
                    dtype,
                    &packed[r * stride..(r + 1) * stride],
                    &mut row,
                )
                .unwrap();
                for t in 0..m {
                    let products = row
                        .iter()
                        .zip(&x[t * k..(t + 1) * k])
                        .map(|(&w, &x)| f64::from(w) * f64::from(x));
                    let expected = products.clone().sum::<f64>();
                    let tol = 1e-4 + 1e-5 * products.map(f64::abs).sum::<f64>();
                    assert!(
                        (f64::from(a[t * n + r]) - expected).abs() <= tol,
                        "{dtype} reference"
                    );
                    assert!(
                        (f64::from(b[t * n + r]) - expected).abs() <= tol,
                        "{dtype} panel"
                    );
                }
            }
        }
        assert_eq!(native.as_ref().unwrap().calls(), 0);
        assert_eq!(gguf.as_ref().unwrap().calls(), 4);
        assert_eq!(gguf.as_ref().unwrap().bytes(), 64 * 1024);
        assert!(QuantPanel::new_gguf(MAX_GGUF_BYTES + 4).is_err());
    }
}
