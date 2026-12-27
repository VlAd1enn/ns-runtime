//! Exact-work direct native Q6_0 GEMV A/B. Projection-only diagnostic,
//! not a model throughput or quality benchmark.
use ns_core::{BackendKind, DType};
use ns_cpu::{CpuBackend, CpuKernelLevel, WeightMatrixRef};
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let (n, k, threads, reps, calls) = match args.as_slice() {
        [] => (1856, 768, 1, 10, 20),
        [n, k, t, r, c] => (*n, *k, *t, *r, *c),
        _ => {
            return Err(
                "Usage: nsm_q6_probe [rows cols threads repetitions calls_per_sample]".into(),
            );
        }
    };
    if n == 0 || k == 0 || !k.is_multiple_of(32) || threads == 0 || reps < 2 || calls == 0 {
        return Err(
            "Need nonzero dimensions, threads/calls, >=2 repetitions, and complete Q6_0 blocks"
                .into(),
        );
    }
    let bytes = n
        .checked_mul(k / 32)
        .and_then(|b| b.checked_mul(28))
        .ok_or("weights overflow")?;
    let working = k
        .checked_mul(4)
        .and_then(|v| n.checked_mul(24).and_then(|o| v.checked_add(o)))
        .and_then(|s| s.checked_add(bytes))
        .ok_or("working-set overflow")?;
    if working > 256 * 1024 * 1024
        || threads > std::thread::available_parallelism()?.get()
        || reps > 100
        || calls > 100
    {
        return Err(
            "Probe exceeds 256 MiB data cap, available logical cores, or 100 reps/calls".into(),
        );
    }
    let x: Vec<_> = (0..k).map(|i| (i as f32 * 0.051).cos()).collect();
    let mut weights = vec![0u8; bytes];
    let mut expected = Vec::with_capacity(n);
    let mut rng = 27u32;
    let stride = k / 32 * 28;
    let scales = [0.03125_f32, 0.0071, 0.00431, 0.1, 0.0625];
    // Generate packed data with F64 reference from the original codes, so
    // neither implementation under test participates in the oracle.
    for row in weights.chunks_exact_mut(stride) {
        let (mut value, mut magnitude) = (0.0_f64, 0.0_f64);
        for (b, block) in row.as_chunks_mut::<28>().0.iter_mut().enumerate() {
            let scale = scales[b % scales.len()];
            block[..4].copy_from_slice(&scale.to_le_bytes());
            for (i, v) in x[b * 32..(b + 1) * 32].iter().enumerate() {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let code = (rng >> 26) as u16;
                let shift = i * 6 % 8;
                let byte = 4 + i * 6 / 8;
                let packed = code << shift;
                block[byte] |= packed as u8;
                if shift > 2 {
                    block[byte + 1] |= (packed >> 8) as u8;
                }
                let term = f64::from(i32::from(code) - 32) * f64::from(scale) * f64::from(*v);
                value += term;
                magnitude += term.abs();
            }
        }
        expected.push((value, magnitude));
    }
    let w = WeightMatrixRef::Gguf {
        dtype: DType::Q6_0,
        data: &weights,
    };
    let mut backend = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
    if backend.kernel_level() == CpuKernelLevel::Scalar {
        return Err("AVX2+FMA unavailable".into());
    }
    backend.set_nsm_q6_simd(false);
    let mut out = vec![0.0; n];
    backend.matvec_weight(&mut out, w, &x, n, k)?;
    let legacy = out.clone();
    println!(
        "rows,cols,threads,trial,order,calls,q6_simd,elapsed_ms_per_call,max_abs_oracle,max_abs_legacy,within_tolerance"
    );
    for rep in 0..reps + 3 {
        for j in 0..2 {
            let active = !(rep + j).is_multiple_of(2);
            backend.set_nsm_q6_simd(active);
            let start = Instant::now();
            for _ in 0..calls {
                backend.matvec_weight(black_box(&mut out), w, black_box(&x), n, k)?;
                black_box(&out);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / calls as f64;
            let (mut max_ref, mut max_legacy) = (0.0_f64, 0.0_f64);
            let mut ok = true;
            for ((&found, &(oracle, abs)), &base) in out.iter().zip(&expected).zip(&legacy) {
                let ref_error = (f64::from(found) - oracle).abs();
                let legacy_error = (f64::from(found) - f64::from(base)).abs();
                max_ref = max_ref.max(ref_error);
                max_legacy = max_legacy.max(legacy_error);
                ok &= ref_error <= 1e-4 + abs * 1e-5 && legacy_error <= 2e-4 + abs * 2e-5;
            }
            if rep >= 3 {
                println!(
                    "{n},{k},{threads},{},{j},{calls},{active},{ms:.6},{max_ref:.9},{max_legacy:.9},{ok}",
                    rep - 2
                );
            }
            if !ok || !ms.is_finite() || ms <= 0.0 {
                return Err("numerical oracle or timing check failed".into());
            }
        }
    }
    Ok(())
}
