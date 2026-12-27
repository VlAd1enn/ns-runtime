//! Alternating exact-work A/B of native Q4_K GEMV, with one shared thread pool.
//! Diagnostic projection timing only; not a model throughput benchmark.
use nc_core::{BackendKind, DType};
use nc_cpu::{CpuBackend, CpuKernelLevel, WeightMatrixRef};
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let (n, k, threads, reps, calls) = match args.as_slice() {
        [] => (896, 4864, 2, 10, 20),
        [n, k, th, r, c] => (*n, *k, *th, *r, *c),
        _ => return Err(
            "Usage: q4k_decode_probe [output_rows input_cols threads repetitions calls_per_sample]"
                .into(),
        ),
    };
    if n == 0 || k == 0 || !k.is_multiple_of(256) || threads == 0 || reps < 2 || calls == 0 {
        return Err(
            "Need nonzero dimensions/threads/calls, >=2 repetitions and whole Q4_K blocks".into(),
        );
    }
    let bytes = n
        .checked_mul(k / 256)
        .and_then(|b| b.checked_mul(144))
        .ok_or("weights overflow")?;
    let working = k
        .checked_mul(4)
        .and_then(|x| n.checked_mul(8).and_then(|o| x.checked_add(o)))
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
    let mut weights = vec![0u8; bytes];
    let mut rng = 27u32;
    for block in weights.as_chunks_mut::<144>().0 {
        block[..4].copy_from_slice(&[0, 48, 0, 44]);
        for v in &mut block[4..] {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (rng >> 24) as u8;
        }
    }
    let input: Vec<_> = (0..k).map(|i| ((i as f32) * 0.051).cos()).collect();
    let w = WeightMatrixRef::Gguf {
        dtype: DType::GgufQ4K,
        data: &weights,
    };
    let mut backend = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
    if backend.kernel_level() == CpuKernelLevel::Scalar {
        return Err("AVX2+FMA unavailable: paired kernel not executed".into());
    }
    backend.set_q4k_paired_prefill(false);
    backend.set_q4k_paired_rows(false);
    let mut out = vec![0.0; n];
    backend.matvec_weight(&mut out, w, &input, n, k)?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err("invalid legacy result".into());
    }
    let expected: Vec<_> = out.iter().map(|v| v.to_bits()).collect();
    println!("rows,cols,threads,trial,order,calls,paired_rows,elapsed_ms_per_call,bitwise_equal");
    // Three warm-up pairs then exactly reps measured alternating pairs.
    for rep in 0..reps + 3 {
        for j in 0..2 {
            let active = !(rep + j).is_multiple_of(2);
            backend.set_q4k_paired_rows(active);
            let start = Instant::now();
            for _ in 0..calls {
                backend.matvec_weight(black_box(&mut out), w, black_box(&input), n, k)?;
                black_box(&out);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / calls as f64;
            let equal = out.iter().zip(&expected).all(|(v, b)| v.to_bits() == *b);
            if rep >= 3 {
                println!(
                    "{n},{k},{threads},{},{j},{calls},{active},{ms:.6},{equal}",
                    rep - 2
                );
            }
            if !equal || !ms.is_finite() || ms <= 0.0 {
                return Err("bitwise parity or timing check failed".into());
            }
        }
    }
    Ok(())
}
