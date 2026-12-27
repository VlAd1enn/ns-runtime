//! A/B microprofile of the production batched Q4_K projection. Timings are
//! diagnostic only, never end-to-end tok/s. Run --release in an exclusive lane.
use ns_core::{BackendKind, DType};
use ns_cpu::{CpuBackend, CpuKernelLevel, WeightMatrixRef};
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let (m, n, k, threads, reps) = match args.as_slice() {
        [] => (30, 896, 4864, 2, 10),
        [m, n, k, th, r] => (*m, *n, *k, *th, *r),
        _ => {
            return Err(
                "Usage: q4k_prefill_probe [tokens output_rows input_cols threads repetitions]"
                    .into(),
            );
        }
    };
    if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(256) || threads == 0 || reps == 0 {
        return Err("Need nonzero dimensions, threads, repetitions and whole Q4_K blocks".into());
    }
    let bytes = n
        .checked_mul(k / 256)
        .and_then(|b| b.checked_mul(144))
        .ok_or("weights overflow")?;
    let input_len = m.checked_mul(k).ok_or("input overflow")?;
    let size = m.checked_mul(n).ok_or("output overflow")?;
    let working = input_len
        .checked_mul(4)
        .and_then(|i| size.checked_mul(8).and_then(|o| o.checked_add(i)))
        .and_then(|s| s.checked_add(bytes))
        .ok_or("working-set overflow")?;
    if working > 256 * 1024 * 1024
        || threads > std::thread::available_parallelism()?.get()
        || reps > 100
    {
        return Err("Probe exceeds 256 MiB data cap, available logical cores, or 100 reps".into());
    }
    let mut weights = vec![0u8; bytes];
    let mut rng = 27u32;
    for b in weights.as_chunks_mut::<144>().0 {
        b[..4].copy_from_slice(&[0, 48, 0, 44]);
        for v in &mut b[4..] {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (rng >> 24) as u8;
        }
    }
    let input: Vec<_> = (0..input_len).map(|i| ((i as f32) * 0.051).cos()).collect();
    let w = WeightMatrixRef::Gguf {
        dtype: DType::GgufQ4K,
        data: &weights,
    };
    let mut backend = CpuBackend::new(BackendKind::CpuSimd, Some(threads));
    if backend.kernel_level() == CpuKernelLevel::Scalar {
        return Err("AVX2+FMA unavailable: paired kernel not executed".into());
    }
    let mut out = vec![0.0; size];
    backend.set_q4k_paired_prefill(false);
    backend.matmul_nt_weight(&mut out, &input, w, m, n, k)?;
    let expected: Vec<_> = out.iter().map(|v| v.to_bits()).collect();
    println!("tokens,rows,cols,threads,trial,order,paired,elapsed_ms,bitwise_equal");
    for rep in 0..=reps {
        for j in 0..2 {
            let active = !(rep + j).is_multiple_of(2);
            backend.set_q4k_paired_prefill(active);
            let start = Instant::now();
            backend.matmul_nt_weight(black_box(&mut out), black_box(&input), w, m, n, k)?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let equal = out.iter().zip(&expected).all(|(v, b)| v.to_bits() == *b);
            if rep != 0 {
                println!("{m},{n},{k},{threads},{rep},{j},{active},{ms:.6},{equal}");
            }
            if !equal {
                return Err("bitwise parity failed".into());
            }
        }
    }
    Ok(())
}
