//! Opt-in real-device benchmark. Explicit runs must fail (not skip) if CUDA,
//! Ampere MMA, or cuBLAS is absent. Nothing is written to model checkpoints.
//! Sample timing includes enqueue starvation between device events, if any;
//! it does not include allocations, transfers, startup, validation, or warmup.

use std::time::{Duration, Instant};

use nc_cuda::{CudaBackend, CudaBuffer, CudaEvent, GemmDataType, GemmOp};

const PAIRS: usize = 10;
const LAUNCHES: usize = 20;
// Policy is fixed before sampling. The caps bound the number of submitted batches
// and are evaluated only between completed pairs, never by dropping observations.
// The wall limit is not a GPU cancellation deadline: the last pair can overrun it.
const MIN_CONDITION_MS: f64 = 500.0;
const MAX_CONDITION_PAIRS: usize = 1024;
const MAX_CONDITION_TIME: Duration = Duration::from_millis(2500);
const STABLE_WINDOW: usize = 6;
const MAX_WINDOW_RATIO: f64 = 1.15;
const MAX_MEASURED_DRIFT_RATIO: f64 = 1.20;
const A_SEED: u32 = 0x9e37_79b9;
const B_SEED: u32 = 0x85eb_ca6b;

// Nonzero, exactly representable BF16 data. All products and partial sums for
// these bounded shapes are exactly representable FP32 multiples of 1/256.
fn scalar(index: usize, seed: u32) -> f32 {
    let mut x = (index as u32).wrapping_add(seed);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    ((x % 31) as i32 - 15) as f32 / 16.0
}

fn input(count: usize, seed: u32) -> Vec<u8> {
    (0..count)
        .flat_map(|i| ((scalar(i, seed).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Path {
    Native,
    Vendor,
}

struct Case<'a> {
    gpu: &'a CudaBackend,
    m: usize,
    n: usize,
    k: usize,
    a: CudaBuffer,
    b: CudaBuffer,
    out_native: CudaBuffer,
    out_vendor: CudaBuffer,
}

impl<'a> Case<'a> {
    fn new(gpu: &'a CudaBackend, [m, n, k]: [usize; 3]) -> Self {
        let alloc = gpu.allocator();
        Self {
            gpu,
            m,
            n,
            k,
            a: alloc.upload_bytes(&input(m * k, A_SEED)).unwrap(),
            b: alloc.upload_bytes(&input(n * k, B_SEED)).unwrap(),
            out_native: alloc.alloc_zeroed(m * n * 4).unwrap(),
            out_vendor: alloc.alloc_zeroed(m * n * 4).unwrap(),
        }
    }

    fn launch(&self, path: Path) {
        let (m, n, k) = (self.m, self.n, self.k);
        let (a, b) = (self.a.device_ptr(), self.b.device_ptr());
        match path {
            Path::Native => self.gpu.native_mma_gemm_nt_raw(
                self.out_native.device_ptr(),
                a,
                b,
                m,
                n,
                k,
                1.0,
                0.0,
                GemmDataType::BF16,
            ),
            Path::Vendor => self.gpu.gemm_row_major_raw(
                GemmOp::NoTrans,
                GemmOp::Trans,
                m,
                n,
                k,
                1.0,
                a,
                GemmDataType::BF16,
                b,
                GemmDataType::BF16,
                0.0,
                self.out_vendor.device_ptr(),
                GemmDataType::F32,
                false,
            ),
        }
        .unwrap();
    }

    fn parity(&self) {
        self.gpu.synchronize().unwrap();
        let count = self.m * self.n;
        let mut native = vec![0.0; count];
        let mut vendor = vec![0.0; count];
        self.out_native.copy_to_host_f32(&mut native).unwrap();
        self.out_vendor.copy_to_host_f32(&mut vendor).unwrap();
        let mut diff = 0.0f32;
        for (&a, &b) in native.iter().zip(&vendor) {
            assert!(a.is_finite() && b.is_finite(), "non-finite output");
            diff = diff.max((a - b).abs());
        }
        let mut cpu_diff = 0.0f32;
        // Include both corners and reproducible scattered cells across the matrix.
        for cell in [0, count - 1].into_iter().chain((0..63u64).map(|i| {
            (i.wrapping_mul(2_654_435_761).wrapping_add(224_682_251) % count as u64) as usize
        })) {
            let (row, col) = (cell / self.n, cell % self.n);
            let expected: f32 = (0..self.k)
                .map(|j| scalar(row * self.k + j, A_SEED) * scalar(col * self.k + j, B_SEED))
                .sum();
            cpu_diff = cpu_diff
                .max((native[cell] - expected).abs())
                .max((vendor[cell] - expected).abs());
        }
        println!(
            "parity,m={},n={},k={},full_cells={},cpu_checks=65,native_vendor_max_abs={},cpu_max_abs={}",
            self.m, self.n, self.k, count, diff, cpu_diff
        );
        assert!(diff <= 0.02 && cpu_diff <= 0.02, "output parity failed");
    }

    fn sample_pair(&self, i: usize, start: &CudaEvent, end: &CudaEvent) -> [f64; 2] {
        if i.is_multiple_of(2) {
            [
                self.sample(Path::Native, start, end),
                self.sample(Path::Vendor, start, end),
            ]
        } else {
            let vendor = self.sample(Path::Vendor, start, end);
            [self.sample(Path::Native, start, end), vendor]
        }
    }

    fn sample(&self, path: Path, start: &CudaEvent, end: &CudaEvent) -> f64 {
        start.record(self.gpu.stream()).unwrap();
        for _ in 0..LAUNCHES {
            self.launch(path);
        }
        end.record(self.gpu.stream()).unwrap();
        end.synchronize().unwrap();
        let ms = f64::from(CudaEvent::elapsed_ms(start, end).unwrap()) / LAUNCHES as f64;
        assert!(ms.is_finite() && ms > 0.0);
        ms
    }
}

fn conditioned(work_ms: f64, pairs: &[[f64; 2]]) -> bool {
    if work_ms < MIN_CONDITION_MS || pairs.len() < STABLE_WINDOW {
        return false;
    }
    let tail = &pairs[pairs.len() - STABLE_WINDOW..];
    (0..2).all(|p| {
        let lo = tail.iter().map(|x| x[p]).fold(f64::INFINITY, f64::min);
        let hi = tail.iter().map(|x| x[p]).fold(0.0, f64::max);
        hi <= MAX_WINDOW_RATIO * lo
    })
}

// A descriptive post-check, not an exclusion rule. Four samples from each end
// represent both alternating orders twice. The sign of the change is preserved.
fn end_start_ratio(samples: &[f64; PAIRS]) -> f64 {
    fn median4(slice: &[f64]) -> f64 {
        let mut a: [f64; 4] = slice.try_into().unwrap();
        a.sort_by(f64::total_cmp);
        0.5 * (a[1] + a[2])
    }
    median4(&samples[PAIRS - 4..]) / median4(&samples[..4])
}

// Indicates whether this specific drift screen passed, not whether the clocks
// were stationary. A symmetric endpoint ratio alone cannot detect oscillation.
fn drift_screen_passed(conditioning_converged: bool, ratio: f64) -> bool {
    conditioning_converged
        && (1.0 / MAX_MEASURED_DRIFT_RATIO..=MAX_MEASURED_DRIFT_RATIO).contains(&ratio)
}

#[test]
fn conditioning_requires_work_and_both_stable_paths() {
    let mut pairs = [[1.0, 0.6]; STABLE_WINDOW + 1];
    assert!(!conditioned(MIN_CONDITION_MS - 1.0, &pairs));
    assert!(!conditioned(MIN_CONDITION_MS, &pairs[..STABLE_WINDOW - 1]));
    pairs[0][0] = 4.0; // Outside the trailing window.
    assert!(conditioned(MIN_CONDITION_MS, &pairs));
    pairs[2][1] = 1.0;
    assert!(!conditioned(MIN_CONDITION_MS, &pairs));
    pairs[2] = [1.5, 0.6];
    assert!(!conditioned(MIN_CONDITION_MS, &pairs));
}

#[test]
fn drift_reports_direction_and_keeps_all_measurements() {
    let mut samples = [1.0; PAIRS];
    samples[PAIRS - 4..].copy_from_slice(&[0.4, 0.5, 0.5, 0.6]);
    assert_eq!(end_start_ratio(&samples), 0.5);
    assert!(!drift_screen_passed(true, end_start_ratio(&samples)));
    samples.reverse();
    assert_eq!(end_start_ratio(&samples), 2.0);
    assert!(!drift_screen_passed(true, end_start_ratio(&samples)));
    assert_eq!(describe(samples).0, 1.0);
    assert!(drift_screen_passed(true, 1.0));
    assert!(!drift_screen_passed(false, 1.0));
}

fn describe(mut samples: [f64; PAIRS]) -> (f64, f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let median = (samples[PAIRS / 2 - 1] + samples[PAIRS / 2]) * 0.5;
    let mean = samples.iter().sum::<f64>() / PAIRS as f64;
    let p95 = samples[(95 * PAIRS).div_ceil(100) - 1]; // nearest rank
    let sd = (samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (PAIRS - 1) as f64).sqrt();
    (median, mean, p95, sd)
}

#[test]
#[ignore = "controlled real-device benchmark; requires an exclusive CUDA lane"]
fn bf16_nt_event_timing_and_numerical_parity() {
    let gpu = CudaBackend::new(0, Some(256 * 1024 * 1024)).expect("CUDA device 0");
    assert!(
        gpu.has_native_mma_gemm() && gpu.has_cublas(),
        "requires sm80 MMA and cuBLAS"
    );
    println!(
        "device={:?},dtype=BF16,accumulator=FP32,layout=NT,alpha=1,beta=0,parity_launches_per_path=1,conditioning_min_event_ms={MIN_CONDITION_MS},conditioning_max_pairs={MAX_CONDITION_PAIRS},conditioning_wall_limit_ms={},conditioning_window={STABLE_WINDOW},conditioning_max_ratio={MAX_WINDOW_RATIO},measured_drift_ratio_limit={MAX_MEASURED_DRIFT_RATIO},sm_clock_telemetry=not_sampled,pairs={PAIRS},launches_per_sample={LAUNCHES}",
        gpu.device(),
        MAX_CONDITION_TIME.as_millis()
    );
    let cb = gpu.cublas().expect("checked above");
    println!(
        "cublas_version={},cublas_lib={},clock=CUDA_events",
        cb.version(),
        cb.library_path()
    );
    println!(
        "raw_columns=record,case,m,n,k,pair_index,native_first,native_ms_per_launch,vendor_ms_per_launch"
    );
    let start = CudaEvent::new(gpu.context().clone(), true).unwrap();
    let end = CudaEvent::new(gpu.context().clone(), true).unwrap();
    for (name, shape) in [
        ("training_ffn", [1024, 1856, 768]),
        ("prefill_ffn", [128, 1856, 768]),
        ("decode_dense", [1, 1856, 768]),
        ("batched_decode_dense", [8, 1856, 768]),
        ("small_projection", [32, 256, 256]),
        ("large_hidden_projection", [128, 4096, 4096]),
    ] {
        let case = Case::new(&gpu, shape);
        case.launch(Path::Native);
        case.launch(Path::Vendor);
        case.parity();
        let [m, n, k] = shape;
        let mut conditioning = Vec::with_capacity(MAX_CONDITION_PAIRS);
        let mut work_ms = 0.0;
        let begin = Instant::now();
        let reason = loop {
            let pair = case.sample_pair(conditioning.len(), &start, &end);
            work_ms += (pair[0] + pair[1]) * LAUNCHES as f64;
            conditioning.push(pair);
            if conditioned(work_ms, &conditioning) {
                break "CONVERGED";
            }
            if conditioning.len() >= MAX_CONDITION_PAIRS {
                break "PAIR_LIMIT";
            }
            if begin.elapsed() >= MAX_CONDITION_TIME {
                break "WALL_LIMIT";
            }
        };
        let condition_wall_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let mut native = [0.0; PAIRS];
        let mut vendor = [0.0; PAIRS];
        for i in 0..PAIRS {
            [native[i], vendor[i]] = case.sample_pair(i, &start, &end);
        }
        // Avoid console I/O between conditioning and measurement, and between trials.
        println!(
            "conditioning,{name},stop={reason},pairs={},event_ms={work_ms:.3},wall_ms={condition_wall_ms:.3}",
            conditioning.len()
        );
        for (i, [nt, cb]) in conditioning.into_iter().enumerate() {
            let native_first = i.is_multiple_of(2);
            println!("conditioning_raw,{name},{m},{n},{k},{i},{native_first},{nt:.9},{cb:.9}");
        }
        for i in 0..PAIRS {
            let native_first = i.is_multiple_of(2);
            println!(
                "raw,{name},{m},{n},{k},{i},{native_first},{:.9},{:.9}",
                native[i], vendor[i]
            );
        }
        let nflop = 2.0 * m as f64 * n as f64 * k as f64;
        for (path, samples) in [(Path::Native, native), (Path::Vendor, vendor)] {
            let end_over_start = end_start_ratio(&samples);
            let stable = drift_screen_passed(reason == "CONVERGED", end_over_start);
            let lo = samples.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = samples.iter().copied().fold(0.0, f64::max);
            println!(
                "timing_quality,{name},{path:?},end_over_start={end_over_start:.6},measured_max_min_ratio={:.6},drift_screen_pass={stable}",
                hi / lo
            );
            let (median, mean, p95, sd) = describe(samples);
            println!(
                "summary,{name},{path:?},median_ms={median:.9},mean_ms={mean:.9},p95_ms={p95:.9},sample_sd_ms={sd:.9},median_tflops={:.6}",
                nflop / (median * 1.0e9)
            );
        }
    }
}
