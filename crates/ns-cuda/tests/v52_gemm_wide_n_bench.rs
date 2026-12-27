//! Same-process controlled wide-N vs narrow LDMATRIX vs legacy vs vendor BF16 GEMM.
//! Device events exclude compilation, setup, allocations, copies, validation.
use ns_cuda::{
    CudaBackend, CudaBuffer, CudaEvent, ExperimentalLdmatrixGemm, GemmBackend, GemmDataType, GemmOp,
};

const TRIALS: usize = 12;
const LAUNCHES: usize = 20;
const A_SEED: u32 = 0x9e37_79b9;
const B_SEED: u32 = 0x85eb_ca6b;

// Same exact dyadic BF16 fixture as v52_gemm_bench.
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
const PATHS: [&str; 4] = ["legacy", "ldmatrix", "wide_n", "vendor"];
// Twelve measured rotations, each path occupies each order position 3 times.
const ORDERS: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]];

struct Case {
    m: usize,
    n: usize,
    k: usize,
    a: CudaBuffer,
    b: CudaBuffer,
    out: [CudaBuffer; 4],
}
impl Case {
    fn new(gpu: &CudaBackend, [m, n, k]: [usize; 3]) -> Self {
        let alloc = gpu.allocator();
        Self {
            m,
            n,
            k,
            a: alloc.upload_bytes(&input(m * k, A_SEED)).unwrap(),
            b: alloc.upload_bytes(&input(n * k, B_SEED)).unwrap(),
            out: std::array::from_fn(|_| alloc.alloc_zeroed(m * n * 4).unwrap()),
        }
    }
    fn launch(
        &self,
        gpu: &CudaBackend,
        candidates: [&ExperimentalLdmatrixGemm<'_>; 2],
        path: usize,
    ) {
        let (m, n, k) = (self.m, self.n, self.k);
        let (a, b, c) = (
            self.a.device_ptr(),
            self.b.device_ptr(),
            self.out[path].device_ptr(),
        );
        match path {
            0 => gpu.native_mma_gemm_nt_raw(c, a, b, m, n, k, 1.0, 0.0, GemmDataType::BF16),
            1 | 2 => {
                candidates[path - 1].gemm_nt_raw(c, a, b, m, n, k, 1.0, 0.0, GemmDataType::BF16)
            }
            3 => gpu.gemm_row_major_with_backend_raw(
                GemmBackend::Cublas,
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
                c,
                GemmDataType::F32,
                false,
            ),
            _ => unreachable!(),
        }
        .unwrap();
    }
    fn parity(&self, gpu: &CudaBackend) {
        gpu.synchronize().unwrap();
        let size = self.m * self.n;
        let mut got: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; size]);
        for (src, dst) in self.out.iter().zip(&mut got) {
            src.copy_to_host_f32(dst).unwrap();
        }
        let (mut vendor_err, mut cpu_err) = (0.0_f32, 0.0_f32);
        for i in 0..size {
            assert!(got.iter().all(|v| v[i].is_finite()));
            assert_eq!(
                got[0][i].to_bits(),
                got[1][i].to_bits(),
                "legacy vs LDMATRIX cell {i}"
            );
            assert_eq!(
                got[0][i].to_bits(),
                got[2][i].to_bits(),
                "legacy vs wide-N cell {i}"
            );
            vendor_err = vendor_err.max((got[0][i] - got[3][i]).abs());
        }
        for cell in [0, size - 1].into_iter().chain((0..63u64).map(|i| {
            ((i.wrapping_mul(2_654_435_761).wrapping_add(224_682_251)) % size as u64) as usize
        })) {
            let (r, c) = (cell / self.n, cell % self.n);
            let want: f64 = (0..self.k)
                .map(|j| {
                    f64::from(scalar(r * self.k + j, A_SEED))
                        * f64::from(scalar(c * self.k + j, B_SEED))
                })
                .sum();
            for v in &got {
                cpu_err = cpu_err.max((f64::from(v[cell]) - want).abs() as f32);
            }
        }
        assert!(
            cpu_err <= 0.02 && vendor_err <= 0.02,
            "numerical parity failed"
        );
        println!(
            "parity,m={},n={},k={},full_cells={},sampled_cpu=65,legacy_ldmatrix_wide_bitwise=true,vendor_max_abs={vendor_err},cpu_max_abs={cpu_err}",
            self.m, self.n, self.k, size
        );
    }
    fn sample(
        &self,
        gpu: &CudaBackend,
        candidates: [&ExperimentalLdmatrixGemm<'_>; 2],
        path: usize,
        start: &CudaEvent,
        end: &CudaEvent,
    ) -> f64 {
        start.record(gpu.stream()).unwrap();
        for _ in 0..LAUNCHES {
            self.launch(gpu, candidates, path);
        }
        end.record(gpu.stream()).unwrap();
        end.synchronize().unwrap();
        let ms = f64::from(CudaEvent::elapsed_ms(start, end).unwrap()) / LAUNCHES as f64;
        assert!(ms.is_finite() && ms > 0.0);
        ms
    }
}
fn describe(mut samples: [f64; TRIALS]) -> (f64, f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let median = (samples[TRIALS / 2 - 1] + samples[TRIALS / 2]) * 0.5;
    let mean = samples.iter().sum::<f64>() / TRIALS as f64;
    let p95 = samples[(95 * TRIALS).div_ceil(100) - 1];
    let sd = (samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (TRIALS - 1) as f64).sqrt();
    (median, mean, p95, sd)
}

#[test]
#[ignore = "explicit real SM80+ device and cuBLAS comparison"]
fn actual_wide_n_rotated_quartets_bf16_nt() {
    let gpu = CudaBackend::new(0, Some(256 * 1024 * 1024)).expect("CUDA device 0");
    assert!(
        gpu.has_native_mma_gemm() && gpu.has_cublas(),
        "requires native MMA and cuBLAS"
    );
    let narrow = gpu.load_experimental_ldmatrix_gemm().expect("LDMATRIX JIT");
    let wide = gpu.load_experimental_wide_n_gemm().expect("wide-N JIT");
    let candidates = [&narrow, &wide];
    let cb = gpu.cublas().unwrap();
    println!(
        "device={:?},cublas_version={},cublas_lib={},clock=CUDA_events,alpha=1,beta=0,warmup_quartets=4,trials={TRIALS},launches_per_sample={LAUNCHES}",
        gpu.device(),
        cb.version(),
        cb.library_path()
    );
    println!(
        "raw_columns=record,case,m,n,k,trial,order,legacy_ms_per_launch,ldmatrix_ms_per_launch,wide_n_ms_per_launch,vendor_ms_per_launch"
    );
    let start = CudaEvent::new(gpu.context().clone(), true).unwrap();
    let end = CudaEvent::new(gpu.context().clone(), true).unwrap();
    for (name, shape) in [
        ("training_ffn", [1024, 1856, 768]),
        ("prefill_ffn", [128, 1856, 768]),
        ("large_hidden_projection", [128, 4096, 4096]),
        ("small_projection", [32, 256, 256]),
        ("decode_dense", [1, 1856, 768]),
        ("batched_decode_dense", [8, 1856, 768]),
    ] {
        let case = Case::new(&gpu, shape);
        for order in ORDERS {
            for path in order {
                case.launch(&gpu, candidates, path);
            }
        }
        case.parity(&gpu);
        let [m, n, k] = shape;
        let mut samples = [[0.0; TRIALS]; 4];
        for i in 0..TRIALS {
            let order = ORDERS[i % ORDERS.len()];
            for path in order {
                samples[path][i] = case.sample(&gpu, candidates, path, &start, &end);
            }
            println!(
                "raw,{name},{m},{n},{k},{i},{}{}{}{},{:.9},{:.9},{:.9},{:.9}",
                order[0],
                order[1],
                order[2],
                order[3],
                samples[0][i],
                samples[1][i],
                samples[2][i],
                samples[3][i]
            );
        }
        case.parity(&gpu);
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        for (path, cohort) in PATHS.into_iter().zip(samples) {
            let (median, mean, p95, sd) = describe(cohort);
            println!(
                "summary,{name},{path},median_ms={median:.9},mean_ms={mean:.9},p95_ms={p95:.9},sample_sd_ms={sd:.9},median_tflops={:.6}",
                flops / (median * 1.0e9)
            );
        }
    }
}
