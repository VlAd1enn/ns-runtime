//! Mixed-precision ragged decode GEMV device parity and opt-in event A/B.
use std::ffi::c_void;

use nc_core::DType;
use nc_cuda::{
    CudaBackend, CudaBuffer, CudaEvent, CudaKernel, CudaModule, LaunchConfig,
    discover_cuda_devices, ptx_kernels::NC_CUDA_PTX_MODULE,
};
use nc_quant::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

fn data(rows: usize, cols: usize, dtype: DType) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let source =
        (0..rows * cols).map(|i| (((i * 13 + i / cols.max(1) * 17) % 127) as f32 - 63.0) / 128.0);
    let mut weights = Vec::with_capacity(rows * cols * 2);
    let mut exact = Vec::with_capacity(rows * cols);
    for v in source {
        let (bits, reconstructed) = match dtype {
            DType::F16 => {
                let b = f32_to_f16_bits(v);
                (b, f16_bits_to_f32(b))
            }
            DType::BF16 => {
                let b = f32_to_bf16_bits(v);
                (b, bf16_bits_to_f32(b))
            }
            _ => panic!("test requires mixed precision"),
        };
        weights.extend_from_slice(&bits.to_le_bytes());
        exact.push(reconstructed);
    }
    let activations = (0..cols)
        .map(|i| (((i * 11) % 97) as f32 - 48.0) / 128.0)
        .collect();
    (weights, exact, activations)
}

fn upload(gpu: &CudaBackend, bytes: &[u8]) -> CudaBuffer {
    let mut b = gpu.allocator().alloc(bytes.len()).unwrap();
    b.copy_from_host_bytes(bytes).unwrap();
    b
}
fn upload_f32(gpu: &CudaBackend, values: &[f32]) -> CudaBuffer {
    let mut b = gpu.allocator().alloc(values.len() * 4).unwrap();
    b.copy_from_host_f32(values).unwrap();
    b
}
fn download(gpu: &CudaBackend, b: &CudaBuffer) -> Vec<f32> {
    gpu.synchronize().unwrap();
    let mut values = vec![0.0; b.f32_len()];
    b.copy_to_host_f32(&mut values).unwrap();
    values
}
fn max_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}
fn available_gpu() -> Option<CudaBackend> {
    if discover_cuda_devices().unwrap_or_default().is_empty() {
        eprintln!("SKIPPING: no CUDA device available");
        return None;
    }
    Some(CudaBackend::new(0, None).expect("CUDA device found but backend initialization failed"))
}

#[test]
fn ragged_f16_bf16_gemv_matches_rounded_cpu_reference_and_preserves_tail() {
    let Some(gpu) = available_gpu() else {
        return;
    };
    let sentinel = 12345.0;
    let mut worst = 0.0f32;
    // Include old short/odd/aligned paths and new packed-even path at a
    // partial warp and longer width. Rows exercise partial final CTA.
    for dtype in [DType::F16, DType::BF16] {
        for (rows, cols) in [
            (1, 34),
            (3, 63),
            (5, 64),
            (7, 65),
            (9, 66),
            (7, 126),
            (13, 128),
            (17, 130),
            (23, 258),
            (7, 1538),
            (7, 2050),
            (7, 3074),
        ] {
            let (weights, exact, x) = data(rows, cols, dtype);
            let d_w = upload(&gpu, &weights);
            let d_x = upload_f32(&gpu, &x);
            let mut out = upload_f32(&gpu, &vec![sentinel; rows + 3]);
            gpu.gemv_weight(&mut out, &d_w, dtype, &d_x, rows, cols)
                .unwrap();
            let got = download(&gpu, &out);
            let expected: Vec<f32> = exact
                .chunks_exact(cols)
                .map(|row| {
                    row.iter()
                        .zip(&x)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>() as f32
                })
                .collect();
            let error = max_error(&got[..rows], &expected);
            worst = worst.max(error);
            assert!(error < 2e-4, "{dtype} {rows}x{cols} err={error}");
            assert_eq!(got[rows..], [sentinel; 3]);
        }
    }

    // Reject malformed sizes before launching anything, including an otherwise
    // divisible total element count with an invalid per-row quant block.
    let mut out = upload_f32(&gpu, &[sentinel; 4]);
    let too_short = upload(&gpu, &[0; 2]);
    let x = upload_f32(&gpu, &[1.0; 66]);
    assert!(
        gpu.gemv_weight(&mut out, &too_short, DType::F16, &x, 3, 66)
            .is_err()
    );
    let weight = upload(&gpu, &vec![0; 4 * 66 * 2]);
    assert!(
        gpu.gemv_weight(&mut out, &weight, DType::F16, &x, 5, 66)
            .is_err()
    );
    let short_x = upload_f32(&gpu, &[1.0; 65]);
    assert!(
        gpu.gemv_weight(&mut out, &weight, DType::BF16, &short_x, 3, 66)
            .is_err()
    );
    assert!(
        gpu.gemv_weight(&mut out, &weight, DType::Q8_0, &x, 2, 16)
            .is_err()
    );
    assert_eq!(download(&gpu, &out), [sentinel; 4]);

    let empty = gpu.allocator().alloc(0).unwrap();
    gpu.gemv_weight(&mut out, &empty, DType::F16, &empty, 0, 66)
        .unwrap();
    assert_eq!(download(&gpu, &out), [sentinel; 4]);
    gpu.gemv_weight(&mut out, &empty, DType::BF16, &empty, 3, 0)
        .unwrap();
    assert_eq!(download(&gpu, &out), [0.0, 0.0, 0.0, sentinel]);
    eprintln!("ragged mixed precision GEMV: 24 cases, max_abs_err={worst:.9}");
}

fn launch_baseline(
    gpu: &CudaBackend,
    kernel: &CudaKernel,
    out: &mut CudaBuffer,
    w: &CudaBuffer,
    x: &CudaBuffer,
    rows: usize,
    cols: usize,
) {
    let (mut po, mut pw, mut px) = (out.device_ptr(), w.device_ptr(), x.device_ptr());
    let (mut rows, mut cols) = (rows as u32, cols as u32);
    let mut args: [*mut c_void; 5] = [
        (&raw mut po).cast(),
        (&raw mut pw).cast(),
        (&raw mut px).cast(),
        (&raw mut rows).cast(),
        (&raw mut cols).cast(),
    ];
    // SAFETY: this test allocates all buffers for the fixed positive shape and
    // keeps them alive through event synchronization; signature matches
    // unchanged original scalar nc_gemv_* PTX exactly.
    unsafe {
        kernel.launch(
            LaunchConfig::linear_1d(rows.div_ceil(4), 128),
            gpu.stream(),
            &mut args,
        )
    }
    .unwrap();
}

fn event_batch(gpu: &CudaBackend, repetitions: usize, mut launch: impl FnMut()) -> f32 {
    let start = CudaEvent::new(gpu.context().clone(), true).unwrap();
    let end = CudaEvent::new(gpu.context().clone(), true).unwrap();
    start.record(gpu.stream()).unwrap();
    for _ in 0..repetitions {
        launch();
    }
    end.record(gpu.stream()).unwrap();
    end.synchronize().unwrap();
    CudaEvent::elapsed_ms(&start, &end).unwrap() * 1000.0 / repetitions as f32
}

/// Actual original scalar PTX versus current dispatch, same context/buffers,
/// GPU event timing only. Explicit run required to avoid concurrent benchmarks.
#[test]
#[ignore = "exclusive CUDA event timing lane required"]
fn gemv_ragged_pair_ab_device_events() {
    let Some(gpu) = available_gpu() else {
        return;
    };
    let scalar_module = CudaModule::from_ptx(gpu.context().clone(), NC_CUDA_PTX_MODULE).unwrap();
    for (dtype, symbol) in [(DType::F16, "nc_gemv_f16"), (DType::BF16, "nc_gemv_bf16")] {
        let scalar = scalar_module.function(symbol).unwrap();
        for (rows, cols) in [(1536, 2050), (1024, 3074)] {
            let (weights, _, x) = data(rows, cols, dtype);
            let d_w = upload(&gpu, &weights);
            let d_x = upload_f32(&gpu, &x);
            let mut base = upload_f32(&gpu, &vec![0.0; rows]);
            let mut current = upload_f32(&gpu, &vec![0.0; rows]);
            for _ in 0..20 {
                launch_baseline(&gpu, &scalar, &mut base, &d_w, &d_x, rows, cols);
                gpu.gemv_weight(&mut current, &d_w, dtype, &d_x, rows, cols)
                    .unwrap();
            }
            let err = max_error(&download(&gpu, &base), &download(&gpu, &current));
            assert!(
                err < 2e-4,
                "A/B output mismatch {dtype} {rows}x{cols}: {err}"
            );
            let mut a = Vec::<f32>::new();
            let mut b = Vec::<f32>::new();
            for run in 0..6 {
                let mut baseline = || {
                    event_batch(&gpu, 100, || {
                        launch_baseline(&gpu, &scalar, &mut base, &d_w, &d_x, rows, cols)
                    })
                };
                let mut optimized = || {
                    event_batch(&gpu, 100, || {
                        gpu.gemv_weight(&mut current, &d_w, dtype, &d_x, rows, cols)
                            .unwrap()
                    })
                };
                if run % 2 == 0 {
                    a.push(baseline());
                    b.push(optimized());
                } else {
                    b.push(optimized());
                    a.push(baseline());
                }
            }
            a.sort_by(f32::total_cmp);
            b.sort_by(f32::total_cmp);
            let med_a = (a[2] + a[3]) * 0.5;
            let med_b = (b[2] + b[3]) * 0.5;
            eprintln!(
                "GEMV A/B dtype={dtype} rows={rows} cols={cols} repetitions=100 trials=6 scalar_us={a:?} pair_us={b:?} scalar_median_us={med_a:.4} pair_median_us={med_b:.4} ratio={:.4} max_abs_err={err:.9}",
                med_a / med_b
            );
        }
    }
}
