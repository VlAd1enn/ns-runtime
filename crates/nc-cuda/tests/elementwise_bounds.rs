//! Device-backed regression for safe CUDA elementwise prefix operations.
//! Opt in with `cargo test -p nc-cuda --locked --test elementwise_bounds -- --ignored --nocapture`.

use nc_core::DeviceError;
use nc_cuda::{CudaBackend, CudaBuffer};

#[derive(Clone, Copy, Debug)]
enum Op {
    Add,
    AddInplace,
    Mul,
    Scale,
    Copy,
    Silu,
}

impl Op {
    fn launch(
        self,
        gpu: &CudaBackend,
        dst: &mut CudaBuffer,
        a: &CudaBuffer,
        b: &CudaBuffer,
        n: usize,
    ) -> Result<(), DeviceError> {
        match self {
            Self::Add => gpu.add_f32(dst, a, b, n),
            Self::AddInplace => gpu.add_inplace_f32(dst, a, n),
            Self::Mul => gpu.mul_f32(dst, a, b, n),
            Self::Scale => gpu.scale_f32(dst, a, -2.0, n),
            Self::Copy => gpu.copy_f32(dst, a, n),
            Self::Silu => gpu.silu_mul_inplace_f32(dst, a, n),
        }
    }

    fn reference(self, original: f32, a: f32, b: f32) -> f32 {
        match self {
            Self::Add => a + b,
            Self::AddInplace => original + a,
            Self::Mul => a * b,
            Self::Scale => -2.0 * a,
            Self::Copy => a,
            Self::Silu => (original / (1.0 + (-original).exp())) * a,
        }
    }
}

#[test]
#[ignore = "requires a CUDA device; cannot pass by silently skipping hardware"]
fn rejects_invalid_operands_and_preserves_partial_block_guards() {
    let gpu = CudaBackend::new(0, None).expect("a working CUDA device is required");
    let alloc = gpu.allocator();
    const N: usize = 257;
    let a: Vec<_> = (0..N).map(|i| (i % 23) as f32 * 0.125 - 1.0).collect();
    let b: Vec<_> = (0..N).map(|i| (i % 13) as f32 * 0.25 - 1.0).collect();
    let original: Vec<_> = (0..N + 3).map(|i| (i % 19) as f32 / 8.0 - 1.0).collect();
    let da = alloc.upload_f32(&a).unwrap();
    let db = alloc.upload_f32(&b).unwrap();
    let mut short = alloc.alloc_zeroed(N * 4 - 1).unwrap();
    let mut empty = alloc.alloc(0).unwrap();
    let empty_input = alloc.alloc(0).unwrap();

    for op in [
        Op::Add,
        Op::AddInplace,
        Op::Mul,
        Op::Scale,
        Op::Copy,
        Op::Silu,
    ] {
        let mut dst = alloc.upload_f32(&original).unwrap();
        let capacity_error = |result| {
            assert!(
                matches!(result, Err(DeviceError::BackendFailure(ref msg)) if msg.contains("capacity")),
                "{op:?} did not reject a partial-f32 operand before dispatch: {result:?}"
            )
        };
        capacity_error(op.launch(&gpu, &mut short, &da, &db, N));
        capacity_error(op.launch(&gpu, &mut dst, &short, &db, N));
        if matches!(op, Op::Add | Op::Mul) {
            capacity_error(op.launch(&gpu, &mut dst, &da, &short, N));
        }
        if let Some(too_wide) = (u32::MAX as usize).checked_add(1) {
            let result = op.launch(&gpu, &mut dst, &da, &db, too_wide);
            assert!(matches!(result, Err(DeviceError::BackendFailure(msg)) if msg.contains("u32")));
        }
        op.launch(&gpu, &mut empty, &empty_input, &empty_input, 0)
            .unwrap();
        op.launch(&gpu, &mut dst, &da, &db, 0).unwrap();
        gpu.synchronize().unwrap();
        let mut result = vec![0.0; original.len()];
        dst.copy_to_host_f32(&mut result).unwrap();
        assert_eq!(
            result, original,
            "{op:?} changed a rejected or empty destination"
        );

        op.launch(&gpu, &mut dst, &da, &db, N).unwrap();
        gpu.synchronize().unwrap();
        dst.copy_to_host_f32(&mut result).unwrap();
        // exp2.approx in CUDA SiLU: absolute tolerance 2e-6 for these bounded inputs.
        // All other inputs and operations use exactly representable binary fractions.
        let tolerance = if matches!(op, Op::Silu) { 2e-6 } else { 0.0 };
        for i in 0..N {
            let expected = op.reference(original[i], a[i], b[i]);
            assert!(
                (result[i] - expected).abs() <= tolerance,
                "{op:?} at {i}: {} vs {expected}",
                result[i]
            );
        }
        assert_eq!(&result[N..], &original[N..], "{op:?} overwrote suffix");
    }
    println!(
        "six elementwise device kernels: empty and guarded prefixes, width/capacity refusal, scalar parity"
    );
}
