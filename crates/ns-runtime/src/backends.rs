//! Discoverable host backend policies and actual portable primitive creation.
//!
//! The portable interface exposes concrete CPU primitives through the existing
//! Backend trait. CUDA, when built, uses the separate model execution planner;
//! its device/driver/model-memory compatibility is not inferred from compilation.
//! Wgpu is not implemented. On non-x86 CPUs the current kernels are scalar.

use ns_core::{Backend, BackendKind, DeviceCapabilities, DeviceError, RuntimeError};
use ns_cpu::{CpuBackend, CpuKernelLevel, detect_cpu_capabilities};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendAvailability {
    /// Portable CPU execution can be constructed on this host.
    CpuAvailable,
    /// CPU SIMD was requested, but the compiled/detected kernels select scalar.
    CpuScalarFallback,
    /// Auto has an available CPU fallback and an optional accelerator path.
    AutoWithCpuFallback,
    /// Accelerator support is compiled; hardware and model admission unchecked.
    CompiledUnchecked,
    /// Backend is not implemented or compiled into this build.
    Unavailable,
}

const CUDA_BUILD: (BackendAvailability, &str) = if cfg!(feature = "cuda") {
    (
        BackendAvailability::CompiledUnchecked,
        "CUDA compiled; compatible driver, device and model memory budget not yet checked",
    )
} else {
    (
        BackendAvailability::Unavailable,
        "CUDA is not enabled in this CPU-only build (rebuild with --features cuda)",
    )
};

/// Check a model request before opening its weights or initializing a driver.
/// A successful result means only that the build and request are compatible.
/// Auto may later fall back to CPU; an explicit CUDA request may not.
pub fn validate_model_request(
    policy: BackendKind,
    gpu_layers: Option<usize>,
) -> Result<(), RuntimeError> {
    match policy {
        BackendKind::Wgpu => {
            Err(DeviceError::Unavailable("wgpu compute is not implemented".into()).into())
        }
        BackendKind::Cuda if gpu_layers == Some(0) => Err(RuntimeError::InvalidConfig(
            "explicit CUDA requires at least one GPU layer; use CPU or Auto for zero layers".into(),
        )),
        BackendKind::Cuda if CUDA_BUILD.0 == BackendAvailability::Unavailable => {
            Err(DeviceError::Unavailable(CUDA_BUILD.1.into()).into())
        }
        BackendKind::Auto | BackendKind::CpuScalar | BackendKind::CpuSimd | BackendKind::Cuda => {
            Ok(())
        }
    }
}

/// Check the actual planner result, not just the requested layer count. This
/// runs before model weights are uploaded; estimates do not guarantee a
/// successful allocation, so the allocator still enforces the real limit.
#[cfg(feature = "cuda")]
pub(crate) fn validate_cuda_placement(
    policy: BackendKind,
    plan: &ns_cuda::CudaExecutionPlan,
) -> Result<(), RuntimeError> {
    if plan.gpu_layers == 0 && policy == BackendKind::Cuda {
        return Err(DeviceError::Unavailable(format!(
            "explicit CUDA cannot execute on CPU: {}",
            plan.reason
        ))
        .into());
    }
    if plan.gpu_layers > 0 && plan.estimated_vram_bytes > plan.effective_vram_budget_bytes {
        return Err(RuntimeError::InvalidConfig(format!(
            "CUDA placement for {} layers estimates {} bytes, exceeding effective VRAM budget {} bytes",
            plan.gpu_layers, plan.estimated_vram_bytes, plan.effective_vram_budget_bytes
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendDescriptor {
    pub policy: BackendKind,
    pub availability: BackendAvailability,
    /// CPU tier for this policy, or the CPU fallback for Auto.
    pub cpu_kernel: Option<CpuKernelLevel>,
    pub detail: &'static str,
}

#[derive(Debug, Clone)]
pub struct BackendCatalog {
    pub host_cpu: DeviceCapabilities,
    descriptors: [BackendDescriptor; 5],
}

impl BackendCatalog {
    /// No driver probing, backend initialization, worker pools, or model loads
    /// occur during discovery. CPU capabilities are a host observation.
    #[must_use]
    pub fn discover() -> Self {
        let host_cpu = detect_cpu_capabilities();
        let best_cpu = CpuKernelLevel::for_features(BackendKind::Auto, host_cpu.cpu_features);
        let simd = if best_cpu == CpuKernelLevel::Scalar {
            BackendAvailability::CpuScalarFallback
        } else {
            BackendAvailability::CpuAvailable
        };
        let descriptors = [
            BackendDescriptor {
                policy: BackendKind::Auto,
                availability: BackendAvailability::AutoWithCpuFallback,
                cpu_kernel: Some(best_cpu),
                detail: "model runtime may separately select compiled CUDA; CPU fallback shown",
            },
            BackendDescriptor {
                policy: BackendKind::CpuScalar,
                availability: BackendAvailability::CpuAvailable,
                cpu_kernel: Some(CpuKernelLevel::Scalar),
                detail: "portable scalar CPU primitives",
            },
            BackendDescriptor {
                policy: BackendKind::CpuSimd,
                availability: simd,
                cpu_kernel: Some(best_cpu),
                detail: "actual compiled CPU kernel tier; scalar fallback when SIMD unsupported",
            },
            BackendDescriptor {
                policy: BackendKind::Cuda,
                availability: CUDA_BUILD.0,
                cpu_kernel: None,
                detail: CUDA_BUILD.1,
            },
            BackendDescriptor {
                policy: BackendKind::Wgpu,
                availability: BackendAvailability::Unavailable,
                cpu_kernel: None,
                detail: "wgpu compute backend is not implemented",
            },
        ];
        Self {
            host_cpu,
            descriptors,
        }
    }

    #[must_use]
    pub const fn all(&self) -> &[BackendDescriptor; 5] {
        &self.descriptors
    }

    #[must_use]
    pub fn get(&self, policy: BackendKind) -> &BackendDescriptor {
        self.descriptors
            .iter()
            .find(|desc| desc.policy == policy)
            .expect("all BackendKind variants are catalogued")
    }

    /// Create a real portable primitive implementation with an explicit CPU
    /// policy. Auto here means Auto CPU only, not a loaded model's CUDA policy.
    /// Unsupported accelerator policies are rejected, never hidden by fallback.
    pub fn open_portable(
        &self,
        policy: BackendKind,
        threads: Option<usize>,
    ) -> Result<Box<dyn Backend>, RuntimeError> {
        Ok(Box::new(CpuBackend::new_checked(policy, threads)?))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod placement_tests {
    use super::*;
    use ns_core::{DType, ModelConfig};
    use ns_cuda::CudaExecutionPlan;

    // Execute the production analytical planner without opening a device;
    // activation uses its returned plan only after these checks succeed.
    fn plan(policy: BackendKind, layers: Option<usize>, budget: u64) -> CudaExecutionPlan {
        CudaExecutionPlan::plan_v2(
            policy,
            &ModelConfig::default(),
            DType::F32,
            DType::F32,
            DType::F32,
            128,
            2 << 30,
            layers,
            Some(budget),
        )
    }

    #[test]
    fn explicit_cuda_refuses_zero_admitted_layers_but_auto_can_run_on_cpu() {
        let forced = plan(BackendKind::Cuda, None, 1);
        assert_eq!(forced.gpu_layers, 0);
        assert!(matches!(
            validate_cuda_placement(BackendKind::Cuda, &forced),
            Err(RuntimeError::Device(DeviceError::Unavailable(_)))
        ));
        let auto = plan(BackendKind::Auto, None, 1);
        assert_eq!(auto.gpu_layers, 0);
        assert!(validate_cuda_placement(BackendKind::Auto, &auto).is_ok());
    }

    #[test]
    fn forced_layers_must_fit_the_effective_budget_before_upload() {
        for policy in [BackendKind::Cuda, BackendKind::Auto] {
            let over = plan(policy, Some(1), 1);
            assert_eq!(over.gpu_layers, 1);
            assert!(over.estimated_vram_bytes > over.effective_vram_budget_bytes);
            assert!(matches!(
                validate_cuda_placement(policy, &over),
                Err(RuntimeError::InvalidConfig(_))
            ));

            let fits_exactly = plan(policy, Some(1), over.estimated_vram_bytes);
            assert_eq!(
                fits_exactly.estimated_vram_bytes,
                fits_exactly.effective_vram_budget_bytes
            );
            assert!(validate_cuda_placement(policy, &fits_exactly).is_ok());
        }
    }
}
