//! Compute device identifiers and hardware capability descriptors.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::dtype::DType;

/// Target execution device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Host CPU execution.
    #[default]
    Cpu,
    /// NVIDIA CUDA GPU by ordinal index.
    Cuda(usize),
    /// Cross-platform WebGPU / Vulkan / DX12 / Metal device by adapter index.
    Wgpu(usize),
}

impl Device {
    /// Returns true if this device is host CPU.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Returns true if this device is a GPU accelerator.
    #[must_use]
    pub const fn is_gpu(self) -> bool {
        !self.is_cpu()
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(id) => write!(f, "cuda:{id}"),
            Self::Wgpu(id) => write!(f, "wgpu:{id}"),
        }
    }
}

/// Detected CPU ISA / SIMD instruction set features.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    pub sse42: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vnni: bool,
    pub neon: bool,
}

impl CpuFeatures {
    /// Returns a concise list of active SIMD feature tags.
    #[must_use]
    pub fn active_tags(&self) -> Vec<&'static str> {
        let mut tags = Vec::new();
        if self.sse42 {
            tags.push("sse4.2");
        }
        if self.avx {
            tags.push("avx");
        }
        if self.avx2 {
            tags.push("avx2");
        }
        if self.fma {
            tags.push("fma");
        }
        if self.f16c {
            tags.push("f16c");
        }
        if self.avx512f {
            tags.push("avx512f");
        }
        if self.avx512bw {
            tags.push("avx512bw");
        }
        if self.avx512vnni {
            tags.push("avx512vnni");
        }
        if self.neon {
            tags.push("neon");
        }
        tags
    }
}

/// Hardware and precision capabilities reported by a backend device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub device: Device,
    pub name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub cpu_features: CpuFeatures,
    pub supported_dtypes: Vec<DType>,
}
