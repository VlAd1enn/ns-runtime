//! Runtime CPU ISA feature and hardware topology detection.

use nc_core::{CpuFeatures, DType, Device, DeviceCapabilities};

/// Detects CPU SIMD features dynamically at runtime using CPUID / target introspection.
#[must_use]
pub fn detect_cpu_features() -> CpuFeatures {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        CpuFeatures {
            sse42: std::arch::is_x86_feature_detected!("sse4.2"),
            avx: std::arch::is_x86_feature_detected!("avx"),
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            f16c: std::arch::is_x86_feature_detected!("f16c"),
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
            avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            neon: false,
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        CpuFeatures {
            neon: true,
            ..CpuFeatures::default()
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        CpuFeatures::default()
    }
}

/// Queries host RAM `(total_bytes, available_bytes)`.
#[must_use]
fn detect_host_memory() -> (u64, u64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `status` is properly initialized with `dw_length = size_of::<MemoryStatusEx>()`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 {
            return (status.ull_total_phys, status.ull_avail_phys);
        }
        (0, 0)
    }

    #[cfg(target_os = "linux")]
    {
        let mut total = 0u64;
        let mut avail = 0u64;
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        total = kb * 1024;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:")
                    && let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                {
                    avail = kb * 1024;
                }
            }
        }
        (total, avail)
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        (0, 0)
    }
}

/// Detects CPU brand string via CPUID (x86-64) or platform fallback.
#[must_use]
fn detect_cpu_brand() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        // SAFETY: CPUID is available on every x86-64 processor. Older Rust
        // versions declare this intrinsic unsafe; newer versions do not.
        #[allow(unused_unsafe)]
        let max_ext = unsafe { __cpuid(0x8000_0000) }.eax;
        if max_ext >= 0x8000_0004 {
            let mut bytes = [0u8; 48];
            for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
                .iter()
                .enumerate()
            {
                // SAFETY: the maximum extended leaf was checked above.
                #[allow(unused_unsafe)]
                let res = unsafe { __cpuid(*leaf) };
                let base = i * 16;
                bytes[base..base + 4].copy_from_slice(&res.eax.to_le_bytes());
                bytes[base + 4..base + 8].copy_from_slice(&res.ebx.to_le_bytes());
                bytes[base + 8..base + 12].copy_from_slice(&res.ecx.to_le_bytes());
                bytes[base + 12..base + 16].copy_from_slice(&res.edx.to_le_bytes());
            }
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            let name = String::from_utf8_lossy(&bytes[..end]).trim().to_string();
            if !name.is_empty() {
                return name;
            }
        }
    }
    format!("{} CPU", std::env::consts::ARCH)
}

/// Returns default recommended thread count for memory-bandwidth-bound LLM inference
/// (typically physical core count, avoiding hyperthread thrashing on GEMV).
#[must_use]
pub fn recommended_thread_count() -> usize {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    if logical >= 4 {
        (logical / 2).max(2)
    } else {
        logical.max(1)
    }
}

/// Collects full CPU device capabilities descriptor.
#[must_use]
pub fn detect_cpu_capabilities() -> DeviceCapabilities {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let physical = if logical >= 4 { logical / 2 } else { logical };
    let (total_mem, avail_mem) = detect_host_memory();
    let features = detect_cpu_features();

    DeviceCapabilities {
        device: Device::Cpu,
        name: detect_cpu_brand(),
        physical_cores: physical,
        logical_cores: logical,
        total_memory_bytes: total_mem,
        available_memory_bytes: avail_mem,
        cpu_features: features,
        supported_dtypes: vec![
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_detection_returns_sane_values() {
        let caps = detect_cpu_capabilities();
        assert_eq!(caps.device, Device::Cpu);
        assert!(caps.logical_cores >= 1);
        assert!(!caps.name.is_empty());
    }
}
