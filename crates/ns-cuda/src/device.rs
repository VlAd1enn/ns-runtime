//! CUDA GPU device discovery, capability inspection, and live VRAM diagnostics.

use std::ffi::{c_char, c_int};

use ns_core::DeviceError;

use crate::driver::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_WARP_SIZE, CuDevice, CudaDriver,
    check_cu,
};

/// Discovered NVIDIA CUDA device metadata and hardware capabilities.
#[derive(Debug, Clone)]
pub struct CudaDevice {
    pub ordinal: usize,
    pub raw_handle: CuDevice,
    pub name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_shared_mem_per_block: usize,
    pub total_vram_bytes: u64,
    pub driver_version: i32,
}

impl CudaDevice {
    /// Queries device `ordinal` via CUDA Driver API without allocating VRAM.
    pub fn new(ordinal: usize) -> Result<Self, DeviceError> {
        let drv = CudaDriver::load()?;
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid stack pointer.
        check_cu(
            unsafe { (drv.cuDeviceGetCount)(&mut count) },
            "cuDeviceGetCount",
        )?;
        if ordinal >= count.max(0) as usize {
            return Err(DeviceError::Unavailable(format!(
                "CUDA device ordinal {ordinal} out of range (detected {count} device(s))"
            )));
        }

        let mut dev: CuDevice = 0;
        // SAFETY: `ordinal` was checked `< count`.
        check_cu(
            unsafe { (drv.cuDeviceGet)(&mut dev, ordinal as c_int) },
            "cuDeviceGet",
        )?;

        let mut drv_ver: c_int = 0;
        // SAFETY: `drv_ver` is a valid stack pointer.
        check_cu(
            unsafe { (drv.cuDriverGetVersion)(&mut drv_ver) },
            "cuDriverGetVersion",
        )?;

        let mut name_buf = [0u8; 256];
        // SAFETY: `name_buf` is 256 writable bytes.
        check_cu(
            unsafe { (drv.cuDeviceGetName)(name_buf.as_mut_ptr().cast::<c_char>(), 256, dev) },
            "cuDeviceGetName",
        )?;
        let name = CudaDriver::c_buf_to_string(&name_buf);

        let mut total_mem: usize = 0;
        // SAFETY: `total_mem` is a valid stack pointer.
        check_cu(
            unsafe { (drv.cuDeviceTotalMem_v2)(&mut total_mem, dev) },
            "cuDeviceTotalMem_v2",
        )?;

        let get_attr = |attr: c_int| -> Result<i32, DeviceError> {
            let mut val: c_int = 0;
            // SAFETY: `val` is a valid stack pointer and `dev` is a valid CUdevice.
            check_cu(
                unsafe { (drv.cuDeviceGetAttribute)(&mut val, attr, dev) },
                "cuDeviceGetAttribute",
            )?;
            Ok(val)
        };

        Ok(Self {
            ordinal,
            raw_handle: dev,
            name,
            compute_major: get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            compute_minor: get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            multiprocessor_count: get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            warp_size: get_attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
            max_threads_per_block: get_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            max_shared_mem_per_block: get_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?
                .max(0) as usize,
            total_vram_bytes: total_mem as u64,
            driver_version: drv_ver,
        })
    }

    /// Returns formatted CUDA driver version (e.g. `"13.4"`).
    #[must_use]
    pub fn driver_version_string(&self) -> String {
        format!(
            "{}.{}",
            self.driver_version / 1000,
            (self.driver_version % 1000) / 10
        )
    }

    /// Returns formatted SM compute capability (e.g. `"sm_86"`).
    #[must_use]
    pub fn sm_target(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }
}

/// Discovers all NVIDIA CUDA devices visible to the host CUDA Driver.
pub fn discover_cuda_devices() -> Result<Vec<CudaDevice>, DeviceError> {
    let drv = CudaDriver::load()?;
    let mut count: c_int = 0;
    // SAFETY: `count` is a valid stack pointer.
    check_cu(
        unsafe { (drv.cuDeviceGetCount)(&mut count) },
        "cuDeviceGetCount",
    )?;
    let n = count.max(0) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(CudaDevice::new(i)?);
    }
    Ok(out)
}
