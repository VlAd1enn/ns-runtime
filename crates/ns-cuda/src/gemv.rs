//! Host admission and dispatch geometry for native decode GEMV kernels.
use ns_core::{DType, DeviceError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GemvPlan {
    pub rows: u32,
    pub cols: u32,
    pub half_width: u32,
}

pub(crate) const fn is_supported(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32
            | DType::F16
            | DType::BF16
            | DType::Q8_0
            | DType::Q6_0
            | DType::Q5_0
            | DType::Q4_0
            | DType::Q3_0
            | DType::Q2_0
            | DType::GgufQ8_0
            | DType::GgufQ4_0
            | DType::GgufQ5_0
            | DType::GgufQ4K
            | DType::GgufQ6K
    )
}

/// Eight-wide aligned kernels remain the preferred mixed-precision path.
/// Two-wide is admitted only on long even rows not divisible by eight.
/// Shorter rows retain scalar-warp utilization: device A/B on RTX 3070
/// Laptop showed no clear improvement at width 1538. Threshold 2048 is a
/// conservative heuristic, not a universal crossover measurement.
pub(crate) const fn half_width(cols: u32) -> u32 {
    if cols.is_multiple_of(8) {
        8
    } else if cols >= 2048 && cols.is_multiple_of(2) {
        2
    } else {
        1
    }
}

pub(crate) fn plan(
    dtype: DType,
    rows: usize,
    cols: usize,
    out_bytes: usize,
    weight_bytes: usize,
    x_bytes: usize,
) -> Result<GemvPlan, DeviceError> {
    let bad = |msg: &str| DeviceError::BackendFailure(format!("invalid GPU GEMV: {msg}"));
    if !is_supported(dtype) {
        return Err(bad("unsupported weight dtype"));
    }
    let r32 = u32::try_from(rows).map_err(|_| bad("row count exceeds PTX u32"))?;
    let c32 = u32::try_from(cols).map_err(|_| bad("column count exceeds PTX u32"))?;
    // Dense kernels increment a u32 column index by at most 256. Guard the
    // final increment so the loop cannot wrap even for huge synthetic input.
    if c32 > u32::MAX - 256 {
        return Err(bad("column count would overflow PTX loop index"));
    }
    let block = dtype.block_size();
    if !cols.is_multiple_of(block) {
        return Err(bad("quantized rows must contain whole storage blocks"));
    }
    let row_bytes = (cols / block)
        .checked_mul(dtype.block_bytes())
        .ok_or_else(|| bad("weight row size overflow"))?;
    // The block-quantized kernels compute row stride via mul.lo.u32;
    // dense kernels already widen their element offsets to u64.
    if dtype.is_quantized() && u32::try_from(row_bytes).is_err() {
        return Err(bad("packed row stride exceeds PTX u32"));
    }
    let plan = GemvPlan {
        rows: r32,
        cols: c32,
        half_width: half_width(c32),
    };
    if rows == 0 {
        return Ok(plan);
    }
    let need_w = row_bytes
        .checked_mul(rows)
        .ok_or_else(|| bad("matrix storage size overflow"))?;
    let need_out = rows
        .checked_mul(4)
        .ok_or_else(|| bad("output size overflow"))?;
    let need_x = cols
        .checked_mul(4)
        .ok_or_else(|| bad("activation size overflow"))?;
    if out_bytes < need_out || weight_bytes < need_w || x_bytes < need_x {
        return Err(bad("device buffer too short for matrix/vector geometry"));
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ragged_even_half_dispatch_and_existing_paths() {
        for (cols, expected) in [
            (0, 8),
            (32, 8),
            (34, 1),
            (63, 1),
            (64, 8),
            (65, 1),
            (66, 1),
            (126, 1),
            (128, 8),
            (130, 1),
            (1538, 1),
            (2048, 8),
            (2049, 1),
            (2050, 2),
            (3074, 2),
        ] {
            let p = plan(DType::F16, 7, cols, 28, 7 * cols * 2, cols * 4).unwrap();
            assert_eq!(p.half_width, expected, "cols={cols}");
        }
    }
    #[test]
    fn rejects_dangerous_quantized_partial_rows_short_buffers_and_overflow() {
        for dtype in [
            DType::Q8_0,
            DType::Q4_0,
            DType::GgufQ8_0,
            DType::GgufQ4K,
            DType::GgufQ6K,
        ] {
            let cols = dtype.block_size() * 2;
            let bytes = 3 * 2 * dtype.block_bytes();
            assert!(plan(dtype, 3, cols, 12, bytes, cols * 4).is_ok());
            assert!(plan(dtype, 3, cols - 1, 12, usize::MAX, usize::MAX).is_err());
            assert!(plan(dtype, 3, cols, 12, bytes - 1, cols * 4).is_err());
        }
        assert!(plan(DType::F16, 3, 66, 11, 396, 264).is_err());
        assert!(plan(DType::F16, 3, 66, 12, 395, 264).is_err());
        assert!(plan(DType::BF16, 3, 66, 12, 396, 263).is_err());
        assert!(plan(DType::I32, 1, 1, 4, 4, 4).is_err());
        assert!(
            plan(
                DType::F16,
                1,
                u32::MAX as usize,
                usize::MAX,
                usize::MAX,
                usize::MAX
            )
            .is_err()
        );
        #[cfg(target_pointer_width = "64")]
        {
            assert!(
                plan(
                    DType::F16,
                    u32::MAX as usize + 1,
                    1,
                    usize::MAX,
                    usize::MAX,
                    usize::MAX
                )
                .is_err()
            );
            let cols = (u32::MAX as usize - 256) / 32 * 32;
            assert!(plan(DType::Q8_0, 1, cols, usize::MAX, usize::MAX, usize::MAX).is_err());
        }
        assert!(plan(DType::F16, 0, 66, 0, 0, 0).is_ok());
        assert!(plan(DType::F16, 3, 0, 12, 0, 0).is_ok());
    }
}
