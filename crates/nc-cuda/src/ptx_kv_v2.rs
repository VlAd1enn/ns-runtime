//! NC Quant v2 Native GPU GEMV (`Q6_0`/`Q5_0`/`Q3_0`/`Q2_0`) & Compressed Warp-Parallel GPU KV-Cache (`v0.18.0`).
//!
//! 8 pure-Rust PTX 7.0 kernels:
//! 1. `nc_gemv_nc_q6_0`               — Native 6-bit (28B/32) warp-coalesced GEMV
//! 2. `nc_gemv_nc_q5_0`               — Native 5-bit (24B/32) warp-coalesced GEMV
//! 3. `nc_gemv_nc_q3_0`               — Native 3-bit (16B/32) warp-coalesced GEMV
//! 4. `nc_gemv_nc_q2_0`               — Native EXPERIMENTAL 2-bit asymmetric (12B/32) warp-coalesced GEMV
//! 5. `nc_kv_write_indirect_typed`    — CUDA-Graph-safe typed KV write (`F32`/`F16`/`BF16`/`Q8`/`Q4`)
//! 6. `nc_kv_write_batch_typed`       — Batched prefill typed KV write (`F32`/`F16`/`BF16`/`Q8`/`Q4`)
//! 7. `nc_gqa_decode_attn_warp_typed` - 8-warp Flash-Decoding online-softmax GQA attention (ALL 5 KV dtypes, CUDA Graph safe!)
//! 8. `nc_prefill_gqa_attn_typed`     - 8-warp Batched prefill causal GQA attention (ALL 5 KV dtypes!)

use nc_core::{DType, DeviceError};

/// Numeric KV-cache storage mode shared between Rust host and `ptx_kv_v2` kernels.
/// - `0` = `F32`  (`n_kv_heads * hd * 4` bytes/token)
/// - `1` = `F16`  (`n_kv_heads * hd * 2` bytes/token)
/// - `2` = `BF16` (`n_kv_heads * hd * 2` bytes/token)
/// - `3` = `Q8_0` (`n_kv_heads * (hd + 4)` bytes/token: per-head `f32 scale` + `hd × i8`)
/// - `4` = `Q4_0` (`n_kv_heads * (hd/2 + 4)` bytes/token: per-head `f32 scale` + `hd/2` packed u4)
#[must_use]
pub const fn kv_dtype_mode(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F32 => Some(0),
        DType::F16 => Some(1),
        DType::BF16 => Some(2),
        DType::Q8_0 => Some(3),
        DType::Q4_0 => Some(4),
        _ => None,
    }
}

/// Bytes occupied by ONE KV head at ONE token position (for K or V individually).
#[must_use]
pub const fn kv_head_bytes(dtype: DType, head_dim: usize) -> usize {
    match dtype {
        DType::F32 => head_dim * 4,
        DType::F16 | DType::BF16 => head_dim * 2,
        DType::Q8_0 => head_dim + 4,
        DType::Q4_0 => (head_dim / 2) + 4,
        _ => head_dim * 4,
    }
}

/// Bytes occupied by ONE token across all `n_kv_heads` (for K or V individually).
#[must_use]
pub const fn kv_token_stride_bytes(dtype: DType, n_kv_heads: usize, head_dim: usize) -> usize {
    n_kv_heads * kv_head_bytes(dtype, head_dim)
}

/// Checked host representation of the u32 fields in typed KV kernels.
/// Standalone KV writers support larger heads than the 256-lane attention kernels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TypedKvLayout {
    pub(crate) mode: u32,
    pub(crate) heads: u32,
    pub(crate) dim: u32,
    stride: usize,
}

impl TypedKvLayout {
    pub(crate) fn new(dtype: DType, heads: usize, dim: usize) -> Result<Self, DeviceError> {
        let mode = kv_dtype_mode(dtype).ok_or_else(|| {
            DeviceError::BackendFailure(format!("unsupported GPU KV-cache dtype {dtype}"))
        })?;
        // Grid.x is bounded by CUDA's 2^31 - 1 CTA limit.
        let heads = u32::try_from(heads)
            .ok()
            .filter(|&n| n > 0 && n <= i32::MAX as u32);
        // KV-writer lane counters increment by 128 even after their final element.
        let dim = u32::try_from(dim)
            .ok()
            .filter(|&d| d > 0 && d <= u32::MAX - 127);
        let (Some(heads), Some(dim)) = (heads, dim) else {
            return Err(DeviceError::BackendFailure(
                "invalid CUDA KV head count or dimension".into(),
            ));
        };
        let row = match dtype {
            DType::F32 => dim.checked_mul(4),
            DType::F16 | DType::BF16 => dim.checked_mul(2),
            // Both quantized encodings use naturally aligned f32 per-head scales.
            DType::Q8_0 if dim.is_multiple_of(4) => dim.checked_add(4),
            DType::Q4_0 if dim.is_multiple_of(8) => (dim / 2).checked_add(4),
            _ => None,
        };
        let stride = row.and_then(|r| r.checked_mul(heads)).ok_or_else(|| {
            DeviceError::BackendFailure(format!(
                "unaligned or overflowing CUDA KV row/stride for {heads} heads of dimension {dim}, dtype {dtype}"
            ))
        })?;
        Ok(Self {
            mode,
            heads,
            dim,
            stride: stride as usize,
        })
    }

    pub(crate) fn attention_heads(self, query_heads: usize) -> Result<u32, DeviceError> {
        let heads = u32::try_from(query_heads)
            .ok()
            .filter(|&n| n > 0 && n <= i32::MAX as u32);
        match heads {
            Some(n) if self.dim <= 256 && n.is_multiple_of(self.heads) => Ok(n),
            _ => Err(DeviceError::BackendFailure(format!(
                "CUDA typed GQA requires 1..=256 components and a positive query-head count divisible by KV heads (query={query_heads}, kv={}, dim={})",
                self.heads, self.dim
            ))),
        }
    }
}

// The final per-warp t += 8 must terminate instead of wrapping back to zero.
const MAX_ATTENTION_TOKENS: u32 = u32::MAX - 7;

/// Validates CUDA typed GQA session geometry before allocation and returns bytes
/// per layer for either K or V individually. The CPU cache has a separate layout.
pub fn checked_typed_kv_cache_bytes(
    dtype: DType,
    query_heads: usize,
    kv_heads: usize,
    dim: usize,
    tokens: usize,
) -> Result<usize, DeviceError> {
    let layout = TypedKvLayout::new(dtype, kv_heads, dim)?;
    layout.attention_heads(query_heads)?;
    if tokens == 0 || tokens > MAX_ATTENTION_TOKENS as usize {
        return Err(DeviceError::BackendFailure(
            "CUDA typed GQA context is empty or exceeds PTX position range".into(),
        ));
    }
    tokens
        .checked_mul(layout.stride)
        .ok_or_else(|| DeviceError::BackendFailure("CUDA KV cache size overflows usize".into()))
}

/// Both batched kernels flatten (token, head) into u32 and use CTA grid.y for the token.
pub(crate) fn typed_kv_batch(
    start: usize,
    len: usize,
    heads: u32,
) -> Result<(u32, u32), DeviceError> {
    let len = u16::try_from(len).ok().filter(|&n| n > 0).map(u32::from);
    let start = u32::try_from(start).ok();
    if let (Some(start), Some(len)) = (start, len) {
        let last = start.checked_add(len - 1);
        let last_head = (len - 1)
            .checked_mul(heads)
            .and_then(|n| n.checked_add(heads.checked_sub(1)?));
        if last.is_some_and(|p| p < MAX_ATTENTION_TOKENS) && last_head.is_some() {
            return Ok((start, len));
        }
    }
    Err(DeviceError::BackendFailure(
        "CUDA KV batch exceeds token, grid or flattened head index range".into(),
    ))
}

/// Emits the PTX 7.0 module containing all 8 `NC Quant v2` + `Compressed Warp-Parallel KV` kernels.
pub fn build_ptx_kv_v2_module() -> String {
    let mut s = String::with_capacity(40_000);
    s.push_str(".version 7.0\n.target sm_70\n.address_size 64\n\n");

    // -------------------------------------------------------------------------
    // 1. nc_gemv_nc_q6_0 (28B/32: 4B f32 scale + 24B packed 6-bit, 1 warp/row)
    // Grid: rows.div_ceil(4), Block: 128 (4 warps = 4 rows/CTA)
    // -------------------------------------------------------------------------
    s.push_str(
        r#".visible .entry nc_gemv_nc_q6_0(
    .param .u64 p_y, .param .u64 p_w, .param .u64 p_x,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<6>;
    .reg .u32 %rtid, %lane, %warp, %row, %rows, %cols, %nblk, %b, %g, %sub, %c_idx;
    .reg .u32 %b0, %b1, %b2, %q, %tmpu;
    .reg .s32 %qs;
    .reg .u64 %rd_y, %rd_w, %rd_x, %row_bytes, %blk_off, %addr, %off;
    .reg .f32 %acc, %scale, %xv, %qf, %tmp;

    ld.param.u64 %rd_y, [p_y]; ld.param.u64 %rd_w, [p_w]; ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows]; ld.param.u32 %cols, [p_cols];
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %row, %ctaid.x;
    shl.b32 %row, %row, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_Q6_EXIT;

    shr.u32 %nblk, %cols, 5;
    mul.wide.u32 %row_bytes, %nblk, 28;
    cvt.u64.u32 %off, %row;
    mul.lo.u64 %off, %off, %row_bytes;
    add.u64 %rd_w, %rd_w, %off;

    shr.u32 %g, %lane, 2;       // 0..7 (group of 4 elems = 3 bytes)
    and.b32 %sub, %lane, 3;     // 0..3
    mov.f32 %acc, 0f00000000;
    mov.u32 %b, 0;
L_Q6_LOOP:
    setp.ge.u32 %p1, %b, %nblk;
    @%p1 bra L_Q6_DONE;
    mul.wide.u32 %blk_off, %b, 28;
    add.u64 %addr, %rd_w, %blk_off;
    ld.global.f32 %scale, [%addr];

    mul.lo.u32 %tmpu, %g, 3;
    add.u32 %tmpu, %tmpu, 4;
    cvt.u64.u32 %off, %tmpu;
    add.u64 %addr, %addr, %off;
    ld.global.u8 %b0, [%addr];
    ld.global.u8 %b1, [%addr + 1];
    ld.global.u8 %b2, [%addr + 2];

    setp.eq.u32 %p2, %sub, 0;
    setp.eq.u32 %p3, %sub, 1;
    setp.eq.u32 %p4, %sub, 2;
    and.b32 %q, %b0, 63;
    @!%p3 bra L_Q6_S2;
    shr.u32 %q, %b0, 6;
    and.b32 %tmpu, %b1, 15;
    shl.b32 %tmpu, %tmpu, 2;
    or.b32 %q, %q, %tmpu;
L_Q6_S2:
    @!%p4 bra L_Q6_S3;
    shr.u32 %q, %b1, 4;
    and.b32 %tmpu, %b2, 3;
    shl.b32 %tmpu, %tmpu, 4;
    or.b32 %q, %q, %tmpu;
L_Q6_S3:
    setp.eq.u32 %p5, %sub, 3;
    @%p5 shr.u32 %q, %b2, 2;

    sub.s32 %qs, %q, 32;
    cvt.rn.f32.s32 %qf, %qs;
    shl.b32 %c_idx, %b, 5;
    add.u32 %c_idx, %c_idx, %lane;
    mul.wide.u32 %off, %c_idx, 4;
    add.u64 %addr, %rd_x, %off;
    ld.global.f32 %xv, [%addr];
    mul.f32 %qf, %qf, %scale;
    fma.rn.f32 %acc, %qf, %xv, %acc;

    add.u32 %b, %b, 1;
    bra L_Q6_LOOP;
L_Q6_DONE:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p1, %lane, 0;
    @!%p1 bra L_Q6_EXIT;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %rd_y, %off;
    st.global.f32 [%addr], %acc;
L_Q6_EXIT:
    ret;
}

"#,
    );

    // -------------------------------------------------------------------------
    // 2. nc_gemv_nc_q5_0 (24B/32: 4B f32 scale + 4B u32 qh + 16B ql)
    // -------------------------------------------------------------------------
    s.push_str(
        r#".visible .entry nc_gemv_nc_q5_0(
    .param .u64 p_y, .param .u64 p_w, .param .u64 p_x,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %rtid, %lane, %warp, %row, %rows, %cols, %nblk, %b, %byte_i, %shift, %c_idx;
    .reg .u32 %qh, %ql, %nib, %hb, %q;
    .reg .s32 %qs;
    .reg .u64 %rd_y, %rd_w, %rd_x, %row_bytes, %blk_off, %addr, %off;
    .reg .f32 %acc, %scale, %xv, %qf, %tmp;

    ld.param.u64 %rd_y, [p_y]; ld.param.u64 %rd_w, [p_w]; ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows]; ld.param.u32 %cols, [p_cols];
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %row, %ctaid.x;
    shl.b32 %row, %row, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_Q5_EXIT;

    shr.u32 %nblk, %cols, 5;
    mul.wide.u32 %row_bytes, %nblk, 24;
    cvt.u64.u32 %off, %row;
    mul.lo.u64 %off, %off, %row_bytes;
    add.u64 %rd_w, %rd_w, %off;

    shr.u32 %byte_i, %lane, 1;
    and.b32 %shift, %lane, 1;
    shl.b32 %shift, %shift, 2; // 0 or 4
    mov.f32 %acc, 0f00000000;
    mov.u32 %b, 0;
L_Q5_LOOP:
    setp.ge.u32 %p1, %b, %nblk;
    @%p1 bra L_Q5_DONE;
    mul.wide.u32 %blk_off, %b, 24;
    add.u64 %addr, %rd_w, %blk_off;
    ld.global.f32 %scale, [%addr];
    ld.global.u32 %qh, [%addr + 4];
    add.u32 %nib, %byte_i, 8;
    cvt.u64.u32 %off, %nib;
    add.u64 %addr, %addr, %off;
    ld.global.u8 %ql, [%addr];
    shr.u32 %nib, %ql, %shift;
    and.b32 %nib, %nib, 15;
    shr.u32 %hb, %qh, %lane;
    and.b32 %hb, %hb, 1;
    shl.b32 %hb, %hb, 4;
    or.b32 %q, %nib, %hb;
    sub.s32 %qs, %q, 16;
    cvt.rn.f32.s32 %qf, %qs;

    shl.b32 %c_idx, %b, 5;
    add.u32 %c_idx, %c_idx, %lane;
    mul.wide.u32 %off, %c_idx, 4;
    add.u64 %addr, %rd_x, %off;
    ld.global.f32 %xv, [%addr];
    mul.f32 %qf, %qf, %scale;
    fma.rn.f32 %acc, %qf, %xv, %acc;

    add.u32 %b, %b, 1;
    bra L_Q5_LOOP;
L_Q5_DONE:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p1, %lane, 0;
    @!%p1 bra L_Q5_EXIT;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %rd_y, %off;
    st.global.f32 [%addr], %acc;
L_Q5_EXIT:
    ret;
}

"#,
    );

    // -------------------------------------------------------------------------
    // 3. nc_gemv_nc_q3_0 (16B/32: 4B f32 scale + 12B packed 3-bit, 8 elems/3B)
    // -------------------------------------------------------------------------
    s.push_str(
        r#".visible .entry nc_gemv_nc_q3_0(
    .param .u64 p_y, .param .u64 p_w, .param .u64 p_x,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %rtid, %lane, %warp, %row, %rows, %cols, %nblk, %b, %g, %k, %shift, %c_idx;
    .reg .u32 %b0, %b1, %b2, %bits, %q, %tmpu;
    .reg .s32 %qs;
    .reg .u64 %rd_y, %rd_w, %rd_x, %row_bytes, %blk_off, %addr, %off;
    .reg .f32 %acc, %scale, %xv, %qf, %tmp;

    ld.param.u64 %rd_y, [p_y]; ld.param.u64 %rd_w, [p_w]; ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows]; ld.param.u32 %cols, [p_cols];
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %row, %ctaid.x;
    shl.b32 %row, %row, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_Q3_EXIT;

    shr.u32 %nblk, %cols, 5;
    mul.wide.u32 %row_bytes, %nblk, 16;
    cvt.u64.u32 %off, %row;
    mul.lo.u64 %off, %off, %row_bytes;
    add.u64 %rd_w, %rd_w, %off;

    shr.u32 %g, %lane, 3;       // 0..3
    and.b32 %k, %lane, 7;       // 0..7
    mul.lo.u32 %shift, %k, 3;   // 0..21
    mov.f32 %acc, 0f00000000;
    mov.u32 %b, 0;
L_Q3_LOOP:
    setp.ge.u32 %p1, %b, %nblk;
    @%p1 bra L_Q3_DONE;
    mul.wide.u32 %blk_off, %b, 16;
    add.u64 %addr, %rd_w, %blk_off;
    ld.global.f32 %scale, [%addr];

    mul.lo.u32 %tmpu, %g, 3;
    add.u32 %tmpu, %tmpu, 4;
    cvt.u64.u32 %off, %tmpu;
    add.u64 %addr, %addr, %off;
    ld.global.u8 %b0, [%addr];
    ld.global.u8 %b1, [%addr + 1];
    ld.global.u8 %b2, [%addr + 2];
    shl.b32 %b1, %b1, 8;
    shl.b32 %b2, %b2, 16;
    or.b32 %bits, %b0, %b1;
    or.b32 %bits, %bits, %b2;
    shr.u32 %q, %bits, %shift;
    and.b32 %q, %q, 7;
    sub.s32 %qs, %q, 4;
    cvt.rn.f32.s32 %qf, %qs;

    shl.b32 %c_idx, %b, 5;
    add.u32 %c_idx, %c_idx, %lane;
    mul.wide.u32 %off, %c_idx, 4;
    add.u64 %addr, %rd_x, %off;
    ld.global.f32 %xv, [%addr];
    mul.f32 %qf, %qf, %scale;
    fma.rn.f32 %acc, %qf, %xv, %acc;

    add.u32 %b, %b, 1;
    bra L_Q3_LOOP;
L_Q3_DONE:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p1, %lane, 0;
    @!%p1 bra L_Q3_EXIT;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %rd_y, %off;
    st.global.f32 [%addr], %acc;
L_Q3_EXIT:
    ret;
}

"#,
    );

    // -------------------------------------------------------------------------
    // 4. nc_gemv_nc_q2_0 (EXPERIMENTAL 12B/32: f16 scale + f16 min + 8B packed 2-bit)
    // -------------------------------------------------------------------------
    s.push_str(
        r#".visible .entry nc_gemv_nc_q2_0(
    .param .u64 p_y, .param .u64 p_w, .param .u64 p_x,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .b16 %h_sc, %h_mn;
    .reg .u32 %rtid, %lane, %warp, %row, %rows, %cols, %nblk, %b, %byte_i, %shift, %c_idx;
    .reg .u32 %packed, %q;
    .reg .u64 %rd_y, %rd_w, %rd_x, %row_bytes, %blk_off, %addr, %off;
    .reg .f32 %acc, %scale, %minv, %xv, %qf, %wv, %tmp;

    ld.param.u64 %rd_y, [p_y]; ld.param.u64 %rd_w, [p_w]; ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows]; ld.param.u32 %cols, [p_cols];
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %row, %ctaid.x;
    shl.b32 %row, %row, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_Q2_EXIT;

    shr.u32 %nblk, %cols, 5;
    mul.wide.u32 %row_bytes, %nblk, 12;
    cvt.u64.u32 %off, %row;
    mul.lo.u64 %off, %off, %row_bytes;
    add.u64 %rd_w, %rd_w, %off;

    shr.u32 %byte_i, %lane, 2;
    add.u32 %byte_i, %byte_i, 4;
    and.b32 %shift, %lane, 3;
    shl.b32 %shift, %shift, 1;
    mov.f32 %acc, 0f00000000;
    mov.u32 %b, 0;
L_Q2_LOOP:
    setp.ge.u32 %p1, %b, %nblk;
    @%p1 bra L_Q2_DONE;
    mul.wide.u32 %blk_off, %b, 12;
    add.u64 %addr, %rd_w, %blk_off;
    ld.global.b16 %h_sc, [%addr];
    ld.global.b16 %h_mn, [%addr + 2];
    cvt.f32.f16 %scale, %h_sc;
    cvt.f32.f16 %minv, %h_mn;

    cvt.u64.u32 %off, %byte_i;
    add.u64 %addr, %addr, %off;
    ld.global.u8 %packed, [%addr];
    shr.u32 %q, %packed, %shift;
    and.b32 %q, %q, 3;
    cvt.rn.f32.u32 %qf, %q;
    fma.rn.f32 %wv, %qf, %scale, %minv;

    shl.b32 %c_idx, %b, 5;
    add.u32 %c_idx, %c_idx, %lane;
    mul.wide.u32 %off, %c_idx, 4;
    add.u64 %addr, %rd_x, %off;
    ld.global.f32 %xv, [%addr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %b, %b, 1;
    bra L_Q2_LOOP;
L_Q2_DONE:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p1, %lane, 0;
    @!%p1 bra L_Q2_EXIT;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %rd_y, %off;
    st.global.f32 [%addr], %acc;
L_Q2_EXIT:
    ret;
}

"#,
    );

    // -------------------------------------------------------------------------
    // 5 & 6. Typed KV Write (indirect single-token AND batched prefill)
    // Grid: (n_kv_heads, batch_len), Block: 128 (4 warps, handles any hd <= 256!)
    // kv_mode: 0=F32, 1=F16, 2=BF16, 3=Q8 (f32 scale + hd*i8), 4=Q4 (f32 scale + hd/2*u4)
    // -------------------------------------------------------------------------
    for (kname, is_indirect) in [
        ("nc_kv_write_indirect_typed", true),
        ("nc_kv_write_batch_typed", false),
    ] {
        s.push_str(&format!(".visible .entry {kname}(\n"));
        s.push_str("    .param .u64 p_k_cache, .param .u64 p_v_cache,\n");
        s.push_str("    .param .u64 p_k_src, .param .u64 p_v_src,\n");
        if is_indirect {
            s.push_str("    .param .u64 p_meta,\n");
        } else {
            s.push_str("    .param .u32 p_start_pos,\n");
        }
        s.push_str("    .param .u32 p_n_kvh, .param .u32 p_hd, .param .u32 p_kv_mode\n");
        s.push_str(") {\n");
        s.push_str(
            r#"    .shared .f32 s_kvw_k[4];
    .shared .f32 s_kvw_v[4];
    .reg .pred %p<6>;
    .reg .b16 %h_f16;
    .reg .u16 %h_bf;
    .reg .s32 %iq;
    .reg .u32 %rtid, %lane, %warp, %kvh, %ti, %pos, %n_kvh, %hd, %mode, %d, %half_hd;
    .reg .u32 %hb, %tok_stride, %bits, %lo, %lsb, %bias, %rnd, %bf, %q0, %q1, %pack;
    .reg .u64 %rd_kc, %rd_vc, %rd_ks, %rd_vs, %rd_meta, %rd_sk, %rd_sv, %k_dst, %v_dst, %src_base, %off, %addr;
    .reg .f32 %kv, %vv, %k2, %v2, %km, %vm, %tmp, %ks, %vs, %ik, %iv, %qf;

    ld.param.u64 %rd_kc, [p_k_cache]; ld.param.u64 %rd_vc, [p_v_cache];
    ld.param.u64 %rd_ks, [p_k_src];   ld.param.u64 %rd_vs, [p_v_src];
    ld.param.u32 %n_kvh, [p_n_kvh];   ld.param.u32 %hd, [p_hd]; ld.param.u32 %mode, [p_kv_mode];
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %kvh, %ctaid.x;
    mov.u32 %ti, %ctaid.y;
"#,
        );
        if is_indirect {
            s.push_str(
                "    ld.param.u64 %rd_meta, [p_meta];\n    ld.global.u32 %pos, [%rd_meta + 4];\n",
            );
        } else {
            s.push_str("    ld.param.u32 %pos, [p_start_pos];\n    add.u32 %pos, %pos, %ti;\n");
        }
        s.push_str(
            r#"    // Source head base: ((ti * n_kvh + kvh) * hd) * 4
    mul.lo.u32 %bits, %ti, %n_kvh;
    add.u32 %bits, %bits, %kvh;
    mul.wide.u32 %src_base, %bits, %hd;
    shl.b64 %src_base, %src_base, 2;
    add.u64 %rd_ks, %rd_ks, %src_base;
    add.u64 %rd_vs, %rd_vs, %src_base;

    // Compute per-head byte stride `hb` based on kv_mode
    setp.eq.u32 %p0, %mode, 0;
    @%p0 bra L_KVW_M0;
    setp.eq.u32 %p0, %mode, 1;
    @%p0 bra L_KVW_M1;
    setp.eq.u32 %p0, %mode, 2;
    @%p0 bra L_KVW_M2;
    setp.eq.u32 %p0, %mode, 3;
    @%p0 bra L_KVW_M3;
    bra L_KVW_M4;

L_KVW_M0: // F32
    shl.b32 %hb, %hd, 2;
    mul.lo.u32 %tok_stride, %n_kvh, %hb;
    mul.wide.u32 %off, %pos, %tok_stride;
    mul.wide.u32 %addr, %kvh, %hb;
    add.u64 %off, %off, %addr;
    add.u64 %k_dst, %rd_kc, %off; add.u64 %v_dst, %rd_vc, %off;
    mov.u32 %d, %rtid;
L_KVW_M0_L:
    setp.ge.u32 %p1, %d, %hd;
    @%p1 bra L_KVW_EXIT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr];
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr];
    add.u64 %addr, %k_dst, %off; st.global.f32 [%addr], %kv;
    add.u64 %addr, %v_dst, %off; st.global.f32 [%addr], %vv;
    add.u32 %d, %d, 128;
    bra L_KVW_M0_L;

L_KVW_M1: // F16
    shl.b32 %hb, %hd, 1;
    mul.lo.u32 %tok_stride, %n_kvh, %hb;
    mul.wide.u32 %off, %pos, %tok_stride;
    mul.wide.u32 %addr, %kvh, %hb;
    add.u64 %off, %off, %addr;
    add.u64 %k_dst, %rd_kc, %off; add.u64 %v_dst, %rd_vc, %off;
    mov.u32 %d, %rtid;
L_KVW_M1_L:
    setp.ge.u32 %p1, %d, %hd;
    @%p1 bra L_KVW_EXIT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr];
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr];
    mul.wide.u32 %off, %d, 2;
    cvt.rn.f16.f32 %h_f16, %kv; add.u64 %addr, %k_dst, %off; st.global.b16 [%addr], %h_f16;
    cvt.rn.f16.f32 %h_f16, %vv; add.u64 %addr, %v_dst, %off; st.global.b16 [%addr], %h_f16;
    add.u32 %d, %d, 128;
    bra L_KVW_M1_L;

L_KVW_M2: // BF16
    shl.b32 %hb, %hd, 1;
    mul.lo.u32 %tok_stride, %n_kvh, %hb;
    mul.wide.u32 %off, %pos, %tok_stride;
    mul.wide.u32 %addr, %kvh, %hb;
    add.u64 %off, %off, %addr;
    add.u64 %k_dst, %rd_kc, %off; add.u64 %v_dst, %rd_vc, %off;
    mov.u32 %d, %rtid;
L_KVW_M2_L:
    setp.ge.u32 %p1, %d, %hd;
    @%p1 bra L_KVW_EXIT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr];
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr];
    mul.wide.u32 %off, %d, 2;
    mov.b32 %bits, %kv; shr.b32 %lo, %bits, 16; and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff; add.u32 %rnd, %bits, %bias; shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf; add.u64 %addr, %k_dst, %off; st.global.u16 [%addr], %h_bf;
    mov.b32 %bits, %vv; shr.b32 %lo, %bits, 16; and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff; add.u32 %rnd, %bits, %bias; shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf; add.u64 %addr, %v_dst, %off; st.global.u16 [%addr], %h_bf;
    add.u32 %d, %d, 128;
    bra L_KVW_M2_L;

L_KVW_M3: // Q8: [f32 scale (4B), hd * i8]
    add.u32 %hb, %hd, 4;
    mul.lo.u32 %tok_stride, %n_kvh, %hb;
    mul.wide.u32 %off, %pos, %tok_stride;
    mul.wide.u32 %addr, %kvh, %hb;
    add.u64 %off, %off, %addr;
    add.u64 %k_dst, %rd_kc, %off; add.u64 %v_dst, %rd_vc, %off;
    mov.f32 %km, 0f00000000; mov.f32 %vm, 0f00000000;
    mov.u32 %d, %rtid;
L_KVW_M3_MAX:
    setp.ge.u32 %p1, %d, %hd;
    @%p1 bra L_KVW_M3_RED;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr]; abs.f32 %kv, %kv; max.f32 %km, %km, %kv;
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr]; abs.f32 %vv, %vv; max.f32 %vm, %vm, %vv;
    add.u32 %d, %d, 128;
    bra L_KVW_M3_MAX;
L_KVW_M3_RED:
    shfl.sync.bfly.b32 %tmp, %km, 16, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  8, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  4, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  2, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  1, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm, 16, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  8, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  4, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  2, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  1, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    mov.u64 %rd_sk, s_kvw_k; mov.u64 %rd_sv, s_kvw_v;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_KVW_M3_S1;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %addr, %rd_sk, %off; st.shared.f32 [%addr], %km;
    add.u64 %addr, %rd_sv, %off; st.shared.f32 [%addr], %vm;
L_KVW_M3_S1:
    bar.sync 0;
    setp.eq.u32 %p2, %rtid, 0;
    @!%p2 bra L_KVW_M3_S2;
    ld.shared.f32 %km, [%rd_sk];     ld.shared.f32 %tmp, [%rd_sk + 4]; max.f32 %km, %km, %tmp;
    ld.shared.f32 %tmp, [%rd_sk + 8]; max.f32 %km, %km, %tmp;
    ld.shared.f32 %tmp, [%rd_sk + 12]; max.f32 %km, %km, %tmp;
    ld.shared.f32 %vm, [%rd_sv];     ld.shared.f32 %tmp, [%rd_sv + 4]; max.f32 %vm, %vm, %tmp;
    ld.shared.f32 %tmp, [%rd_sv + 8]; max.f32 %vm, %vm, %tmp;
    ld.shared.f32 %tmp, [%rd_sv + 12]; max.f32 %vm, %vm, %tmp;
    div.rn.f32 %ks, %km, 0f42FE0000; // / 127.0
    div.rn.f32 %vs, %vm, 0f42FE0000;
    st.shared.f32 [%rd_sk], %ks; st.shared.f32 [%rd_sv], %vs;
    st.global.f32 [%k_dst], %ks; st.global.f32 [%v_dst], %vs;
L_KVW_M3_S2:
    bar.sync 0;
    ld.shared.f32 %ks, [%rd_sk]; ld.shared.f32 %vs, [%rd_sv];
    setp.gt.f32 %p3, %ks, 0f00000000; mov.f32 %ik, 0f00000000; @%p3 rcp.rn.f32 %ik, %ks;
    setp.gt.f32 %p3, %vs, 0f00000000; mov.f32 %iv, 0f00000000; @%p3 rcp.rn.f32 %iv, %vs;
    mov.u32 %d, %rtid;
L_KVW_M3_WR:
    setp.ge.u32 %p1, %d, %hd;
    @%p1 bra L_KVW_EXIT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr];
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr];
    mul.f32 %qf, %kv, %ik; max.f32 %qf, %qf, 0fC2FE0000; min.f32 %qf, %qf, 0f42FE0000; cvt.rni.s32.f32 %iq, %qf;
    cvt.u64.u32 %off, %d; add.u64 %off, %off, 4;
    add.u64 %addr, %k_dst, %off; st.global.s8 [%addr], %iq;
    mul.f32 %qf, %vv, %iv; max.f32 %qf, %qf, 0fC2FE0000; min.f32 %qf, %qf, 0f42FE0000; cvt.rni.s32.f32 %iq, %qf;
    add.u64 %addr, %v_dst, %off; st.global.s8 [%addr], %iq;
    add.u32 %d, %d, 128;
    bra L_KVW_M3_WR;

L_KVW_M4: // Q4: [f32 scale (4B), (hd/2) * packed nibbles (+8)]
    shr.u32 %half_hd, %hd, 1;
    add.u32 %hb, %half_hd, 4;
    mul.lo.u32 %tok_stride, %n_kvh, %hb;
    mul.wide.u32 %off, %pos, %tok_stride;
    mul.wide.u32 %addr, %kvh, %hb;
    add.u64 %off, %off, %addr;
    add.u64 %k_dst, %rd_kc, %off; add.u64 %v_dst, %rd_vc, %off;
    mov.f32 %km, 0f00000000; mov.f32 %vm, 0f00000000;
    mov.u32 %d, %rtid;
L_KVW_M4_MAX:
    setp.ge.u32 %p1, %d, %hd;
    @%p1 bra L_KVW_M4_RED;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr]; abs.f32 %kv, %kv; max.f32 %km, %km, %kv;
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr]; abs.f32 %vv, %vv; max.f32 %vm, %vm, %vv;
    add.u32 %d, %d, 128;
    bra L_KVW_M4_MAX;
L_KVW_M4_RED:
    shfl.sync.bfly.b32 %tmp, %km, 16, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  8, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  4, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  2, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %km,  1, 31, 0xffffffff; max.f32 %km, %km, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm, 16, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  8, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  4, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  2, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    shfl.sync.bfly.b32 %tmp, %vm,  1, 31, 0xffffffff; max.f32 %vm, %vm, %tmp;
    mov.u64 %rd_sk, s_kvw_k; mov.u64 %rd_sv, s_kvw_v;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_KVW_M4_S1;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %addr, %rd_sk, %off; st.shared.f32 [%addr], %km;
    add.u64 %addr, %rd_sv, %off; st.shared.f32 [%addr], %vm;
L_KVW_M4_S1:
    bar.sync 0;
    setp.eq.u32 %p2, %rtid, 0;
    @!%p2 bra L_KVW_M4_S2;
    ld.shared.f32 %km, [%rd_sk];     ld.shared.f32 %tmp, [%rd_sk + 4]; max.f32 %km, %km, %tmp;
    ld.shared.f32 %tmp, [%rd_sk + 8]; max.f32 %km, %km, %tmp;
    ld.shared.f32 %tmp, [%rd_sk + 12]; max.f32 %km, %km, %tmp;
    ld.shared.f32 %vm, [%rd_sv];     ld.shared.f32 %tmp, [%rd_sv + 4]; max.f32 %vm, %vm, %tmp;
    ld.shared.f32 %tmp, [%rd_sv + 8]; max.f32 %vm, %vm, %tmp;
    ld.shared.f32 %tmp, [%rd_sv + 12]; max.f32 %vm, %vm, %tmp;
    div.rn.f32 %ks, %km, 0f40E00000; // / 7.0
    div.rn.f32 %vs, %vm, 0f40E00000;
    st.shared.f32 [%rd_sk], %ks; st.shared.f32 [%rd_sv], %vs;
    st.global.f32 [%k_dst], %ks; st.global.f32 [%v_dst], %vs;
L_KVW_M4_S2:
    bar.sync 0;
    ld.shared.f32 %ks, [%rd_sk]; ld.shared.f32 %vs, [%rd_sv];
    setp.gt.f32 %p3, %ks, 0f00000000; mov.f32 %ik, 0f00000000; @%p3 rcp.rn.f32 %ik, %ks;
    setp.gt.f32 %p3, %vs, 0f00000000; mov.f32 %iv, 0f00000000; @%p3 rcp.rn.f32 %iv, %vs;
    mov.u32 %d, %rtid;
L_KVW_M4_WR:
    setp.ge.u32 %p1, %d, %half_hd;
    @%p1 bra L_KVW_EXIT;
    mul.wide.u32 %off, %d, 8;
    add.u64 %addr, %rd_ks, %off; ld.global.f32 %kv, [%addr]; ld.global.f32 %k2, [%addr + 4];
    mul.f32 %qf, %kv, %ik; max.f32 %qf, %qf, 0fC1000000; min.f32 %qf, %qf, 0f40E00000; add.f32 %qf, %qf, 0f41000000; cvt.rni.u32.f32 %q0, %qf;
    mul.f32 %qf, %k2, %ik; max.f32 %qf, %qf, 0fC1000000; min.f32 %qf, %qf, 0f40E00000; add.f32 %qf, %qf, 0f41000000; cvt.rni.u32.f32 %q1, %qf;
    shl.b32 %q1, %q1, 4; or.b32 %pack, %q0, %q1;
    cvt.u64.u32 %off, %d; add.u64 %off, %off, 4;
    add.u64 %addr, %k_dst, %off; st.global.u8 [%addr], %pack;

    mul.wide.u32 %off, %d, 8;
    add.u64 %addr, %rd_vs, %off; ld.global.f32 %vv, [%addr]; ld.global.f32 %v2, [%addr + 4];
    mul.f32 %qf, %vv, %iv; max.f32 %qf, %qf, 0fC1000000; min.f32 %qf, %qf, 0f40E00000; add.f32 %qf, %qf, 0f41000000; cvt.rni.u32.f32 %q0, %qf;
    mul.f32 %qf, %v2, %iv; max.f32 %qf, %qf, 0fC1000000; min.f32 %qf, %qf, 0f40E00000; add.f32 %qf, %qf, 0f41000000; cvt.rni.u32.f32 %q1, %qf;
    shl.b32 %q1, %q1, 4; or.b32 %pack, %q0, %q1;
    cvt.u64.u32 %off, %d; add.u64 %off, %off, 4;
    add.u64 %addr, %v_dst, %off; st.global.u8 [%addr], %pack;

    add.u32 %d, %d, 128;
    bra L_KVW_M4_WR;
L_KVW_EXIT:
    ret;
}

"#,
        );
    }

    // -------------------------------------------------------------------------
    // 7 & 8. 8-Warp Flash-Decoding GQA Attention (ALL 5 KV dtypes, hd <= 256!)
    //   - `nc_gqa_decode_attn_warp_typed`: Grid = (n_heads, 1), Block = 256 (indirect pos/t_start!)
    //   - `nc_prefill_gqa_attn_typed`:     Grid = (n_heads, batch_len), Block = 256
    // -------------------------------------------------------------------------
    for (kname, is_decode) in [
        ("nc_gqa_decode_attn_warp_typed", true),
        ("nc_prefill_gqa_attn_typed", false),
    ] {
        s.push_str(&format!(".visible .entry {kname}(\n"));
        s.push_str("    .param .u64 p_out, .param .u64 p_q,\n");
        s.push_str("    .param .u64 p_k_cache, .param .u64 p_v_cache,\n");
        if is_decode {
            s.push_str("    .param .u64 p_meta,\n");
        } else {
            s.push_str("    .param .u32 p_start_pos, .param .u32 p_window,\n");
        }
        s.push_str("    .param .u32 p_n_heads, .param .u32 p_n_kvh, .param .u32 p_hd, .param .u32 p_kv_mode\n");
        s.push_str(") {\n");
        s.push_str(
            r#"    .shared .f32 s_fd_m[8];
    .shared .f32 s_fd_l[8];
    .shared .f32 s_fd_o[2048]; // 8 warps * 256 max head_dim
    .reg .pred %p<8>;
    .reg .b16 %h_f16;
    .reg .u16 %h_bf;
    .reg .s32 %iq;
    .reg .u32 %rtid, %lane, %warp, %h, %ti, %n_heads, %n_kvh, %groups, %kvh, %hd, %mode;
    .reg .u32 %pos, %t_start, %t, %d, %hb, %tok_stride, %half_hd, %win, %u_tmp, %q_packed, %nib, %b_idx, %wi;
    .reg .u64 %rd_out, %rd_q, %rd_kc, %rd_vc, %rd_meta, %rd_sm, %rd_sl, %rd_so;
    .reg .u64 %k_ptr, %v_ptr, %off, %addr, %head_off_b;
    .reg .f32 %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;
    .reg .f32 %inv_sqrt, %m_w, %l_w, %m_new, %alpha, %beta, %score, %dot, %kv, %vv, %ks, %vs, %tmp;
    .reg .f32 %mk, %mg, %wk, %lg, %inv_lg, %val;

    ld.param.u64 %rd_out, [p_out]; ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_kc, [p_k_cache]; ld.param.u64 %rd_vc, [p_v_cache];
    ld.param.u32 %n_heads, [p_n_heads]; ld.param.u32 %n_kvh, [p_n_kvh];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %mode, [p_kv_mode];

    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %h, %ctaid.x;
    mov.u32 %ti, %ctaid.y;
    setp.ge.u32 %p0, %h, %n_heads;
    @%p0 bra L_FD_EXIT;

    div.u32 %groups, %n_heads, %n_kvh;
    div.u32 %kvh, %h, %groups;
    cvt.rn.f32.u32 %tmp, %hd;
    rsqrt.approx.f32 %inv_sqrt, %tmp;
"#,
        );
        if is_decode {
            s.push_str(
                r#"    ld.param.u64 %rd_meta, [p_meta];
    ld.global.u32 %pos, [%rd_meta + 4];
    ld.global.u32 %t_start, [%rd_meta + 8];
    // Q & Out base for single token: h * hd * 4
    mul.wide.u32 %off, %h, %hd; shl.b64 %off, %off, 2;
    add.u64 %rd_q, %rd_q, %off;
    add.u64 %rd_out, %rd_out, %off;
"#,
            );
        } else {
            s.push_str(
                r#"    ld.param.u32 %pos, [p_start_pos];
    ld.param.u32 %win, [p_window];
    add.u32 %pos, %pos, %ti;
    mov.u32 %t_start, 0;
    setp.gt.u32 %p1, %win, 0;
    @!%p1 bra L_FD_NO_WIN;
    add.u32 %u_tmp, %pos, 1;
    setp.gt.u32 %p2, %u_tmp, %win;
    @%p2 sub.u32 %t_start, %u_tmp, %win;
L_FD_NO_WIN:
    // Q & Out base for batched token ti: ((ti * n_heads + h) * hd) * 4
    mul.lo.u32 %u_tmp, %ti, %n_heads;
    add.u32 %u_tmp, %u_tmp, %h;
    mul.wide.u32 %off, %u_tmp, %hd; shl.b64 %off, %off, 2;
    add.u64 %rd_q, %rd_q, %off;
    add.u64 %rd_out, %rd_out, %off;
"#,
            );
        }

        // Load Q head into registers q0..q7 once per lane!
        for r in 0..8 {
            let off_e = r * 32;
            s.push_str(&format!(
                "    mov.f32 %q{r}, 0f00000000; mov.f32 %o{r}, 0f00000000;\n\
                     add.u32 %d, %lane, {off_e}; setp.lt.u32 %p1, %d, %hd;\n\
                     @!%p1 bra L_FD_Q_SKIP_{r};\n\
                     mul.wide.u32 %off, %d, 4; add.u64 %addr, %rd_q, %off; ld.global.f32 %q{r}, [%addr];\n\
                 L_FD_Q_SKIP_{r}:\n"
            ));
        }

        // Compute KV per-head byte stride `hb` and token byte stride `tok_stride`
        s.push_str(
            r#"    setp.eq.u32 %p1, %mode, 0;
    @%p1 shl.b32 %hb, %hd, 2;
    setp.eq.u32 %p1, %mode, 1;
    @%p1 shl.b32 %hb, %hd, 1;
    setp.eq.u32 %p1, %mode, 2;
    @%p1 shl.b32 %hb, %hd, 1;
    setp.eq.u32 %p1, %mode, 3;
    @%p1 add.u32 %hb, %hd, 4;
    setp.eq.u32 %p1, %mode, 4;
    @!%p1 bra L_FD_HB_OK;
    shr.u32 %half_hd, %hd, 1;
    add.u32 %hb, %half_hd, 4;
L_FD_HB_OK:
    mul.lo.u32 %tok_stride, %n_kvh, %hb;
    mul.wide.u32 %head_off_b, %kvh, %hb;

    mov.f32 %m_w, 0fFF800000; // -inf
    mov.f32 %l_w, 0f00000000;
    add.u32 %t, %t_start, %warp;

L_FD_T_LOOP:
    setp.gt.u32 %p1, %t, %pos;
    @%p1 bra L_FD_T_DONE;

    mul.wide.u32 %off, %t, %tok_stride;
    add.u64 %off, %off, %head_off_b;
    add.u64 %k_ptr, %rd_kc, %off;
    add.u64 %v_ptr, %rd_vc, %off;

    // Load per-head scales once if Q8 or Q4
    mov.f32 %ks, 0f3F800000;
    mov.f32 %vs, 0f3F800000;
    setp.ge.u32 %p2, %mode, 3;
    @!%p2 bra L_FD_NO_SC;
    ld.global.f32 %ks, [%k_ptr];
    ld.global.f32 %vs, [%v_ptr];
L_FD_NO_SC:
    mov.f32 %dot, 0f00000000;
"#,
        );

        // Unrolled dot(Q, K[t]) across r = 0..8 with fast early exit for hd <= 64 / hd <= 128!
        for r in 0..8 {
            let off_e = r * 32;
            if r == 2 {
                s.push_str("    setp.le.u32 %p5, %hd, 64; @%p5 bra L_FD_K_END;\n");
            } else if r == 4 {
                s.push_str("    setp.le.u32 %p5, %hd, 128; @%p5 bra L_FD_K_END;\n");
            }
            s.push_str(&format!(
                "    add.u32 %d, %lane, {off_e}; setp.lt.u32 %p3, %d, %hd;\n\
                     @!%p3 bra L_FD_KDONE_{r};\n\
                     setp.eq.u32 %p4, %mode, 0; @!%p4 bra L_FD_KM1_{r};\n\
                     mul.wide.u32 %off, %d, 4; add.u64 %addr, %k_ptr, %off; ld.global.f32 %kv, [%addr]; bra L_FD_KACC_{r};\n\
                 L_FD_KM1_{r}:\n\
                     setp.eq.u32 %p4, %mode, 1; @!%p4 bra L_FD_KM2_{r};\n\
                     mul.wide.u32 %off, %d, 2; add.u64 %addr, %k_ptr, %off; ld.global.b16 %h_f16, [%addr]; cvt.f32.f16 %kv, %h_f16; bra L_FD_KACC_{r};\n\
                 L_FD_KM2_{r}:\n\
                     setp.eq.u32 %p4, %mode, 2; @!%p4 bra L_FD_KM3_{r};\n\
                     mul.wide.u32 %off, %d, 2; add.u64 %addr, %k_ptr, %off; ld.global.u16 %h_bf, [%addr]; cvt.u32.u16 %u_tmp, %h_bf; shl.b32 %u_tmp, %u_tmp, 16; mov.b32 %kv, %u_tmp; bra L_FD_KACC_{r};\n\
                 L_FD_KM3_{r}:\n\
                     setp.eq.u32 %p4, %mode, 3; @!%p4 bra L_FD_KM4_{r};\n\
                     cvt.u64.u32 %off, %d; add.u64 %off, %off, 4; add.u64 %addr, %k_ptr, %off; ld.global.s8 %iq, [%addr]; cvt.rn.f32.s32 %kv, %iq; mul.f32 %kv, %kv, %ks; bra L_FD_KACC_{r};\n\
                 L_FD_KM4_{r}:\n\
                     shr.u32 %b_idx, %d, 1; add.u32 %b_idx, %b_idx, 4; cvt.u64.u32 %off, %b_idx; add.u64 %addr, %k_ptr, %off; ld.global.u8 %q_packed, [%addr];\n\
                     and.b32 %u_tmp, %d, 1; shl.b32 %u_tmp, %u_tmp, 2; shr.u32 %nib, %q_packed, %u_tmp; and.b32 %nib, %nib, 15; sub.s32 %iq, %nib, 8; cvt.rn.f32.s32 %kv, %iq; mul.f32 %kv, %kv, %ks;\n\
                 L_FD_KACC_{r}:\n\
                     fma.rn.f32 %dot, %q{r}, %kv, %dot;\n\
                 L_FD_KDONE_{r}:\n"
            ));
        }
        s.push_str("L_FD_K_END:\n");

        // Uniform warp butterfly reduction for dot -> score, then online softmax update!
        s.push_str(
            r#"    shfl.sync.bfly.b32 %tmp, %dot, 16, 31, 0xffffffff; add.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  8, 31, 0xffffffff; add.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  4, 31, 0xffffffff; add.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  2, 31, 0xffffffff; add.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  1, 31, 0xffffffff; add.f32 %dot, %dot, %tmp;

    mul.f32 %score, %dot, %inv_sqrt;
    max.f32 %m_new, %m_w, %score;
    sub.f32 %tmp, %m_w, %m_new;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B; // * log2(e)
    ex2.approx.f32 %alpha, %tmp;
    sub.f32 %tmp, %score, %m_new;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %beta, %tmp;
    fma.rn.f32 %l_w, %l_w, %alpha, %beta;
    mov.f32 %m_w, %m_new;
"#,
        );

        // Update o0..o7 = o_r * alpha + beta * V[t, d] with fast early exit for hd <= 64 / 128!
        for r in 0..8 {
            let off_e = r * 32;
            if r == 2 {
                s.push_str("    setp.le.u32 %p5, %hd, 64; @%p5 bra L_FD_V_END;\n");
            } else if r == 4 {
                s.push_str("    setp.le.u32 %p5, %hd, 128; @%p5 bra L_FD_V_END;\n");
            }
            s.push_str(&format!(
                "    add.u32 %d, %lane, {off_e}; setp.lt.u32 %p3, %d, %hd;\n\
                     @!%p3 bra L_FD_VDONE_{r};\n\
                     setp.eq.u32 %p4, %mode, 0; @!%p4 bra L_FD_VM1_{r};\n\
                     mul.wide.u32 %off, %d, 4; add.u64 %addr, %v_ptr, %off; ld.global.f32 %vv, [%addr]; bra L_FD_VACC_{r};\n\
                 L_FD_VM1_{r}:\n\
                     setp.eq.u32 %p4, %mode, 1; @!%p4 bra L_FD_VM2_{r};\n\
                     mul.wide.u32 %off, %d, 2; add.u64 %addr, %v_ptr, %off; ld.global.b16 %h_f16, [%addr]; cvt.f32.f16 %vv, %h_f16; bra L_FD_VACC_{r};\n\
                 L_FD_VM2_{r}:\n\
                     setp.eq.u32 %p4, %mode, 2; @!%p4 bra L_FD_VM3_{r};\n\
                     mul.wide.u32 %off, %d, 2; add.u64 %addr, %v_ptr, %off; ld.global.u16 %h_bf, [%addr]; cvt.u32.u16 %u_tmp, %h_bf; shl.b32 %u_tmp, %u_tmp, 16; mov.b32 %vv, %u_tmp; bra L_FD_VACC_{r};\n\
                 L_FD_VM3_{r}:\n\
                     setp.eq.u32 %p4, %mode, 3; @!%p4 bra L_FD_VM4_{r};\n\
                     cvt.u64.u32 %off, %d; add.u64 %off, %off, 4; add.u64 %addr, %v_ptr, %off; ld.global.s8 %iq, [%addr]; cvt.rn.f32.s32 %vv, %iq; mul.f32 %vv, %vv, %vs; bra L_FD_VACC_{r};\n\
                 L_FD_VM4_{r}:\n\
                     shr.u32 %b_idx, %d, 1; add.u32 %b_idx, %b_idx, 4; cvt.u64.u32 %off, %b_idx; add.u64 %addr, %v_ptr, %off; ld.global.u8 %q_packed, [%addr];\n\
                     and.b32 %u_tmp, %d, 1; shl.b32 %u_tmp, %u_tmp, 2; shr.u32 %nib, %q_packed, %u_tmp; and.b32 %nib, %nib, 15; sub.s32 %iq, %nib, 8; cvt.rn.f32.s32 %vv, %iq; mul.f32 %vv, %vv, %vs;\n\
                 L_FD_VACC_{r}:\n\
                     mul.f32 %o{r}, %o{r}, %alpha;\n\
                     fma.rn.f32 %o{r}, %beta, %vv, %o{r};\n\
                 L_FD_VDONE_{r}:\n"
            ));
        }

        s.push_str("L_FD_V_END:\n    add.u32 %t, %t, 8;\n    bra L_FD_T_LOOP;\n\nL_FD_T_DONE:\n");

        // Store each warp's (m_w, l_w, o_w[0..hd]) into shared memory and merge across the 8 warps!
        s.push_str(
            r#"    mov.u64 %rd_sm, s_fd_m; mov.u64 %rd_sl, s_fd_l; mov.u64 %rd_so, s_fd_o;
    setp.eq.u32 %p1, %lane, 0;
    @!%p1 bra L_FD_SKIP_ML;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %addr, %rd_sm, %off; st.shared.f32 [%addr], %m_w;
    add.u64 %addr, %rd_sl, %off; st.shared.f32 [%addr], %l_w;
L_FD_SKIP_ML:
"#,
        );
        for r in 0..8 {
            let off_e = r * 32;
            s.push_str(&format!(
                "    add.u32 %d, %lane, {off_e}; setp.lt.u32 %p1, %d, %hd;\n\
                     @!%p1 bra L_FD_ST_SKIP_{r};\n\
                     shl.b32 %u_tmp, %warp, 8; add.u32 %u_tmp, %u_tmp, %d; mul.wide.u32 %off, %u_tmp, 4;\n\
                     add.u64 %addr, %rd_so, %off; st.shared.f32 [%addr], %o{r};\n\
                 L_FD_ST_SKIP_{r}:\n"
            ));
        }

        s.push_str(
            r#"    bar.sync 0;

    // 256 threads cooperate: each thread rtid < hd merges across all 8 warps!
    setp.ge.u32 %p1, %rtid, %hd;
    @%p1 bra L_FD_EXIT;

    mov.f32 %mg, 0fFF800000;
    mov.u32 %wi, 0;
L_FD_MMAX:
    setp.ge.u32 %p2, %wi, 8;
    @%p2 bra L_FD_MMAX_END;
    mul.wide.u32 %off, %wi, 4;
    add.u64 %addr, %rd_sm, %off; ld.shared.f32 %mk, [%addr];
    max.f32 %mg, %mg, %mk;
    add.u32 %wi, %wi, 1;
    bra L_FD_MMAX;
L_FD_MMAX_END:

    mov.f32 %lg, 0f00000000;
    mov.f32 %val, 0f00000000;
    mov.u32 %wi, 0;
L_FD_ACCW:
    setp.ge.u32 %p2, %wi, 8;
    @%p2 bra L_FD_ACCW_END;
    mul.wide.u32 %off, %wi, 4;
    add.u64 %addr, %rd_sm, %off; ld.shared.f32 %mk, [%addr];
    sub.f32 %tmp, %mk, %mg; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %wk, %tmp;
    setp.eq.f32 %p3, %mk, 0fFF800000; selp.f32 %wk, 0f00000000, %wk, %p3;
    add.u64 %addr, %rd_sl, %off; ld.shared.f32 %tmp, [%addr];
    fma.rn.f32 %lg, %tmp, %wk, %lg;
    shl.b32 %u_tmp, %wi, 8; add.u32 %u_tmp, %u_tmp, %rtid; mul.wide.u32 %off, %u_tmp, 4;
    add.u64 %addr, %rd_so, %off; ld.shared.f32 %tmp, [%addr];
    fma.rn.f32 %val, %tmp, %wk, %val;
    add.u32 %wi, %wi, 1;
    bra L_FD_ACCW;
L_FD_ACCW_END:

    setp.gt.f32 %p3, %lg, 0f00000000;
    mov.f32 %inv_lg, 0f00000000;
    @%p3 rcp.rn.f32 %inv_lg, %lg;
    mul.f32 %val, %val, %inv_lg;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %addr, %rd_out, %off;
    st.global.f32 [%addr], %val;
L_FD_EXIT:
    ret;
}

"#,
        );
    }

    s
}

#[cfg(test)]
mod typed_geometry_tests {
    use super::{TypedKvLayout, checked_typed_kv_cache_bytes, typed_kv_batch};
    use nc_core::DType;

    #[test]
    fn scaled_rows_are_aligned_but_dense_rows_need_no_padding() {
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let bytes = if dt == DType::F32 { 4 } else { 2 };
            assert_eq!(
                checked_typed_kv_cache_bytes(dt, 6, 2, 65, 3).unwrap(),
                3 * 2 * 65 * bytes
            );
            assert!(checked_typed_kv_cache_bytes(dt, 1, 1, 256, 1).is_ok());
        }
        for (dt, bad, good, stride) in [(DType::Q8_0, 66, 68, 72), (DType::Q4_0, 68, 72, 40)] {
            assert!(checked_typed_kv_cache_bytes(dt, 4, 2, bad, 3).is_err());
            assert_eq!(
                checked_typed_kv_cache_bytes(dt, 4, 2, good, 3).unwrap(),
                3 * 2 * stride
            );
        }
        assert!(checked_typed_kv_cache_bytes(DType::Q4_0, 1, 1, 65, 1).is_err());
    }

    #[test]
    fn attention_rejects_truncated_heads_invalid_grouping_and_empty_geometry() {
        assert!(
            TypedKvLayout::new(DType::F32, 1, 258).is_ok(),
            "standalone writers are strided"
        );
        for (qh, kh, hd, ctx) in [
            (1, 1, 257, 1),
            (12, 4, 258, 1),
            (4, 0, 64, 1),
            (3, 2, 64, 1),
            (1, 2, 64, 1),
            (0, 1, 64, 1),
            (4, 2, 0, 1),
            (4, 2, 64, 0),
        ] {
            assert!(checked_typed_kv_cache_bytes(DType::F32, qh, kh, hd, ctx).is_err());
        }
        assert!(checked_typed_kv_cache_bytes(DType::Q5_0, 4, 2, 64, 1).is_err());
    }

    #[test]
    fn reject_32_bit_stride_positions_and_flattened_batch_indices_without_allocation() {
        assert!(TypedKvLayout::new(DType::F32, 1 << 22, 256).is_err()); // stride 2^32
        assert!(checked_typed_kv_cache_bytes(DType::F32, 1, 1, 1, u32::MAX as usize).is_err());
        assert_eq!(typed_kv_batch(23, 257, 12).unwrap(), (23, 257));
        assert!(typed_kv_batch(0, 0, 1).is_err());
        assert!(typed_kv_batch(0, 1, 0).is_err());
        assert!(typed_kv_batch(0, 65_536, 1).is_err());
        assert!(typed_kv_batch(0, 5, 1 << 30).is_err());
        assert!(typed_kv_batch(u32::MAX as usize - 8, 2, 1).is_err());
    }
}
