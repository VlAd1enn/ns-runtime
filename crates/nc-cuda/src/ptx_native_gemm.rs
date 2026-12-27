//! EXPERIMENTAL Pure-Rust Ampere `sm_80` Tensor Core MMA Native GEMM (`nc-cuda::ptx_native_gemm`, Spec §15).
//!
//! Computes `C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C[M, N]` where `A` and `B` are row-major
//! `BF16` or `FP16` (`u16`) and `C` is row-major `FP32` using `mma.sync.aligned.m16n8k16.row.col.f32.*`.
//!
//! Architecture:
//! - CTA tile: `32 × 32 × 16` (`BM = 32, BN = 32, BK = 16`), `128` threads (`4` warps = `2 × 2` warp grid).
//! - Each warp owns a `16 × 16` output tile computed by TWO `16 × 8 × 16` Tensor Core MMA instructions
//!   per `BK = 16` K-slice (`acc0[0..4]` for columns `0..8`, `acc1[0..4]` for columns `8..16`).
//! - Shared memory staging (`sA[32 × 16]` + `sB[32 × 16]` = `2,048` bytes total) cleanly zero-pads
//!   arbitrary unaligned `(M, N, K)` boundaries.
//!
//! Status: **EXPERIMENTAL** — retained alongside dynamic cuBLAS (`GemmBackend::Auto | Cublas | Native`)
//! for honest side-by-side TFLOPS & numerical parity benchmarking (never replaces cuBLAS when cuBLAS is faster).

use nc_core::DeviceError;

use crate::{GemmDataType, GemmOp};
/// Matrix multiplication backend selection (`Auto` picks cuBLAS when loaded, `Native` selects experimental PTX MMA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GemmBackend {
    #[default]
    Auto,
    Cublas,
    Native,
}

impl GemmBackend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cublas" => Some(Self::Cublas),
            "native" | "ptx" | "mma" => Some(Self::Native),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cublas => "cublas",
            Self::Native => "native",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemmRoute {
    Cublas,
    NativeMma,
    NativeF32,
}

impl GemmBackend {
    /// Resolve only supported layouts and precision without dynamic probing per call.
    /// Auto never replaces an available cuBLAS backend with the experimental native MMA.
    pub(crate) fn resolve(
        self,
        has_cublas: bool,
        has_native_mma: bool,
        ops: [GemmOp; 2],
        types: [GemmDataType; 3],
    ) -> Result<GemmRoute, DeviceError> {
        if self != Self::Native && has_cublas {
            return Ok(GemmRoute::Cublas);
        }
        if self == Self::Cublas {
            return Err(DeviceError::Unavailable(
                "requested cuBLAS GEMM is not loaded".into(),
            ));
        }
        if types == [GemmDataType::F32; 3] {
            return Ok(GemmRoute::NativeF32);
        }
        if has_native_mma
            && ops == [GemmOp::NoTrans, GemmOp::Trans]
            && matches!(types[0], GemmDataType::F16 | GemmDataType::BF16)
            && types[0] == types[1]
            && types[2] == GemmDataType::F32
        {
            return Ok(GemmRoute::NativeMma);
        }
        Err(DeviceError::Unavailable(
            "native GEMM requires F32 throughout, or sm_80+ matching F16/BF16 NT inputs with F32 output; this layout/precision requires cuBLAS".into(),
        ))
    }
}

/// Validate native ABI dimensions and arithmetic before submitting work.
/// Raw pointers are still caller-owned: this checks representability and alignment,
/// not that the spans are live CUDA allocations of sufficient size or non-overlapping.
pub(crate) fn native_dimensions(
    shape: [usize; 3],
    pointers: [u64; 3],
    tile: u32,
    operand_bytes: u64,
) -> Result<[u32; 3], DeviceError> {
    let bad = |msg: &str| DeviceError::BackendFailure(format!("native GEMM {msg}"));
    // The CUDA ABI is u32, but the K loop advances in whole tiles. The i32
    // limit additionally matches the vendor ABI and prevents padding wraparound.
    let mut dims = [0; 3];
    for (out, dim) in dims.iter_mut().zip(shape) {
        *out = i32::try_from(dim).map_err(|_| bad("dimension exceeds i32::MAX"))? as u32;
    }
    let [m, n, k] = dims;
    // CUDA gridDim.y is limited to 65535.
    if m.div_ceil(tile) > 65_535 {
        return Err(bad("row dimension exceeds grid-y limit"));
    }
    if m == 0 || n == 0 {
        return Ok(dims);
    }
    for (ptr, (rows, cols, width)) in
        pointers
            .into_iter()
            .zip([(m, k, operand_bytes), (n, k, operand_bytes), (m, n, 4)])
    {
        let span = u64::from(rows)
            .checked_mul(u64::from(cols))
            .and_then(|v| v.checked_mul(width))
            .ok_or_else(|| bad("byte extent overflows u64"))?;
        if span != 0
            && (ptr == 0 || !ptr.is_multiple_of(width) || ptr.checked_add(span - 1).is_none())
        {
            return Err(bad("null, misaligned, or overflowing address extent"));
        }
    }
    Ok(dims)
}
/// Emits the Ampere `sm_80` PTX 7.1 module for experimental `NcNativeGemm` (`BF16` & `FP16` `NT`).
#[must_use]
pub fn build_sm80_native_gemm_ptx() -> String {
    build_sm80_native_gemm_variant(false, false)
}

/// Experimental alternate shared-to-register staging for the same NT tile.
/// The legacy module is separate and remains the default native implementation.
#[must_use]
pub fn build_sm80_native_gemm_ldmatrix_ptx() -> String {
    build_sm80_native_gemm_variant(true, false)
}

/// Experimental wider-N CTA: 32 rows, 64 columns, K tile 16. The same
/// LDMATRIX fragments are used, but A staging is shared across four N warps.
#[must_use]
pub fn build_sm80_native_gemm_wide_n_ptx() -> String {
    build_sm80_native_gemm_variant(true, true)
}

fn build_sm80_native_gemm_variant(ldmatrix: bool, wide_n: bool) -> String {
    let mut s = String::with_capacity(14_000);
    s.push_str(".version 7.1\n.target sm_80\n.address_size 64\n\n");
    let entries = if wide_n {
        [
            ("nc_native_gemm_nt_bf16_wide_n", "bf16"),
            ("nc_native_gemm_nt_f16_wide_n", "f16"),
        ]
    } else if ldmatrix {
        [
            ("nc_native_gemm_nt_bf16_ldmatrix", "bf16"),
            ("nc_native_gemm_nt_f16_ldmatrix", "f16"),
        ]
    } else {
        [
            ("nc_native_gemm_nt_bf16_mma", "bf16"),
            ("nc_native_gemm_nt_f16_mma", "f16"),
        ]
    };
    // Keep both existing narrow variants' PTX unchanged by supplying their
    // original exact text when wide_n is false.
    let b_shared = if wide_n {
        "    .shared .align 16 .u16 sB[1024]; // 64 x 16\n"
    } else {
        "    .shared .align 16 .u16 sB[512]; // 32 x 16\n"
    };
    let warp_map = if wide_n {
        r#"    shr.u32 %wm, %warp, 2;      // 0 or 1 (16 rows each)
    and.b32 %wn, %warp, 3;      // 0..3 (16 cols each)
    mov.u32 %bm, %ctaid.y; shl.b32 %bm, %bm, 5; // tile row base (32)
    mov.u32 %bn, %ctaid.x; shl.b32 %bn, %bn, 6; // tile col base (64)
"#
    } else {
        r#"    shr.u32 %wm, %warp, 1;      // 0 or 1 (16 rows each)
    and.b32 %wn, %warp, 1;      // 0 or 1 (16 cols each)
    mov.u32 %bm, %ctaid.y; shl.b32 %bm, %bm, 5; // tile row base (32)
    mov.u32 %bn, %ctaid.x; shl.b32 %bn, %bn, 5; // tile col base (32)
"#
    };
    let vector_a_guard = if wide_n {
        "    setp.ge.u32 %p4, %rtid, 128;\n    @%p4 bra L_NG_VA_DONE;\n"
    } else {
        ""
    };
    let vector_a_done = if wide_n { "L_NG_VA_DONE:\n" } else { "" };
    let scalar_comment = if wide_n {
        "    // 256 threads cover B's 1024 elements in four rounds; only sidx<512 stages A."
    } else {
        "    // Cooperatively load sA[32x16] and sB[32x16]: 128 threads x 4 elems = 512 elems each!"
    };
    let scalar_indices = if wide_n {
        "    shl.b32 %sidx, %i, 8; add.u32 %sidx, %sidx, %rtid; // 0..1023\n    shr.u32 %ld_r, %sidx, 4;    // 0..63"
    } else {
        "    shl.b32 %sidx, %i, 7; add.u32 %sidx, %sidx, %rtid; // 0..511\n    shr.u32 %ld_r, %sidx, 4;    // 0..31"
    };
    let scalar_a_guard = if wide_n {
        "    setp.ge.u32 %p4, %sidx, 512;\n    @%p4 bra L_NG_SA_DONE;\n"
    } else {
        ""
    };
    let scalar_a_done = if wide_n { "L_NG_SA_DONE:\n" } else { "" };
    let address_regs = if ldmatrix {
        "    .reg .u64 %rd_la, %rd_lb0, %rd_lb1;\n"
    } else {
        ""
    };
    let address_setup = if ldmatrix {
        r#"    // Invariant shared addresses for collective 8x8 matrix loads.
    // A subtiles in order (row,col) = (0,0),(8,0),(0,8),(8,8).
    and.b32 %r0, %lane, 15;
    shl.b32 %u0, %wm, 4; add.u32 %r0, %r0, %u0;
    shr.u32 %c0, %lane, 4; shl.b32 %c0, %c0, 3;
    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c0;
    mul.wide.u32 %off, %sidx, 2; add.u64 %rd_la, %rd_sa, %off;
    // B is stored row-major [N,K]. x2 loads its two K subtiles
    // directly into the col-major MMA register order, without .trans.
    // All lanes supply valid aligned addresses (first 16 are consumed).
    and.b32 %r0, %lane, 7;
    shl.b32 %u0, %wn, 4; add.u32 %r0, %r0, %u0;
    shr.u32 %c0, %lane, 3; and.b32 %c0, %c0, 1; shl.b32 %c0, %c0, 3;
    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c0;
    mul.wide.u32 %off, %sidx, 2; add.u64 %rd_lb0, %rd_sb, %off;
    add.u64 %rd_lb1, %rd_lb0, 256; // second eight-row B subtile
"#
    } else {
        ""
    };

    for (name, mma_ty) in entries {
        s.push_str(&format!(
            r#".visible .entry {name}(
    .param .u64 p_c, .param .u64 p_a, .param .u64 p_b,
    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k,
    .param .f32 p_alpha, .param .f32 p_beta
) {{
    .shared .align 16 .u16 sA[512]; // 32 x 16
{b_shared}    .reg .pred %p<7>;
    .reg .u16 %h0, %h1;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1;
    .reg .u32 %rtid, %lane, %warp, %wm, %wn, %bm, %bn, %m, %n, %k, %kk;
    .reg .u32 %ld_r, %ld_c, %gr, %gc, %i, %r0, %r1, %c0, %c1, %gid, %t4, %sidx, %u0;
    .reg .u64 %rd_c, %rd_a, %rd_b, %rd_sa, %rd_sb, %off, %addr;
    .reg .b64 %va, %vb, %mask;
{address_regs}    .reg .f32 %alpha, %beta, %old, %val;
    .reg .f32 %d0, %d1, %d2, %d3, %e0, %e1, %e2, %e3;

    ld.param.u64 %rd_c, [p_c]; ld.param.u64 %rd_a, [p_a]; ld.param.u64 %rd_b, [p_b];
    ld.param.u32 %m, [p_m]; ld.param.u32 %n, [p_n]; ld.param.u32 %k, [p_k];
    ld.param.f32 %alpha, [p_alpha]; ld.param.f32 %beta, [p_beta];

    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
{warp_map}
    mov.u64 %rd_sa, sA;
    mov.u64 %rd_sb, sB;
    mov.f32 %d0, 0f00000000; mov.f32 %d1, 0f00000000; mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;
    mov.f32 %e0, 0f00000000; mov.f32 %e1, 0f00000000; mov.f32 %e2, 0f00000000; mov.f32 %e3, 0f00000000;

    shr.u32 %gid, %lane, 2;     // 0..7
    and.b32 %t4, %lane, 3;      // 0..3

    // Vector staging is legal only for full K tiles and naturally 8-byte
    // aligned rows. This uniform predicate is invariant across all K slices.
    or.b64 %mask, %rd_a, %rd_b;
    and.b64 %mask, %mask, 7;
    setp.eq.u64 %p6, %mask, 0;
    and.b32 %u0, %k, 15;
    setp.eq.and.u32 %p6, %u0, 0, %p6;
{address_setup}    mov.u32 %kk, 0;
L_NG_K:
    setp.ge.u32 %p0, %kk, %k;
    @%p0 bra L_NG_STORE;

    @!%p6 bra L_NG_SCALAR;
    // Each lane loads one contiguous four-half (8-byte) packet instead of
    // four u16 loads and stores. Four adjacent lanes cover a full row.
    shr.u32 %ld_r, %rtid, 2;
    and.b32 %ld_c, %rtid, 3;
    shl.b32 %ld_c, %ld_c, 2;
    add.u32 %gc, %kk, %ld_c;

{vector_a_guard}    add.u32 %gr, %bm, %ld_r;
    setp.lt.u32 %p2, %gr, %m;
    mov.b64 %va, 0;
    @!%p2 bra L_NG_VA_ST;
    mul.wide.u32 %off, %gr, %k; cvt.u64.u32 %addr, %gc; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %rd_a, %off; ld.global.u64 %va, [%addr];
L_NG_VA_ST:
    mul.wide.u32 %off, %rtid, 8; add.u64 %addr, %rd_sa, %off; st.shared.u64 [%addr], %va;
{vector_a_done}
    add.u32 %gr, %bn, %ld_r;
    setp.lt.u32 %p3, %gr, %n;
    mov.b64 %vb, 0;
    @!%p3 bra L_NG_VB_ST;
    mul.wide.u32 %off, %gr, %k; cvt.u64.u32 %addr, %gc; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %rd_b, %off; ld.global.u64 %vb, [%addr];
L_NG_VB_ST:
    mul.wide.u32 %off, %rtid, 8; add.u64 %addr, %rd_sb, %off; st.shared.u64 [%addr], %vb;
    bra L_NG_LD_END;
L_NG_SCALAR:
{scalar_comment}
    mov.u32 %i, 0;
L_NG_LD:
    setp.ge.u32 %p1, %i, 4;
    @%p1 bra L_NG_LD_END;
{scalar_indices}
    and.b32 %ld_c, %sidx, 15;   // 0..15

    // Load A[bm + ld_r, kk + ld_c]
    add.u32 %gr, %bm, %ld_r;
    add.u32 %gc, %kk, %ld_c;
{scalar_a_guard}    setp.lt.u32 %p2, %gr, %m;
    setp.lt.and.u32 %p2, %gc, %k, %p2;
    mov.u16 %h0, 0;
    @!%p2 bra L_NG_SA_ST;
    mul.wide.u32 %off, %gr, %k; cvt.u64.u32 %addr, %gc; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %rd_a, %off; ld.global.u16 %h0, [%addr];
L_NG_SA_ST:
    mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sa, %off; st.shared.u16 [%addr], %h0;
{scalar_a_done}
    // Load B[bn + ld_r, kk + ld_c] (B is [N, K] row-major -> transposed B^T in MMA!)
    add.u32 %gr, %bn, %ld_r;
    setp.lt.u32 %p3, %gr, %n;
    setp.lt.and.u32 %p3, %gc, %k, %p3;
    mov.u16 %h1, 0;
    @!%p3 bra L_NG_SB_ST;
    mul.wide.u32 %off, %gr, %k; cvt.u64.u32 %addr, %gc; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %rd_b, %off; ld.global.u16 %h1, [%addr];
L_NG_SB_ST:
    mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sb, %off; st.shared.u16 [%addr], %h1;

    add.u32 %i, %i, 1;
    bra L_NG_LD;
L_NG_LD_END:
    bar.sync 0;

"#
        ));
        if ldmatrix {
            s.push_str(&format!(
                r#"    // Warp collective loads: same register fragments and MMA issue order.
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%rd_la];
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%rd_lb0];
    mma.sync.aligned.m16n8k16.row.col.f32.{mma_ty}.{mma_ty}.f32
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%rd_lb1];
    mma.sync.aligned.m16n8k16.row.col.f32.{mma_ty}.{mma_ty}.f32
        {{%e0, %e1, %e2, %e3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%e0, %e1, %e2, %e3}};
"#
            ));
        } else {
            s.push_str(&format!(
                r#"    // Each MMA register is a pair of adjacent 16-bit elements. Shared tile bases
    // are 16-byte aligned, rows are 32 bytes, and lane columns are always even,
    // so one naturally aligned 32-bit load gives the same little-endian packing.
    // Load warp A fragment (16x16 from sA[wm*16 .. +16, 0..16])
    // m16n8k16 row-major A fragment mapping:
    //   a0 = (r=gid,     c=2*t4,     2*t4+1)
    //   a1 = (r=gid+8,   c=2*t4,     2*t4+1)
    //   a2 = (r=gid,     c=2*t4+8,   2*t4+9)
    //   a3 = (r=gid+8,   c=2*t4+8,   2*t4+9)
    shl.b32 %r0, %wm, 4; add.u32 %r0, %r0, %gid;
    add.u32 %r1, %r0, 8;
    shl.b32 %c0, %t4, 1;
    add.u32 %c1, %c0, 8;

    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c0; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sa, %off;
    ld.shared.b32 %a0, [%addr];

    shl.b32 %sidx, %r1, 4; add.u32 %sidx, %sidx, %c0; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sa, %off;
    ld.shared.b32 %a1, [%addr];

    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c1; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sa, %off;
    ld.shared.b32 %a2, [%addr];

    shl.b32 %sidx, %r1, 4; add.u32 %sidx, %sidx, %c1; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sa, %off;
    ld.shared.b32 %a3, [%addr];

    // MMA #1: columns wn*16 + 0..8 -> d0..d3
    shl.b32 %r0, %wn, 4; add.u32 %r0, %r0, %gid;
    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c0; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sb, %off;
    ld.shared.b32 %b0, [%addr];

    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c1; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sb, %off;
    ld.shared.b32 %b1, [%addr];

    mma.sync.aligned.m16n8k16.row.col.f32.{mma_ty}.{mma_ty}.f32
        {{%d0, %d1, %d2, %d3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%d0, %d1, %d2, %d3}};

    // MMA #2: columns wn*16 + 8..16 -> e0..e3
    add.u32 %r0, %r0, 8;
    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c0; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sb, %off;
    ld.shared.b32 %b0, [%addr];

    shl.b32 %sidx, %r0, 4; add.u32 %sidx, %sidx, %c1; mul.wide.u32 %off, %sidx, 2; add.u64 %addr, %rd_sb, %off;
    ld.shared.b32 %b1, [%addr];

    mma.sync.aligned.m16n8k16.row.col.f32.{mma_ty}.{mma_ty}.f32
        {{%e0, %e1, %e2, %e3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%e0, %e1, %e2, %e3}};
"#
            ));
        }
        s.push_str(
            r#"
    bar.sync 0;
    add.u32 %kk, %kk, 16;
    bra L_NG_K;

L_NG_STORE:
    // Epilogue: C[r, c] = alpha * acc + (beta != 0 ? beta * C[r, c] : 0)
    setp.ne.f32 %p5, %beta, 0f00000000;
    shl.b32 %r0, %wm, 4; add.u32 %r0, %r0, %gid; add.u32 %r0, %r0, %bm;
    add.u32 %r1, %r0, 8;
    shl.b32 %c0, %wn, 4; shl.b32 %u0, %t4, 1; add.u32 %c0, %c0, %u0; add.u32 %c0, %c0, %bn;
    add.u32 %c1, %c0, 8;
"#,
        );

        // Emit clean guarded stores for all 8 output accumulators per thread (d0..d3, e0..e3)
        let stores = [
            ("%r0", "%c0", 0u32, "%d0", "D0"),
            ("%r0", "%c0", 1u32, "%d1", "D1"),
            ("%r1", "%c0", 0u32, "%d2", "D2"),
            ("%r1", "%c0", 1u32, "%d3", "D3"),
            ("%r0", "%c1", 0u32, "%e0", "E0"),
            ("%r0", "%c1", 1u32, "%e1", "E1"),
            ("%r1", "%c1", 0u32, "%e2", "E2"),
            ("%r1", "%c1", 1u32, "%e3", "E3"),
        ];
        for (rreg, creg, coff, acc, tag) in stores {
            s.push_str(&format!(
                "    add.u32 %gc, {creg}, {coff};\n\
                     setp.lt.u32 %p1, {rreg}, %m;\n\
                     setp.lt.and.u32 %p1, %gc, %n, %p1;\n\
                     @!%p1 bra L_NG_SKIP_{tag};\n\
                     mul.wide.u32 %off, {rreg}, %n; cvt.u64.u32 %addr, %gc; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;\n\
                     add.u64 %addr, %rd_c, %off;\n\
                     mul.f32 %val, {acc}, %alpha;\n\
                     @!%p5 bra L_NG_WB_{tag};\n\
                     ld.global.f32 %old, [%addr];\n\
                     fma.rn.f32 %val, %old, %beta, %val;\n\
                 L_NG_WB_{tag}:\n\
                     st.global.f32 [%addr], %val;\n\
                 L_NG_SKIP_{tag}:\n"
            ));
        }
        s.push_str("    ret;\n}\n\n");
    }

    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_resolution_prefers_vendor_and_fails_closed() {
        let nt = [GemmOp::NoTrans, GemmOp::Trans];
        let nn = [GemmOp::NoTrans, GemmOp::NoTrans];
        for half in [GemmDataType::BF16, GemmDataType::F16] {
            let types = [half, half, GemmDataType::F32];
            assert_eq!(
                GemmBackend::Auto.resolve(true, true, nt, types).unwrap(),
                GemmRoute::Cublas
            );
            assert_eq!(
                GemmBackend::Auto.resolve(false, true, nt, types).unwrap(),
                GemmRoute::NativeMma
            );
            assert_eq!(
                GemmBackend::Native.resolve(true, true, nt, types).unwrap(),
                GemmRoute::NativeMma
            );
            assert!(GemmBackend::Cublas.resolve(false, true, nt, types).is_err());
            assert!(GemmBackend::Native.resolve(true, false, nt, types).is_err());
            assert!(GemmBackend::Auto.resolve(false, true, nn, types).is_err());
            assert!(
                GemmBackend::Native
                    .resolve(true, true, nt, [half; 3])
                    .is_err()
            );
        }
        let f32_types = [GemmDataType::F32; 3];
        assert_eq!(
            GemmBackend::Auto
                .resolve(false, false, nn, f32_types)
                .unwrap(),
            GemmRoute::NativeF32
        );
        assert_eq!(
            GemmBackend::Auto
                .resolve(true, true, nn, f32_types)
                .unwrap(),
            GemmRoute::Cublas
        );
        assert_eq!(
            GemmBackend::Native
                .resolve(true, true, nn, f32_types)
                .unwrap(),
            GemmRoute::NativeF32
        );
        assert!(
            GemmBackend::Native
                .resolve(
                    true,
                    true,
                    nt,
                    [GemmDataType::F16, GemmDataType::BF16, GemmDataType::F32]
                )
                .is_err()
        );
    }

    #[test]
    fn native_gemm_extent_and_alignment_refuse_before_submission() {
        let addr = [0x1000, 0x2000, 0x3000];
        let max_rows = 65535 * 32;
        assert_eq!(
            native_dimensions([53, 67, 79], addr, 32, 2).unwrap(),
            [53, 67, 79]
        );
        assert!(native_dimensions([max_rows, 1, 16], addr, 32, 2).is_ok());
        assert!(native_dimensions([max_rows + 1, 1, 16], addr, 32, 2).is_err());
        assert!(native_dimensions([65535 * 16 + 1, 1, 16], addr, 16, 4).is_err());
        assert!(native_dimensions([1, 2, i32::MAX as usize + 1], addr, 32, 2).is_err());
        assert!(native_dimensions([1, 2, usize::MAX], addr, 32, 2).is_err());
        assert!(native_dimensions([1, 2, 1], [1, addr[1], addr[2]], 32, 2).is_err());
        assert!(native_dimensions([1, 2, 1], [0, addr[1], addr[2]], 32, 2).is_err());
        assert!(native_dimensions([1, 2, 1], [addr[0], addr[1], 0x3002], 32, 2).is_err());
        assert!(native_dimensions([2, 2, 16], [u64::MAX - 1, addr[1], addr[2]], 32, 2).is_err());
        assert!(native_dimensions([1, 2, 0], [0, 0, addr[2]], 32, 2).is_ok());
        assert!(native_dimensions([0, 2, 1], [0; 3], 32, 2).is_ok());
    }

    #[test]
    fn vector_staging_loads_each_tile_element_once_and_aligned() {
        let mut coverage = [0u32; 512];
        for lane in 0..128 {
            let row = lane / 4;
            let col = (lane % 4) * 4;
            let index = row * 16 + col;
            assert_eq!(index * 2, lane * 8);
            for count in &mut coverage[index..index + 4] {
                *count += 1;
            }
        }
        assert!(coverage.iter().all(|&count| count == 1));
    }

    #[test]
    fn native_mma_fragment_loads_are_aligned_inside_tiles() {
        for warp in 0..4 {
            for lane in 0..32 {
                for base in [16 * (warp / 2), 16 * (warp % 2)] {
                    for row in [base + lane / 4, base + lane / 4 + 8] {
                        for col in [2 * (lane % 4), 2 * (lane % 4) + 8] {
                            let byte = 2 * (16 * row + col);
                            assert_eq!(byte % 4, 0);
                            assert!(byte + 4 <= 32 * 16 * 2);
                        }
                    }
                }
            }
        }
        let ptx = build_sm80_native_gemm_ptx();
        // Eight packed operand loads per K tile, in both BF16 and FP16 entries.
        assert_eq!(ptx.matches("ld.shared.b32 ").count(), 16);
        assert!(!ptx.contains("ld.shared.u16"));
    }
}
