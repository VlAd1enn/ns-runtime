//! Memory-Efficient SRAM-Tiled Online-Softmax Attention PTX Codegen (`v0.15.0` — Spec §07).
//!
//! Pure-Rust PTX generator producing:
//! 1. **Universal `sm_70` helpers & FP32 SRAM-Tiled Attention (`Br=32, Bc=32`, `hd ∈ {32, 64, 128}`)**
//!    - Zero `[B, H, S, S]` global memory (`O(S)` extra workspace only).
//!    - Causal tile skipping, arbitrary sequence lengths, MHA/GQA/MQA, optional `kv_lens` padding mask.
//! 2. **Ampere `sm_80` Tensor-Core MMA SRAM-Tiled Online-Softmax Attention (`BF16` & `FP16`, `hd ∈ {32, 64, 128}`)**
//!    - Forward (`Br=64, Bc=32`, 4 warps = 128 threads): `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32`
//!      for both `S = Q @ K^T` and `O += P @ V`, register-resident online softmax (2 warp shuffles,
//!      zero shared-memory softmax round-trip), direct BSHD input/output (zero layout transposes),
//!      `ld.global.v4.u32` vectorized 128-bit K/V loads, `+8` shared-memory bank-conflict padding.
//!    - Backward (`Br=32, Bc=32`, 2 warps = 64 threads): All 5 backward matmuls (`Q@K^T`, `dO@V^T`,
//!      `dS@K`, `P^T@dO`, `dS^T@Q`) on Ampere Tensor Cores with KV-outer causal tile skipping,
//!      register-accumulated `dK`/`dV`, and exact FP32 accumulation for `dQ`/`dK`/`dV` (native GQA!).

use std::fmt::Write as _;

/// Half precision mode for Ampere MMA codegen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmaHalf {
    Bf16,
    Fp16,
}

impl MmaHalf {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "f16",
        }
    }

    const fn ptx_ty(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "f16",
        }
    }
}

/// Generates the universal `sm_70` PTX 7.0 module containing:
/// - `nc_attn_row_d_bshd_u16`
/// - `nc_attn_row_d_bshd_f32`
/// - `nc_tiled_attn_fwd_f32_hd{32,64,128}`
/// - `nc_tiled_attn_bwd_f32_hd{32,64,128}`
#[must_use]
pub fn build_sm70_flash_v2_ptx() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(
        r#".version 7.0
.target sm_70
.address_size 64

// 1. Direct BSHD Row D = sum_d O[b,s,h,d] * dO[b,s,h,d] for BF16 (mode=1) / FP16 (mode=2)
// Grid: (seq, bsz * nh, 1), Block: (32, 1, 1)
.visible .entry nc_attn_row_d_bshd_u16(
    .param .u64 p_d_f32,
    .param .u64 p_o,
    .param .u64 p_do,
    .param .u32 p_seq,
    .param .u32 p_nh,
    .param .u32 p_hd,
    .param .u32 p_mode
) {
    .reg .pred %p_loop, %p_bf16, %p_lane0;
    .reg .b16 %h1, %h2;
    .reg .u32 %lane, %s_idx, %bh, %seq, %nh, %hd, %mode, %b, %h, %tok, %d, %u1, %u2;
    .reg .u64 %rd_d, %rd_o, %rd_do, %base_h, %off, %a1, %a2;
    .reg .f32 %acc, %v1, %v2, %tmp;

    ld.param.u64 %rd_d, [p_d_f32];
    ld.param.u64 %rd_o, [p_o];
    ld.param.u64 %rd_do, [p_do];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %lane, %tid.x;
    mov.u32 %s_idx, %ctaid.x;
    mov.u32 %bh, %ctaid.y;
    div.u32 %b, %bh, %nh;
    rem.u32 %h, %bh, %nh;
    mad.lo.u32 %tok, %b, %seq, %s_idx;
    mad.lo.u32 %tok, %tok, %nh, %h;
    mul.wide.u32 %base_h, %tok, %hd;

    setp.eq.u32 %p_bf16, %mode, 1;
    mov.f32 %acc, 0f00000000;
    mov.u32 %d, %lane;
L_RD_U16:
    setp.ge.u32 %p_loop, %d, %hd;
    @%p_loop bra L_RD_U16_RED;
    cvt.u64.u32 %off, %d;
    add.u64 %off, %base_h, %off;
    shl.b64 %off, %off, 1;
    add.u64 %a1, %rd_o, %off;
    add.u64 %a2, %rd_do, %off;
    ld.global.b16 %h1, [%a1];
    ld.global.b16 %h2, [%a2];
    @%p_bf16 bra L_RD_BF16;
    cvt.f32.f16 %v1, %h1;
    cvt.f32.f16 %v2, %h2;
    bra L_RD_FMA;
L_RD_BF16:
    mov.b32 %u1, {%h1, %h1}; shr.u32 %u1, %u1, 16; shl.b32 %u1, %u1, 16; mov.b32 %v1, %u1;
    mov.b32 %u2, {%h2, %h2}; shr.u32 %u2, %u2, 16; shl.b32 %u2, %u2, 16; mov.b32 %v2, %u2;
L_RD_FMA:
    fma.rn.f32 %acc, %v1, %v2, %acc;
    add.u32 %d, %d, 32;
    bra L_RD_U16;
L_RD_U16_RED:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p_lane0, %lane, 0;
    @!%p_lane0 bra L_RD_U16_DONE;
    mad.lo.u32 %tok, %bh, %seq, %s_idx;
    mul.wide.u32 %off, %tok, 4;
    add.u64 %a1, %rd_d, %off;
    st.global.f32 [%a1], %acc;
L_RD_U16_DONE:
    ret;
}

// 2. Direct BSHD Row D = sum_d O[b,s,h,d] * dO[b,s,h,d] for FP32
// Grid: (seq, bsz * nh, 1), Block: (32, 1, 1)
.visible .entry nc_attn_row_d_bshd_f32(
    .param .u64 p_d_f32,
    .param .u64 p_o,
    .param .u64 p_do,
    .param .u32 p_seq,
    .param .u32 p_nh,
    .param .u32 p_hd
) {
    .reg .pred %p_loop, %p_lane0;
    .reg .u32 %lane, %s_idx, %bh, %seq, %nh, %hd, %b, %h, %tok, %d;
    .reg .u64 %rd_d, %rd_o, %rd_do, %base_f, %off, %a1, %a2;
    .reg .f32 %acc, %v1, %v2, %tmp;

    ld.param.u64 %rd_d, [p_d_f32];
    ld.param.u64 %rd_o, [p_o];
    ld.param.u64 %rd_do, [p_do];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %hd, [p_hd];

    mov.u32 %lane, %tid.x;
    mov.u32 %s_idx, %ctaid.x;
    mov.u32 %bh, %ctaid.y;
    div.u32 %b, %bh, %nh;
    rem.u32 %h, %bh, %nh;
    mad.lo.u32 %tok, %b, %seq, %s_idx;
    mad.lo.u32 %tok, %tok, %nh, %h;
    mul.wide.u32 %base_f, %tok, %hd;

    mov.f32 %acc, 0f00000000;
    mov.u32 %d, %lane;
L_RD_F32:
    setp.ge.u32 %p_loop, %d, %hd;
    @%p_loop bra L_RD_F32_RED;
    cvt.u64.u32 %off, %d;
    add.u64 %off, %base_f, %off;
    shl.b64 %off, %off, 2;
    add.u64 %a1, %rd_o, %off;
    add.u64 %a2, %rd_do, %off;
    ld.global.f32 %v1, [%a1];
    ld.global.f32 %v2, [%a2];
    fma.rn.f32 %acc, %v1, %v2, %acc;
    add.u32 %d, %d, 32;
    bra L_RD_F32;
L_RD_F32_RED:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p_lane0, %lane, 0;
    @!%p_lane0 bra L_RD_F32_DONE;
    mad.lo.u32 %tok, %bh, %seq, %s_idx;
    mul.wide.u32 %off, %tok, 4;
    add.u64 %a1, %rd_d, %off;
    st.global.f32 [%a1], %acc;
L_RD_F32_DONE:
    ret;
}
"#,
    );

    for &hd in &[32usize, 64, 128] {
        emit_sm70_tiled_fwd_f32(&mut s, hd);
        emit_sm70_tiled_bwd_f32(&mut s, hd);
    }
    s
}

/// Emits a universal `sm_70` FP32 SRAM-Tiled Online-Softmax Attention Forward kernel for `hd ∈ {32, 64, 128}`.
/// Block: 128 threads (`Br=32` rows × `4` lanes/row), `Bc=32` KV tile in shared memory.
fn emit_sm70_tiled_fwd_f32(out: &mut String, hd: usize) {
    let per_lane = hd / 4; // 8, 16, or 32 f32 regs per thread
    let s_stride = hd + 1;
    let s_bytes = 32 * s_stride * 4;
    let neg_big = format!("0f{:08x}", (-1.0e30_f32).to_bits());
    let log2e = format!("0f{:08x}", std::f32::consts::LOG2_E.to_bits());
    let ln2 = format!("0f{:08x}", std::f32::consts::LN_2.to_bits());

    let _ = writeln!(
        out,
        r#"
.visible .entry nc_tiled_attn_fwd_f32_hd{hd}(
    .param .u64 p_o,
    .param .u64 p_lse,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_kv_lens,
    .param .u32 p_bsz,
    .param .u32 p_seq,
    .param .u32 p_nh,
    .param .u32 p_nkv,
    .param .f32 p_scale,
    .param .u32 p_causal
) {{
    .shared .align 16 .b8 smem_k[{s_bytes}];
    .shared .align 16 .b8 smem_v[{s_bytes}];
    .reg .pred %p0, %p_rvalid, %p_causal, %p_kvalid, %p_mask, %p_has_lens, %p_pos_l;
    .reg .u32 %rtid, %r_loc, %l4, %q_start, %r_glob, %bh, %b, %hq, %hkv, %groups;
    .reg .u32 %seq, %nh, %nkv, %causal, %eff_len, %k_limit, %j0, %kc, %j_glob, %tok, %idx, %d;
    .reg .u64 %rd_o, %rd_lse, %rd_q, %rd_k, %rd_v, %rd_lens, %sk, %sv, %off, %addr, %saddr;
    .reg .f32 %scale, %scale_l2, %m, %l, %m_new, %alpha, %score, %prob, %tmp, %kv, %vv, %inv_l, %lg, %lse_v;"#
    );
    let _ = write!(out, "    .reg .f32 ");
    for i in 0..per_lane {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "%q{i}, %o{i}");
    }
    out.push_str(";\n");

    let _ = writeln!(
        out,
        r#"
    ld.param.u64 %rd_o, [p_o];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_lens, [p_kv_lens];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %causal, [p_causal];

    mov.u32 %rtid, %tid.x;
    shr.u32 %r_loc, %rtid, 2;
    and.b32 %l4, %rtid, 3;
    mov.u32 %q_start, %ctaid.x;
    shl.b32 %q_start, %q_start, 5;
    add.u32 %r_glob, %q_start, %r_loc;
    mov.u32 %bh, %ctaid.y;
    div.u32 %b, %bh, %nh;
    rem.u32 %hq, %bh, %nh;
    div.u32 %groups, %nh, %nkv;
    div.u32 %hkv, %hq, %groups;

    // Effective length with optional padding mask
    mov.u32 %eff_len, %seq;
    setp.ne.u64 %p_has_lens, %rd_lens, 0;
    @!%p_has_lens bra L_F32_NO_LENS_{hd};
    mul.wide.u32 %off, %b, 4;
    add.u64 %addr, %rd_lens, %off;
    ld.global.u32 %idx, [%addr];
    min.u32 %eff_len, %eff_len, %idx;
L_F32_NO_LENS_{hd}:
    mov.u32 %k_limit, %eff_len;
    setp.ne.u32 %p_causal, %causal, 0;
    @!%p_causal bra L_F32_NOC_{hd};
    add.u32 %idx, %q_start, 32;
    min.u32 %k_limit, %k_limit, %idx;
L_F32_NOC_{hd}:
    mul.f32 %scale_l2, %scale, {log2e};
    setp.lt.u32 %p_rvalid, %r_glob, %seq;

    // Load Q[b, r_glob, hq, d] into registers and zero O
    mad.lo.u32 %tok, %b, %seq, %r_glob;
    mad.lo.u32 %tok, %tok, %nh, %hq;
    mul.wide.u32 %off, %tok, {hd_bytes};
    add.u64 %addr, %rd_q, %off;"#,
        hd_bytes = hd * 4
    );

    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mov.f32 %q{i}, 0f00000000; mov.f32 %o{i}, 0f00000000;"
        );
    }
    let _ = writeln!(out, "    @!%p_rvalid bra L_F32_QDONE_{hd};");
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %d, {i}, 4, %l4; mul.wide.u32 %off, %d, 4; add.u64 %saddr, %addr, %off; ld.global.f32 %q{i}, [%saddr];"
        );
    }
    let _ = writeln!(
        out,
        r#"L_F32_QDONE_{hd}:
    mov.f32 %m, {neg_big};
    mov.f32 %l, 0f00000000;
    mov.u64 %sk, smem_k;
    mov.u64 %sv, smem_v;
    mov.u32 %j0, 0;

L_F32_KVLOOP_{hd}:
    setp.ge.u32 %p0, %j0, %k_limit;
    @%p0 bra L_F32_EPILOGUE_{hd};

    // Cooperative load K[j0..j0+32] and V[j0..j0+32]: r_loc = row 0..31, l4 = stripe 0..3
    add.u32 %j_glob, %j0, %r_loc;
    setp.lt.u32 %p_kvalid, %j_glob, %eff_len;
    mad.lo.u32 %tok, %b, %seq, %j_glob;
    mad.lo.u32 %tok, %tok, %nkv, %hkv;
    mul.wide.u32 %off, %tok, {hd_bytes};"#,
        hd_bytes = hd * 4
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            r#"    mad.lo.u32 %d, {i}, 4, %l4;
    mov.f32 %kv, 0f00000000; mov.f32 %vv, 0f00000000;
    @!%p_kvalid bra L_F32_STKV_{hd}_{i};
    mul.wide.u32 %saddr, %d, 4; add.u64 %saddr, %off, %saddr;
    add.u64 %addr, %rd_k, %saddr; ld.global.f32 %kv, [%addr];
    add.u64 %addr, %rd_v, %saddr; ld.global.f32 %vv, [%addr];
L_F32_STKV_{hd}_{i}:
    mad.lo.u32 %idx, %r_loc, {s_stride}, %d;
    mul.wide.u32 %saddr, %idx, 4;
    add.u64 %addr, %sk, %saddr; st.shared.f32 [%addr], %kv;
    add.u64 %addr, %sv, %saddr; st.shared.f32 [%addr], %vv;"#
        );
    }
    let _ = writeln!(
        out,
        r#"    bar.sync 0;

    // Loop over kc = 0..32 in this KV tile (ALL lanes execute shfl.sync uniformly; mask applied post-shuffle!)
    mov.u32 %kc, 0;
L_F32_KC_{hd}:
    setp.ge.u32 %p0, %kc, 32;
    @%p0 bra L_F32_NEXT_TILE_{hd};
    add.u32 %j_glob, %j0, %kc;
    // Uniform CTA skip when j_glob >= eff_len
    setp.ge.u32 %p_mask, %j_glob, %eff_len;
    @%p_mask bra L_F32_KC_NEXT_{hd};

    mov.f32 %score, 0f00000000;"#
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %d, {i}, 4, %l4; mad.lo.u32 %idx, %kc, {s_stride}, %d; mul.wide.u32 %saddr, %idx, 4; add.u64 %addr, %sk, %saddr; ld.shared.f32 %kv, [%addr]; fma.rn.f32 %score, %q{i}, %kv, %score;"
        );
    }
    let _ = writeln!(
        out,
        r#"    shfl.sync.bfly.b32 %tmp, %score, 1, 31, 0xffffffff; add.f32 %score, %score, %tmp;
    shfl.sync.bfly.b32 %tmp, %score, 2, 31, 0xffffffff; add.f32 %score, %score, %tmp;
    @!%p_causal bra L_F32_UPD_{hd};
    setp.gt.u32 %p_mask, %j_glob, %r_glob;
    @%p_mask bra L_F32_KC_NEXT_{hd};
L_F32_UPD_{hd}:
    mul.f32 %score, %score, %scale_l2;

    max.f32 %m_new, %m, %score;
    sub.f32 %tmp, %m, %m_new;
    ex2.approx.ftz.f32 %alpha, %tmp;
    sub.f32 %tmp, %score, %m_new;
    ex2.approx.ftz.f32 %prob, %tmp;
    fma.rn.f32 %l, %l, %alpha, %prob;
    mov.f32 %m, %m_new;"#
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %d, {i}, 4, %l4; mad.lo.u32 %idx, %kc, {s_stride}, %d; mul.wide.u32 %saddr, %idx, 4; add.u64 %addr, %sv, %saddr; ld.shared.f32 %vv, [%addr]; mul.f32 %o{i}, %o{i}, %alpha; fma.rn.f32 %o{i}, %prob, %vv, %o{i};"
        );
    }
    let _ = writeln!(
        out,
        r#"L_F32_KC_NEXT_{hd}:
    add.u32 %kc, %kc, 1;
    bra L_F32_KC_{hd};

L_F32_NEXT_TILE_{hd}:
    bar.sync 0;
    add.u32 %j0, %j0, 32;
    bra L_F32_KVLOOP_{hd};

L_F32_EPILOGUE_{hd}:
    @!%p_rvalid bra L_F32_DONE_{hd};
    setp.gt.f32 %p_pos_l, %l, 0f00000000;
    mov.f32 %inv_l, 0f00000000;
    @!%p_pos_l bra L_F32_NO_INV_{hd};
    rcp.rn.f32 %inv_l, %l;
L_F32_NO_INV_{hd}:
    mad.lo.u32 %tok, %b, %seq, %r_glob;
    mad.lo.u32 %tok, %tok, %nh, %hq;
    mul.wide.u32 %off, %tok, {hd_bytes};
    add.u64 %addr, %rd_o, %off;"#,
        hd_bytes = hd * 4
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mul.f32 %o{i}, %o{i}, %inv_l; mad.lo.u32 %d, {i}, 4, %l4; mul.wide.u32 %saddr, %d, 4; add.u64 %saddr, %addr, %saddr; st.global.f32 [%saddr], %o{i};"
        );
    }
    let _ = writeln!(
        out,
        r#"    setp.eq.u32 %p0, %l4, 0;
    @!%p0 bra L_F32_DONE_{hd};
    mov.f32 %lse_v, {neg_big};
    @!%p_pos_l bra L_F32_ST_LSE_{hd};
    lg2.approx.ftz.f32 %lg, %l;
    add.f32 %lse_v, %m, %lg;
    mul.f32 %lse_v, %lse_v, {ln2};
L_F32_ST_LSE_{hd}:
    mad.lo.u32 %tok, %bh, %seq, %r_glob;
    mul.wide.u32 %off, %tok, 4;
    add.u64 %addr, %rd_lse, %off;
    st.global.f32 [%addr], %lse_v;
L_F32_DONE_{hd}:
    ret;
}}
"#
    );
}

/// Emits a universal `sm_70` FP32 SRAM-Tiled Attention Backward kernel for `hd ∈ {32, 64, 128}`.
/// Grid: `(ceil(seq/32), bsz * nh, 1)`, Block: 128 threads (`Bc=32` KV rows × 4 lanes/row), `Br=32` Q tile.
fn emit_sm70_tiled_bwd_f32(out: &mut String, hd: usize) {
    let per_lane = hd / 4;
    let s_stride = hd + 1;
    let s_bytes = 32 * s_stride * 4;
    let log2e = format!("0f{:08x}", std::f32::consts::LOG2_E.to_bits());

    let _ = writeln!(
        out,
        r#"
.visible .entry nc_tiled_attn_bwd_f32_hd{hd}(
    .param .u64 p_dq_f32,
    .param .u64 p_dk_f32,
    .param .u64 p_dv_f32,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_do,
    .param .u64 p_lse,
    .param .u64 p_d_vec,
    .param .u64 p_kv_lens,
    .param .u32 p_bsz,
    .param .u32 p_seq,
    .param .u32 p_nh,
    .param .u32 p_nkv,
    .param .f32 p_scale,
    .param .u32 p_causal
) {{
    .shared .align 16 .b8 smem_q[{s_bytes}];
    .shared .align 16 .b8 smem_do[{s_bytes}];
    .shared .align 16 .b8 smem_lse[128];
    .shared .align 16 .b8 smem_d[128];
    .reg .pred %p0, %p_jvalid, %p_qvalid, %p_causal, %p_has_lens, %p_mask;
    .reg .u32 %rtid, %j_loc, %l4, %j0, %j_glob, %bh, %b, %hq, %hkv, %groups;
    .reg .u32 %seq, %nh, %nkv, %causal, %eff_len, %i0, %iq, %r_glob, %tok, %idx, %d;
    .reg .u64 %rd_dq, %rd_dk, %rd_dv, %rd_q, %rd_k, %rd_v, %rd_do, %rd_lse, %rd_d, %rd_lens;
    .reg .u64 %sq, %sdo, %slse, %sd, %off, %addr, %saddr;
    .reg .f32 %scale, %scale_l2, %s_val, %dp_val, %p_val, %ds_val, %lse_v, %d_v, %tmp, %qv, %dov, %dummy;"#
    );
    let _ = write!(out, "    .reg .f32 ");
    for i in 0..per_lane {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "%k{i}, %v{i}, %dk{i}, %dv{i}");
    }
    out.push_str(";\n");

    let _ = writeln!(
        out,
        r#"
    ld.param.u64 %rd_dq, [p_dq_f32];
    ld.param.u64 %rd_dk, [p_dk_f32];
    ld.param.u64 %rd_dv, [p_dv_f32];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_do, [p_do];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u64 %rd_d, [p_d_vec];
    ld.param.u64 %rd_lens, [p_kv_lens];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %causal, [p_causal];

    mov.u32 %rtid, %tid.x;
    shr.u32 %j_loc, %rtid, 2;
    and.b32 %l4, %rtid, 3;
    mov.u32 %j0, %ctaid.x;
    shl.b32 %j0, %j0, 5;
    add.u32 %j_glob, %j0, %j_loc;
    mov.u32 %bh, %ctaid.y;
    div.u32 %b, %bh, %nh;
    rem.u32 %hq, %bh, %nh;
    div.u32 %groups, %nh, %nkv;
    div.u32 %hkv, %hq, %groups;

    mov.u32 %eff_len, %seq;
    setp.ne.u64 %p_has_lens, %rd_lens, 0;
    @!%p_has_lens bra L_BF32_NL_{hd};
    mul.wide.u32 %off, %b, 4; add.u64 %addr, %rd_lens, %off; ld.global.u32 %idx, [%addr];
    min.u32 %eff_len, %eff_len, %idx;
L_BF32_NL_{hd}:
    setp.ge.u32 %p0, %j0, %eff_len;
    @%p0 bra L_BF32_RET_{hd};

    mul.f32 %scale_l2, %scale, {log2e};
    setp.ne.u32 %p_causal, %causal, 0;
    setp.lt.u32 %p_jvalid, %j_glob, %eff_len;

    // Load K, V rows for this KV block into registers; zero dK, dV accumulators
    mad.lo.u32 %tok, %b, %seq, %j_glob;
    mad.lo.u32 %tok, %tok, %nkv, %hkv;
    mul.wide.u32 %off, %tok, {hd_bytes};"#,
        hd_bytes = hd * 4
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mov.f32 %k{i}, 0f00000000; mov.f32 %v{i}, 0f00000000; mov.f32 %dk{i}, 0f00000000; mov.f32 %dv{i}, 0f00000000;"
        );
    }
    let _ = writeln!(out, "    @!%p_jvalid bra L_BF32_KVDONE_{hd};");
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %d, {i}, 4, %l4; mul.wide.u32 %saddr, %d, 4; add.u64 %saddr, %off, %saddr; add.u64 %addr, %rd_k, %saddr; ld.global.f32 %k{i}, [%addr]; add.u64 %addr, %rd_v, %saddr; ld.global.f32 %v{i}, [%addr];"
        );
    }
    let _ = writeln!(
        out,
        r#"L_BF32_KVDONE_{hd}:
    mov.u64 %sq, smem_q;
    mov.u64 %sdo, smem_do;
    mov.u64 %slse, smem_lse;
    mov.u64 %sd, smem_d;

    // Causal skip: start Q tiles at i0 = causal ? j0 : 0
    mov.u32 %i0, 0;
    @%p_causal mov.u32 %i0, %j0;

L_BF32_QLOOP_{hd}:
    setp.ge.u32 %p0, %i0, %seq;
    @%p0 bra L_BF32_EPILOGUE_{hd};

    // Cooperative load Q[i0..i0+32], dO[i0..i0+32], LSE, D
    add.u32 %r_glob, %i0, %j_loc;
    setp.lt.u32 %p_qvalid, %r_glob, %seq;
    mad.lo.u32 %tok, %b, %seq, %r_glob;
    mad.lo.u32 %tok, %tok, %nh, %hq;
    mul.wide.u32 %off, %tok, {hd_bytes};"#,
        hd_bytes = hd * 4
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            r#"    mad.lo.u32 %d, {i}, 4, %l4;
    mov.f32 %qv, 0f00000000; mov.f32 %dov, 0f00000000;
    @!%p_qvalid bra L_BF32_STQ_{hd}_{i};
    mul.wide.u32 %saddr, %d, 4; add.u64 %saddr, %off, %saddr;
    add.u64 %addr, %rd_q, %saddr; ld.global.f32 %qv, [%addr];
    add.u64 %addr, %rd_do, %saddr; ld.global.f32 %dov, [%addr];
L_BF32_STQ_{hd}_{i}:
    mad.lo.u32 %idx, %j_loc, {s_stride}, %d;
    mul.wide.u32 %saddr, %idx, 4;
    add.u64 %addr, %sq, %saddr; st.shared.f32 [%addr], %qv;
    add.u64 %addr, %sdo, %saddr; st.shared.f32 [%addr], %dov;"#
        );
    }
    let _ = writeln!(
        out,
        r#"    setp.eq.u32 %p0, %l4, 0;
    @!%p0 bra L_BF32_SYNC1_{hd};
    mov.f32 %lse_v, 0f00000000; mov.f32 %d_v, 0f00000000;
    @!%p_qvalid bra L_BF32_STLSE_{hd};
    mad.lo.u32 %tok, %bh, %seq, %r_glob;
    mul.wide.u32 %off, %tok, 4;
    add.u64 %addr, %rd_lse, %off; ld.global.f32 %lse_v, [%addr];
    add.u64 %addr, %rd_d, %off; ld.global.f32 %d_v, [%addr];
L_BF32_STLSE_{hd}:
    mul.wide.u32 %saddr, %j_loc, 4;
    add.u64 %addr, %slse, %saddr; st.shared.f32 [%addr], %lse_v;
    add.u64 %addr, %sd, %saddr; st.shared.f32 [%addr], %d_v;
L_BF32_SYNC1_{hd}:
    bar.sync 0;

    // Loop over iq = 0..32 in Q tile (ALL lanes execute shfl.sync uniformly; per-row mask applied post-shuffle!)
    mov.u32 %iq, 0;
L_BF32_IQ_{hd}:
    setp.ge.u32 %p0, %iq, 32;
    @%p0 bra L_BF32_NEXT_Q_{hd};
    add.u32 %r_glob, %i0, %iq;
    // Uniform CTA skip when r_glob >= seq
    setp.ge.u32 %p_mask, %r_glob, %seq;
    @%p_mask bra L_BF32_IQ_NEXT_{hd};

    mov.f32 %s_val, 0f00000000;
    mov.f32 %dp_val, 0f00000000;"#
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %d, {i}, 4, %l4; mad.lo.u32 %idx, %iq, {s_stride}, %d; mul.wide.u32 %saddr, %idx, 4; add.u64 %addr, %sq, %saddr; ld.shared.f32 %qv, [%addr]; add.u64 %addr, %sdo, %saddr; ld.shared.f32 %dov, [%addr]; fma.rn.f32 %s_val, %qv, %k{i}, %s_val; fma.rn.f32 %dp_val, %dov, %v{i}, %dp_val;"
        );
    }
    let _ = writeln!(
        out,
        r#"    shfl.sync.bfly.b32 %tmp, %s_val, 1, 31, 0xffffffff; add.f32 %s_val, %s_val, %tmp;
    shfl.sync.bfly.b32 %tmp, %s_val, 2, 31, 0xffffffff; add.f32 %s_val, %s_val, %tmp;
    shfl.sync.bfly.b32 %tmp, %dp_val, 1, 31, 0xffffffff; add.f32 %dp_val, %dp_val, %tmp;
    shfl.sync.bfly.b32 %tmp, %dp_val, 2, 31, 0xffffffff; add.f32 %dp_val, %dp_val, %tmp;

    @!%p_jvalid bra L_BF32_IQ_NEXT_{hd};
    @!%p_causal bra L_BF32_UPD_{hd};
    setp.gt.u32 %p_mask, %j_glob, %r_glob;
    @%p_mask bra L_BF32_IQ_NEXT_{hd};
L_BF32_UPD_{hd}:

    mul.wide.u32 %saddr, %iq, 4;
    add.u64 %addr, %slse, %saddr; ld.shared.f32 %lse_v, [%addr];
    add.u64 %addr, %sd, %saddr; ld.shared.f32 %d_v, [%addr];

    mul.f32 %lse_v, %lse_v, {log2e};
    fma.rn.f32 %tmp, %s_val, %scale_l2, 0f00000000;
    sub.f32 %tmp, %tmp, %lse_v;
    ex2.approx.ftz.f32 %p_val, %tmp;
    sub.f32 %ds_val, %dp_val, %d_v;
    mul.f32 %ds_val, %ds_val, %p_val;
    mul.f32 %ds_val, %ds_val, %scale;

    mad.lo.u32 %tok, %b, %seq, %r_glob;
    mad.lo.u32 %tok, %tok, %nh, %hq;
    mul.wide.u32 %off, %tok, {hd_bytes};"#,
        hd_bytes = hd * 4
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            r#"    mad.lo.u32 %d, {i}, 4, %l4;
    mad.lo.u32 %idx, %iq, {s_stride}, %d; mul.wide.u32 %saddr, %idx, 4;
    add.u64 %addr, %sq, %saddr; ld.shared.f32 %qv, [%addr];
    add.u64 %addr, %sdo, %saddr; ld.shared.f32 %dov, [%addr];
    fma.rn.f32 %dv{i}, %p_val, %dov, %dv{i};
    fma.rn.f32 %dk{i}, %ds_val, %qv, %dk{i};
    mul.f32 %tmp, %ds_val, %k{i};
    mul.wide.u32 %saddr, %d, 4; add.u64 %addr, %rd_dq, %off; add.u64 %addr, %addr, %saddr;
    atom.global.add.f32 %dummy, [%addr], %tmp;"#
        );
    }
    let _ = writeln!(
        out,
        r#"L_BF32_IQ_NEXT_{hd}:
    add.u32 %iq, %iq, 1;
    bra L_BF32_IQ_{hd};

L_BF32_NEXT_Q_{hd}:
    bar.sync 0;
    add.u32 %i0, %i0, 32;
    bra L_BF32_QLOOP_{hd};

L_BF32_EPILOGUE_{hd}:
    @!%p_jvalid bra L_BF32_RET_{hd};
    mad.lo.u32 %tok, %b, %seq, %j_glob;
    mad.lo.u32 %tok, %tok, %nkv, %hkv;
    mul.wide.u32 %off, %tok, {hd_bytes};"#,
        hd_bytes = hd * 4
    );
    for i in 0..per_lane {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %d, {i}, 4, %l4; mul.wide.u32 %saddr, %d, 4; add.u64 %saddr, %off, %saddr; add.u64 %addr, %rd_dk, %saddr; atom.global.add.f32 %dummy, [%addr], %dk{i}; add.u64 %addr, %rd_dv, %saddr; atom.global.add.f32 %dummy, [%addr], %dv{i};"
        );
    }
    let _ = writeln!(out, "L_BF32_RET_{hd}:\n    ret;\n}}");
}

/// Generates the Ampere `sm_80` PTX 7.1 Tensor-Core MMA SRAM-Tiled Attention module containing:
/// - `nc_tiled_attn_fwd_mma_{bf16,f16}_hd{32,64,128}` (6 kernels)
/// - `nc_tiled_attn_bwd_mma_{bf16,f16}_hd{32,64,128}` (6 kernels)
#[must_use]
pub fn build_sm80_mma_flash_v2_ptx() -> String {
    let mut s = String::with_capacity(220 * 1024);
    s.push_str(".version 7.1\n.target sm_80\n.address_size 64\n");
    for &dt in &[MmaHalf::Bf16, MmaHalf::Fp16] {
        for &hd in &[32usize, 64, 128] {
            emit_sm80_mma_fwd(&mut s, dt, hd);
            emit_sm80_mma_bwd(&mut s, dt, hd);
        }
    }
    s
}

/// Emits an Ampere `sm_80` Tensor-Core MMA SRAM-Tiled Forward kernel (`Br=64, Bc=32`, 4 warps = 128 threads).
fn emit_sm80_mma_fwd(out: &mut String, dt: MmaHalf, hd: usize) {
    let suf = dt.suffix();
    let ty = dt.ptx_ty();
    let tag = format!("F_{suf}_{hd}");
    let k_tiles = hd / 16; // 2, 4, 8
    let n_tiles = hd / 8; // 4, 8, 16
    let s_stride = hd + 8; // +8 halfwords = +16 bytes -> zero bank conflicts, 16B aligned
    let s_stride_bytes = s_stride * 2;
    let skv_bytes = 32 * s_stride_bytes;
    let q_in_smem = hd >= 128;
    let sq_bytes = 64 * s_stride_bytes;
    let neg_big = format!("0f{:08x}", (-1.0e30_f32).to_bits());
    let neg_thresh = format!("0f{:08x}", (-1.0e29_f32).to_bits());
    let log2e = format!("0f{:08x}", std::f32::consts::LOG2_E.to_bits());
    let ln2 = format!("0f{:08x}", std::f32::consts::LN_2.to_bits());
    let n_vec4_kv = (hd / 4) / 8; // 1 (hd=32), 2 (hd=64), 4 (hd=128)

    let _ = writeln!(
        out,
        r#"
.visible .entry nc_tiled_attn_fwd_mma_{suf}_hd{hd}(
    .param .u64 p_o,
    .param .u64 p_lse,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_kv_lens,
    .param .u32 p_bsz,
    .param .u32 p_seq,
    .param .u32 p_nh,
    .param .u32 p_nkv,
    .param .f32 p_scale,
    .param .u32 p_causal
) {{
    .shared .align 16 .b8 smem_k[{skv_bytes}];
    .shared .align 16 .b8 smem_v[{skv_bytes}];"#
    );
    if q_in_smem {
        let _ = writeln!(out, "    .shared .align 16 .b8 smem_q[{sq_bytes}];");
    }
    let _ = writeln!(
        out,
        r#"    .reg .pred %p0, %p1, %p_has_lens, %p_causal, %p_r0v, %p_r1v, %p_kv, %p_mask, %p_val0, %p_val1, %p_prev0, %p_prev1, %p_l0p, %p_l1p;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %rtid, %warp, %lane, %gid, %tig, %tig2, %q_start, %r0_loc, %r1_loc, %r0, %r1;
    .reg .u32 %bh, %b, %hq, %hkv, %groups, %seq, %nh, %nkv, %causal, %eff_len, %k_limit, %j0;
    .reg .u32 %kr, %kc_grp, %j_glob, %tok, %col0, %col1, %u_tmp, %v0, %v1, %v2, %v3;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1;
    .reg .b32 %pa0_0, %pa0_1, %pa0_2, %pa0_3, %pa1_0, %pa1_1, %pa1_2, %pa1_3;
    .reg .u64 %rd_o, %rd_lse, %rd_q, %rd_k, %rd_v, %rd_lens, %sk, %sv, %sq, %off, %addr, %saddr, %row0_off, %row1_off;
    .reg .f32 %scale, %scale_l2, %m0, %m1, %l0, %l1, %m0_t, %m1_t, %m0_n, %m1_n, %alpha0, %alpha1, %l0_t, %l1_t, %tmp, %inv_l0, %inv_l1, %lg, %lse_v;"#
    );
    // Score registers S[4][4]
    let _ = write!(out, "    .reg .f32 ");
    for jt in 0..4 {
        for e in 0..4 {
            if jt > 0 || e > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "%s_{jt}_{e}");
        }
    }
    out.push_str(";\n");
    // Output accumulator registers O[N_TILES][4]
    let _ = write!(out, "    .reg .f32 ");
    for nt in 0..n_tiles {
        for e in 0..4 {
            if nt > 0 || e > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "%o_{nt}_{e}");
        }
    }
    out.push_str(";\n");
    // Q registers when kept in registers (hd=32, 64)
    if !q_in_smem {
        let _ = write!(out, "    .reg .b32 ");
        for kt in 0..k_tiles {
            for e in 0..4 {
                if kt > 0 || e > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "%q_{kt}_{e}");
            }
        }
        out.push_str(";\n");
    }

    let _ = writeln!(
        out,
        r#"
    ld.param.u64 %rd_o, [p_o];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_lens, [p_kv_lens];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %causal, [p_causal];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    shr.u32 %gid, %lane, 2;
    and.b32 %tig, %lane, 3;
    shl.b32 %tig2, %tig, 1;

    mov.u32 %q_start, %ctaid.x;
    shl.b32 %q_start, %q_start, 6;
    shl.b32 %r0_loc, %warp, 4;
    add.u32 %r0_loc, %r0_loc, %gid;
    add.u32 %r1_loc, %r0_loc, 8;
    add.u32 %r0, %q_start, %r0_loc;
    add.u32 %r1, %q_start, %r1_loc;
    setp.lt.u32 %p_r0v, %r0, %seq;
    setp.lt.u32 %p_r1v, %r1, %seq;

    mov.u32 %bh, %ctaid.y;
    div.u32 %b, %bh, %nh;
    rem.u32 %hq, %bh, %nh;
    div.u32 %groups, %nh, %nkv;
    div.u32 %hkv, %hq, %groups;

    mov.u32 %eff_len, %seq;
    setp.ne.u64 %p_has_lens, %rd_lens, 0;
    @!%p_has_lens bra L_NL_{tag};
    mul.wide.u32 %off, %b, 4; add.u64 %addr, %rd_lens, %off; ld.global.u32 %u_tmp, [%addr];
    min.u32 %eff_len, %eff_len, %u_tmp;
L_NL_{tag}:
    mov.u32 %k_limit, %eff_len;
    setp.ne.u32 %p_causal, %causal, 0;
    @!%p_causal bra L_NC_{tag};
    add.u32 %u_tmp, %q_start, 64;
    min.u32 %k_limit, %k_limit, %u_tmp;
L_NC_{tag}:
    mul.f32 %scale_l2, %scale, {log2e};
    mov.u64 %sk, smem_k;
    mov.u64 %sv, smem_v;
    shr.u32 %kr, %rtid, 2;
    and.b32 %kc_grp, %rtid, 3;"#
    );

    // Zero O accumulators & init online softmax state
    for nt in 0..n_tiles {
        let _ = writeln!(
            out,
            "    mov.f32 %o_{nt}_0, 0f00000000; mov.f32 %o_{nt}_1, 0f00000000; mov.f32 %o_{nt}_2, 0f00000000; mov.f32 %o_{nt}_3, 0f00000000;"
        );
    }
    let _ = writeln!(
        out,
        "    mov.f32 %m0, {neg_big}; mov.f32 %m1, {neg_big}; mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;"
    );

    // Load Q
    let hd_bytes = hd * 2;
    if !q_in_smem {
        let _ = writeln!(
            out,
            r#"    mad.lo.u32 %tok, %b, %seq, %r0; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %row0_off, %tok, {hd_bytes};
    mad.lo.u32 %tok, %b, %seq, %r1; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %row1_off, %tok, {hd_bytes};"#
        );
        for kt in 0..k_tiles {
            let k_off0 = kt * 16;
            let k_off1 = kt * 16 + 8;
            let _ = writeln!(
                out,
                r#"    mov.b32 %q_{kt}_0, 0; mov.b32 %q_{kt}_1, 0; mov.b32 %q_{kt}_2, 0; mov.b32 %q_{kt}_3, 0;
    @!%p_r0v bra L_QR0_{tag}_{kt};
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %rd_q, %row0_off; add.u64 %addr, %addr, %off; ld.global.b32 %q_{kt}_0, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %rd_q, %row0_off; add.u64 %addr, %addr, %off; ld.global.b32 %q_{kt}_2, [%addr];
L_QR0_{tag}_{kt}:
    @!%p_r1v bra L_QR1_{tag}_{kt};
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %rd_q, %row1_off; add.u64 %addr, %addr, %off; ld.global.b32 %q_{kt}_1, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %rd_q, %row1_off; add.u64 %addr, %addr, %off; ld.global.b32 %q_{kt}_3, [%addr];
L_QR1_{tag}_{kt}:"#
            );
        }
    } else {
        // HD == 128: cooperative load 64 rows × 128 halfs into smem_q (2 passes of 32 rows, 4 threads/row × 4 vec4s)
        let _ = writeln!(out, "    mov.u64 %sq, smem_q;");
        for pass in 0..2usize {
            let row_add = pass * 32;
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %kr, {row_add};
    add.u32 %j_glob, %q_start, %u_tmp;
    setp.lt.u32 %p0, %j_glob, %seq;
    mad.lo.u32 %tok, %b, %seq, %j_glob; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %off, %tok, {hd_bytes};
    mul.wide.u32 %saddr, %u_tmp, {s_stride_bytes}; add.u64 %saddr, %sq, %saddr;"#
            );
            for c in 0..4usize {
                let _ = writeln!(
                    out,
                    r#"    shl.b32 %col0, %kc_grp, 5; add.u32 %col0, %col0, {c_off};
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p0 bra L_QST_{tag}_{pass}_{c};
    mul.wide.u32 %row0_off, %col0, 2; add.u64 %addr, %rd_q, %off; add.u64 %addr, %addr, %row0_off;
    ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_QST_{tag}_{pass}_{c}:
    mul.wide.u32 %row0_off, %col0, 2; add.u64 %addr, %saddr, %row0_off;
    st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};"#,
                    c_off = c * 8
                );
            }
        }
        let _ = writeln!(out, "    bar.sync 0;");
    }

    // Main KV tile loop: j0 = 0, 32, 64, ... < k_limit
    let _ = writeln!(
        out,
        r#"    mov.u32 %j0, 0;
L_KVLOOP_{tag}:
    setp.ge.u32 %p0, %j0, %k_limit;
    @%p0 bra L_EPILOGUE_{tag};

    // Cooperative vectorized 128-bit load of K[j0..j0+32] & V[j0..j0+32] into smem_k, smem_v
    add.u32 %j_glob, %j0, %kr;
    setp.lt.u32 %p_kv, %j_glob, %eff_len;
    mad.lo.u32 %tok, %b, %seq, %j_glob; mad.lo.u32 %tok, %tok, %nkv, %hkv; mul.wide.u32 %off, %tok, {hd_bytes};
    mul.wide.u32 %saddr, %kr, {s_stride_bytes};"#
    );
    let chunk_halfs = hd / 4; // 8, 16, 32
    let chunk_shift = chunk_halfs.trailing_zeros();
    for c in 0..n_vec4_kv {
        let c_off = c * 8;
        let _ = writeln!(
            out,
            r#"    shl.b32 %col0, %kc_grp, {chunk_shift}; add.u32 %col0, %col0, {c_off};
    mul.wide.u32 %row0_off, %col0, 2;
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p_kv bra L_KST_{tag}_{c};
    add.u64 %addr, %rd_k, %off; add.u64 %addr, %addr, %row0_off;
    ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_KST_{tag}_{c}:
    add.u64 %addr, %sk, %saddr; add.u64 %addr, %addr, %row0_off;
    st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p_kv bra L_VST_{tag}_{c};
    add.u64 %addr, %rd_v, %off; add.u64 %addr, %addr, %row0_off;
    ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_VST_{tag}_{c}:
    add.u64 %addr, %sv, %saddr; add.u64 %addr, %addr, %row0_off;
    st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};"#
        );
    }
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- Tensor Core MMA 1: S[16x32] = Q[16xHD] @ K[32xHD]^T ----
    for jt in 0..4usize {
        let _ = writeln!(
            out,
            "    mov.f32 %s_{jt}_0, 0f00000000; mov.f32 %s_{jt}_1, 0f00000000; mov.f32 %s_{jt}_2, 0f00000000; mov.f32 %s_{jt}_3, 0f00000000;"
        );
    }
    for kt in 0..k_tiles {
        let k_off0 = kt * 16;
        let k_off1 = kt * 16 + 8;
        if q_in_smem {
            let _ = writeln!(
                out,
                r#"    mul.wide.u32 %row0_off, %r0_loc, {s_stride_bytes}; add.u64 %row0_off, %sq, %row0_off;
    mul.wide.u32 %row1_off, %r1_loc, {s_stride_bytes}; add.u64 %row1_off, %sq, %row1_off;
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b32 %a0, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b32 %a1, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b32 %a2, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b32 %a3, [%addr];"#
            );
        }
        for jt in 0..4usize {
            let j_off = jt * 8;
            let (a0, a1, a2, a3) = if q_in_smem {
                ("%a0".into(), "%a1".into(), "%a2".into(), "%a3".into())
            } else {
                (
                    format!("%q_{kt}_0"),
                    format!("%q_{kt}_1"),
                    format!("%q_{kt}_2"),
                    format!("%q_{kt}_3"),
                )
            };
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {j_off}; mul.wide.u32 %saddr, %u_tmp, {s_stride_bytes}; add.u64 %saddr, %sk, %saddr;
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %saddr, %off; ld.shared.b32 %b0, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %saddr, %off; ld.shared.b32 %b1, [%addr];
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%s_{jt}_0, %s_{jt}_1, %s_{jt}_2, %s_{jt}_3}}, {{{a0}, {a1}, {a2}, {a3}}}, {{%b0, %b1}}, {{%s_{jt}_0, %s_{jt}_1, %s_{jt}_2, %s_{jt}_3}};"#
            );
        }
    }

    // ---- Scale & Fast-Path Causal/Boundary Masking ----
    for jt in 0..4 {
        for e in 0..4 {
            let _ = writeln!(out, "    mul.f32 %s_{jt}_{e}, %s_{jt}_{e}, %scale_l2;");
        }
    }
    let _ = writeln!(
        out,
        r#"    // Fast path: skip elementwise mask if j0+32 <= eff_len && (!causal || j0+32 <= q_start)
    add.u32 %u_tmp, %j0, 32;
    setp.gt.u32 %p_mask, %u_tmp, %eff_len;
    @!%p_causal bra L_CHK_M_{tag};
    setp.gt.or.u32 %p_mask, %u_tmp, %q_start, %p_mask;
L_CHK_M_{tag}:
    @!%p_mask bra L_SOFTMAX_{tag};"#
    );
    for jt in 0..4usize {
        let j_off = jt * 8;
        let _ = writeln!(
            out,
            r#"    add.u32 %col0, %j0, {j_off}; add.u32 %col0, %col0, %tig2; add.u32 %col1, %col0, 1;
    setp.ge.u32 %p0, %col0, %eff_len;
    @%p_causal setp.gt.or.u32 %p0, %col0, %r0, %p0;
    selp.f32 %s_{jt}_0, {neg_big}, %s_{jt}_0, %p0;
    setp.ge.u32 %p1, %col1, %eff_len;
    @%p_causal setp.gt.or.u32 %p1, %col1, %r0, %p1;
    selp.f32 %s_{jt}_1, {neg_big}, %s_{jt}_1, %p1;
    setp.ge.u32 %p0, %col0, %eff_len;
    @%p_causal setp.gt.or.u32 %p0, %col0, %r1, %p0;
    selp.f32 %s_{jt}_2, {neg_big}, %s_{jt}_2, %p0;
    setp.ge.u32 %p1, %col1, %eff_len;
    @%p_causal setp.gt.or.u32 %p1, %col1, %r1, %p1;
    selp.f32 %s_{jt}_3, {neg_big}, %s_{jt}_3, %p1;"#
        );
    }

    // ---- Register-Resident Online Softmax (ONLY 2 warp butterfly shuffles, ZERO smem!) ----
    let _ = writeln!(
        out,
        r#"L_SOFTMAX_{tag}:
    max.f32 %m0_t, %s_0_0, %s_0_1; max.f32 %m0_t, %m0_t, %s_1_0; max.f32 %m0_t, %m0_t, %s_1_1;
    max.f32 %m0_t, %m0_t, %s_2_0; max.f32 %m0_t, %m0_t, %s_2_1; max.f32 %m0_t, %m0_t, %s_3_0; max.f32 %m0_t, %m0_t, %s_3_1;
    shfl.sync.bfly.b32 %tmp, %m0_t, 1, 31, 0xffffffff; max.f32 %m0_t, %m0_t, %tmp;
    shfl.sync.bfly.b32 %tmp, %m0_t, 2, 31, 0xffffffff; max.f32 %m0_t, %m0_t, %tmp;

    max.f32 %m1_t, %s_0_2, %s_0_3; max.f32 %m1_t, %m1_t, %s_1_2; max.f32 %m1_t, %m1_t, %s_1_3;
    max.f32 %m1_t, %m1_t, %s_2_2; max.f32 %m1_t, %m1_t, %s_2_3; max.f32 %m1_t, %m1_t, %s_3_2; max.f32 %m1_t, %m1_t, %s_3_3;
    shfl.sync.bfly.b32 %tmp, %m1_t, 1, 31, 0xffffffff; max.f32 %m1_t, %m1_t, %tmp;
    shfl.sync.bfly.b32 %tmp, %m1_t, 2, 31, 0xffffffff; max.f32 %m1_t, %m1_t, %tmp;

    max.f32 %m0_n, %m0, %m0_t;
    max.f32 %m1_n, %m1, %m1_t;
    setp.gt.f32 %p_val0, %m0_n, {neg_thresh};
    setp.gt.f32 %p_val1, %m1_n, {neg_thresh};
    setp.gt.f32 %p_prev0, %m0, {neg_thresh};
    setp.gt.f32 %p_prev1, %m1, {neg_thresh};

    sub.f32 %tmp, %m0, %m0_n; ex2.approx.ftz.f32 %alpha0, %tmp;
    selp.f32 %alpha0, %alpha0, 0f00000000, %p_prev0;
    sub.f32 %tmp, %m1, %m1_n; ex2.approx.ftz.f32 %alpha1, %tmp;
    selp.f32 %alpha1, %alpha1, 0f00000000, %p_prev1;

    mul.f32 %l0, %l0, %alpha0;
    mul.f32 %l1, %l1, %alpha1;
    mov.f32 %m0, %m0_n;
    mov.f32 %m1, %m1_n;"#
    );
    for nt in 0..n_tiles {
        let _ = writeln!(
            out,
            "    mul.f32 %o_{nt}_0, %o_{nt}_0, %alpha0; mul.f32 %o_{nt}_1, %o_{nt}_1, %alpha0; mul.f32 %o_{nt}_2, %o_{nt}_2, %alpha1; mul.f32 %o_{nt}_3, %o_{nt}_3, %alpha1;"
        );
    }
    for jt in 0..4 {
        let _ = writeln!(
            out,
            r#"    sub.f32 %tmp, %s_{jt}_0, %m0; ex2.approx.ftz.f32 %s_{jt}_0, %tmp; selp.f32 %s_{jt}_0, %s_{jt}_0, 0f00000000, %p_val0;
    sub.f32 %tmp, %s_{jt}_1, %m0; ex2.approx.ftz.f32 %s_{jt}_1, %tmp; selp.f32 %s_{jt}_1, %s_{jt}_1, 0f00000000, %p_val0;
    sub.f32 %tmp, %s_{jt}_2, %m1; ex2.approx.ftz.f32 %s_{jt}_2, %tmp; selp.f32 %s_{jt}_2, %s_{jt}_2, 0f00000000, %p_val1;
    sub.f32 %tmp, %s_{jt}_3, %m1; ex2.approx.ftz.f32 %s_{jt}_3, %tmp; selp.f32 %s_{jt}_3, %s_{jt}_3, 0f00000000, %p_val1;"#
        );
    }
    let _ = writeln!(
        out,
        r#"    add.f32 %l0_t, %s_0_0, %s_0_1; add.f32 %l0_t, %l0_t, %s_1_0; add.f32 %l0_t, %l0_t, %s_1_1;
    add.f32 %l0_t, %l0_t, %s_2_0; add.f32 %l0_t, %l0_t, %s_2_1; add.f32 %l0_t, %l0_t, %s_3_0; add.f32 %l0_t, %l0_t, %s_3_1;
    shfl.sync.bfly.b32 %tmp, %l0_t, 1, 31, 0xffffffff; add.f32 %l0_t, %l0_t, %tmp;
    shfl.sync.bfly.b32 %tmp, %l0_t, 2, 31, 0xffffffff; add.f32 %l0_t, %l0_t, %tmp;
    add.f32 %l0, %l0, %l0_t;

    add.f32 %l1_t, %s_0_2, %s_0_3; add.f32 %l1_t, %l1_t, %s_1_2; add.f32 %l1_t, %l1_t, %s_1_3;
    add.f32 %l1_t, %l1_t, %s_2_2; add.f32 %l1_t, %l1_t, %s_2_3; add.f32 %l1_t, %l1_t, %s_3_2; add.f32 %l1_t, %l1_t, %s_3_3;
    shfl.sync.bfly.b32 %tmp, %l1_t, 1, 31, 0xffffffff; add.f32 %l1_t, %l1_t, %tmp;
    shfl.sync.bfly.b32 %tmp, %l1_t, 2, 31, 0xffffffff; add.f32 %l1_t, %l1_t, %tmp;
    add.f32 %l1, %l1, %l1_t;

    // Pack P directly into MMA A operand registers (ZERO smem round-trip!)
    cvt.rn.{ty}.f32 %h0, %s_0_0; cvt.rn.{ty}.f32 %h1, %s_0_1; mov.b32 %pa0_0, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_0_2; cvt.rn.{ty}.f32 %h1, %s_0_3; mov.b32 %pa0_1, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_1_0; cvt.rn.{ty}.f32 %h1, %s_1_1; mov.b32 %pa0_2, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_1_2; cvt.rn.{ty}.f32 %h1, %s_1_3; mov.b32 %pa0_3, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_2_0; cvt.rn.{ty}.f32 %h1, %s_2_1; mov.b32 %pa1_0, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_2_2; cvt.rn.{ty}.f32 %h1, %s_2_3; mov.b32 %pa1_1, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_3_0; cvt.rn.{ty}.f32 %h1, %s_3_1; mov.b32 %pa1_2, {{%h0, %h1}};
    cvt.rn.{ty}.f32 %h0, %s_3_2; cvt.rn.{ty}.f32 %h1, %s_3_3; mov.b32 %pa1_3, {{%h0, %h1}};"#
    );

    // ---- Tensor Core MMA 2: O[16xHD] += P[16x32] @ V[32xHD] ----
    // Precompute shared byte offset for V rows: (2*tig, 2*tig+1, 2*tig+8, 2*tig+9) + kh*16
    for kh in 0..2usize {
        let kb = kh * 16;
        let (pa0, pa1, pa2, pa3) = if kh == 0 {
            ("%pa0_0", "%pa0_1", "%pa0_2", "%pa0_3")
        } else {
            ("%pa1_0", "%pa1_1", "%pa1_2", "%pa1_3")
        };
        let _ = writeln!(
            out,
            r#"    add.u32 %u_tmp, %tig2, {kb}; mul.wide.u32 %row0_off, %u_tmp, {s_stride_bytes}; add.u64 %row0_off, %sv, %row0_off;
    add.u32 %u_tmp, %tig2, {kb8}; mul.wide.u32 %row1_off, %u_tmp, {s_stride_bytes}; add.u64 %row1_off, %sv, %row1_off;"#,
            kb8 = kb + 8
        );
        for nt in 0..n_tiles {
            let d_off = nt * 8;
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {d_off}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b16 %h0, [%addr];
    add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h1, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b16 %h2, [%addr];
    add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h3, [%addr];
    mov.b32 %b0, {{%h0, %h1}}; mov.b32 %b1, {{%h2, %h3}};
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%o_{nt}_0, %o_{nt}_1, %o_{nt}_2, %o_{nt}_3}}, {{{pa0}, {pa1}, {pa2}, {pa3}}}, {{%b0, %b1}}, {{%o_{nt}_0, %o_{nt}_1, %o_{nt}_2, %o_{nt}_3}};"#
            );
        }
    }

    let _ = writeln!(
        out,
        r#"    bar.sync 0;
    add.u32 %j0, %j0, 32;
    bra L_KVLOOP_{tag};

L_EPILOGUE_{tag}:
    setp.gt.f32 %p_l0p, %l0, 0f00000000;
    setp.gt.f32 %p_l1p, %l1, 0f00000000;
    mov.f32 %inv_l0, 0f00000000;
    @%p_l0p rcp.rn.f32 %inv_l0, %l0;
    mov.f32 %inv_l1, 0f00000000;
    @%p_l1p rcp.rn.f32 %inv_l1, %l1;

    @!%p_r0v bra L_EPI_R1_{tag};
    mad.lo.u32 %tok, %b, %seq, %r0; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %row0_off, %tok, {hd_bytes}; add.u64 %row0_off, %rd_o, %row0_off;"#
    );
    for nt in 0..n_tiles {
        let d_off = nt * 8;
        let _ = writeln!(
            out,
            r#"    mul.f32 %o_{nt}_0, %o_{nt}_0, %inv_l0; mul.f32 %o_{nt}_1, %o_{nt}_1, %inv_l0;
    cvt.rn.{ty}.f32 %h0, %o_{nt}_0; cvt.rn.{ty}.f32 %h1, %o_{nt}_1; mov.b32 %u_tmp, {{%h0, %h1}};
    add.u32 %col0, %tig2, {d_off}; mul.wide.u32 %off, %col0, 2; add.u64 %addr, %row0_off, %off; st.global.u32 [%addr], %u_tmp;"#
        );
    }
    let _ = writeln!(
        out,
        r#"    setp.eq.u32 %p0, %tig, 0;
    @!%p0 bra L_EPI_R1_{tag};
    mov.f32 %lse_v, {neg_big};
    @!%p_l0p bra L_STLSE0_{tag};
    lg2.approx.ftz.f32 %lg, %l0; add.f32 %lse_v, %m0, %lg; mul.f32 %lse_v, %lse_v, {ln2};
L_STLSE0_{tag}:
    mad.lo.u32 %tok, %bh, %seq, %r0; mul.wide.u32 %off, %tok, 4; add.u64 %addr, %rd_lse, %off; st.global.f32 [%addr], %lse_v;

L_EPI_R1_{tag}:
    @!%p_r1v bra L_DONE_{tag};
    mad.lo.u32 %tok, %b, %seq, %r1; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %row1_off, %tok, {hd_bytes}; add.u64 %row1_off, %rd_o, %row1_off;"#
    );
    for nt in 0..n_tiles {
        let d_off = nt * 8;
        let _ = writeln!(
            out,
            r#"    mul.f32 %o_{nt}_2, %o_{nt}_2, %inv_l1; mul.f32 %o_{nt}_3, %o_{nt}_3, %inv_l1;
    cvt.rn.{ty}.f32 %h0, %o_{nt}_2; cvt.rn.{ty}.f32 %h1, %o_{nt}_3; mov.b32 %u_tmp, {{%h0, %h1}};
    add.u32 %col0, %tig2, {d_off}; mul.wide.u32 %off, %col0, 2; add.u64 %addr, %row1_off, %off; st.global.u32 [%addr], %u_tmp;"#
        );
    }
    let _ = writeln!(
        out,
        r#"    setp.eq.u32 %p0, %tig, 0;
    @!%p0 bra L_DONE_{tag};
    mov.f32 %lse_v, {neg_big};
    @!%p_l1p bra L_STLSE1_{tag};
    lg2.approx.ftz.f32 %lg, %l1; add.f32 %lse_v, %m1, %lg; mul.f32 %lse_v, %lse_v, {ln2};
L_STLSE1_{tag}:
    mad.lo.u32 %tok, %bh, %seq, %r1; mul.wide.u32 %off, %tok, 4; add.u64 %addr, %rd_lse, %off; st.global.f32 [%addr], %lse_v;

L_DONE_{tag}:
    ret;
}}
"#
    );
}

/// Emits an Ampere `sm_80` Tensor-Core MMA SRAM-Tiled Backward kernel (`Br=32, Bc=32`, 2 warps = 64 threads).
/// Executes ALL 5 backward matmuls (`Q@K^T`, `dO@V^T`, `dS@K`, `P^T@dO`, `dS^T@Q`) on Ampere Tensor Cores
/// with ZERO `[B, H, S, S]` global memory, KV-outer causal skipping, and exact FP32 gradient accumulation.
fn emit_sm80_mma_bwd(out: &mut String, dt: MmaHalf, hd: usize) {
    let suf = dt.suffix();
    let ty = dt.ptx_ty();
    let tag = format!("B_{suf}_{hd}");
    let k_tiles = hd / 16; // 2, 4, 8
    let n_tiles = hd / 8; // 4, 8, 16
    let s_stride = hd + 8;
    let s_stride_bytes = s_stride * 2;
    let skv_bytes = 32 * s_stride_bytes;
    let p_stride_bytes = 40 * 2; // 40 halfwords = 80 bytes per row (zero bank conflict)
    let sp_bytes = 32 * p_stride_bytes;
    let hd_bytes = hd * 2;
    let hd_f32_bytes = hd * 4;
    let log2e = format!("0f{:08x}", std::f32::consts::LOG2_E.to_bits());
    // 64 threads = 32 rows × 2 threads/row (each thread loads hd/2 halfs = (hd/16) v4.u32s)
    let n_vec4_64 = hd / 16; // 2 (hd=32), 4 (hd=64), 8 (hd=128)
    let half_hd_shift = (hd / 2).trailing_zeros();

    let _ = writeln!(
        out,
        r#"
.visible .entry nc_tiled_attn_bwd_mma_{suf}_hd{hd}(
    .param .u64 p_dq_f32,
    .param .u64 p_dk_f32,
    .param .u64 p_dv_f32,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_do,
    .param .u64 p_lse,
    .param .u64 p_d_vec,
    .param .u64 p_kv_lens,
    .param .u32 p_bsz,
    .param .u32 p_seq,
    .param .u32 p_nh,
    .param .u32 p_nkv,
    .param .f32 p_scale,
    .param .u32 p_causal
) {{
    .shared .align 16 .b8 smem_k[{skv_bytes}];
    .shared .align 16 .b8 smem_v[{skv_bytes}];
    .shared .align 16 .b8 smem_q[{skv_bytes}];
    .shared .align 16 .b8 smem_do[{skv_bytes}];
    .shared .align 16 .b8 smem_p[{sp_bytes}];
    .shared .align 16 .b8 smem_ds[{sp_bytes}];
    .shared .align 16 .b8 smem_lse[128];
    .shared .align 16 .b8 smem_d[128];

    .reg .pred %p0, %p1, %p_has_lens, %p_causal, %p_r0v, %p_r1v, %p_kv0v, %p_kv1v, %p_ldv;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %rtid, %warp, %lane, %gid, %tig, %tig2, %j0, %i0, %loc0, %loc1, %r0, %r1, %gkv0, %gkv1;
    .reg .u32 %bh, %b, %hq, %hkv, %groups, %seq, %nh, %nkv, %causal, %eff_len;
    .reg .u32 %lr, %lg2, %g_idx, %tok, %col0, %col1, %u_tmp, %v0, %v1, %v2, %v3;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1;
    .reg .b32 %ds0_0, %ds0_1, %ds0_2, %ds0_3, %ds1_0, %ds1_1, %ds1_2, %ds1_3;
    .reg .u64 %rd_dq, %rd_dk, %rd_dv, %rd_q, %rd_k, %rd_v, %rd_do, %rd_lse, %rd_d, %rd_lens;
    .reg .u64 %sk, %sv, %sq, %sdo, %sp, %sds, %slse, %sd, %off, %addr, %saddr, %row0_off, %row1_off;
    .reg .f32 %scale, %scale_l2, %lse0, %lse1, %d0_r, %d1_r, %tmp, %dummy, %dq0, %dq1, %dq2, %dq3;"#
    );
    // S/P and dP registers
    let _ = write!(out, "    .reg .f32 ");
    for jt in 0..4 {
        for e in 0..4 {
            if jt > 0 || e > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "%p_{jt}_{e}, %dp_{jt}_{e}");
        }
    }
    out.push_str(";\n");
    // Persistent dK and dV FP32 accumulators per warp (16 KV rows × HD)
    let _ = write!(out, "    .reg .f32 ");
    for nt in 0..n_tiles {
        for e in 0..4 {
            if nt > 0 || e > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "%dk_{nt}_{e}, %dv_{nt}_{e}");
        }
    }
    out.push_str(";\n");

    let _ = writeln!(
        out,
        r#"
    ld.param.u64 %rd_dq, [p_dq_f32];
    ld.param.u64 %rd_dk, [p_dk_f32];
    ld.param.u64 %rd_dv, [p_dv_f32];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_do, [p_do];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u64 %rd_d, [p_d_vec];
    ld.param.u64 %rd_lens, [p_kv_lens];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %causal, [p_causal];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    shr.u32 %gid, %lane, 2;
    and.b32 %tig, %lane, 3;
    shl.b32 %tig2, %tig, 1;
    shr.u32 %lr, %rtid, 1;
    and.b32 %lg2, %rtid, 1;

    mov.u32 %j0, %ctaid.x; shl.b32 %j0, %j0, 5;
    shl.b32 %loc0, %warp, 4; add.u32 %loc0, %loc0, %gid;
    add.u32 %loc1, %loc0, 8;
    add.u32 %gkv0, %j0, %loc0;
    add.u32 %gkv1, %j0, %loc1;

    mov.u32 %bh, %ctaid.y;
    div.u32 %b, %bh, %nh;
    rem.u32 %hq, %bh, %nh;
    div.u32 %groups, %nh, %nkv;
    div.u32 %hkv, %hq, %groups;

    mov.u32 %eff_len, %seq;
    setp.ne.u64 %p_has_lens, %rd_lens, 0;
    @!%p_has_lens bra L_NL_{tag};
    mul.wide.u32 %off, %b, 4; add.u64 %addr, %rd_lens, %off; ld.global.u32 %u_tmp, [%addr];
    min.u32 %eff_len, %eff_len, %u_tmp;
L_NL_{tag}:
    setp.ge.u32 %p0, %j0, %eff_len;
    @%p0 bra L_DONE_{tag};

    setp.lt.u32 %p_kv0v, %gkv0, %eff_len;
    setp.lt.u32 %p_kv1v, %gkv1, %eff_len;
    setp.ne.u32 %p_causal, %causal, 0;
    mul.f32 %scale_l2, %scale, {log2e};

    mov.u64 %sk, smem_k; mov.u64 %sv, smem_v;
    mov.u64 %sq, smem_q; mov.u64 %sdo, smem_do;
    mov.u64 %sp, smem_p; mov.u64 %sds, smem_ds;
    mov.u64 %slse, smem_lse; mov.u64 %sd, smem_d;"#
    );

    // Zero persistent dK, dV accumulators
    for nt in 0..n_tiles {
        let _ = writeln!(
            out,
            "    mov.f32 %dk_{nt}_0, 0f00000000; mov.f32 %dk_{nt}_1, 0f00000000; mov.f32 %dk_{nt}_2, 0f00000000; mov.f32 %dk_{nt}_3, 0f00000000; mov.f32 %dv_{nt}_0, 0f00000000; mov.f32 %dv_{nt}_1, 0f00000000; mov.f32 %dv_{nt}_2, 0f00000000; mov.f32 %dv_{nt}_3, 0f00000000;"
        );
    }

    // Load K[j0..j0+32] & V[j0..j0+32] ONCE into smem_k, smem_v
    let _ = writeln!(
        out,
        r#"    add.u32 %g_idx, %j0, %lr;
    setp.lt.u32 %p_ldv, %g_idx, %eff_len;
    mad.lo.u32 %tok, %b, %seq, %g_idx; mad.lo.u32 %tok, %tok, %nkv, %hkv; mul.wide.u32 %off, %tok, {hd_bytes};
    mul.wide.u32 %saddr, %lr, {s_stride_bytes};"#
    );
    for c in 0..n_vec4_64 {
        let c_off = c * 8;
        let _ = writeln!(
            out,
            r#"    shl.b32 %col0, %lg2, {half_hd_shift}; add.u32 %col0, %col0, {c_off}; mul.wide.u32 %row0_off, %col0, 2;
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p_ldv bra L_KL_{tag}_{c};
    add.u64 %addr, %rd_k, %off; add.u64 %addr, %addr, %row0_off; ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_KL_{tag}_{c}:
    add.u64 %addr, %sk, %saddr; add.u64 %addr, %addr, %row0_off; st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p_ldv bra L_VL_{tag}_{c};
    add.u64 %addr, %rd_v, %off; add.u64 %addr, %addr, %row0_off; ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_VL_{tag}_{c}:
    add.u64 %addr, %sv, %saddr; add.u64 %addr, %addr, %row0_off; st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};"#
        );
    }
    let _ = writeln!(
        out,
        r#"    bar.sync 0;

    // Causal skip: start Q tiles at i0 = causal ? j0 : 0 (skips 50% of tiles!)
    mov.u32 %i0, 0;
    @%p_causal mov.u32 %i0, %j0;

L_QLOOP_{tag}:
    setp.ge.u32 %p0, %i0, %seq;
    @%p0 bra L_EPILOGUE_{tag};

    // Cooperative load Q[i0..i0+32], dO[i0..i0+32], LSE, D
    add.u32 %g_idx, %i0, %lr;
    setp.lt.u32 %p_ldv, %g_idx, %seq;
    mad.lo.u32 %tok, %b, %seq, %g_idx; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %off, %tok, {hd_bytes};
    mul.wide.u32 %saddr, %lr, {s_stride_bytes};"#
    );
    for c in 0..n_vec4_64 {
        let c_off = c * 8;
        let _ = writeln!(
            out,
            r#"    shl.b32 %col0, %lg2, {half_hd_shift}; add.u32 %col0, %col0, {c_off}; mul.wide.u32 %row0_off, %col0, 2;
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p_ldv bra L_QL_{tag}_{c};
    add.u64 %addr, %rd_q, %off; add.u64 %addr, %addr, %row0_off; ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_QL_{tag}_{c}:
    add.u64 %addr, %sq, %saddr; add.u64 %addr, %addr, %row0_off; st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};
    mov.u32 %v0, 0; mov.u32 %v1, 0; mov.u32 %v2, 0; mov.u32 %v3, 0;
    @!%p_ldv bra L_DOL_{tag}_{c};
    add.u64 %addr, %rd_do, %off; add.u64 %addr, %addr, %row0_off; ld.global.v4.u32 {{%v0, %v1, %v2, %v3}}, [%addr];
L_DOL_{tag}_{c}:
    add.u64 %addr, %sdo, %saddr; add.u64 %addr, %addr, %row0_off; st.shared.v4.u32 [%addr], {{%v0, %v1, %v2, %v3}};"#
        );
    }
    let _ = writeln!(
        out,
        r#"    setp.eq.u32 %p0, %lg2, 0;
    @!%p0 bra L_SYNCQ_{tag};
    mov.f32 %lse0, 0f00000000; mov.f32 %d0_r, 0f00000000;
    @!%p_ldv bra L_STLSE_{tag};
    mad.lo.u32 %tok, %bh, %seq, %g_idx; mul.wide.u32 %off, %tok, 4;
    add.u64 %addr, %rd_lse, %off; ld.global.f32 %lse0, [%addr];
    add.u64 %addr, %rd_d, %off; ld.global.f32 %d0_r, [%addr];
L_STLSE_{tag}:
    mul.wide.u32 %saddr, %lr, 4;
    add.u64 %addr, %slse, %saddr; st.shared.f32 [%addr], %lse0;
    add.u64 %addr, %sd, %saddr; st.shared.f32 [%addr], %d0_r;
L_SYNCQ_{tag}:
    bar.sync 0;

    add.u32 %r0, %i0, %loc0;
    add.u32 %r1, %i0, %loc1;
    setp.lt.u32 %p_r0v, %r0, %seq;
    setp.lt.u32 %p_r1v, %r1, %seq;
    mul.wide.u32 %off, %loc0, 4;
    add.u64 %addr, %slse, %off; ld.shared.f32 %lse0, [%addr]; mul.f32 %lse0, %lse0, {log2e};
    add.u64 %addr, %sd, %off; ld.shared.f32 %d0_r, [%addr];
    mul.wide.u32 %off, %loc1, 4;
    add.u64 %addr, %slse, %off; ld.shared.f32 %lse1, [%addr]; mul.f32 %lse1, %lse1, {log2e};
    add.u64 %addr, %sd, %off; ld.shared.f32 %d1_r, [%addr];"#
    );

    // ---- Step 1 & 2 (MMA): S = Q_warp @ K^T AND dP = dO_warp @ V^T ----
    for jt in 0..4 {
        let _ = writeln!(
            out,
            "    mov.f32 %p_{jt}_0, 0f00000000; mov.f32 %p_{jt}_1, 0f00000000; mov.f32 %p_{jt}_2, 0f00000000; mov.f32 %p_{jt}_3, 0f00000000; mov.f32 %dp_{jt}_0, 0f00000000; mov.f32 %dp_{jt}_1, 0f00000000; mov.f32 %dp_{jt}_2, 0f00000000; mov.f32 %dp_{jt}_3, 0f00000000;"
        );
    }
    // S = Q @ K^T
    for kt in 0..k_tiles {
        let k_off0 = kt * 16;
        let k_off1 = kt * 16 + 8;
        let _ = writeln!(
            out,
            r#"    mul.wide.u32 %row0_off, %loc0, {s_stride_bytes}; add.u64 %row0_off, %sq, %row0_off;
    mul.wide.u32 %row1_off, %loc1, {s_stride_bytes}; add.u64 %row1_off, %sq, %row1_off;
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b32 %a0, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b32 %a1, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b32 %a2, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b32 %a3, [%addr];"#
        );
        for jt in 0..4usize {
            let j_off = jt * 8;
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {j_off}; mul.wide.u32 %saddr, %u_tmp, {s_stride_bytes}; add.u64 %saddr, %sk, %saddr;
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %saddr, %off; ld.shared.b32 %b0, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %saddr, %off; ld.shared.b32 %b1, [%addr];
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%p_{jt}_0, %p_{jt}_1, %p_{jt}_2, %p_{jt}_3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%p_{jt}_0, %p_{jt}_1, %p_{jt}_2, %p_{jt}_3}};"#
            );
        }
    }
    // dP = dO @ V^T
    for kt in 0..k_tiles {
        let k_off0 = kt * 16;
        let k_off1 = kt * 16 + 8;
        let _ = writeln!(
            out,
            r#"    mul.wide.u32 %row0_off, %loc0, {s_stride_bytes}; add.u64 %row0_off, %sdo, %row0_off;
    mul.wide.u32 %row1_off, %loc1, {s_stride_bytes}; add.u64 %row1_off, %sdo, %row1_off;
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b32 %a0, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b32 %a1, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b32 %a2, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b32 %a3, [%addr];"#
        );
        for jt in 0..4usize {
            let j_off = jt * 8;
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {j_off}; mul.wide.u32 %saddr, %u_tmp, {s_stride_bytes}; add.u64 %saddr, %sv, %saddr;
    add.u32 %u_tmp, %tig2, {k_off0}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %saddr, %off; ld.shared.b32 %b0, [%addr];
    add.u32 %u_tmp, %tig2, {k_off1}; mul.wide.u32 %off, %u_tmp, 2; add.u64 %addr, %saddr, %off; ld.shared.b32 %b1, [%addr];
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%dp_{jt}_0, %dp_{jt}_1, %dp_{jt}_2, %dp_{jt}_3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%dp_{jt}_0, %dp_{jt}_1, %dp_{jt}_2, %dp_{jt}_3}};"#
            );
        }
    }

    // Recompute P = exp(S*scale - lse) (masked!), dS = P*(dP - D)*scale, store to smem_p & smem_ds, pack ds0/ds1!
    let _ = writeln!(
        out,
        r#"    mul.wide.u32 %row0_off, %loc0, {p_stride_bytes};
    mul.wide.u32 %row1_off, %loc1, {p_stride_bytes};"#
    );
    let ds_reg_names = [
        ("%ds0_0", "%ds0_1"),
        ("%ds0_2", "%ds0_3"),
        ("%ds1_0", "%ds1_1"),
        ("%ds1_2", "%ds1_3"),
    ];
    for (jt, &(ds_r0, ds_r1)) in ds_reg_names.iter().enumerate() {
        let j_off = jt * 8;
        let _ = writeln!(
            out,
            r#"    add.u32 %col0, %j0, {j_off}; add.u32 %col0, %col0, %tig2; add.u32 %col1, %col0, 1;
    // Row 0 (col0, col1)
    setp.lt.and.u32 %p0, %col0, %eff_len, %p_r0v;
    @%p_causal setp.le.and.u32 %p0, %col0, %r0, %p0;
    mul.f32 %tmp, %p_{jt}_0, %scale_l2; sub.f32 %tmp, %tmp, %lse0; ex2.approx.ftz.f32 %p_{jt}_0, %tmp;
    selp.f32 %p_{jt}_0, %p_{jt}_0, 0f00000000, %p0;
    setp.lt.and.u32 %p1, %col1, %eff_len, %p_r0v;
    @%p_causal setp.le.and.u32 %p1, %col1, %r0, %p1;
    mul.f32 %tmp, %p_{jt}_1, %scale_l2; sub.f32 %tmp, %tmp, %lse0; ex2.approx.ftz.f32 %p_{jt}_1, %tmp;
    selp.f32 %p_{jt}_1, %p_{jt}_1, 0f00000000, %p1;
    // Row 1 (col0, col1)
    setp.lt.and.u32 %p0, %col0, %eff_len, %p_r1v;
    @%p_causal setp.le.and.u32 %p0, %col0, %r1, %p0;
    mul.f32 %tmp, %p_{jt}_2, %scale_l2; sub.f32 %tmp, %tmp, %lse1; ex2.approx.ftz.f32 %p_{jt}_2, %tmp;
    selp.f32 %p_{jt}_2, %p_{jt}_2, 0f00000000, %p0;
    setp.lt.and.u32 %p1, %col1, %eff_len, %p_r1v;
    @%p_causal setp.le.and.u32 %p1, %col1, %r1, %p1;
    mul.f32 %tmp, %p_{jt}_3, %scale_l2; sub.f32 %tmp, %tmp, %lse1; ex2.approx.ftz.f32 %p_{jt}_3, %tmp;
    selp.f32 %p_{jt}_3, %p_{jt}_3, 0f00000000, %p1;

    // Store P to smem_p
    add.u32 %u_tmp, %tig2, {j_off}; mul.wide.u32 %off, %u_tmp, 2;
    cvt.rn.{ty}.f32 %h0, %p_{jt}_0; cvt.rn.{ty}.f32 %h1, %p_{jt}_1; mov.b32 %u_tmp, {{%h0, %h1}};
    add.u64 %addr, %sp, %row0_off; add.u64 %addr, %addr, %off; st.shared.u32 [%addr], %u_tmp;
    cvt.rn.{ty}.f32 %h0, %p_{jt}_2; cvt.rn.{ty}.f32 %h1, %p_{jt}_3; mov.b32 %u_tmp, {{%h0, %h1}};
    add.u64 %addr, %sp, %row1_off; add.u64 %addr, %addr, %off; st.shared.u32 [%addr], %u_tmp;

    // Compute dS = P * (dP - D) * scale, pack into {ds_r0}/{ds_r1} AND store to smem_ds
    sub.f32 %dp_{jt}_0, %dp_{jt}_0, %d0_r; mul.f32 %dp_{jt}_0, %dp_{jt}_0, %p_{jt}_0; mul.f32 %dp_{jt}_0, %dp_{jt}_0, %scale;
    sub.f32 %dp_{jt}_1, %dp_{jt}_1, %d0_r; mul.f32 %dp_{jt}_1, %dp_{jt}_1, %p_{jt}_1; mul.f32 %dp_{jt}_1, %dp_{jt}_1, %scale;
    sub.f32 %dp_{jt}_2, %dp_{jt}_2, %d1_r; mul.f32 %dp_{jt}_2, %dp_{jt}_2, %p_{jt}_2; mul.f32 %dp_{jt}_2, %dp_{jt}_2, %scale;
    sub.f32 %dp_{jt}_3, %dp_{jt}_3, %d1_r; mul.f32 %dp_{jt}_3, %dp_{jt}_3, %p_{jt}_3; mul.f32 %dp_{jt}_3, %dp_{jt}_3, %scale;
    cvt.rn.{ty}.f32 %h0, %dp_{jt}_0; cvt.rn.{ty}.f32 %h1, %dp_{jt}_1; mov.b32 {ds_r0}, {{%h0, %h1}};
    add.u64 %addr, %sds, %row0_off; add.u64 %addr, %addr, %off; st.shared.b32 [%addr], {ds_r0};
    cvt.rn.{ty}.f32 %h0, %dp_{jt}_2; cvt.rn.{ty}.f32 %h1, %dp_{jt}_3; mov.b32 {ds_r1}, {{%h0, %h1}};
    add.u64 %addr, %sds, %row1_off; add.u64 %addr, %addr, %off; st.shared.b32 [%addr], {ds_r1};"#
        );
    }

    // ---- Step 3 (MMA): dQ_warp[16xHD] = dS[16x32] @ K[32xHD] -> atom.global.add.f32 ----
    let _ = writeln!(
        out,
        r#"    mad.lo.u32 %tok, %b, %seq, %r0; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %row0_off, %tok, {hd_f32_bytes}; add.u64 %row0_off, %rd_dq, %row0_off;
    mad.lo.u32 %tok, %b, %seq, %r1; mad.lo.u32 %tok, %tok, %nh, %hq; mul.wide.u32 %row1_off, %tok, {hd_f32_bytes}; add.u64 %row1_off, %rd_dq, %row1_off;"#
    );
    for nt in 0..n_tiles {
        let d_off = nt * 8;
        let _ = writeln!(
            out,
            "    mov.f32 %dq0, 0f00000000; mov.f32 %dq1, 0f00000000; mov.f32 %dq2, 0f00000000; mov.f32 %dq3, 0f00000000;"
        );
        for kh in 0..2usize {
            let kb = kh * 16;
            let kb8 = kb + 8;
            let (a0, a1, a2, a3) = if kh == 0 {
                ("%ds0_0", "%ds0_1", "%ds0_2", "%ds0_3")
            } else {
                ("%ds1_0", "%ds1_1", "%ds1_2", "%ds1_3")
            };
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {d_off}; mul.wide.u32 %off, %u_tmp, 2;
    add.u32 %u_tmp, %tig2, {kb}; mul.wide.u32 %saddr, %u_tmp, {s_stride_bytes}; add.u64 %addr, %sk, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h1, [%addr];
    add.u32 %u_tmp, %tig2, {kb8}; mul.wide.u32 %saddr, %u_tmp, {s_stride_bytes}; add.u64 %addr, %sk, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h2, [%addr]; add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h3, [%addr];
    mov.b32 %b0, {{%h0, %h1}}; mov.b32 %b1, {{%h2, %h3}};
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%dq0, %dq1, %dq2, %dq3}}, {{{a0}, {a1}, {a2}, {a3}}}, {{%b0, %b1}}, {{%dq0, %dq1, %dq2, %dq3}};"#
            );
        }
        let _ = writeln!(
            out,
            r#"    add.u32 %col0, %tig2, {d_off}; mul.wide.u32 %off, %col0, 4;
    @!%p_r0v bra L_DQR1_{tag}_{nt};
    add.u64 %addr, %row0_off, %off; atom.global.add.f32 %dummy, [%addr], %dq0;
    add.u64 %addr, %addr, 4; atom.global.add.f32 %dummy, [%addr], %dq1;
L_DQR1_{tag}_{nt}:
    @!%p_r1v bra L_DQN_{tag}_{nt};
    add.u64 %addr, %row1_off, %off; atom.global.add.f32 %dummy, [%addr], %dq2;
    add.u64 %addr, %addr, 4; atom.global.add.f32 %dummy, [%addr], %dq3;
L_DQN_{tag}_{nt}:"#
        );
    }

    // Sync so both warps see complete smem_p[0..32, 0..32] & smem_ds[0..32, 0..32]!
    let _ = writeln!(out, "    bar.sync 0;");

    // ---- Step 4 (MMA): dV_acc[16xHD] += P^T[16x32] @ dO[32xHD] ----
    for kh in 0..2usize {
        let qb = kh * 16;
        let qb8 = qb + 8;
        // Load transposed P^T[loc0/loc1, qb + 2*tig (+1,+8,+9)] = smem_p[qb + ..., loc0/loc1]
        let _ = writeln!(
            out,
            r#"    mul.wide.u32 %off, %loc0, 2;
    add.u32 %u_tmp, %tig2, {qb}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sp, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a0, {{%h0, %h1}};
    add.u32 %u_tmp, %tig2, {qb8}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sp, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a2, {{%h0, %h1}};

    mul.wide.u32 %off, %loc1, 2;
    add.u32 %u_tmp, %tig2, {qb}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sp, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a1, {{%h0, %h1}};
    add.u32 %u_tmp, %tig2, {qb8}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sp, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a3, {{%h0, %h1}};

    add.u32 %u_tmp, %tig2, {qb}; mul.wide.u32 %row0_off, %u_tmp, {s_stride_bytes}; add.u64 %row0_off, %sdo, %row0_off;
    add.u32 %u_tmp, %tig2, {qb8}; mul.wide.u32 %row1_off, %u_tmp, {s_stride_bytes}; add.u64 %row1_off, %sdo, %row1_off;"#
        );
        for nt in 0..n_tiles {
            let d_off = nt * 8;
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {d_off}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h1, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b16 %h2, [%addr]; add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h3, [%addr];
    mov.b32 %b0, {{%h0, %h1}}; mov.b32 %b1, {{%h2, %h3}};
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%dv_{nt}_0, %dv_{nt}_1, %dv_{nt}_2, %dv_{nt}_3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%dv_{nt}_0, %dv_{nt}_1, %dv_{nt}_2, %dv_{nt}_3}};"#
            );
        }
    }

    // ---- Step 5 (MMA): dK_acc[16xHD] += dS^T[16x32] @ Q[32xHD] ----
    for kh in 0..2usize {
        let qb = kh * 16;
        let qb8 = qb + 8;
        let _ = writeln!(
            out,
            r#"    mul.wide.u32 %off, %loc0, 2;
    add.u32 %u_tmp, %tig2, {qb}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sds, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a0, {{%h0, %h1}};
    add.u32 %u_tmp, %tig2, {qb8}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sds, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a2, {{%h0, %h1}};

    mul.wide.u32 %off, %loc1, 2;
    add.u32 %u_tmp, %tig2, {qb}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sds, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a1, {{%h0, %h1}};
    add.u32 %u_tmp, %tig2, {qb8}; mul.wide.u32 %saddr, %u_tmp, {p_stride_bytes}; add.u64 %addr, %sds, %saddr; add.u64 %addr, %addr, %off;
    ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {p_stride_bytes}; ld.shared.b16 %h1, [%addr]; mov.b32 %a3, {{%h0, %h1}};

    add.u32 %u_tmp, %tig2, {qb}; mul.wide.u32 %row0_off, %u_tmp, {s_stride_bytes}; add.u64 %row0_off, %sq, %row0_off;
    add.u32 %u_tmp, %tig2, {qb8}; mul.wide.u32 %row1_off, %u_tmp, {s_stride_bytes}; add.u64 %row1_off, %sq, %row1_off;"#
        );
        for nt in 0..n_tiles {
            let d_off = nt * 8;
            let _ = writeln!(
                out,
                r#"    add.u32 %u_tmp, %gid, {d_off}; mul.wide.u32 %off, %u_tmp, 2;
    add.u64 %addr, %row0_off, %off; ld.shared.b16 %h0, [%addr]; add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h1, [%addr];
    add.u64 %addr, %row1_off, %off; ld.shared.b16 %h2, [%addr]; add.u64 %addr, %addr, {s_stride_bytes}; ld.shared.b16 %h3, [%addr];
    mov.b32 %b0, {{%h0, %h1}}; mov.b32 %b1, {{%h2, %h3}};
    mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%dk_{nt}_0, %dk_{nt}_1, %dk_{nt}_2, %dk_{nt}_3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%dk_{nt}_0, %dk_{nt}_1, %dk_{nt}_2, %dk_{nt}_3}};"#
            );
        }
    }

    let _ = writeln!(
        out,
        r#"    bar.sync 0;
    add.u32 %i0, %i0, 32;
    bra L_QLOOP_{tag};

L_EPILOGUE_{tag}:
    @!%p_kv0v bra L_EPI_KV1_{tag};
    mad.lo.u32 %tok, %b, %seq, %gkv0; mad.lo.u32 %tok, %tok, %nkv, %hkv; mul.wide.u32 %row0_off, %tok, {hd_f32_bytes};"#
    );
    for nt in 0..n_tiles {
        let d_off = nt * 8;
        let _ = writeln!(
            out,
            r#"    add.u32 %col0, %tig2, {d_off}; mul.wide.u32 %off, %col0, 4; add.u64 %saddr, %row0_off, %off;
    add.u64 %addr, %rd_dk, %saddr; atom.global.add.f32 %dummy, [%addr], %dk_{nt}_0; add.u64 %addr, %addr, 4; atom.global.add.f32 %dummy, [%addr], %dk_{nt}_1;
    add.u64 %addr, %rd_dv, %saddr; atom.global.add.f32 %dummy, [%addr], %dv_{nt}_0; add.u64 %addr, %addr, 4; atom.global.add.f32 %dummy, [%addr], %dv_{nt}_1;"#
        );
    }
    let _ = writeln!(
        out,
        r#"L_EPI_KV1_{tag}:
    @!%p_kv1v bra L_DONE_{tag};
    mad.lo.u32 %tok, %b, %seq, %gkv1; mad.lo.u32 %tok, %tok, %nkv, %hkv; mul.wide.u32 %row1_off, %tok, {hd_f32_bytes};"#
    );
    for nt in 0..n_tiles {
        let d_off = nt * 8;
        let _ = writeln!(
            out,
            r#"    add.u32 %col0, %tig2, {d_off}; mul.wide.u32 %off, %col0, 4; add.u64 %saddr, %row1_off, %off;
    add.u64 %addr, %rd_dk, %saddr; atom.global.add.f32 %dummy, [%addr], %dk_{nt}_2; add.u64 %addr, %addr, 4; atom.global.add.f32 %dummy, [%addr], %dk_{nt}_3;
    add.u64 %addr, %rd_dv, %saddr; atom.global.add.f32 %dummy, [%addr], %dv_{nt}_2; add.u64 %addr, %addr, 4; atom.global.add.f32 %dummy, [%addr], %dv_{nt}_3;"#
        );
    }
    let _ = writeln!(out, "L_DONE_{tag}:\n    ret;\n}}");
}
