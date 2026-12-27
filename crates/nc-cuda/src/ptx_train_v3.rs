//! NC CUDA v3 Native Mixed-Precision (`BF16`/`FP16`) PTX 7.0 Training Kernels (`nc-cuda::ptx_train_v3`).
//!
//! Eliminates FP32 activation storage and redundant per-GEMM `FP32 <-> BF16/FP16` casts across
//! Transformer forward and backward passes while keeping all numerically sensitive reductions
//! (RMSNorm variance, attention softmax/LSE, RoPE rotations, SwiGLU derivatives, residual stream,
//! weight gradients, and AdamW moments) strictly in FP32 registers/accumulators!
//!
//! Uniform `p_mode` parameter (`1 = BF16`, `2 = FP16`) is warp-uniform (zero warp divergence):
//! 1.  `nc_rmsnorm_fwd_f32_to_half`          — FP32 x -> FP32 rstd + native BF16/FP16 y
//! 2.  `nc_residual_add_rmsnorm_fwd_f32_half`— FUSED h = x_res + half(sub); y_half = rmsnorm(h)
//! 3.  `nc_add_f32_half_out_f32`             — out_f32 = a_f32 + half(b_u16)
//! 4.  `nc_rmsnorm_bwd_half_add_dx_f32`      — native BF16/FP16 dy -> fused dx_acc += dx + atomic FP32 dw
//! 5.  `nc_rope_batched_half_u16`            — in-place native BF16/FP16 HalfSplit RoPE (fwd & bwd)
//! 6.  `nc_swiglu_fwd_train_u16`             — native BF16/FP16 SwiGLU forward (FP32 internal math)
//! 7.  `nc_swiglu_bwd_u16`                   — native BF16/FP16 SwiGLU backward (FP32 internal math)
//! 8.  `nc_bshd_to_bhsd_expand_u16`          — 2-byte BSHD -> BHSD GQA expand (2x bandwidth)
//! 9.  `nc_bhsd_to_bshd_reduce_u16`          — 2-byte BHSD -> BSHD GQA reduce (FP32 accum -> half)
//! 10. `nc_causal_softmax_lse_u16`           — in-place native BF16/FP16 causal softmax + FP32 LSE
//! 11. `nc_attn_row_d_bhsd_u16`              — native BF16/FP16 row dot D = sum(O * dO) -> FP32
//! 12. `nc_attn_recompute_p_u16`             — in-place native BF16/FP16 P = exp(S - lse)
//! 13. `nc_attn_bwd_ds_u16`                  — native BF16/FP16 dS = scale * P * (dP - D)

/// Complete PTX 7.0 native BF16/FP16 training module JIT-compiled by the NVIDIA driver (`sm_70+`).
pub const NC_CUDA_PTX_TRAIN_V3_MODULE: &str = r#"
.version 7.0
.target sm_70
.address_size 64

// =========================================================================
// 1. nc_rmsnorm_fwd_f32_to_half: FP32 x -> FP32 rstd + native BF16/FP16 y
// Grid: rows, Block: 256
// =========================================================================
.visible .entry nc_rmsnorm_fwd_f32_to_half(
    .param .u64 p_y_u16,
    .param .u64 p_rstd,
    .param .u64 p_x_f32,
    .param .u64 p_w_f32,
    .param .u32 p_d,
    .param .f32 p_eps,
    .param .u32 p_mode
) {
    .shared .align 4 .f32 s_buf[256];
    .reg .pred %p<4>;
    .reg .u16 %h<2>;
    .reg .f16 %hf<2>;
    .reg .u32 %rtid, %rntid, %row, %d, %i, %stride, %mode, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_y, %rd_rstd, %rd_x, %rd_w, %rd_sm, %off_row4, %off_row2, %off4, %off2, %addr, %addr2;
    .reg .f32 %eps, %sum, %v, %w, %mean, %rstd, %invd, %other, %outv;

    ld.param.u64 %rd_y, [p_y_u16];
    ld.param.u64 %rd_rstd, [p_rstd];
    ld.param.u64 %rd_x, [p_x_f32];
    ld.param.u64 %rd_w, [p_w_f32];
    ld.param.u32 %d, [p_d];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    mov.u64 %rd_sm, s_buf;
    setp.eq.u32 %p2, %mode, 1;

    mul.wide.u32 %off_row4, %row, %d;
    shl.b64 %off_row2, %off_row4, 1;
    shl.b64 %off_row4, %off_row4, 2;
    add.u64 %rd_x, %rd_x, %off_row4;
    add.u64 %rd_y, %rd_y, %off_row2;

    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %rtid;
L_SUM:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra L_SUM_DONE;
    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr, %rd_x, %off4;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %sum, %v, %v, %sum;
    add.u32 %i, %i, %rntid;
    bra L_SUM;
L_SUM_DONE:
    mul.wide.u32 %off4, %rtid, 4;
    add.u64 %addr, %rd_sm, %off4;
    st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.u32 %stride, 128;
L_RED:
    setp.eq.u32 %p0, %stride, 0;
    @%p0 bra L_RED_DONE;
    setp.lt.u32 %p1, %rtid, %stride;
    @!%p1 bra L_RED_SKIP;
    add.u32 %i, %rtid, %stride;
    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr2, %rd_sm, %off4;
    ld.shared.f32 %other, [%addr2];
    ld.shared.f32 %sum, [%addr];
    add.f32 %sum, %sum, %other;
    st.shared.f32 [%addr], %sum;
L_RED_SKIP:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_RED;
L_RED_DONE:
    setp.eq.u32 %p0, %rtid, 0;
    @!%p0 bra L_WAIT_RSTD;
    ld.shared.f32 %sum, [%rd_sm];
    cvt.rn.f32.u32 %invd, %d;
    div.rn.f32 %mean, %sum, %invd;
    add.f32 %mean, %mean, %eps;
    sqrt.rn.f32 %rstd, %mean;
    rcp.rn.f32 %rstd, %rstd;
    st.shared.f32 [%rd_sm], %rstd;
    mul.wide.u32 %off4, %row, 4;
    add.u64 %addr2, %rd_rstd, %off4;
    st.global.f32 [%addr2], %rstd;
L_WAIT_RSTD:
    bar.sync 0;
    ld.shared.f32 %rstd, [%rd_sm];

    mov.u32 %i, %rtid;
L_OUT:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra L_DONE;
    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr, %rd_x, %off4;
    ld.global.f32 %v, [%addr];
    add.u64 %addr2, %rd_w, %off4;
    ld.global.f32 %w, [%addr2];
    mul.f32 %outv, %v, %rstd;
    mul.f32 %outv, %outv, %w;
    @%p2 bra L_TO_BF16;
    cvt.rn.f16.f32 %hf0, %outv;
    mov.b16 %h0, %hf0;
    bra L_STORE;
L_TO_BF16:
    mov.b32 %rb, %outv;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
L_STORE:
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_y, %off2;
    st.global.u16 [%addr], %h0;
    add.u32 %i, %i, %rntid;
    bra L_OUT;
L_DONE:
    ret;
}

// =========================================================================
// 2. nc_residual_add_rmsnorm_fwd_f32_half:
//    FUSED: h_out[r,i] = x_res[r,i] + f32(sub_u16[r,i]);
//           rstd[r]    = rsqrt(mean(h_out[r,:]^2) + eps);
//           y_u16[r,i] = half(h_out[r,i] * rstd[r] * w[i]);
// Grid: rows, Block: 256
// =========================================================================
.visible .entry nc_residual_add_rmsnorm_fwd_f32_half(
    .param .u64 p_h_out_f32,
    .param .u64 p_y_u16,
    .param .u64 p_rstd,
    .param .u64 p_x_res_f32,
    .param .u64 p_sub_u16,
    .param .u64 p_w_f32,
    .param .u32 p_d,
    .param .f32 p_eps,
    .param .u32 p_mode
) {
    .shared .align 4 .f32 s_buf[256];
    .reg .pred %p<4>;
    .reg .u16 %h<2>;
    .reg .f16 %hf<2>;
    .reg .u32 %rtid, %rntid, %row, %d, %i, %stride, %mode, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_h, %rd_y, %rd_rstd, %rd_x, %rd_sub, %rd_w, %rd_sm, %off_row4, %off_row2, %off4, %off2, %addr, %addr2;
    .reg .f32 %eps, %sum, %vx, %vs, %vh, %w, %mean, %rstd, %invd, %other, %outv;

    ld.param.u64 %rd_h, [p_h_out_f32];
    ld.param.u64 %rd_y, [p_y_u16];
    ld.param.u64 %rd_rstd, [p_rstd];
    ld.param.u64 %rd_x, [p_x_res_f32];
    ld.param.u64 %rd_sub, [p_sub_u16];
    ld.param.u64 %rd_w, [p_w_f32];
    ld.param.u32 %d, [p_d];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    mov.u64 %rd_sm, s_buf;
    setp.eq.u32 %p2, %mode, 1;

    mul.wide.u32 %off_row4, %row, %d;
    shl.b64 %off_row2, %off_row4, 1;
    shl.b64 %off_row4, %off_row4, 2;
    add.u64 %rd_h, %rd_h, %off_row4;
    add.u64 %rd_x, %rd_x, %off_row4;
    add.u64 %rd_sub, %rd_sub, %off_row2;
    add.u64 %rd_y, %rd_y, %off_row2;

    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %rtid;
L_RA_SUM:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra L_RA_SUM_DONE;
    mul.wide.u32 %off4, %i, 4;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_x, %off4;
    ld.global.f32 %vx, [%addr];
    add.u64 %addr2, %rd_sub, %off2;
    ld.global.u16 %h0, [%addr2];
    @%p2 bra L_RA_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %vs, %hf0;
    bra L_RA_ADD;
L_RA_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %vs, %rb;
L_RA_ADD:
    add.f32 %vh, %vx, %vs;
    add.u64 %addr, %rd_h, %off4;
    st.global.f32 [%addr], %vh;
    fma.rn.f32 %sum, %vh, %vh, %sum;
    add.u32 %i, %i, %rntid;
    bra L_RA_SUM;
L_RA_SUM_DONE:
    mul.wide.u32 %off4, %rtid, 4;
    add.u64 %addr, %rd_sm, %off4;
    st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.u32 %stride, 128;
L_RA_RED:
    setp.eq.u32 %p0, %stride, 0;
    @%p0 bra L_RA_RED_DONE;
    setp.lt.u32 %p1, %rtid, %stride;
    @!%p1 bra L_RA_RED_SKIP;
    add.u32 %i, %rtid, %stride;
    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr2, %rd_sm, %off4;
    ld.shared.f32 %other, [%addr2];
    ld.shared.f32 %sum, [%addr];
    add.f32 %sum, %sum, %other;
    st.shared.f32 [%addr], %sum;
L_RA_RED_SKIP:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_RA_RED;
L_RA_RED_DONE:
    setp.eq.u32 %p0, %rtid, 0;
    @!%p0 bra L_RA_WAIT;
    ld.shared.f32 %sum, [%rd_sm];
    cvt.rn.f32.u32 %invd, %d;
    div.rn.f32 %mean, %sum, %invd;
    add.f32 %mean, %mean, %eps;
    sqrt.rn.f32 %rstd, %mean;
    rcp.rn.f32 %rstd, %rstd;
    st.shared.f32 [%rd_sm], %rstd;
    mul.wide.u32 %off4, %row, 4;
    add.u64 %addr2, %rd_rstd, %off4;
    st.global.f32 [%addr2], %rstd;
L_RA_WAIT:
    bar.sync 0;
    ld.shared.f32 %rstd, [%rd_sm];

    mov.u32 %i, %rtid;
L_RA_OUT:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra L_RA_DONE;
    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr, %rd_h, %off4;
    ld.global.f32 %vh, [%addr];
    add.u64 %addr2, %rd_w, %off4;
    ld.global.f32 %w, [%addr2];
    mul.f32 %outv, %vh, %rstd;
    mul.f32 %outv, %outv, %w;
    @%p2 bra L_RA_ST_BF16;
    cvt.rn.f16.f32 %hf0, %outv;
    mov.b16 %h0, %hf0;
    bra L_RA_STORE;
L_RA_ST_BF16:
    mov.b32 %rb, %outv;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
L_RA_STORE:
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_y, %off2;
    st.global.u16 [%addr], %h0;
    add.u32 %i, %i, %rntid;
    bra L_RA_OUT;
L_RA_DONE:
    ret;
}

// =========================================================================
// 3. nc_add_f32_half_out_f32: out_f32[i] = a_f32[i] + f32(b_u16[i])
// Grid: ceil(n/256), Block: 256
// =========================================================================
.visible .entry nc_add_f32_half_out_f32(
    .param .u64 p_out_f32,
    .param .u64 p_a_f32,
    .param .u64 p_b_u16,
    .param .u32 p_n,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0;
    .reg .f16 %hf0;
    .reg .u32 %r0, %r1, %r2, %idx, %n, %mode, %rb;
    .reg .u64 %rd_out, %rd_a, %rd_b, %off4, %off2, %addr;
    .reg .f32 %fa, %fb, %fc;

    ld.param.u64 %rd_out, [p_out_f32];
    ld.param.u64 %rd_a, [p_a_f32];
    ld.param.u64 %rd_b, [p_b_u16];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %n;
    @%p0 bra L_A3_DONE;

    mul.wide.u32 %off4, %idx, 4;
    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %rd_a, %off4;
    ld.global.f32 %fa, [%addr];
    add.u64 %addr, %rd_b, %off2;
    ld.global.u16 %h0, [%addr];
    setp.eq.u32 %p1, %mode, 1;
    @%p1 bra L_A3_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %fb, %hf0;
    bra L_A3_ST;
L_A3_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %fb, %rb;
L_A3_ST:
    add.f32 %fc, %fa, %fb;
    add.u64 %addr, %rd_out, %off4;
    st.global.f32 [%addr], %fc;
L_A3_DONE:
    ret;
}

// =========================================================================
// 4. nc_rmsnorm_bwd_half_add_dx_f32:
//    Native BF16/FP16 dy + FP32 x,w,rstd -> fused dx_out (overwrite or +=) + atomic FP32 dw!
// Grid: rows, Block: 256
// =========================================================================
.visible .entry nc_rmsnorm_bwd_half_add_dx_f32(
    .param .u64 p_dx_f32,
    .param .u64 p_dw_f32,
    .param .u64 p_dy_u16,
    .param .u64 p_x_f32,
    .param .u64 p_w_f32,
    .param .u64 p_rstd_f32,
    .param .u32 p_d,
    .param .u32 p_mode,
    .param .u32 p_accum_dx
) {
    .shared .align 4 .f32 s_buf[256];
    .reg .pred %p<5>;
    .reg .u16 %h0;
    .reg .f16 %hf0;
    .reg .u32 %rtid, %rntid, %row, %d, %i, %stride, %mode, %acc, %rb;
    .reg .u64 %rd_dx, %rd_dw, %rd_dy, %rd_x, %rd_w, %rd_rstd, %rd_sm, %off_row4, %off_row2, %off4, %off2, %addr, %addr2;
    .reg .f32 %rstd, %dot, %dy, %x, %w, %g, %invd, %coef, %dx, %dx_old, %dw_add, %other, %old;

    ld.param.u64 %rd_dx, [p_dx_f32];
    ld.param.u64 %rd_dw, [p_dw_f32];
    ld.param.u64 %rd_dy, [p_dy_u16];
    ld.param.u64 %rd_x, [p_x_f32];
    ld.param.u64 %rd_w, [p_w_f32];
    ld.param.u64 %rd_rstd, [p_rstd_f32];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %mode, [p_mode];
    ld.param.u32 %acc, [p_accum_dx];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    mov.u64 %rd_sm, s_buf;
    setp.eq.u32 %p2, %mode, 1;
    setp.ne.u32 %p3, %acc, 0;

    mul.wide.u32 %off4, %row, 4;
    add.u64 %addr, %rd_rstd, %off4;
    ld.global.f32 %rstd, [%addr];

    mul.wide.u32 %off_row4, %row, %d;
    shl.b64 %off_row2, %off_row4, 1;
    shl.b64 %off_row4, %off_row4, 2;
    add.u64 %rd_dx, %rd_dx, %off_row4;
    add.u64 %rd_x, %rd_x, %off_row4;
    add.u64 %rd_dy, %rd_dy, %off_row2;

    mov.f32 %dot, 0f00000000;
    mov.u32 %i, %rtid;
L_RB_DOT:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra L_RB_DOT_DONE;
    mul.wide.u32 %off4, %i, 4;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_dy, %off2;
    ld.global.u16 %h0, [%addr];
    @%p2 bra L_RB_LD1_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %dy, %hf0;
    bra L_RB_DOT_CONT;
L_RB_LD1_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %dy, %rb;
L_RB_DOT_CONT:
    add.u64 %addr, %rd_x, %off4;
    ld.global.f32 %x, [%addr];
    add.u64 %addr2, %rd_w, %off4;
    ld.global.f32 %w, [%addr2];
    mul.f32 %g, %dy, %w;
    fma.rn.f32 %dot, %g, %x, %dot;
    add.u32 %i, %i, %rntid;
    bra L_RB_DOT;
L_RB_DOT_DONE:
    mul.wide.u32 %off4, %rtid, 4;
    add.u64 %addr, %rd_sm, %off4;
    st.shared.f32 [%addr], %dot;
    bar.sync 0;

    mov.u32 %stride, 128;
L_RB_RED:
    setp.eq.u32 %p0, %stride, 0;
    @%p0 bra L_RB_RED_DONE;
    setp.lt.u32 %p1, %rtid, %stride;
    @!%p1 bra L_RB_RED_SKIP;
    add.u32 %i, %rtid, %stride;
    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr2, %rd_sm, %off4;
    ld.shared.f32 %other, [%addr2];
    ld.shared.f32 %dot, [%addr];
    add.f32 %dot, %dot, %other;
    st.shared.f32 [%addr], %dot;
L_RB_RED_SKIP:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_RB_RED;
L_RB_RED_DONE:
    ld.shared.f32 %dot, [%rd_sm];
    cvt.rn.f32.u32 %invd, %d;
    div.rn.f32 %coef, %dot, %invd;
    mul.f32 %coef, %coef, %rstd;
    mul.f32 %coef, %coef, %rstd;

    mov.u32 %i, %rtid;
L_RB_OUT:
    setp.ge.u32 %p0, %i, %d;
    @%p0 bra L_RB_DONE;
    mul.wide.u32 %off4, %i, 4;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_dy, %off2;
    ld.global.u16 %h0, [%addr];
    @%p2 bra L_RB_LD2_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %dy, %hf0;
    bra L_RB_OUT_CONT;
L_RB_LD2_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %dy, %rb;
L_RB_OUT_CONT:
    add.u64 %addr, %rd_x, %off4;
    ld.global.f32 %x, [%addr];
    add.u64 %addr2, %rd_w, %off4;
    ld.global.f32 %w, [%addr2];

    mul.f32 %dw_add, %dy, %x;
    mul.f32 %dw_add, %dw_add, %rstd;
    add.u64 %addr2, %rd_dw, %off4;
    atom.global.add.f32 %old, [%addr2], %dw_add;

    mul.f32 %g, %dy, %w;
    mul.f32 %dx, %coef, %x;
    sub.f32 %dx, %g, %dx;
    mul.f32 %dx, %dx, %rstd;
    add.u64 %addr, %rd_dx, %off4;
    @!%p3 bra L_RB_ST_ONLY;
    ld.global.f32 %dx_old, [%addr];
    add.f32 %dx, %dx_old, %dx;
L_RB_ST_ONLY:
    st.global.f32 [%addr], %dx;
    add.u32 %i, %i, %rntid;
    bra L_RB_OUT;
L_RB_DONE:
    ret;
}

// =========================================================================
// 5. nc_rope_batched_half_u16: In-place HalfSplit RoPE on native BF16/FP16
// Grid: (n_heads, bsz * seq_len, 1), Block: half_dim (<=256)
// =========================================================================
.visible .entry nc_rope_batched_half_u16(
    .param .u64 p_vec_u16,
    .param .u64 p_cos_f32,
    .param .u64 p_sin_f32,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_hd,
    .param .u32 p_is_bwd,
    .param .u32 p_mode
) {
    .reg .pred %p<4>;
    .reg .u16 %h0, %h1;
    .reg .f16 %hf0, %hf1;
    .reg .u32 %h, %t, %i, %seq, %nh, %hd, %half, %pos, %is_bwd, %mode, %base, %idx0, %idx1, %tab, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_v, %rd_c, %rd_s, %off2, %off4, %addr0, %addr1, %addr_c, %addr_s;
    .reg .f32 %x0, %x1, %cv, %sv, %y0, %y1, %tmp;

    ld.param.u64 %rd_v, [p_vec_u16];
    ld.param.u64 %rd_c, [p_cos_f32];
    ld.param.u64 %rd_s, [p_sin_f32];
    ld.param.u32 %seq, [p_seq_len];
    ld.param.u32 %nh, [p_n_heads];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %is_bwd, [p_is_bwd];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %h, %ctaid.x;
    mov.u32 %t, %ctaid.y;
    mov.u32 %i, %tid.x;
    shr.u32 %half, %hd, 1;
    setp.ge.u32 %p0, %i, %half;
    @%p0 bra L_RP_DONE;

    setp.eq.u32 %p1, %mode, 1;
    setp.ne.u32 %p2, %is_bwd, 0;

    rem.u32 %pos, %t, %seq;
    mad.lo.u32 %tab, %pos, %half, %i;
    mul.wide.u32 %off4, %tab, 4;
    add.u64 %addr_c, %rd_c, %off4;
    add.u64 %addr_s, %rd_s, %off4;
    ld.global.f32 %cv, [%addr_c];
    ld.global.f32 %sv, [%addr_s];

    mad.lo.u32 %base, %t, %nh, %h;
    mad.lo.u32 %idx0, %base, %hd, %i;
    add.u32 %idx1, %idx0, %half;
    mul.wide.u32 %off2, %idx0, 2;
    add.u64 %addr0, %rd_v, %off2;
    mul.wide.u32 %off2, %idx1, 2;
    add.u64 %addr1, %rd_v, %off2;

    ld.global.u16 %h0, [%addr0];
    ld.global.u16 %h1, [%addr1];
    @%p1 bra L_RP_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %x0, %hf0;
    mov.b16 %hf1, %h1;
    cvt.f32.f16 %x1, %hf1;
    bra L_RP_CALC;
L_RP_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %x0, %rb;
    cvt.u32.u16 %rb, %h1;
    shl.b32 %rb, %rb, 16;
    mov.b32 %x1, %rb;

L_RP_CALC:
    @%p2 bra L_RP_BWD;
    // Forward: y0 = x0*c - x1*s, y1 = x0*s + x1*c
    mul.f32 %y0, %x0, %cv;
    mul.f32 %tmp, %x1, %sv;
    sub.f32 %y0, %y0, %tmp;
    mul.f32 %y1, %x0, %sv;
    fma.rn.f32 %y1, %x1, %cv, %y1;
    bra L_RP_ST;
L_RP_BWD:
    // Backward: y0 = x0*c + x1*s, y1 = -x0*s + x1*c
    mul.f32 %y0, %x0, %cv;
    fma.rn.f32 %y0, %x1, %sv, %y0;
    mul.f32 %y1, %x1, %cv;
    mul.f32 %tmp, %x0, %sv;
    sub.f32 %y1, %y1, %tmp;

L_RP_ST:
    @%p1 bra L_RP_ST_BF16;
    cvt.rn.f16.f32 %hf0, %y0;
    mov.b16 %h0, %hf0;
    cvt.rn.f16.f32 %hf1, %y1;
    mov.b16 %h1, %hf1;
    bra L_RP_WR;
L_RP_ST_BF16:
    mov.b32 %rb, %y0;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;

    mov.b32 %rb, %y1;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h1, %rb;

L_RP_WR:
    st.global.u16 [%addr0], %h0;
    st.global.u16 [%addr1], %h1;
L_RP_DONE:
    ret;
}

// =========================================================================
// 6. nc_swiglu_fwd_train_u16: out_u16 = half(silu(f32(gate_u16)) * f32(up_u16))
// Grid: ceil(n/256), Block: 256
// =========================================================================
.visible .entry nc_swiglu_fwd_train_u16(
    .param .u64 p_out_u16,
    .param .u64 p_gate_u16,
    .param .u64 p_up_u16,
    .param .u32 p_n,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0, %h1;
    .reg .f16 %hf0, %hf1;
    .reg .u32 %r0, %r1, %r2, %idx, %n, %mode, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_out, %rd_g, %rd_u, %off2, %addr;
    .reg .f32 %g, %u, %ng, %e, %sig, %silu, %outv;

    ld.param.u64 %rd_out, [p_out_u16];
    ld.param.u64 %rd_g, [p_gate_u16];
    ld.param.u64 %rd_u, [p_up_u16];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %n;
    @%p0 bra L_SWF_DONE;

    setp.eq.u32 %p1, %mode, 1;
    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %rd_g, %off2;
    ld.global.u16 %h0, [%addr];
    add.u64 %addr, %rd_u, %off2;
    ld.global.u16 %h1, [%addr];

    @%p1 bra L_SWF_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %g, %hf0;
    mov.b16 %hf1, %h1;
    cvt.f32.f16 %u, %hf1;
    bra L_SWF_CALC;
L_SWF_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %g, %rb;
    cvt.u32.u16 %rb, %h1;
    shl.b32 %rb, %rb, 16;
    mov.b32 %u, %rb;

L_SWF_CALC:
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 0f3FB8AA3B; // log2(e)
    ex2.approx.f32 %e, %ng;
    add.f32 %e, %e, 0f3F800000;
    rcp.rn.f32 %sig, %e;
    mul.f32 %silu, %g, %sig;
    mul.f32 %outv, %silu, %u;

    @%p1 bra L_SWF_ST_BF16;
    cvt.rn.f16.f32 %hf0, %outv;
    mov.b16 %h0, %hf0;
    bra L_SWF_WR;
L_SWF_ST_BF16:
    mov.b32 %rb, %outv;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
L_SWF_WR:
    add.u64 %addr, %rd_out, %off2;
    st.global.u16 [%addr], %h0;
L_SWF_DONE:
    ret;
}

// =========================================================================
// 7. nc_swiglu_bwd_u16: native BF16/FP16 (d_out, gate, up) -> (d_gate, d_up)
// Grid: ceil(n/256), Block: 256
// =========================================================================
.visible .entry nc_swiglu_bwd_u16(
    .param .u64 p_dg_u16,
    .param .u64 p_du_u16,
    .param .u64 p_do_u16,
    .param .u64 p_g_u16,
    .param .u64 p_u_u16,
    .param .u32 p_n,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0, %h1, %h2;
    .reg .f16 %hf0, %hf1, %hf2;
    .reg .u32 %r0, %r1, %r2, %idx, %n, %mode, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_dg, %rd_du, %rd_do, %rd_g, %rd_u, %off2, %addr;
    .reg .f32 %dout, %g, %u, %ng, %e, %sig, %silu, %one_m_sig, %dsilu, %dg, %du;

    ld.param.u64 %rd_dg, [p_dg_u16];
    ld.param.u64 %rd_du, [p_du_u16];
    ld.param.u64 %rd_do, [p_do_u16];
    ld.param.u64 %rd_g, [p_g_u16];
    ld.param.u64 %rd_u, [p_u_u16];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %n;
    @%p0 bra L_SWB_DONE;

    setp.eq.u32 %p1, %mode, 1;
    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %rd_do, %off2;
    ld.global.u16 %h0, [%addr];
    add.u64 %addr, %rd_g, %off2;
    ld.global.u16 %h1, [%addr];
    add.u64 %addr, %rd_u, %off2;
    ld.global.u16 %h2, [%addr];

    @%p1 bra L_SWB_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %dout, %hf0;
    mov.b16 %hf1, %h1;
    cvt.f32.f16 %g, %hf1;
    mov.b16 %hf2, %h2;
    cvt.f32.f16 %u, %hf2;
    bra L_SWB_CALC;
L_SWB_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %dout, %rb;
    cvt.u32.u16 %rb, %h1;
    shl.b32 %rb, %rb, 16;
    mov.b32 %g, %rb;
    cvt.u32.u16 %rb, %h2;
    shl.b32 %rb, %rb, 16;
    mov.b32 %u, %rb;

L_SWB_CALC:
    neg.f32 %ng, %g;
    mul.f32 %ng, %ng, 0f3FB8AA3B;
    ex2.approx.f32 %e, %ng;
    add.f32 %e, %e, 0f3F800000;
    rcp.rn.f32 %sig, %e;
    mul.f32 %silu, %g, %sig;
    mul.f32 %du, %dout, %silu;

    sub.f32 %one_m_sig, 0f3F800000, %sig;
    fma.rn.f32 %dsilu, %g, %one_m_sig, 0f3F800000;
    mul.f32 %dsilu, %sig, %dsilu;
    mul.f32 %dg, %dout, %u;
    mul.f32 %dg, %dg, %dsilu;

    @%p1 bra L_SWB_ST_BF16;
    cvt.rn.f16.f32 %hf0, %dg;
    mov.b16 %h0, %hf0;
    cvt.rn.f16.f32 %hf1, %du;
    mov.b16 %h1, %hf1;
    bra L_SWB_WR;
L_SWB_ST_BF16:
    mov.b32 %rb, %dg;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;

    mov.b32 %rb, %du;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h1, %rb;

L_SWB_WR:
    add.u64 %addr, %rd_dg, %off2;
    st.global.u16 [%addr], %h0;
    add.u64 %addr, %rd_du, %off2;
    st.global.u16 [%addr], %h1;
L_SWB_DONE:
    ret;
}

// =========================================================================
// 8. nc_bshd_to_bhsd_expand_u16: Pure 2-byte BSHD -> BHSD GQA expand
// Grid: ceil(bc * n_src_h * groups * seq_len * hd / 256), Block: 256
// =========================================================================
.visible .entry nc_bshd_to_bhsd_expand_u16(
    .param .u64 p_dst_u16,
    .param .u64 p_src_u16,
    .param .u32 p_b0,
    .param .u32 p_bc,
    .param .u32 p_seq,
    .param .u32 p_nsrc_h,
    .param .u32 p_groups,
    .param .u32 p_hd
) {
    .reg .pred %p0;
    .reg .u16 %h0;
    .reg .u32 %r0, %r1, %r2, %idx, %total, %b0, %bc, %seq, %nsrc_h, %groups, %hd, %nh_out;
    .reg .u32 %d, %tmp, %s, %ho, %b_rel, %b_abs, %hs, %src_idx;
    .reg .u64 %rd_dst, %rd_src, %off2, %addr;

    ld.param.u64 %rd_dst, [p_dst_u16];
    ld.param.u64 %rd_src, [p_src_u16];
    ld.param.u32 %b0, [p_b0];
    ld.param.u32 %bc, [p_bc];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %nsrc_h, [p_nsrc_h];
    ld.param.u32 %groups, [p_groups];
    ld.param.u32 %hd, [p_hd];

    mul.lo.u32 %nh_out, %nsrc_h, %groups;
    mul.lo.u32 %total, %bc, %nh_out;
    mul.lo.u32 %total, %total, %seq;
    mul.lo.u32 %total, %total, %hd;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %total;
    @%p0 bra L_EX_DONE;

    rem.u32 %d, %idx, %hd;
    div.u32 %tmp, %idx, %hd;
    rem.u32 %s, %tmp, %seq;
    div.u32 %tmp, %tmp, %seq;
    rem.u32 %ho, %tmp, %nh_out;
    div.u32 %b_rel, %tmp, %nh_out;

    add.u32 %b_abs, %b0, %b_rel;
    div.u32 %hs, %ho, %groups;
    mad.lo.u32 %src_idx, %b_abs, %seq, %s;
    mad.lo.u32 %src_idx, %src_idx, %nsrc_h, %hs;
    mad.lo.u32 %src_idx, %src_idx, %hd, %d;

    mul.wide.u32 %off2, %src_idx, 2;
    add.u64 %addr, %rd_src, %off2;
    ld.global.u16 %h0, [%addr];
    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %rd_dst, %off2;
    st.global.u16 [%addr], %h0;
L_EX_DONE:
    ret;
}

// =========================================================================
// 9. nc_bhsd_to_bshd_reduce_u16: BHSD u16 -> BSHD u16 (sum `groups` in FP32)
// Grid: ceil(bc * seq * ndst_h * hd / 256), Block: 256
// =========================================================================
.visible .entry nc_bhsd_to_bshd_reduce_u16(
    .param .u64 p_dst_u16,
    .param .u64 p_src_u16,
    .param .u32 p_b0,
    .param .u32 p_bc,
    .param .u32 p_seq,
    .param .u32 p_ndst_h,
    .param .u32 p_groups,
    .param .u32 p_hd,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0;
    .reg .f16 %hf0;
    .reg .u32 %r0, %r1, %r2, %idx, %total, %b0, %bc, %seq, %ndst_h, %groups, %hd, %mode, %nh_in;
    .reg .u32 %d, %tmp, %hdst, %s, %b_rel, %b_abs, %g, %hin, %src_idx, %dst_idx, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_dst, %rd_src, %off2, %addr;
    .reg .f32 %acc, %val;

    ld.param.u64 %rd_dst, [p_dst_u16];
    ld.param.u64 %rd_src, [p_src_u16];
    ld.param.u32 %b0, [p_b0];
    ld.param.u32 %bc, [p_bc];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %ndst_h, [p_ndst_h];
    ld.param.u32 %groups, [p_groups];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %mode, [p_mode];

    mul.lo.u32 %nh_in, %ndst_h, %groups;
    mul.lo.u32 %total, %bc, %seq;
    mul.lo.u32 %total, %total, %ndst_h;
    mul.lo.u32 %total, %total, %hd;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %total;
    @%p0 bra L_RD_DONE;

    setp.eq.u32 %p1, %mode, 1;
    rem.u32 %d, %idx, %hd;
    div.u32 %tmp, %idx, %hd;
    rem.u32 %hdst, %tmp, %ndst_h;
    div.u32 %tmp, %tmp, %ndst_h;
    rem.u32 %s, %tmp, %seq;
    div.u32 %b_rel, %tmp, %seq;

    mov.f32 %acc, 0f00000000;
    mov.u32 %g, 0;
L_RD_LOOP:
    setp.ge.u32 %p0, %g, %groups;
    @%p0 bra L_RD_LOOP_DONE;
    mad.lo.u32 %hin, %hdst, %groups, %g;
    mad.lo.u32 %src_idx, %b_rel, %nh_in, %hin;
    mad.lo.u32 %src_idx, %src_idx, %seq, %s;
    mad.lo.u32 %src_idx, %src_idx, %hd, %d;
    mul.wide.u32 %off2, %src_idx, 2;
    add.u64 %addr, %rd_src, %off2;
    ld.global.u16 %h0, [%addr];
    @%p1 bra L_RD_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %val, %hf0;
    bra L_RD_ACC;
L_RD_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %val, %rb;
L_RD_ACC:
    add.f32 %acc, %acc, %val;
    add.u32 %g, %g, 1;
    bra L_RD_LOOP;
L_RD_LOOP_DONE:
    @%p1 bra L_RD_ST_BF16;
    cvt.rn.f16.f32 %hf0, %acc;
    mov.b16 %h0, %hf0;
    bra L_RD_WR;
L_RD_ST_BF16:
    mov.b32 %rb, %acc;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
L_RD_WR:
    add.u32 %b_abs, %b0, %b_rel;
    mad.lo.u32 %dst_idx, %b_abs, %seq, %s;
    mad.lo.u32 %dst_idx, %dst_idx, %ndst_h, %hdst;
    mad.lo.u32 %dst_idx, %dst_idx, %hd, %d;
    mul.wide.u32 %off2, %dst_idx, 2;
    add.u64 %addr, %rd_dst, %off2;
    st.global.u16 [%addr], %h0;
L_RD_DONE:
    ret;
}

// =========================================================================
// 10. nc_causal_softmax_lse_u16: In-place BF16/FP16 causal softmax + FP32 LSE
// Grid: bh * seq_len, Block: 256
// =========================================================================
.visible .entry nc_causal_softmax_lse_u16(
    .param .u64 p_mat_u16,
    .param .u64 p_lse_f32,
    .param .u32 p_lse_off,
    .param .u32 p_seq,
    .param .u32 p_mode
) {
    .shared .align 4 .f32 s_buf[256];
    .reg .pred %p<4>;
    .reg .u16 %h0;
    .reg .f16 %hf0;
    .reg .u32 %row, %rtid, %rntid, %seq, %mode, %lse_off, %qpos, %limit, %j, %stride, %rb, %rlsb, %rrnd, %lse_idx;
    .reg .u64 %rd_mat, %rd_lse, %rd_sm, %row_off2, %off2, %off4, %addr, %addr2;
    .reg .f32 %m, %sum, %v, %e, %inv_s, %lse, %other, %p_val;

    ld.param.u64 %rd_mat, [p_mat_u16];
    ld.param.u64 %rd_lse, [p_lse_f32];
    ld.param.u32 %lse_off, [p_lse_off];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    mov.u64 %rd_sm, s_buf;
    setp.eq.u32 %p2, %mode, 1;

    rem.u32 %qpos, %row, %seq;
    add.u32 %limit, %qpos, 1;
    mul.wide.u32 %row_off2, %row, %seq;
    shl.b64 %row_off2, %row_off2, 1;
    add.u64 %rd_mat, %rd_mat, %row_off2;

    // Pass 1: max over [0..limit)
    mov.f32 %m, 0fFF7FFFFF;
    mov.u32 %j, %rtid;
L_SM_MAX:
    setp.ge.u32 %p0, %j, %limit;
    @%p0 bra L_SM_MAX_DONE;
    mul.wide.u32 %off2, %j, 2;
    add.u64 %addr, %rd_mat, %off2;
    ld.global.u16 %h0, [%addr];
    @%p2 bra L_SM_LD1_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %v, %hf0;
    bra L_SM_MUPD;
L_SM_LD1_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %v, %rb;
L_SM_MUPD:
    max.f32 %m, %m, %v;
    add.u32 %j, %j, %rntid;
    bra L_SM_MAX;
L_SM_MAX_DONE:
    mul.wide.u32 %off4, %rtid, 4;
    add.u64 %addr, %rd_sm, %off4;
    st.shared.f32 [%addr], %m;
    bar.sync 0;

    mov.u32 %stride, 128;
L_SM_MRED:
    setp.eq.u32 %p0, %stride, 0;
    @%p0 bra L_SM_MRED_DONE;
    setp.lt.u32 %p1, %rtid, %stride;
    @!%p1 bra L_SM_MRED_SKIP;
    add.u32 %j, %rtid, %stride;
    mul.wide.u32 %off4, %j, 4;
    add.u64 %addr2, %rd_sm, %off4;
    ld.shared.f32 %other, [%addr2];
    ld.shared.f32 %m, [%addr];
    max.f32 %m, %m, %other;
    st.shared.f32 [%addr], %m;
L_SM_MRED_SKIP:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_SM_MRED;
L_SM_MRED_DONE:
    ld.shared.f32 %m, [%rd_sm];

    // Pass 2: sum exp(v - m)
    mov.f32 %sum, 0f00000000;
    mov.u32 %j, %rtid;
L_SM_SUM:
    setp.ge.u32 %p0, %j, %limit;
    @%p0 bra L_SM_SUM_DONE;
    mul.wide.u32 %off2, %j, 2;
    add.u64 %addr, %rd_mat, %off2;
    ld.global.u16 %h0, [%addr];
    @%p2 bra L_SM_LD2_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %v, %hf0;
    bra L_SM_SUPD;
L_SM_LD2_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %v, %rb;
L_SM_SUPD:
    sub.f32 %e, %v, %m;
    mul.f32 %e, %e, 0f3FB8AA3B;
    ex2.approx.f32 %e, %e;
    add.f32 %sum, %sum, %e;
    add.u32 %j, %j, %rntid;
    bra L_SM_SUM;
L_SM_SUM_DONE:
    mul.wide.u32 %off4, %rtid, 4;
    add.u64 %addr, %rd_sm, %off4;
    st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.u32 %stride, 128;
L_SM_SRED:
    setp.eq.u32 %p0, %stride, 0;
    @%p0 bra L_SM_SRED_DONE;
    setp.lt.u32 %p1, %rtid, %stride;
    @!%p1 bra L_SM_SRED_SKIP;
    add.u32 %j, %rtid, %stride;
    mul.wide.u32 %off4, %j, 4;
    add.u64 %addr2, %rd_sm, %off4;
    ld.shared.f32 %other, [%addr2];
    ld.shared.f32 %sum, [%addr];
    add.f32 %sum, %sum, %other;
    st.shared.f32 [%addr], %sum;
L_SM_SRED_SKIP:
    bar.sync 0;
    shr.u32 %stride, %stride, 1;
    bra L_SM_SRED;
L_SM_SRED_DONE:
    ld.shared.f32 %sum, [%rd_sm];
    rcp.rn.f32 %inv_s, %sum;

    setp.eq.u32 %p0, %rtid, 0;
    @!%p0 bra L_SM_NORM;
    lg2.approx.f32 %lse, %sum;
    mul.f32 %lse, %lse, 0f3F317218; // ln(2)
    add.f32 %lse, %m, %lse;
    add.u32 %lse_idx, %lse_off, %row;
    mul.wide.u32 %off4, %lse_idx, 4;
    add.u64 %addr2, %rd_lse, %off4;
    st.global.f32 [%addr2], %lse;

L_SM_NORM:
    // Pass 3: write normalized P (j < limit) and 0 (j >= limit) directly as half!
    mov.u32 %j, %rtid;
L_SM_WR:
    setp.ge.u32 %p0, %j, %seq;
    @%p0 bra L_SM_DONE;
    mul.wide.u32 %off2, %j, 2;
    add.u64 %addr, %rd_mat, %off2;
    setp.ge.u32 %p1, %j, %limit;
    @%p1 bra L_SM_ZERO;
    ld.global.u16 %h0, [%addr];
    @%p2 bra L_SM_LD3_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %v, %hf0;
    bra L_SM_PVAL;
L_SM_LD3_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %v, %rb;
L_SM_PVAL:
    sub.f32 %e, %v, %m;
    mul.f32 %e, %e, 0f3FB8AA3B;
    ex2.approx.f32 %e, %e;
    mul.f32 %p_val, %e, %inv_s;
    @%p2 bra L_SM_ST_BF16;
    cvt.rn.f16.f32 %hf0, %p_val;
    mov.b16 %h0, %hf0;
    bra L_SM_ST;
L_SM_ST_BF16:
    mov.b32 %rb, %p_val;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
    bra L_SM_ST;
L_SM_ZERO:
    mov.u16 %h0, 0;
L_SM_ST:
    st.global.u16 [%addr], %h0;
    add.u32 %j, %j, %rntid;
    bra L_SM_WR;
L_SM_DONE:
    ret;
}

// =========================================================================
// 11. nc_attn_row_d_bhsd_u16: D[row] = sum_d(f32(O[row,d]) * f32(dO[row,d]))
// Grid: ceil(bh * seq / 256), Block: 256
// =========================================================================
.visible .entry nc_attn_row_d_bhsd_u16(
    .param .u64 p_d_vec,
    .param .u64 p_o_u16,
    .param .u64 p_do_u16,
    .param .u32 p_rows,
    .param .u32 p_hd,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0, %h1;
    .reg .f16 %hf0, %hf1;
    .reg .u32 %r0, %r1, %r2, %row, %rows, %hd, %mode, %d, %rb;
    .reg .u64 %rd_dv, %rd_o, %rd_do, %row_off2, %off2, %off4, %addr;
    .reg .f32 %acc, %vo, %vdo;

    ld.param.u64 %rd_dv, [p_d_vec];
    ld.param.u64 %rd_o, [p_o_u16];
    ld.param.u64 %rd_do, [p_do_u16];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %row, %r0, %r1, %r2;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_RDV_DONE;

    setp.eq.u32 %p1, %mode, 1;
    mul.wide.u32 %row_off2, %row, %hd;
    shl.b64 %row_off2, %row_off2, 1;
    add.u64 %rd_o, %rd_o, %row_off2;
    add.u64 %rd_do, %rd_do, %row_off2;

    mov.f32 %acc, 0f00000000;
    mov.u32 %d, 0;
L_RDV_LOOP:
    setp.ge.u32 %p0, %d, %hd;
    @%p0 bra L_RDV_ST;
    mul.wide.u32 %off2, %d, 2;
    add.u64 %addr, %rd_o, %off2;
    ld.global.u16 %h0, [%addr];
    add.u64 %addr, %rd_do, %off2;
    ld.global.u16 %h1, [%addr];
    @%p1 bra L_RDV_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %vo, %hf0;
    mov.b16 %hf1, %h1;
    cvt.f32.f16 %vdo, %hf1;
    bra L_RDV_FMA;
L_RDV_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %vo, %rb;
    cvt.u32.u16 %rb, %h1;
    shl.b32 %rb, %rb, 16;
    mov.b32 %vdo, %rb;
L_RDV_FMA:
    fma.rn.f32 %acc, %vo, %vdo, %acc;
    add.u32 %d, %d, 1;
    bra L_RDV_LOOP;
L_RDV_ST:
    mul.wide.u32 %off4, %row, 4;
    add.u64 %addr, %rd_dv, %off4;
    st.global.f32 [%addr], %acc;
L_RDV_DONE:
    ret;
}

// =========================================================================
// 12. nc_attn_recompute_p_u16: In-place BF16/FP16 P[row,j] = (j<=qpos) ? exp(S - lse) : 0
// Grid: ceil(bh * seq * seq / 256), Block: 256
// =========================================================================
.visible .entry nc_attn_recompute_p_u16(
    .param .u64 p_mat_u16,
    .param .u64 p_lse_f32,
    .param .u32 p_lse_off,
    .param .u32 p_bh,
    .param .u32 p_seq,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0;
    .reg .f16 %hf0;
    .reg .u32 %r0, %r1, %r2, %idx, %total, %bh, %seq, %mode, %lse_off, %row, %j, %qpos, %lse_idx, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_mat, %rd_lse, %off2, %off4, %addr;
    .reg .f32 %s, %lse, %e;

    ld.param.u64 %rd_mat, [p_mat_u16];
    ld.param.u64 %rd_lse, [p_lse_f32];
    ld.param.u32 %lse_off, [p_lse_off];
    ld.param.u32 %bh, [p_bh];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %mode, [p_mode];

    mul.lo.u32 %total, %bh, %seq;
    mul.lo.u32 %total, %total, %seq;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %total;
    @%p0 bra L_RP2_DONE;

    div.u32 %row, %idx, %seq;
    rem.u32 %j, %idx, %seq;
    rem.u32 %qpos, %row, %seq;

    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %rd_mat, %off2;
    setp.gt.u32 %p0, %j, %qpos;
    @%p0 bra L_RP2_ZERO;

    setp.eq.u32 %p1, %mode, 1;
    ld.global.u16 %h0, [%addr];
    @%p1 bra L_RP2_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %s, %hf0;
    bra L_RP2_EXP;
L_RP2_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %s, %rb;
L_RP2_EXP:
    add.u32 %lse_idx, %lse_off, %row;
    mul.wide.u32 %off4, %lse_idx, 4;
    add.u64 %rd_lse, %rd_lse, %off4;
    ld.global.f32 %lse, [%rd_lse];
    sub.f32 %e, %s, %lse;
    mul.f32 %e, %e, 0f3FB8AA3B;
    ex2.approx.f32 %e, %e;

    @%p1 bra L_RP2_ST_BF16;
    cvt.rn.f16.f32 %hf0, %e;
    mov.b16 %h0, %hf0;
    bra L_RP2_ST;
L_RP2_ST_BF16:
    mov.b32 %rb, %e;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
    bra L_RP2_ST;
L_RP2_ZERO:
    mov.u16 %h0, 0;
L_RP2_ST:
    st.global.u16 [%addr], %h0;
L_RP2_DONE:
    ret;
}

// =========================================================================
// 13. nc_attn_bwd_ds_u16: In-place BF16/FP16 dS = (j<=qpos) ? scale * P * (dP - D) : 0
// Grid: ceil(bh * seq * seq / 256), Block: 256
// =========================================================================
.visible .entry nc_attn_bwd_ds_u16(
    .param .u64 p_ds_u16,
    .param .u64 p_p_u16,
    .param .u64 p_d_vec_f32,
    .param .u32 p_bh,
    .param .u32 p_seq,
    .param .f32 p_scale,
    .param .u32 p_mode
) {
    .reg .pred %p<3>;
    .reg .u16 %h0, %h1;
    .reg .f16 %hf0, %hf1;
    .reg .u32 %r0, %r1, %r2, %idx, %total, %bh, %seq, %mode, %row, %j, %qpos, %rb, %rlsb, %rrnd;
    .reg .u64 %rd_ds, %rd_p, %rd_dv, %off2, %off4, %addr_ds, %addr_p, %addr_dv;
    .reg .f32 %dp, %pv, %dv, %scale, %ds;

    ld.param.u64 %rd_ds, [p_ds_u16];
    ld.param.u64 %rd_p, [p_p_u16];
    ld.param.u64 %rd_dv, [p_d_vec_f32];
    ld.param.u32 %bh, [p_bh];
    ld.param.u32 %seq, [p_seq];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %mode, [p_mode];

    mul.lo.u32 %total, %bh, %seq;
    mul.lo.u32 %total, %total, %seq;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %idx, %r0, %r1, %r2;
    setp.ge.u32 %p0, %idx, %total;
    @%p0 bra L_DS_DONE;

    div.u32 %row, %idx, %seq;
    rem.u32 %j, %idx, %seq;
    rem.u32 %qpos, %row, %seq;

    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr_ds, %rd_ds, %off2;
    setp.gt.u32 %p0, %j, %qpos;
    @%p0 bra L_DS_ZERO;

    setp.eq.u32 %p1, %mode, 1;
    add.u64 %addr_p, %rd_p, %off2;
    ld.global.u16 %h0, [%addr_ds];
    ld.global.u16 %h1, [%addr_p];
    @%p1 bra L_DS_LD_BF16;
    mov.b16 %hf0, %h0;
    cvt.f32.f16 %dp, %hf0;
    mov.b16 %hf1, %h1;
    cvt.f32.f16 %pv, %hf1;
    bra L_DS_CALC;
L_DS_LD_BF16:
    cvt.u32.u16 %rb, %h0;
    shl.b32 %rb, %rb, 16;
    mov.b32 %dp, %rb;
    cvt.u32.u16 %rb, %h1;
    shl.b32 %rb, %rb, 16;
    mov.b32 %pv, %rb;
L_DS_CALC:
    mul.wide.u32 %off4, %row, 4;
    add.u64 %addr_dv, %rd_dv, %off4;
    ld.global.f32 %dv, [%addr_dv];
    sub.f32 %ds, %dp, %dv;
    mul.f32 %ds, %ds, %pv;
    mul.f32 %ds, %ds, %scale;

    @%p1 bra L_DS_ST_BF16;
    cvt.rn.f16.f32 %hf0, %ds;
    mov.b16 %h0, %hf0;
    bra L_DS_ST;
L_DS_ST_BF16:
    mov.b32 %rb, %ds;
    shr.u32 %rlsb, %rb, 16;
    and.b32 %rlsb, %rlsb, 1;
    add.u32 %rrnd, %rlsb, 32767;
    add.u32 %rb, %rb, %rrnd;
    shr.u32 %rb, %rb, 16;
    cvt.u16.u32 %h0, %rb;
    bra L_DS_ST;
L_DS_ZERO:
    mov.u16 %h0, 0;
L_DS_ST:
    st.global.u16 [%addr_ds], %h0;
L_DS_DONE:
    ret;
}
"#;
