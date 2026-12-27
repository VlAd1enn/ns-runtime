//! NC CUDA v2 PTX 7.0 (`sm_70`+) compute kernels:
//! - Precision casts (`F32 <-> BF16`, `F32 <-> F16`) for Tensor Core GEMM
//! - Batched prefill & training kernels (`embedding`, `rmsnorm`, `add_bias`, `qk_rmsnorm`, `rope`, `kv_write`, `gqa_prefill_attn`)
//! - Shared-memory 16x16 tiled FP32 GEMM (`NN/NT/TN/TT`, alpha/beta) fallback when cuBLAS is unavailable
//! - Device-indirect single-token decode kernels for static-address CUDA Graph replay!

/// PTX 7.0 module for NC CUDA v2 batched prefill, Tensor-Core casts, tiled GEMM, and Graph-indirect decode.
pub const NC_CUDA_PTX_V2_MODULE: &str = r#"
.version 7.0
.target sm_70
.address_size 64

// =========================================================================
// 1. PRECISION CAST KERNELS (F32 <-> BF16, F32 <-> F16)
// =========================================================================

.visible .entry nc_cast_f32_to_bf16(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u16 %h<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.b32 %r5, %f0;
    shr.u32 %r6, %r5, 16;
    and.b32 %r6, %r6, 1;
    add.u32 %r6, %r6, 32767;
    add.u32 %r5, %r5, %r6;
    shr.u32 %r5, %r5, 16;
    cvt.u16.u32 %h0, %r5;

    mul.wide.u32 %rd4, %r4, 2;
    add.u64 %rd5, %rd0, %rd4;
    st.global.u16 [%rd5], %h0;
DONE:
    ret;
}

.visible .entry nc_cast_bf16_to_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u16 %h<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r4, 2;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.u16 %h0, [%rd3];
    cvt.u32.u16 %r5, %h0;
    shl.b32 %r5, %r5, 16;
    mov.b32 %f0, %r5;

    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}

.visible .entry nc_cast_f32_to_f16(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    cvt.rn.f16.f32 %h0, %f0;

    mul.wide.u32 %rd4, %r4, 2;
    add.u64 %rd5, %rd0, %rd4;
    st.global.b16 [%rd5], %h0;
DONE:
    ret;
}

.visible .entry nc_cast_f16_to_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r4, 2;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.b16 %h0, [%rd3];
    cvt.f32.f16 %f0, %h0;

    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}

// =========================================================================
// 2. BATCHED PREFILL & TRAINING FORWARD KERNELS
// =========================================================================

// grid.x = ceil(d / 256), grid.y = seq_len, block.x = 256
.visible .entry nc_embedding_batched_f32(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u64 p_ids,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u32 %r0, [p_d];

    mov.u32 %r1, %ctaid.y; // token index t
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4; // dim j
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4]; // token_id

    mul.wide.u32 %rd5, %r6, %r0;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f0, [%rd7];

    mul.wide.u32 %rd8, %r1, %r0;
    add.u64 %rd8, %rd8, %rd6;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

.visible .entry nc_embedding_batched_f16(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u64 p_ids,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u32 %r0, [p_d];

    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];

    mul.wide.u32 %rd5, %r6, %r0;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.b16 %h0, [%rd7];
    cvt.f32.f16 %f0, %h0;

    mul.wide.u32 %rd8, %r1, %r0;
    add.u64 %rd8, %rd8, %rd6;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

.visible .entry nc_embedding_batched_bf16(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u64 p_ids,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u16 %h<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_ids];
    ld.param.u32 %r0, [p_d];

    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];

    mul.wide.u32 %rd5, %r6, %r0;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.u16 %h0, [%rd7];
    cvt.u32.u16 %r7, %h0;
    shl.b32 %r7, %r7, 16;
    mov.b32 %f0, %r7;

    mul.wide.u32 %rd8, %r1, %r0;
    add.u64 %rd8, %rd8, %rd6;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

// Batched RMSNorm: grid.x = rows (S), block.x = 256.
.visible .entry nc_rmsnorm_batched_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_d,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem_rb[32];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_d];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r7, %ctaid.x; // row t
    mul.wide.u32 %rd10, %r7, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd0, %rd0, %rd10;
    add.u64 %rd1, %rd1, %rd10;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r1;
SUM_L:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra SUM_E;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r3, %r3, %r2;
    bra SUM_L;
SUM_E:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;

    and.b32 %r4, %r1, 31;
    shr.u32 %r5, %r1, 5;
    mov.u64 %rd5, smem_rb;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra SKIP_S;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f1;
SKIP_S:
    bar.sync 0;

    shr.u32 %r6, %r2, 5;
    setp.ge.u32 %p2, %r1, 32;
    @%p2 bra WAIT_R;
    setp.lt.u32 %p3, %r1, %r6;
    mov.f32 %f4, 0f00000000;
    @!%p3 bra RED_W;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f4, [%rd7];
RED_W:
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 8, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 4, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 2, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 1, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;

    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra WAIT_R;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f7, %f4, %f6;
    add.f32 %f7, %f7, %f0;
    sqrt.rn.f32 %f8, %f7;
    rcp.rn.f32 %f8, %f8;
    st.shared.f32 [%rd5], %f8;
WAIT_R:
    bar.sync 0;
    ld.shared.f32 %f8, [%rd5];

    mov.u32 %r3, %r1;
OUT_L:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd8, %rd2, %rd3;
    add.u64 %rd9, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f4, %f2, %f8;
    mul.f32 %f5, %f4, %f3;
    st.global.f32 [%rd9], %f5;
    add.u32 %r3, %r3, %r2;
    bra OUT_L;
DONE:
    ret;
}

// Batched bias add: dst[t, j] += bias[j]. grid.x = ceil(cols/256), grid.y = rows, block.x = 256.
.visible .entry nc_add_bias_batched_f32(
    .param .u64 p_dst,
    .param .u64 p_bias,
    .param .u32 p_cols
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u32 %r0, [p_cols];

    mov.u32 %r1, %ctaid.y; // row
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4; // col
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r1, %r0;
    cvt.u64.u32 %rd3, %r5;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd4, %rd0, %rd2;
    shl.b64 %rd5, %rd3, 2;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd6];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd4], %f2;
DONE:
    ret;
}

// Batched QK RMSNorm: vec[S, H, Hd]. grid.x = S * H, block.x = hd (power of 2 >= 32).
.visible .entry nc_qk_rmsnorm_batched_f32(
    .param .u64 p_vec,
    .param .u64 p_w,
    .param .u32 p_hd,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem_qkb[32];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_w];
    ld.param.u32 %r0, [p_hd];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r7, %ctaid.x; // combined (t * H + h)
    mul.wide.u32 %rd2, %r7, %r0;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd0, %rd0, %rd2;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r1;
L_SUM:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SUM_E;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r3, %r3, %r2;
    bra L_SUM;
L_SUM_E:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;
    add.f32 %f1, %f1, %f3;

    and.b32 %r4, %r1, 31;
    shr.u32 %r5, %r1, 5;
    mov.u64 %rd5, smem_qkb;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_SK;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f1;
L_SK:
    bar.sync 0;

    shr.u32 %r6, %r2, 5;
    setp.ge.u32 %p2, %r1, 32;
    @%p2 bra L_W;
    setp.lt.u32 %p3, %r1, %r6;
    mov.f32 %f4, 0f00000000;
    @!%p3 bra L_R;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f4, [%rd7];
L_R:
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 8, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 4, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 2, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 1, 31, 0xffffffff;
    add.f32 %f4, %f4, %f5;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra L_W;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f7, %f4, %f6;
    add.f32 %f7, %f7, %f0;
    sqrt.rn.f32 %f8, %f7;
    rcp.rn.f32 %f8, %f8;
    st.shared.f32 [%rd5], %f8;
L_W:
    bar.sync 0;
    ld.shared.f32 %f8, [%rd5];

    mov.u32 %r3, %r1;
L_OUT:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd8, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f4, %f2, %f8;
    mul.f32 %f5, %f4, %f3;
    st.global.f32 [%rd4], %f5;
    add.u32 %r3, %r3, %r2;
    bra L_OUT;
DONE:
    ret;
}

// Batched Half-Split RoPE: x[S, H, Hd]. grid.x = H, grid.y = S, block.x = hd/2.
.visible .entry nc_rope_batched_half_f32(
    .param .u64 p_vec,
    .param .u64 p_cos_table,
    .param .u64 p_sin_table,
    .param .u32 p_n_heads,
    .param .u32 p_hd,
    .param .u32 p_start_pos
) {
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos_table];
    ld.param.u64 %rd2, [p_sin_table];
    ld.param.u32 %r0, [p_n_heads];
    ld.param.u32 %r1, [p_hd];
    ld.param.u32 %r2, [p_start_pos];

    shr.u32 %r3, %r1, 1; // half = hd/2
    mov.u32 %r4, %tid.x; // pair i in 0..half
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra DONE;

    mov.u32 %r5, %ctaid.x; // head h
    mov.u32 %r6, %ctaid.y; // token index t
    add.u32 %r7, %r2, %r6; // pos = start_pos + t

    // cos/sin offset = (pos * half + i) * 4
    mul.wide.u32 %rd3, %r7, %r3;
    cvt.u64.u32 %rd4, %r4;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd5]; // cos
    ld.global.f32 %f1, [%rd6]; // sin

    // vec base = ((t * n_heads + h) * hd) * 4
    mad.lo.u32 %r8, %r6, %r0, %r5;
    mul.wide.u32 %rd7, %r8, %r1;
    add.u64 %rd8, %rd7, %rd4;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8; // &x1

    cvt.u64.u32 %rd10, %r3;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd9, %rd10; // &x2

    ld.global.f32 %f2, [%rd9];
    ld.global.f32 %f3, [%rd11];
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5;
    mul.f32 %f7, %f3, %f0;
    fma.rn.f32 %f8, %f2, %f1, %f7;
    st.global.f32 [%rd9], %f6;
    st.global.f32 [%rd11], %f8;
DONE:
    ret;
}

// Batched Interleaved RoPE: x[S, H, Hd]. grid.x = H, grid.y = S, block.x = hd/2.
.visible .entry nc_rope_batched_interleaved_f32(
    .param .u64 p_vec,
    .param .u64 p_cos_table,
    .param .u64 p_sin_table,
    .param .u32 p_n_heads,
    .param .u32 p_hd,
    .param .u32 p_start_pos
) {
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos_table];
    ld.param.u64 %rd2, [p_sin_table];
    ld.param.u32 %r0, [p_n_heads];
    ld.param.u32 %r1, [p_hd];
    ld.param.u32 %r2, [p_start_pos];

    shr.u32 %r3, %r1, 1;
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra DONE;

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ctaid.y;
    add.u32 %r7, %r2, %r6;

    mul.wide.u32 %rd3, %r7, %r3;
    cvt.u64.u32 %rd4, %r4;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd5];
    ld.global.f32 %f1, [%rd6];

    mad.lo.u32 %r8, %r6, %r0, %r5;
    mul.wide.u32 %rd7, %r8, %r1;
    shl.b64 %rd10, %rd4, 1; // 2*i
    add.u64 %rd8, %rd7, %rd10;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd11, %rd9, 4;

    ld.global.f32 %f2, [%rd9];
    ld.global.f32 %f3, [%rd11];
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5;
    mul.f32 %f7, %f3, %f0;
    fma.rn.f32 %f8, %f2, %f1, %f7;
    st.global.f32 [%rd9], %f6;
    st.global.f32 [%rd11], %f8;
DONE:
    ret;
}

// Batched KV-cache write: copies k[S, kv_dim] and v[S, kv_dim] into cache[start_pos..start_pos+S].
// grid.x = ceil(kv_dim/256), grid.y = S, block.x = 256.
.visible .entry nc_kv_write_batched_f32(
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_start_pos,
    .param .u32 p_kv_dim
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [p_k_cache];
    ld.param.u64 %rd1, [p_v_cache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u32 %r0, [p_start_pos];
    ld.param.u32 %r1, [p_kv_dim];

    mov.u32 %r2, %ctaid.y; // t
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5; // j
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra DONE;

    // src offset = (t * kv_dim + j) * 4
    mul.wide.u32 %rd4, %r2, %r1;
    cvt.u64.u32 %rd5, %r6;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f0, [%rd6];
    ld.global.f32 %f1, [%rd7];

    // dst offset = ((start_pos + t) * kv_dim + j) * 4
    add.u32 %r7, %r0, %r2;
    mul.wide.u32 %rd8, %r7, %r1;
    add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8;
    add.u64 %rd10, %rd1, %rd8;
    st.global.f32 [%rd9], %f0;
    st.global.f32 [%rd10], %f1;
DONE:
    ret;
}

// Batched Causal Online-Softmax GQA Attention for Prefill:
// grid.x = n_heads, grid.y = seq_len, block.x = hd (padded to multiple of 32, <= 256).
.visible .entry nc_gqa_prefill_attn_f32(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u32 p_start_pos,
    .param .u32 p_window,
    .param .u32 p_n_heads,
    .param .u32 p_kv_groups,
    .param .u32 p_kv_dim,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 smem_pdot[32];
    .reg .pred %p<6>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k_cache];
    ld.param.u64 %rd3, [p_v_cache];
    ld.param.u32 %r0, [p_start_pos];
    ld.param.u32 %r1, [p_window];
    ld.param.u32 %r16, [p_n_heads];
    ld.param.u32 %r2, [p_kv_groups];
    ld.param.u32 %r3, [p_kv_dim];
    ld.param.u32 %r4, [p_hd];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r5, %ctaid.x;   // head h
    mov.u32 %r17, %ctaid.y;  // token offset tok in 0..S
    add.u32 %r18, %r0, %r17; // cur_pos = start_pos + tok

    // t_start = (window == 0 || cur_pos + 1 <= window) ? 0 : (cur_pos + 1 - window)
    mov.u32 %r19, 0;
    setp.eq.u32 %p5, %r1, 0;
    @%p5 bra TS_DONE;
    add.u32 %r20, %r18, 1;
    setp.le.u32 %p5, %r20, %r1;
    @%p5 bra TS_DONE;
    sub.u32 %r19, %r20, %r1;
TS_DONE:

    // Offset p_q and p_out to row `tok` (row stride = n_heads * hd)
    mul.lo.u32 %r21, %r16, %r4;
    mul.wide.u32 %rd14, %r17, %r21;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd0, %rd0, %rd14;
    add.u64 %rd1, %rd1, %rd14;

    mov.u32 %r6, %tid.x;
    mov.u32 %r7, %ntid.x;
    div.u32 %r8, %r5, %r2;
    mul.lo.u32 %r9, %r8, %r4;
    mul.lo.u32 %r10, %r5, %r4;

    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p0, %r6, %r4;
    @!%p0 bra SKIP_Q;
    add.u32 %r11, %r10, %r6;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
SKIP_Q:

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;

    and.b32 %r12, %r6, 31;
    shr.u32 %r13, %r6, 5;
    shr.u32 %r14, %r7, 5;
    mov.u64 %rd6, smem_pdot;

    mov.u32 %r15, %r19; // t = t_start
T_LOOP:
    setp.gt.u32 %p1, %r15, %r18;
    @%p1 bra T_DONE;

    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    @!%p0 bra SKIP_KV;
    mul.wide.u32 %rd7, %r15, %r3;
    cvt.u64.u32 %rd8, %r9;
    cvt.u64.u32 %rd9, %r6;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd10, %rd2, %rd7;
    add.u64 %rd11, %rd3, %rd7;
    ld.global.f32 %f7, [%rd10];
    ld.global.f32 %f6, [%rd11];
    mul.f32 %f5, %f1, %f7;
SKIP_KV:

    shfl.sync.bfly.b32 %f8, %f5, 16, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 8, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 4, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 2, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 1, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;

    setp.ne.u32 %p2, %r12, 0;
    @%p2 bra SKIP_WSM;
    mul.wide.u32 %rd12, %r13, 4;
    add.u64 %rd13, %rd6, %rd12;
    st.shared.f32 [%rd13], %f5;
SKIP_WSM:
    bar.sync 0;

    setp.ge.u32 %p3, %r6, 32;
    @%p3 bra WAIT_DOT;
    setp.lt.u32 %p4, %r6, %r14;
    mov.f32 %f9, 0f00000000;
    @!%p4 bra RED_W0;
    mul.wide.u32 %rd12, %r6, 4;
    add.u64 %rd13, %rd6, %rd12;
    ld.shared.f32 %f9, [%rd13];
RED_W0:
    shfl.sync.bfly.b32 %f8, %f9, 16, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 8, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 4, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 2, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 1, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra WAIT_DOT;
    mul.f32 %f9, %f9, %f0;
    st.shared.f32 [%rd6], %f9;
WAIT_DOT:
    bar.sync 0;
    ld.shared.f32 %f10, [%rd6];
    bar.sync 0;

    max.f32 %f11, %f2, %f10;
    sub.f32 %f12, %f2, %f11;
    mul.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;

    sub.f32 %f13, %f10, %f11;
    mul.f32 %f13, %f13, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f13;

    fma.rn.f32 %f3, %f3, %f12, %f13;
    mul.f32 %f4, %f4, %f12;
    fma.rn.f32 %f4, %f13, %f6, %f4;
    mov.f32 %f2, %f11;

    add.u32 %r15, %r15, 1;
    bra T_LOOP;
T_DONE:
    @!%p0 bra DONE;
    div.rn.f32 %f14, %f4, %f3;
    add.u32 %r11, %r10, %r6;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f14;
DONE:
    ret;
}

// =========================================================================
// 3. SHARED-MEMORY 16x16 TILED GENERAL FP32 GEMM FALLBACK (NN/NT/TN/TT)
// C[M, N] = alpha * opA(A) * opB(B) + beta * C[M, N]
// grid.x = ceil(N/16), grid.y = ceil(M/16), block.x = 16, block.y = 16
// =========================================================================

.visible .entry nc_gemm_f32_tiled(
    .param .u64 p_c,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_trans_a,
    .param .u32 p_trans_b,
    .param .f32 p_alpha,
    .param .f32 p_beta
) {
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];
    .reg .pred %p<6>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_c];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_trans_a];
    ld.param.u32 %r4, [p_trans_b];
    ld.param.f32 %f0, [p_alpha];
    ld.param.f32 %f1, [p_beta];

    mov.u32 %r5, %tid.x;   // tx in 0..16
    mov.u32 %r6, %tid.y;   // ty in 0..16
    mov.u32 %r7, %ctaid.x; // bx
    mov.u32 %r8, %ctaid.y; // by

    shl.b32 %r9, %r8, 4;
    add.u32 %r9, %r9, %r6;  // row = by*16 + ty
    shl.b32 %r10, %r7, 4;
    add.u32 %r10, %r10, %r5; // col = bx*16 + tx

    shl.b32 %r11, %r6, 4;
    add.u32 %r11, %r11, %r5; // tile_idx = ty*16 + tx
    mul.wide.u32 %rd3, %r11, 4;
    mov.u64 %rd4, sA;
    add.u64 %rd4, %rd4, %rd3;
    mov.u64 %rd5, sB;
    add.u64 %rd5, %rd5, %rd3;

    mov.f32 %f2, 0f00000000; // acc = 0
    mov.u32 %r12, 0;         // k0 = 0
K_LOOP:
    setp.ge.u32 %p0, %r12, %r2;
    @%p0 bra K_DONE;

    // Load A[row, k0 + tx] (if trans_a==0: A_buf[row*K + kk], else A_buf[kk*M + row])
    add.u32 %r13, %r12, %r5; // kk_a = k0 + tx
    setp.lt.u32 %p1, %r9, %r0;
    setp.lt.u32 %p2, %r13, %r2;
    and.pred %p1, %p1, %p2;
    mov.f32 %f3, 0f00000000;
    @!%p1 bra STORE_A;
    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra A_TRANS;
    mul.wide.u32 %rd6, %r9, %r2;
    cvt.u64.u32 %rd7, %r13;
    bra A_LOAD;
A_TRANS:
    mul.wide.u32 %rd6, %r13, %r0;
    cvt.u64.u32 %rd7, %r9;
A_LOAD:
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.f32 %f3, [%rd6];
STORE_A:
    st.shared.f32 [%rd4], %f3;

    // Load B[k0 + ty, col] (if trans_b==0: B_buf[kk*N + col], else B_buf[col*K + kk])
    add.u32 %r14, %r12, %r6; // kk_b = k0 + ty
    setp.lt.u32 %p1, %r14, %r2;
    setp.lt.u32 %p2, %r10, %r1;
    and.pred %p1, %p1, %p2;
    mov.f32 %f4, 0f00000000;
    @!%p1 bra STORE_B;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra B_TRANS;
    mul.wide.u32 %rd6, %r14, %r1;
    cvt.u64.u32 %rd7, %r10;
    bra B_LOAD;
B_TRANS:
    mul.wide.u32 %rd6, %r10, %r2;
    cvt.u64.u32 %rd7, %r14;
B_LOAD:
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %f4, [%rd6];
STORE_B:
    st.shared.f32 [%rd5], %f4;

    bar.sync 0;

    // Inner 16-step dot product
    mov.u32 %r15, 0;
    shl.b32 %r16, %r6, 4; // ty * 16
    mov.u64 %rd8, sA;
    mov.u64 %rd9, sB;
INNER:
    setp.ge.u32 %p4, %r15, 16;
    @%p4 bra INNER_DONE;
    add.u32 %r17, %r16, %r15;
    mul.wide.u32 %rd10, %r17, 4;
    add.u64 %rd10, %rd8, %rd10;
    ld.shared.f32 %f5, [%rd10];

    shl.b32 %r18, %r15, 4;
    add.u32 %r18, %r18, %r5;
    mul.wide.u32 %rd11, %r18, 4;
    add.u64 %rd11, %rd9, %rd11;
    ld.shared.f32 %f6, [%rd11];

    fma.rn.f32 %f2, %f5, %f6, %f2;
    add.u32 %r15, %r15, 1;
    bra INNER;
INNER_DONE:
    bar.sync 0;
    add.u32 %r12, %r12, 16;
    bra K_LOOP;
K_DONE:
    setp.lt.u32 %p1, %r9, %r0;
    setp.lt.u32 %p2, %r10, %r1;
    and.pred %p1, %p1, %p2;
    @!%p1 bra DONE;
    mul.wide.u32 %rd6, %r9, %r1;
    cvt.u64.u32 %rd7, %r10;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    mul.f32 %f7, %f0, %f2;
    setp.eq.f32 %p5, %f1, 0f00000000;
    @%p5 bra WRITE_ONLY;
    ld.global.f32 %f8, [%rd6];
    fma.rn.f32 %f7, %f1, %f8, %f7;
WRITE_ONLY:
    st.global.f32 [%rd6], %f7;
DONE:
    ret;
}

// =========================================================================
// 4. DEVICE-INDIRECT DECODE KERNELS (STATIC-ADDRESS CUDA GRAPH REPLAY!)
// meta[0] = token_id, meta[1] = pos, meta[2] = t_start
// =========================================================================

.visible .entry nc_embedding_indirect_f32(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u64 p_meta,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_meta];
    ld.param.u32 %r1, [p_d];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    ld.global.u32 %r0, [%rd2]; // token_id = meta[0]
    mul.wide.u32 %rd3, %r0, %r1;
    cvt.u64.u32 %rd4, %r5;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd7, %rd0, %rd4;
    ld.global.f32 %f0, [%rd6];
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry nc_embedding_indirect_f16(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u64 p_meta,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_meta];
    ld.param.u32 %r1, [p_d];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    ld.global.u32 %r0, [%rd2];
    mul.wide.u32 %rd3, %r0, %r1;
    cvt.u64.u32 %rd4, %r5;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd6, %rd1, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd7, %rd0, %rd4;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f0, %h0;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry nc_embedding_indirect_bf16(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u64 p_meta,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u16 %h<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u64 %rd2, [p_meta];
    ld.param.u32 %r1, [p_d];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    ld.global.u32 %r0, [%rd2];
    mul.wide.u32 %rd3, %r0, %r1;
    cvt.u64.u32 %rd4, %r5;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd6, %rd1, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd7, %rd0, %rd4;
    ld.global.u16 %h0, [%rd6];
    cvt.u32.u16 %r6, %h0;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f0, %r6;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry nc_rope_indirect_half_f32(
    .param .u64 p_vec,
    .param .u64 p_cos_table,
    .param .u64 p_sin_table,
    .param .u64 p_meta,
    .param .u32 p_hd
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos_table];
    ld.param.u64 %rd2, [p_sin_table];
    ld.param.u64 %rd3, [p_meta];
    ld.param.u32 %r0, [p_hd];

    shr.u32 %r1, %r0, 1; // half
    mov.u32 %r2, %tid.x; // pair i
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;

    add.u64 %rd4, %rd3, 4;
    ld.global.u32 %r3, [%rd4]; // pos = meta[1]

    mul.wide.u32 %rd5, %r3, %r1;
    cvt.u64.u32 %rd6, %r2;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd1, %rd5;
    add.u64 %rd8, %rd2, %rd5;
    ld.global.f32 %f0, [%rd7];
    ld.global.f32 %f1, [%rd8];

    mov.u32 %r4, %ctaid.x; // head h
    mul.wide.u32 %rd9, %r4, %r0;
    add.u64 %rd9, %rd9, %rd6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd0, %rd9;
    cvt.u64.u32 %rd11, %r1;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd10, %rd11;

    ld.global.f32 %f2, [%rd10];
    ld.global.f32 %f3, [%rd12];
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5;
    mul.f32 %f7, %f3, %f0;
    fma.rn.f32 %f8, %f2, %f1, %f7;
    st.global.f32 [%rd10], %f6;
    st.global.f32 [%rd12], %f8;
DONE:
    ret;
}

.visible .entry nc_rope_indirect_interleaved_f32(
    .param .u64 p_vec,
    .param .u64 p_cos_table,
    .param .u64 p_sin_table,
    .param .u64 p_meta,
    .param .u32 p_hd
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos_table];
    ld.param.u64 %rd2, [p_sin_table];
    ld.param.u64 %rd3, [p_meta];
    ld.param.u32 %r0, [p_hd];

    shr.u32 %r1, %r0, 1;
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;

    add.u64 %rd4, %rd3, 4;
    ld.global.u32 %r3, [%rd4];

    mul.wide.u32 %rd5, %r3, %r1;
    cvt.u64.u32 %rd6, %r2;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd1, %rd5;
    add.u64 %rd8, %rd2, %rd5;
    ld.global.f32 %f0, [%rd7];
    ld.global.f32 %f1, [%rd8];

    mov.u32 %r4, %ctaid.x;
    mul.wide.u32 %rd9, %r4, %r0;
    shl.b64 %rd11, %rd6, 1;
    add.u64 %rd9, %rd9, %rd11;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd0, %rd9;
    add.u64 %rd12, %rd10, 4;

    ld.global.f32 %f2, [%rd10];
    ld.global.f32 %f3, [%rd12];
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5;
    mul.f32 %f7, %f3, %f0;
    fma.rn.f32 %f8, %f2, %f1, %f7;
    st.global.f32 [%rd10], %f6;
    st.global.f32 [%rd12], %f8;
DONE:
    ret;
}

.visible .entry nc_kv_write_indirect_f32(
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_meta,
    .param .u32 p_kv_dim
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [p_k_cache];
    ld.param.u64 %rd1, [p_v_cache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u64 %rd4, [p_meta];
    ld.param.u32 %r1, [p_kv_dim];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    add.u64 %rd5, %rd4, 4;
    ld.global.u32 %r0, [%rd5]; // pos = meta[1]

    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd8, %rd3, %rd6;
    ld.global.f32 %f0, [%rd7];
    ld.global.f32 %f1, [%rd8];

    mul.wide.u32 %rd9, %r0, %r1;
    cvt.u64.u32 %rd10, %r5;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd0, %rd9;
    add.u64 %rd11, %rd1, %rd9;
    st.global.f32 [%rd10], %f0;
    st.global.f32 [%rd11], %f1;
DONE:
    ret;
}

.visible .entry nc_gqa_decode_attn_indirect_f32(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_meta,
    .param .u32 p_kv_groups,
    .param .u32 p_kv_dim,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 smem_idot[32];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<15>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k_cache];
    ld.param.u64 %rd3, [p_v_cache];
    ld.param.u64 %rd14, [p_meta];
    ld.param.u32 %r2, [p_kv_groups];
    ld.param.u32 %r3, [p_kv_dim];
    ld.param.u32 %r4, [p_hd];
    ld.param.f32 %f0, [p_scale];

    // pos = meta[1], t_start = meta[2]
    add.u64 %rd15, %rd14, 4;
    ld.global.u32 %r1, [%rd15];
    add.u64 %rd15, %rd14, 8;
    ld.global.u32 %r0, [%rd15];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mov.u32 %r7, %ntid.x;
    div.u32 %r8, %r5, %r2;
    mul.lo.u32 %r9, %r8, %r4;
    mul.lo.u32 %r10, %r5, %r4;

    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p0, %r6, %r4;
    @!%p0 bra SKIP_Q;
    add.u32 %r11, %r10, %r6;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
SKIP_Q:

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;

    and.b32 %r12, %r6, 31;
    shr.u32 %r13, %r6, 5;
    shr.u32 %r14, %r7, 5;
    mov.u64 %rd6, smem_idot;

    mov.u32 %r15, %r0;
T_LOOP:
    setp.gt.u32 %p1, %r15, %r1;
    @%p1 bra T_DONE;

    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    @!%p0 bra SKIP_KV;
    mul.wide.u32 %rd7, %r15, %r3;
    cvt.u64.u32 %rd8, %r9;
    cvt.u64.u32 %rd9, %r6;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd10, %rd2, %rd7;
    add.u64 %rd11, %rd3, %rd7;
    ld.global.f32 %f7, [%rd10];
    ld.global.f32 %f6, [%rd11];
    mul.f32 %f5, %f1, %f7;
SKIP_KV:

    shfl.sync.bfly.b32 %f8, %f5, 16, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 8, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 4, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 2, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;
    shfl.sync.bfly.b32 %f8, %f5, 1, 31, 0xffffffff;
    add.f32 %f5, %f5, %f8;

    setp.ne.u32 %p2, %r12, 0;
    @%p2 bra SKIP_WSM;
    mul.wide.u32 %rd12, %r13, 4;
    add.u64 %rd13, %rd6, %rd12;
    st.shared.f32 [%rd13], %f5;
SKIP_WSM:
    bar.sync 0;

    setp.ge.u32 %p3, %r6, 32;
    @%p3 bra WAIT_DOT;
    setp.lt.u32 %p4, %r6, %r14;
    mov.f32 %f9, 0f00000000;
    @!%p4 bra RED_W0;
    mul.wide.u32 %rd12, %r6, 4;
    add.u64 %rd13, %rd6, %rd12;
    ld.shared.f32 %f9, [%rd13];
RED_W0:
    shfl.sync.bfly.b32 %f8, %f9, 16, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 8, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 4, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 2, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    shfl.sync.bfly.b32 %f8, %f9, 1, 31, 0xffffffff;
    add.f32 %f9, %f9, %f8;
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra WAIT_DOT;
    mul.f32 %f9, %f9, %f0;
    st.shared.f32 [%rd6], %f9;
WAIT_DOT:
    bar.sync 0;
    ld.shared.f32 %f10, [%rd6];
    bar.sync 0;

    max.f32 %f11, %f2, %f10;
    sub.f32 %f12, %f2, %f11;
    mul.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;

    sub.f32 %f13, %f10, %f11;
    mul.f32 %f13, %f13, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f13;

    fma.rn.f32 %f3, %f3, %f12, %f13;
    mul.f32 %f4, %f4, %f12;
    fma.rn.f32 %f4, %f13, %f6, %f4;
    mov.f32 %f2, %f11;

    add.u32 %r15, %r15, 1;
    bra T_LOOP;
T_DONE:
    @!%p0 bra DONE;
    div.rn.f32 %f14, %f4, %f3;
    add.u32 %r11, %r10, %r6;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd0, %rd4;
    st.global.f32 [%rd5], %f14;
DONE:
    ret;
}
"#;
