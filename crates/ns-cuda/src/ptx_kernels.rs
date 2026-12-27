//! Pure-Rust generated PTX 7.0 (`sm_70`+, JIT-compiled natively to Ampere `sm_86` SASS by `nvcuda.dll`)
//! GPU compute kernel suite covering Stages A, B, C, and D with zero `nvcc` dependency.
//!
//! Kernels included:
//! - Stage A: `ns_add_f32`, `ns_add_inplace_f32`, `ns_mul_f32`, `ns_scale_f32`, `ns_copy_f32`,
//!   `ns_silu_mul_inplace_f32`, `ns_rmsnorm_f32`, `ns_qk_rmsnorm_f32`, `ns_softmax_f32`,
//!   `ns_embedding_f32`, `ns_embedding_f16`, `ns_embedding_bf16`, `ns_rope_half_split_f32`,
//!   `ns_rope_interleaved_f32`
//! - Stage B: `ns_gemv_f32`, `ns_gemv_f16`, `ns_gemv_bf16`, `ns_gemm_nt_f32`, `ns_gemm_nt_f16`,
//!   `ns_gemm_nt_bf16`
//! - Stage C: `ns_kv_write_f32`, `ns_gqa_decode_attn_f32`
//! - Stage D: `ns_gemv_ns_q8_0`, `ns_gemv_ns_q4_0`, `ns_gemv_gguf_q8_0`, `ns_gemv_gguf_q4_0`,
//!   `ns_gemv_gguf_q5_0`, `ns_gemv_gguf_q4_k`, `ns_gemv_gguf_q6_k`

/// Complete PTX 7.0 module source compiled once at GPU backend initialization via `cuModuleLoadDataEx`.
pub const NS_CUDA_PTX_MODULE: &str = r#"
.version 7.0
.target sm_70
.address_size 64

// =========================================================================
// STAGE A: Elementwise, Reductions, Normalization, Activation, Embedding, RoPE
// =========================================================================

.visible .entry ns_add_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry ns_add_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<4>;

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
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    ld.global.f32 %f1, [%rd4];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd3], %f2;
DONE:
    ret;
}

.visible .entry ns_mul_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    mul.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry ns_scale_f32(
    .param .u64 p_dst,
    .param .u64 p_a,
    .param .f32 p_alpha,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_a];
    ld.param.f32 %f0, [p_alpha];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.f32 %f1, [%rd3];
    mul.f32 %f2, %f1, %f0;
    st.global.f32 [%rd4], %f2;
DONE:
    ret;
}

.visible .entry ns_copy_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<5>;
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
    add.u64 %rd4, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    st.global.f32 [%rd4], %f0;
DONE:
    ret;
}

// Fused SwiGLU: gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
.visible .entry ns_silu_mul_inplace_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<9>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    ld.global.f32 %f1, [%rd4];

    // -g * log2(e), where -log2(e) = -1.4426950408889634 = 0fBFB8AA3B
    mul.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f4, %f3, 0f3F800000;
    rcp.rn.f32 %f5, %f4;
    mul.f32 %f6, %f0, %f5;
    mul.f32 %f7, %f6, %f1;
    st.global.f32 [%rd3], %f7;
DONE:
    ret;
}

// RMSNorm: 1 block of 256 threads (8 warps), exact Newton-Raphson refined rsqrt.
.visible .entry ns_rmsnorm_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_n,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem_warp[32];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.f32 %f1, 0f00000000;

    mov.u32 %r3, %r1;
SUM_LOOP:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra SUM_DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r3, %r3, %r2;
    bra SUM_LOOP;
SUM_DONE:

    // Warp reduce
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

    // Lane 0 of each warp writes to smem_warp[warp_id]
    and.b32 %r4, %r1, 31;
    shr.u32 %r5, %r1, 5;
    mov.u64 %rd5, smem_warp;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra SKIP_SM_WRITE;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f1;
SKIP_SM_WRITE:
    bar.sync 0;

    // Warp 0 reduces across all warps (n_warps = ntid.x >> 5)
    shr.u32 %r6, %r2, 5;
    setp.ge.u32 %p2, %r1, 32;
    @%p2 bra WAIT_SCALE;
    setp.lt.u32 %p3, %r1, %r6;
    mov.f32 %f4, 0f00000000;
    @!%p3 bra WARP0_RED;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f4, [%rd7];
WARP0_RED:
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
    @%p1 bra WAIT_SCALE;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f7, %f4, %f6;
    add.f32 %f7, %f7, %f0;
    // Exact rsqrt via approx + 1 Newton-Raphson step: y = y*(1.5 - 0.5*x*y*y)
    rsqrt.approx.f32 %f8, %f7;
    mul.f32 %f9, %f7, 0f3F000000;
    mul.f32 %f10, %f8, %f8;
    mul.f32 %f11, %f9, %f10;
    sub.f32 %f12, 0f3FC00000, %f11;
    mul.f32 %f8, %f8, %f12;
    st.shared.f32 [%rd5], %f8;
WAIT_SCALE:
    bar.sync 0;
    ld.shared.f32 %f8, [%rd5];

    mov.u32 %r3, %r1;
OUT_LOOP:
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
    bra OUT_LOOP;
DONE:
    ret;
}

// Per-head QK RMSNorm (Qwen3 Dense): grid.x = n_heads, block.x = 64 (or 32/128), operates in-place.
.visible .entry ns_qk_rmsnorm_f32(
    .param .u64 p_vec,
    .param .u64 p_w,
    .param .u32 p_hd,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem_qk[32];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_w];
    ld.param.u32 %r0, [p_hd];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r7, %ctaid.x;
    mul.wide.u32 %rd2, %r7, %r0;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd0, %rd0, %rd2;

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r3, %r1;
L_SUM:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SUM_END;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r3, %r3, %r2;
    bra L_SUM;
L_SUM_END:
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
    mov.u64 %rd5, smem_qk;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_SKIP;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f1;
L_SKIP:
    bar.sync 0;

    shr.u32 %r6, %r2, 5;
    setp.ge.u32 %p2, %r1, 32;
    @%p2 bra L_WAIT;
    setp.lt.u32 %p3, %r1, %r6;
    mov.f32 %f4, 0f00000000;
    @!%p3 bra L_RED;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f4, [%rd7];
L_RED:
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
    @%p1 bra L_WAIT;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f7, %f4, %f6;
    add.f32 %f7, %f7, %f0;
    rsqrt.approx.f32 %f8, %f7;
    mul.f32 %f9, %f7, 0f3F000000;
    mul.f32 %f10, %f8, %f8;
    mul.f32 %f11, %f9, %f10;
    sub.f32 %f12, 0f3FC00000, %f11;
    mul.f32 %f8, %f8, %f12;
    st.shared.f32 [%rd5], %f8;
L_WAIT:
    bar.sync 0;
    ld.shared.f32 %f8, [%rd5];

    mov.u32 %r3, %r1;
L_OUT:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_DONE;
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
L_DONE:
    ret;
}

// Numerically stable in-place Softmax: 1 block of 256 threads.
.visible .entry ns_softmax_f32(
    .param .u64 p_x,
    .param .u32 p_n
) {
    .shared .align 4 .f32 smem_s[32];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0, [p_n];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.u64 %rd5, smem_s;

    // 1. Find max
    mov.f32 %f0, 0fFF7FFFFF; // -FLT_MAX
    mov.u32 %r3, %r1;
M_LOOP:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra M_DONE;
    mul.wide.u32 %rd1, %r3, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f1, [%rd2];
    max.f32 %f0, %f0, %f1;
    add.u32 %r3, %r3, %r2;
    bra M_LOOP;
M_DONE:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 8, 31, 0xffffffff;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 4, 31, 0xffffffff;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 31, 0xffffffff;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 1, 31, 0xffffffff;
    max.f32 %f0, %f0, %f2;

    and.b32 %r4, %r1, 31;
    shr.u32 %r5, %r1, 5;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra M_SKIP;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f0;
M_SKIP:
    bar.sync 0;

    shr.u32 %r6, %r2, 5;
    setp.ge.u32 %p2, %r1, 32;
    @%p2 bra M_WAIT;
    setp.lt.u32 %p3, %r1, %r6;
    mov.f32 %f3, 0fFF7FFFFF;
    @!%p3 bra M_RED;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f3, [%rd7];
M_RED:
    shfl.sync.bfly.b32 %f2, %f3, 16, 31, 0xffffffff;
    max.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 8, 31, 0xffffffff;
    max.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 4, 31, 0xffffffff;
    max.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 2, 31, 0xffffffff;
    max.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 1, 31, 0xffffffff;
    max.f32 %f3, %f3, %f2;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra M_WAIT;
    st.shared.f32 [%rd5], %f3;
M_WAIT:
    bar.sync 0;
    ld.shared.f32 %f8, [%rd5]; // max_val
    // CPU scalar fallback for a +inf maximum is a uniform row. Handle this
    // before subtracting infinity from itself, but preserve NaN precedence.
    setp.eq.f32 %p2, %f8, 0f7F800000;

    // 2. Exp and sum
    mov.f32 %f0, 0f00000000;
    mov.u32 %r3, %r1;
E_LOOP:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra E_DONE;
    mul.wide.u32 %rd1, %r3, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f1, [%rd2];
    @%p2 bra E_POS_INF;
    sub.f32 %f1, %f1, %f8;
    mul.f32 %f1, %f1, 0f3FB8AA3B; // * log2(e)
    ex2.approx.f32 %f1, %f1;
    bra E_STORE;
E_POS_INF:
    setp.num.f32 %p3, %f1, %f1;
    @%p3 mov.f32 %f1, 0f3F800000;
E_STORE:
    st.global.f32 [%rd2], %f1;
    add.f32 %f0, %f0, %f1;
    add.u32 %r3, %r3, %r2;
    bra E_LOOP;
E_DONE:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f2;

    bar.sync 0;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra E_SKIP;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f0;
E_SKIP:
    bar.sync 0;
    setp.ge.u32 %p2, %r1, 32;
    @%p2 bra E_WAIT;
    setp.lt.u32 %p3, %r1, %r6;
    mov.f32 %f3, 0f00000000;
    @!%p3 bra E_RED;
    mul.wide.u32 %rd6, %r1, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f3, [%rd7];
E_RED:
    shfl.sync.bfly.b32 %f2, %f3, 16, 31, 0xffffffff;
    add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 8, 31, 0xffffffff;
    add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 4, 31, 0xffffffff;
    add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 2, 31, 0xffffffff;
    add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 1, 31, 0xffffffff;
    add.f32 %f3, %f3, %f2;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra E_WAIT;
    // An entirely masked row has all-zero exponents: leave them zero
    // instead of multiplying them by 1/0 in the normalization pass.
    setp.eq.f32 %p3, %f3, 0f00000000;
    @%p3 mov.f32 %f3, 0f3F800000;
    rcp.rn.f32 %f9, %f3;
    st.shared.f32 [%rd5], %f9;
E_WAIT:
    bar.sync 0;
    ld.shared.f32 %f9, [%rd5]; // inv_sum

    // 3. Normalize
    mov.u32 %r3, %r1;
N_LOOP:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd1, %r3, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f1, [%rd2];
    mul.f32 %f1, %f1, %f9;
    st.global.f32 [%rd2], %f1;
    add.u32 %r3, %r3, %r2;
    bra N_LOOP;
DONE:
    ret;
}

.visible .entry ns_embedding_f32(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u32 p_tid,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r0, [p_tid];
    ld.param.u32 %r1, [p_d];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r0, %r1;
    cvt.u64.u32 %rd3, %r5;
    add.u64 %rd4, %rd2, %rd3;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd5];
    st.global.f32 [%rd6], %f0;
DONE:
    ret;
}

.visible .entry ns_embedding_f16(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u32 p_tid,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<7>;
    .reg .b16 %h<2>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r0, [p_tid];
    ld.param.u32 %r1, [p_d];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r0, %r1;
    cvt.u64.u32 %rd3, %r5;
    add.u64 %rd4, %rd2, %rd3;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd5, %rd1, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f0, %h0;
    st.global.f32 [%rd6], %f0;
DONE:
    ret;
}

.visible .entry ns_embedding_bf16(
    .param .u64 p_out,
    .param .u64 p_table,
    .param .u32 p_tid,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<7>;
    .reg .u16 %h<2>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r0, [p_tid];
    ld.param.u32 %r1, [p_d];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    mul.wide.u32 %rd2, %r0, %r1;
    cvt.u64.u32 %rd3, %r5;
    add.u64 %rd4, %rd2, %rd3;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd5, %rd1, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.u16 %h0, [%rd5];
    cvt.u32.u16 %r6, %h0;
    shl.b32 %r7, %r6, 16;
    mov.b32 %f0, %r7;
    st.global.f32 [%rd6], %f0;
DONE:
    ret;
}

// Half-split RoPE: rotates (vec[h*hd + i], vec[h*hd + i + half])
// Launch: grid.x = n_heads, block.x = half (hd / 2)
.visible .entry ns_rope_half_split_f32(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_hd
) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u32 %r0, [p_hd];

    shr.u32 %r1, %r0, 1; // half
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;

    mov.u32 %r3, %ctaid.x;
    mad.lo.u32 %r4, %r3, %r0, %r2;
    add.u32 %r5, %r4, %r1;

    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4]; // cos
    ld.global.f32 %f1, [%rd5]; // sin

    mul.wide.u32 %rd6, %r4, 4;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd0, %rd6;
    add.u64 %rd9, %rd0, %rd7;
    ld.global.f32 %f2, [%rd8]; // x0
    ld.global.f32 %f3, [%rd9]; // x1

    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5; // x0*c - x1*s

    mul.f32 %f4, %f3, %f0;
    mul.f32 %f5, %f2, %f1;
    add.f32 %f7, %f4, %f5; // x1*c + x0*s

    st.global.f32 [%rd8], %f6;
    st.global.f32 [%rd9], %f7;
DONE:
    ret;
}

// Interleaved RoPE (GGUF Llama): rotates (vec[h*hd + 2*i], vec[h*hd + 2*i + 1])
.visible .entry ns_rope_interleaved_f32(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_hd
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u32 %r0, [p_hd];

    shr.u32 %r1, %r0, 1;
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r6, %r2, 1;
    mad.lo.u32 %r4, %r3, %r0, %r6;
    add.u32 %r5, %r4, 1;

    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];

    mul.wide.u32 %rd6, %r4, 4;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd0, %rd6;
    add.u64 %rd9, %rd0, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f3, [%rd9];

    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f6, %f4, %f5;

    mul.f32 %f4, %f3, %f0;
    mul.f32 %f5, %f2, %f1;
    add.f32 %f7, %f4, %f5;

    st.global.f32 [%rd8], %f6;
    st.global.f32 [%rd9], %f7;
DONE:
    ret;
}

// =========================================================================
// STAGE B: High-Throughput Warp-Reduced GEMV (4 warps/CTA, 1 warp/row) & GEMM
// =========================================================================

// FP32 GEMV: out[r] = dot(W[r, :], x[:]), grid.x = ceil(rows/4), block.x = 128
.visible .entry ns_gemv_f32(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;  // warp_in_block (0..3)
    and.b32 %r4, %r2, 31; // lane (0..31)
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3; // row index

    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r7, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3; // W row ptr

    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, %r4;
LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

// FP16 GEMV (hardware cvt.f32.f16): grid.x = ceil(rows/4), block.x = 128
.visible .entry ns_gemv_f16(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<11>;
    .reg .b16 %h<2>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r7, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd1, %rd3;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, %r4;
LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r8, 2;
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd2, %rd10;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

// BF16 GEMV (exact shift-left-16 bitcast): grid.x = ceil(rows/4), block.x = 128
.visible .entry ns_gemv_bf16(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<11>;
    .reg .u16 %h<2>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r7, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd1, %rd3;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, %r4;
LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r8, 2;
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd2, %rd10;
    ld.global.u16 %h0, [%rd6];
    cvt.u32.u16 %r9, %h0;
    shl.b32 %r10, %r9, 16;
    mov.b32 %f1, %r10;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd0, %rd8;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}

// Batched FP32 GEMM: out[t, r] = dot(x[t, :], w[r, :])
// grid.x = ceil(n/4), grid.y = m, block.x = 128 (1 warp per (t, r) output)
.visible .entry ns_gemm_nt_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
) {
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 2;
    add.u32 %r8, %r7, %r4; // r (col of out, row of W)
    mov.u32 %r9, %ctaid.y; // t (row of X/out)

    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra DONE;
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra DONE;

    mul.wide.u32 %rd3, %r9, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3; // X[t, 0]

    mul.wide.u32 %rd5, %r8, %r2;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5; // W[r, 0]

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, %r5;
LOOP:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.u64 %rd9, %rd6, %rd7;
    ld.global.f32 %f1, [%rd8];
    ld.global.f32 %f2, [%rd9];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, 32;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd10, %r9, %r1;
    cvt.u64.u32 %rd11, %r8;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd0, %rd10;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// =========================================================================
// STAGE C: GPU KV-Cache Write & Single-Pass Resident GQA Decode Attention
// =========================================================================

// Writes K and V vectors into resident GPU layer KV-cache at slot `pos`.
.visible .entry ns_kv_write_f32(
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_pos,
    .param .u32 p_kv_dim
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [p_k_cache];
    ld.param.u64 %rd1, [p_v_cache];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u32 %r0, [p_pos];
    ld.param.u32 %r1, [p_kv_dim];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra DONE;

    mul.wide.u32 %rd4, %r0, %r1;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd6, %rd6, 2;
    shl.b64 %rd5, %rd5, 2;

    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f0, [%rd7];
    add.u64 %rd8, %rd0, %rd6;
    st.global.f32 [%rd8], %f0;

    add.u64 %rd7, %rd3, %rd5;
    ld.global.f32 %f1, [%rd7];
    add.u64 %rd9, %rd1, %rd6;
    st.global.f32 [%rd9], %f1;
DONE:
    ret;
}

// Resident GPU Causal GQA Decode Attention (Online Flash-style Softmax!):
// Launch: grid.x = n_heads, block.x = 64 (or hd, up to 256; 1 warp=32 handles dots cleanly; here 1 block of 128 threads/head)
// Uses online streaming softmax (O(1) shared memory — works for ANY context length 1..32768+ without score buffer!)
// Launch invariant: block.x == hd (hd <= 256, multiple of 32; works for hd=64, 128, 256!).
.visible .entry ns_gqa_decode_attn_f32(
    .param .u64 p_out,
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u32 p_t_start,
    .param .u32 p_pos,
    .param .u32 p_kv_groups,
    .param .u32 p_kv_dim,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 smem_dot[32];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k_cache];
    ld.param.u64 %rd3, [p_v_cache];
    ld.param.u32 %r0, [p_t_start];
    ld.param.u32 %r1, [p_pos];
    ld.param.u32 %r2, [p_kv_groups];
    ld.param.u32 %r3, [p_kv_dim];
    ld.param.u32 %r4, [p_hd];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r5, %ctaid.x;   // head h
    mov.u32 %r6, %tid.x;     // dim i in 0..hd
    mov.u32 %r7, %ntid.x;    // block.x == hd (32, 64, 128, or 256)
    div.u32 %r8, %r5, %r2;   // kv_h = h / kv_groups
    mul.lo.u32 %r9, %r8, %r4; // kv_head_offset = kv_h * hd
    mul.lo.u32 %r10, %r5, %r4; // q_head_offset = h * hd

    // Load q_i once into register!
    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p0, %r6, %r4;
    @!%p0 bra SKIP_Q;
    add.u32 %r11, %r10, %r6;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
SKIP_Q:

    // Online softmax state per thread i:
    // %f2 = running max m, %f3 = running sum l, %f4 = running unnormalized out acc_i
    mov.f32 %f2, 0fFF7FFFFF; // -FLT_MAX
    mov.f32 %f3, 0f00000000; // l = 0
    mov.f32 %f4, 0f00000000; // acc_i = 0

    and.b32 %r12, %r6, 31; // lane
    shr.u32 %r13, %r6, 5;  // warp_id
    shr.u32 %r14, %r7, 5;  // n_warps
    mov.u64 %rd6, smem_dot;

    mov.u32 %r15, %r0; // t = t_start
T_LOOP:
    setp.gt.u32 %p1, %r15, %r1;
    @%p1 bra T_DONE;

    // Load k[t, kv_h*hd + i] and compute q_i * k_i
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
    ld.global.f32 %f7, [%rd10]; // k_i
    ld.global.f32 %f6, [%rd11]; // v_i
    mul.f32 %f5, %f1, %f7;
SKIP_KV:

    // Warp reduce q*k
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
    mul.f32 %f9, %f9, %f0; // score = dot * scale
    st.shared.f32 [%rd6], %f9;
WAIT_DOT:
    bar.sync 0;
    ld.shared.f32 %f10, [%rd6]; // score
    bar.sync 0; // prevent next iteration's warp-0 st.shared from racing warp-N ld.shared

    // Online softmax update:
    // m_new = max(m, score)
    // alpha = exp(m - m_new)
    // p     = exp(score - m_new)
    // l     = l * alpha + p
    // acc_i = acc_i * alpha + p * v_i
    max.f32 %f11, %f2, %f10; // m_new
    sub.f32 %f12, %f2, %f11;
    mul.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12; // alpha

    sub.f32 %f13, %f10, %f11;
    mul.f32 %f13, %f13, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f13; // p

    fma.rn.f32 %f3, %f3, %f12, %f13; // l_new
    mul.f32 %f4, %f4, %f12;
    fma.rn.f32 %f4, %f13, %f6, %f4;  // acc_new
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
// STAGE D: Fused Quantized GPU GEMV Kernels (32 lanes/warp == 32 elems/block!)
// =========================================================================

// Neural Systems Q8_0 (36B/block: 4B f32 scale + 32B i8): grid.x = ceil(rows/4), block.x = 128
.visible .entry ns_gemv_ns_q8_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31; // lane 0..31 == element inside 32-elem block!
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 5;       // n_blocks = cols / 32
    mul.lo.u32 %r9, %r8, 36;   // row_bytes
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;  // row base ptr

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r10, 36;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6]; // f32 scale at offset 0
    cvt.u64.u32 %rd7, %r4;
    add.u64 %rd8, %rd6, 4;
    add.u64 %rd8, %rd8, %rd7;
    ld.global.s8 %s0, [%rd8];
    cvt.rn.f32.s32 %f2, %s0;
    mul.f32 %f2, %f2, %f1;

    shl.b32 %r11, %r10, 5;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r10, %r10, 1;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// Neural Systems Q4_0 (20B/block: 4B f32 scale + 16B interleaved nibbles (2*i, 2*i+1)): grid.x = ceil(rows/4), block.x = 128
.visible .entry ns_gemv_ns_q4_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 5;
    mul.lo.u32 %r9, %r8, 20;
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;

    shr.u32 %r12, %r4, 1; // byte index 0..15
    and.b32 %r13, %r4, 1; // odd -> high nibble, even -> low nibble
    shl.b32 %r14, %r13, 2; // shift 0 or 4

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r10, 20;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd8, %rd6, 4;
    add.u64 %rd8, %rd8, %rd7;
    ld.global.u8 %r15, [%rd8];
    shr.u32 %r15, %r15, %r14;
    and.b32 %r15, %r15, 15;
    sub.s32 %s0, %r15, 8;
    cvt.rn.f32.s32 %f2, %s0;
    mul.f32 %f2, %f2, %f1;

    shl.b32 %r11, %r10, 5;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r10, %r10, 1;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// GGUF Q8_0 (34B/block: 2B f16 d + 32B i8): grid.x = ceil(rows/4), block.x = 128
.visible .entry ns_gemv_gguf_q8_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .s32 %s<2>;
    .reg .b16 %h<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 5;
    mul.lo.u32 %r9, %r8, 34;
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r10, 34;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    cvt.u64.u32 %rd7, %r4;
    add.u64 %rd8, %rd6, 2;
    add.u64 %rd8, %rd8, %rd7;
    ld.global.s8 %s0, [%rd8];
    cvt.rn.f32.s32 %f2, %s0;
    mul.f32 %f2, %f2, %f1;

    shl.b32 %r11, %r10, 5;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r10, %r10, 1;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// GGUF Q4_0 (18B/block: 2B f16 d + 16B split-half nibbles: low=0..16, high=16..32)
.visible .entry ns_gemv_gguf_q4_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<16>;
    .reg .s32 %s<2>;
    .reg .b16 %h<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 5;
    mul.lo.u32 %r9, %r8, 18;
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;

    // Split-half layout: lane & 15 -> byte index, (lane >> 4) * 4 -> bit shift (0 or 4)
    and.b32 %r12, %r4, 15;
    shr.u32 %r13, %r4, 4;
    shl.b32 %r14, %r13, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r10, 18;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd8, %rd6, 2;
    add.u64 %rd8, %rd8, %rd7;
    ld.global.u8 %r15, [%rd8];
    shr.u32 %r15, %r15, %r14;
    and.b32 %r15, %r15, 15;
    sub.s32 %s0, %r15, 8;
    cvt.rn.f32.s32 %f2, %s0;
    mul.f32 %f2, %f2, %f1;

    shl.b32 %r11, %r10, 5;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r10, %r10, 1;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// GGUF Q5_0 (22B/block: 2B f16 d + 4B unaligned u32 qh + 16B split-half nibbles)
// Uses byte loads for qh so 2-byte aligned block offsets never fault on GPU!
.visible .entry ns_gemv_gguf_q5_0(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %r<20>;
    .reg .s32 %s<2>;
    .reg .b16 %h<2>;
    .reg .u64 %rd<13>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 5;
    mul.lo.u32 %r9, %r8, 22;
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;

    and.b32 %r12, %r4, 15; // nibble byte 0..15
    shr.u32 %r13, %r4, 4;
    shl.b32 %r14, %r13, 2; // 0 or 4
    shr.u32 %r16, %r4, 3;  // qh byte index 0..3
    and.b32 %r17, %r4, 7;  // qh bit inside byte 0..7

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra LOOP_END;
    mul.wide.u32 %rd5, %r10, 22;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;

    // Load exact qh bit from byte [2 + lane/8]
    cvt.u64.u32 %rd12, %r16;
    add.u64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd6, %rd12;
    ld.global.u8 %r18, [%rd12];
    shr.u32 %r18, %r18, %r17;
    and.b32 %r18, %r18, 1;
    shl.b32 %r18, %r18, 4;

    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd8, %rd6, 6;
    add.u64 %rd8, %rd8, %rd7;
    ld.global.u8 %r15, [%rd8];
    shr.u32 %r15, %r15, %r14;
    and.b32 %r15, %r15, 15;
    or.b32 %r19, %r15, %r18;
    sub.s32 %s0, %r19, 16;
    cvt.rn.f32.s32 %f2, %s0;
    mul.f32 %f2, %f2, %f1;

    shl.b32 %r11, %r10, 5;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd9, %r11, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r10, %r10, 1;
    bra LOOP;
LOOP_END:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f4;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd0, %rd11;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

// GGUF Q4_K (144B/superblock = 256 elems: 2 d + 2 dmin + 12 scales + 128 qs)
// 1 warp/row: each lane l in 0..31 handles 8 elements per superblock (4 chunks * low/high nibble)!
.visible .entry ns_gemv_gguf_q4_k(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<28>;
    .reg .b16 %h<3>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31; // lane l in 0..31
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 8;       // n_blocks = cols / 256
    mul.lo.u32 %r9, %r8, 144;
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0; // block b
B_LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra B_END;

    mul.wide.u32 %rd5, %r10, 144;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.b16 %h0, [%rd6];
    ld.global.b16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f1, %h0; // d
    cvt.f32.f16 %f2, %h1; // dmin

    add.u64 %rd7, %rd6, 4;  // scales[0..12]
    add.u64 %rd8, %rd6, 16; // qs[0..128]
    shl.b32 %r11, %r10, 8;  // b * 256

    mov.u32 %r12, 0; // chunk 0..3
C_LOOP:
    setp.ge.u32 %p2, %r12, 4;
    @%p2 bra C_END;

    // Decode (sc1, m1) for j1 = 2*chunk and (sc2, m2) for j2 = 2*chunk + 1
    shl.b32 %r13, %r12, 1; // j1
    setp.lt.u32 %p3, %r13, 4;
    @!%p3 bra SC_HI;
    // j < 4: sc = scales[j] & 63, m = scales[j+4] & 63
    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.u8 %r14, [%rd10];
    ld.global.u8 %r15, [%rd10 + 4];
    and.b32 %r16, %r14, 63; // sc1
    and.b32 %r17, %r15, 63; // m1
    ld.global.u8 %r18, [%rd10 + 1];
    ld.global.u8 %r19, [%rd10 + 5];
    and.b32 %r20, %r18, 63; // sc2
    and.b32 %r21, %r19, 63; // m2
    bra SC_DONE;
SC_HI:
    // j >= 4: sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
    //         m  = (scales[j+4] >> 4)  | ((scales[j]   >> 6) << 4)
    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.u8 %r14, [%rd10 + 4];
    sub.u64 %rd11, %rd10, 4;
    ld.global.u8 %r15, [%rd11];
    ld.global.u8 %r18, [%rd10];
    and.b32 %r16, %r14, 15;
    shr.u32 %r15, %r15, 6;
    shl.b32 %r15, %r15, 4;
    or.b32 %r16, %r16, %r15; // sc1
    shr.u32 %r17, %r14, 4;
    shr.u32 %r18, %r18, 6;
    shl.b32 %r18, %r18, 4;
    or.b32 %r17, %r17, %r18; // m1

    ld.global.u8 %r14, [%rd10 + 5];
    sub.u64 %rd11, %rd10, 3;
    ld.global.u8 %r15, [%rd11];
    ld.global.u8 %r18, [%rd10 + 1];
    and.b32 %r20, %r14, 15;
    shr.u32 %r15, %r15, 6;
    shl.b32 %r15, %r15, 4;
    or.b32 %r20, %r20, %r15; // sc2
    shr.u32 %r21, %r14, 4;
    shr.u32 %r18, %r18, 6;
    shl.b32 %r18, %r18, 4;
    or.b32 %r21, %r21, %r18; // m2
SC_DONE:

    cvt.rn.f32.u32 %f3, %r16;
    mul.f32 %f3, %f3, %f1; // d1 = d * sc1
    cvt.rn.f32.u32 %f4, %r17;
    mul.f32 %f4, %f4, %f2; // min1 = dmin * m1
    cvt.rn.f32.u32 %f5, %r20;
    mul.f32 %f5, %f5, %f1; // d2 = d * sc2
    cvt.rn.f32.u32 %f6, %r21;
    mul.f32 %f6, %f6, %f2; // min2 = dmin * m2

    // Load qs[chunk*32 + lane]
    shl.b32 %r22, %r12, 5;
    add.u32 %r22, %r22, %r4;
    cvt.u64.u32 %rd11, %r22;
    add.u64 %rd12, %rd8, %rd11;
    ld.global.u8 %r23, [%rd12];
    and.b32 %r24, %r23, 15; // low nibble -> x[b*256 + chunk*64 + lane]
    shr.u32 %r25, %r23, 4;  // high nibble -> x[b*256 + chunk*64 + 32 + lane]

    shl.b32 %r26, %r12, 6;
    add.u32 %r26, %r26, %r11;
    add.u32 %r26, %r26, %r4;
    mul.wide.u32 %rd13, %r26, 4;
    add.u64 %rd14, %rd2, %rd13;
    ld.global.f32 %f7, [%rd14];       // x1
    ld.global.f32 %f8, [%rd14 + 128]; // x2 (+32 floats = +128 bytes)

    cvt.rn.f32.u32 %f9, %r24;
    mul.f32 %f10, %f3, %f9;
    sub.f32 %f10, %f10, %f4; // w1 = d1*q1 - min1
    fma.rn.f32 %f0, %f10, %f7, %f0;

    cvt.rn.f32.u32 %f11, %r25;
    mul.f32 %f12, %f5, %f11;
    sub.f32 %f12, %f12, %f6; // w2 = d2*q2 - min2
    fma.rn.f32 %f0, %f12, %f8, %f0;

    add.u32 %r12, %r12, 1;
    bra C_LOOP;
C_END:
    add.u32 %r10, %r10, 1;
    bra B_LOOP;
B_END:
    shfl.sync.bfly.b32 %f13, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd15, %r7, 4;
    add.u64 %rd15, %rd0, %rd15;
    st.global.f32 [%rd15], %f0;
DONE:
    ret;
}

// GGUF Q6_K (210B/superblock = 256 elems: 128 ql + 64 qh + 16 i8 scales + 2 f16 d)
// 1 warp/row: lane l in 0..31 handles 8 elements per superblock (2 halves * 4 quarters)!
.visible .entry ns_gemv_gguf_q6_k(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<4>;
    .reg .u32 %r<28>;
    .reg .s32 %s<10>;
    .reg .b16 %h<2>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31; // lane l in 0..31
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 2;
    add.u32 %r7, %r6, %r3;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra DONE;

    shr.u32 %r8, %r1, 8;       // n_blocks = cols / 256
    mul.lo.u32 %r9, %r8, 210;
    mul.wide.u32 %rd3, %r7, %r9;
    add.u64 %rd4, %rd1, %rd3;

    shr.u32 %r15, %r4, 4; // is = l / 16 (0 or 1)

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
B_LOOP:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra B_END;

    mul.wide.u32 %rd5, %r10, 210;
    add.u64 %rd6, %rd4, %rd5; // blk base
    ld.global.b16 %h0, [%rd6 + 208];
    cvt.f32.f16 %f1, %h0; // d
    shl.b32 %r11, %r10, 8; // b * 256

    mov.f32 %f2, 0f00000000; // blk_sum
    mov.u32 %r12, 0; // half 0..1
H_LOOP:
    setp.ge.u32 %p2, %r12, 2;
    @%p2 bra H_END;

    shl.b32 %r13, %r12, 6; // half * 64 -> ql_b
    add.u32 %r13, %r13, %r4;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.u8 %r16, [%rd8];      // ql[ql_b + l]
    ld.global.u8 %r17, [%rd8 + 32]; // ql[ql_b + l + 32]

    shl.b32 %r14, %r12, 5; // half * 32 -> qh_b
    add.u32 %r14, %r14, %r4;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd10, %rd6, 128;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.u8 %r18, [%rd10]; // qh[qh_b + l]

    // sc_b = half * 8 + is
    shl.b32 %r19, %r12, 3;
    add.u32 %r19, %r19, %r15;
    cvt.u64.u32 %rd11, %r19;
    add.u64 %rd12, %rd6, 192;
    add.u64 %rd12, %rd12, %rd11;
    ld.global.s8 %s0, [%rd12];
    ld.global.s8 %s1, [%rd12 + 2];
    ld.global.s8 %s2, [%rd12 + 4];
    ld.global.s8 %s3, [%rd12 + 6];

    // q1..q4
    and.b32 %r20, %r16, 15;
    and.b32 %r21, %r18, 3;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    sub.s32 %s4, %r20, 32;

    and.b32 %r22, %r17, 15;
    shr.u32 %r23, %r18, 2;
    and.b32 %r23, %r23, 3;
    shl.b32 %r23, %r23, 4;
    or.b32 %r22, %r22, %r23;
    sub.s32 %s5, %r22, 32;

    shr.u32 %r24, %r16, 4;
    shr.u32 %r25, %r18, 4;
    and.b32 %r25, %r25, 3;
    shl.b32 %r25, %r25, 4;
    or.b32 %r24, %r24, %r25;
    sub.s32 %s6, %r24, 32;

    shr.u32 %r26, %r17, 4;
    shr.u32 %r27, %r18, 6;
    and.b32 %r27, %r27, 3;
    shl.b32 %r27, %r27, 4;
    or.b32 %r26, %r26, %r27;
    sub.s32 %s7, %r26, 32;

    // x base = b*256 + half*128 + l
    shl.b32 %r20, %r12, 7;
    add.u32 %r20, %r20, %r11;
    add.u32 %r20, %r20, %r4;
    mul.wide.u32 %rd13, %r20, 4;
    add.u64 %rd14, %rd2, %rd13;

    ld.global.f32 %f3, [%rd14];
    ld.global.f32 %f4, [%rd14 + 128];
    ld.global.f32 %f5, [%rd14 + 256];
    ld.global.f32 %f6, [%rd14 + 384];

    mul.lo.s32 %s4, %s4, %s0;
    mul.lo.s32 %s5, %s5, %s1;
    mul.lo.s32 %s6, %s6, %s2;
    mul.lo.s32 %s7, %s7, %s3;

    cvt.rn.f32.s32 %f7, %s4;
    cvt.rn.f32.s32 %f8, %s5;
    cvt.rn.f32.s32 %f9, %s6;
    cvt.rn.f32.s32 %f10, %s7;

    fma.rn.f32 %f2, %f7, %f3, %f2;
    fma.rn.f32 %f2, %f8, %f4, %f2;
    fma.rn.f32 %f2, %f9, %f5, %f2;
    fma.rn.f32 %f2, %f10, %f6, %f2;

    add.u32 %r12, %r12, 1;
    bra H_LOOP;
H_END:
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, 1;
    bra B_LOOP;
B_END:
    shfl.sync.bfly.b32 %f13, %f0, 16, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 8, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 4, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 2, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;
    shfl.sync.bfly.b32 %f13, %f0, 1, 31, 0xffffffff;
    add.f32 %f0, %f0, %f13;

    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra DONE;
    mul.wide.u32 %rd17, %r7, 4;
    add.u64 %rd17, %rd0, %rd17;
    st.global.f32 [%rd17], %f0;
DONE:
    ret;
}
"#;
