//! NS CUDA v3.5 Kernel Fusion, Multi-Tensor GPU Optimizer, Graph-Indirect CE & Vectorized Decode GEMV (`v0.16.0`).
//!
//! 11 hand-written PTX 7.0 kernels:
//! 1. `ns_multi_tensor_grad_norm_sq_f32` — single-launch global L2 grad norm² across ALL parameters (replaces 146 launches!)
//! 2. `ns_multi_tensor_adamw_f32`        — single-launch fused AdamW + shadow half cast + grad zero across ALL parameters!
//! 3. `ns_multi_tensor_zero_grad_f32`    — single-launch zeroing of ALL gradient buffers on overflow!
//! 4. `ns_rmsnorm_bwd_half_add_dx_and_cast_f32` — fused FFN RMSNorm bwd + `dx += dx_ffn` + `sub_out_u16 = half(dx)`!
//! 5. `ns_cast_3buf_f32_to_half`         — casts `(dQ, dK, dV)` FP32 -> BF16/FP16 in 1 launch instead of 3!
//! 6. `ns_cross_entropy_fwd_bwd_indirect_f32` — reads `grad_mult` from device ptr for zero-recapture Training CUDA Graphs!
//! 7. `ns_gemv_bf16_vec8`                — 128-bit (`v4.u32`) 8-wide coalesced BF16 decode GEMV!
//! 8. `ns_gemv_f16_vec8`                 — 128-bit (`v4.u32`) 8-wide coalesced FP16 decode GEMV!
//! 9. `ns_gemv_f32_vec4`                 — 128-bit (`v4.f32`) 4-wide coalesced FP32 decode GEMV!
//! 10. `ns_gemv_ns_q8_0_vec4`            — 4-block/warp coalesced 32-bit Neural Systems Q8_0 decode GEMV!
//! 11. `ns_gemv_gguf_q8_0_vec4`          — 4-block/warp coalesced GGUF Q8_0 decode GEMV!

/// Device-resident per-parameter descriptor for Multi-Tensor GPU Optimizer & GradNorm (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ParamMetaGpu {
    pub w_f32: u64,
    pub w_half: u64,
    pub g_f32: u64,
    pub m_f32: u64,
    pub v_f32: u64,
    pub numel: u32,
    pub decay: u32,
}

/// Device-resident chunk dispatch descriptor mapping CTA `blockIdx.x` -> `(param_idx, elem_offset, elem_count)` (`16 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChunkDescGpu {
    pub param_idx: u32,
    pub offset: u32,
    pub count: u32,
    pub _pad: u32,
}

/// Default chunk size per CTA for multi-tensor optimizer & grad-norm dispatch (`16,384` elems = 64 elems/thread @ 256 threads).
pub const MULTI_TENSOR_CHUNK_ELEMS: usize = 16_384;

/// Device-resident descriptor for 8-bit block-wise `AdamW8` (256-elem blocks, exact FP32 for `is_8bit == 0`, 72 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ParamMeta8Gpu {
    pub w_f32: u64,
    pub w_half: u64,
    pub g_f32: u64,
    pub m_buf: u64,
    pub s_buf: u64,
    pub m_scales: u64,
    pub s_scales: u64,
    pub numel: u32,
    pub decay: u32,
    pub is_8bit: u32,
    pub _pad: u32,
}

/// Device-resident 256-element block dispatch descriptor for `ns_multi_tensor_adamw8_f32` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AdamW8BlockDescGpu {
    pub param_idx: u32,
    pub block_idx: u32,
    pub offset: u32,
    pub count: u32,
}

/// Quantization block size for GPU block-wise `AdamW8` (`256` elements = 1 CTA of 256 threads).
pub const ADAMW8_GPU_BLOCK_SIZE: usize = 256;

/// Builds block dispatch descriptors covering all FP32 & 8-bit parameters in `metas`.
#[must_use]
pub fn build_adamw8_blocks(metas: &[ParamMeta8Gpu]) -> Vec<AdamW8BlockDescGpu> {
    let mut blocks = Vec::new();
    for (p_idx, m) in metas.iter().enumerate() {
        let total = m.numel as usize;
        let step = if m.is_8bit != 0 {
            ADAMW8_GPU_BLOCK_SIZE
        } else {
            MULTI_TENSOR_CHUNK_ELEMS
        };
        let mut off = 0usize;
        let mut b_idx = 0u32;
        while off < total {
            let cnt = step.min(total - off);
            blocks.push(AdamW8BlockDescGpu {
                param_idx: p_idx as u32,
                block_idx: b_idx,
                offset: off as u32,
                count: cnt as u32,
            });
            off += cnt;
            b_idx += 1;
        }
    }
    blocks
}

/// Builds the chunk dispatch table covering all parameters in `metas`.
#[must_use]
pub fn build_multi_tensor_chunks(metas: &[ParamMetaGpu]) -> Vec<ChunkDescGpu> {
    let mut chunks = Vec::new();
    for (p_idx, m) in metas.iter().enumerate() {
        let mut off = 0usize;
        let total = m.numel as usize;
        while off < total {
            let cnt = MULTI_TENSOR_CHUNK_ELEMS.min(total - off);
            chunks.push(ChunkDescGpu {
                param_idx: p_idx as u32,
                offset: off as u32,
                count: cnt as u32,
                _pad: 0,
            });
            off += cnt;
        }
    }
    chunks
}

pub const NS_CUDA_PTX_FUSION_V3_MODULE: &str = r#".version 7.0
.target sm_70
.address_size 64

// =========================================================================
// 1. MULTI-TENSOR GLOBAL L2 GRADIENT NORM SQUARED (1 LAUNCH FOR ALL PARAMS!)
// Grid: n_chunks, Block: 256
// =========================================================================
.visible .entry ns_multi_tensor_grad_norm_sq_f32(
    .param .u64 p_metas,
    .param .u64 p_chunks,
    .param .u32 p_n_chunks,
    .param .u64 p_out_sq
) {
    .shared .f32 s_mtgn[8];
    .reg .pred %p<6>;
    .reg .u32 %bid, %rtid, %lane, %warp, %n_chunks, %pidx, %coffs, %ccnt, %i, %idx;
    .reg .u64 %rd_m, %rd_c, %rd_o, %rd_sm, %rd_g, %off, %addr;
    .reg .f32 %acc, %val, %tmp, %old;

    ld.param.u64 %rd_m, [p_metas];
    ld.param.u64 %rd_c, [p_chunks];
    ld.param.u32 %n_chunks, [p_n_chunks];
    ld.param.u64 %rd_o, [p_out_sq];

    mov.u32 %bid, %ctaid.x;
    setp.ge.u32 %p0, %bid, %n_chunks;
    @%p0 bra L_MTGN_EXIT;

    // Load ChunkDescGpu (16B): param_idx (0), offset (4), count (8)
    mul.wide.u32 %off, %bid, 16;
    add.u64 %addr, %rd_c, %off;
    ld.global.u32 %pidx, [%addr];
    ld.global.u32 %coffs, [%addr + 4];
    ld.global.u32 %ccnt, [%addr + 8];

    // Load g_f32 pointer from ParamMetaGpu (48B, g_f32 at offset 16)
    mul.wide.u32 %off, %pidx, 48;
    add.u64 %addr, %rd_m, %off;
    ld.global.u64 %rd_g, [%addr + 16];

    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_mtgn;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %rtid;
L_MTGN_LOOP:
    setp.ge.u32 %p1, %i, %ccnt;
    @%p1 bra L_MTGN_RED;
    add.u32 %idx, %coffs, %i;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %rd_g, %off;
    ld.global.f32 %val, [%addr];
    fma.rn.f32 %acc, %val, %val, %acc;
    add.u32 %i, %i, 256;
    bra L_MTGN_LOOP;

L_MTGN_RED:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_MTGN_S1;
    mul.wide.u32 %off, %warp, 4; add.u64 %addr, %rd_sm, %off; st.shared.f32 [%addr], %acc;
L_MTGN_S1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %acc, 0f00000000;
    @!%p3 bra L_MTGN_W0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %addr, %rd_sm, %off; ld.shared.f32 %acc, [%addr];
L_MTGN_W0:
    shfl.sync.bfly.b32 %tmp, %acc, 4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_MTGN_EXIT;
    atom.global.add.f32 %old, [%rd_o], %acc;
L_MTGN_EXIT:
    ret;
}

// =========================================================================
// 2. MULTI-TENSOR FUSED ADAMW + SHADOW CAST + ZERO GRAD (1 LAUNCH FOR ALL PARAMS!)
// Grid: n_chunks, Block: 256
// =========================================================================
.visible .entry ns_multi_tensor_adamw_f32(
    .param .u64 p_metas,
    .param .u64 p_chunks,
    .param .u32 p_n_chunks,
    .param .f32 p_decay_mult,
    .param .f32 p_b1,
    .param .f32 p_one_m_b1,
    .param .f32 p_b2,
    .param .f32 p_one_m_b2,
    .param .f32 p_step_size,
    .param .f32 p_inv_sqrt_bc2,
    .param .f32 p_eps,
    .param .f32 p_grad_scale,
    .param .u32 p_cast_mode
) {
    .reg .pred %p<6>;
    .reg .u32 %bid, %rtid, %n_chunks, %pidx, %coffs, %ccnt, %decay_flag, %cm, %i, %idx;
    .reg .u32 %bits, %lo, %lsb, %bias, %rnd, %bf;
    .reg .u16 %h_bf;
    .reg .b16 %b_f16;
    .reg .u64 %rd_m, %rd_c, %rd_w, %rd_wh, %rd_g, %rd_mo, %rd_vo, %off, %off4, %off2, %addr;
    .reg .f32 %dm, %dm_eff, %b1, %omb1, %b2, %omb2, %ss, %isbc2, %eps, %gs;
    .reg .f32 %w, %m, %v, %g, %g2, %denom, %upd;

    ld.param.u64 %rd_m, [p_metas];
    ld.param.u64 %rd_c, [p_chunks];
    ld.param.u32 %n_chunks, [p_n_chunks];
    ld.param.f32 %dm, [p_decay_mult];
    ld.param.f32 %b1, [p_b1];
    ld.param.f32 %omb1, [p_one_m_b1];
    ld.param.f32 %b2, [p_b2];
    ld.param.f32 %omb2, [p_one_m_b2];
    ld.param.f32 %ss, [p_step_size];
    ld.param.f32 %isbc2, [p_inv_sqrt_bc2];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %gs, [p_grad_scale];
    ld.param.u32 %cm, [p_cast_mode];

    mov.u32 %bid, %ctaid.x;
    setp.ge.u32 %p0, %bid, %n_chunks;
    @%p0 bra L_MTAW_EXIT;

    mul.wide.u32 %off, %bid, 16;
    add.u64 %addr, %rd_c, %off;
    ld.global.u32 %pidx, [%addr];
    ld.global.u32 %coffs, [%addr + 4];
    ld.global.u32 %ccnt, [%addr + 8];

    mul.wide.u32 %off, %pidx, 48;
    add.u64 %addr, %rd_m, %off;
    ld.global.u64 %rd_w, [%addr];
    ld.global.u64 %rd_wh, [%addr + 8];
    ld.global.u64 %rd_g, [%addr + 16];
    ld.global.u64 %rd_mo, [%addr + 24];
    ld.global.u64 %rd_vo, [%addr + 32];
    ld.global.u32 %decay_flag, [%addr + 44];

    setp.ne.u32 %p1, %decay_flag, 0;
    selp.f32 %dm_eff, %dm, 0f3F800000, %p1;

    setp.ne.u64 %p2, %rd_wh, 0;
    setp.eq.u32 %p3, %cm, 1;
    setp.eq.u32 %p4, %cm, 2;

    mov.u32 %rtid, %tid.x;
    mov.u32 %i, %rtid;
L_MTAW_LOOP:
    setp.ge.u32 %p5, %i, %ccnt;
    @%p5 bra L_MTAW_EXIT;
    add.u32 %idx, %coffs, %i;
    mul.wide.u32 %off4, %idx, 4;

    add.u64 %addr, %rd_w, %off4; ld.global.f32 %w, [%addr];
    add.u64 %addr, %rd_mo, %off4; ld.global.f32 %m, [%addr];
    add.u64 %addr, %rd_vo, %off4; ld.global.f32 %v, [%addr];
    add.u64 %addr, %rd_g, %off4; ld.global.f32 %g, [%addr];

    mul.f32 %g, %g, %gs;
    mul.f32 %w, %w, %dm_eff;

    mul.f32 %m, %m, %b1;
    fma.rn.f32 %m, %omb1, %g, %m;

    mul.f32 %g2, %g, %g;
    mul.f32 %v, %v, %b2;
    fma.rn.f32 %v, %omb2, %g2, %v;

    sqrt.rn.f32 %denom, %v;
    fma.rn.f32 %denom, %denom, %isbc2, %eps;
    div.rn.f32 %upd, %m, %denom;
    mul.f32 %upd, %upd, %ss;
    sub.f32 %w, %w, %upd;

    add.u64 %addr, %rd_w, %off4; st.global.f32 [%addr], %w;
    add.u64 %addr, %rd_mo, %off4; st.global.f32 [%addr], %m;
    add.u64 %addr, %rd_vo, %off4; st.global.f32 [%addr], %v;
    add.u64 %addr, %rd_g, %off4; st.global.f32 [%addr], 0f00000000;

    @!%p2 bra L_MTAW_NEXT;
    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %rd_wh, %off2;
    @!%p3 bra L_MTAW_F16;
    mov.b32 %bits, %w;
    shr.b32 %lo, %bits, 16;
    and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff;
    add.u32 %rnd, %bits, %bias;
    shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf;
    st.global.u16 [%addr], %h_bf;
    bra L_MTAW_NEXT;
L_MTAW_F16:
    @!%p4 bra L_MTAW_NEXT;
    cvt.rn.f16.f32 %b_f16, %w;
    st.global.b16 [%addr], %b_f16;
L_MTAW_NEXT:
    add.u32 %i, %i, 256;
    bra L_MTAW_LOOP;
L_MTAW_EXIT:
    ret;
}

// =========================================================================
// 3. MULTI-TENSOR ZERO GRADIENT (1 LAUNCH FOR ALL PARAMS ON OVERFLOW!)
// =========================================================================
.visible .entry ns_multi_tensor_zero_grad_f32(
    .param .u64 p_metas,
    .param .u64 p_chunks,
    .param .u32 p_n_chunks
) {
    .reg .pred %p<2>;
    .reg .u32 %bid, %rtid, %n_chunks, %pidx, %coffs, %ccnt, %i, %idx;
    .reg .u64 %rd_m, %rd_c, %rd_g, %off, %addr;

    ld.param.u64 %rd_m, [p_metas];
    ld.param.u64 %rd_c, [p_chunks];
    ld.param.u32 %n_chunks, [p_n_chunks];

    mov.u32 %bid, %ctaid.x;
    setp.ge.u32 %p0, %bid, %n_chunks;
    @%p0 bra L_MTZG_EXIT;

    mul.wide.u32 %off, %bid, 16;
    add.u64 %addr, %rd_c, %off;
    ld.global.u32 %pidx, [%addr];
    ld.global.u32 %coffs, [%addr + 4];
    ld.global.u32 %ccnt, [%addr + 8];

    mul.wide.u32 %off, %pidx, 48;
    add.u64 %addr, %rd_m, %off;
    ld.global.u64 %rd_g, [%addr + 16];

    mov.u32 %rtid, %tid.x;
    mov.u32 %i, %rtid;
L_MTZG_LOOP:
    setp.ge.u32 %p1, %i, %ccnt;
    @%p1 bra L_MTZG_EXIT;
    add.u32 %idx, %coffs, %i;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %rd_g, %off;
    st.global.f32 [%addr], 0f00000000;
    add.u32 %i, %i, 256;
    bra L_MTZG_LOOP;
L_MTZG_EXIT:
    ret;
}

// =========================================================================
// 4. FUSED RMSNORM BACKWARD + DX_ACC += DX + CAST DX_ACC -> HALF SUB_OUT!
// Eliminates separate cast_if_half(d_x -> sub_out) launch + DRAM read/write!
// Grid: rows, Block: 256
// =========================================================================
.visible .entry ns_rmsnorm_bwd_half_add_dx_and_cast_f32(
    .param .u64 p_dx_acc,
    .param .u64 p_sub_out_u16,
    .param .u64 p_dw,
    .param .u64 p_dy_u16,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_rstd,
    .param .u32 p_rows,
    .param .u32 p_d,
    .param .u32 p_mode
) {
    .shared .f32 s_rbac[8];
    .reg .pred %p<6>;
    .reg .u16 %h_bf;
    .reg .b16 %b_h;
    .reg .u32 %row, %rtid, %lane, %warp, %rows, %d, %mode, %i, %u_tmp, %bits, %lo, %lsb, %bias, %rnd, %bf;
    .reg .u64 %rd_dx, %rd_sub, %rd_dw, %rd_dy, %rd_x, %rd_w, %rd_rs, %rd_sm, %rb4, %rb2, %off4, %off2, %a1, %a2;
    .reg .f32 %rstd, %acc, %xv, %dyv, %wv, %xhat, %u, %dwv, %mean_dot, %dxv, %dx_prev, %tmp, %fd, %old;

    ld.param.u64 %rd_dx, [p_dx_acc];
    ld.param.u64 %rd_sub, [p_sub_out_u16];
    ld.param.u64 %rd_dw, [p_dw];
    ld.param.u64 %rd_dy, [p_dy_u16];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_rs, [p_rstd];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_RBAC_DONE;

    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_rbac;
    setp.eq.u32 %p5, %mode, 1;

    mul.wide.u32 %off4, %row, 4;
    add.u64 %a1, %rd_rs, %off4; ld.global.f32 %rstd, [%a1];

    mul.wide.u32 %rb4, %row, %d; shl.b64 %rb4, %rb4, 2;
    mul.wide.u32 %rb2, %row, %d; shl.b64 %rb2, %rb2, 1;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %rtid;
L_RBAC_DOT:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra L_RBAC_RED;
    mul.wide.u32 %off4, %i, 4;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %a1, %rd_x, %rb4; add.u64 %a1, %a1, %off4; ld.global.f32 %xv, [%a1];
    add.u64 %a1, %rd_dy, %rb2; add.u64 %a1, %a1, %off2; ld.global.b16 %b_h, [%a1];
    @%p5 bra L_RBAC_BF1;
    cvt.f32.f16 %dyv, %b_h; bra L_RBAC_W1;
L_RBAC_BF1:
    mov.b32 %u_tmp, {%b_h, %b_h}; shr.u32 %u_tmp, %u_tmp, 16; shl.b32 %u_tmp, %u_tmp, 16; mov.b32 %dyv, %u_tmp;
L_RBAC_W1:
    add.u64 %a2, %rd_w, %off4; ld.global.f32 %wv, [%a2];
    mul.f32 %xhat, %xv, %rstd;
    mul.f32 %dwv, %dyv, %xhat;
    add.u64 %a2, %rd_dw, %off4; atom.global.add.f32 %old, [%a2], %dwv;
    mul.f32 %u, %dyv, %wv;
    fma.rn.f32 %acc, %u, %xhat, %acc;
    add.u32 %i, %i, 256;
    bra L_RBAC_DOT;

L_RBAC_RED:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_RBAC_S1;
    mul.wide.u32 %off4, %warp, 4; add.u64 %a1, %rd_sm, %off4; st.shared.f32 [%a1], %acc;
L_RBAC_S1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %acc, 0f00000000;
    @!%p3 bra L_RBAC_W0;
    mul.wide.u32 %off4, %rtid, 4; add.u64 %a1, %rd_sm, %off4; ld.shared.f32 %acc, [%a1];
L_RBAC_W0:
    shfl.sync.bfly.b32 %tmp, %acc, 4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_RBAC_S2;
    cvt.rn.f32.u32 %fd, %d;
    div.rn.f32 %mean_dot, %acc, %fd;
    st.shared.f32 [%rd_sm], %mean_dot;
L_RBAC_S2:
    bar.sync 0;
    ld.shared.f32 %mean_dot, [%rd_sm];

    mov.u32 %i, %rtid;
L_RBAC_WR:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra L_RBAC_DONE;
    mul.wide.u32 %off4, %i, 4;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %a1, %rd_x, %rb4; add.u64 %a1, %a1, %off4; ld.global.f32 %xv, [%a1];
    add.u64 %a1, %rd_dy, %rb2; add.u64 %a1, %a1, %off2; ld.global.b16 %b_h, [%a1];
    @%p5 bra L_RBAC_BF2;
    cvt.f32.f16 %dyv, %b_h; bra L_RBAC_W2;
L_RBAC_BF2:
    mov.b32 %u_tmp, {%b_h, %b_h}; shr.u32 %u_tmp, %u_tmp, 16; shl.b32 %u_tmp, %u_tmp, 16; mov.b32 %dyv, %u_tmp;
L_RBAC_W2:
    add.u64 %a2, %rd_w, %off4; ld.global.f32 %wv, [%a2];
    mul.f32 %xhat, %xv, %rstd;
    mul.f32 %u, %dyv, %wv;
    mul.f32 %tmp, %xhat, %mean_dot;
    sub.f32 %dxv, %u, %tmp;
    mul.f32 %dxv, %dxv, %rstd;

    // Accumulate into FP32 d_x AND immediately write native half sub_out!
    add.u64 %a1, %rd_dx, %rb4; add.u64 %a1, %a1, %off4;
    ld.global.f32 %dx_prev, [%a1];
    add.f32 %dxv, %dxv, %dx_prev;
    st.global.f32 [%a1], %dxv;

    add.u64 %a2, %rd_sub, %rb2; add.u64 %a2, %a2, %off2;
    @!%p5 bra L_RBAC_STF16;
    mov.b32 %bits, %dxv;
    shr.b32 %lo, %bits, 16;
    and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff;
    add.u32 %rnd, %bits, %bias;
    shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf;
    st.global.u16 [%a2], %h_bf;
    bra L_RBAC_NXT;
L_RBAC_STF16:
    cvt.rn.f16.f32 %b_h, %dxv;
    st.global.b16 [%a2], %b_h;
L_RBAC_NXT:
    add.u32 %i, %i, 256;
    bra L_RBAC_WR;
L_RBAC_DONE:
    ret;
}

// =========================================================================
// 5. FUSED 3-BUFFER FP32 -> HALF CAST (dQ, dK, dV IN 1 LAUNCH INSTEAD OF 3!)
// Grid: ceil((n1 + n2 + n3) / 256), Block: 256
// =========================================================================
.visible .entry ns_cast_3buf_f32_to_half(
    .param .u64 p_d1, .param .u64 p_s1, .param .u32 p_n1,
    .param .u64 p_d2, .param .u64 p_s2, .param .u32 p_n2,
    .param .u64 p_d3, .param .u64 p_s3, .param .u32 p_n3,
    .param .u32 p_mode
) {
    .reg .pred %p<5>;
    .reg .u16 %h_bf;
    .reg .b16 %b_f16;
    .reg .u32 %gid, %n1, %n2, %n3, %n12, %tot, %loc, %mode, %rc, %rn, %rt;
    .reg .u32 %bits, %lo, %lsb, %bias, %rnd, %bf;
    .reg .u64 %rd_d1, %rd_s1, %rd_d2, %rd_s2, %rd_d3, %rd_s3, %dst, %src, %off4, %off2, %addr;
    .reg .f32 %val;

    ld.param.u64 %rd_d1, [p_d1]; ld.param.u64 %rd_s1, [p_s1]; ld.param.u32 %n1, [p_n1];
    ld.param.u64 %rd_d2, [p_d2]; ld.param.u64 %rd_s2, [p_s2]; ld.param.u32 %n2, [p_n2];
    ld.param.u64 %rd_d3, [p_d3]; ld.param.u64 %rd_s3, [p_s3]; ld.param.u32 %n3, [p_n3];
    ld.param.u32 %mode, [p_mode];

    mov.u32 %rc, %ctaid.x; mov.u32 %rn, %ntid.x; mov.u32 %rt, %tid.x;
    mad.lo.u32 %gid, %rc, %rn, %rt;
    add.u32 %n12, %n1, %n2;
    add.u32 %tot, %n12, %n3;
    setp.ge.u32 %p0, %gid, %tot;
    @%p0 bra L_C3_DONE;

    setp.lt.u32 %p1, %gid, %n1;
    @!%p1 bra L_C3_B2;
    mov.u64 %dst, %rd_d1; mov.u64 %src, %rd_s1; mov.u32 %loc, %gid;
    bra L_C3_DO;
L_C3_B2:
    setp.lt.u32 %p2, %gid, %n12;
    @!%p2 bra L_C3_B3;
    mov.u64 %dst, %rd_d2; mov.u64 %src, %rd_s2; sub.u32 %loc, %gid, %n1;
    bra L_C3_DO;
L_C3_B3:
    mov.u64 %dst, %rd_d3; mov.u64 %src, %rd_s3; sub.u32 %loc, %gid, %n12;

L_C3_DO:
    mul.wide.u32 %off4, %loc, 4; add.u64 %addr, %src, %off4; ld.global.f32 %val, [%addr];
    mul.wide.u32 %off2, %loc, 2; add.u64 %addr, %dst, %off2;
    setp.eq.u32 %p3, %mode, 1;
    @!%p3 bra L_C3_F16;
    mov.b32 %bits, %val;
    shr.b32 %lo, %bits, 16;
    and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff;
    add.u32 %rnd, %bits, %bias;
    shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf;
    st.global.u16 [%addr], %h_bf;
    bra L_C3_DONE;
L_C3_F16:
    cvt.rn.f16.f32 %b_f16, %val;
    st.global.b16 [%addr], %b_f16;
L_C3_DONE:
    ret;
}

// =========================================================================
// 6. GRAPH-INDIRECT FUSED CROSS-ENTROPY FWD + BWD (reads grad_mult from GPU ptr!)
// Enables static Training CUDA Graph replay even when supervised token count changes!
// Grid: n_rows, Block: 256
// =========================================================================
.visible .entry ns_cross_entropy_fwd_bwd_indirect_f32(
    .param .u64 p_loss_sum,
    .param .u64 p_dlogits,
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u64 p_grad_mult_ptr,
    .param .u32 p_n_rows,
    .param .u32 p_vocab,
    .param .s32 p_ignore_idx
) {
    .shared .f32 s_cei[8];
    .reg .pred %p<7>;
    .reg .u32 %row, %rtid, %lane, %warp, %n_rows, %v, %i, %utgt;
    .reg .s32 %tgt, %ign;
    .reg .u64 %rd_ls, %rd_dl, %rd_l, %rd_t, %rd_gm, %rd_sm, %row_base, %off, %a1, %a2;
    .reg .f32 %inv_div, %mx, %sum, %val, %tmp, %lse, %nll, %prob, %g, %old;

    ld.param.u64 %rd_ls, [p_loss_sum];
    ld.param.u64 %rd_dl, [p_dlogits];
    ld.param.u64 %rd_l, [p_logits];
    ld.param.u64 %rd_t, [p_targets];
    ld.param.u64 %rd_gm, [p_grad_mult_ptr];
    ld.param.u32 %n_rows, [p_n_rows];
    ld.param.u32 %v, [p_vocab];
    ld.param.s32 %ign, [p_ignore_idx];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %n_rows;
    @%p0 bra L_CEI_EXIT;

    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_cei;

    ld.global.f32 %inv_div, [%rd_gm];

    mul.wide.u32 %off, %row, 4;
    add.u64 %a1, %rd_t, %off; ld.global.s32 %tgt, [%a1];
    mul.wide.u32 %row_base, %row, %v; shl.b64 %row_base, %row_base, 2;

    // Ignored or out-of-range target: zero d_logits row
    setp.eq.s32 %p1, %tgt, %ign;
    setp.lt.or.s32 %p1, %tgt, 0, %p1;
    @!%p1 bra L_CEI_VALID;
    mov.u32 %i, %rtid;
L_CEI_ZERO:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CEI_EXIT;
    mul.wide.u32 %off, %i, 4; add.u64 %a2, %rd_dl, %row_base; add.u64 %a2, %a2, %off;
    st.global.f32 [%a2], 0f00000000;
    add.u32 %i, %i, 256;
    bra L_CEI_ZERO;

L_CEI_VALID:
    mov.f32 %mx, 0fFF800000;
    mov.u32 %i, %rtid;
L_CEI_MAX:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CEI_MAX_END;
    mul.wide.u32 %off, %i, 4; add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off;
    ld.global.f32 %val, [%a1];
    max.f32 %mx, %mx, %val;
    add.u32 %i, %i, 256;
    bra L_CEI_MAX;
L_CEI_MAX_END:
    shfl.sync.bfly.b32 %tmp, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx,  8, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx,  4, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx,  2, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx,  1, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    setp.eq.u32 %p3, %lane, 0;
    @!%p3 bra L_CEI_MS1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %mx;
L_CEI_MS1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %mx, 0fFF800000;
    @!%p3 bra L_CEI_MW0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %mx, [%a1];
L_CEI_MW0:
    shfl.sync.bfly.b32 %tmp, %mx, 4, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 2, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 1, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_CEI_MS2;
    st.shared.f32 [%rd_sm], %mx;
L_CEI_MS2:
    bar.sync 0;
    ld.shared.f32 %mx, [%rd_sm];
    bar.sync 0;

    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %rtid;
L_CEI_SUM:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CEI_SUM_END;
    mul.wide.u32 %off, %i, 4; add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off;
    ld.global.f32 %val, [%a1];
    sub.f32 %tmp, %val, %mx;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %tmp, %tmp;
    add.f32 %sum, %sum, %tmp;
    add.u32 %i, %i, 256;
    bra L_CEI_SUM;
L_CEI_SUM_END:
    shfl.sync.bfly.b32 %tmp, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum,  8, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum,  4, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum,  2, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum,  1, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    setp.eq.u32 %p3, %lane, 0;
    @!%p3 bra L_CEI_SS1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %sum;
L_CEI_SS1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %sum, 0f00000000;
    @!%p3 bra L_CEI_SW0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %sum, [%a1];
L_CEI_SW0:
    shfl.sync.bfly.b32 %tmp, %sum, 4, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 2, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 1, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;

    mov.b32 %utgt, %tgt;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_CEI_SS2;
    lg2.approx.f32 %tmp, %sum;
    mul.f32 %tmp, %tmp, 0f3F317218;
    add.f32 %lse, %mx, %tmp;
    st.shared.f32 [%rd_sm], %lse;
    mul.wide.u32 %off, %utgt, 4;
    add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    sub.f32 %nll, %lse, %val;
    atom.global.add.f32 %old, [%rd_ls], %nll;
L_CEI_SS2:
    bar.sync 0;
    ld.shared.f32 %lse, [%rd_sm];

    mov.u32 %i, %rtid;
L_CEI_WR:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CEI_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    sub.f32 %tmp, %val, %lse;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %prob, %tmp;
    setp.eq.u32 %p5, %i, %utgt;
    mov.f32 %g, %prob;
    @%p5 sub.f32 %g, %g, 0f3F800000;
    mul.f32 %g, %g, %inv_div;
    add.u64 %a2, %rd_dl, %row_base; add.u64 %a2, %a2, %off; st.global.f32 [%a2], %g;
    add.u32 %i, %i, 256;
    bra L_CEI_WR;
L_CEI_EXIT:
    ret;
}

// =========================================================================
// 7. VECTORIZED 8-WIDE BF16 DECODE GEMV (128-bit coalesced v4.u32 loads!)
// Requires cols % 8 == 0. Grid: ceil(rows/4), Block: 128 (1 warp/row)
// =========================================================================
.visible .entry ns_gemv_bf16_vec8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %c, %u0, %u1, %u2, %u3, %t0, %t1;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %offw, %offx, %a1, %a2;
    .reg .f32 %acc, %w0, %w1, %x0, %x1, %x2, %x3, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GB8_DONE;

    mul.wide.u32 %offw, %row, %cols; shl.b64 %offw, %offw, 1;
    add.u64 %wrow, %rd_w, %offw;

    mov.f32 %acc, 0f00000000;
    shl.b32 %c, %lane, 3; // lane * 8
L_GB8_LOOP:
    setp.ge.u32 %p1, %c, %cols;
    @%p1 bra L_GB8_END;
    mul.wide.u32 %offw, %c, 2; add.u64 %a1, %wrow, %offw;
    mul.wide.u32 %offx, %c, 4; add.u64 %a2, %rd_x, %offx;

    ld.global.v4.u32 {%u0, %u1, %u2, %u3}, [%a1];
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2];

    shl.b32 %t0, %u0, 16; mov.b32 %w0, %t0; fma.rn.f32 %acc, %w0, %x0, %acc;
    and.b32 %t1, %u0, 0xffff0000; mov.b32 %w1, %t1; fma.rn.f32 %acc, %w1, %x1, %acc;
    shl.b32 %t0, %u1, 16; mov.b32 %w0, %t0; fma.rn.f32 %acc, %w0, %x2, %acc;
    and.b32 %t1, %u1, 0xffff0000; mov.b32 %w1, %t1; fma.rn.f32 %acc, %w1, %x3, %acc;

    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2 + 16];
    shl.b32 %t0, %u2, 16; mov.b32 %w0, %t0; fma.rn.f32 %acc, %w0, %x0, %acc;
    and.b32 %t1, %u2, 0xffff0000; mov.b32 %w1, %t1; fma.rn.f32 %acc, %w1, %x1, %acc;
    shl.b32 %t0, %u3, 16; mov.b32 %w0, %t0; fma.rn.f32 %acc, %w0, %x2, %acc;
    and.b32 %t1, %u3, 0xffff0000; mov.b32 %w1, %t1; fma.rn.f32 %acc, %w1, %x3, %acc;

    add.u32 %c, %c, 256;
    bra L_GB8_LOOP;
L_GB8_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GB8_DONE;
    mul.wide.u32 %offx, %row, 4; add.u64 %a1, %rd_o, %offx;
    st.global.f32 [%a1], %acc;
L_GB8_DONE:
    ret;
}

// =========================================================================
// 8. VECTORIZED 8-WIDE FP16 DECODE GEMV (128-bit coalesced v4.u32 loads!)
// =========================================================================
.visible .entry ns_gemv_f16_vec8(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .b16 %h0, %h1;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %c, %u0, %u1, %u2, %u3;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %offw, %offx, %a1, %a2;
    .reg .f32 %acc, %w0, %w1, %x0, %x1, %x2, %x3, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GF8_DONE;

    mul.wide.u32 %offw, %row, %cols; shl.b64 %offw, %offw, 1;
    add.u64 %wrow, %rd_w, %offw;

    mov.f32 %acc, 0f00000000;
    shl.b32 %c, %lane, 3;
L_GF8_LOOP:
    setp.ge.u32 %p1, %c, %cols;
    @%p1 bra L_GF8_END;
    mul.wide.u32 %offw, %c, 2; add.u64 %a1, %wrow, %offw;
    mul.wide.u32 %offx, %c, 4; add.u64 %a2, %rd_x, %offx;

    ld.global.v4.u32 {%u0, %u1, %u2, %u3}, [%a1];
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2];

    mov.b32 {%h0, %h1}, %u0; cvt.f32.f16 %w0, %h0; cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc; fma.rn.f32 %acc, %w1, %x1, %acc;
    mov.b32 {%h0, %h1}, %u1; cvt.f32.f16 %w0, %h0; cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x2, %acc; fma.rn.f32 %acc, %w1, %x3, %acc;

    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2 + 16];
    mov.b32 {%h0, %h1}, %u2; cvt.f32.f16 %w0, %h0; cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc; fma.rn.f32 %acc, %w1, %x1, %acc;
    mov.b32 {%h0, %h1}, %u3; cvt.f32.f16 %w0, %h0; cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x2, %acc; fma.rn.f32 %acc, %w1, %x3, %acc;

    add.u32 %c, %c, 256;
    bra L_GF8_LOOP;
L_GF8_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GF8_DONE;
    mul.wide.u32 %offx, %row, 4; add.u64 %a1, %rd_o, %offx;
    st.global.f32 [%a1], %acc;
L_GF8_DONE:
    ret;
}

// =========================================================================
// 9. VECTORIZED 4-WIDE FP32 DECODE GEMV (128-bit coalesced v4.f32 loads!)
// =========================================================================
.visible .entry ns_gemv_f32_vec4(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %c;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %off, %a1, %a2;
    .reg .f32 %acc, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GF4_DONE;

    mul.wide.u32 %off, %row, %cols; shl.b64 %off, %off, 2;
    add.u64 %wrow, %rd_w, %off;

    mov.f32 %acc, 0f00000000;
    shl.b32 %c, %lane, 2;
L_GF4_LOOP:
    setp.ge.u32 %p1, %c, %cols;
    @%p1 bra L_GF4_END;
    mul.wide.u32 %off, %c, 4;
    add.u64 %a1, %wrow, %off;
    add.u64 %a2, %rd_x, %off;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%a1];
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2];
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;
    fma.rn.f32 %acc, %w2, %x2, %acc;
    fma.rn.f32 %acc, %w3, %x3, %acc;
    add.u32 %c, %c, 128;
    bra L_GF4_LOOP;
L_GF4_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GF4_DONE;
    mul.wide.u32 %off, %row, 4; add.u64 %a1, %rd_o, %off;
    st.global.f32 [%a1], %acc;
L_GF4_DONE:
    ret;
}

// =========================================================================
// 10. VECTORIZED 4-BLOCK/WARP NEURAL_SYSTEMS Q8_0 DECODE GEMV (36B/block: 4B f32 + 32B i8)
// 8 lanes per block -> 4 blocks/iter/warp; each lane reads 4 i8s via 32-bit u32 + v4.f32 x!
// Requires cols % 32 == 0. Grid: ceil(rows/4), Block: 128
// =========================================================================
.visible .entry ns_gemv_ns_q8_0_vec4(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %nblk, %rbytes, %blk_in_w, %sub4, %b, %col4, %packed;
    .reg .s32 %qs, %q0, %q1, %q2, %q3;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %off, %a1, %a2;
    .reg .f32 %acc, %sc, %dot, %fq, %x0, %x1, %x2, %x3, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GNQ8_DONE;

    shr.u32 %nblk, %cols, 5;
    mul.lo.u32 %rbytes, %nblk, 36;
    mul.wide.u32 %off, %row, %rbytes;
    add.u64 %wrow, %rd_w, %off;

    shr.u32 %blk_in_w, %lane, 3; // 0..3
    and.b32 %sub4, %lane, 7;     // 0..7 (groups of 4 i8s inside 32-elem block)

    mov.f32 %acc, 0f00000000;
    mov.u32 %b, %blk_in_w;
L_GNQ8_LOOP:
    setp.ge.u32 %p1, %b, %nblk;
    @%p1 bra L_GNQ8_END;

    mul.wide.u32 %off, %b, 36;
    add.u64 %a1, %wrow, %off;
    ld.global.f32 %sc, [%a1];

    shl.b32 %col4, %sub4, 2; // 0,4,8..28
    cvt.u64.u32 %off, %col4;
    add.u64 %a2, %a1, 4; add.u64 %a2, %a2, %off;
    ld.global.u32 %packed, [%a2]; // 4-byte aligned (36 is 4B-aligned, 4+4*sub4 is 4B-aligned!)

    shl.b32 %col4, %b, 5;
    mad.lo.u32 %col4, %sub4, 4, %col4;
    mul.wide.u32 %off, %col4, 4;
    add.u64 %a2, %rd_x, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2];

    // Sign-extract 4 packed i8s via arithmetic shifts
    mov.b32 %qs, %packed;
    shl.b32 %q0, %qs, 24; shr.s32 %q0, %q0, 24;
    shl.b32 %q1, %qs, 16; shr.s32 %q1, %q1, 24;
    shl.b32 %q2, %qs,  8; shr.s32 %q2, %q2, 24;
    shr.s32 %q3, %qs, 24;

    cvt.rn.f32.s32 %fq, %q0; mul.f32 %dot, %fq, %x0;
    cvt.rn.f32.s32 %fq, %q1; fma.rn.f32 %dot, %fq, %x1, %dot;
    cvt.rn.f32.s32 %fq, %q2; fma.rn.f32 %dot, %fq, %x2, %dot;
    cvt.rn.f32.s32 %fq, %q3; fma.rn.f32 %dot, %fq, %x3, %dot;
    fma.rn.f32 %acc, %dot, %sc, %acc;

    add.u32 %b, %b, 4;
    bra L_GNQ8_LOOP;
L_GNQ8_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GNQ8_DONE;
    mul.wide.u32 %off, %row, 4; add.u64 %a1, %rd_o, %off;
    st.global.f32 [%a1], %acc;
L_GNQ8_DONE:
    ret;
}

// =========================================================================
// 11. VECTORIZED 4-BLOCK/WARP GGUF Q8_0 DECODE GEMV (34B/block: 2B f16 + 32B i8)
// 8 lanes per block -> 4 blocks/iter/warp; safe 2x16-bit loads (34B is 2B-aligned) + v4.f32 x!
// =========================================================================
.visible .entry ns_gemv_gguf_q8_0_vec4(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .b16 %h_sc;
    .reg .u16 %u16_0, %u16_1;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %nblk, %rbytes, %blk_in_w, %sub4, %b, %col4, %p0_u, %p1_u;
    .reg .s32 %qs0, %qs1, %q0, %q1, %q2, %q3;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %off, %a1, %a2;
    .reg .f32 %acc, %sc, %dot, %fq, %x0, %x1, %x2, %x3, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GGQ8_DONE;

    shr.u32 %nblk, %cols, 5;
    mul.lo.u32 %rbytes, %nblk, 34;
    mul.wide.u32 %off, %row, %rbytes;
    add.u64 %wrow, %rd_w, %off;

    shr.u32 %blk_in_w, %lane, 3;
    and.b32 %sub4, %lane, 7;

    mov.f32 %acc, 0f00000000;
    mov.u32 %b, %blk_in_w;
L_GGQ8_LOOP:
    setp.ge.u32 %p1, %b, %nblk;
    @%p1 bra L_GGQ8_END;

    mul.wide.u32 %off, %b, 34;
    add.u64 %a1, %wrow, %off;
    ld.global.b16 %h_sc, [%a1];
    cvt.f32.f16 %sc, %h_sc;

    shl.b32 %col4, %sub4, 2;
    cvt.u64.u32 %off, %col4;
    add.u64 %a2, %a1, 2; add.u64 %a2, %a2, %off;
    ld.global.u16 %u16_0, [%a2];
    ld.global.u16 %u16_1, [%a2 + 2];

    shl.b32 %col4, %b, 5;
    mad.lo.u32 %col4, %sub4, 4, %col4;
    mul.wide.u32 %off, %col4, 4;
    add.u64 %a2, %rd_x, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%a2];

    cvt.u32.u16 %p0_u, %u16_0; mov.b32 %qs0, %p0_u;
    cvt.u32.u16 %p1_u, %u16_1; mov.b32 %qs1, %p1_u;
    shl.b32 %q0, %qs0, 24; shr.s32 %q0, %q0, 24;
    shl.b32 %q1, %qs0, 16; shr.s32 %q1, %q1, 24;
    shl.b32 %q2, %qs1, 24; shr.s32 %q2, %q2, 24;
    shl.b32 %q3, %qs1, 16; shr.s32 %q3, %q3, 24;

    cvt.rn.f32.s32 %fq, %q0; mul.f32 %dot, %fq, %x0;
    cvt.rn.f32.s32 %fq, %q1; fma.rn.f32 %dot, %fq, %x1, %dot;
    cvt.rn.f32.s32 %fq, %q2; fma.rn.f32 %dot, %fq, %x2, %dot;
    cvt.rn.f32.s32 %fq, %q3; fma.rn.f32 %dot, %fq, %x3, %dot;
    fma.rn.f32 %acc, %dot, %sc, %acc;

    add.u32 %b, %b, 4;
    bra L_GGQ8_LOOP;
L_GGQ8_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GGQ8_DONE;
    mul.wide.u32 %off, %row, 4; add.u64 %a1, %rd_o, %off;
    st.global.f32 [%a1], %acc;
L_GGQ8_DONE:
    ret;
}

// =========================================================================
// 12. MULTI-TENSOR BLOCK-WISE 8-BIT ADAMW8 (1 LAUNCH, -74.6% OPTIMIZER VRAM!)
// 1st moment: signed i8 * m_scales[blk]; 2nd moment: unsigned u8 sqrt(v) * s_scales[blk]
// Parameters with is_8bit == 0 (1D norms / small tensors) automatically run exact FP32!
// Grid: n_blocks, Block: 256
// =========================================================================
.visible .entry ns_multi_tensor_adamw8_f32(
    .param .u64 p_metas,
    .param .u64 p_blocks,
    .param .u32 p_n_blocks,
    .param .f32 p_decay_mult,
    .param .f32 p_b1,
    .param .f32 p_one_m_b1,
    .param .f32 p_b2,
    .param .f32 p_one_m_b2,
    .param .f32 p_step_size,
    .param .f32 p_inv_sqrt_bc2,
    .param .f32 p_eps,
    .param .f32 p_grad_scale,
    .param .u32 p_cast_mode
) {
    .shared .f32 s_aw8_m[8];
    .shared .f32 s_aw8_s[8];
    .reg .pred %p<8>;
    .reg .u16 %h_bf;
    .reg .b16 %b_f16;
    .reg .s32 %mq_s, %iq;
    .reg .u32 %bid, %rtid, %lane, %warp, %n_blocks, %pidx, %bidx, %coffs, %ccnt;
    .reg .u32 %decay_flag, %is8, %cm, %i, %idx, %sq_u, %uq;
    .reg .u32 %bits, %lo, %lsb, %bias, %rnd, %bf;
    .reg .u64 %rd_m, %rd_b, %rd_w, %rd_wh, %rd_g, %rd_mb, %rd_sb, %rd_ms, %rd_ss, %rd_sm, %rd_ss2;
    .reg .u64 %off, %off4, %off2, %addr;
    .reg .f32 %dm, %dm_eff, %b1, %omb1, %b2, %omb2, %ss, %isbc2, %eps, %gs;
    .reg .f32 %w, %m, %v, %s_val, %g, %g2, %denom, %upd, %ms_old, %ss_old, %abs_m, %max_m, %max_s, %tmp, %ms_new, %ss_new, %inv_ms, %inv_ss, %qf;

    ld.param.u64 %rd_m, [p_metas];
    ld.param.u64 %rd_b, [p_blocks];
    ld.param.u32 %n_blocks, [p_n_blocks];
    ld.param.f32 %dm, [p_decay_mult];
    ld.param.f32 %b1, [p_b1];
    ld.param.f32 %omb1, [p_one_m_b1];
    ld.param.f32 %b2, [p_b2];
    ld.param.f32 %omb2, [p_one_m_b2];
    ld.param.f32 %ss, [p_step_size];
    ld.param.f32 %isbc2, [p_inv_sqrt_bc2];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %gs, [p_grad_scale];
    ld.param.u32 %cm, [p_cast_mode];

    mov.u32 %bid, %ctaid.x;
    setp.ge.u32 %p0, %bid, %n_blocks;
    @%p0 bra L_AW8_EXIT;

    // Load AdamW8BlockDescGpu (16B): param_idx(0), block_idx(4), offset(8), count(12)
    mul.wide.u32 %off, %bid, 16;
    add.u64 %addr, %rd_b, %off;
    ld.global.u32 %pidx, [%addr];
    ld.global.u32 %bidx, [%addr + 4];
    ld.global.u32 %coffs, [%addr + 8];
    ld.global.u32 %ccnt, [%addr + 12];

    // Load ParamMeta8Gpu (72B)
    mul.wide.u32 %off, %pidx, 72;
    add.u64 %addr, %rd_m, %off;
    ld.global.u64 %rd_w,  [%addr];
    ld.global.u64 %rd_wh, [%addr + 8];
    ld.global.u64 %rd_g,  [%addr + 16];
    ld.global.u64 %rd_mb, [%addr + 24];
    ld.global.u64 %rd_sb, [%addr + 32];
    ld.global.u64 %rd_ms, [%addr + 40];
    ld.global.u64 %rd_ss, [%addr + 48];
    ld.global.u32 %decay_flag, [%addr + 60];
    ld.global.u32 %is8,        [%addr + 64];

    setp.ne.u32 %p1, %decay_flag, 0;
    selp.f32 %dm_eff, %dm, 0f3F800000, %p1;
    setp.ne.u64 %p2, %rd_wh, 0;
    setp.eq.u32 %p3, %cm, 1;
    setp.eq.u32 %p4, %cm, 2;

    mov.u32 %rtid, %tid.x;
    setp.ne.u32 %p5, %is8, 0;
    @%p5 bra L_AW8_QUANT;

    // ---- EXACT FP32 FALLBACK PATH (1D norms / small tensors) ----
    mov.u32 %i, %rtid;
L_AW8_F32_LOOP:
    setp.ge.u32 %p6, %i, %ccnt;
    @%p6 bra L_AW8_EXIT;
    add.u32 %idx, %coffs, %i;
    mul.wide.u32 %off4, %idx, 4;
    add.u64 %addr, %rd_w,  %off4; ld.global.f32 %w, [%addr];
    add.u64 %addr, %rd_mb, %off4; ld.global.f32 %m, [%addr];
    add.u64 %addr, %rd_sb, %off4; ld.global.f32 %v, [%addr];
    add.u64 %addr, %rd_g,  %off4; ld.global.f32 %g, [%addr];

    mul.f32 %g, %g, %gs;
    mul.f32 %w, %w, %dm_eff;
    mul.f32 %m, %m, %b1; fma.rn.f32 %m, %omb1, %g, %m;
    mul.f32 %g2, %g, %g; mul.f32 %v, %v, %b2; fma.rn.f32 %v, %omb2, %g2, %v;
    sqrt.rn.f32 %denom, %v; fma.rn.f32 %denom, %denom, %isbc2, %eps;
    div.rn.f32 %upd, %m, %denom; mul.f32 %upd, %upd, %ss; sub.f32 %w, %w, %upd;

    add.u64 %addr, %rd_w,  %off4; st.global.f32 [%addr], %w;
    add.u64 %addr, %rd_mb, %off4; st.global.f32 [%addr], %m;
    add.u64 %addr, %rd_sb, %off4; st.global.f32 [%addr], %v;
    add.u64 %addr, %rd_g,  %off4; st.global.f32 [%addr], 0f00000000;
    @!%p2 bra L_AW8_F32_NXT;
    mul.wide.u32 %off2, %idx, 2; add.u64 %addr, %rd_wh, %off2;
    @!%p3 bra L_AW8_F32_F16;
    mov.b32 %bits, %w; shr.b32 %lo, %bits, 16; and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff; add.u32 %rnd, %bits, %bias; shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf; st.global.u16 [%addr], %h_bf;
    bra L_AW8_F32_NXT;
L_AW8_F32_F16:
    @!%p4 bra L_AW8_F32_NXT;
    cvt.rn.f16.f32 %b_f16, %w; st.global.b16 [%addr], %b_f16;
L_AW8_F32_NXT:
    add.u32 %i, %i, 256;
    bra L_AW8_F32_LOOP;

    // ---- BLOCK-WISE 8-BIT QUANTIZED PATH (256 elems/CTA, uniform warp+block reduction) ----
L_AW8_QUANT:
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_aw8_m;
    mov.u64 %rd_ss2, s_aw8_s;

    mul.wide.u32 %off4, %bidx, 4;
    add.u64 %addr, %rd_ms, %off4; ld.global.f32 %ms_old, [%addr];
    add.u64 %addr, %rd_ss, %off4; ld.global.f32 %ss_old, [%addr];

    setp.lt.u32 %p6, %rtid, %ccnt;
    mov.f32 %m, 0f00000000;
    mov.f32 %s_val, 0f00000000;
    mov.f32 %abs_m, 0f00000000;
    @!%p6 bra L_AW8_RED;

    add.u32 %idx, %coffs, %rtid;
    mul.wide.u32 %off4, %idx, 4;
    cvt.u64.u32 %off, %idx;
    add.u64 %addr, %rd_w,  %off4; ld.global.f32 %w, [%addr];
    add.u64 %addr, %rd_g,  %off4; ld.global.f32 %g, [%addr];
    add.u64 %addr, %rd_mb, %off;  ld.global.s8 %mq_s, [%addr];
    add.u64 %addr, %rd_sb, %off;  ld.global.u8 %sq_u, [%addr];

    cvt.rn.f32.s32 %m, %mq_s; mul.f32 %m, %m, %ms_old;
    cvt.rn.f32.u32 %s_val, %sq_u; mul.f32 %s_val, %s_val, %ss_old;
    mul.f32 %v, %s_val, %s_val;

    mul.f32 %g, %g, %gs;
    mul.f32 %w, %w, %dm_eff;
    mul.f32 %m, %m, %b1; fma.rn.f32 %m, %omb1, %g, %m;
    mul.f32 %g2, %g, %g; mul.f32 %v, %v, %b2; fma.rn.f32 %v, %omb2, %g2, %v;
    max.f32 %v, %v, 0f00000000;
    sqrt.rn.f32 %s_val, %v;
    fma.rn.f32 %denom, %s_val, %isbc2, %eps;
    div.rn.f32 %upd, %m, %denom; mul.f32 %upd, %upd, %ss; sub.f32 %w, %w, %upd;

    add.u64 %addr, %rd_w, %off4; st.global.f32 [%addr], %w;
    add.u64 %addr, %rd_g, %off4; st.global.f32 [%addr], 0f00000000;
    abs.f32 %abs_m, %m;

    @!%p2 bra L_AW8_RED;
    mul.wide.u32 %off2, %idx, 2; add.u64 %addr, %rd_wh, %off2;
    @!%p3 bra L_AW8_QF16;
    mov.b32 %bits, %w; shr.b32 %lo, %bits, 16; and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff; add.u32 %rnd, %bits, %bias; shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf; st.global.u16 [%addr], %h_bf;
    bra L_AW8_RED;
L_AW8_QF16:
    @!%p4 bra L_AW8_RED;
    cvt.rn.f16.f32 %b_f16, %w; st.global.b16 [%addr], %b_f16;

L_AW8_RED:
    mov.f32 %max_m, %abs_m;
    mov.f32 %max_s, %s_val;
    shfl.sync.bfly.b32 %tmp, %max_m, 16, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_m,  8, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_m,  4, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_m,  2, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_m,  1, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;

    shfl.sync.bfly.b32 %tmp, %max_s, 16, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_s,  8, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_s,  4, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_s,  2, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_s,  1, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;

    setp.eq.u32 %p7, %lane, 0;
    @!%p7 bra L_AW8_S1;
    mul.wide.u32 %off4, %warp, 4;
    add.u64 %addr, %rd_sm, %off4; st.shared.f32 [%addr], %max_m;
    add.u64 %addr, %rd_ss2, %off4; st.shared.f32 [%addr], %max_s;
L_AW8_S1:
    bar.sync 0;

    setp.lt.u32 %p7, %rtid, 8;
    mov.f32 %max_m, 0f00000000;
    mov.f32 %max_s, 0f00000000;
    @!%p7 bra L_AW8_W0;
    mul.wide.u32 %off4, %rtid, 4;
    add.u64 %addr, %rd_sm, %off4; ld.shared.f32 %max_m, [%addr];
    add.u64 %addr, %rd_ss2, %off4; ld.shared.f32 %max_s, [%addr];
L_AW8_W0:
    shfl.sync.bfly.b32 %tmp, %max_m, 4, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_m, 2, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_m, 1, 31, 0xffffffff; max.f32 %max_m, %max_m, %tmp;

    shfl.sync.bfly.b32 %tmp, %max_s, 4, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_s, 2, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;
    shfl.sync.bfly.b32 %tmp, %max_s, 1, 31, 0xffffffff; max.f32 %max_s, %max_s, %tmp;

    setp.eq.u32 %p7, %rtid, 0;
    @!%p7 bra L_AW8_S2;
    div.rn.f32 %ms_new, %max_m, 0f42FE0000; // / 127.0
    div.rn.f32 %ss_new, %max_s, 0f437F0000; // / 255.0
    st.shared.f32 [%rd_sm], %ms_new;
    st.shared.f32 [%rd_ss2], %ss_new;
    mul.wide.u32 %off4, %bidx, 4;
    add.u64 %addr, %rd_ms, %off4; st.global.f32 [%addr], %ms_new;
    add.u64 %addr, %rd_ss, %off4; st.global.f32 [%addr], %ss_new;
L_AW8_S2:
    bar.sync 0;
    @!%p6 bra L_AW8_EXIT;
    ld.shared.f32 %ms_new, [%rd_sm];
    ld.shared.f32 %ss_new, [%rd_ss2];

    setp.gt.f32 %p7, %ms_new, 0f00000000;
    mov.f32 %inv_ms, 0f00000000;
    @%p7 rcp.rn.f32 %inv_ms, %ms_new;
    setp.gt.f32 %p7, %ss_new, 0f00000000;
    mov.f32 %inv_ss, 0f00000000;
    @%p7 rcp.rn.f32 %inv_ss, %ss_new;

    mul.f32 %qf, %m, %inv_ms;
    max.f32 %qf, %qf, 0fC2FE0000; // -127.0
    min.f32 %qf, %qf, 0f42FE0000; // +127.0
    cvt.rni.s32.f32 %iq, %qf;

    mul.f32 %qf, %s_val, %inv_ss;
    max.f32 %qf, %qf, 0f00000000;
    min.f32 %qf, %qf, 0f437F0000; // 255.0
    cvt.rni.u32.f32 %uq, %qf;

    add.u32 %idx, %coffs, %rtid;
    cvt.u64.u32 %off, %idx;
    add.u64 %addr, %rd_mb, %off; st.global.s8 [%addr], %iq;
    add.u64 %addr, %rd_sb, %off; st.global.u8 [%addr], %uq;
L_AW8_EXIT:
    ret;
}

// Two adjacent mixed-precision weights, one aligned pair of activations.
// Each lane reads cols=2*(lane + 32*iteration); even row size keeps the
// weight address four-byte aligned (activation address eight-byte aligned).
.visible .entry ns_gemv_f16_vec2(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .b16 %h0, %h1;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %c, %packed;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %offw, %offx, %a1, %a2;
    .reg .f32 %acc, %w0, %w1, %x0, %x1, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GEMV_F162_DONE;

    mul.wide.u32 %offw, %row, %cols;
    shl.b64 %offw, %offw, 1;
    add.u64 %wrow, %rd_w, %offw;
    mov.f32 %acc, 0f00000000;
    shl.b32 %c, %lane, 1;
L_GEMV_F162_LOOP:
    setp.ge.u32 %p1, %c, %cols;
    @%p1 bra L_GEMV_F162_END;
    mul.wide.u32 %offw, %c, 2;
    mul.wide.u32 %offx, %c, 4;
    add.u64 %a1, %wrow, %offw;
    add.u64 %a2, %rd_x, %offx;
    ld.global.u32 %packed, [%a1];
    ld.global.v2.f32 {%x0, %x1}, [%a2];
    mov.b32 {%h0, %h1}, %packed;
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;
    add.u32 %c, %c, 64;
    bra L_GEMV_F162_LOOP;
L_GEMV_F162_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GEMV_F162_DONE;
    mul.wide.u32 %offx, %row, 4;
    add.u64 %a1, %rd_o, %offx;
    st.global.f32 [%a1], %acc;
L_GEMV_F162_DONE:
    ret;
}

// Two adjacent mixed-precision weights, one aligned pair of activations.
// Each lane reads cols=2*(lane + 32*iteration); even row size keeps the
// weight address four-byte aligned (activation address eight-byte aligned).
.visible .entry ns_gemv_bf16_vec2(
    .param .u64 p_out,
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u32 p_rows,
    .param .u32 p_cols
) {
    .reg .pred %p<3>;
    .reg .u32 %bits0, %bits1;
    .reg .u32 %rows, %cols, %rtid, %warp, %lane, %bid, %row, %c, %packed;
    .reg .u64 %rd_o, %rd_w, %rd_x, %wrow, %offw, %offx, %a1, %a2;
    .reg .f32 %acc, %w0, %w1, %x0, %x1, %tmp;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mov.u32 %rtid, %tid.x;
    shr.u32 %warp, %rtid, 5;
    and.b32 %lane, %rtid, 31;
    mov.u32 %bid, %ctaid.x;
    shl.b32 %row, %bid, 2;
    add.u32 %row, %row, %warp;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 bra L_GEMV_BF162_DONE;

    mul.wide.u32 %offw, %row, %cols;
    shl.b64 %offw, %offw, 1;
    add.u64 %wrow, %rd_w, %offw;
    mov.f32 %acc, 0f00000000;
    shl.b32 %c, %lane, 1;
L_GEMV_BF162_LOOP:
    setp.ge.u32 %p1, %c, %cols;
    @%p1 bra L_GEMV_BF162_END;
    mul.wide.u32 %offw, %c, 2;
    mul.wide.u32 %offx, %c, 4;
    add.u64 %a1, %wrow, %offw;
    add.u64 %a2, %rd_x, %offx;
    ld.global.u32 %packed, [%a1];
    ld.global.v2.f32 {%x0, %x1}, [%a2];
    shl.b32 %bits0, %packed, 16;
    and.b32 %bits1, %packed, 0xffff0000;
    mov.b32 %w0, %bits0;
    mov.b32 %w1, %bits1;
    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;
    add.u32 %c, %c, 64;
    bra L_GEMV_BF162_LOOP;
L_GEMV_BF162_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  8, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc,  1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.ne.u32 %p2, %lane, 0;
    @%p2 bra L_GEMV_BF162_DONE;
    mul.wide.u32 %offx, %row, 4;
    add.u64 %a1, %rd_o, %offx;
    st.global.f32 [%a1], %acc;
L_GEMV_BF162_DONE:
    ret;
}

"#;
