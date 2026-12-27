//! Hand-crafted PTX 7.0 GPU Training Kernels (`ns-cuda::ptx_train`).
//!
//! Designed to pair with cuBLAS Tensor-Core GEMM (`F32`/`TF32`/`BF16`/`FP16`) for zero-Python,
//! end-to-end Rust Transformer training on NVIDIA GPUs (`sm_70+`, verified on RTX 3070M `sm_86`):
//! 1.  `ns_emb_bwd_scatter_add_f32`       — atomic scatter-add embedding backward (duplicate IDs safe)
//! 2.  `ns_rmsnorm_fwd_train_f32`         — batched RMSNorm forward saving per-row `rstd`
//! 3.  `ns_rmsnorm_bwd_f32`               — batched RMSNorm backward (`dx` + atomic `dw`)
//! 4.  `ns_rope_fwd_batched_half_f32`     — multi-batch `[B, S, H, Hd]` half-split RoPE forward
//! 5.  `ns_rope_bwd_batched_half_f32`     — multi-batch `[B, S, H, Hd]` half-split RoPE backward
//! 6.  `ns_swiglu_fwd_train_f32`          — non-destructive SwiGLU forward `silu(gate) * up`
//! 7.  `ns_swiglu_bwd_f32`                — fused SwiGLU backward `(d_gate, d_up)`
//! 8.  `ns_flash_causal_gqa_fwd_f32`      — O(1)-workspace online-softmax causal GQA forward saving `lse`
//! 9.  `ns_flash_attn_bwd_d_and_dq_f32`   — recomputed FlashAttention backward for `D` & `dQ` (zero atomics)
//! 10. `ns_flash_attn_bwd_dkv_f32`        — recomputed FlashAttention backward for GQA `dK` & `dV` (zero atomics)
//! 11. `ns_cross_entropy_fwd_bwd_f32`     — fused Cross-Entropy loss + `d_logits` with `ignore_index` (in-place safe)
//! 12. `ns_grad_norm_sq_f32`              — GPU squared L2 norm reduction into single scalar
//! 13. `ns_scale_inplace_f32`             — in-place vector scaling (grad clipping / unscaling)
//! 14. `ns_fused_adamw_step_f32`          — single-pass fused AdamW + optional BF16/FP16 cast + zero_grad

/// Complete PTX 7.0 training kernel module JIT-compiled by the NVIDIA driver.
pub const NS_CUDA_PTX_TRAIN_MODULE: &str = r#"
.version 7.0
.target sm_70
.address_size 64

// 1. Embedding backward scatter-add: d_emb[token_ids[t], i] += d_out[t, i]
// Grid: n_tokens, Block: 256
.visible .entry ns_emb_bwd_scatter_add_f32(
    .param .u64 p_d_emb,
    .param .u64 p_d_out,
    .param .u64 p_ids,
    .param .u32 p_d
) {
    .reg .pred %p<2>;
    .reg .u32 %rtid, %rntid, %t, %tok, %d, %i, %idx_in, %idx_emb;
    .reg .u64 %rd_emb, %rd_out, %rd_ids, %off_id, %off_in, %off_emb, %addr_in, %addr_emb;
    .reg .f32 %val, %old;

    ld.param.u64 %rd_emb, [p_d_emb];
    ld.param.u64 %rd_out, [p_d_out];
    ld.param.u64 %rd_ids, [p_ids];
    ld.param.u32 %d, [p_d];

    mov.u32 %t, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;

    mul.wide.u32 %off_id, %t, 4;
    add.u64 %addr_in, %rd_ids, %off_id;
    ld.global.u32 %tok, [%addr_in];

    mov.u32 %i, %rtid;
LOOP_EMB_BWD:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra DONE_EMB_BWD;

    mad.lo.u32 %idx_in, %t, %d, %i;
    mul.wide.u32 %off_in, %idx_in, 4;
    add.u64 %addr_in, %rd_out, %off_in;
    ld.global.f32 %val, [%addr_in];

    mad.lo.u32 %idx_emb, %tok, %d, %i;
    mul.wide.u32 %off_emb, %idx_emb, 4;
    add.u64 %addr_emb, %rd_emb, %off_emb;
    atom.global.add.f32 %old, [%addr_emb], %val;

    add.u32 %i, %i, %rntid;
    bra LOOP_EMB_BWD;
DONE_EMB_BWD:
    ret;
}

// 2. Batched RMSNorm forward saving rstd[row] (warp-shuffle + 8-warp shared reduction)
// Grid: rows, Block: 256
.visible .entry ns_rmsnorm_fwd_train_f32(
    .param .u64 p_out,
    .param .u64 p_rstd,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_d,
    .param .f32 p_eps
) {
    .shared .f32 s_rms[8];
    .reg .pred %p<5>;
    .reg .u32 %row, %rtid, %d, %i, %lane, %warp;
    .reg .u64 %rd_out, %rd_rstd, %rd_x, %rd_w, %rd_sm, %off, %row_base, %a1, %a2;
    .reg .f32 %eps, %acc, %xv, %wv, %tmp, %mean, %rstd, %fd;

    ld.param.u64 %rd_out, [p_out];
    ld.param.u64 %rd_rstd, [p_rstd];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u32 %d, [p_d];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mul.wide.u32 %row_base, %row, %d;
    shl.b64 %row_base, %row_base, 2;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %rtid;
L_RMS_SQ:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra L_RMS_SQ_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_x, %row_base;
    add.u64 %a1, %a1, %off;
    ld.global.f32 %xv, [%a1];
    fma.rn.f32 %acc, %xv, %xv, %acc;
    add.u32 %i, %i, 256;
    bra L_RMS_SQ;
L_RMS_SQ_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 8,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 4,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;

    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_rms;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_RMS_SYNC1;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %a1, %rd_sm, %off;
    st.shared.f32 [%a1], %acc;
L_RMS_SYNC1:
    bar.sync 0;

    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %acc, 0f00000000;
    @!%p3 bra L_RMS_W0;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_sm, %off;
    ld.shared.f32 %acc, [%a1];
L_RMS_W0:
    shfl.sync.bfly.b32 %tmp, %acc, 4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;

    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_RMS_SYNC2;
    cvt.rn.f32.u32 %fd, %d;
    div.rn.f32 %mean, %acc, %fd;
    add.f32 %mean, %mean, %eps;
    rsqrt.approx.f32 %rstd, %mean;
    st.shared.f32 [%rd_sm], %rstd;
    mul.wide.u32 %off, %row, 4;
    add.u64 %a1, %rd_rstd, %off;
    st.global.f32 [%a1], %rstd;
L_RMS_SYNC2:
    bar.sync 0;
    ld.shared.f32 %rstd, [%rd_sm];

    mov.u32 %i, %rtid;
L_RMS_WR:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra L_RMS_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_x, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %xv, [%a1];
    add.u64 %a2, %rd_w, %off; ld.global.f32 %wv, [%a2];
    mul.f32 %tmp, %xv, %rstd;
    mul.f32 %tmp, %tmp, %wv;
    add.u64 %a1, %rd_out, %row_base; add.u64 %a1, %a1, %off; st.global.f32 [%a1], %tmp;
    add.u32 %i, %i, 256;
    bra L_RMS_WR;
L_RMS_DONE:
    ret;
}

// 3. Batched RMSNorm backward: computes dx[row, d] and atomically accumulates dw[d]
// Grid: rows, Block: 256
.visible .entry ns_rmsnorm_bwd_f32(
    .param .u64 p_dx,
    .param .u64 p_dw,
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_rstd,
    .param .u32 p_d
) {
    .shared .f32 s_rb[8];
    .reg .pred %p<5>;
    .reg .u32 %row, %rtid, %d, %i, %lane, %warp;
    .reg .u64 %rd_dx, %rd_dw, %rd_dy, %rd_x, %rd_w, %rd_rstd, %rd_sm, %row_base, %off, %a1, %a2;
    .reg .f32 %rstd, %acc, %xv, %dyv, %wv, %xhat, %u, %tmp, %mean_dot, %fd, %dxv, %dwv, %old;

    ld.param.u64 %rd_dx, [p_dx];
    ld.param.u64 %rd_dw, [p_dw];
    ld.param.u64 %rd_dy, [p_dy];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_rstd, [p_rstd];
    ld.param.u32 %d, [p_d];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mul.wide.u32 %off, %row, 4;
    add.u64 %a1, %rd_rstd, %off;
    ld.global.f32 %rstd, [%a1];

    mul.wide.u32 %row_base, %row, %d;
    shl.b64 %row_base, %row_base, 2;

    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %rtid;
L_RB_DOT:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra L_RB_DOT_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_x, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %xv, [%a1];
    add.u64 %a1, %rd_dy, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %dyv, [%a1];
    add.u64 %a2, %rd_w, %off; ld.global.f32 %wv, [%a2];

    mul.f32 %xhat, %xv, %rstd;
    mul.f32 %u, %dyv, %wv;
    fma.rn.f32 %acc, %u, %xhat, %acc;

    mul.f32 %dwv, %dyv, %xhat;
    add.u64 %a2, %rd_dw, %off;
    atom.global.add.f32 %old, [%a2], %dwv;

    add.u32 %i, %i, 256;
    bra L_RB_DOT;
L_RB_DOT_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 8,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 4,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;

    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_rb;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_RB_SYNC1;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %a1, %rd_sm, %off;
    st.shared.f32 [%a1], %acc;
L_RB_SYNC1:
    bar.sync 0;

    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %acc, 0f00000000;
    @!%p3 bra L_RB_W0;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_sm, %off;
    ld.shared.f32 %acc, [%a1];
L_RB_W0:
    shfl.sync.bfly.b32 %tmp, %acc, 4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;

    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_RB_SYNC2;
    cvt.rn.f32.u32 %fd, %d;
    div.rn.f32 %mean_dot, %acc, %fd;
    st.shared.f32 [%rd_sm], %mean_dot;
L_RB_SYNC2:
    bar.sync 0;
    ld.shared.f32 %mean_dot, [%rd_sm];

    mov.u32 %i, %rtid;
L_RB_DX:
    setp.ge.u32 %p1, %i, %d;
    @%p1 bra L_RB_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_x, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %xv, [%a1];
    add.u64 %a1, %rd_dy, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %dyv, [%a1];
    add.u64 %a2, %rd_w, %off; ld.global.f32 %wv, [%a2];

    mul.f32 %xhat, %xv, %rstd;
    mul.f32 %u, %dyv, %wv;
    mul.f32 %tmp, %xhat, %mean_dot;
    sub.f32 %dxv, %u, %tmp;
    mul.f32 %dxv, %dxv, %rstd;

    add.u64 %a1, %rd_dx, %row_base; add.u64 %a1, %a1, %off; st.global.f32 [%a1], %dxv;

    add.u32 %i, %i, 256;
    bra L_RB_DX;
L_RB_DONE:
    ret;
}

// 4. Multi-batch [B, S, H, Hd] Half-Split RoPE forward (in-place)
// Grid: B * S * H, Block: half.next_pow2().clamp(32, 128)
.visible .entry ns_rope_fwd_batched_half_f32(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_hd
) {
    .reg .pred %p1;
    .reg .u32 %bid, %rtid, %seq, %nh, %hd, %half, %tok_idx, %pos, %cs_idx, %i2;
    .reg .u64 %rd_v, %rd_c, %rd_s, %base, %off, %a1, %a2;
    .reg .f32 %x1, %x2, %c, %s, %o1, %o2, %t1, %t2;

    ld.param.u64 %rd_v, [p_vec];
    ld.param.u64 %rd_c, [p_cos];
    ld.param.u64 %rd_s, [p_sin];
    ld.param.u32 %seq, [p_seq_len];
    ld.param.u32 %nh, [p_n_heads];
    ld.param.u32 %hd, [p_hd];

    shr.u32 %half, %hd, 1;
    mov.u32 %rtid, %tid.x;
    setp.ge.u32 %p1, %rtid, %half;
    @%p1 bra DONE_RF;

    mov.u32 %bid, %ctaid.x;
    div.u32 %tok_idx, %bid, %nh;
    rem.u32 %pos, %tok_idx, %seq;

    mad.lo.u32 %cs_idx, %pos, %half, %rtid;
    mul.wide.u32 %off, %cs_idx, 4;
    add.u64 %a1, %rd_c, %off; ld.global.f32 %c, [%a1];
    add.u64 %a2, %rd_s, %off; ld.global.f32 %s, [%a2];

    mul.wide.u32 %base, %bid, %hd;
    cvt.u64.u32 %off, %rtid;
    add.u64 %a1, %base, %off; shl.b64 %a1, %a1, 2; add.u64 %a1, %rd_v, %a1;

    add.u32 %i2, %rtid, %half;
    cvt.u64.u32 %off, %i2;
    add.u64 %a2, %base, %off; shl.b64 %a2, %a2, 2; add.u64 %a2, %rd_v, %a2;

    ld.global.f32 %x1, [%a1];
    ld.global.f32 %x2, [%a2];

    mul.f32 %t1, %x1, %c; mul.f32 %t2, %x2, %s; sub.f32 %o1, %t1, %t2;
    mul.f32 %t1, %x2, %c; mul.f32 %t2, %x1, %s; add.f32 %o2, %t1, %t2;

    st.global.f32 [%a1], %o1;
    st.global.f32 [%a2], %o2;
DONE_RF:
    ret;
}

// 5. Multi-batch [B, S, H, Hd] Half-Split RoPE backward inverse (in-place)
.visible .entry ns_rope_bwd_batched_half_f32(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_hd
) {
    .reg .pred %p1;
    .reg .u32 %bid, %rtid, %seq, %nh, %hd, %half, %tok_idx, %pos, %cs_idx, %i2;
    .reg .u64 %rd_v, %rd_c, %rd_s, %base, %off, %a1, %a2;
    .reg .f32 %y1, %y2, %c, %s, %o1, %o2, %t1, %t2;

    ld.param.u64 %rd_v, [p_vec];
    ld.param.u64 %rd_c, [p_cos];
    ld.param.u64 %rd_s, [p_sin];
    ld.param.u32 %seq, [p_seq_len];
    ld.param.u32 %nh, [p_n_heads];
    ld.param.u32 %hd, [p_hd];

    shr.u32 %half, %hd, 1;
    mov.u32 %rtid, %tid.x;
    setp.ge.u32 %p1, %rtid, %half;
    @%p1 bra DONE_RB;

    mov.u32 %bid, %ctaid.x;
    div.u32 %tok_idx, %bid, %nh;
    rem.u32 %pos, %tok_idx, %seq;

    mad.lo.u32 %cs_idx, %pos, %half, %rtid;
    mul.wide.u32 %off, %cs_idx, 4;
    add.u64 %a1, %rd_c, %off; ld.global.f32 %c, [%a1];
    add.u64 %a2, %rd_s, %off; ld.global.f32 %s, [%a2];

    mul.wide.u32 %base, %bid, %hd;
    cvt.u64.u32 %off, %rtid;
    add.u64 %a1, %base, %off; shl.b64 %a1, %a1, 2; add.u64 %a1, %rd_v, %a1;

    add.u32 %i2, %rtid, %half;
    cvt.u64.u32 %off, %i2;
    add.u64 %a2, %base, %off; shl.b64 %a2, %a2, 2; add.u64 %a2, %rd_v, %a2;

    ld.global.f32 %y1, [%a1];
    ld.global.f32 %y2, [%a2];

    mul.f32 %t1, %y1, %c; mul.f32 %t2, %y2, %s; add.f32 %o1, %t1, %t2;
    mul.f32 %t1, %y2, %c; mul.f32 %t2, %y1, %s; sub.f32 %o2, %t1, %t2;

    st.global.f32 [%a1], %o1;
    st.global.f32 [%a2], %o2;
DONE_RB:
    ret;
}

// 6. Non-destructive SwiGLU forward: out[i] = silu(gate[i]) * up[i]
.visible .entry ns_swiglu_fwd_train_f32(
    .param .u64 p_out,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %i, %n, %rc, %rn, %rt;
    .reg .u64 %rd_o, %rd_g, %rd_u, %off, %addr;
    .reg .f32 %g, %u, %neg_g, %ex, %denom, %sig, %silu, %res;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u32 %n, [p_n];

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %i, %rc, %rn, %rt;
    setp.ge.u32 %p1, %i, %n;
    @%p1 bra DONE_SG_FWD;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %rd_g, %off; ld.global.f32 %g, [%addr];
    add.u64 %addr, %rd_u, %off; ld.global.f32 %u, [%addr];

    neg.f32 %neg_g, %g;
    mul.f32 %neg_g, %neg_g, 0f3FB8AA3B;
    ex2.approx.f32 %ex, %neg_g;
    add.f32 %denom, %ex, 0f3F800000;
    rcp.rn.f32 %sig, %denom;
    mul.f32 %silu, %g, %sig;
    mul.f32 %res, %silu, %u;

    add.u64 %addr, %rd_o, %off;
    st.global.f32 [%addr], %res;
DONE_SG_FWD:
    ret;
}

// 7. Fused SwiGLU backward
.visible .entry ns_swiglu_bwd_f32(
    .param .u64 p_dg,
    .param .u64 p_du,
    .param .u64 p_dout,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %i, %n, %rc, %rn, %rt;
    .reg .u64 %rd_dg, %rd_du, %rd_do, %rd_g, %rd_u, %off, %addr;
    .reg .f32 %g, %u, %dout, %neg_g, %ex, %denom, %sig, %silu, %one_m_sig, %dsilu, %dg, %du;

    ld.param.u64 %rd_dg, [p_dg];
    ld.param.u64 %rd_du, [p_du];
    ld.param.u64 %rd_do, [p_dout];
    ld.param.u64 %rd_g, [p_gate];
    ld.param.u64 %rd_u, [p_up];
    ld.param.u32 %n, [p_n];

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %i, %rc, %rn, %rt;
    setp.ge.u32 %p1, %i, %n;
    @%p1 bra DONE_SG_BWD;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %rd_g, %off; ld.global.f32 %g, [%addr];
    add.u64 %addr, %rd_u, %off; ld.global.f32 %u, [%addr];
    add.u64 %addr, %rd_do, %off; ld.global.f32 %dout, [%addr];

    neg.f32 %neg_g, %g;
    mul.f32 %neg_g, %neg_g, 0f3FB8AA3B;
    ex2.approx.f32 %ex, %neg_g;
    add.f32 %denom, %ex, 0f3F800000;
    rcp.rn.f32 %sig, %denom;
    mul.f32 %silu, %g, %sig;

    mul.f32 %du, %dout, %silu;
    sub.f32 %one_m_sig, 0f3F800000, %sig;
    fma.rn.f32 %dsilu, %g, %one_m_sig, 0f3F800000;
    mul.f32 %dsilu, %sig, %dsilu;
    mul.f32 %dg, %dout, %u;
    mul.f32 %dg, %dg, %dsilu;

    add.u64 %addr, %rd_dg, %off; st.global.f32 [%addr], %dg;
    add.u64 %addr, %rd_du, %off; st.global.f32 [%addr], %du;
DONE_SG_BWD:
    ret;
}

// 8. Flash-style Online-Softmax Causal GQA Forward on [B, S, H, Hd] / [B, S, H_kv, Hd]
//    Uses fast warp-shuffle + up to 4-warp shared reduction (supports hd <= 128).
// Grid: B * S * H, Block: hd.next_pow2().clamp(32, 128)
.visible .entry ns_flash_causal_gqa_fwd_f32(
    .param .u64 p_out,
    .param .u64 p_lse,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .f32 s_fa[4];
    .reg .pred %p<6>;
    .reg .u32 %bid, %rtid, %rntid, %nwarps, %lane, %warp, %seq, %nh, %nkv, %hd, %groups;
    .reg .u32 %tok_idx, %b, %qi, %h, %kvh, %kj, %k_row_idx, %lse_idx, %wi;
    .reg .u64 %rd_o, %rd_lse, %rd_q, %rd_k, %rd_v, %rd_sm, %q_base, %k_base, %off, %a1, %a2;
    .reg .f32 %scale, %qv, %kv, %vv, %prod, %tmp, %score, %m, %m_new, %alpha, %prob, %l, %acc, %inv_l, %lse_val;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u32 %seq, [p_seq_len];
    ld.param.u32 %nh, [p_n_heads];
    ld.param.u32 %nkv, [p_n_kv_heads];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    shr.u32 %nwarps, %rntid, 5;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_fa;

    rem.u32 %h, %bid, %nh;
    div.u32 %tok_idx, %bid, %nh;
    rem.u32 %qi, %tok_idx, %seq;
    div.u32 %b, %tok_idx, %seq;
    div.u32 %groups, %nh, %nkv;
    div.u32 %kvh, %h, %groups;

    setp.lt.u32 %p1, %rtid, %hd;
    mov.f32 %qv, 0f00000000;
    mul.wide.u32 %q_base, %bid, %hd;
    shl.b64 %q_base, %q_base, 2;
    @!%p1 bra L_FA_INIT;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_q, %q_base; add.u64 %a1, %a1, %off; ld.global.f32 %qv, [%a1];

L_FA_INIT:
    mov.f32 %m, 0fFF800000;
    mov.f32 %l, 0f00000000;
    mov.f32 %acc, 0f00000000;
    mov.u32 %kj, 0;

L_FA_KLOOP:
    setp.gt.u32 %p2, %kj, %qi;
    @%p2 bra L_FA_DONE_K;

    mad.lo.u32 %k_row_idx, %b, %seq, %kj;
    mad.lo.u32 %k_row_idx, %k_row_idx, %nkv, %kvh;
    mul.wide.u32 %k_base, %k_row_idx, %hd;
    shl.b64 %k_base, %k_base, 2;

    mov.f32 %prod, 0f00000000;
    mov.f32 %vv, 0f00000000;
    @!%p1 bra L_FA_SHFL;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_k, %k_base; add.u64 %a1, %a1, %off; ld.global.f32 %kv, [%a1];
    mul.f32 %prod, %qv, %kv;
    add.u64 %a2, %rd_v, %k_base; add.u64 %a2, %a2, %off; ld.global.f32 %vv, [%a2];

L_FA_SHFL:
    shfl.sync.bfly.b32 %tmp, %prod, 16, 31, 0xffffffff; add.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 8,  31, 0xffffffff; add.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 4,  31, 0xffffffff; add.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 2,  31, 0xffffffff; add.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 1,  31, 0xffffffff; add.f32 %prod, %prod, %tmp;

    setp.eq.u32 %p3, %nwarps, 1;
    @%p3 bra L_FA_SINGLE_WARP;

    setp.eq.u32 %p4, %lane, 0;
    @!%p4 bra L_FA_BS1;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %a1, %rd_sm, %off;
    st.shared.f32 [%a1], %prod;
L_FA_BS1:
    bar.sync 0;
    mov.f32 %score, 0f00000000;
    mov.u32 %wi, 0;
L_FA_SUMW:
    setp.ge.u32 %p4, %wi, %nwarps;
    @%p4 bra L_FA_SUMW_END;
    mul.wide.u32 %off, %wi, 4;
    add.u64 %a1, %rd_sm, %off;
    ld.shared.f32 %tmp, [%a1];
    add.f32 %score, %score, %tmp;
    add.u32 %wi, %wi, 1;
    bra L_FA_SUMW;
L_FA_SUMW_END:
    bar.sync 0; // WAR safety before next iteration writes s_fa!
    bra L_FA_UPDATE;

L_FA_SINGLE_WARP:
    mov.f32 %score, %prod;

L_FA_UPDATE:
    mul.f32 %score, %score, %scale;
    max.f32 %m_new, %m, %score;

    sub.f32 %tmp, %m, %m_new;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %alpha, %tmp;

    sub.f32 %tmp, %score, %m_new;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %prob, %tmp;

    fma.rn.f32 %l, %l, %alpha, %prob;
    mul.f32 %acc, %acc, %alpha;
    fma.rn.f32 %acc, %prob, %vv, %acc;
    mov.f32 %m, %m_new;

    add.u32 %kj, %kj, 1;
    bra L_FA_KLOOP;

L_FA_DONE_K:
    rcp.rn.f32 %inv_l, %l;
    @!%p1 bra L_FA_LSE;
    mul.f32 %acc, %acc, %inv_l;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_o, %q_base; add.u64 %a1, %a1, %off; st.global.f32 [%a1], %acc;

L_FA_LSE:
    setp.eq.u32 %p5, %rtid, 0;
    @!%p5 bra L_FA_EXIT;
    lg2.approx.f32 %tmp, %l;
    mul.f32 %tmp, %tmp, 0f3F317218;
    add.f32 %lse_val, %m, %tmp;
    mad.lo.u32 %lse_idx, %b, %nh, %h;
    mad.lo.u32 %lse_idx, %lse_idx, %seq, %qi;
    mul.wide.u32 %off, %lse_idx, 4;
    add.u64 %a1, %rd_lse, %off;
    st.global.f32 [%a1], %lse_val;

L_FA_EXIT:
    ret;
}

// 9. FlashAttention Backward Pass 1: computes D[b, h, qi] and dQ[b, qi, h, d] (ZERO atomics!)
.visible .entry ns_flash_attn_bwd_d_and_dq_f32(
    .param .u64 p_dq,
    .param .u64 p_dvec,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_out,
    .param .u64 p_dout,
    .param .u64 p_lse,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .f32 s_a[4];
    .shared .f32 s_b[4];
    .reg .pred %p<6>;
    .reg .u32 %bid, %rtid, %rntid, %nwarps, %lane, %warp, %seq, %nh, %nkv, %hd, %groups;
    .reg .u32 %tok_idx, %b, %qi, %h, %kvh, %kj, %k_row_idx, %lse_idx, %wi;
    .reg .u64 %rd_dq, %rd_dv, %rd_q, %rd_k, %rd_v, %rd_o, %rd_do, %rd_lse, %rd_sa, %rd_sb;
    .reg .u64 %q_base, %k_base, %off, %a1, %a2;
    .reg .f32 %scale, %qv, %ov, %dov, %kv, %vv, %lse_val, %d_val;
    .reg .f32 %pa, %pb, %ta, %tb, %score, %dp, %prob, %ds, %dq_acc, %tmp;

    ld.param.u64 %rd_dq, [p_dq];
    ld.param.u64 %rd_dv, [p_dvec];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_do, [p_dout];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u32 %seq, [p_seq_len];
    ld.param.u32 %nh, [p_n_heads];
    ld.param.u32 %nkv, [p_n_kv_heads];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    shr.u32 %nwarps, %rntid, 5;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sa, s_a;
    mov.u64 %rd_sb, s_b;

    rem.u32 %h, %bid, %nh;
    div.u32 %tok_idx, %bid, %nh;
    rem.u32 %qi, %tok_idx, %seq;
    div.u32 %b, %tok_idx, %seq;
    div.u32 %groups, %nh, %nkv;
    div.u32 %kvh, %h, %groups;

    mad.lo.u32 %lse_idx, %b, %nh, %h;
    mad.lo.u32 %lse_idx, %lse_idx, %seq, %qi;
    mul.wide.u32 %off, %lse_idx, 4;
    add.u64 %a1, %rd_lse, %off;
    ld.global.f32 %lse_val, [%a1];

    setp.lt.u32 %p1, %rtid, %hd;
    mov.f32 %qv, 0f00000000;
    mov.f32 %ov, 0f00000000;
    mov.f32 %dov, 0f00000000;
    mul.wide.u32 %q_base, %bid, %hd;
    shl.b64 %q_base, %q_base, 2;
    @!%p1 bra L_DQ_DCOMP;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_q, %q_base; add.u64 %a1, %a1, %off; ld.global.f32 %qv, [%a1];
    add.u64 %a1, %rd_o, %q_base; add.u64 %a1, %a1, %off; ld.global.f32 %ov, [%a1];
    add.u64 %a1, %rd_do, %q_base; add.u64 %a1, %a1, %off; ld.global.f32 %dov, [%a1];

L_DQ_DCOMP:
    mul.f32 %pa, %dov, %ov;
    shfl.sync.bfly.b32 %ta, %pa, 16, 31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 8,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 4,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 2,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 1,  31, 0xffffffff; add.f32 %pa, %pa, %ta;

    setp.eq.u32 %p2, %nwarps, 1;
    @%p2 bra L_DQ_D1W;
    setp.eq.u32 %p3, %lane, 0;
    @!%p3 bra L_DQ_DBS;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sa, %off; st.shared.f32 [%a1], %pa;
L_DQ_DBS:
    bar.sync 0;
    mov.f32 %d_val, 0f00000000;
    mov.u32 %wi, 0;
L_DQ_DSUM:
    setp.ge.u32 %p3, %wi, %nwarps;
    @%p3 bra L_DQ_DSUM_END;
    mul.wide.u32 %off, %wi, 4; add.u64 %a1, %rd_sa, %off; ld.shared.f32 %ta, [%a1];
    add.f32 %d_val, %d_val, %ta;
    add.u32 %wi, %wi, 1;
    bra L_DQ_DSUM;
L_DQ_DSUM_END:
    bar.sync 0;
    bra L_DQ_DSTORE;
L_DQ_D1W:
    mov.f32 %d_val, %pa;

L_DQ_DSTORE:
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_DQ_START;
    mul.wide.u32 %off, %lse_idx, 4;
    add.u64 %a1, %rd_dv, %off;
    st.global.f32 [%a1], %d_val;

L_DQ_START:
    mov.f32 %dq_acc, 0f00000000;
    mov.u32 %kj, 0;

L_DQ_KLOOP:
    setp.gt.u32 %p2, %kj, %qi;
    @%p2 bra L_DQ_DONE;

    mad.lo.u32 %k_row_idx, %b, %seq, %kj;
    mad.lo.u32 %k_row_idx, %k_row_idx, %nkv, %kvh;
    mul.wide.u32 %k_base, %k_row_idx, %hd;
    shl.b64 %k_base, %k_base, 2;

    mov.f32 %kv, 0f00000000;
    mov.f32 %vv, 0f00000000;
    mov.f32 %pa, 0f00000000;
    mov.f32 %pb, 0f00000000;
    @!%p1 bra L_DQ_SHFL;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_k, %k_base; add.u64 %a1, %a1, %off; ld.global.f32 %kv, [%a1];
    add.u64 %a2, %rd_v, %k_base; add.u64 %a2, %a2, %off; ld.global.f32 %vv, [%a2];
    mul.f32 %pa, %qv, %kv;
    mul.f32 %pb, %dov, %vv;

L_DQ_SHFL:
    shfl.sync.bfly.b32 %ta, %pa, 16, 31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 8,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 4,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 2,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 1,  31, 0xffffffff; add.f32 %pa, %pa, %ta;

    shfl.sync.bfly.b32 %tb, %pb, 16, 31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 8,  31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 4,  31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 2,  31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 1,  31, 0xffffffff; add.f32 %pb, %pb, %tb;

    setp.eq.u32 %p3, %nwarps, 1;
    @%p3 bra L_DQ_1W;
    setp.eq.u32 %p5, %lane, 0;
    @!%p5 bra L_DQ_BS2;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %a1, %rd_sa, %off; st.shared.f32 [%a1], %pa;
    add.u64 %a2, %rd_sb, %off; st.shared.f32 [%a2], %pb;
L_DQ_BS2:
    bar.sync 0;
    mov.f32 %score, 0f00000000;
    mov.f32 %dp, 0f00000000;
    mov.u32 %wi, 0;
L_DQ_SUMW:
    setp.ge.u32 %p5, %wi, %nwarps;
    @%p5 bra L_DQ_SUMW_END;
    mul.wide.u32 %off, %wi, 4;
    add.u64 %a1, %rd_sa, %off; ld.shared.f32 %ta, [%a1]; add.f32 %score, %score, %ta;
    add.u64 %a2, %rd_sb, %off; ld.shared.f32 %tb, [%a2]; add.f32 %dp, %dp, %tb;
    add.u32 %wi, %wi, 1;
    bra L_DQ_SUMW;
L_DQ_SUMW_END:
    bar.sync 0;
    bra L_DQ_ACC;
L_DQ_1W:
    mov.f32 %score, %pa;
    mov.f32 %dp, %pb;

L_DQ_ACC:
    mul.f32 %score, %score, %scale;
    sub.f32 %tmp, %score, %lse_val;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %prob, %tmp;

    sub.f32 %ds, %dp, %d_val;
    mul.f32 %ds, %ds, %prob;
    mul.f32 %ds, %ds, %scale;
    fma.rn.f32 %dq_acc, %ds, %kv, %dq_acc;

    add.u32 %kj, %kj, 1;
    bra L_DQ_KLOOP;

L_DQ_DONE:
    @!%p1 bra L_DQ_EXIT;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_dq, %q_base; add.u64 %a1, %a1, %off; st.global.f32 [%a1], %dq_acc;
L_DQ_EXIT:
    ret;
}

// 10. FlashAttention Backward Pass 2: computes dK and dV across all GQA query heads (ZERO atomics!)
.visible .entry ns_flash_attn_bwd_dkv_f32(
    .param .u64 p_dk,
    .param .u64 p_dv,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_dout,
    .param .u64 p_lse,
    .param .u64 p_dvec,
    .param .u32 p_seq_len,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .f32 s_a[4];
    .shared .f32 s_b[4];
    .reg .pred %p<6>;
    .reg .u32 %bid, %rtid, %rntid, %nwarps, %lane, %warp, %seq, %nh, %nkv, %hd, %groups;
    .reg .u32 %tok_idx, %b, %kj, %kvh, %g, %h, %qi, %q_row_idx, %lse_idx, %wi;
    .reg .u64 %rd_dk, %rd_dv, %rd_q, %rd_k, %rd_v, %rd_do, %rd_lse, %rd_dvec, %rd_sa, %rd_sb;
    .reg .u64 %k_base, %q_base, %off, %a1, %a2;
    .reg .f32 %scale, %kv, %vv, %qv, %dov, %dk_acc, %dv_acc, %lse_val, %d_val;
    .reg .f32 %pa, %pb, %ta, %tb, %score, %dp, %prob, %ds, %tmp;

    ld.param.u64 %rd_dk, [p_dk];
    ld.param.u64 %rd_dv, [p_dv];
    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_do, [p_dout];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u64 %rd_dvec, [p_dvec];
    ld.param.u32 %seq, [p_seq_len];
    ld.param.u32 %nh, [p_n_heads];
    ld.param.u32 %nkv, [p_n_kv_heads];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    shr.u32 %nwarps, %rntid, 5;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sa, s_a;
    mov.u64 %rd_sb, s_b;

    rem.u32 %kvh, %bid, %nkv;
    div.u32 %tok_idx, %bid, %nkv;
    rem.u32 %kj, %tok_idx, %seq;
    div.u32 %b, %tok_idx, %seq;
    div.u32 %groups, %nh, %nkv;

    setp.lt.u32 %p1, %rtid, %hd;
    mov.f32 %kv, 0f00000000;
    mov.f32 %vv, 0f00000000;
    mul.wide.u32 %k_base, %bid, %hd;
    shl.b64 %k_base, %k_base, 2;
    @!%p1 bra L_DKV_INIT;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_k, %k_base; add.u64 %a1, %a1, %off; ld.global.f32 %kv, [%a1];
    add.u64 %a2, %rd_v, %k_base; add.u64 %a2, %a2, %off; ld.global.f32 %vv, [%a2];

L_DKV_INIT:
    mov.f32 %dk_acc, 0f00000000;
    mov.f32 %dv_acc, 0f00000000;
    mov.u32 %g, 0;

L_DKV_GLOOP:
    setp.ge.u32 %p2, %g, %groups;
    @%p2 bra L_DKV_DONE;
    mad.lo.u32 %h, %kvh, %groups, %g;
    mov.u32 %qi, %kj;

L_DKV_QLOOP:
    setp.ge.u32 %p3, %qi, %seq;
    @%p3 bra L_DKV_GNEXT;

    mad.lo.u32 %q_row_idx, %b, %seq, %qi;
    mad.lo.u32 %q_row_idx, %q_row_idx, %nh, %h;
    mul.wide.u32 %q_base, %q_row_idx, %hd;
    shl.b64 %q_base, %q_base, 2;

    mov.f32 %qv, 0f00000000;
    mov.f32 %dov, 0f00000000;
    mov.f32 %pa, 0f00000000;
    mov.f32 %pb, 0f00000000;
    @!%p1 bra L_DKV_SHFL;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_q, %q_base; add.u64 %a1, %a1, %off; ld.global.f32 %qv, [%a1];
    add.u64 %a2, %rd_do, %q_base; add.u64 %a2, %a2, %off; ld.global.f32 %dov, [%a2];
    mul.f32 %pa, %qv, %kv;
    mul.f32 %pb, %dov, %vv;

L_DKV_SHFL:
    shfl.sync.bfly.b32 %ta, %pa, 16, 31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 8,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 4,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 2,  31, 0xffffffff; add.f32 %pa, %pa, %ta;
    shfl.sync.bfly.b32 %ta, %pa, 1,  31, 0xffffffff; add.f32 %pa, %pa, %ta;

    shfl.sync.bfly.b32 %tb, %pb, 16, 31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 8,  31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 4,  31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 2,  31, 0xffffffff; add.f32 %pb, %pb, %tb;
    shfl.sync.bfly.b32 %tb, %pb, 1,  31, 0xffffffff; add.f32 %pb, %pb, %tb;

    setp.eq.u32 %p4, %nwarps, 1;
    @%p4 bra L_DKV_1W;
    setp.eq.u32 %p5, %lane, 0;
    @!%p5 bra L_DKV_BS;
    mul.wide.u32 %off, %warp, 4;
    add.u64 %a1, %rd_sa, %off; st.shared.f32 [%a1], %pa;
    add.u64 %a2, %rd_sb, %off; st.shared.f32 [%a2], %pb;
L_DKV_BS:
    bar.sync 0;
    mov.f32 %score, 0f00000000;
    mov.f32 %dp, 0f00000000;
    mov.u32 %wi, 0;
L_DKV_SUMW:
    setp.ge.u32 %p5, %wi, %nwarps;
    @%p5 bra L_DKV_SUMW_END;
    mul.wide.u32 %off, %wi, 4;
    add.u64 %a1, %rd_sa, %off; ld.shared.f32 %ta, [%a1]; add.f32 %score, %score, %ta;
    add.u64 %a2, %rd_sb, %off; ld.shared.f32 %tb, [%a2]; add.f32 %dp, %dp, %tb;
    add.u32 %wi, %wi, 1;
    bra L_DKV_SUMW;
L_DKV_SUMW_END:
    bar.sync 0;
    bra L_DKV_ACC;
L_DKV_1W:
    mov.f32 %score, %pa;
    mov.f32 %dp, %pb;

L_DKV_ACC:
    mad.lo.u32 %lse_idx, %b, %nh, %h;
    mad.lo.u32 %lse_idx, %lse_idx, %seq, %qi;
    mul.wide.u32 %off, %lse_idx, 4;
    add.u64 %a1, %rd_lse, %off; ld.global.f32 %lse_val, [%a1];
    add.u64 %a2, %rd_dvec, %off; ld.global.f32 %d_val, [%a2];

    mul.f32 %score, %score, %scale;
    sub.f32 %tmp, %score, %lse_val;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %prob, %tmp;

    sub.f32 %ds, %dp, %d_val;
    mul.f32 %ds, %ds, %prob;
    mul.f32 %ds, %ds, %scale;

    fma.rn.f32 %dv_acc, %prob, %dov, %dv_acc;
    fma.rn.f32 %dk_acc, %ds, %qv, %dk_acc;

    add.u32 %qi, %qi, 1;
    bra L_DKV_QLOOP;

L_DKV_GNEXT:
    add.u32 %g, %g, 1;
    bra L_DKV_GLOOP;

L_DKV_DONE:
    @!%p1 bra L_DKV_EXIT;
    mul.wide.u32 %off, %rtid, 4;
    add.u64 %a1, %rd_dk, %k_base; add.u64 %a1, %a1, %off; st.global.f32 [%a1], %dk_acc;
    add.u64 %a2, %rd_dv, %k_base; add.u64 %a2, %a2, %off; st.global.f32 [%a2], %dv_acc;
L_DKV_EXIT:
    ret;
}

// 11. Fused Cross-Entropy Forward + Backward (supports in-place d_logits == logits & ignore_index!)
// Grid: rows, Block: 256
.visible .entry ns_cross_entropy_fwd_bwd_f32(
    .param .u64 p_loss_sum,
    .param .u64 p_dlogits,
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u32 p_vocab,
    .param .f32 p_inv_divisor,
    .param .s32 p_ignore_index
) {
    .shared .f32 s_ce[8];
    .reg .pred %p<6>;
    .reg .u32 %row, %rtid, %v, %i, %lane, %warp, %utgt;
    .reg .s32 %tgt, %ign;
    .reg .u64 %rd_ls, %rd_dl, %rd_l, %rd_t, %rd_sm, %row_base, %off, %a1, %a2;
    .reg .f32 %inv_div, %mx, %sum, %val, %tmp, %lse, %prob, %g, %nll, %old;

    ld.param.u64 %rd_ls, [p_loss_sum];
    ld.param.u64 %rd_dl, [p_dlogits];
    ld.param.u64 %rd_l, [p_logits];
    ld.param.u64 %rd_t, [p_targets];
    ld.param.u32 %v, [p_vocab];
    ld.param.f32 %inv_div, [p_inv_divisor];
    ld.param.s32 %ign, [p_ignore_index];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_ce;

    mul.wide.u32 %off, %row, 4;
    add.u64 %a1, %rd_t, %off;
    ld.global.s32 %tgt, [%a1];

    mul.wide.u32 %row_base, %row, %v;
    shl.b64 %row_base, %row_base, 2;

    setp.eq.s32 %p1, %tgt, %ign;
    @!%p1 bra L_CE_VALID;

    mov.u32 %i, %rtid;
L_CE_ZERO:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CE_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_dl, %row_base; add.u64 %a1, %a1, %off;
    st.global.f32 [%a1], 0f00000000;
    add.u32 %i, %i, 256;
    bra L_CE_ZERO;

L_CE_VALID:
    // Pass 1: Row max
    mov.f32 %mx, 0fFF800000;
    mov.u32 %i, %rtid;
L_CE_MAX:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CE_MAX_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    max.f32 %mx, %mx, %val;
    add.u32 %i, %i, 256;
    bra L_CE_MAX;
L_CE_MAX_END:
    shfl.sync.bfly.b32 %tmp, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 8,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 4,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 2,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 1,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    setp.eq.u32 %p3, %lane, 0;
    @!%p3 bra L_CE_MS1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %mx;
L_CE_MS1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %mx, 0fFF800000;
    @!%p3 bra L_CE_MW0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %mx, [%a1];
L_CE_MW0:
    shfl.sync.bfly.b32 %tmp, %mx, 4, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 2, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 1, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_CE_MS2;
    st.shared.f32 [%rd_sm], %mx;
L_CE_MS2:
    bar.sync 0;
    ld.shared.f32 %mx, [%rd_sm];
    bar.sync 0;

    // Pass 2: sum(exp(x - mx))
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %rtid;
L_CE_SUM:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CE_SUM_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    sub.f32 %tmp, %val, %mx;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %tmp, %tmp;
    add.f32 %sum, %sum, %tmp;
    add.u32 %i, %i, 256;
    bra L_CE_SUM;
L_CE_SUM_END:
    shfl.sync.bfly.b32 %tmp, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 8,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 4,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 2,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 1,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    setp.eq.u32 %p3, %lane, 0;
    @!%p3 bra L_CE_SS1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %sum;
L_CE_SS1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %sum, 0f00000000;
    @!%p3 bra L_CE_SW0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %sum, [%a1];
L_CE_SW0:
    shfl.sync.bfly.b32 %tmp, %sum, 4, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 2, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 1, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;

    mov.b32 %utgt, %tgt;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_CE_SS2;
    lg2.approx.f32 %tmp, %sum;
    mul.f32 %tmp, %tmp, 0f3F317218;
    add.f32 %lse, %mx, %tmp;
    st.shared.f32 [%rd_sm], %lse;
    mul.wide.u32 %off, %utgt, 4;
    add.u64 %a1, %rd_l, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    sub.f32 %nll, %lse, %val;
    atom.global.add.f32 %old, [%rd_ls], %nll;
L_CE_SS2:
    bar.sync 0;
    ld.shared.f32 %lse, [%rd_sm];

    // Pass 3: write d_logits (in-place safe because Thread 0 already read logits[tgt]!)
    mov.u32 %i, %rtid;
L_CE_WR:
    setp.ge.u32 %p2, %i, %v;
    @%p2 bra L_CE_EXIT;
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
    bra L_CE_WR;

L_CE_EXIT:
    ret;
}

// 12. Global squared L2 norm partial reduction -> atom.global.add.f32 into out_sum_sq[0]
// Grid: min(1024, ceil(n / 256)), Block: 256
.visible .entry ns_grad_norm_sq_f32(
    .param .u64 p_out,
    .param .u64 p_x,
    .param .u32 p_n
) {
    .shared .f32 s_gn[8];
    .reg .pred %p<5>;
    .reg .u32 %rtid, %rc, %rn, %rnc, %i, %step, %n, %lane, %warp;
    .reg .u64 %rd_o, %rd_x, %rd_sm, %off, %a1;
    .reg .f32 %acc, %val, %tmp, %old;

    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_x, [p_x];
    ld.param.u32 %n, [p_n];

    mov.u32 %rtid, %tid.x;
    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rnc, %nctaid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_gn;
    mad.lo.u32 %i, %rc, %rn, %rtid;
    mul.lo.u32 %step, %rnc, %rn;

    mov.f32 %acc, 0f00000000;
L_GN_LOOP:
    setp.ge.u32 %p1, %i, %n;
    @%p1 bra L_GN_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_x, %off;
    ld.global.f32 %val, [%a1];
    fma.rn.f32 %acc, %val, %val, %acc;
    add.u32 %i, %i, %step;
    bra L_GN_LOOP;
L_GN_END:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 8,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 4,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_GN_S1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %acc;
L_GN_S1:
    bar.sync 0;
    setp.lt.u32 %p3, %rtid, 8;
    mov.f32 %acc, 0f00000000;
    @!%p3 bra L_GN_W0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %acc, [%a1];
L_GN_W0:
    shfl.sync.bfly.b32 %tmp, %acc, 4, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_GN_EXIT;
    atom.global.add.f32 %old, [%rd_o], %acc;
L_GN_EXIT:
    ret;
}

// 13. In-place vector scale: x[i] *= alpha
.visible .entry ns_scale_inplace_f32(
    .param .u64 p_x,
    .param .f32 p_alpha,
    .param .u32 p_n
) {
    .reg .pred %p1;
    .reg .u32 %i, %n, %rc, %rn, %rt;
    .reg .u64 %rd_x, %off, %addr;
    .reg .f32 %alpha, %v;

    ld.param.u64 %rd_x, [p_x];
    ld.param.f32 %alpha, [p_alpha];
    ld.param.u32 %n, [p_n];

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %i, %rc, %rn, %rt;
    setp.ge.u32 %p1, %i, %n;
    @%p1 bra DONE_SC;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %rd_x, %off;
    ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %alpha;
    st.global.f32 [%addr], %v;
DONE_SC:
    ret;
}

// 14. Single-pass Fused GPU AdamW + optional BF16/FP16 shadow cast + optional zero_grad
.visible .entry ns_fused_adamw_step_f32(
    .param .u64 p_w,
    .param .u64 p_w_half,
    .param .u64 p_m,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u32 p_n,
    .param .f32 p_decay_mult,
    .param .f32 p_b1,
    .param .f32 p_one_m_b1,
    .param .f32 p_b2,
    .param .f32 p_one_m_b2,
    .param .f32 p_step_size,
    .param .f32 p_inv_sqrt_bc2,
    .param .f32 p_eps,
    .param .f32 p_grad_scale,
    .param .u32 p_cast_mode,
    .param .u32 p_zero_grad
) {
    .reg .pred %p<5>;
    .reg .u32 %i, %n, %rc, %rn, %rt, %cm, %zg, %bits, %lo, %lsb, %bias, %rnd, %bf;
    .reg .u16 %h_bf;
    .reg .b16 %b_f16;
    .reg .u64 %rd_w, %rd_wh, %rd_m, %rd_v, %rd_g, %off4, %off2, %addr;
    .reg .f32 %dm, %b1, %omb1, %b2, %omb2, %ss, %isbc2, %eps, %gs;
    .reg .f32 %w, %m, %v, %g, %g2, %denom, %upd;

    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_wh, [p_w_half];
    ld.param.u64 %rd_m, [p_m];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_g, [p_g];
    ld.param.u32 %n, [p_n];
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
    ld.param.u32 %zg, [p_zero_grad];

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %i, %rc, %rn, %rt;
    setp.ge.u32 %p1, %i, %n;
    @%p1 bra DONE_ADAMW;

    mul.wide.u32 %off4, %i, 4;
    add.u64 %addr, %rd_w, %off4; ld.global.f32 %w, [%addr];
    add.u64 %addr, %rd_m, %off4; ld.global.f32 %m, [%addr];
    add.u64 %addr, %rd_v, %off4; ld.global.f32 %v, [%addr];
    add.u64 %addr, %rd_g, %off4; ld.global.f32 %g, [%addr];

    mul.f32 %g, %g, %gs;
    mul.f32 %w, %w, %dm;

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
    add.u64 %addr, %rd_m, %off4; st.global.f32 [%addr], %m;
    add.u64 %addr, %rd_v, %off4; st.global.f32 [%addr], %v;

    setp.ne.u32 %p2, %zg, 0;
    @!%p2 bra L_ADAMW_CAST;
    add.u64 %addr, %rd_g, %off4; st.global.f32 [%addr], 0f00000000;

L_ADAMW_CAST:
    setp.eq.u32 %p3, %cm, 1;
    @!%p3 bra L_ADAMW_F16;
    mov.b32 %bits, %w;
    shr.b32 %lo, %bits, 16;
    and.b32 %lsb, %lo, 1;
    add.u32 %bias, %lsb, 0x7fff;
    add.u32 %rnd, %bits, %bias;
    shr.b32 %bf, %rnd, 16;
    cvt.u16.u32 %h_bf, %bf;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_wh, %off2;
    st.global.u16 [%addr], %h_bf;
    bra DONE_ADAMW;

L_ADAMW_F16:
    setp.eq.u32 %p4, %cm, 2;
    @!%p4 bra DONE_ADAMW;
    cvt.rn.f16.f32 %b_f16, %w;
    mul.wide.u32 %off2, %i, 2;
    add.u64 %addr, %rd_wh, %off2;
    st.global.b16 [%addr], %b_f16;

DONE_ADAMW:
    ret;
}

// 15. Transpose + optional GQA head expand: [B, S, H_src, Hd] -> [B, H_src * groups, S, Hd]
//     Supports chunking along batch starting at batch offset `b_start` (processes `b_count` batches)
.visible .entry ns_bshd_to_bhsd_expand_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_b_start,
    .param .u32 p_b_count,
    .param .u32 p_seq,
    .param .u32 p_h_src,
    .param .u32 p_groups,
    .param .u32 p_hd
) {
    .reg .pred %p1;
    .reg .u32 %rc, %rn, %rt, %idx, %total, %bc, %bs, %seq, %hs, %grp, %hd, %hdst;
    .reg .u32 %d, %rem1, %s, %rem2, %h_out, %b_rel, %h_in, %b_abs, %src_idx;
    .reg .u64 %rd_dst, %rd_src, %off, %addr;
    .reg .f32 %val;

    ld.param.u64 %rd_dst, [p_dst];
    ld.param.u64 %rd_src, [p_src];
    ld.param.u32 %bs, [p_b_start];
    ld.param.u32 %bc, [p_b_count];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %hs, [p_h_src];
    ld.param.u32 %grp, [p_groups];
    ld.param.u32 %hd, [p_hd];

    mul.lo.u32 %hdst, %hs, %grp;
    mul.lo.u32 %total, %bc, %hdst;
    mul.lo.u32 %total, %total, %seq;
    mul.lo.u32 %total, %total, %hd;

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %idx, %rc, %rn, %rt;
    setp.ge.u32 %p1, %idx, %total;
    @%p1 bra DONE_B2H;

    // Decode dst idx = (((b_rel * hdst + h_out) * seq + s) * hd + d)
    rem.u32 %d, %idx, %hd;
    div.u32 %rem1, %idx, %hd;
    rem.u32 %s, %rem1, %seq;
    div.u32 %rem2, %rem1, %seq;
    rem.u32 %h_out, %rem2, %hdst;
    div.u32 %b_rel, %rem2, %hdst;

    div.u32 %h_in, %h_out, %grp;
    add.u32 %b_abs, %bs, %b_rel;

    // src idx = (((b_abs * seq + s) * hs + h_in) * hd + d)
    mad.lo.u32 %src_idx, %b_abs, %seq, %s;
    mad.lo.u32 %src_idx, %src_idx, %hs, %h_in;
    mad.lo.u32 %src_idx, %src_idx, %hd, %d;

    mul.wide.u32 %off, %src_idx, 4;
    add.u64 %addr, %rd_src, %off;
    ld.global.f32 %val, [%addr];

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %rd_dst, %off;
    st.global.f32 [%addr], %val;
DONE_B2H:
    ret;
}

// 16. Transpose + optional GQA head sum-reduce: [b_count, H_dst * groups, S, Hd] -> [B, S, H_dst, Hd] (at b_start)
.visible .entry ns_bhsd_to_bshd_reduce_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_b_start,
    .param .u32 p_b_count,
    .param .u32 p_seq,
    .param .u32 p_h_dst,
    .param .u32 p_groups,
    .param .u32 p_hd
) {
    .reg .pred %p<3>;
    .reg .u32 %rc, %rn, %rt, %idx, %total, %bs, %bc, %seq, %hdst, %grp, %hd, %hsrc;
    .reg .u32 %d, %rem1, %h_out, %rem2, %s, %b_rel, %b_abs, %g, %h_in, %src_idx, %dst_idx;
    .reg .u64 %rd_dst, %rd_src, %off, %addr;
    .reg .f32 %acc, %val;

    ld.param.u64 %rd_dst, [p_dst];
    ld.param.u64 %rd_src, [p_src];
    ld.param.u32 %bs, [p_b_start];
    ld.param.u32 %bc, [p_b_count];
    ld.param.u32 %seq, [p_seq];
    ld.param.u32 %hdst, [p_h_dst];
    ld.param.u32 %grp, [p_groups];
    ld.param.u32 %hd, [p_hd];

    mul.lo.u32 %hsrc, %hdst, %grp;
    mul.lo.u32 %total, %bc, %seq;
    mul.lo.u32 %total, %total, %hdst;
    mul.lo.u32 %total, %total, %hd;

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %idx, %rc, %rn, %rt;
    setp.ge.u32 %p1, %idx, %total;
    @%p1 bra DONE_H2B;

    // Decode rel dst idx = (((b_rel * seq + s) * hdst + h_out) * hd + d)
    rem.u32 %d, %idx, %hd;
    div.u32 %rem1, %idx, %hd;
    rem.u32 %h_out, %rem1, %hdst;
    div.u32 %rem2, %rem1, %hdst;
    rem.u32 %s, %rem2, %seq;
    div.u32 %b_rel, %rem2, %seq;

    mov.f32 %acc, 0f00000000;
    mov.u32 %g, 0;
L_H2B_G:
    setp.ge.u32 %p2, %g, %grp;
    @%p2 bra L_H2B_WR;
    mad.lo.u32 %h_in, %h_out, %grp, %g;
    mad.lo.u32 %src_idx, %b_rel, %hsrc, %h_in;
    mad.lo.u32 %src_idx, %src_idx, %seq, %s;
    mad.lo.u32 %src_idx, %src_idx, %hd, %d;
    mul.wide.u32 %off, %src_idx, 4;
    add.u64 %addr, %rd_src, %off;
    ld.global.f32 %val, [%addr];
    add.f32 %acc, %acc, %val;
    add.u32 %g, %g, 1;
    bra L_H2B_G;

L_H2B_WR:
    add.u32 %b_abs, %bs, %b_rel;
    mad.lo.u32 %dst_idx, %b_abs, %seq, %s;
    mad.lo.u32 %dst_idx, %dst_idx, %hdst, %h_out;
    mad.lo.u32 %dst_idx, %dst_idx, %hd, %d;
    mul.wide.u32 %off, %dst_idx, 4;
    add.u64 %addr, %rd_dst, %off;
    st.global.f32 [%addr], %acc;
DONE_H2B:
    ret;
}

// 17. Causal Softmax + LSE in-place on [bh_count, S, S] (writes P in-place and saves lse[bh_base + bh, qi])
// Grid: bh_count * S, Block: 256
.visible .entry ns_causal_softmax_lse_f32(
    .param .u64 p_mat,
    .param .u64 p_lse,
    .param .u32 p_lse_offset,
    .param .u32 p_seq
) {
    .shared .f32 s_csm[8];
    .reg .pred %p<5>;
    .reg .u32 %row, %rtid, %lane, %warp, %seq, %qi, %i, %lse_off, %lse_idx;
    .reg .u64 %rd_m, %rd_lse, %rd_sm, %row_base, %off, %a1;
    .reg .f32 %mx, %sum, %val, %tmp, %lse_v;

    ld.param.u64 %rd_m, [p_mat];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u32 %lse_off, [p_lse_offset];
    ld.param.u32 %seq, [p_seq];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_csm;

    rem.u32 %qi, %row, %seq;
    mul.wide.u32 %row_base, %row, %seq;
    shl.b64 %row_base, %row_base, 2;

    // Pass 1: max over [0..=qi]
    mov.f32 %mx, 0fFF800000;
    mov.u32 %i, %rtid;
L_CSM_MAX:
    setp.gt.u32 %p1, %i, %qi;
    @%p1 bra L_CSM_MAX_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_m, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    max.f32 %mx, %mx, %val;
    add.u32 %i, %i, 256;
    bra L_CSM_MAX;
L_CSM_MAX_END:
    shfl.sync.bfly.b32 %tmp, %mx, 16, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 8,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 4,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 2,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 1,  31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_CSM_MS1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %mx;
L_CSM_MS1:
    bar.sync 0;
    setp.lt.u32 %p2, %rtid, 8;
    mov.f32 %mx, 0fFF800000;
    @!%p2 bra L_CSM_MW0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %mx, [%a1];
L_CSM_MW0:
    shfl.sync.bfly.b32 %tmp, %mx, 4, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 2, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    shfl.sync.bfly.b32 %tmp, %mx, 1, 31, 0xffffffff; max.f32 %mx, %mx, %tmp;
    setp.eq.u32 %p3, %rtid, 0;
    @!%p3 bra L_CSM_MS2;
    st.shared.f32 [%rd_sm], %mx;
L_CSM_MS2:
    bar.sync 0;
    ld.shared.f32 %mx, [%rd_sm];
    bar.sync 0;

    // Pass 2: sum exp over [0..=qi]
    mov.f32 %sum, 0f00000000;
    mov.u32 %i, %rtid;
L_CSM_SUM:
    setp.gt.u32 %p1, %i, %qi;
    @%p1 bra L_CSM_SUM_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_m, %row_base; add.u64 %a1, %a1, %off; ld.global.f32 %val, [%a1];
    sub.f32 %tmp, %val, %mx;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %tmp, %tmp;
    add.f32 %sum, %sum, %tmp;
    add.u32 %i, %i, 256;
    bra L_CSM_SUM;
L_CSM_SUM_END:
    shfl.sync.bfly.b32 %tmp, %sum, 16, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 8,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 4,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 2,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 1,  31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    setp.eq.u32 %p2, %lane, 0;
    @!%p2 bra L_CSM_SS1;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %sum;
L_CSM_SS1:
    bar.sync 0;
    setp.lt.u32 %p2, %rtid, 8;
    mov.f32 %sum, 0f00000000;
    @!%p2 bra L_CSM_SW0;
    mul.wide.u32 %off, %rtid, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %sum, [%a1];
L_CSM_SW0:
    shfl.sync.bfly.b32 %tmp, %sum, 4, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 2, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    shfl.sync.bfly.b32 %tmp, %sum, 1, 31, 0xffffffff; add.f32 %sum, %sum, %tmp;
    setp.eq.u32 %p3, %rtid, 0;
    @!%p3 bra L_CSM_SS2;
    lg2.approx.f32 %tmp, %sum;
    mul.f32 %tmp, %tmp, 0f3F317218;
    add.f32 %lse_v, %mx, %tmp;
    st.shared.f32 [%rd_sm], %lse_v;
    add.u32 %lse_idx, %lse_off, %row;
    mul.wide.u32 %off, %lse_idx, 4;
    add.u64 %a1, %rd_lse, %off;
    st.global.f32 [%a1], %lse_v;
L_CSM_SS2:
    bar.sync 0;
    ld.shared.f32 %lse_v, [%rd_sm];

    // Pass 3: write exp(x - lse) for i <= qi and 0.0 for i > qi
    mov.u32 %i, %rtid;
L_CSM_WR:
    setp.ge.u32 %p1, %i, %seq;
    @%p1 bra L_CSM_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %a1, %rd_m, %row_base; add.u64 %a1, %a1, %off;
    setp.gt.u32 %p4, %i, %qi;
    @%p4 bra L_CSM_ZERO;
    ld.global.f32 %val, [%a1];
    sub.f32 %tmp, %val, %lse_v;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %tmp, %tmp;
    st.global.f32 [%a1], %tmp;
    add.u32 %i, %i, 256;
    bra L_CSM_WR;
L_CSM_ZERO:
    st.global.f32 [%a1], 0f00000000;
    add.u32 %i, %i, 256;
    bra L_CSM_WR;
L_CSM_EXIT:
    ret;
}

// 18. Attention backward row D[b, h, qi] = dot(dout_bhsd, out_bhsd) for [bh_count, S, Hd]
// Grid: bh_count * S, Block: hd.next_pow2().clamp(32, 128)
.visible .entry ns_attn_row_d_bhsd_f32(
    .param .u64 p_dvec,
    .param .u64 p_out,
    .param .u64 p_dout,
    .param .u32 p_hd
) {
    .shared .f32 s_rd[4];
    .reg .pred %p<5>;
    .reg .u32 %row, %rtid, %rntid, %nwarps, %lane, %warp, %hd, %wi;
    .reg .u64 %rd_dv, %rd_o, %rd_do, %rd_sm, %base, %off, %a1;
    .reg .f32 %ov, %dov, %acc, %tmp;

    ld.param.u64 %rd_dv, [p_dvec];
    ld.param.u64 %rd_o, [p_out];
    ld.param.u64 %rd_do, [p_dout];
    ld.param.u32 %hd, [p_hd];

    mov.u32 %row, %ctaid.x;
    mov.u32 %rtid, %tid.x;
    mov.u32 %rntid, %ntid.x;
    shr.u32 %nwarps, %rntid, 5;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u64 %rd_sm, s_rd;

    setp.lt.u32 %p1, %rtid, %hd;
    mov.f32 %acc, 0f00000000;
    @!%p1 bra L_RD_SHFL;
    mul.wide.u32 %base, %row, %hd;
    cvt.u64.u32 %off, %rtid;
    add.u64 %off, %base, %off;
    shl.b64 %off, %off, 2;
    add.u64 %a1, %rd_o, %off; ld.global.f32 %ov, [%a1];
    add.u64 %a1, %rd_do, %off; ld.global.f32 %dov, [%a1];
    mul.f32 %acc, %ov, %dov;

L_RD_SHFL:
    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 8,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 4,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1,  31, 0xffffffff; add.f32 %acc, %acc, %tmp;

    setp.eq.u32 %p2, %nwarps, 1;
    @%p2 bra L_RD_WR;
    setp.eq.u32 %p3, %lane, 0;
    @!%p3 bra L_RD_BS;
    mul.wide.u32 %off, %warp, 4; add.u64 %a1, %rd_sm, %off; st.shared.f32 [%a1], %acc;
L_RD_BS:
    bar.sync 0;
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_RD_EXIT;
    mov.f32 %acc, 0f00000000;
    mov.u32 %wi, 0;
L_RD_SUM:
    setp.ge.u32 %p4, %wi, %nwarps;
    @%p4 bra L_RD_WR;
    mul.wide.u32 %off, %wi, 4; add.u64 %a1, %rd_sm, %off; ld.shared.f32 %tmp, [%a1];
    add.f32 %acc, %acc, %tmp;
    add.u32 %wi, %wi, 1;
    bra L_RD_SUM;
L_RD_WR:
    setp.eq.u32 %p4, %rtid, 0;
    @!%p4 bra L_RD_EXIT;
    mul.wide.u32 %off, %row, 4;
    add.u64 %a1, %rd_dv, %off;
    st.global.f32 [%a1], %acc;
L_RD_EXIT:
    ret;
}

// 19. Recompute causal attention probabilities P = (kj > qi) ? 0 : exp(scores - lse[row]) in-place
.visible .entry ns_attn_recompute_p_f32(
    .param .u64 p_mat,
    .param .u64 p_lse,
    .param .u32 p_lse_offset,
    .param .u32 p_total,
    .param .u32 p_seq
) {
    .reg .pred %p<3>;
    .reg .u32 %rc, %rn, %rt, %idx, %tot, %seq, %row, %kj, %qi, %lse_off, %lse_idx;
    .reg .u64 %rd_m, %rd_lse, %off, %addr;
    .reg .f32 %s, %lv, %tmp;

    ld.param.u64 %rd_m, [p_mat];
    ld.param.u64 %rd_lse, [p_lse];
    ld.param.u32 %lse_off, [p_lse_offset];
    ld.param.u32 %tot, [p_total];
    ld.param.u32 %seq, [p_seq];

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %idx, %rc, %rn, %rt;
    setp.ge.u32 %p1, %idx, %tot;
    @%p1 bra DONE_RP;

    div.u32 %row, %idx, %seq;
    rem.u32 %kj, %idx, %seq;
    rem.u32 %qi, %row, %seq;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %rd_m, %off;
    setp.gt.u32 %p2, %kj, %qi;
    @%p2 bra L_RP_ZERO;

    ld.global.f32 %s, [%addr];
    add.u32 %lse_idx, %lse_off, %row;
    mul.wide.u32 %off, %lse_idx, 4;
    add.u64 %rd_lse, %rd_lse, %off;
    ld.global.f32 %lv, [%rd_lse];
    sub.f32 %tmp, %s, %lv;
    mul.f32 %tmp, %tmp, 0f3FB8AA3B;
    ex2.approx.f32 %tmp, %tmp;
    st.global.f32 [%addr], %tmp;
    ret;
L_RP_ZERO:
    st.global.f32 [%addr], 0f00000000;
DONE_RP:
    ret;
}

// 20. Attention backward dS = P * (dP - D[row]) * scale in-place on dP
.visible .entry ns_attn_bwd_ds_f32(
    .param .u64 p_dp,
    .param .u64 p_p,
    .param .u64 p_dvec,
    .param .u32 p_total,
    .param .u32 p_seq,
    .param .f32 p_scale
) {
    .reg .pred %p1;
    .reg .u32 %rc, %rn, %rt, %idx, %tot, %seq, %row;
    .reg .u64 %rd_dp, %rd_p, %rd_dv, %off, %a1, %a2;
    .reg .f32 %scale, %dpv, %pv, %dv, %ds;

    ld.param.u64 %rd_dp, [p_dp];
    ld.param.u64 %rd_p, [p_p];
    ld.param.u64 %rd_dv, [p_dvec];
    ld.param.u32 %tot, [p_total];
    ld.param.u32 %seq, [p_seq];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %rc, %ctaid.x;
    mov.u32 %rn, %ntid.x;
    mov.u32 %rt, %tid.x;
    mad.lo.u32 %idx, %rc, %rn, %rt;
    setp.ge.u32 %p1, %idx, %tot;
    @%p1 bra DONE_DS;

    div.u32 %row, %idx, %seq;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %a1, %rd_dp, %off; ld.global.f32 %dpv, [%a1];
    add.u64 %a2, %rd_p, %off; ld.global.f32 %pv, [%a2];
    mul.wide.u32 %off, %row, 4;
    add.u64 %a2, %rd_dv, %off; ld.global.f32 %dv, [%a2];

    sub.f32 %ds, %dpv, %dv;
    mul.f32 %ds, %ds, %pv;
    mul.f32 %ds, %ds, %scale;
    st.global.f32 [%a1], %ds;
DONE_DS:
    ret;
}
"#;
