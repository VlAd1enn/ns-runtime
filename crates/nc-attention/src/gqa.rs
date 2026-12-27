//! Causal Multi-Head / Grouped-Query / Multi-Query Attention kernels for decode and prefill.

use std::sync::Mutex;

use nc_core::{Backend, DeviceError, ModelConfig, ModelError, RuntimeError, TensorError};
use nc_cpu::{CpuBackend, SendMutPtr};
use nc_memory::{BufferLease, BufferPool};

use crate::kv_cache::KvCache;

// A worker only stores scores which can actually participate in attention.
#[inline]
fn active_span(seq_len: usize, window: Option<usize>) -> usize {
    window.map_or(seq_len, |w| seq_len.min(w.max(1)))
}

/// Incremental single-token GQA/MHA/MQA attention at sequence position `pos`.
///
/// Writes concatenated head outputs into `out[..d_model]`, reusing `att_scratch[..pos + 1]`
/// with zero heap allocations!
#[allow(clippy::too_many_arguments)]
pub fn decode_attention_layer(
    backend: &CpuBackend,
    cfg: &ModelConfig,
    kv_cache: &KvCache,
    layer_idx: usize,
    pos: usize,
    q: &[f32],
    att_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), RuntimeError> {
    kv_cache.validate_attention_geometry(cfg, layer_idx)?;
    let hd = cfg.head_dim();
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let kv_groups = cfg.kv_groups();
    let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
    let seq_len = pos.checked_add(1).ok_or(TensorError::SizeOverflow)?;
    let attend_count = active_span(seq_len, cfg.sliding_window);
    let win_start = seq_len - attend_count;
    if pos >= kv_cache.max_seq_len() {
        return Err(ModelError::ContextLengthExceeded {
            pos,
            max_seq_len: kv_cache.max_seq_len(),
        }
        .into());
    }
    if q.len() < q_dim || out.len() < q_dim || att_scratch.len() < attend_count {
        return Err(TensorError::ShapeMismatch {
            expected: format!("q[{q_dim}], out[{q_dim}], att_scratch[{attend_count}]"),
            actual: format!(
                "q[{}], out[{}], att_scratch[{}]",
                q.len(),
                out.len(),
                att_scratch.len()
            ),
        }
        .into());
    }

    out[..q_dim].fill(0.0);

    if let Some((k_cache, v_cache)) = kv_cache.layer_f32(layer_idx) {
        for h in 0..cfg.n_heads {
            let q_head = &q[h * hd..(h + 1) * hd];
            let kv_h = h / kv_groups;
            let kv_head_off = kv_h * hd;

            let scores = &mut att_scratch[..attend_count];
            for (idx, slot) in scores.iter_mut().enumerate() {
                let t = win_start + idx;
                let k_start = t * kv_dim + kv_head_off;
                let k_head = &k_cache[k_start..k_start + hd];
                *slot = backend.dot_f32(q_head, k_head) * inv_sqrt_hd;
            }
            backend.softmax_inplace(scores)?;

            let out_head = &mut out[h * hd..(h + 1) * hd];
            for (idx, &prob) in scores.iter().enumerate() {
                let t = win_start + idx;
                let v_start = t * kv_dim + kv_head_off;
                let v_head = &v_cache[v_start..v_start + hd];
                backend.axpy_f32(out_head, prob, v_head);
            }
        }
    } else {
        // F16 KV-cache path (small stack buffer for head_dim <= 256, fallback vec if larger)
        let mut head_buf = [0.0f32; 256];
        let mut head_vec = if hd > 256 {
            vec![0.0f32; hd]
        } else {
            Vec::new()
        };
        let tmp: &mut [f32] = if hd <= 256 {
            &mut head_buf[..hd]
        } else {
            &mut head_vec[..hd]
        };
        for h in 0..cfg.n_heads {
            let q_head = &q[h * hd..(h + 1) * hd];
            let kv_h = h / kv_groups;
            let kv_head_off = kv_h * hd;

            let scores = &mut att_scratch[..attend_count];
            for (idx, slot) in scores.iter_mut().enumerate() {
                let t = win_start + idx;
                kv_cache.read_k_head(layer_idx, t, kv_head_off, tmp);
                *slot = backend.dot_f32(q_head, tmp) * inv_sqrt_hd;
            }
            backend.softmax_inplace(scores)?;

            let out_head = &mut out[h * hd..(h + 1) * hd];
            for (idx, &prob) in scores.iter().enumerate() {
                let t = win_start + idx;
                kv_cache.read_v_head(layer_idx, t, kv_head_off, tmp);
                backend.axpy_f32(out_head, prob, tmp);
            }
        }
    }

    Ok(())
}

/// Worker-local storage. For model-backed prefill, a bounded shared pool holds
/// the allocation between layer/chunk calls. The lease returns it even if
/// computing that worker's attention fails. No new raw casts are required.
enum WorkerScratch<'a> {
    Plain(Vec<f32>),
    Pooled(BufferLease<'a>),
}

impl<'a> WorkerScratch<'a> {
    fn new(pool: Option<&'a BufferPool>, elems: usize) -> Result<Self, RuntimeError> {
        let bytes = elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(TensorError::SizeOverflow)?;
        match pool {
            Some(pool) => Ok(Self::Pooled(pool.acquire_lease(bytes)?)),
            None => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(elems)
                    .map_err(|_| DeviceError::OutOfMemory {
                        requested_bytes: bytes,
                    })?;
                values.resize(elems, 0.0);
                Ok(Self::Plain(values))
            }
        }
    }

    fn values(&mut self, elems: usize) -> Result<&mut [f32], RuntimeError> {
        let slice = match self {
            Self::Plain(values) => values.as_mut_slice(),
            Self::Pooled(buffer) => buffer.as_f32_slice_mut()?,
        };
        // A best-fit reused buffer can exceed this call's request.
        debug_assert!(slice.len() >= elems);
        Ok(&mut slice[..elems])
    }
}

/// Batched causal GQA/MHA/MQA prefill attention for `batch_len` tokens spanning
/// `start_pos .. start_pos + batch_len`, parallelized across attention heads!
///
/// - `q_batch`: `[batch_len, d_model]` (post-RoPE)
/// - `kv_cache`: already populated up through `start_pos + batch_len - 1`
/// - `out_batch`: `[batch_len, d_model]`
#[allow(clippy::too_many_arguments)]
pub fn prefill_attention_layer(
    backend: &CpuBackend,
    cfg: &ModelConfig,
    kv_cache: &KvCache,
    layer_idx: usize,
    start_pos: usize,
    batch_len: usize,
    q_batch: &[f32],
    out_batch: &mut [f32],
) -> Result<(), RuntimeError> {
    prefill_attention_layer_impl(
        backend, cfg, kv_cache, layer_idx, start_pos, batch_len, q_batch, out_batch, None,
    )
}

/// Model-backed prefill with a caller-owned bounded reusable workspace pool.
/// This preserves the original public unpooled entry point.
#[allow(clippy::too_many_arguments)]
pub fn prefill_attention_layer_with_pool(
    backend: &CpuBackend,
    cfg: &ModelConfig,
    kv_cache: &KvCache,
    layer_idx: usize,
    start_pos: usize,
    batch_len: usize,
    q_batch: &[f32],
    out_batch: &mut [f32],
    pool: &BufferPool,
) -> Result<(), RuntimeError> {
    prefill_attention_layer_impl(
        backend,
        cfg,
        kv_cache,
        layer_idx,
        start_pos,
        batch_len,
        q_batch,
        out_batch,
        Some(pool),
    )
}

#[allow(clippy::too_many_arguments)]
fn prefill_attention_layer_impl(
    backend: &CpuBackend,
    cfg: &ModelConfig,
    kv_cache: &KvCache,
    layer_idx: usize,
    start_pos: usize,
    batch_len: usize,
    q_batch: &[f32],
    out_batch: &mut [f32],
    pool: Option<&BufferPool>,
) -> Result<(), RuntimeError> {
    kv_cache.validate_attention_geometry(cfg, layer_idx)?;
    let d = cfg.q_dim();
    let hd = cfg.head_dim();
    let kv_dim = cfg.kv_dim();
    let kv_groups = cfg.kv_groups();
    let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
    let total_seq = start_pos
        .checked_add(batch_len)
        .ok_or(TensorError::SizeOverflow)?;
    let sliding_window = cfg.sliding_window;
    if total_seq > kv_cache.max_seq_len() {
        return Err(ModelError::ContextLengthExceeded {
            pos: total_seq.saturating_sub(1),
            max_seq_len: kv_cache.max_seq_len(),
        }
        .into());
    }
    let out_len = batch_len.checked_mul(d).ok_or(TensorError::SizeOverflow)?;
    if q_batch.len() < out_len || out_batch.len() < out_len {
        return Err(TensorError::ShapeMismatch {
            expected: format!("q_batch[{out_len}], out_batch[{out_len}]"),
            actual: format!("q_batch[{}], out_batch[{}]", q_batch.len(), out_batch.len()),
        }
        .into());
    }

    if batch_len == 0 {
        return Ok(());
    }
    out_batch[..out_len].fill(0.0);

    let scratch_len = active_span(total_seq, sliding_window);
    let f32_layer = kv_cache.layer_f32(layer_idx);

    let out_ptr = SendMutPtr::new(out_batch.as_mut_ptr());
    let head_elems = if f32_layer.is_none() { hd } else { 0 };
    let scratch_elems = scratch_len
        .checked_add(head_elems)
        .ok_or(TensorError::SizeOverflow)?;
    let first_error: Mutex<Option<RuntimeError>> = Mutex::new(None);

    // Parallelize across attention heads (each head writes strictly disjoint `[h*hd..(h+1)*hd]` in each row!).
    // No overlapping whole-matrix `&mut [f32]` is ever constructed across worker threads.
    backend.pool().parallel_for(cfg.n_heads, 1, |h0, h1| {
        let result = (|| -> Result<(), RuntimeError> {
            let mut workspace = WorkerScratch::new(pool, scratch_elems)?;
            let (scores, tmp_head) = workspace.values(scratch_elems)?.split_at_mut(scratch_len);
            for h in h0..h1 {
                let kv_h = h / kv_groups;
                let kv_head_off = kv_h * hd;

                for ti in 0..batch_len {
                    let pos = start_pos + ti;
                    let seq_len = pos + 1;
                    let attend_len = active_span(seq_len, sliding_window);
                    let win_start = seq_len - attend_len;
                    let q_head = &q_batch[ti * d + h * hd..ti * d + (h + 1) * hd];
                    let s_slice = &mut scores[..attend_len];

                    // SAFETY: Only this worker owns head `h in h0..h1`; for every `(ti, h)`,
                    // `[ti * d + h * hd .. ti * d + (h + 1) * hd]` is disjoint across all workers
                    // and strictly within `out_batch[..out_len]`.
                    let out_head =
                        unsafe { std::slice::from_raw_parts_mut(out_ptr.add(ti * d + h * hd), hd) };

                    if let Some((k_cache, v_cache)) = f32_layer {
                        for (idx, slot) in s_slice.iter_mut().enumerate() {
                            let t = win_start + idx;
                            let k_start = t * kv_dim + kv_head_off;
                            *slot = backend.dot_f32(q_head, &k_cache[k_start..k_start + hd])
                                * inv_sqrt_hd;
                        }
                        backend.softmax_inplace(s_slice)?;

                        for (idx, &prob) in s_slice.iter().enumerate() {
                            let t = win_start + idx;
                            let v_start = t * kv_dim + kv_head_off;
                            backend.axpy_f32(out_head, prob, &v_cache[v_start..v_start + hd]);
                        }
                    } else {
                        for (idx, slot) in s_slice.iter_mut().enumerate() {
                            let t = win_start + idx;
                            kv_cache.read_k_head(layer_idx, t, kv_head_off, tmp_head);
                            *slot = backend.dot_f32(q_head, tmp_head) * inv_sqrt_hd;
                        }
                        backend.softmax_inplace(s_slice)?;

                        for (idx, &prob) in s_slice.iter().enumerate() {
                            let t = win_start + idx;
                            kv_cache.read_v_head(layer_idx, t, kv_head_off, tmp_head);
                            backend.axpy_f32(out_head, prob, tmp_head);
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            let mut first = first_error.lock().unwrap_or_else(|e| e.into_inner());
            if first.is_none() {
                *first = Some(error);
            }
        }
    });

    match first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        Some(error) => {
            // A lease quota or other worker failure may occur after a
            // disjoint head completed. Never expose a partial successful
            // attention output; callers must handle the typed error.
            out_batch[..out_len].fill(0.0);
            Err(error)
        }
        None => Ok(()),
    }
}
