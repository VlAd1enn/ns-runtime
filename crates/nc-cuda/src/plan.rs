//! Automatic GPU / Hybrid CPU+GPU execution planner with VRAM budget & cost modeling (`Hybrid Compute v2`).

use nc_core::{BackendKind, DType, ModelConfig};

use crate::ptx_kv_v2::kv_token_stride_bytes;

/// Resolved execution placement across CPU and CUDA GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Execute 100% of layers on CPU.
    CpuOnly,
    /// Execute all Transformer layers, embeddings, KV-cache, and LM head on GPU.
    FullGpu,
    /// Offload layers `0..gpu_layers` to GPU and execute remaining layers + LM head on CPU.
    Hybrid {
        gpu_layers: usize,
        cpu_layers: usize,
    },
}

/// Analytical CPU/GPU/PCIe latency & memory cost model for Hybrid Compute v2 (Spec §14).
#[derive(Debug, Clone, Copy, Default)]
pub struct HybridCostEstimate {
    pub gpu_weight_bytes: u64,
    pub cpu_weight_bytes: u64,
    pub gpu_kv_bytes: u64,
    pub cpu_kv_bytes: u64,
    pub est_gpu_decode_ms: f64,
    pub est_cpu_decode_ms: f64,
    pub est_pcie_handoff_ms: f64,
    pub est_total_decode_tok_s: f64,
}

/// Concrete VRAM, KV-dtype-aware, and cost-modeled execution plan (Hybrid Compute v2).
#[derive(Debug, Clone)]
pub struct CudaExecutionPlan {
    pub mode: ExecutionMode,
    pub gpu_layers: usize,
    pub total_layers: usize,
    pub offload_embeddings: bool,
    pub offload_lm_head: bool,
    pub kv_dtype: DType,
    pub estimated_vram_bytes: u64,
    pub estimated_layer_bytes: u64,
    pub estimated_kv_per_layer_bytes: u64,
    pub estimated_lm_head_bytes: u64,
    pub estimated_workspace_bytes: u64,
    pub effective_vram_budget_bytes: u64,
    pub cost_estimate: HybridCostEstimate,
    pub reason: String,
}

fn estimate_hybrid_cost(
    gpu_layers: usize,
    total_layers: usize,
    offload_lm_head: bool,
    weight_per_layer: u64,
    kv_per_layer: u64,
    lm_head_bytes: u64,
    d_model: usize,
) -> HybridCostEstimate {
    let cpu_layers = total_layers.saturating_sub(gpu_layers);
    let gpu_weight_bytes =
        (gpu_layers as u64) * weight_per_layer + if offload_lm_head { lm_head_bytes } else { 0 };
    let cpu_weight_bytes =
        (cpu_layers as u64) * weight_per_layer + if offload_lm_head { 0 } else { lm_head_bytes };
    let gpu_kv_bytes = (gpu_layers as u64) * kv_per_layer;
    let cpu_kv_bytes = (cpu_layers as u64) * kv_per_layer;

    // Conservative hardware throughput model: GPU ~220 GB/s effective, DDR4 CPU ~28 GB/s, PCIe ~12 GB/s + 0.06ms sync
    let est_gpu_decode_ms =
        (gpu_weight_bytes as f64) / (220.0e9) * 1000.0 + if gpu_layers > 0 { 0.35 } else { 0.0 };
    let est_cpu_decode_ms = (cpu_weight_bytes as f64) / (28.0e9) * 1000.0;
    let est_pcie_handoff_ms = if gpu_layers > 0 && cpu_layers > 0 {
        0.06 + ((d_model * 4) as f64) / (12.0e9) * 1000.0
    } else {
        0.0
    };
    let tot_ms = (est_gpu_decode_ms + est_cpu_decode_ms + est_pcie_handoff_ms).max(1e-3);
    HybridCostEstimate {
        gpu_weight_bytes,
        cpu_weight_bytes,
        gpu_kv_bytes,
        cpu_kv_bytes,
        est_gpu_decode_ms,
        est_cpu_decode_ms,
        est_pcie_handoff_ms,
        est_total_decode_tok_s: 1000.0 / tot_ms,
    }
}

impl CudaExecutionPlan {
    /// Backwards-compatible planner assuming `F32` KV-cache.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        requested_backend: BackendKind,
        cfg: &ModelConfig,
        linear_dtype: DType,
        embedding_dtype: DType,
        context_len: usize,
        free_vram_bytes: u64,
        requested_gpu_layers: Option<usize>,
        vram_budget_bytes: Option<u64>,
    ) -> Self {
        Self::plan_v2(
            requested_backend,
            cfg,
            linear_dtype,
            embedding_dtype,
            DType::F32,
            context_len,
            free_vram_bytes,
            requested_gpu_layers,
            vram_budget_bytes,
        )
    }

    /// Hybrid Compute v2 planner accounting for compressed KV-cache dtype (`F32`/`F16`/`BF16`/`Q8`/`Q4`),
    /// separate embedding/LM-head placement, and analytical CPU/GPU/PCIe cost estimation!
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn plan_v2(
        requested_backend: BackendKind,
        cfg: &ModelConfig,
        linear_dtype: DType,
        embedding_dtype: DType,
        kv_dtype: DType,
        context_len: usize,
        free_vram_bytes: u64,
        requested_gpu_layers: Option<usize>,
        vram_budget_bytes: Option<u64>,
    ) -> Self {
        let total_layers = cfg.n_layers;
        let d = cfg.d_model;
        let qd = cfg.q_dim();
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;

        let linear_elems_per_layer = qd * d + 2 * kv * d + d * qd + 2 * ff * d + d * ff;
        let norm_bias_bytes = (2 * d + if cfg.has_qkv_bias { qd + 2 * kv } else { 0 }) * 4;
        // Account for whether GPU has a native GEMV kernel (otherwise uploaded as F16 = 2B/elem)
        let eff_lin_dtype = if crate::CudaBackend::has_native_gemv_kernel(linear_dtype) {
            linear_dtype
        } else {
            DType::F16
        };
        let eff_emb_dtype = if crate::CudaBackend::has_native_gemv_kernel(embedding_dtype) {
            embedding_dtype
        } else {
            DType::F16
        };
        let weight_bytes_per_layer = eff_lin_dtype
            .storage_bytes(linear_elems_per_layer)
            .unwrap_or(linear_elems_per_layer * 4) as u64
            + norm_bias_bytes as u64;

        let kv_tok_bytes = kv_token_stride_bytes(kv_dtype, cfg.n_kv_heads, cfg.head_dim());
        let kv_per_layer_bytes = (2 * context_len * kv_tok_bytes) as u64;
        let per_layer_total = weight_bytes_per_layer.saturating_add(kv_per_layer_bytes);

        let emb_elems = cfg.vocab_size.saturating_mul(d);
        let lm_head_bytes = eff_emb_dtype
            .storage_bytes(emb_elems)
            .unwrap_or(emb_elems * 4) as u64;
        let extra_lm_head = if cfg.tie_embeddings { 0 } else { lm_head_bytes };

        // Workspace: activation buffers + RoPE cache + logits + 64 MiB driver safety headroom
        let workspace_bytes = ((d + qd + 2 * kv + 2 * ff + cfg.vocab_size) * 4
            + context_len * cfg.head_dim() * 4) as u64
            + 64 * 1024 * 1024;

        let safety_reserve = (free_vram_bytes / 10).max(256 * 1024 * 1024);
        let safe_free = free_vram_bytes.saturating_sub(safety_reserve);
        let effective_budget = match vram_budget_bytes {
            Some(b) => b.min(free_vram_bytes.saturating_sub(64 * 1024 * 1024)),
            None => safe_free,
        };

        let total_model_bytes = (total_layers as u64)
            .saturating_mul(per_layer_total)
            .saturating_add(lm_head_bytes)
            .saturating_add(extra_lm_head)
            .saturating_add(workspace_bytes);

        let build = |mode: ExecutionMode,
                     gpu_layers: usize,
                     offload_lm_head: bool,
                     est_vram: u64,
                     reason: String| {
            let cost_estimate = estimate_hybrid_cost(
                gpu_layers,
                total_layers,
                offload_lm_head,
                weight_bytes_per_layer,
                kv_per_layer_bytes,
                lm_head_bytes + extra_lm_head,
                d,
            );
            Self {
                mode,
                gpu_layers,
                total_layers,
                offload_embeddings: offload_lm_head,
                offload_lm_head,
                kv_dtype,
                estimated_vram_bytes: est_vram,
                estimated_layer_bytes: weight_bytes_per_layer,
                estimated_kv_per_layer_bytes: kv_per_layer_bytes,
                estimated_lm_head_bytes: lm_head_bytes,
                estimated_workspace_bytes: workspace_bytes,
                effective_vram_budget_bytes: effective_budget,
                cost_estimate,
                reason,
            }
        };

        if matches!(
            requested_backend,
            BackendKind::CpuScalar | BackendKind::CpuSimd
        ) {
            return build(
                ExecutionMode::CpuOnly,
                0,
                false,
                0,
                "CPU backend explicitly requested".into(),
            );
        }

        let param_count = cfg.param_count().unwrap_or(0);
        if requested_backend == BackendKind::Auto
            && requested_gpu_layers.is_none()
            && param_count < 25_000_000
        {
            return build(
                ExecutionMode::CpuOnly,
                0,
                false,
                0,
                format!(
                    "auto policy kept tiny model ({:.1}M params < 25M threshold) on CPU to avoid GPU launch overhead",
                    param_count as f64 / 1e6
                ),
            );
        }

        if let Some(req_layers) = requested_gpu_layers {
            let gpu_layers = req_layers.min(total_layers);
            if gpu_layers == 0 {
                return build(
                    ExecutionMode::CpuOnly,
                    0,
                    false,
                    0,
                    "--gpu-layers 0 selected CPU-only execution".into(),
                );
            }
            let offload_lm = gpu_layers == total_layers && total_model_bytes <= effective_budget;
            let est = (gpu_layers as u64)
                .saturating_mul(per_layer_total)
                .saturating_add(if offload_lm {
                    lm_head_bytes + extra_lm_head
                } else {
                    0
                })
                .saturating_add(workspace_bytes);
            let mode = if gpu_layers == total_layers && offload_lm {
                ExecutionMode::FullGpu
            } else {
                ExecutionMode::Hybrid {
                    gpu_layers,
                    cpu_layers: total_layers - gpu_layers,
                }
            };
            return build(
                mode,
                gpu_layers,
                offload_lm,
                est,
                format!(
                    "explicit --gpu-layers {gpu_layers}/{total_layers} (kv={kv_dtype}, lm_head_gpu={offload_lm}, est {:.1} MiB / budget {:.1} MiB)",
                    est as f64 / (1024.0 * 1024.0),
                    effective_budget as f64 / (1024.0 * 1024.0),
                ),
            );
        }

        if total_model_bytes <= effective_budget {
            return build(
                ExecutionMode::FullGpu,
                total_layers,
                true,
                total_model_bytes,
                format!(
                    "full model ({:.1} MiB, kv={kv_dtype}) fits within VRAM budget ({:.1} MiB)",
                    total_model_bytes as f64 / (1024.0 * 1024.0),
                    effective_budget as f64 / (1024.0 * 1024.0),
                ),
            );
        }

        let avail_for_layers = effective_budget.saturating_sub(workspace_bytes);
        let max_fit_layers = avail_for_layers
            .checked_div(per_layer_total)
            .map_or(0, |v| v.min(total_layers as u64) as usize);

        if max_fit_layers == 0 {
            return build(
                ExecutionMode::CpuOnly,
                0,
                false,
                0,
                format!(
                    "insufficient VRAM budget ({:.1} MiB) for even 1 layer ({:.1} MiB); falling back to CPU",
                    effective_budget as f64 / (1024.0 * 1024.0),
                    per_layer_total as f64 / (1024.0 * 1024.0),
                ),
            );
        }

        let est = (max_fit_layers as u64)
            .saturating_mul(per_layer_total)
            .saturating_add(workspace_bytes);
        build(
            ExecutionMode::Hybrid {
                gpu_layers: max_fit_layers,
                cpu_layers: total_layers - max_fit_layers,
            },
            max_fit_layers,
            false,
            est,
            format!(
                "hybrid v2 offloaded {max_fit_layers}/{total_layers} layers (kv={kv_dtype}, est {:.1} MiB / budget {:.1} MiB)",
                est as f64 / (1024.0 * 1024.0),
                effective_budget as f64 / (1024.0 * 1024.0),
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_v2_kv_compression_fits_more_7b_layers_in_8gb_vram() {
        let qwen7b = ModelConfig {
            vocab_size: 152064,
            d_model: 3584,
            n_layers: 28,
            n_heads: 28,
            n_kv_heads: 4,
            d_ff: 18944,
            max_seq_len: 32768,
            tie_embeddings: false,
            ..ModelConfig::default()
        };
        let free_vram = 7 * 1024 * 1024 * 1024;
        let p_f32 = CudaExecutionPlan::plan_v2(
            BackendKind::Cuda,
            &qwen7b,
            DType::GgufQ4K,
            DType::GgufQ6K,
            DType::F32,
            4096,
            free_vram,
            None,
            None,
        );
        let p_q4 = CudaExecutionPlan::plan_v2(
            BackendKind::Cuda,
            &qwen7b,
            DType::GgufQ4K,
            DType::GgufQ6K,
            DType::Q4_0,
            4096,
            free_vram,
            None,
            None,
        );
        assert!(p_q4.estimated_kv_per_layer_bytes * 6 < p_f32.estimated_kv_per_layer_bytes);
        assert!(
            p_q4.gpu_layers >= p_f32.gpu_layers,
            "Q4 KV should fit >= layers: q4={} vs f32={}",
            p_q4.gpu_layers,
            p_f32.gpu_layers
        );
        assert!(p_q4.cost_estimate.est_total_decode_tok_s > 0.0);
    }
}
