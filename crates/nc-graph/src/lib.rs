//! Static Compute Graph IR, Graph Optimization Passes, and Training Memory Planner (`nc-graph`).
//!
//! Provides:
//! - [`ComputeGraph`], [`GraphNode`], [`GraphOp`]: static SSA DAG for Transformer forward/backward
//! - Dead-code elimination (`eliminate_dead_nodes`) & constant-shape folding metadata
//! - Static liveness & buffer-reuse [`BufferPlan`] (interval coloring)
//! - [`TrainingMemoryEstimate`] & [`estimate_transformer_training_vram`]: exact RTX 3070M 8 GB VRAM
//!   budgeting before allocating GPU buffers (weights, grads, AdamW moments, activations,
//!   gradient checkpointing, chunked linear CE workspace, and Windows WDDM OS reserve)!

use nc_amp::Precision;
use nc_core::ModelConfig;

/// Static graph node identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GraphNodeId(pub usize);

/// Static operator kinds represented in [`ComputeGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphOp {
    Input { name: String },
    Parameter { name: String },
    Constant { name: String },
    Embedding,
    RmsNorm,
    Linear { out_features: usize },
    RoPE,
    FlashCausalGqaAttention,
    SwiGlu,
    ResidualAdd,
    ChunkedLinearCrossEntropy { chunk_size: usize },
    CrossEntropy,
}

/// Single SSA node in a static compute graph.
#[derive(Debug, Clone)]
pub struct GraphNode {
    pub id: GraphNodeId,
    pub op: GraphOp,
    pub inputs: Vec<GraphNodeId>,
    pub output_shape: Vec<usize>,
    pub elem_bytes: usize,
    pub persistent: bool,
}

impl GraphNode {
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.output_shape
            .iter()
            .product::<usize>()
            .saturating_mul(self.elem_bytes)
    }
}

/// Static SSA DAG for planning memory reuse and operator fusion.
#[derive(Debug, Default, Clone)]
pub struct ComputeGraph {
    pub nodes: Vec<GraphNode>,
    pub outputs: Vec<GraphNodeId>,
}

/// Buffer reuse assignment produced by [`ComputeGraph::plan_buffers`].
#[derive(Debug, Clone)]
pub struct BufferPlan {
    /// `(node_id, slot_id, byte_size)` for every non-persistent activation tensor.
    pub assignments: Vec<(GraphNodeId, usize, usize)>,
    /// Size of each reusable scratch buffer slot in bytes (aligned to 256 bytes).
    pub slot_sizes: Vec<usize>,
    /// Naive total bytes if every intermediate activation were allocated independently.
    pub naive_bytes: usize,
    /// Planned peak bytes with buffer reuse.
    pub planned_bytes: usize,
}

impl ComputeGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(
        &mut self,
        op: GraphOp,
        inputs: Vec<GraphNodeId>,
        output_shape: Vec<usize>,
        elem_bytes: usize,
        persistent: bool,
    ) -> GraphNodeId {
        let id = GraphNodeId(self.nodes.len());
        self.nodes.push(GraphNode {
            id,
            op,
            inputs,
            output_shape,
            elem_bytes,
            persistent,
        });
        id
    }

    pub fn mark_output(&mut self, id: GraphNodeId) {
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
    }

    /// Eliminates nodes unreachable from `self.outputs` (dead-operation elimination).
    /// Returns the number of dead nodes removed.
    pub fn eliminate_dead_nodes(&mut self) -> usize {
        let n = self.nodes.len();
        let mut live = vec![false; n];
        let mut stack = self.outputs.clone();
        while let Some(id) = stack.pop() {
            if id.0 < n && !live[id.0] {
                live[id.0] = true;
                for &inp in &self.nodes[id.0].inputs {
                    stack.push(inp);
                }
            }
        }
        let mut remap = vec![None; n];
        let mut new_nodes = Vec::new();
        for (old_idx, node) in self.nodes.iter().enumerate() {
            if live[old_idx] {
                let new_id = GraphNodeId(new_nodes.len());
                remap[old_idx] = Some(new_id);
                let mut cloned = node.clone();
                cloned.id = new_id;
                new_nodes.push(cloned);
            }
        }
        for node in &mut new_nodes {
            for inp in &mut node.inputs {
                *inp = remap[inp.0].expect("live node input must be live");
            }
        }
        let new_outputs = self.outputs.iter().filter_map(|id| remap[id.0]).collect();
        let removed = n - new_nodes.len();
        self.nodes = new_nodes;
        self.outputs = new_outputs;
        removed
    }

    /// Computes activation liveness intervals `[def, last_use]` and assigns reusable 256B-aligned buffer slots.
    #[must_use]
    pub fn plan_buffers(&self) -> BufferPlan {
        let n = self.nodes.len();
        let mut last_use = vec![0usize; n];
        for (i, node) in self.nodes.iter().enumerate() {
            last_use[i] = i;
            for &inp in &node.inputs {
                if inp.0 < n && i > last_use[inp.0] {
                    last_use[inp.0] = i;
                }
            }
        }
        for &out_id in &self.outputs {
            if out_id.0 < n {
                last_use[out_id.0] = n;
            }
        }

        // Greedy first-fit interval coloring
        let mut slot_free_at: Vec<usize> = Vec::new();
        let mut slot_sizes: Vec<usize> = Vec::new();
        let mut assignments = Vec::new();
        let mut naive_bytes = 0usize;

        for (i, node) in self.nodes.iter().enumerate() {
            if node.persistent {
                continue;
            }
            let sz = align256(node.byte_size());
            naive_bytes += sz;
            let chosen = slot_free_at
                .iter()
                .enumerate()
                .filter(|&(_, &free_at)| free_at < i)
                .min_by_key(|&(slot_idx, _)| slot_sizes[slot_idx].abs_diff(sz))
                .map(|(slot_idx, _)| slot_idx);

            let slot = if let Some(s) = chosen {
                slot_free_at[s] = last_use[i];
                if sz > slot_sizes[s] {
                    slot_sizes[s] = sz;
                }
                s
            } else {
                let s = slot_sizes.len();
                slot_free_at.push(last_use[i]);
                slot_sizes.push(sz);
                s
            };
            assignments.push((node.id, slot, sz));
        }

        let planned_bytes = slot_sizes.iter().sum();
        BufferPlan {
            assignments,
            slot_sizes,
            naive_bytes,
            planned_bytes,
        }
    }

    /// Constructs a canonical static forward DAG for a decoder-only Transformer (`ModelConfig`).
    #[must_use]
    pub fn build_transformer_forward(
        cfg: &ModelConfig,
        bsz: usize,
        seq_len: usize,
        chunk_ce: Option<usize>,
    ) -> Self {
        let mut g = Self::new();
        let d = cfg.d_model;
        let qd = cfg.n_heads * cfg.head_dim();
        let kvd = cfg.n_kv_heads * cfg.head_dim();
        let ff = cfg.d_ff;

        let ids = g.add_node(
            GraphOp::Input {
                name: "input_ids".into(),
            },
            vec![],
            vec![bsz, seq_len],
            4,
            true,
        );
        let emb_w = g.add_node(
            GraphOp::Parameter {
                name: "tok_emb.weight".into(),
            },
            vec![],
            vec![cfg.vocab_size, d],
            4,
            true,
        );
        let mut h = g.add_node(
            GraphOp::Embedding,
            vec![ids, emb_w],
            vec![bsz, seq_len, d],
            4,
            false,
        );

        for _ in 0..cfg.n_layers {
            let xn = g.add_node(GraphOp::RmsNorm, vec![h], vec![bsz, seq_len, d], 4, false);
            let q = g.add_node(
                GraphOp::Linear { out_features: qd },
                vec![xn],
                vec![bsz, seq_len, qd],
                4,
                false,
            );
            let k = g.add_node(
                GraphOp::Linear { out_features: kvd },
                vec![xn],
                vec![bsz, seq_len, kvd],
                4,
                false,
            );
            let v = g.add_node(
                GraphOp::Linear { out_features: kvd },
                vec![xn],
                vec![bsz, seq_len, kvd],
                4,
                false,
            );
            let qr = g.add_node(GraphOp::RoPE, vec![q], vec![bsz, seq_len, qd], 4, false);
            let kr = g.add_node(GraphOp::RoPE, vec![k], vec![bsz, seq_len, kvd], 4, false);
            let att = g.add_node(
                GraphOp::FlashCausalGqaAttention,
                vec![qr, kr, v],
                vec![bsz, seq_len, qd],
                4,
                false,
            );
            let o = g.add_node(
                GraphOp::Linear { out_features: d },
                vec![att],
                vec![bsz, seq_len, d],
                4,
                false,
            );
            let h1 = g.add_node(
                GraphOp::ResidualAdd,
                vec![h, o],
                vec![bsz, seq_len, d],
                4,
                false,
            );

            let fn_in = g.add_node(GraphOp::RmsNorm, vec![h1], vec![bsz, seq_len, d], 4, false);
            let gate = g.add_node(
                GraphOp::Linear { out_features: ff },
                vec![fn_in],
                vec![bsz, seq_len, ff],
                4,
                false,
            );
            let up = g.add_node(
                GraphOp::Linear { out_features: ff },
                vec![fn_in],
                vec![bsz, seq_len, ff],
                4,
                false,
            );
            let sw = g.add_node(
                GraphOp::SwiGlu,
                vec![gate, up],
                vec![bsz, seq_len, ff],
                4,
                false,
            );
            let down = g.add_node(
                GraphOp::Linear { out_features: d },
                vec![sw],
                vec![bsz, seq_len, d],
                4,
                false,
            );
            h = g.add_node(
                GraphOp::ResidualAdd,
                vec![h1, down],
                vec![bsz, seq_len, d],
                4,
                false,
            );
        }

        let fn_out = g.add_node(GraphOp::RmsNorm, vec![h], vec![bsz, seq_len, d], 4, false);
        let loss = if let Some(cs) = chunk_ce {
            g.add_node(
                GraphOp::ChunkedLinearCrossEntropy { chunk_size: cs },
                vec![fn_out, emb_w],
                vec![1],
                4,
                false,
            )
        } else {
            let logits = g.add_node(
                GraphOp::Linear {
                    out_features: cfg.vocab_size,
                },
                vec![fn_out, emb_w],
                vec![bsz, seq_len, cfg.vocab_size],
                4,
                false,
            );
            g.add_node(GraphOp::CrossEntropy, vec![logits], vec![1], 4, false)
        };
        g.mark_output(loss);
        g
    }
}

/// Gradient checkpointing strategy (Spec §16).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GradientCheckpointing {
    /// Save full per-layer activations for fastest backward.
    #[default]
    Disabled,
    /// Save only layer input `x_in[l]` and recompute each TransformerBlock during backward!
    EveryBlock,
    /// Save activations every `n` blocks (checkpoint boundaries at multiples of `n`).
    EveryNBlocks(usize),
}

/// Detailed VRAM / RAM budget estimation for training a Transformer on a given hardware budget.
#[derive(Debug, Clone)]
pub struct TrainingMemoryEstimate {
    pub unique_params: usize,
    pub master_weights_bytes: u64,
    pub half_weights_bytes: u64,
    pub gradients_bytes: u64,
    pub optimizer_states_bytes: u64,
    pub activations_bytes: u64,
    pub workspace_and_ce_bytes: u64,
    pub driver_os_reserve_bytes: u64,
    pub total_estimated_bytes: u64,
    pub vram_budget_bytes: u64,
    pub fits_budget: bool,
    pub recommendation: String,
}

// Mirrors CUDA TrainScratch's residual stream, LayerActSlot pool and final norm.
// Scratch, allocator overhead, device context and attention workspaces are separate.
fn saved_activation_bytes(
    cfg: &ModelConfig,
    tokens: u64,
    checkpointing: GradientCheckpointing,
    act_bytes: u64,
) -> u64 {
    let d = cfg.d_model as u64;
    let h = cfg.n_heads as u64;
    let qd = h * cfg.head_dim() as u64;
    let kvd = cfg.n_kv_heads as u64 * cfg.head_dim() as u64;
    let ff = cfg.d_ff as u64;
    let layers = cfg.n_layers;
    let saved_slots = match checkpointing {
        GradientCheckpointing::Disabled => layers,
        GradientCheckpointing::EveryBlock => 0,
        // CUDA retains blocks numbered 0, N, 2N, ... and recomputes the rest.
        GradientCheckpointing::EveryNBlocks(n) => layers.div_ceil(n.max(1)),
    };
    let slots = saved_slots as u64 + u64::from(saved_slots < layers);
    // x_norm, q, k, v, attn_out, ffn_norm, gate, up, swiglu_out;
    // h1, rstd1, rstd2 and attention lse always remain in FP32.
    let slot = (2 * d + 2 * qd + 2 * kvd + 3 * ff) * act_bytes + (d + h + 2) * 4;
    let residuals = (layers as u64 + 1) * d * 4;
    let final_norm = d * act_bytes + 4;
    tokens * (residuals + slots * slot + final_norm)
}

/// Pre-flight training VRAM estimator (targets RTX 3070M 8 GB by default with realistic WDDM reserve).
#[must_use]
pub fn estimate_transformer_training_vram(
    cfg: &ModelConfig,
    precision: Precision,
    micro_batch_size: usize,
    seq_len: usize,
    grad_ckpt: GradientCheckpointing,
    ce_chunk_size: usize,
    vram_budget_bytes: u64,
) -> TrainingMemoryEstimate {
    let d = cfg.d_model;
    let qd = cfg.n_heads * cfg.head_dim();
    let kvd = cfg.n_kv_heads * cfg.head_dim();
    let ff = cfg.d_ff;

    let embed_p = cfg.vocab_size * d;
    let layer_p = d + qd * d + 2 * kvd * d + d * qd + d + 3 * ff * d;
    let lm_p = if cfg.tie_embeddings {
        0
    } else {
        cfg.vocab_size * d
    };
    let unique_params = embed_p + cfg.n_layers * layer_p + d + lm_p;

    let p = unique_params as u64;
    let master_weights_bytes = p * 4;
    let half_weights_bytes = match precision {
        Precision::Fp32 => 0,
        Precision::Fp16 | Precision::Bf16 => p * 2,
    };
    let gradients_bytes = p * 4;
    let optimizer_states_bytes = p * 8; // AdamW m (FP32) + v (FP32)

    let tokens = (micro_batch_size * seq_len) as u64;
    let activations_bytes = saved_activation_bytes(cfg, tokens, grad_ckpt, 4);

    // Reusable scratch + chunked linear CE logits buffer [ce_chunk_size, vocab_size] * 4B
    let chunk_ce_bytes =
        (ce_chunk_size.min(micro_batch_size * seq_len) as u64) * (cfg.vocab_size as u64) * 4;
    let scratch_gemm = tokens * ((2 * d + 2 * qd + 2 * kvd + 3 * ff) as u64) * 4;
    let cublas_ws = 32 * 1024 * 1024u64;
    let workspace_and_ce_bytes = chunk_ce_bytes + scratch_gemm + cublas_ws;

    let driver_os_reserve_bytes = 512 * 1024 * 1024u64; // 512 MiB realistic CUDA context + WDDM overhead
    let total_estimated_bytes = master_weights_bytes
        + half_weights_bytes
        + gradients_bytes
        + optimizer_states_bytes
        + activations_bytes
        + workspace_and_ce_bytes
        + driver_os_reserve_bytes;

    let fits_budget = total_estimated_bytes <= vram_budget_bytes;
    let recommendation = if fits_budget {
        format!(
            "FITS ({:.2} GiB / {:.2} GiB budget)",
            total_estimated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        )
    } else if matches!(grad_ckpt, GradientCheckpointing::Disabled) {
        "EXCEEDS BUDGET — enable GradientCheckpointing::EveryBlock or reduce micro_batch_size"
            .into()
    } else {
        "EXCEEDS BUDGET — reduce micro_batch_size or seq_len (increase grad_accum to preserve global batch)".into()
    };

    TrainingMemoryEstimate {
        unique_params,
        master_weights_bytes,
        half_weights_bytes,
        gradients_bytes,
        optimizer_states_bytes,
        activations_bytes,
        workspace_and_ce_bytes,
        driver_os_reserve_bytes,
        total_estimated_bytes,
        vram_budget_bytes,
        fits_budget,
        recommendation,
    }
}

/// Phase IV (`v0.17.0`) accurate VRAM estimator incorporating Native BF16/FP16 activations,
/// O(S) SRAM-Tiled Attention, and optional block-wise 8-bit `AdamW8` (-74% optimizer VRAM).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn estimate_transformer_training_vram_v3(
    cfg: &ModelConfig,
    precision: Precision,
    micro_batch_size: usize,
    seq_len: usize,
    grad_ckpt: GradientCheckpointing,
    ce_chunk_size: usize,
    optimizer_8bit: bool,
    vram_budget_bytes: u64,
) -> TrainingMemoryEstimate {
    let mut est = estimate_transformer_training_vram(
        cfg,
        precision,
        micro_batch_size,
        seq_len,
        grad_ckpt,
        ce_chunk_size,
        vram_budget_bytes,
    );
    let native_half = precision != Precision::Fp32;
    let p = est.unique_params as u64;
    let d = cfg.d_model as u64;
    let qd = (cfg.n_heads * cfg.head_dim()) as u64;
    let kvd = (cfg.n_kv_heads * cfg.head_dim()) as u64;
    let ff = cfg.d_ff as u64;
    let tokens = (micro_batch_size.max(1) * seq_len.max(1)) as u64;

    if optimizer_8bit {
        est.optimizer_states_bytes =
            p * 2 + p.div_ceil(256) * 8 + (cfg.n_layers as u64 * 2 + 1) * d * 6;
    }
    if native_half {
        est.activations_bytes = saved_activation_bytes(cfg, tokens, grad_ckpt, 2);
        let chunk_ce = (ce_chunk_size.min(tokens as usize) as u64) * (cfg.vocab_size as u64) * 6;
        let scratch =
            tokens * (d * 4 + (2 * d + 2 * qd + 2 * kvd + 3 * ff) * 2 + (qd + 2 * kvd) * 4);
        est.workspace_and_ce_bytes = chunk_ce + scratch + 32 * 1024 * 1024;
    }
    est.total_estimated_bytes = est.master_weights_bytes
        + est.half_weights_bytes
        + est.gradients_bytes
        + est.optimizer_states_bytes
        + est.activations_bytes
        + est.workspace_and_ce_bytes
        + est.driver_os_reserve_bytes;
    est.fits_budget = est.total_estimated_bytes <= vram_budget_bytes;
    est.recommendation = if est.fits_budget {
        format!(
            "FITS ({:.2} GiB / {:.2} GiB budget, opt={})",
            est.total_estimated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if optimizer_8bit { "adamw8" } else { "adamw" }
        )
    } else {
        "EXCEEDS BUDGET — enable --grad-ckpt, --optimizer adamw8, or --auto-memory-plan".into()
    };
    est
}

const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_dce_and_buffer_reuse_reduces_peak_memory_significantly() {
        let cfg = ModelConfig::default(); // RustAI-100M
        let mut g = ComputeGraph::build_transformer_forward(&cfg, 4, 512, Some(256));
        // Add an unused dead node and verify DCE removes it
        let _dead = g.add_node(
            GraphOp::RmsNorm,
            vec![GraphNodeId(0)],
            vec![4, 512, 768],
            4,
            false,
        );
        assert_eq!(g.eliminate_dead_nodes(), 1);

        let plan = g.plan_buffers();
        assert!(
            plan.planned_bytes < plan.naive_bytes / 4,
            "buffer reuse should save >75% activation memory (planned={} naive={})",
            plan.planned_bytes,
            plan.naive_bytes
        );
    }

    #[test]
    fn rtx_3070m_8gb_memory_planner_verifies_rustai_100m_fits_with_grad_ckpt() {
        let cfg = ModelConfig::default(); // RustAI-100M
        let budget_8gb = 8u64 * 1024 * 1024 * 1024;
        let est_ckpt = estimate_transformer_training_vram(
            &cfg,
            Precision::Bf16,
            4,
            1024,
            GradientCheckpointing::EveryBlock,
            256,
            budget_8gb,
        );
        assert_eq!(est_ckpt.unique_params, 99_902_208);
        assert!(
            est_ckpt.fits_budget,
            "RustAI-100M BF16 + GradCkpt + ChunkedCE must fit 8GB RTX 3070M: {:.2} GiB",
            est_ckpt.total_estimated_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        // Should be well under 3.5 GiB!
        assert!(est_ckpt.total_estimated_bytes < 4 * 1024 * 1024 * 1024);
    }
}
