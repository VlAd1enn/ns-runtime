//! Core reverse-mode autodiff data structures: [`TensorId`], [`NodeId`], [`Graph`] / [`Tape`],
//! [`GradTensor`], [`GradientStore`], [`SavedTensor`], [`BackwardContext`], [`Parameter`],
//! [`ParameterStore`], and [`NoGradGuard`].

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ns_core::RopeStyle;

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

/// Unique identifier for a tensor value or trainable parameter in a computational graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorId(pub u64);

impl TensorId {
    #[must_use]
    pub fn fresh() -> Self {
        Self(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Index of an operation node inside a [`Tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

/// Typed error for autograd recording, shape checks, and backward execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutogradError {
    ShapeMismatch(String),
    InvalidArgument(String),
    InPlaceMutationDetected {
        tensor_id: TensorId,
        saved_version: u64,
        current_version: u64,
    },
    GraphDetached(String),
}

impl fmt::Display for AutogradError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch(m) => write!(f, "autograd shape mismatch: {m}"),
            Self::InvalidArgument(m) => write!(f, "autograd invalid argument: {m}"),
            Self::InPlaceMutationDetected {
                tensor_id,
                saved_version,
                current_version,
            } => write!(
                f,
                "in-place mutation detected on tensor {:?} needed for backward (saved v{saved_version}, now v{current_version})",
                tensor_id
            ),
            Self::GraphDetached(m) => write!(f, "autograd graph error: {m}"),
        }
    }
}

impl std::error::Error for AutogradError {}

/// Storage backing a [`GradTensor`] with an explicit version counter for in-place mutation detection.
#[derive(Debug)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    pub version: u64,
}

impl TensorData {
    #[must_use]
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self {
            shape,
            data,
            version: 0,
        }
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Snapshot reference to a tensor saved for backward, storing its expected version counter.
#[derive(Debug, Clone)]
pub struct SavedTensor {
    pub id: TensorId,
    pub shape: Vec<usize>,
    pub expected_version: u64,
    pub storage: Arc<RwLock<TensorData>>,
}

impl SavedTensor {
    #[must_use]
    pub fn capture(t: &GradTensor) -> Self {
        let guard = t.storage.read().unwrap_or_else(|e| e.into_inner());
        Self {
            id: t.id,
            shape: guard.shape.clone(),
            expected_version: guard.version,
            storage: Arc::clone(&t.storage),
        }
    }

    fn check_version(&self, current_version: u64) -> Result<(), AutogradError> {
        if current_version != self.expected_version {
            return Err(AutogradError::InPlaceMutationDetected {
                tensor_id: self.id,
                saved_version: self.expected_version,
                current_version,
            });
        }
        Ok(())
    }

    pub(crate) fn verify_version(&self) -> Result<(), AutogradError> {
        let guard = self.storage.read().unwrap_or_else(|e| e.into_inner());
        self.check_version(guard.version)
    }

    /// Reads the saved tensor's data after verifying it was NOT mutated in-place since forward!
    pub fn read_verified(&self) -> Result<Vec<f32>, AutogradError> {
        let guard = self.storage.read().unwrap_or_else(|e| e.into_inner());
        self.check_version(guard.version)?;
        Ok(guard.data.clone())
    }
}

/// Recorded differentiable operation in the reverse-mode tape.
#[derive(Debug, Clone)]
pub enum Operation {
    Add {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    },
    Sub {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    },
    Mul {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    },
    Div {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    },
    Neg,
    Scale(f32),
    AddScalar(f32),
    Exp,
    Log,
    PowScalar(f32),
    Sqrt,
    Rsqrt,
    SumAll {
        in_shape: Vec<usize>,
    },
    SumDim {
        in_shape: Vec<usize>,
        dim: usize,
        keepdim: bool,
    },
    MeanAll {
        in_shape: Vec<usize>,
    },
    MeanDim {
        in_shape: Vec<usize>,
        dim: usize,
        keepdim: bool,
    },
    VarDim {
        in_shape: Vec<usize>,
        dim: usize,
        unbiased: bool,
        keepdim: bool,
    },
    MaxDim {
        in_shape: Vec<usize>,
        dim: usize,
        argmax: Vec<usize>,
        keepdim: bool,
    },
    Reshape {
        in_shape: Vec<usize>,
    },
    Transpose {
        in_shape: Vec<usize>,
        dim0: usize,
        dim1: usize,
    },
    Permute {
        in_shape: Vec<usize>,
        axes: Vec<usize>,
    },
    Slice {
        in_shape: Vec<usize>,
        dim: usize,
        start: usize,
        end: usize,
    },
    Concat {
        in_shapes: Vec<Vec<usize>>,
        dim: usize,
    },
    Broadcast {
        in_shape: Vec<usize>,
    },
    Dot,
    MatMul {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    },
    Linear {
        x_shape: Vec<usize>,
        w_shape: Vec<usize>,
        has_bias: bool,
    },
    Embedding {
        vocab_size: usize,
        d_model: usize,
        indices: Vec<usize>,
    },
    Gather {
        in_shape: Vec<usize>,
        dim: usize,
        indices: Vec<usize>,
        out_shape: Vec<usize>,
    },
    ScatterAdd {
        dim: usize,
        indices: Vec<usize>,
        src_shape: Vec<usize>,
    },
    Softmax {
        dim: usize,
    },
    LogSoftmax {
        dim: usize,
    },
    RmsNorm {
        eps: f32,
        rstd: Vec<f32>,
    },
    LayerNorm {
        eps: f32,
        mean: Vec<f32>,
        rstd: Vec<f32>,
        has_bias: bool,
    },
    Gelu,
    Silu,
    Relu,
    SwiGlu,
    RoPE {
        n_heads: usize,
        head_dim: usize,
        cos: Vec<f32>,
        sin: Vec<f32>,
        style: RopeStyle,
    },
    Dropout {
        scale: f32,
        mask: Vec<u8>,
    },
    CausalGqaAttention {
        bsz: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        is_causal: bool,
        /// FP32 log-sum-exp for each forward row. Backward must not use this rounded
        /// value to normalize large logits.
        lse: Vec<f32>,
    },
    CrossEntropy {
        vocab_size: usize,
        targets: Vec<i64>,
        ignore_index: i64,
        label_smoothing: f32,
        valid_count: usize,
        /// Normalization divisor (normally `valid_count`, or `1.0` for sum reduction).
        divisor: f32,
    },
}

/// Single recorded node on the dynamic autograd tape.
#[derive(Debug, Clone)]
pub(crate) struct TapeNode {
    pub output_id: TensorId,
    /// Only relevant if backward actually reaches this operation.
    pub detached_input: Option<TensorId>,
    pub output_shape: Vec<usize>,
    pub inputs: Vec<(TensorId, bool)>,
    pub op: Operation,
    pub saved: Vec<SavedTensor>,
}

/// Execution plan produced before reverse-mode traversal.
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub reverse_order: Vec<NodeId>,
    pub total_nodes: usize,
}

/// Accumulated gradient tensors indexed by [`TensorId`].
#[derive(Debug, Default, Clone)]
pub struct GradientStore {
    grads: HashMap<TensorId, (Vec<usize>, Vec<f32>)>,
}

impl GradientStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulates `grad` into `id` (supporting multi-consumer fan-out and tied weights!).
    pub fn add_grad(&mut self, id: TensorId, shape: &[usize], grad: &[f32]) {
        if let Some((_, existing)) = self.grads.get_mut(&id) {
            for (dst, &src) in existing.iter_mut().zip(grad.iter()) {
                *dst += src;
            }
        } else {
            self.grads.insert(id, (shape.to_vec(), grad.to_vec()));
        }
    }

    /// Reads accumulated gradient slice for `id`.
    #[must_use]
    pub fn get(&self, id: TensorId) -> Option<&[f32]> {
        self.grads.get(&id).map(|(_, v)| v.as_slice())
    }

    /// Reads gradient shape and data for `id`.
    #[must_use]
    pub fn get_with_shape(&self, id: TensorId) -> Option<(&[usize], &[f32])> {
        self.grads
            .get(&id)
            .map(|(s, v)| (s.as_slice(), v.as_slice()))
    }

    /// Removes gradient for a non-leaf intermediate tensor once its backward node completes.
    pub fn take(&mut self, id: TensorId) -> Option<Vec<f32>> {
        self.grads.remove(&id).map(|(_, v)| v)
    }

    /// Iterates over all stored gradients.
    pub fn iter(&self) -> impl Iterator<Item = (&TensorId, &(Vec<usize>, Vec<f32>))> {
        self.grads.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.grads.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }
}

/// Context passed into backward kernel evaluators.
#[derive(Debug)]
pub struct BackwardContext<'a> {
    pub saved: &'a [SavedTensor],
    pub grad_output: &'a [f32],
    pub output_shape: &'a [usize],
}

#[derive(Debug, Default)]
pub(crate) struct TapeInner {
    pub nodes: Vec<TapeNode>,
}

/// Acyclic reverse-mode computational graph / tape (`Graph` and `Tape` are synonyms).
#[derive(Debug, Clone)]
pub struct Graph {
    pub(crate) inner: Arc<Mutex<TapeInner>>,
    pub(crate) grad_enabled: Arc<AtomicBool>,
}

/// Alias for [`Graph`] matching standard reverse-mode autodiff terminology.
pub type Tape = Graph;

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    /// Creates a fresh empty computational graph with gradient recording enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(TapeInner::default())),
            grad_enabled: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Creates a graph in `inference_mode` (gradient recording permanently disabled unless toggled).
    #[must_use]
    pub fn inference_mode() -> Self {
        Self {
            inner: Arc::new(Mutex::new(TapeInner::default())),
            grad_enabled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns whether gradient recording is currently enabled on this graph.
    #[must_use]
    pub fn is_grad_enabled(&self) -> bool {
        self.grad_enabled.load(Ordering::Acquire)
    }

    /// Temporarily disables gradient recording until the returned [`NoGradGuard`] drops.
    #[must_use]
    pub fn no_grad(&self) -> NoGradGuard {
        let prev = self.grad_enabled.swap(false, Ordering::AcqRel);
        NoGradGuard {
            flag: Arc::clone(&self.grad_enabled),
            prev,
        }
    }

    /// Creates a leaf tensor owned by this graph.
    pub fn tensor(
        &self,
        shape: Vec<usize>,
        data: Vec<f32>,
        requires_grad: bool,
    ) -> Result<GradTensor, AutogradError> {
        let expected = shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .ok_or_else(|| {
                AutogradError::ShapeMismatch(format!(
                    "tensor shape element count overflow: {shape:?}"
                ))
            })?;
        if expected != data.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "tensor shape {:?} expects {} elements, got {}",
                shape,
                expected,
                data.len()
            )));
        }
        let id = TensorId::fresh();
        let req = requires_grad && self.is_grad_enabled();
        Ok(GradTensor {
            id,
            storage: Arc::new(RwLock::new(TensorData::new(shape, data))),
            requires_grad: req,
            node: None,
            graph: self.clone(),
        })
    }

    /// Creates a leaf tensor from an existing [`Parameter`], preserving its exact [`TensorId`]
    /// so shared / tied parameters accumulate gradients seamlessly!
    #[must_use]
    pub fn param(&self, p: &Parameter) -> GradTensor {
        let req = p.requires_grad && self.is_grad_enabled();
        GradTensor {
            id: p.id,
            storage: Arc::clone(&p.storage),
            requires_grad: req,
            node: None,
            graph: self.clone(),
        }
    }

    /// Number of recorded operation nodes currently on the tape.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .nodes
            .len()
    }

    /// Releases all recorded tape nodes and saved activations immediately (preventing memory buildup).
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.nodes.clear();
    }

    pub(crate) fn record_op(
        &self,
        out_shape: Vec<usize>,
        out_data: Vec<f32>,
        inputs: &[&GradTensor],
        op: Operation,
        saved: Vec<SavedTensor>,
    ) -> GradTensor {
        let any_req = self.is_grad_enabled() && inputs.iter().any(|t| t.requires_grad);
        let id = TensorId::fresh();
        let storage = Arc::new(RwLock::new(TensorData::new(out_shape.clone(), out_data)));
        let node = if any_req {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            // Never silently treat a foreign or already-consumed intermediate as a leaf.
            // Non-differentiable inputs are plain values and need no tape membership.
            let detached_input = inputs
                .iter()
                .find(|t| {
                    t.requires_grad
                        && (!Arc::ptr_eq(&self.inner, &t.graph.inner)
                            || t.node.is_some_and(|n| {
                                inner.nodes.get(n.0).is_none_or(|v| v.output_id != t.id)
                            }))
                })
                .map(|t| t.id);
            let nid = NodeId(inner.nodes.len());
            inner.nodes.push(TapeNode {
                output_id: id,
                detached_input,
                output_shape: out_shape,
                inputs: inputs.iter().map(|t| (t.id, t.requires_grad)).collect(),
                op,
                saved,
            });
            Some(nid)
        } else {
            None
        };
        GradTensor {
            id,
            storage,
            requires_grad: any_req,
            node,
            graph: self.clone(),
        }
    }

    /// Plans reverse topological traversal from `loss`.
    pub fn build_execution_plan(&self, loss: &GradTensor) -> ExecutionPlan {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let max_idx = loss
            .node
            .filter(|n| {
                Arc::ptr_eq(&self.inner, &loss.graph.inner)
                    && inner.nodes.get(n.0).is_some_and(|v| v.output_id == loss.id)
            })
            .map_or(0, |n| n.0 + 1);
        let reverse_order = (0..max_idx).rev().map(NodeId).collect();
        ExecutionPlan {
            reverse_order,
            total_nodes: max_idx,
        }
    }

    /// Executes reverse-mode automatic differentiation starting from scalar `loss` (`dloss/dloss = 1.0`),
    /// returning a [`GradientStore`] containing gradients for all reachable leaf/parameter tensors.
    ///
    /// Automatically frees non-leaf intermediate gradients and clears the tape unless `retain_graph == true`.
    pub fn backward(
        &self,
        loss: &GradTensor,
        retain_graph: bool,
    ) -> Result<GradientStore, AutogradError> {
        let numel = loss.numel();
        let seed = vec![1.0f32; numel];
        self.backward_with_grad(loss, &seed, retain_graph)
    }

    /// Executes reverse-mode autodiff with a custom upstream gradient `grad_output`.
    pub fn backward_with_grad(
        &self,
        target: &GradTensor,
        grad_output: &[f32],
        retain_graph: bool,
    ) -> Result<GradientStore, AutogradError> {
        if !Arc::ptr_eq(&self.inner, &target.graph.inner) {
            return Err(AutogradError::GraphDetached(
                "backward target belongs to another graph".into(),
            ));
        }
        if grad_output.len() != target.numel() {
            return Err(AutogradError::ShapeMismatch(format!(
                "backward grad_output len {} != target numel {}",
                grad_output.len(),
                target.numel()
            )));
        }
        let mut store = GradientStore::new();
        if !target.requires_grad {
            return Ok(store);
        }
        store.add_grad(target.id, &target.shape(), grad_output);

        let Some(end_node) = target.node else {
            return Ok(store);
        };

        // Snapshot nodes up to `end_node` (taking ownership if not retaining graph to free memory immediately!)
        let nodes = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner
                .nodes
                .get(end_node.0)
                .is_none_or(|v| v.output_id != target.id)
            {
                return Err(AutogradError::GraphDetached(
                    "backward target is no longer recorded; retain the graph to reuse it".into(),
                ));
            }
            if retain_graph {
                inner.nodes[..=end_node.0].to_vec()
            } else {
                let mut taken = std::mem::take(&mut inner.nodes);
                taken.truncate(end_node.0 + 1);
                taken
            }
        };

        // Recorded operation outputs always have fresh IDs, never leaf IDs. Consuming the
        // nodes releases their saved activations as soon as their backward kernel finishes.
        for node in nodes.into_iter().rev() {
            let Some(g_out) = store.take(node.output_id) else {
                continue;
            };
            if let Some(id) = node.detached_input {
                return Err(AutogradError::GraphDetached(format!(
                    "input {id:?} has no differentiable history on this graph"
                )));
            }
            let ctx = BackwardContext {
                saved: &node.saved,
                grad_output: &g_out,
                output_shape: &node.output_shape,
            };
            crate::ops::eval_backward(&node.op, &node.inputs, &ctx, &mut store)?;
        }

        Ok(store)
    }
}

/// RAII guard restoring previous `grad_enabled` state on Drop.
#[derive(Debug)]
pub struct NoGradGuard {
    flag: Arc<AtomicBool>,
    prev: bool,
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        self.flag.store(self.prev, Ordering::Release);
    }
}

/// Differentiable tensor node tracked by a [`Graph`].
#[derive(Debug, Clone)]
pub struct GradTensor {
    pub id: TensorId,
    pub(crate) storage: Arc<RwLock<TensorData>>,
    pub requires_grad: bool,
    pub node: Option<NodeId>,
    pub(crate) graph: Graph,
}

impl GradTensor {
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .shape
            .clone()
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .numel()
    }

    #[must_use]
    pub fn data_vec(&self) -> Vec<f32> {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .data
            .clone()
    }

    /// Reads scalar value if `numel == 1`.
    pub fn item(&self) -> Result<f32, AutogradError> {
        let g = self.storage.read().unwrap_or_else(|e| e.into_inner());
        if g.data.len() != 1 {
            return Err(AutogradError::ShapeMismatch(format!(
                "item() requires 1 element, got {}",
                g.data.len()
            )));
        }
        Ok(g.data[0])
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .version
    }

    /// Mutates tensor data in-place and increments its version counter so any backward pass
    /// depending on the pre-mutation value deterministically raises [`AutogradError::InPlaceMutationDetected`].
    pub fn add_inplace_mut(&self, delta: &[f32]) -> Result<(), AutogradError> {
        let mut g = self.storage.write().unwrap_or_else(|e| e.into_inner());
        if g.data.len() != delta.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "in-place add length mismatch: {} vs {}",
                g.data.len(),
                delta.len()
            )));
        }
        for (x, &d) in g.data.iter_mut().zip(delta.iter()) {
            *x += d;
        }
        g.version += 1;
        Ok(())
    }

    /// Returns a detached copy sharing data without gradient history (`requires_grad = false`).
    #[must_use]
    pub fn detach(&self) -> Self {
        Self {
            id: TensorId::fresh(),
            storage: Arc::clone(&self.storage),
            requires_grad: false,
            node: None,
            graph: self.graph.clone(),
        }
    }

    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Convenience shortcut calling `self.graph().backward(self, false)`.
    pub fn backward(&self) -> Result<GradientStore, AutogradError> {
        self.graph.backward(self, false)
    }
}

/// Named trainable parameter holding persistent FP32 weights and an accumulated gradient buffer.
#[derive(Debug, Clone)]
pub struct Parameter {
    pub id: TensorId,
    pub name: String,
    pub requires_grad: bool,
    pub decay_group: bool,
    pub(crate) storage: Arc<RwLock<TensorData>>,
    pub(crate) grad: Arc<RwLock<Option<Vec<f32>>>>,
}

impl Parameter {
    /// Creates a new trainable parameter (`decay_group = shape.len() >= 2` by default).
    pub fn new(
        name: impl Into<String>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<Self, AutogradError> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "parameter shape {:?} expects {} elems, got {}",
                shape,
                expected,
                data.len()
            )));
        }
        let decay_group = shape.len() >= 2;
        Ok(Self {
            id: TensorId::fresh(),
            name: name.into(),
            requires_grad: true,
            decay_group,
            storage: Arc::new(RwLock::new(TensorData::new(shape, data))),
            grad: Arc::new(RwLock::new(None)),
        })
    }

    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .shape
            .clone()
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .numel()
    }

    #[must_use]
    pub fn data_vec(&self) -> Vec<f32> {
        self.storage
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .data
            .clone()
    }

    /// Replaces parameter weight values and bumps version.
    pub fn set_data(&self, new_data: Vec<f32>) -> Result<(), AutogradError> {
        let mut g = self.storage.write().unwrap_or_else(|e| e.into_inner());
        if g.numel() != new_data.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "set_data length {} != numel {}",
                new_data.len(),
                g.numel()
            )));
        }
        g.data = new_data;
        g.version += 1;
        Ok(())
    }

    /// Mutates parameter values via closure (used by optimizers).
    pub fn with_data_mut<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut [f32]) -> R,
    {
        let mut g = self.storage.write().unwrap_or_else(|e| e.into_inner());
        g.version += 1;
        f(&mut g.data)
    }

    /// Accumulates `grad_slice` into this parameter's persistent gradient buffer.
    pub fn accumulate_grad(&self, grad_slice: &[f32]) {
        let mut g = self.grad.write().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut buf) = *g {
            for (d, &s) in buf.iter_mut().zip(grad_slice.iter()) {
                *d += s;
            }
        } else {
            *g = Some(grad_slice.to_vec());
        }
    }

    /// Returns a cloned copy of the current accumulated gradient (if present).
    #[must_use]
    pub fn grad_vec(&self) -> Option<Vec<f32>> {
        self.grad.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Mutates the accumulated gradient in-place (e.g. scaling or clipping).
    pub fn with_grad_mut<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&mut [f32]) -> R,
    {
        let mut g = self.grad.write().unwrap_or_else(|e| e.into_inner());
        g.as_mut().map(|v| f(v.as_mut_slice()))
    }

    /// Clears the accumulated gradient (`set_to_none = true` semantics).
    pub fn zero_grad(&self) {
        let mut g = self.grad.write().unwrap_or_else(|e| e.into_inner());
        *g = None;
    }

    /// Freezes or unfreezes this parameter (`requires_grad`).
    pub fn set_requires_grad(&mut self, req: bool) {
        self.requires_grad = req;
    }
}

/// Ordered registry of unique trainable parameters (automatically deduplicates tied weights!).
#[derive(Debug, Default, Clone)]
pub struct ParameterStore {
    params: Vec<Parameter>,
}

impl ParameterStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `param` if its [`TensorId`] is not already tracked (safely deduplicating tied weights!).
    pub fn register(&mut self, param: Parameter) {
        if !self.params.iter().any(|p| p.id == param.id) {
            self.params.push(param);
        }
    }

    #[must_use]
    pub fn params(&self) -> &[Parameter] {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut [Parameter] {
        &mut self.params
    }

    /// Total unique trainable parameters (`requires_grad == true`).
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        self.params
            .iter()
            .filter(|p| p.requires_grad)
            .map(Parameter::numel)
            .sum()
    }

    /// Clears gradients on all registered parameters.
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    /// Accumulates gradients from `store` into all matching parameters, multiplying by `scale`.
    pub fn accumulate_from(&self, store: &GradientStore, scale: f32) {
        for p in &self.params {
            if !p.requires_grad {
                continue;
            }
            if let Some(g) = store.get(p.id) {
                if (scale - 1.0).abs() < 1e-12 {
                    p.accumulate_grad(g);
                } else {
                    let scaled: Vec<f32> = g.iter().map(|&v| v * scale).collect();
                    p.accumulate_grad(&scaled);
                }
            }
        }
    }

    /// Computes global L2 gradient norm across all unique parameters and clips in-place if `> max_norm`.
    /// Returns the pre-clip global L2 norm (matching `torch.nn.utils.clip_grad_norm_`).
    /// A finite pre-clip norm above the return type's range is reported as infinity;
    /// the gradients are still clipped according to their finite f64 norm.
    #[must_use]
    pub fn clip_grad_norm(&self, max_norm: f32) -> f32 {
        let mut sum_sq = 0.0f64;
        for p in &self.params {
            if !p.requires_grad {
                continue;
            }
            let grad = p.grad.read().unwrap_or_else(|e| e.into_inner());
            if let Some(g) = grad.as_deref() {
                for &v in g {
                    let fv = f64::from(v);
                    sum_sq += fv * fv;
                }
            }
        }
        let total_norm = sum_sq.sqrt();
        if max_norm > 0.0 && total_norm > f64::from(max_norm) && total_norm.is_finite() {
            // A finite collection of finite f32 gradients can have an L2 norm above f32::MAX.
            let coef = f64::from(max_norm) / (total_norm + 1e-6);
            for p in &self.params {
                if p.requires_grad {
                    let _ = p.with_grad_mut(|g| {
                        for v in g.iter_mut() {
                            *v = (f64::from(*v) * coef) as f32;
                        }
                    });
                }
            }
        }
        total_norm as f32
    }
}
