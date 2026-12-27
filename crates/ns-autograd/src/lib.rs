//! Reverse-mode automatic differentiation engine for Neural Systems ML (`ns-autograd`).
//!
//! Features:
//! - Acyclic arena-based dynamic computational [`Graph`] / [`Tape`] (zero cyclic references)
//! - Version-counter in-place mutation detection for tensors saved for backward
//! - `no_grad` / `inference_mode` / `detach` / `requires_grad` semantics
//! - Shared parameters, tied weights, multi-consumer gradient accumulation, N-D broadcasting reductions
//! - Complete forward + backward operator suite (arithmetic, reductions, shape ops, linear algebra,
//!   embedding with duplicate scatter-add, Softmax, LogSoftmax, RMSNorm, LayerNorm, GELU, SiLU,
//!   ReLU, SwiGLU, RoPE, Dropout, Causal GQA Attention, CrossEntropy with `ignore_index`)
//! - Built-in central finite-difference numerical gradient checker ([`gradcheck`])

pub mod gradcheck;
pub mod ops;
pub mod tape;

pub use gradcheck::{GradCheckConfig, GradCheckReport, check_gradients};
pub use tape::{
    AutogradError, BackwardContext, ExecutionPlan, GradTensor, GradientStore, Graph, NoGradGuard,
    NodeId, Operation, Parameter, ParameterStore, SavedTensor, Tape, TensorId,
};
