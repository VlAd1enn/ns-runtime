# Reverse-Mode Autograd Engine (`docs/autograd.md`)

`crates/nc-autograd` implements a pure-Rust, zero-dependency reverse-mode automatic differentiation engine.

## Core Abstractions

- **`Graph` / `Tape`:** Acyclic arena storing forward `Operation` nodes in topological creation order. Dropping `Graph` immediately frees all intermediate activations and tape nodes without reference cycles.
- **`GradTensor`:** Handle wrapping `(TensorId, Arc<RwLock<TensorData>>, requires_grad, Option<NodeId>, Graph)`.
- **`Parameter` & `ParameterStore`:** Persistent leaf weights with `decay_group` flags (`shape.len() >= 2` by default) and `TensorId`-based deduplication so tied weights (`tok_emb.weight` / `lm_head.weight`) accumulate gradients additively without duplicating optimizer state.
- **`SavedTensor` & In-Place Mutation Detection:** Every tensor captured for backward records its `TensorData::version`. Any in-place mutation bumps `version`, causing `backward()` to fail fast with `AutogradError::InPlaceMutationDetected` instead of silently producing wrong gradients.
- **`NoGradGuard` & `Graph::inference_mode()`:** RAII guard disabling tape recording for validation, initialization, or inference.

## Implemented Differentiable Operations (35+)

- **Elementwise & Math:** `add`, `sub`, `mul`, `div`, `neg`, `exp`, `log`, `powf`, `sqrt`, `rsqrt`, `add_scalar`, `mul_scalar` (with full NumPy/PyTorch N-D broadcasting and backward unbroadcast reduction).
- **Reductions:** `sum_all`, `mean_all`, `sum_axis`, `mean_axis`, `var_axis`, `max_axis` (subgradient split across tied maxima).
- **Shape & Indexing:** `reshape`, `transpose`, `permute`, `slice`, `narrow`, `concat`, `split`, `broadcast_to`, `contiguous`, `embedding` (duplicate-index scatter-add backward), `gather`, `scatter_add`.
- **Linear Algebra:** `dot`, `matmul`, `bmm`, `gemm`, `linear`.
- **Neural Network Ops:** `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, `gelu` (tanh approx), `silu`, `relu`, `swiglu`, `rope` (exact inverse rotation in backward), `dropout` (inverted scaling with deterministic mask), `causal_gqa_attention` (online softmax), and `cross_entropy` (supports `ignore_index` and label smoothing).

## Typical Usage

```rust
let g = Graph::new();
let x = g.tensor(vec![4, 2], x_data, false)?;
let pred = model.forward(&x)?;
let loss = MseLoss::default().forward(&pred, &target)?;
opt.zero_grad(&store);
let grads = loss.backward()?;
store.accumulate_from(&grads, 1.0);
opt.step(&store);
```
