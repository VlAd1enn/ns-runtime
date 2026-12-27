//! Scalar reference tensor operations: structural, elementwise, reductions,
//! linear algebra (dot, GEMV, GEMM, Batched GEMM), and neural network primitives.

use nc_core::{DType, Shape, TensorError};

use crate::tensor::Tensor;

fn require_f32(t: &Tensor) -> Result<(), TensorError> {
    if t.dtype() != DType::F32 {
        return Err(TensorError::DTypeMismatch {
            expected: DType::F32,
            actual: t.dtype(),
        });
    }
    Ok(())
}

fn binary_broadcast_op(
    lhs: &Tensor,
    rhs: &Tensor,
    op: impl Fn(f32, f32) -> f32,
) -> Result<Tensor, TensorError> {
    require_f32(lhs)?;
    require_f32(rhs)?;
    let out_shape = lhs.shape().broadcast_with(rhs.shape())?;
    let a = lhs.broadcast_to(out_shape.clone())?;
    let b = rhs.broadcast_to(out_shape.clone())?;
    let n = out_shape.numel()?;
    let dims = out_shape.dims();
    let rank = dims.len();
    let a_data = a.storage().as_f32_slice()?;
    let b_data = b.storage().as_f32_slice()?;
    let a_strides = a.layout().strides().as_slice();
    let b_strides = b.layout().strides().as_slice();
    let a_off = a.layout().offset();
    let b_off = b.layout().offset();

    let mut out = vec![0.0f32; n];
    if n > 0 {
        let mut coords = vec![0usize; rank];
        for slot in &mut out {
            let mut ia = a_off;
            let mut ib = b_off;
            for d in 0..rank {
                ia += coords[d] * a_strides[d];
                ib += coords[d] * b_strides[d];
            }
            *slot = op(a_data[ia], b_data[ib]);
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < dims[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
    }
    Tensor::from_f32(&out, out_shape)
}

fn unary_op(x: &Tensor, op: impl Fn(f32) -> f32) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    let vals = x.to_vec_f32()?;
    let out: Vec<f32> = vals.into_iter().map(op).collect();
    Tensor::from_f32(&out, x.shape().clone())
}

// =========================================================================
// Elementwise Operations
// =========================================================================

pub fn add(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    binary_broadcast_op(lhs, rhs, |a, b| a + b)
}

pub fn sub(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    binary_broadcast_op(lhs, rhs, |a, b| a - b)
}

pub fn mul(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    binary_broadcast_op(lhs, rhs, |a, b| a * b)
}

pub fn div(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, TensorError> {
    binary_broadcast_op(lhs, rhs, |a, b| a / b)
}

pub fn exp(x: &Tensor) -> Result<Tensor, TensorError> {
    unary_op(x, f32::exp)
}

pub fn log(x: &Tensor) -> Result<Tensor, TensorError> {
    unary_op(x, f32::ln)
}

pub fn sqrt(x: &Tensor) -> Result<Tensor, TensorError> {
    unary_op(x, f32::sqrt)
}

pub fn rsqrt(x: &Tensor, eps: f32) -> Result<Tensor, TensorError> {
    unary_op(x, |v| 1.0f32 / (v + eps).sqrt())
}

// =========================================================================
// Structural Operations: Concat, Split, Gather, Scatter, Embedding
// =========================================================================

/// Concatenates tensors along `axis`.
pub fn concat(tensors: &[&Tensor], axis: usize) -> Result<Tensor, TensorError> {
    if tensors.is_empty() {
        return Err(TensorError::EmptyTensor);
    }
    let first = tensors[0];
    require_f32(first)?;
    let rank = first.rank();
    if axis >= rank {
        return Err(TensorError::InvalidAxis { axis, rank });
    }
    let base_dims = first.shape().dims();
    let mut total_axis = 0usize;
    for t in tensors {
        require_f32(t)?;
        if t.rank() != rank {
            return Err(TensorError::ShapeMismatch {
                expected: format!("rank {rank}"),
                actual: format!("rank {}", t.rank()),
            });
        }
        for (d, (&a, &b)) in base_dims.iter().zip(t.shape().dims().iter()).enumerate() {
            if d != axis && a != b {
                return Err(TensorError::ShapeMismatch {
                    expected: format!("{}", first.shape()),
                    actual: format!("{}", t.shape()),
                });
            }
        }
        total_axis = total_axis
            .checked_add(t.shape().dims()[axis])
            .ok_or(TensorError::SizeOverflow)?;
    }

    let mut out_dims = base_dims.to_vec();
    out_dims[axis] = total_axis;
    let out_shape = Shape::new(out_dims.clone());
    let outer: usize = base_dims[..axis].iter().product();
    let inner: usize = base_dims[axis + 1..].iter().product();
    let mut out = Vec::with_capacity(out_shape.numel()?);

    let materialized: Vec<Vec<f32>> = tensors
        .iter()
        .map(|t| t.to_vec_f32())
        .collect::<Result<_, _>>()?;

    for o in 0..outer {
        for (ti, t) in tensors.iter().enumerate() {
            let chunk = t.shape().dims()[axis] * inner;
            let start = o * chunk;
            out.extend_from_slice(&materialized[ti][start..start + chunk]);
        }
    }
    Tensor::from_f32(&out, out_shape)
}

/// Splits a tensor along `axis` into chunks of specified `sizes`.
pub fn split(x: &Tensor, axis: usize, sizes: &[usize]) -> Result<Vec<Tensor>, TensorError> {
    let rank = x.rank();
    if axis >= rank {
        return Err(TensorError::InvalidAxis { axis, rank });
    }
    let dim = x.shape().dims()[axis];
    let sum: usize = sizes.iter().sum();
    if sum != dim {
        return Err(TensorError::ShapeMismatch {
            expected: format!("sum of split sizes == {dim}"),
            actual: format!("{sum}"),
        });
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut start = 0usize;
    for &sz in sizes {
        out.push(x.slice(axis, start, start + sz)?);
        start += sz;
    }
    Ok(out)
}

/// Gathers slices along `axis` according to 1-D `indices`.
pub fn gather(x: &Tensor, axis: usize, indices: &[usize]) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    let rank = x.rank();
    if axis >= rank {
        return Err(TensorError::InvalidAxis { axis, rank });
    }
    let dims = x.shape().dims();
    let axis_dim = dims[axis];
    for &idx in indices {
        if idx >= axis_dim {
            return Err(TensorError::IndexOutOfBounds {
                axis,
                index: idx,
                dim: axis_dim,
            });
        }
    }
    let src = x.to_vec_f32()?;
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product();
    let mut out_dims = dims.to_vec();
    out_dims[axis] = indices.len();
    let out_shape = Shape::new(out_dims);
    let mut out = Vec::with_capacity(out_shape.numel()?);
    for o in 0..outer {
        let base = o * axis_dim * inner;
        for &idx in indices {
            let start = base + idx * inner;
            out.extend_from_slice(&src[start..start + inner]);
        }
    }
    Tensor::from_f32(&out, out_shape)
}

/// Scatters rows from `src` into a clone of `dst` along `axis` at `indices`.
pub fn scatter(
    dst: &Tensor,
    axis: usize,
    indices: &[usize],
    src: &Tensor,
) -> Result<Tensor, TensorError> {
    require_f32(dst)?;
    require_f32(src)?;
    let rank = dst.rank();
    if axis >= rank {
        return Err(TensorError::InvalidAxis { axis, rank });
    }
    if src.rank() != rank {
        return Err(TensorError::ShapeMismatch {
            expected: format!("rank {rank}"),
            actual: format!("rank {}", src.rank()),
        });
    }
    let dst_dims = dst.shape().dims();
    let src_dims = src.shape().dims();
    for d in 0..rank {
        let expected = if d == axis {
            indices.len()
        } else {
            dst_dims[d]
        };
        if src_dims[d] != expected {
            return Err(TensorError::ShapeMismatch {
                expected: format!("dim[{d}] == {expected}"),
                actual: format!("dim[{d}] == {}", src_dims[d]),
            });
        }
    }
    let axis_dim = dst_dims[axis];
    for &idx in indices {
        if idx >= axis_dim {
            return Err(TensorError::IndexOutOfBounds {
                axis,
                index: idx,
                dim: axis_dim,
            });
        }
    }
    let mut out = dst.to_vec_f32()?;
    let src_data = src.to_vec_f32()?;
    let outer: usize = dst_dims[..axis].iter().product();
    let inner: usize = dst_dims[axis + 1..].iter().product();
    for o in 0..outer {
        let dst_base = o * axis_dim * inner;
        let src_base = o * indices.len() * inner;
        for (i, &idx) in indices.iter().enumerate() {
            let d_start = dst_base + idx * inner;
            let s_start = src_base + i * inner;
            out[d_start..d_start + inner].copy_from_slice(&src_data[s_start..s_start + inner]);
        }
    }
    Tensor::from_f32(&out, dst.shape().clone())
}

/// Token embedding lookup: `table[vocab, d_model]` indexed by `token_ids` -> `[len, d_model]`.
pub fn embedding(table: &Tensor, token_ids: &[u32]) -> Result<Tensor, TensorError> {
    require_f32(table)?;
    if table.rank() != 2 {
        return Err(TensorError::ShapeMismatch {
            expected: "2D embedding table [vocab, d_model]".into(),
            actual: format!("{}", table.shape()),
        });
    }
    let indices: Vec<usize> = token_ids.iter().map(|&id| id as usize).collect();
    gather(table, 0, &indices)
}

// =========================================================================
// Reductions: Sum, Mean, Max, Argmax
// =========================================================================

fn reduce_axis<T: Copy>(
    x: &Tensor,
    axis: usize,
    init: T,
    folder: impl Fn(&[f32], usize, usize) -> T,
) -> Result<(Vec<T>, Shape), TensorError> {
    require_f32(x)?;
    let rank = x.rank();
    if axis >= rank {
        return Err(TensorError::InvalidAxis { axis, rank });
    }
    let dims = x.shape().dims();
    if dims[axis] == 0 {
        return Err(TensorError::EmptyTensor);
    }
    let data = x.to_vec_f32()?;
    let outer: usize = dims[..axis].iter().product();
    let reduce_len = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();

    let mut out_dims = Vec::with_capacity(rank.saturating_sub(1));
    for (d, &sz) in dims.iter().enumerate() {
        if d != axis {
            out_dims.push(sz);
        }
    }
    let out_shape = Shape::new(out_dims);
    let mut out = vec![init; outer * inner];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * reduce_len * inner + i;
            out[o * inner + i] = folder(&data[base..], reduce_len, inner);
        }
    }
    Ok((out, out_shape))
}

pub fn sum(x: &Tensor, axis: usize) -> Result<Tensor, TensorError> {
    let (vals, shape) = reduce_axis(x, axis, 0.0f32, |slice, len, stride| {
        let mut acc = 0.0f32;
        for k in 0..len {
            acc += slice[k * stride];
        }
        acc
    })?;
    Tensor::from_f32(&vals, shape)
}

pub fn mean(x: &Tensor, axis: usize) -> Result<Tensor, TensorError> {
    let (vals, shape) = reduce_axis(x, axis, 0.0f32, |slice, len, stride| {
        let mut acc = 0.0f32;
        for k in 0..len {
            acc += slice[k * stride];
        }
        acc / (len as f32)
    })?;
    Tensor::from_f32(&vals, shape)
}

pub fn max(x: &Tensor, axis: usize) -> Result<Tensor, TensorError> {
    let (vals, shape) = reduce_axis(x, axis, f32::NEG_INFINITY, |slice, len, stride| {
        let mut m = f32::NEG_INFINITY;
        for k in 0..len {
            let v = slice[k * stride];
            if v > m || v.is_nan() {
                m = v;
            }
        }
        m
    })?;
    Tensor::from_f32(&vals, shape)
}

pub fn argmax(x: &Tensor, axis: usize) -> Result<Vec<usize>, TensorError> {
    let (vals, _) = reduce_axis(x, axis, 0usize, |slice, len, stride| {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for k in 0..len {
            let v = slice[k * stride];
            if v > best_v {
                best_v = v;
                best_i = k;
            }
        }
        best_i
    })?;
    Ok(vals)
}

// =========================================================================
// Matrix Operations (Scalar Reference)
// =========================================================================

pub fn dot(a: &Tensor, b: &Tensor) -> Result<f32, TensorError> {
    require_f32(a)?;
    require_f32(b)?;
    if a.rank() != 1 || b.rank() != 1 || a.shape() != b.shape() {
        return Err(TensorError::ShapeMismatch {
            expected: format!("1D matching shape {}", a.shape()),
            actual: format!("{}", b.shape()),
        });
    }
    let va = a.to_vec_f32()?;
    let vb = b.to_vec_f32()?;
    let mut acc = 0.0f32;
    for (&x, &y) in va.iter().zip(vb.iter()) {
        acc += x * y;
    }
    Ok(acc)
}

/// Matrix-vector product `y = W * x`, where `W: [M, K]`, `x: [K]` -> `y: [M]`.
pub fn gemv(w: &Tensor, x: &Tensor) -> Result<Tensor, TensorError> {
    require_f32(w)?;
    require_f32(x)?;
    if w.rank() != 2 || x.rank() != 1 {
        return Err(TensorError::ShapeMismatch {
            expected: "W:[M, K], x:[K]".into(),
            actual: format!("W:{}, x:{}", w.shape(), x.shape()),
        });
    }
    let m = w.shape().dims()[0];
    let k = w.shape().dims()[1];
    if x.shape().dims()[0] != k {
        return Err(TensorError::ShapeMismatch {
            expected: format!("[{k}]"),
            actual: format!("{}", x.shape()),
        });
    }
    let wd = w.to_vec_f32()?;
    let xd = x.to_vec_f32()?;
    let mut out = vec![0.0f32; m];
    for r in 0..m {
        let row = &wd[r * k..(r + 1) * k];
        let mut acc = 0.0f32;
        for c in 0..k {
            acc += row[c] * xd[c];
        }
        out[r] = acc;
    }
    Tensor::from_f32(&out, [m])
}

/// Matrix-matrix product `C = A * B`, where `A: [M, K]`, `B: [K, N]` -> `C: [M, N]`.
pub fn gemm(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    require_f32(a)?;
    require_f32(b)?;
    if a.rank() != 2 || b.rank() != 2 {
        return Err(TensorError::ShapeMismatch {
            expected: "2D matrices A:[M, K], B:[K, N]".into(),
            actual: format!("A:{}, B:{}", a.shape(), b.shape()),
        });
    }
    let m = a.shape().dims()[0];
    let k = a.shape().dims()[1];
    let bk = b.shape().dims()[0];
    let n = b.shape().dims()[1];
    if k != bk {
        return Err(TensorError::ShapeMismatch {
            expected: format!("B:[{k}, N]"),
            actual: format!("{}", b.shape()),
        });
    }
    let ad = a.to_vec_f32()?;
    let bd = b.to_vec_f32()?;
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let a_ip = ad[i * k + p];
            let b_row = &bd[p * n..(p + 1) * n];
            let c_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
    Tensor::from_f32(&out, [m, n])
}

/// Batched matrix multiply `C[b] = A[b] * B[b]` for `[..., M, K] x [..., K, N] -> [..., M, N]`.
pub fn batched_gemm(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    require_f32(a)?;
    require_f32(b)?;
    if a.rank() < 3 || b.rank() != a.rank() {
        return Err(TensorError::ShapeMismatch {
            expected: "matching rank >= 3 tensors [..., M, K] and [..., K, N]".into(),
            actual: format!("A:{}, B:{}", a.shape(), b.shape()),
        });
    }
    let rank = a.rank();
    let a_dims = a.shape().dims();
    let b_dims = b.shape().dims();
    if a_dims[..rank - 2] != b_dims[..rank - 2] {
        return Err(TensorError::ShapeMismatch {
            expected: format!("matching batch dims {:?}", &a_dims[..rank - 2]),
            actual: format!("{:?}", &b_dims[..rank - 2]),
        });
    }
    let m = a_dims[rank - 2];
    let k = a_dims[rank - 1];
    let bk = b_dims[rank - 2];
    let n = b_dims[rank - 1];
    if k != bk {
        return Err(TensorError::ShapeMismatch {
            expected: format!("inner dim {k}"),
            actual: format!("{bk}"),
        });
    }
    let batch: usize = a_dims[..rank - 2].iter().product();
    let ad = a.to_vec_f32()?;
    let bd = b.to_vec_f32()?;
    let mut out = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        let a_base = bi * m * k;
        let b_base = bi * k * n;
        let c_base = bi * m * n;
        for i in 0..m {
            for p in 0..k {
                let a_val = ad[a_base + i * k + p];
                for j in 0..n {
                    out[c_base + i * n + j] += a_val * bd[b_base + p * n + j];
                }
            }
        }
    }
    let mut out_dims = a_dims[..rank - 2].to_vec();
    out_dims.push(m);
    out_dims.push(n);
    Tensor::from_f32(&out, out_dims)
}

// =========================================================================
// Neural Network Operations (Scalar Reference, Numerically Stable)
// =========================================================================

pub fn softmax_last_dim(x: &Tensor) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    if x.rank() == 0 {
        return Err(TensorError::ShapeMismatch {
            expected: "rank >= 1".into(),
            actual: "rank 0".into(),
        });
    }
    let dims = x.shape().dims();
    let last = *dims.last().ok_or(TensorError::EmptyTensor)?;
    if last == 0 {
        return Err(TensorError::EmptyTensor);
    }
    let mut vals = x.to_vec_f32()?;
    for row in vals.chunks_exact_mut(last) {
        let mut max_v = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max_v).exp();
            sum += *v;
        }
        let inv = 1.0f32 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Tensor::from_f32(&vals, x.shape().clone())
}

pub fn log_softmax_last_dim(x: &Tensor) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    let dims = x.shape().dims();
    let last = *dims.last().ok_or(TensorError::EmptyTensor)?;
    if last == 0 {
        return Err(TensorError::EmptyTensor);
    }
    let mut vals = x.to_vec_f32()?;
    for row in vals.chunks_exact_mut(last) {
        let mut max_v = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum_exp = 0.0f32;
        for &v in row.iter() {
            sum_exp += (v - max_v).exp();
        }
        // Keep logits centered: max_v + ln(sum_exp) loses the entire
        // normalizer when the common logit offset is sufficiently large.
        let log_sum = sum_exp.ln();
        for v in row.iter_mut() {
            *v = (*v - max_v) - log_sum;
        }
    }
    Tensor::from_f32(&vals, x.shape().clone())
}

pub fn rmsnorm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    require_f32(weight)?;
    let dims = x.shape().dims();
    let last = *dims.last().ok_or(TensorError::EmptyTensor)?;
    if last == 0 || weight.shape().dims() != [last] {
        return Err(TensorError::ShapeMismatch {
            expected: format!("weight:[{last}]"),
            actual: format!("{}", weight.shape()),
        });
    }
    let mut vals = x.to_vec_f32()?;
    let w = weight.to_vec_f32()?;
    for row in vals.chunks_exact_mut(last) {
        let mut ss = 0.0f32;
        for &v in row.iter() {
            ss += v * v;
        }
        let scale = 1.0f32 / (ss / (last as f32) + eps).sqrt();
        for i in 0..last {
            row[i] = row[i] * scale * w[i];
        }
    }
    Tensor::from_f32(&vals, x.shape().clone())
}

pub fn layernorm(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    require_f32(weight)?;
    let dims = x.shape().dims();
    let last = *dims.last().ok_or(TensorError::EmptyTensor)?;
    if last == 0 || weight.shape().dims() != [last] {
        return Err(TensorError::ShapeMismatch {
            expected: format!("weight:[{last}]"),
            actual: format!("{}", weight.shape()),
        });
    }
    let w = weight.to_vec_f32()?;
    let b = match bias {
        Some(bt) => {
            require_f32(bt)?;
            if bt.shape().dims() != [last] {
                return Err(TensorError::ShapeMismatch {
                    expected: format!("bias:[{last}]"),
                    actual: format!("{}", bt.shape()),
                });
            }
            Some(bt.to_vec_f32()?)
        }
        None => None,
    };
    let mut vals = x.to_vec_f32()?;
    for row in vals.chunks_exact_mut(last) {
        let mean_v = row.iter().copied().sum::<f32>() / (last as f32);
        let var = row
            .iter()
            .map(|&v| (v - mean_v) * (v - mean_v))
            .sum::<f32>()
            / (last as f32);
        let inv_std = 1.0f32 / (var + eps).sqrt();
        for i in 0..last {
            let mut y = (row[i] - mean_v) * inv_std * w[i];
            if let Some(ref bv) = b {
                y += bv[i];
            }
            row[i] = y;
        }
    }
    Tensor::from_f32(&vals, x.shape().clone())
}

pub fn silu(x: &Tensor) -> Result<Tensor, TensorError> {
    unary_op(x, |v| v / (1.0f32 + (-v).exp()))
}

pub fn gelu(x: &Tensor) -> Result<Tensor, TensorError> {
    // Tanh approximation matching PyTorch `F.gelu(..., approximate='tanh')`
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    unary_op(x, |v| {
        0.5 * v * (1.0 + (SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v)).tanh())
    })
}

pub fn relu(x: &Tensor) -> Result<Tensor, TensorError> {
    unary_op(x, |v| v.max(0.0))
}

pub fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor, TensorError> {
    binary_broadcast_op(gate, up, |g, u| (g / (1.0f32 + (-g).exp())) * u)
}

/// Applies half-split RoPE to a tensor of shape `[seq_len, n_heads, head_dim]`
/// using `cos`/`sin` tables of shape `[seq_len, head_dim / 2]`.
pub fn rope_half_split(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, TensorError> {
    require_f32(x)?;
    require_f32(cos)?;
    require_f32(sin)?;
    if x.rank() != 3 {
        return Err(TensorError::ShapeMismatch {
            expected: "3D tensor [seq_len, n_heads, head_dim]".into(),
            actual: format!("{}", x.shape()),
        });
    }
    let dims = x.shape().dims();
    let (seq_len, n_heads, hd) = (dims[0], dims[1], dims[2]);
    if !hd.is_multiple_of(2) {
        return Err(TensorError::ShapeMismatch {
            expected: "even head_dim".into(),
            actual: format!("{hd}"),
        });
    }
    let half = hd / 2;
    if cos.shape().dims() != [seq_len, half] || sin.shape().dims() != [seq_len, half] {
        return Err(TensorError::ShapeMismatch {
            expected: format!("cos/sin:[{seq_len}, {half}]"),
            actual: format!("cos:{}, sin:{}", cos.shape(), sin.shape()),
        });
    }
    let mut vals = x.to_vec_f32()?;
    let c_data = cos.to_vec_f32()?;
    let s_data = sin.to_vec_f32()?;
    for t in 0..seq_len {
        let c_row = &c_data[t * half..(t + 1) * half];
        let s_row = &s_data[t * half..(t + 1) * half];
        for h in 0..n_heads {
            let base = (t * n_heads + h) * hd;
            for i in 0..half {
                let x1 = vals[base + i];
                let x2 = vals[base + i + half];
                vals[base + i] = x1 * c_row[i] - x2 * s_row[i];
                vals[base + i + half] = x2 * c_row[i] + x1 * s_row[i];
            }
        }
    }
    Tensor::from_f32(&vals, x.shape().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_broadcast_and_contiguous() {
        let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let tr = t.transpose(0, 1).unwrap();
        assert!(!tr.is_contiguous());
        assert_eq!(tr.get_f32(&[2, 1]).unwrap(), 6.0);
        let c = tr.contiguous().unwrap();
        assert_eq!(c.as_f32_slice().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let bias = Tensor::from_f32(&[10.0, 20.0, 30.0], [1, 3]).unwrap();
        let sum_t = add(&t, &bias).unwrap();
        assert_eq!(
            sum_t.as_f32_slice().unwrap(),
            &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
        );
    }

    #[test]
    fn gemv_gemm_and_batched_gemm() {
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
        let b = Tensor::from_f32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2]).unwrap();
        let c = gemm(&a, &b).unwrap();
        assert_eq!(c.as_f32_slice().unwrap(), &[58.0, 64.0, 139.0, 154.0]);

        let x = Tensor::from_f32(&[1.0, 0.5, -1.0], [3]).unwrap();
        let y = gemv(&a, &x).unwrap();
        assert_eq!(y.as_f32_slice().unwrap(), &[-1.0, 0.5]);

        let ba = a.reshape([1, 2, 3]).unwrap();
        let bb = b.reshape([1, 3, 2]).unwrap();
        let bc = batched_gemm(&ba, &bb).unwrap();
        assert_eq!(bc.as_f32_slice().unwrap(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn nn_ops_numerical_stability() {
        // Large logits softmax must not overflow to NaN
        let logits = Tensor::from_f32(&[1000.0, 1001.0, 999.0], [3]).unwrap();
        let probs = softmax_last_dim(&logits).unwrap();
        assert!(!probs.has_non_finite().unwrap());
        let p_sum: f32 = probs.as_f32_slice().unwrap().iter().sum();
        assert!((p_sum - 1.0).abs() < 1e-6);

        let lsm = log_softmax_last_dim(&logits).unwrap();
        assert!(!lsm.has_non_finite().unwrap());

        let x = Tensor::from_f32(&[3.0, 4.0], [2]).unwrap();
        let w = Tensor::from_f32(&[1.0, 2.0], [2]).unwrap();
        let rn = rmsnorm(&x, &w, 1e-6).unwrap();
        let rms = ((9.0f32 + 16.0) / 2.0 + 1e-6).sqrt();
        assert!((rn.as_f32_slice().unwrap()[0] - 3.0 / rms).abs() < 1e-5);
        assert!((rn.as_f32_slice().unwrap()[1] - 8.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn concat_split_gather_scatter_embedding() {
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let b = Tensor::from_f32(&[5.0, 6.0], [1, 2]).unwrap();
        let cat = concat(&[&a, &b], 0).unwrap();
        assert_eq!(cat.shape().dims(), &[3, 2]);
        assert_eq!(cat.as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let parts = split(&cat, 0, &[1, 2]).unwrap();
        assert_eq!(parts[0].to_vec_f32().unwrap(), vec![1.0, 2.0]);
        assert_eq!(parts[1].to_vec_f32().unwrap(), vec![3.0, 4.0, 5.0, 6.0]);

        let emb = embedding(&cat, &[2, 0]).unwrap();
        assert_eq!(emb.as_f32_slice().unwrap(), &[5.0, 6.0, 1.0, 2.0]);

        let patch = Tensor::from_f32(&[9.0, 9.0], [1, 2]).unwrap();
        let sc = scatter(&cat, 0, &[1], &patch).unwrap();
        assert_eq!(sc.as_f32_slice().unwrap(), &[1.0, 2.0, 9.0, 9.0, 5.0, 6.0]);
    }
}
