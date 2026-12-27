//! Complete forward and reverse-mode backward operator suite (`ns-autograd::ops`).

use ns_core::RopeStyle;

use crate::tape::{
    AutogradError, BackwardContext, GradTensor, GradientStore, Operation, SavedTensor, TensorId,
};

// =========================================================================
// Shape & Broadcasting Helpers
// =========================================================================

pub fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, AutogradError> {
    let nd = a.len().max(b.len());
    let mut out = vec![1usize; nd];
    for i in 0..nd {
        let da = if i + a.len() >= nd {
            a[i + a.len() - nd]
        } else {
            1
        };
        let db = if i + b.len() >= nd {
            b[i + b.len() - nd]
        } else {
            1
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return Err(AutogradError::ShapeMismatch(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        }
    }
    Ok(out)
}

fn broadcast_strides(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let nd = out_shape.len();
    let in_strides = row_major_strides(in_shape);
    let mut b_strides = vec![0usize; nd];
    let pad = nd - in_shape.len();
    for i in 0..in_shape.len() {
        if in_shape[i] == out_shape[pad + i] && in_shape[i] != 1 {
            b_strides[pad + i] = in_strides[i];
        } else {
            b_strides[pad + i] = 0;
        }
    }
    b_strides
}

/// Sum-reduces `grad` of shape `out_shape` back down to `target_shape` (exact adjoint of N-D broadcasting).
pub fn unbroadcast(grad: &[f32], out_shape: &[usize], target_shape: &[usize]) -> Vec<f32> {
    if out_shape == target_shape {
        return grad.to_vec();
    }
    let out_numel: usize = out_shape.iter().product();
    let target_numel: usize = target_shape.iter().product();
    let mut out = vec![0.0f32; target_numel];
    let b_strides = broadcast_strides(target_shape, out_shape);
    let nd = out_shape.len();
    let mut coords = vec![0usize; nd];
    for &gv in grad.iter().take(out_numel) {
        let mut t_idx = 0usize;
        for d in 0..nd {
            t_idx += coords[d] * b_strides[d];
        }
        out[t_idx] += gv;
        for d in (0..nd).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    out
}

fn binary_broadcast_forward<F>(
    a: &GradTensor,
    b: &GradTensor,
    f: F,
) -> Result<(Vec<usize>, Vec<f32>), AutogradError>
where
    F: Fn(f32, f32) -> f32,
{
    let sa = a.shape();
    let sb = b.shape();
    let out_shape = broadcast_shape(&sa, &sb)?;
    let out_numel: usize = out_shape.iter().product();
    let da = a.data_vec();
    let db = b.data_vec();
    if sa == sb {
        let out: Vec<f32> = da.iter().zip(&db).map(|(&x, &y)| f(x, y)).collect();
        return Ok((out_shape, out));
    }
    let st_a = broadcast_strides(&sa, &out_shape);
    let st_b = broadcast_strides(&sb, &out_shape);
    let nd = out_shape.len();
    let mut coords = vec![0usize; nd];
    let mut out = vec![0.0f32; out_numel];
    for slot in &mut out {
        let mut ia = 0usize;
        let mut ib = 0usize;
        for d in 0..nd {
            ia += coords[d] * st_a[d];
            ib += coords[d] * st_b[d];
        }
        *slot = f(da[ia], db[ib]);
        for d in (0..nd).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok((out_shape, out))
}

fn permute_data(data: &[f32], shape: &[usize], axes: &[usize]) -> (Vec<usize>, Vec<f32>) {
    let nd = shape.len();
    let out_shape: Vec<usize> = axes.iter().map(|&ax| shape[ax]).collect();
    let in_strides = row_major_strides(shape);
    let out_numel: usize = out_shape.iter().product();
    let mut out = vec![0.0f32; out_numel];
    let mut coords = vec![0usize; nd];
    for slot in &mut out {
        let mut in_idx = 0usize;
        for d in 0..nd {
            in_idx += coords[d] * in_strides[axes[d]];
        }
        *slot = data[in_idx];
        for d in (0..nd).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    (out_shape, out)
}

fn matmul_2d(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let av = if trans_a {
                    a[kk * m + i]
                } else {
                    a[i * k + kk]
                };
                let bv = if trans_b {
                    b[j * k + kk]
                } else {
                    b[kk * n + j]
                };
                acc += f64::from(av) * f64::from(bv);
            }
            out[i * n + j] = acc as f32;
        }
    }
    out
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// =========================================================================
// Public Differentiable Forward Operations on GradTensor
// =========================================================================

impl GradTensor {
    // ---- Elementwise Arithmetic ----

    pub fn add(&self, other: &Self) -> Result<Self, AutogradError> {
        let (out_shape, out_data) = binary_broadcast_forward(self, other, |x, y| x + y)?;
        let op = Operation::Add {
            a_shape: self.shape(),
            b_shape: other.shape(),
        };
        Ok(self
            .graph
            .record_op(out_shape, out_data, &[self, other], op, vec![]))
    }

    pub fn residual_add(&self, other: &Self) -> Result<Self, AutogradError> {
        self.add(other)
    }

    pub fn sub(&self, other: &Self) -> Result<Self, AutogradError> {
        let (out_shape, out_data) = binary_broadcast_forward(self, other, |x, y| x - y)?;
        let op = Operation::Sub {
            a_shape: self.shape(),
            b_shape: other.shape(),
        };
        Ok(self
            .graph
            .record_op(out_shape, out_data, &[self, other], op, vec![]))
    }

    pub fn mul(&self, other: &Self) -> Result<Self, AutogradError> {
        let (out_shape, out_data) = binary_broadcast_forward(self, other, |x, y| x * y)?;
        let op = Operation::Mul {
            a_shape: self.shape(),
            b_shape: other.shape(),
        };
        let saved = vec![SavedTensor::capture(self), SavedTensor::capture(other)];
        Ok(self
            .graph
            .record_op(out_shape, out_data, &[self, other], op, saved))
    }

    pub fn div(&self, other: &Self) -> Result<Self, AutogradError> {
        let (out_shape, out_data) = binary_broadcast_forward(self, other, |x, y| x / y)?;
        let op = Operation::Div {
            a_shape: self.shape(),
            b_shape: other.shape(),
        };
        let saved = vec![SavedTensor::capture(self), SavedTensor::capture(other)];
        Ok(self
            .graph
            .record_op(out_shape, out_data, &[self, other], op, saved))
    }

    #[must_use]
    pub fn neg(&self) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(|x| -x).collect();
        self.graph
            .record_op(self.shape(), out_data, &[self], Operation::Neg, vec![])
    }

    #[must_use]
    pub fn scale(&self, alpha: f32) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(|x| x * alpha).collect();
        self.graph.record_op(
            self.shape(),
            out_data,
            &[self],
            Operation::Scale(alpha),
            vec![],
        )
    }

    #[must_use]
    pub fn add_scalar(&self, c: f32) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(|x| x + c).collect();
        self.graph.record_op(
            self.shape(),
            out_data,
            &[self],
            Operation::AddScalar(c),
            vec![],
        )
    }

    #[must_use]
    pub fn exp(&self) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(f32::exp).collect();
        let out = self
            .graph
            .record_op(self.shape(), out_data, &[self], Operation::Exp, vec![]);
        // Save output for backward: d(exp(x))/dx = exp(x)
        if let Some(nid) = out.node {
            let mut inner = self.graph.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.nodes[nid.0].saved.push(SavedTensor::capture(&out));
        }
        out
    }

    #[must_use]
    pub fn log(&self) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(f32::ln).collect();
        let saved = vec![SavedTensor::capture(self)];
        self.graph
            .record_op(self.shape(), out_data, &[self], Operation::Log, saved)
    }

    #[must_use]
    pub fn pow_scalar(&self, p: f32) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(|x| x.powf(p)).collect();
        let saved = vec![SavedTensor::capture(self)];
        self.graph.record_op(
            self.shape(),
            out_data,
            &[self],
            Operation::PowScalar(p),
            saved,
        )
    }

    #[must_use]
    pub fn sqrt(&self) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(f32::sqrt).collect();
        let out = self
            .graph
            .record_op(self.shape(), out_data, &[self], Operation::Sqrt, vec![]);
        if let Some(nid) = out.node {
            let mut inner = self.graph.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.nodes[nid.0].saved.push(SavedTensor::capture(&out));
        }
        out
    }

    #[must_use]
    pub fn rsqrt(&self) -> Self {
        let out_data: Vec<f32> = self
            .data_vec()
            .into_iter()
            .map(|x| 1.0 / x.sqrt())
            .collect();
        let out = self
            .graph
            .record_op(self.shape(), out_data, &[self], Operation::Rsqrt, vec![]);
        if let Some(nid) = out.node {
            let mut inner = self.graph.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.nodes[nid.0].saved.push(SavedTensor::capture(&out));
        }
        out
    }

    // ---- Reductions ----

    #[must_use]
    pub fn sum_all(&self) -> Self {
        let s: f64 = self.data_vec().iter().map(|&v| f64::from(v)).sum();
        self.graph.record_op(
            vec![1],
            vec![s as f32],
            &[self],
            Operation::SumAll {
                in_shape: self.shape(),
            },
            vec![],
        )
    }

    #[must_use]
    pub fn mean_all(&self) -> Self {
        let d = self.data_vec();
        let s: f64 = d.iter().map(|&v| f64::from(v)).sum();
        let m = (s / (d.len().max(1) as f64)) as f32;
        self.graph.record_op(
            vec![1],
            vec![m],
            &[self],
            Operation::MeanAll {
                in_shape: self.shape(),
            },
            vec![],
        )
    }

    pub fn sum_dim(&self, dim: usize, keepdim: bool) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "sum_dim dim={dim} out of range for shape {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let mut out_data = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f64;
                for k in 0..dim_len {
                    acc += f64::from(data[(o * dim_len + k) * inner + i]);
                }
                out_data[o * inner + i] = acc as f32;
            }
        }
        let mut out_shape = shape.clone();
        if keepdim {
            out_shape[dim] = 1;
        } else {
            out_shape.remove(dim);
            if out_shape.is_empty() {
                out_shape.push(1);
            }
        }
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::SumDim {
                in_shape: shape,
                dim,
                keepdim,
            },
            vec![],
        ))
    }

    pub fn mean_dim(&self, dim: usize, keepdim: bool) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "mean_dim dim={dim} out of range for shape {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let inv = 1.0f64 / (dim_len.max(1) as f64);
        let mut out_data = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0f64;
                for k in 0..dim_len {
                    acc += f64::from(data[(o * dim_len + k) * inner + i]);
                }
                out_data[o * inner + i] = (acc * inv) as f32;
            }
        }
        let mut out_shape = shape.clone();
        if keepdim {
            out_shape[dim] = 1;
        } else {
            out_shape.remove(dim);
            if out_shape.is_empty() {
                out_shape.push(1);
            }
        }
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::MeanDim {
                in_shape: shape,
                dim,
                keepdim,
            },
            vec![],
        ))
    }

    pub fn var_dim(
        &self,
        dim: usize,
        unbiased: bool,
        keepdim: bool,
    ) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "var_dim dim={dim} out of range for shape {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let denom = if unbiased {
            (dim_len.saturating_sub(1)).max(1) as f64
        } else {
            dim_len.max(1) as f64
        };
        let mut out_data = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut mean = 0.0f64;
                for k in 0..dim_len {
                    mean += f64::from(data[(o * dim_len + k) * inner + i]);
                }
                mean /= dim_len as f64;
                let mut v = 0.0f64;
                for k in 0..dim_len {
                    let d = f64::from(data[(o * dim_len + k) * inner + i]) - mean;
                    v += d * d;
                }
                out_data[o * inner + i] = (v / denom) as f32;
            }
        }
        let mut out_shape = shape.clone();
        if keepdim {
            out_shape[dim] = 1;
        } else {
            out_shape.remove(dim);
            if out_shape.is_empty() {
                out_shape.push(1);
            }
        }
        let saved = vec![SavedTensor::capture(self)];
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::VarDim {
                in_shape: shape,
                dim,
                unbiased,
                keepdim,
            },
            saved,
        ))
    }

    /// Max reduction along `dim` (first-occurrence argmax subgradient semantics).
    pub fn max_dim(&self, dim: usize, keepdim: bool) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() || shape[dim] == 0 {
            return Err(AutogradError::InvalidArgument(format!(
                "max_dim dim={dim} invalid for shape {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let mut out_data = vec![0.0f32; outer * inner];
        let mut argmax = vec![0usize; outer * inner];
        for o in 0..outer {
            for i in 0..inner {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_k = 0usize;
                for k in 0..dim_len {
                    let v = data[(o * dim_len + k) * inner + i];
                    if v > best_v {
                        best_v = v;
                        best_k = k;
                    }
                }
                out_data[o * inner + i] = best_v;
                argmax[o * inner + i] = best_k;
            }
        }
        let mut out_shape = shape.clone();
        if keepdim {
            out_shape[dim] = 1;
        } else {
            out_shape.remove(dim);
            if out_shape.is_empty() {
                out_shape.push(1);
            }
        }
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::MaxDim {
                in_shape: shape,
                dim,
                argmax,
                keepdim,
            },
            vec![],
        ))
    }

    // ---- Shape / Structural Ops ----

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, AutogradError> {
        let old_numel = self.numel();
        let new_numel: usize = new_shape.iter().product();
        if old_numel != new_numel {
            return Err(AutogradError::ShapeMismatch(format!(
                "cannot reshape {:?} ({old_numel}) to {:?} ({new_numel})",
                self.shape(),
                new_shape
            )));
        }
        Ok(self.graph.record_op(
            new_shape,
            self.data_vec(),
            &[self],
            Operation::Reshape {
                in_shape: self.shape(),
            },
            vec![],
        ))
    }

    pub fn view(&self, new_shape: Vec<usize>) -> Result<Self, AutogradError> {
        self.reshape(new_shape)
    }

    #[must_use]
    pub fn contiguous(&self) -> Self {
        self.graph.record_op(
            self.shape(),
            self.data_vec(),
            &[self],
            Operation::Reshape {
                in_shape: self.shape(),
            },
            vec![],
        )
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim0 >= shape.len() || dim1 >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "transpose({dim0}, {dim1}) out of range for shape {shape:?}"
            )));
        }
        let mut axes: Vec<usize> = (0..shape.len()).collect();
        axes.swap(dim0, dim1);
        let (out_shape, out_data) = permute_data(&self.data_vec(), &shape, &axes);
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::Transpose {
                in_shape: shape,
                dim0,
                dim1,
            },
            vec![],
        ))
    }

    pub fn permute(&self, axes: Vec<usize>) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if axes.len() != shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "permute axes {axes:?} length mismatch for {shape:?}"
            )));
        }
        let mut seen = vec![false; shape.len()];
        for &a in &axes {
            if a >= shape.len() || seen[a] {
                return Err(AutogradError::InvalidArgument(format!(
                    "invalid permute axes {axes:?}"
                )));
            }
            seen[a] = true;
        }
        let (out_shape, out_data) = permute_data(&self.data_vec(), &shape, &axes);
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::Permute {
                in_shape: shape,
                axes,
            },
            vec![],
        ))
    }

    pub fn slice(&self, dim: usize, start: usize, end: usize) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() || start > end || end > shape[dim] {
            return Err(AutogradError::InvalidArgument(format!(
                "slice dim={dim} [{start}..{end}] invalid for {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let new_len = end - start;
        let mut out_data = Vec::with_capacity(outer * new_len * inner);
        for o in 0..outer {
            for k in start..end {
                let off = (o * dim_len + k) * inner;
                out_data.extend_from_slice(&data[off..off + inner]);
            }
        }
        let mut out_shape = shape.clone();
        out_shape[dim] = new_len;
        Ok(self.graph.record_op(
            out_shape,
            out_data,
            &[self],
            Operation::Slice {
                in_shape: shape,
                dim,
                start,
                end,
            },
            vec![],
        ))
    }

    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self, AutogradError> {
        self.slice(dim, start, start + len)
    }

    pub fn split(&self, sizes: &[usize], dim: usize) -> Result<Vec<Self>, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "split dim={dim} out of range for {shape:?}"
            )));
        }
        let total: usize = sizes.iter().sum();
        if total != shape[dim] {
            return Err(AutogradError::ShapeMismatch(format!(
                "split sizes {sizes:?} sum to {total} != dim len {}",
                shape[dim]
            )));
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut cur = 0usize;
        for &sz in sizes {
            out.push(self.slice(dim, cur, cur + sz)?);
            cur += sz;
        }
        Ok(out)
    }

    pub fn concat(tensors: &[&Self], dim: usize) -> Result<Self, AutogradError> {
        if tensors.is_empty() {
            return Err(AutogradError::InvalidArgument(
                "concat requires >= 1 tensor".into(),
            ));
        }
        let base_shape = tensors[0].shape();
        if dim >= base_shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "concat dim={dim} out of range for {base_shape:?}"
            )));
        }
        let mut in_shapes = Vec::with_capacity(tensors.len());
        let mut total_dim = 0usize;
        for t in tensors {
            let s = t.shape();
            if s.len() != base_shape.len() {
                return Err(AutogradError::ShapeMismatch(format!(
                    "concat rank mismatch: {s:?} vs {base_shape:?}"
                )));
            }
            for (i, (&a, &b)) in s.iter().zip(&base_shape).enumerate() {
                if i != dim && a != b {
                    return Err(AutogradError::ShapeMismatch(format!(
                        "concat dim {i} mismatch: {a} vs {b}"
                    )));
                }
            }
            total_dim += s[dim];
            in_shapes.push(s);
        }
        let outer: usize = base_shape[..dim].iter().product();
        let inner: usize = base_shape[dim + 1..].iter().product();
        let datas: Vec<Vec<f32>> = tensors.iter().map(|t| t.data_vec()).collect();
        let mut out_data = Vec::with_capacity(outer * total_dim * inner);
        for o in 0..outer {
            for (ti, d) in datas.iter().enumerate() {
                let dl = in_shapes[ti][dim];
                let off = o * dl * inner;
                out_data.extend_from_slice(&d[off..off + dl * inner]);
            }
        }
        let mut out_shape = base_shape;
        out_shape[dim] = total_dim;
        Ok(tensors[0].graph.record_op(
            out_shape,
            out_data,
            tensors,
            Operation::Concat { in_shapes, dim },
            vec![],
        ))
    }

    pub fn broadcast_to(&self, target_shape: Vec<usize>) -> Result<Self, AutogradError> {
        let in_shape = self.shape();
        let bshape = broadcast_shape(&in_shape, &target_shape)?;
        if bshape != target_shape {
            return Err(AutogradError::ShapeMismatch(format!(
                "cannot broadcast {in_shape:?} to {target_shape:?}"
            )));
        }
        let data = self.data_vec();
        let st = broadcast_strides(&in_shape, &target_shape);
        let nd = target_shape.len();
        let out_numel: usize = target_shape.iter().product();
        let mut out = vec![0.0f32; out_numel];
        let mut coords = vec![0usize; nd];
        for slot in &mut out {
            let mut idx = 0usize;
            for d in 0..nd {
                idx += coords[d] * st[d];
            }
            *slot = data[idx];
            for d in (0..nd).rev() {
                coords[d] += 1;
                if coords[d] < target_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(self.graph.record_op(
            target_shape,
            out,
            &[self],
            Operation::Broadcast { in_shape },
            vec![],
        ))
    }

    // ---- Linear Algebra & Indexing ----

    pub fn dot(&self, other: &Self) -> Result<Self, AutogradError> {
        let a = self.data_vec();
        let b = other.data_vec();
        if a.len() != b.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "dot length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        let val: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let saved = vec![SavedTensor::capture(self), SavedTensor::capture(other)];
        Ok(self.graph.record_op(
            vec![1],
            vec![val as f32],
            &[self, other],
            Operation::Dot,
            saved,
        ))
    }

    /// 2D or Batched N-D MatMul: `[*B, M, K] @ [*B, K, N] -> [*B, M, N]` (with batch broadcasting).
    pub fn matmul(&self, other: &Self) -> Result<Self, AutogradError> {
        let sa = self.shape();
        let sb = other.shape();
        if sa.len() < 2 || sb.len() < 2 {
            return Err(AutogradError::ShapeMismatch(format!(
                "matmul requires rank >= 2, got {sa:?} and {sb:?}"
            )));
        }
        let m = sa[sa.len() - 2];
        let k = sa[sa.len() - 1];
        let k2 = sb[sb.len() - 2];
        let n = sb[sb.len() - 1];
        if k != k2 {
            return Err(AutogradError::ShapeMismatch(format!(
                "matmul inner dim mismatch: {sa:?} vs {sb:?}"
            )));
        }
        let batch_a = &sa[..sa.len() - 2];
        let batch_b = &sb[..sb.len() - 2];
        let batch_out = broadcast_shape(batch_a, batch_b)?;
        let n_batches: usize = batch_out.iter().product::<usize>().max(1);
        let st_a = broadcast_strides(batch_a, &batch_out);
        let st_b = broadcast_strides(batch_b, &batch_out);
        let da = self.data_vec();
        let db = other.data_vec();
        let mut out = vec![0.0f32; n_batches * m * n];
        let mut coords = vec![0usize; batch_out.len()];
        for b_idx in 0..n_batches {
            let mut ba = 0usize;
            let mut bb = 0usize;
            for d in 0..batch_out.len() {
                ba += coords[d] * st_a[d];
                bb += coords[d] * st_b[d];
            }
            let c_slice = matmul_2d(
                &da[ba * m * k..(ba + 1) * m * k],
                &db[bb * k * n..(bb + 1) * k * n],
                m,
                n,
                k,
                false,
                false,
            );
            out[b_idx * m * n..(b_idx + 1) * m * n].copy_from_slice(&c_slice);
            for d in (0..batch_out.len()).rev() {
                coords[d] += 1;
                if coords[d] < batch_out[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        let mut out_shape = batch_out;
        out_shape.push(m);
        out_shape.push(n);
        let saved = vec![SavedTensor::capture(self), SavedTensor::capture(other)];
        Ok(self.graph.record_op(
            out_shape,
            out,
            &[self, other],
            Operation::MatMul {
                a_shape: sa,
                b_shape: sb,
            },
            saved,
        ))
    }

    /// Affine linear layer `Y = X @ W^T + bias` (`X: [..., in_f]`, `W: [out_f, in_f]`, optional `bias: [out_f]`).
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Result<Self, AutogradError> {
        let sx = self.shape();
        let sw = weight.shape();
        if sx.is_empty() || sw.len() != 2 {
            return Err(AutogradError::ShapeMismatch(format!(
                "linear expects X rank>=1 and W rank==2, got {sx:?} and {sw:?}"
            )));
        }
        let in_f = *sx.last().unwrap();
        let (out_f, w_in) = (sw[0], sw[1]);
        if in_f != w_in {
            return Err(AutogradError::ShapeMismatch(format!(
                "linear in_features mismatch: X={in_f} vs W={w_in}"
            )));
        }
        let rows: usize = sx[..sx.len() - 1].iter().product::<usize>().max(1);
        let dx = self.data_vec();
        let dw = weight.data_vec();
        let mut out = matmul_2d(&dx, &dw, rows, out_f, in_f, false, true);
        let mut inputs = vec![self, weight];
        let mut saved = vec![SavedTensor::capture(self), SavedTensor::capture(weight)];
        if let Some(b) = bias {
            let db = b.data_vec();
            if db.len() != out_f {
                return Err(AutogradError::ShapeMismatch(format!(
                    "linear bias len {} != out_features {out_f}",
                    db.len()
                )));
            }
            for r in 0..rows {
                for j in 0..out_f {
                    out[r * out_f + j] += db[j];
                }
            }
            inputs.push(b);
            saved.push(SavedTensor::capture(b));
        }
        let mut out_shape = sx[..sx.len() - 1].to_vec();
        out_shape.push(out_f);
        Ok(self.graph.record_op(
            out_shape,
            out,
            &inputs,
            Operation::Linear {
                x_shape: sx,
                w_shape: sw,
                has_bias: bias.is_some(),
            },
            saved,
        ))
    }

    /// Embedding lookup (`table: [V, D]`, `indices` with arbitrary shape `idx_shape` -> `[...idx_shape, D]`).
    /// Backward uses scatter-add, correctly handling repeated token IDs!
    pub fn embedding(
        table: &Self,
        idx_shape: &[usize],
        indices: &[usize],
    ) -> Result<Self, AutogradError> {
        let st = table.shape();
        if st.len() != 2 {
            return Err(AutogradError::ShapeMismatch(format!(
                "embedding table must be 2D [V, D], got {st:?}"
            )));
        }
        let (vocab, d) = (st[0], st[1]);
        let expected_idx: usize = idx_shape.iter().product();
        if expected_idx != indices.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "embedding idx_shape {idx_shape:?} expects {expected_idx} indices, got {}",
                indices.len()
            )));
        }
        let dt = table.data_vec();
        let mut out = Vec::with_capacity(indices.len() * d);
        for &id in indices {
            if id >= vocab {
                return Err(AutogradError::InvalidArgument(format!(
                    "embedding index {id} out of bounds for vocab {vocab}"
                )));
            }
            out.extend_from_slice(&dt[id * d..(id + 1) * d]);
        }
        let mut out_shape = idx_shape.to_vec();
        out_shape.push(d);
        Ok(table.graph.record_op(
            out_shape,
            out,
            &[table],
            Operation::Embedding {
                vocab_size: vocab,
                d_model: d,
                indices: indices.to_vec(),
            },
            vec![],
        ))
    }

    /// `torch.gather`-style indexed gather along `dim`.
    pub fn gather(
        &self,
        dim: usize,
        idx_shape: &[usize],
        indices: &[usize],
    ) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() || idx_shape.len() != shape.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "gather dim={dim} invalid for input {shape:?} and idx {idx_shape:?}"
            )));
        }
        let data = self.data_vec();
        let in_strides = row_major_strides(&shape);
        let nd = shape.len();
        let out_numel: usize = idx_shape.iter().product();
        let mut out = vec![0.0f32; out_numel];
        let mut coords = vec![0usize; nd];
        for (flat, &idx_val) in indices.iter().enumerate().take(out_numel) {
            if idx_val >= shape[dim] {
                return Err(AutogradError::InvalidArgument(format!(
                    "gather index {idx_val} >= dim len {}",
                    shape[dim]
                )));
            }
            let mut src_flat = 0usize;
            for d in 0..nd {
                let c = if d == dim { idx_val } else { coords[d] };
                src_flat += c * in_strides[d];
            }
            out[flat] = data[src_flat];
            for d in (0..nd).rev() {
                coords[d] += 1;
                if coords[d] < idx_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(self.graph.record_op(
            idx_shape.to_vec(),
            out,
            &[self],
            Operation::Gather {
                in_shape: shape,
                dim,
                indices: indices.to_vec(),
                out_shape: idx_shape.to_vec(),
            },
            vec![],
        ))
    }

    /// Out-of-place `scatter_add` along `dim`: returns `self` with `src` added at `indices`.
    pub fn scatter_add(
        &self,
        dim: usize,
        indices: &[usize],
        src: &Self,
    ) -> Result<Self, AutogradError> {
        let shape = self.shape();
        let src_shape = src.shape();
        if dim >= shape.len() || src_shape.len() != shape.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "scatter_add dim={dim} invalid for {shape:?} and src {src_shape:?}"
            )));
        }
        let mut out = self.data_vec();
        let ds = src.data_vec();
        let out_strides = row_major_strides(&shape);
        let nd = shape.len();
        let src_numel = ds.len();
        let mut coords = vec![0usize; nd];
        for (flat, &idx_val) in indices.iter().enumerate().take(src_numel) {
            if idx_val >= shape[dim] {
                return Err(AutogradError::InvalidArgument(format!(
                    "scatter_add index {idx_val} >= dim len {}",
                    shape[dim]
                )));
            }
            let mut dst_flat = 0usize;
            for d in 0..nd {
                let c = if d == dim { idx_val } else { coords[d] };
                dst_flat += c * out_strides[d];
            }
            out[dst_flat] += ds[flat];
            for d in (0..nd).rev() {
                coords[d] += 1;
                if coords[d] < src_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(self.graph.record_op(
            shape,
            out,
            &[self, src],
            Operation::ScatterAdd {
                dim,
                indices: indices.to_vec(),
                src_shape,
            },
            vec![],
        ))
    }

    // ---- Neural Network Operations ----

    pub fn softmax(&self, dim: usize) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "softmax dim={dim} out of range for {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let mut out_data = vec![0.0f32; data.len()];
        for o in 0..outer {
            for i in 0..inner {
                let mut mx = f32::NEG_INFINITY;
                for k in 0..dim_len {
                    mx = mx.max(data[(o * dim_len + k) * inner + i]);
                }
                let mut sum = 0.0f64;
                for k in 0..dim_len {
                    let e = (f64::from(data[(o * dim_len + k) * inner + i]) - f64::from(mx)).exp();
                    out_data[(o * dim_len + k) * inner + i] = e as f32;
                    sum += e;
                }
                let inv = (1.0 / sum) as f32;
                for k in 0..dim_len {
                    out_data[(o * dim_len + k) * inner + i] *= inv;
                }
            }
        }
        let out =
            self.graph
                .record_op(shape, out_data, &[self], Operation::Softmax { dim }, vec![]);
        if let Some(nid) = out.node {
            let mut inner = self.graph.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.nodes[nid.0].saved.push(SavedTensor::capture(&out));
        }
        Ok(out)
    }

    pub fn log_softmax(&self, dim: usize) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if dim >= shape.len() {
            return Err(AutogradError::InvalidArgument(format!(
                "log_softmax dim={dim} out of range for {shape:?}"
            )));
        }
        let data = self.data_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_len = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();
        let mut out_data = vec![0.0f32; data.len()];
        for o in 0..outer {
            for i in 0..inner {
                let mut mx = f32::NEG_INFINITY;
                for k in 0..dim_len {
                    mx = mx.max(data[(o * dim_len + k) * inner + i]);
                }
                let mut sum = 0.0f64;
                for k in 0..dim_len {
                    sum += (f64::from(data[(o * dim_len + k) * inner + i]) - f64::from(mx)).exp();
                }
                // Even F64 loses an O(1) normalizer next to large F32 logits.
                // Keep both terms in the max-shifted domain until the result.
                let log_sum = sum.ln();
                for k in 0..dim_len {
                    let idx = (o * dim_len + k) * inner + i;
                    out_data[idx] = ((f64::from(data[idx]) - f64::from(mx)) - log_sum) as f32;
                }
            }
        }
        let out = self.graph.record_op(
            shape,
            out_data,
            &[self],
            Operation::LogSoftmax { dim },
            vec![],
        );
        if let Some(nid) = out.node {
            let mut inner = self.graph.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.nodes[nid.0].saved.push(SavedTensor::capture(&out));
        }
        Ok(out)
    }

    /// Pre-norm RMSNorm along the last dimension (`x: [..., D]`, `weight: [D]`).
    pub fn rmsnorm(&self, weight: &Self, eps: f32) -> Result<Self, AutogradError> {
        let shape = self.shape();
        let d = *shape.last().unwrap_or(&0);
        if d == 0 || weight.shape() != [d] {
            return Err(AutogradError::ShapeMismatch(format!(
                "rmsnorm shape {shape:?} incompatible with weight {:?}",
                weight.shape()
            )));
        }
        let dx = self.data_vec();
        let dw = weight.data_vec();
        let rows = dx.len() / d;
        let mut out = vec![0.0f32; dx.len()];
        let mut rstd = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &dx[r * d..(r + 1) * d];
            let mean_sq: f64 = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (d as f64);
            let inv = (1.0 / (mean_sq + f64::from(eps)).sqrt()) as f32;
            rstd[r] = inv;
            for j in 0..d {
                out[r * d + j] = row[j] * inv * dw[j];
            }
        }
        let saved = vec![SavedTensor::capture(self), SavedTensor::capture(weight)];
        Ok(self.graph.record_op(
            shape,
            out,
            &[self, weight],
            Operation::RmsNorm { eps, rstd },
            saved,
        ))
    }

    /// Standard LayerNorm along the last dimension (`x: [..., D]`, `weight: [D]`, optional `bias: [D]`).
    pub fn layernorm(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        eps: f32,
    ) -> Result<Self, AutogradError> {
        let shape = self.shape();
        let d = *shape.last().unwrap_or(&0);
        if d == 0 || weight.shape() != [d] {
            return Err(AutogradError::ShapeMismatch(format!(
                "layernorm shape {shape:?} incompatible with weight {:?}",
                weight.shape()
            )));
        }
        let dx = self.data_vec();
        let dw = weight.data_vec();
        let db = bias.map(Self::data_vec);
        if let Some(ref b) = db
            && b.len() != d
        {
            return Err(AutogradError::ShapeMismatch(format!(
                "layernorm bias len {} != {d}",
                b.len()
            )));
        }
        let rows = dx.len() / d;
        let mut out = vec![0.0f32; dx.len()];
        let mut means = vec![0.0f32; rows];
        let mut rstds = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &dx[r * d..(r + 1) * d];
            let m = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (d as f64);
            let var = row
                .iter()
                .map(|&v| {
                    let df = f64::from(v) - m;
                    df * df
                })
                .sum::<f64>()
                / (d as f64);
            let inv = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
            means[r] = m as f32;
            rstds[r] = inv;
            for j in 0..d {
                let mut y = ((row[j] - means[r]) * inv) * dw[j];
                if let Some(ref b) = db {
                    y += b[j];
                }
                out[r * d + j] = y;
            }
        }
        let mut inputs = vec![self, weight];
        let mut saved = vec![SavedTensor::capture(self), SavedTensor::capture(weight)];
        if let Some(b) = bias {
            inputs.push(b);
            saved.push(SavedTensor::capture(b));
        }
        Ok(self.graph.record_op(
            shape,
            out,
            &inputs,
            Operation::LayerNorm {
                eps,
                mean: means,
                rstd: rstds,
                has_bias: bias.is_some(),
            },
            saved,
        ))
    }

    #[must_use]
    pub fn relu(&self) -> Self {
        let out_data: Vec<f32> = self.data_vec().into_iter().map(|x| x.max(0.0)).collect();
        let saved = vec![SavedTensor::capture(self)];
        self.graph
            .record_op(self.shape(), out_data, &[self], Operation::Relu, saved)
    }

    #[must_use]
    pub fn silu(&self) -> Self {
        let out_data: Vec<f32> = self
            .data_vec()
            .into_iter()
            .map(|x| x * sigmoid_f32(x))
            .collect();
        let saved = vec![SavedTensor::capture(self)];
        self.graph
            .record_op(self.shape(), out_data, &[self], Operation::Silu, saved)
    }

    /// Tanh-approximation GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    #[must_use]
    pub fn gelu(&self) -> Self {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        let out_data: Vec<f32> = self
            .data_vec()
            .into_iter()
            .map(|x| {
                let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            })
            .collect();
        let saved = vec![SavedTensor::capture(self)];
        self.graph
            .record_op(self.shape(), out_data, &[self], Operation::Gelu, saved)
    }

    /// Fused SwiGLU activation: `SiLU(gate) * up`.
    pub fn swiglu(gate: &Self, up: &Self) -> Result<Self, AutogradError> {
        if gate.shape() != up.shape() {
            return Err(AutogradError::ShapeMismatch(format!(
                "swiglu shape mismatch: {:?} vs {:?}",
                gate.shape(),
                up.shape()
            )));
        }
        let dg = gate.data_vec();
        let du = up.data_vec();
        let out: Vec<f32> = dg
            .iter()
            .zip(&du)
            .map(|(&g, &u)| g * sigmoid_f32(g) * u)
            .collect();
        let saved = vec![SavedTensor::capture(gate), SavedTensor::capture(up)];
        Ok(gate
            .graph
            .record_op(gate.shape(), out, &[gate, up], Operation::SwiGlu, saved))
    }

    /// Rotary Positional Embedding (`x: [B, H, S, Hd]`, `cos/sin: [S, Hd/2]`).
    pub fn apply_rope(
        &self,
        cos: &[f32],
        sin: &[f32],
        style: RopeStyle,
    ) -> Result<Self, AutogradError> {
        let shape = self.shape();
        if shape.len() != 4 {
            return Err(AutogradError::ShapeMismatch(format!(
                "apply_rope expects 4D [B, H, S, Hd], got {shape:?}"
            )));
        }
        let (bsz, n_heads, seq_len, hd) = (shape[0], shape[1], shape[2], shape[3]);
        let half = hd / 2;
        if cos.len() < seq_len * half || sin.len() < seq_len * half {
            return Err(AutogradError::ShapeMismatch(format!(
                "RoPE cos/sin too short ({}/{}) for seq={seq_len}, half={half}",
                cos.len(),
                sin.len()
            )));
        }
        let dx = self.data_vec();
        let mut out = vec![0.0f32; dx.len()];
        for b in 0..bsz {
            for h in 0..n_heads {
                for t in 0..seq_len {
                    let base = ((b * n_heads + h) * seq_len + t) * hd;
                    let c_row = &cos[t * half..(t + 1) * half];
                    let s_row = &sin[t * half..(t + 1) * half];
                    match style {
                        RopeStyle::HalfSplit => {
                            for i in 0..half {
                                let x1 = dx[base + i];
                                let x2 = dx[base + half + i];
                                out[base + i] = x1 * c_row[i] - x2 * s_row[i];
                                out[base + half + i] = x2 * c_row[i] + x1 * s_row[i];
                            }
                        }
                        RopeStyle::Interleaved => {
                            for i in 0..half {
                                let x1 = dx[base + 2 * i];
                                let x2 = dx[base + 2 * i + 1];
                                out[base + 2 * i] = x1 * c_row[i] - x2 * s_row[i];
                                out[base + 2 * i + 1] = x2 * c_row[i] + x1 * s_row[i];
                            }
                        }
                    }
                }
            }
        }
        Ok(self.graph.record_op(
            shape,
            out,
            &[self],
            Operation::RoPE {
                n_heads,
                head_dim: hd,
                cos: cos[..seq_len * half].to_vec(),
                sin: sin[..seq_len * half].to_vec(),
                style,
            },
            vec![],
        ))
    }

    /// Inverted Dropout with deterministic mask (or explicit mask for exact PyTorch parity!).
    pub fn dropout_with_mask(&self, p: f32, mask: Vec<u8>) -> Result<Self, AutogradError> {
        let dx = self.data_vec();
        if mask.len() != dx.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "dropout mask len {} != tensor numel {}",
                mask.len(),
                dx.len()
            )));
        }
        if p <= 0.0 {
            return Ok(self.contiguous());
        }
        if p >= 1.0 {
            return Ok(self.graph.record_op(
                self.shape(),
                vec![0.0; dx.len()],
                &[self],
                Operation::Dropout { scale: 0.0, mask },
                vec![],
            ));
        }
        let scale = 1.0 / (1.0 - p);
        let out: Vec<f32> = dx
            .iter()
            .zip(&mask)
            .map(|(&x, &m)| if m != 0 { x * scale } else { 0.0 })
            .collect();
        Ok(self.graph.record_op(
            self.shape(),
            out,
            &[self],
            Operation::Dropout { scale, mask },
            vec![],
        ))
    }

    /// Memory-efficient Online-Softmax Causal GQA Self-Attention (`q: [B, H, S, Hd]`, `k,v: [B, H_kv, S, Hd]`).
    /// Does not materialize the full `[B, H, S, S]` attention matrix. Backward normalizes
    /// one row at a time; it does not subtract an FP32 log-sum-exp from large logits.
    pub fn causal_gqa_attention(
        q: &Self,
        k: &Self,
        v: &Self,
        is_causal: bool,
    ) -> Result<Self, AutogradError> {
        let sq = q.shape();
        let sk = k.shape();
        let sv = v.shape();
        if sq.len() != 4 || sk.len() != 4 || sv.len() != 4 || sk != sv {
            return Err(AutogradError::ShapeMismatch(format!(
                "attention expects 4D q={sq:?}, k={sk:?}, v={sv:?}"
            )));
        }
        let (bsz, n_heads, seq_len, hd) = (sq[0], sq[1], sq[2], sq[3]);
        let n_kv_heads = sk[1];
        if n_heads == 0
            || n_kv_heads == 0
            || hd == 0
            || sk[0] != bsz
            || sk[2] != seq_len
            || sk[3] != hd
            || !n_heads.is_multiple_of(n_kv_heads)
        {
            return Err(AutogradError::ShapeMismatch(format!(
                "incompatible GQA dims q={sq:?}, k={sk:?}"
            )));
        }
        let kv_groups = n_heads / n_kv_heads;
        let scale = 1.0 / (hd as f64).sqrt();
        let dq = q.data_vec();
        let dk = k.data_vec();
        let dv = v.data_vec();

        let mut out = vec![0.0f32; bsz * n_heads * seq_len * hd];
        let mut lse = vec![0.0f32; bsz * n_heads * seq_len];

        for b in 0..bsz {
            for h in 0..n_heads {
                let kvh = h / kv_groups;
                for qi in 0..seq_len {
                    let q_off = ((b * n_heads + h) * seq_len + qi) * hd;
                    let q_row = &dq[q_off..q_off + hd];
                    let k_end = if is_causal { qi + 1 } else { seq_len };

                    // Online softmax pass (O(1) memory per query position!)
                    let mut m = f64::NEG_INFINITY;
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for kj in 0..k_end {
                        let k_off = ((b * n_kv_heads + kvh) * seq_len + kj) * hd;
                        let k_row = &dk[k_off..k_off + hd];
                        let v_row = &dv[k_off..k_off + hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                        }
                        let score = dot * scale;
                        let m_new = m.max(score);
                        let alpha = (m - m_new).exp();
                        let p = (score - m_new).exp();
                        l = l * alpha + p;
                        for d in 0..hd {
                            acc[d] = acc[d] * alpha + p * f64::from(v_row[d]);
                        }
                        m = m_new;
                    }
                    let inv_l = 1.0 / l.max(1e-30);
                    let o_off = q_off;
                    for d in 0..hd {
                        out[o_off + d] = (acc[d] * inv_l) as f32;
                    }
                    lse[(b * n_heads + h) * seq_len + qi] = (m + l.ln()) as f32;
                }
            }
        }

        let saved = vec![
            SavedTensor::capture(q),
            SavedTensor::capture(k),
            SavedTensor::capture(v),
        ];
        let out_t = q.graph.record_op(
            sq,
            out,
            &[q, k, v],
            Operation::CausalGqaAttention {
                bsz,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim: hd,
                is_causal,
                lse,
            },
            saved,
        );
        if let Some(nid) = out_t.node {
            let mut inner = q.graph.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.nodes[nid.0].saved.push(SavedTensor::capture(&out_t));
        }
        Ok(out_t)
    }

    /// Numerically stable Cross-Entropy Loss (`logits: [N, V]` or `[B, S, V]`, `targets: [N]`,
    /// `ignore_index = -100`, optional `label_smoothing`, mean or sum reduction).
    pub fn cross_entropy(
        logits: &Self,
        targets: &[i64],
        ignore_index: i64,
        label_smoothing: f32,
        sum_reduction: bool,
    ) -> Result<Self, AutogradError> {
        let shape = logits.shape();
        if shape.len() < 2 {
            return Err(AutogradError::ShapeMismatch(format!(
                "cross_entropy logits need rank >= 2, got {shape:?}"
            )));
        }
        let vocab = *shape.last().unwrap();
        if vocab == 0 {
            return Err(AutogradError::ShapeMismatch(
                "cross_entropy needs a nonempty vocabulary".into(),
            ));
        }
        let rows = logits.numel() / vocab;
        if targets.len() != rows {
            return Err(AutogradError::ShapeMismatch(format!(
                "cross_entropy targets len {} != rows {rows}",
                targets.len()
            )));
        }
        let dl = logits.data_vec();
        let eps = f64::from(label_smoothing.clamp(0.0, 0.999));
        let mut total_loss = 0.0f64;
        let mut valid_count = 0usize;

        for (r, &tgt) in targets.iter().enumerate() {
            if tgt == ignore_index {
                continue;
            }
            if tgt < 0 || (tgt as usize) >= vocab {
                return Err(AutogradError::InvalidArgument(format!(
                    "cross_entropy target {tgt} out of bounds [0, {vocab})"
                )));
            }
            let row = &dl[r * vocab..(r + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f64;
            for &v in row {
                sum_exp += (f64::from(v) - f64::from(mx)).exp();
            }
            let log_sum = sum_exp.ln();
            let log_p = |v: f32| (f64::from(v) - f64::from(mx)) - log_sum;
            let nll = -log_p(row[tgt as usize]);
            if eps > 0.0 {
                let mean_log_p = row.iter().copied().map(log_p).sum::<f64>() / (vocab as f64);
                total_loss += (1.0 - eps) * nll - eps * mean_log_p;
            } else {
                total_loss += nll;
            }
            valid_count += 1;
        }

        let divisor = if sum_reduction {
            1.0f32
        } else {
            valid_count.max(1) as f32
        };
        let loss_val = if valid_count == 0 {
            0.0f32
        } else {
            (total_loss / f64::from(divisor)) as f32
        };

        let saved = vec![SavedTensor::capture(logits)];
        Ok(logits.graph.record_op(
            vec![1],
            vec![loss_val],
            &[logits],
            Operation::CrossEntropy {
                vocab_size: vocab,
                targets: targets.to_vec(),
                ignore_index,
                label_smoothing,
                valid_count,
                divisor,
            },
            saved,
        ))
    }
}

// =========================================================================
// Reverse-Mode Backward Dispatcher
// =========================================================================

pub(crate) fn eval_backward(
    op: &Operation,
    inputs: &[(TensorId, bool)],
    ctx: &BackwardContext<'_>,
    store: &mut GradientStore,
) -> Result<(), AutogradError> {
    let dy = ctx.grad_output;
    let out_shape = ctx.output_shape;

    match op {
        Operation::Add { a_shape, b_shape } => {
            if inputs[0].1 {
                let ga = unbroadcast(dy, out_shape, a_shape);
                store.add_grad(inputs[0].0, a_shape, &ga);
            }
            if inputs[1].1 {
                let gb = unbroadcast(dy, out_shape, b_shape);
                store.add_grad(inputs[1].0, b_shape, &gb);
            }
        }
        Operation::Sub { a_shape, b_shape } => {
            if inputs[0].1 {
                let ga = unbroadcast(dy, out_shape, a_shape);
                store.add_grad(inputs[0].0, a_shape, &ga);
            }
            if inputs[1].1 {
                let neg_dy: Vec<f32> = dy.iter().map(|&v| -v).collect();
                let gb = unbroadcast(&neg_dy, out_shape, b_shape);
                store.add_grad(inputs[1].0, b_shape, &gb);
            }
        }
        Operation::Mul { a_shape, b_shape } => {
            let a = ctx.saved[0].read_verified()?;
            let b = ctx.saved[1].read_verified()?;
            let st_a = broadcast_strides(a_shape, out_shape);
            let st_b = broadcast_strides(b_shape, out_shape);
            let nd = out_shape.len();
            if inputs[0].1 {
                let mut raw = vec![0.0f32; dy.len()];
                let mut coords = vec![0usize; nd];
                for (flat, &g) in dy.iter().enumerate() {
                    let mut ib = 0usize;
                    for d in 0..nd {
                        ib += coords[d] * st_b[d];
                    }
                    raw[flat] = g * b[ib];
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        if coords[d] < out_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                let ga = unbroadcast(&raw, out_shape, a_shape);
                store.add_grad(inputs[0].0, a_shape, &ga);
            }
            if inputs[1].1 {
                let mut raw = vec![0.0f32; dy.len()];
                let mut coords = vec![0usize; nd];
                for (flat, &g) in dy.iter().enumerate() {
                    let mut ia = 0usize;
                    for d in 0..nd {
                        ia += coords[d] * st_a[d];
                    }
                    raw[flat] = g * a[ia];
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        if coords[d] < out_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                let gb = unbroadcast(&raw, out_shape, b_shape);
                store.add_grad(inputs[1].0, b_shape, &gb);
            }
        }
        Operation::Div { a_shape, b_shape } => {
            let a = ctx.saved[0].read_verified()?;
            let b = ctx.saved[1].read_verified()?;
            let st_a = broadcast_strides(a_shape, out_shape);
            let st_b = broadcast_strides(b_shape, out_shape);
            let nd = out_shape.len();
            if inputs[0].1 {
                let mut raw = vec![0.0f32; dy.len()];
                let mut coords = vec![0usize; nd];
                for (flat, &g) in dy.iter().enumerate() {
                    let mut ib = 0usize;
                    for d in 0..nd {
                        ib += coords[d] * st_b[d];
                    }
                    raw[flat] = g / b[ib];
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        if coords[d] < out_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                let ga = unbroadcast(&raw, out_shape, a_shape);
                store.add_grad(inputs[0].0, a_shape, &ga);
            }
            if inputs[1].1 {
                let mut raw = vec![0.0f32; dy.len()];
                let mut coords = vec![0usize; nd];
                for (flat, &g) in dy.iter().enumerate() {
                    let mut ia = 0usize;
                    let mut ib = 0usize;
                    for d in 0..nd {
                        ia += coords[d] * st_a[d];
                        ib += coords[d] * st_b[d];
                    }
                    raw[flat] = -g * a[ia] / (b[ib] * b[ib]);
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        if coords[d] < out_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                let gb = unbroadcast(&raw, out_shape, b_shape);
                store.add_grad(inputs[1].0, b_shape, &gb);
            }
        }
        Operation::Neg => {
            if inputs[0].1 {
                let g: Vec<f32> = dy.iter().map(|&v| -v).collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::Scale(alpha) => {
            if inputs[0].1 {
                let g: Vec<f32> = dy.iter().map(|&v| v * alpha).collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::AddScalar(_) => {
            if inputs[0].1 {
                store.add_grad(inputs[0].0, out_shape, dy);
            }
        }
        Operation::Exp => {
            if inputs[0].1 {
                let y = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy.iter().zip(&y).map(|(&d, &yv)| d * yv).collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::Log => {
            if inputs[0].1 {
                let x = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy.iter().zip(&x).map(|(&d, &xv)| d / xv).collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::PowScalar(p) => {
            if inputs[0].1 {
                let x = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy
                    .iter()
                    .zip(&x)
                    .map(|(&d, &xv)| d * p * xv.powf(p - 1.0))
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::Sqrt => {
            if inputs[0].1 {
                let y = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy.iter().zip(&y).map(|(&d, &yv)| d / (2.0 * yv)).collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::Rsqrt => {
            if inputs[0].1 {
                let y = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy
                    .iter()
                    .zip(&y)
                    .map(|(&d, &yv)| -0.5 * d * yv * yv * yv)
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::SumAll { in_shape } => {
            if inputs[0].1 {
                let n: usize = in_shape.iter().product();
                store.add_grad(inputs[0].0, in_shape, &vec![dy[0]; n]);
            }
        }
        Operation::MeanAll { in_shape } => {
            if inputs[0].1 {
                let n: usize = in_shape.iter().product();
                let v = dy[0] / (n.max(1) as f32);
                store.add_grad(inputs[0].0, in_shape, &vec![v; n]);
            }
        }
        Operation::SumDim { in_shape, dim, .. } => {
            if inputs[0].1 {
                let outer: usize = in_shape[..*dim].iter().product();
                let dim_len = in_shape[*dim];
                let inner: usize = in_shape[*dim + 1..].iter().product();
                let mut gx = vec![0.0f32; in_shape.iter().product()];
                for o in 0..outer {
                    for k in 0..dim_len {
                        for i in 0..inner {
                            gx[(o * dim_len + k) * inner + i] = dy[o * inner + i];
                        }
                    }
                }
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::MeanDim { in_shape, dim, .. } => {
            if inputs[0].1 {
                let outer: usize = in_shape[..*dim].iter().product();
                let dim_len = in_shape[*dim];
                let inner: usize = in_shape[*dim + 1..].iter().product();
                let inv = 1.0f32 / (dim_len as f32);
                let mut gx = vec![0.0f32; in_shape.iter().product()];
                for o in 0..outer {
                    for k in 0..dim_len {
                        for i in 0..inner {
                            gx[(o * dim_len + k) * inner + i] = dy[o * inner + i] * inv;
                        }
                    }
                }
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::VarDim {
            in_shape,
            dim,
            unbiased,
            ..
        } => {
            if inputs[0].1 {
                let x = ctx.saved[0].read_verified()?;
                let outer: usize = in_shape[..*dim].iter().product();
                let dim_len = in_shape[*dim];
                let inner: usize = in_shape[*dim + 1..].iter().product();
                let denom = if *unbiased {
                    (dim_len.saturating_sub(1)).max(1) as f64
                } else {
                    dim_len.max(1) as f64
                };
                let mut gx = vec![0.0f32; x.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut mean = 0.0f64;
                        for k in 0..dim_len {
                            mean += f64::from(x[(o * dim_len + k) * inner + i]);
                        }
                        mean /= dim_len as f64;
                        let g_out = f64::from(dy[o * inner + i]);
                        for k in 0..dim_len {
                            let idx = (o * dim_len + k) * inner + i;
                            gx[idx] = (g_out * 2.0 * (f64::from(x[idx]) - mean) / denom) as f32;
                        }
                    }
                }
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::MaxDim {
            in_shape,
            dim,
            argmax,
            ..
        } => {
            if inputs[0].1 {
                let outer: usize = in_shape[..*dim].iter().product();
                let dim_len = in_shape[*dim];
                let inner: usize = in_shape[*dim + 1..].iter().product();
                let mut gx = vec![0.0f32; in_shape.iter().product()];
                for o in 0..outer {
                    for i in 0..inner {
                        let k = argmax[o * inner + i];
                        gx[(o * dim_len + k) * inner + i] = dy[o * inner + i];
                    }
                }
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::Reshape { in_shape } => {
            if inputs[0].1 {
                store.add_grad(inputs[0].0, in_shape, dy);
            }
        }
        Operation::Transpose {
            in_shape,
            dim0,
            dim1,
        } => {
            if inputs[0].1 {
                let mut axes: Vec<usize> = (0..out_shape.len()).collect();
                axes.swap(*dim0, *dim1);
                let (_, gx) = permute_data(dy, out_shape, &axes);
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::Permute { in_shape, axes } => {
            if inputs[0].1 {
                let mut inv = vec![0usize; axes.len()];
                for (i, &ax) in axes.iter().enumerate() {
                    inv[ax] = i;
                }
                let (_, gx) = permute_data(dy, out_shape, &inv);
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::Slice {
            in_shape,
            dim,
            start,
            end,
        } => {
            if inputs[0].1 {
                let outer: usize = in_shape[..*dim].iter().product();
                let dim_len = in_shape[*dim];
                let inner: usize = in_shape[*dim + 1..].iter().product();
                let new_len = end - start;
                let mut gx = vec![0.0f32; in_shape.iter().product()];
                for o in 0..outer {
                    for k in 0..new_len {
                        let src_off = (o * new_len + k) * inner;
                        let dst_off = (o * dim_len + (start + k)) * inner;
                        gx[dst_off..dst_off + inner].copy_from_slice(&dy[src_off..src_off + inner]);
                    }
                }
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::Concat { in_shapes, dim } => {
            let outer: usize = out_shape[..*dim].iter().product();
            let total_dim = out_shape[*dim];
            let inner: usize = out_shape[*dim + 1..].iter().product();
            let mut dim_offset = 0usize;
            for (ti, s) in in_shapes.iter().enumerate() {
                let dl = s[*dim];
                if inputs[ti].1 {
                    let mut gt = vec![0.0f32; s.iter().product()];
                    for o in 0..outer {
                        let src_off = (o * total_dim + dim_offset) * inner;
                        let dst_off = o * dl * inner;
                        gt[dst_off..dst_off + dl * inner]
                            .copy_from_slice(&dy[src_off..src_off + dl * inner]);
                    }
                    store.add_grad(inputs[ti].0, s, &gt);
                }
                dim_offset += dl;
            }
        }
        Operation::Broadcast { in_shape } => {
            if inputs[0].1 {
                let gx = unbroadcast(dy, out_shape, in_shape);
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::Dot => {
            let a = ctx.saved[0].read_verified()?;
            let b = ctx.saved[1].read_verified()?;
            let g0 = dy[0];
            if inputs[0].1 {
                let ga: Vec<f32> = b.iter().map(|&v| v * g0).collect();
                store.add_grad(inputs[0].0, &[a.len()], &ga);
            }
            if inputs[1].1 {
                let gb: Vec<f32> = a.iter().map(|&v| v * g0).collect();
                store.add_grad(inputs[1].0, &[b.len()], &gb);
            }
        }
        Operation::MatMul { a_shape, b_shape } => {
            let a = ctx.saved[0].read_verified()?;
            let b = ctx.saved[1].read_verified()?;
            let m = a_shape[a_shape.len() - 2];
            let k = a_shape[a_shape.len() - 1];
            let n = b_shape[b_shape.len() - 1];
            let batch_a = &a_shape[..a_shape.len() - 2];
            let batch_b = &b_shape[..b_shape.len() - 2];
            let batch_out = &out_shape[..out_shape.len() - 2];
            let n_batches: usize = batch_out.iter().product::<usize>().max(1);
            let st_a = broadcast_strides(batch_a, batch_out);
            let st_b = broadcast_strides(batch_b, batch_out);

            let mut ga = if inputs[0].1 {
                vec![0.0f32; a.len()]
            } else {
                Vec::new()
            };
            let mut gb = if inputs[1].1 {
                vec![0.0f32; b.len()]
            } else {
                Vec::new()
            };

            let mut coords = vec![0usize; batch_out.len()];
            for b_idx in 0..n_batches {
                let mut ba = 0usize;
                let mut bb = 0usize;
                for d in 0..batch_out.len() {
                    ba += coords[d] * st_a[d];
                    bb += coords[d] * st_b[d];
                }
                let dy_b = &dy[b_idx * m * n..(b_idx + 1) * m * n];
                if inputs[0].1 {
                    let da_b =
                        matmul_2d(dy_b, &b[bb * k * n..(bb + 1) * k * n], m, k, n, false, true);
                    let dst = &mut ga[ba * m * k..(ba + 1) * m * k];
                    for (x, &v) in dst.iter_mut().zip(&da_b) {
                        *x += v;
                    }
                }
                if inputs[1].1 {
                    let db_b =
                        matmul_2d(&a[ba * m * k..(ba + 1) * m * k], dy_b, k, n, m, true, false);
                    let dst = &mut gb[bb * k * n..(bb + 1) * k * n];
                    for (x, &v) in dst.iter_mut().zip(&db_b) {
                        *x += v;
                    }
                }
                for d in (0..batch_out.len()).rev() {
                    coords[d] += 1;
                    if coords[d] < batch_out[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
            if inputs[0].1 {
                store.add_grad(inputs[0].0, a_shape, &ga);
            }
            if inputs[1].1 {
                store.add_grad(inputs[1].0, b_shape, &gb);
            }
        }
        Operation::Linear {
            x_shape,
            w_shape,
            has_bias,
        } => {
            let x = ctx.saved[0].read_verified()?;
            let w = ctx.saved[1].read_verified()?;
            let (out_f, in_f) = (w_shape[0], w_shape[1]);
            let rows = x.len() / in_f;
            if inputs[0].1 {
                let gx = matmul_2d(dy, &w, rows, in_f, out_f, false, false);
                store.add_grad(inputs[0].0, x_shape, &gx);
            }
            if inputs[1].1 {
                let gw = matmul_2d(dy, &x, out_f, in_f, rows, true, false);
                store.add_grad(inputs[1].0, w_shape, &gw);
            }
            if *has_bias && inputs[2].1 {
                let mut gb = vec![0.0f32; out_f];
                for r in 0..rows {
                    for j in 0..out_f {
                        gb[j] += dy[r * out_f + j];
                    }
                }
                store.add_grad(inputs[2].0, &[out_f], &gb);
            }
        }
        Operation::Embedding {
            vocab_size,
            d_model,
            indices,
        } => {
            if inputs[0].1 {
                let mut gtab = vec![0.0f32; vocab_size * d_model];
                for (pos, &id) in indices.iter().enumerate() {
                    let src = &dy[pos * d_model..(pos + 1) * d_model];
                    let dst = &mut gtab[id * d_model..(id + 1) * d_model];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d += s;
                    }
                }
                store.add_grad(inputs[0].0, &[*vocab_size, *d_model], &gtab);
            }
        }
        Operation::Gather {
            in_shape,
            dim,
            indices,
            out_shape: g_out_shape,
        } => {
            if inputs[0].1 {
                let mut gx = vec![0.0f32; in_shape.iter().product()];
                let in_strides = row_major_strides(in_shape);
                let nd = in_shape.len();
                let mut coords = vec![0usize; nd];
                for (flat, &idx_val) in indices.iter().enumerate() {
                    let mut dst_flat = 0usize;
                    for d in 0..nd {
                        let c = if d == *dim { idx_val } else { coords[d] };
                        dst_flat += c * in_strides[d];
                    }
                    gx[dst_flat] += dy[flat];
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        if coords[d] < g_out_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                store.add_grad(inputs[0].0, in_shape, &gx);
            }
        }
        Operation::ScatterAdd {
            dim,
            indices,
            src_shape,
        } => {
            if inputs[0].1 {
                store.add_grad(inputs[0].0, out_shape, dy);
            }
            if inputs[1].1 {
                let out_strides = row_major_strides(out_shape);
                let nd = out_shape.len();
                let mut gsrc = vec![0.0f32; src_shape.iter().product()];
                let mut coords = vec![0usize; nd];
                for (flat, &idx_val) in indices.iter().enumerate() {
                    let mut src_flat = 0usize;
                    for d in 0..nd {
                        let c = if d == *dim { idx_val } else { coords[d] };
                        src_flat += c * out_strides[d];
                    }
                    gsrc[flat] = dy[src_flat];
                    for d in (0..nd).rev() {
                        coords[d] += 1;
                        if coords[d] < src_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                store.add_grad(inputs[1].0, src_shape, &gsrc);
            }
        }
        Operation::Softmax { dim } => {
            if inputs[0].1 {
                let y = ctx.saved[0].read_verified()?;
                let outer: usize = out_shape[..*dim].iter().product();
                let dim_len = out_shape[*dim];
                let inner: usize = out_shape[*dim + 1..].iter().product();
                let mut gx = vec![0.0f32; y.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut dot = 0.0f64;
                        for k in 0..dim_len {
                            let idx = (o * dim_len + k) * inner + i;
                            dot += f64::from(dy[idx]) * f64::from(y[idx]);
                        }
                        for k in 0..dim_len {
                            let idx = (o * dim_len + k) * inner + i;
                            gx[idx] = (f64::from(y[idx]) * (f64::from(dy[idx]) - dot)) as f32;
                        }
                    }
                }
                store.add_grad(inputs[0].0, out_shape, &gx);
            }
        }
        Operation::LogSoftmax { dim } => {
            if inputs[0].1 {
                let y = ctx.saved[0].read_verified()?;
                let outer: usize = out_shape[..*dim].iter().product();
                let dim_len = out_shape[*dim];
                let inner: usize = out_shape[*dim + 1..].iter().product();
                let mut gx = vec![0.0f32; y.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let mut sum_dy = 0.0f64;
                        for k in 0..dim_len {
                            sum_dy += f64::from(dy[(o * dim_len + k) * inner + i]);
                        }
                        for k in 0..dim_len {
                            let idx = (o * dim_len + k) * inner + i;
                            gx[idx] =
                                (f64::from(dy[idx]) - f64::from(y[idx]).exp() * sum_dy) as f32;
                        }
                    }
                }
                store.add_grad(inputs[0].0, out_shape, &gx);
            }
        }
        Operation::RmsNorm { rstd, .. } => {
            let x = ctx.saved[0].read_verified()?;
            let w = ctx.saved[1].read_verified()?;
            let d = w.len();
            let rows = x.len() / d;
            let mut gx = if inputs[0].1 {
                vec![0.0f32; x.len()]
            } else {
                Vec::new()
            };
            let mut gw = if inputs[1].1 {
                vec![0.0f32; d]
            } else {
                Vec::new()
            };
            for (r, &rstd_v) in rstd.iter().enumerate().take(rows) {
                let inv = f64::from(rstd_v);
                let mut dot_u_xhat = 0.0f64;
                for j in 0..d {
                    let idx = r * d + j;
                    let xhat = f64::from(x[idx]) * inv;
                    let u = f64::from(dy[idx]) * f64::from(w[j]);
                    dot_u_xhat += u * xhat;
                    if inputs[1].1 {
                        gw[j] += (f64::from(dy[idx]) * xhat) as f32;
                    }
                }
                if inputs[0].1 {
                    let mean_u_xhat = dot_u_xhat / (d as f64);
                    for (j, &wj) in w.iter().enumerate().take(d) {
                        let idx = r * d + j;
                        let xhat = f64::from(x[idx]) * inv;
                        let u = f64::from(dy[idx]) * f64::from(wj);
                        gx[idx] = (inv * (u - xhat * mean_u_xhat)) as f32;
                    }
                }
            }
            if inputs[0].1 {
                store.add_grad(inputs[0].0, out_shape, &gx);
            }
            if inputs[1].1 {
                store.add_grad(inputs[1].0, &[d], &gw);
            }
        }
        Operation::LayerNorm {
            mean,
            rstd,
            has_bias,
            ..
        } => {
            let x = ctx.saved[0].read_verified()?;
            let w = ctx.saved[1].read_verified()?;
            let d = w.len();
            let rows = x.len() / d;
            let mut gx = if inputs[0].1 {
                vec![0.0f32; x.len()]
            } else {
                Vec::new()
            };
            let mut gw = if inputs[1].1 {
                vec![0.0f32; d]
            } else {
                Vec::new()
            };
            let mut gb = if *has_bias && inputs[2].1 {
                vec![0.0f32; d]
            } else {
                Vec::new()
            };
            for r in 0..rows {
                let m = f64::from(mean[r]);
                let inv = f64::from(rstd[r]);
                let mut sum_u = 0.0f64;
                let mut sum_u_xhat = 0.0f64;
                for j in 0..d {
                    let idx = r * d + j;
                    let xhat = (f64::from(x[idx]) - m) * inv;
                    let u = f64::from(dy[idx]) * f64::from(w[j]);
                    sum_u += u;
                    sum_u_xhat += u * xhat;
                    if inputs[1].1 {
                        gw[j] += (f64::from(dy[idx]) * xhat) as f32;
                    }
                    if *has_bias && inputs[2].1 {
                        gb[j] += dy[idx];
                    }
                }
                if inputs[0].1 {
                    let mu = sum_u / (d as f64);
                    let mux = sum_u_xhat / (d as f64);
                    for (j, &wj) in w.iter().enumerate().take(d) {
                        let idx = r * d + j;
                        let xhat = (f64::from(x[idx]) - m) * inv;
                        let u = f64::from(dy[idx]) * f64::from(wj);
                        gx[idx] = (inv * (u - mu - xhat * mux)) as f32;
                    }
                }
            }
            if inputs[0].1 {
                store.add_grad(inputs[0].0, out_shape, &gx);
            }
            if inputs[1].1 {
                store.add_grad(inputs[1].0, &[d], &gw);
            }
            if *has_bias && inputs[2].1 {
                store.add_grad(inputs[2].0, &[d], &gb);
            }
        }
        Operation::Relu => {
            if inputs[0].1 {
                let x = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy
                    .iter()
                    .zip(&x)
                    .map(|(&d, &xv)| if xv > 0.0 { d } else { 0.0 })
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::Silu => {
            if inputs[0].1 {
                let x = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy
                    .iter()
                    .zip(&x)
                    .map(|(&d, &xv)| {
                        let s = sigmoid_f32(xv);
                        d * (s + xv * s * (1.0 - s))
                    })
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::Gelu => {
            if inputs[0].1 {
                const C: f64 = 0.797_884_560_802_865_4;
                let x = ctx.saved[0].read_verified()?;
                let g: Vec<f32> = dy
                    .iter()
                    .zip(&x)
                    .map(|(&d, &xv)| {
                        let xf = f64::from(xv);
                        let inner = C * (xf + 0.044715 * xf * xf * xf);
                        let t = inner.tanh();
                        let sech2 = 1.0 - t * t;
                        let dinner = C * (1.0 + 3.0 * 0.044715 * xf * xf);
                        let deriv = 0.5 * (1.0 + t) + 0.5 * xf * sech2 * dinner;
                        (f64::from(d) * deriv) as f32
                    })
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &g);
            }
        }
        Operation::SwiGlu => {
            let gate = ctx.saved[0].read_verified()?;
            let up = ctx.saved[1].read_verified()?;
            if inputs[0].1 {
                let gg: Vec<f32> = dy
                    .iter()
                    .zip(&gate)
                    .zip(&up)
                    .map(|((&d, &g), &u)| {
                        let s = sigmoid_f32(g);
                        d * u * (s + g * s * (1.0 - s))
                    })
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &gg);
            }
            if inputs[1].1 {
                let gu: Vec<f32> = dy
                    .iter()
                    .zip(&gate)
                    .map(|(&d, &g)| d * g * sigmoid_f32(g))
                    .collect();
                store.add_grad(inputs[1].0, out_shape, &gu);
            }
        }
        Operation::RoPE {
            n_heads,
            head_dim,
            cos,
            sin,
            style,
        } => {
            if inputs[0].1 {
                let bsz = out_shape[0];
                let seq_len = out_shape[2];
                let half = head_dim / 2;
                let mut gx = vec![0.0f32; dy.len()];
                for b in 0..bsz {
                    for h in 0..*n_heads {
                        for t in 0..seq_len {
                            let base = ((b * n_heads + h) * seq_len + t) * head_dim;
                            let c_row = &cos[t * half..(t + 1) * half];
                            let s_row = &sin[t * half..(t + 1) * half];
                            match style {
                                RopeStyle::HalfSplit => {
                                    for i in 0..half {
                                        let g1 = dy[base + i];
                                        let g2 = dy[base + half + i];
                                        gx[base + i] = g1 * c_row[i] + g2 * s_row[i];
                                        gx[base + half + i] = g2 * c_row[i] - g1 * s_row[i];
                                    }
                                }
                                RopeStyle::Interleaved => {
                                    for i in 0..half {
                                        let g1 = dy[base + 2 * i];
                                        let g2 = dy[base + 2 * i + 1];
                                        gx[base + 2 * i] = g1 * c_row[i] + g2 * s_row[i];
                                        gx[base + 2 * i + 1] = g2 * c_row[i] - g1 * s_row[i];
                                    }
                                }
                            }
                        }
                    }
                }
                store.add_grad(inputs[0].0, out_shape, &gx);
            }
        }
        Operation::Dropout { scale, mask } => {
            if inputs[0].1 {
                let gx: Vec<f32> = dy
                    .iter()
                    .zip(mask)
                    .map(|(&d, &m)| if m != 0 { d * scale } else { 0.0 })
                    .collect();
                store.add_grad(inputs[0].0, out_shape, &gx);
            }
        }
        Operation::CausalGqaAttention {
            bsz,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            is_causal,
            lse: _,
        } => {
            // Rounded logsumexp and output can lose the entire normalization correction.
            // Recompute probabilities and the softmax Jacobian product in FP64 row scratch.
            let q = ctx.saved[0].read_verified()?;
            let k = ctx.saved[1].read_verified()?;
            let v = ctx.saved[2].read_verified()?;
            ctx.saved[3].verify_version()?;
            let hd = *head_dim;
            let kv_groups = n_heads / n_kv_heads;
            let scale = 1.0 / (hd as f64).sqrt();

            let mut gq = if inputs[0].1 {
                vec![0.0f32; q.len()]
            } else {
                Vec::new()
            };
            let mut gk = if inputs[1].1 {
                vec![0.0f32; k.len()]
            } else {
                Vec::new()
            };
            let mut gv = if inputs[2].1 {
                vec![0.0f32; v.len()]
            } else {
                Vec::new()
            };

            let mut row = Vec::<(f64, f64)>::new();
            for b in 0..*bsz {
                for h in 0..*n_heads {
                    let kvh = h / kv_groups;
                    for qi in 0..*seq_len {
                        let q_off = ((b * n_heads + h) * seq_len + qi) * hd;
                        let q_row = &q[q_off..q_off + hd];
                        let do_row = &dy[q_off..q_off + hd];
                        let k_end = if *is_causal { qi + 1 } else { *seq_len };
                        row.resize(k_end, (0.0, 0.0));
                        let mut max_score = f64::NEG_INFINITY;
                        let mut reference_dp = 0.0;
                        for (kj, (score, dp)) in row.iter_mut().enumerate() {
                            let k_off = ((b * n_kv_heads + kvh) * seq_len + kj) * hd;
                            let k_row = &k[k_off..k_off + hd];
                            let v_row = &v[k_off..k_off + hd];
                            let mut dot_qk = 0.0f64;
                            let mut dp_ij = 0.0f64;
                            for d in 0..hd {
                                dot_qk += f64::from(q_row[d]) * f64::from(k_row[d]);
                                dp_ij += f64::from(do_row[d]) * f64::from(v_row[d]);
                            }
                            *score = dot_qk * scale;
                            if *score > max_score {
                                max_score = *score;
                                reference_dp = dp_ij;
                            }
                            *dp = dp_ij;
                        }
                        let mut normalizer = 0.0;
                        let mut weighted_dp = 0.0;
                        for (weight, dp) in &mut row {
                            *weight = (*weight - max_score).exp();
                            // Center on a maximally weighted key, not an arbitrary (possibly
                            // negligible) key. The Jacobian product is invariant to this shift.
                            *dp -= reference_dp;
                            normalizer += *weight;
                            weighted_dp += *weight * *dp;
                        }
                        let inv_normalizer = 1.0 / normalizer;
                        let mean_dp = weighted_dp * inv_normalizer;
                        for (kj, &(weight, dp)) in row.iter().enumerate() {
                            let k_off = ((b * n_kv_heads + kvh) * seq_len + kj) * hd;
                            let k_row = &k[k_off..k_off + hd];
                            let p_ij = weight * inv_normalizer;
                            let ds_ij = p_ij * (dp - mean_dp) * scale;

                            if inputs[2].1 {
                                for d in 0..hd {
                                    gv[k_off + d] += (p_ij * f64::from(do_row[d])) as f32;
                                }
                            }
                            if inputs[0].1 {
                                for d in 0..hd {
                                    gq[q_off + d] += (ds_ij * f64::from(k_row[d])) as f32;
                                }
                            }
                            if inputs[1].1 {
                                for d in 0..hd {
                                    gk[k_off + d] += (ds_ij * f64::from(q_row[d])) as f32;
                                }
                            }
                        }
                    }
                }
            }
            if inputs[0].1 {
                store.add_grad(inputs[0].0, &[*bsz, *n_heads, *seq_len, hd], &gq);
            }
            if inputs[1].1 {
                store.add_grad(inputs[1].0, &[*bsz, *n_kv_heads, *seq_len, hd], &gk);
            }
            if inputs[2].1 {
                store.add_grad(inputs[2].0, &[*bsz, *n_kv_heads, *seq_len, hd], &gv);
            }
        }
        Operation::CrossEntropy {
            vocab_size,
            targets,
            ignore_index,
            label_smoothing,
            valid_count,
            divisor,
        } => {
            if inputs[0].1 {
                let logits = ctx.saved[0].read_verified()?;
                let mut g = vec![0.0f32; logits.len()];
                if *valid_count > 0 {
                    let scale = f64::from(dy[0]) / f64::from(*divisor);
                    let eps = f64::from(label_smoothing.clamp(0.0, 0.999));
                    let smooth_per_cls = eps / (*vocab_size as f64);
                    for (r, &tgt) in targets.iter().enumerate() {
                        if tgt == *ignore_index {
                            continue;
                        }
                        let row = &logits[r * vocab_size..(r + 1) * vocab_size];
                        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum_exp = 0.0f64;
                        for &v in row {
                            sum_exp += (f64::from(v) - f64::from(mx)).exp();
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let out_row = &mut g[r * vocab_size..(r + 1) * vocab_size];
                        for (j, &v) in row.iter().enumerate() {
                            let p = (f64::from(v) - f64::from(mx)).exp() * inv_sum;
                            let target_p = if j == tgt as usize {
                                (1.0 - eps) + smooth_per_cls
                            } else {
                                smooth_per_cls
                            };
                            out_row[j] = (scale * (p - target_p)) as f32;
                        }
                    }
                }
                store.add_grad(inputs[0].0, &ctx.saved[0].shape, &g);
            }
        }
    }
    Ok(())
}
