//! Tensor shape, strides, and strided memory layout representations.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::error::TensorError;

/// Multi-dimensional tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Creates a new shape from a slice or vector of dimensions.
    #[must_use]
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self { dims: dims.into() }
    }

    /// Creates a scalar (0-D) shape.
    #[must_use]
    pub fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    /// Returns the number of dimensions (rank).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Returns the raw dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Returns the size along `axis`.
    pub fn dim(&self, axis: usize) -> Result<usize, TensorError> {
        self.dims
            .get(axis)
            .copied()
            .ok_or(TensorError::InvalidAxis {
                axis,
                rank: self.dims.len(),
            })
    }

    /// Computes total number of elements with overflow checking.
    pub fn numel(&self) -> Result<usize, TensorError> {
        let mut total = 1usize;
        for &d in &self.dims {
            // A later zero makes the full product zero even if a prefix overflows.
            let Some(next) = total.checked_mul(d) else {
                return if self.is_empty() {
                    Ok(0)
                } else {
                    Err(TensorError::SizeOverflow)
                };
            };
            total = next;
        }
        Ok(total)
    }

    /// Returns true if any dimension is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dims.contains(&0)
    }

    /// Computes NumPy/PyTorch-style broadcast shape between `self` and `other`.
    pub fn broadcast_with(&self, other: &Self) -> Result<Self, TensorError> {
        let max_rank = self.rank().max(other.rank());
        let lhs = core::iter::repeat_n(1, max_rank - self.rank()).chain(self.dims.iter().copied());
        let rhs =
            core::iter::repeat_n(1, max_rank - other.rank()).chain(other.dims.iter().copied());
        let mut out = Vec::with_capacity(max_rank);
        for (a, b) in lhs.zip(rhs) {
            if a == 1 {
                out.push(b);
            } else if a == b || b == 1 {
                out.push(a);
            } else {
                return Err(TensorError::BroadcastError {
                    lhs: format!("{self}"),
                    rhs: format!("{other}"),
                });
            }
        }
        Ok(Self::new(out))
    }
}

impl From<&[usize]> for Shape {
    fn from(value: &[usize]) -> Self {
        Self::new(value.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(value: [usize; N]) -> Self {
        Self::new(value.to_vec())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(value: Vec<usize>) -> Self {
        Self::new(value)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, "]")
    }
}

/// Per-dimension memory strides (measured in elements, not bytes).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides {
    strides: Vec<usize>,
}

impl Strides {
    /// Creates strides from raw per-dimension values.
    #[must_use]
    pub fn new(strides: impl Into<Vec<usize>>) -> Self {
        Self {
            strides: strides.into(),
        }
    }

    /// Computes standard C/row-major contiguous strides for a shape.
    pub fn contiguous(shape: &Shape) -> Result<Self, TensorError> {
        let dims = shape.dims();
        let mut strides = vec![0usize; dims.len()];
        let mut running = 1usize;
        for i in (0..dims.len()).rev() {
            strides[i] = running;
            let Some(next) = running.checked_mul(dims[i].max(1)) else {
                // No coordinates of an empty layout are addressable. When its
                // conventional strides cannot fit, use canonical zero strides.
                if shape.is_empty() {
                    strides.fill(0);
                    return Ok(Self { strides });
                }
                return Err(TensorError::SizeOverflow);
            };
            running = next;
        }
        Ok(Self { strides })
    }

    /// Returns the raw stride slice.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.strides
    }

    /// Checks whether these strides represent a standard row-major contiguous layout for `shape`.
    #[must_use]
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        let dims = shape.dims();
        if dims.len() != self.strides.len() {
            return false;
        }
        if shape.is_empty() {
            return true;
        }
        let mut expected = 1usize;
        for i in (0..dims.len()).rev() {
            if dims[i] > 1 {
                if self.strides[i] != expected {
                    return false;
                }
                match expected.checked_mul(dims[i]) {
                    Some(next) => expected = next,
                    None => return false,
                }
            }
        }
        true
    }
}

/// Complete logical view layout (shape, strides, and starting element offset).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    shape: Shape,
    strides: Strides,
    offset: usize,
}

impl Layout {
    /// Creates a row-major contiguous layout starting at offset 0.
    pub fn contiguous(shape: impl Into<Shape>) -> Result<Self, TensorError> {
        let shape = shape.into();
        let _ = shape.numel()?;
        let strides = Strides::contiguous(&shape)?;
        Ok(Self {
            shape,
            strides,
            offset: 0,
        })
    }

    /// Creates a layout with explicit shape, strides, and starting element offset.
    pub fn from_parts(shape: Shape, strides: Strides, offset: usize) -> Result<Self, TensorError> {
        if shape.rank() != strides.as_slice().len() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("strides len {}", shape.rank()),
                actual: format!("strides len {}", strides.as_slice().len()),
            });
        }
        let _ = shape.numel()?;
        Ok(Self {
            shape,
            strides,
            offset,
        })
    }

    /// Returns the shape.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the strides.
    #[must_use]
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Returns the starting element offset in underlying storage.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Returns true if the layout is contiguous in row-major order.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    /// Returns total number of logical elements.
    pub fn numel(&self) -> Result<usize, TensorError> {
        self.shape.numel()
    }

    /// Computes checked element offset for a multi-dimensional coordinate.
    pub fn linear_offset(&self, indices: &[usize]) -> Result<usize, TensorError> {
        let dims = self.shape.dims();
        if indices.len() != dims.len() {
            return Err(TensorError::ShapeMismatch {
                expected: format!("rank {}", dims.len()),
                actual: format!("rank {}", indices.len()),
            });
        }
        let mut idx = self.offset;
        for (axis, (&coord, (&dim, &stride))) in indices
            .iter()
            .zip(dims.iter().zip(self.strides.as_slice().iter()))
            .enumerate()
        {
            if coord >= dim {
                return Err(TensorError::IndexOutOfBounds {
                    axis,
                    index: coord,
                    dim,
                });
            }
            let step = coord.checked_mul(stride).ok_or(TensorError::SizeOverflow)?;
            idx = idx.checked_add(step).ok_or(TensorError::SizeOverflow)?;
        }
        Ok(idx)
    }

    /// Computes maximum accessed element index + 1 (required storage elements).
    pub fn required_storage_elements(&self) -> Result<usize, TensorError> {
        if self.shape.is_empty() {
            return Ok(self.offset);
        }
        let mut max_idx = self.offset;
        for (&dim, &stride) in self.shape.dims().iter().zip(self.strides.as_slice().iter()) {
            if dim > 1 {
                let span = (dim - 1)
                    .checked_mul(stride)
                    .ok_or(TensorError::SizeOverflow)?;
                max_idx = max_idx.checked_add(span).ok_or(TensorError::SizeOverflow)?;
            }
        }
        max_idx.checked_add(1).ok_or(TensorError::SizeOverflow)
    }

    /// Zero-copy reshape (requires contiguous layout and identical element count).
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self, TensorError> {
        if !self.is_contiguous() {
            return Err(TensorError::NonContiguous);
        }
        let new_shape = new_shape.into();
        let old_n = self.numel()?;
        let new_n = new_shape.numel()?;
        if old_n != new_n {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{old_n} elements ({})", self.shape),
                actual: format!("{new_n} elements ({new_shape})"),
            });
        }
        let strides = Strides::contiguous(&new_shape)?;
        Ok(Self {
            shape: new_shape,
            strides,
            offset: self.offset,
        })
    }

    /// Zero-copy transpose swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self, TensorError> {
        let rank = self.shape.rank();
        if dim0 >= rank {
            return Err(TensorError::InvalidAxis { axis: dim0, rank });
        }
        if dim1 >= rank {
            return Err(TensorError::InvalidAxis { axis: dim1, rank });
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.as_slice().to_vec();
        dims.swap(dim0, dim1);
        strides.swap(dim0, dim1);
        Ok(Self {
            shape: Shape::new(dims),
            strides: Strides::new(strides),
            offset: self.offset,
        })
    }

    /// Zero-copy axis permutation.
    pub fn permute(&self, order: &[usize]) -> Result<Self, TensorError> {
        let rank = self.shape.rank();
        if order.len() != rank {
            return Err(TensorError::InvalidPermutation { rank });
        }
        let mut seen = vec![false; rank];
        let mut dims = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        for &axis in order {
            if axis >= rank || seen[axis] {
                return Err(TensorError::InvalidPermutation { rank });
            }
            seen[axis] = true;
            dims.push(self.shape.dims()[axis]);
            strides.push(self.strides.as_slice()[axis]);
        }
        Ok(Self {
            shape: Shape::new(dims),
            strides: Strides::new(strides),
            offset: self.offset,
        })
    }

    /// Zero-copy slice along `axis` for half-open range `[start..end)`.
    pub fn slice(&self, axis: usize, start: usize, end: usize) -> Result<Self, TensorError> {
        let rank = self.shape.rank();
        if axis >= rank {
            return Err(TensorError::InvalidAxis { axis, rank });
        }
        let dim = self.shape.dims()[axis];
        if start > end || end > dim {
            return Err(TensorError::InvalidSlice {
                axis,
                start,
                end,
                dim,
            });
        }
        let mut dims = self.shape.dims().to_vec();
        dims[axis] = end - start;
        let offset_delta = start
            .checked_mul(self.strides.as_slice()[axis])
            .ok_or(TensorError::SizeOverflow)?;
        let new_offset = self
            .offset
            .checked_add(offset_delta)
            .ok_or(TensorError::SizeOverflow)?;
        Ok(Self {
            shape: Shape::new(dims),
            strides: self.strides.clone(),
            offset: new_offset,
        })
    }

    /// Broadcasts this layout to `target` shape using zero-stride dimensions.
    pub fn broadcast_to(&self, target: &Shape) -> Result<Self, TensorError> {
        let src_rank = self.shape.rank();
        let dst_rank = target.rank();
        if src_rank > dst_rank {
            return Err(TensorError::BroadcastError {
                lhs: format!("{}", self.shape),
                rhs: format!("{target}"),
            });
        }
        let pad = dst_rank - src_rank;
        // Zero strides can keep the storage span tiny even if the logical
        // number of elements cannot be represented by Tensor consumers.
        target.numel()?;
        let mut new_strides = vec![0usize; dst_rank];
        for i in 0..src_rank {
            let src_d = self.shape.dims()[i];
            let dst_d = target.dims()[i + pad];
            if src_d == dst_d {
                new_strides[i + pad] = self.strides.as_slice()[i];
            } else if src_d == 1 {
                new_strides[i + pad] = 0;
            } else {
                return Err(TensorError::BroadcastError {
                    lhs: format!("{}", self.shape),
                    rhs: format!("{target}"),
                });
            }
        }
        Ok(Self {
            shape: target.clone(),
            strides: Strides::new(new_strides),
            offset: self.offset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_transpose_slice_and_broadcast() {
        let layout = Layout::contiguous([2, 3, 4]).unwrap();
        assert!(layout.is_contiguous());
        assert_eq!(layout.strides().as_slice(), &[12, 4, 1]);
        assert_eq!(layout.linear_offset(&[1, 2, 3]).unwrap(), 23);

        let t = layout.transpose(1, 2).unwrap();
        assert!(!t.is_contiguous());
        assert_eq!(t.shape().dims(), &[2, 4, 3]);
        assert_eq!(t.linear_offset(&[1, 3, 2]).unwrap(), 23);

        let s = layout.slice(1, 1, 3).unwrap();
        assert_eq!(s.shape().dims(), &[2, 2, 4]);
        assert_eq!(s.offset(), 4);
        assert_eq!(s.linear_offset(&[0, 0, 0]).unwrap(), 4);

        let row = Layout::contiguous([1, 4]).unwrap();
        let bc = row.broadcast_to(&Shape::from([3, 4])).unwrap();
        assert_eq!(bc.strides().as_slice(), &[0, 1]);
        assert_eq!(bc.linear_offset(&[2, 3]).unwrap(), 3);
    }

    #[test]
    fn shape_overflow_caught() {
        let huge = Shape::from([usize::MAX, 2]);
        assert_eq!(huge.numel(), Err(TensorError::SizeOverflow));
    }
}
