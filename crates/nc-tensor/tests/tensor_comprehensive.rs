//! Comprehensive unit & edge-case tests for `nc-tensor`:
//! broadcasting, non-contiguous layouts, zero-sized dimensions, reductions,
//! matrix ops, NN ops, numerical stability, and error handling.

use nc_core::{DType, Shape, TensorError};
use nc_tensor::{Tensor, ops};

#[test]
fn broadcast_1d_onto_2d_and_3d() {
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
    let b = Tensor::from_f32(&[10.0, 20.0, 30.0], [3]).unwrap();
    let r = ops::add(&a, &b).unwrap();
    assert_eq!(r.shape().dims(), &[2, 3]);
    assert_eq!(
        r.as_f32_slice().unwrap(),
        &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
    );

    let c = Tensor::from_f32(&[2.0, 3.0], [2, 1]).unwrap();
    let m = ops::mul(&a, &c).unwrap();
    assert_eq!(
        m.as_f32_slice().unwrap(),
        &[2.0, 4.0, 6.0, 12.0, 15.0, 18.0]
    );

    let t3 = Tensor::from_f32(&[1.0; 12], [2, 2, 3]).unwrap();
    let s3 = ops::sub(&t3, &b).unwrap();
    assert_eq!(s3.shape().dims(), &[2, 2, 3]);
    assert_eq!(&s3.as_f32_slice().unwrap()[..3], &[-9.0, -19.0, -29.0]);
}

#[test]
fn broadcast_scalar_onto_matrix() {
    let a = Tensor::from_f32(&[2.0, 4.0, 6.0, 8.0], [2, 2]).unwrap();
    let s = Tensor::from_f32(&[2.0], [1]).unwrap();
    let d = ops::div(&a, &s).unwrap();
    assert_eq!(d.as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn broadcast_incompatible_shapes_rejected() {
    let a = Tensor::from_f32(&[1.0; 6], [2, 3]).unwrap();
    let b = Tensor::from_f32(&[1.0; 4], [2, 2]).unwrap();
    assert!(ops::add(&a, &b).is_err());
}

#[test]
fn non_contiguous_transpose_slice_permute_roundtrip() {
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let t = Tensor::from_f32(&data, [2, 3, 4]).unwrap();
    let p = t.permute(&[2, 0, 1]).unwrap();
    assert!(!p.is_contiguous());
    assert_eq!(p.shape().dims(), &[4, 2, 3]);
    assert_eq!(p.get_f32(&[3, 1, 2]).unwrap(), 23.0);
    assert!(matches!(p.as_f32_slice(), Err(TensorError::NonContiguous)));

    let sliced = p.slice(0, 1, 3).unwrap();
    assert_eq!(sliced.shape().dims(), &[2, 2, 3]);
    assert_eq!(sliced.get_f32(&[0, 0, 0]).unwrap(), 1.0);
    assert_eq!(sliced.get_f32(&[1, 1, 2]).unwrap(), 22.0);

    let c = sliced.contiguous().unwrap();
    assert!(c.is_contiguous());
    assert_eq!(c.get_f32(&[1, 1, 2]).unwrap(), 22.0);
}

#[test]
fn non_contiguous_binary_broadcast_op() {
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
    let at = a.transpose(0, 1).unwrap(); // [3, 2], non-contiguous
    let b = Tensor::from_f32(&[10.0, 100.0], [1, 2]).unwrap();
    let r = ops::add(&at, &b).unwrap();
    assert_eq!(r.shape().dims(), &[3, 2]);
    assert_eq!(
        r.as_f32_slice().unwrap(),
        &[11.0, 104.0, 12.0, 105.0, 13.0, 106.0]
    );
}

#[test]
fn tensor_view_reads_contiguous_and_strided() {
    let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
    let v = t.view_f32().unwrap();
    assert_eq!(v.as_contiguous_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(v.get(&[1, 0]).unwrap(), 3.0);

    let tr = t.transpose(0, 1).unwrap();
    let vt = tr.view_f32().unwrap();
    assert!(vt.as_contiguous_slice().is_err());
    assert_eq!(vt.get(&[1, 0]).unwrap(), 2.0);
}

#[test]
fn zero_sized_dimensions_handled_without_panic() {
    let empty = Tensor::zeros([0], DType::F32).unwrap();
    assert_eq!(empty.numel().unwrap(), 0);
    assert!(ops::softmax_last_dim(&empty).is_err());
    assert!(ops::sum(&empty, 0).is_err());

    let empty2 = Tensor::zeros([2, 0, 3], DType::F32).unwrap();
    assert_eq!(empty2.numel().unwrap(), 0);
    let added = ops::add(&empty2, &empty2).unwrap();
    assert_eq!(added.shape().dims(), &[2, 0, 3]);
}

#[test]
fn reshape_narrow_and_shared_storage_mut_guard() {
    let mut t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();
    let narrowed = t.narrow(1, 1, 2).unwrap();
    assert_eq!(narrowed.shape().dims(), &[2, 2]);
    assert_eq!(narrowed.to_vec_f32().unwrap(), vec![2.0, 3.0, 5.0, 6.0]);
    // Shared storage must reject mutable slice
    assert!(matches!(
        t.as_f32_slice_mut(),
        Err(TensorError::SharedStorage)
    ));
    drop(narrowed);
    t.as_f32_slice_mut().unwrap()[0] = 99.0;
    assert_eq!(t.get_f32(&[0, 0]).unwrap(), 99.0);
}

#[test]
fn unary_math_exp_log_sqrt_rsqrt() {
    let x = Tensor::from_f32(&[1.0, 4.0, 9.0, 16.0], [4]).unwrap();
    let s = ops::sqrt(&x).unwrap();
    assert_eq!(s.as_f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);

    let rs = ops::rsqrt(&x, 0.0).unwrap();
    for (&v, &e) in rs
        .as_f32_slice()
        .unwrap()
        .iter()
        .zip(&[1.0f32, 0.5, 1.0 / 3.0, 0.25])
    {
        assert!((v - e).abs() < 1e-6);
    }

    let ex = ops::exp(&Tensor::from_f32(&[0.0, 1.0, -1.0], [3]).unwrap()).unwrap();
    let lg = ops::log(&ex).unwrap();
    for (&v, &e) in lg.as_f32_slice().unwrap().iter().zip(&[0.0f32, 1.0, -1.0]) {
        assert!((v - e).abs() < 1e-6);
    }
}

#[test]
fn reductions_sum_mean_max_argmax_all_axes() {
    let t = Tensor::from_f32(&[1.0, 5.0, 3.0, 4.0, 2.0, 6.0], [2, 3]).unwrap();
    let s0 = ops::sum(&t, 0).unwrap();
    assert_eq!(s0.as_f32_slice().unwrap(), &[5.0, 7.0, 9.0]);
    let s1 = ops::sum(&t, 1).unwrap();
    assert_eq!(s1.as_f32_slice().unwrap(), &[9.0, 12.0]);

    let m1 = ops::mean(&t, 1).unwrap();
    assert_eq!(m1.as_f32_slice().unwrap(), &[3.0, 4.0]);

    let mx0 = ops::max(&t, 0).unwrap();
    assert_eq!(mx0.as_f32_slice().unwrap(), &[4.0, 5.0, 6.0]);

    assert_eq!(ops::argmax(&t, 1).unwrap(), vec![1, 2]);
    assert_eq!(ops::argmax(&t, 0).unwrap(), vec![1, 0, 1]);
    assert!(ops::sum(&t, 2).is_err());
}

#[test]
fn concat_split_gather_scatter_and_errors() {
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
    let b = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], [2, 2]).unwrap();
    let c = ops::concat(&[&a, &b], 1).unwrap();
    assert_eq!(c.shape().dims(), &[2, 4]);
    assert_eq!(
        c.as_f32_slice().unwrap(),
        &[1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]
    );

    let parts = ops::split(&c, 1, &[1, 3]).unwrap();
    assert_eq!(parts[0].to_vec_f32().unwrap(), vec![1.0, 3.0]);
    assert_eq!(
        parts[1].to_vec_f32().unwrap(),
        vec![2.0, 5.0, 6.0, 4.0, 7.0, 8.0]
    );
    assert!(ops::split(&c, 1, &[2, 3]).is_err());

    let g = ops::gather(&c, 1, &[3, 0, 3]).unwrap();
    assert_eq!(g.as_f32_slice().unwrap(), &[6.0, 1.0, 6.0, 8.0, 3.0, 8.0]);
    assert!(ops::gather(&c, 1, &[4]).is_err());

    let upd = Tensor::from_f32(&[99.0, 88.0], [1, 2]).unwrap();
    let sc = ops::scatter(&a, 0, &[1], &upd).unwrap();
    assert_eq!(sc.as_f32_slice().unwrap(), &[1.0, 2.0, 99.0, 88.0]);
}

#[test]
fn embedding_lookup_and_oob() {
    let table = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]).unwrap();
    let out = ops::embedding(&table, &[2, 0, 2]).unwrap();
    assert_eq!(out.shape().dims(), &[3, 2]);
    assert_eq!(out.as_f32_slice().unwrap(), &[5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
    assert!(ops::embedding(&table, &[3]).is_err());
}

#[test]
fn dot_gemv_gemm_batched_gemm_non_square_odd() {
    let a = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0, 5.0], [5]).unwrap();
    let b = Tensor::from_f32(&[2.0, 1.0, -1.0, 0.5, 2.0], [5]).unwrap();
    assert!((ops::dot(&a, &b).unwrap() - 9.0).abs() < 1e-6);

    let m1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3, 3]).unwrap();
    let m2 = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2]).unwrap();
    let prod = ops::gemm(&m1, &m2).unwrap();
    assert_eq!(prod.shape().dims(), &[3, 2]);
    assert_eq!(
        prod.as_f32_slice().unwrap(),
        &[4.0, 5.0, 10.0, 11.0, 16.0, 17.0]
    );

    // Batched 2x3x3 * 2x3x2
    let mut b1 = m1.to_vec_f32().unwrap();
    b1.extend(m1.to_vec_f32().unwrap().iter().map(|v| v * 2.0));
    let mut b2 = m2.to_vec_f32().unwrap();
    b2.extend(m2.to_vec_f32().unwrap());
    let bt1 = Tensor::from_f32(&b1, [2, 3, 3]).unwrap();
    let bt2 = Tensor::from_f32(&b2, [2, 3, 2]).unwrap();
    let bp = ops::batched_gemm(&bt1, &bt2).unwrap();
    assert_eq!(bp.shape().dims(), &[2, 3, 2]);
    assert_eq!(
        bp.as_f32_slice().unwrap(),
        &[
            4.0, 5.0, 10.0, 11.0, 16.0, 17.0, 8.0, 10.0, 20.0, 22.0, 32.0, 34.0
        ]
    );
}

#[test]
fn layernorm_silu_gelu_relu_swiglu_accuracy() {
    let x = Tensor::from_f32(&[-2.0, -1.0, 0.0, 1.0, 2.0], [5]).unwrap();
    let w = Tensor::ones_f32([5]).unwrap();
    let b = Tensor::from_f32(&[0.5; 5], [5]).unwrap();
    let ln = ops::layernorm(&x, &w, Some(&b), 1e-5).unwrap();
    let lnv = ln.as_f32_slice().unwrap();
    // Mean of [-2,-1,0,1,2] is 0, var is 2.0 -> inv_std ~= 1/sqrt(2)
    assert!((lnv[2] - 0.5).abs() < 1e-5);
    assert!((lnv[4] - (2.0 / (2.0f32 + 1e-5).sqrt() + 0.5)).abs() < 1e-5);

    let r = ops::relu(&x).unwrap();
    assert_eq!(r.as_f32_slice().unwrap(), &[0.0, 0.0, 0.0, 1.0, 2.0]);

    let s = ops::silu(&x).unwrap();
    assert!((s.as_f32_slice().unwrap()[2] - 0.0).abs() < 1e-6);
    assert!((s.as_f32_slice().unwrap()[3] - (1.0 / (1.0 + (-1.0f32).exp()))).abs() < 1e-6);

    let g = ops::gelu(&x).unwrap();
    assert!((g.as_f32_slice().unwrap()[2] - 0.0).abs() < 1e-6);
    assert!((g.as_f32_slice().unwrap()[3] - 0.841_192).abs() < 1e-4);

    let sw = ops::swiglu(&x, &Tensor::full_f32([5], 2.0).unwrap()).unwrap();
    for (&a, &b) in sw
        .as_f32_slice()
        .unwrap()
        .iter()
        .zip(s.as_f32_slice().unwrap())
    {
        assert!((a - 2.0 * b).abs() < 1e-6);
    }
}

#[test]
fn rope_half_split_preserves_l2_norm() {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, -1.5, 0.5, 2.5, -3.5], [2, 1, 4]).unwrap();
    let cos = Tensor::from_f32(&[1.0, 1.0, 0.5f32.cos(), 0.25f32.cos()], [2, 2]).unwrap();
    let sin = Tensor::from_f32(&[0.0, 0.0, 0.5f32.sin(), 0.25f32.sin()], [2, 2]).unwrap();
    let y = ops::rope_half_split(&x, &cos, &sin).unwrap();
    let xv = x.as_f32_slice().unwrap();
    let yv = y.as_f32_slice().unwrap();
    // Position 0 (cos=1, sin=0) must be identity
    assert_eq!(&yv[..4], &xv[..4]);
    // Position 1 must preserve Euclidean norm
    let nx: f32 = xv[4..8].iter().map(|v| v * v).sum();
    let ny: f32 = yv[4..8].iter().map(|v| v * v).sum();
    assert!((nx - ny).abs() < 1e-5);
}

#[test]
fn softmax_and_log_softmax_extreme_values() {
    let x = Tensor::from_f32(&[-1e30, -1e30, 0.0, 1e30, 1e30, 1e30], [2, 3]).unwrap();
    let sm = ops::softmax_last_dim(&x).unwrap();
    let smv = sm.as_f32_slice().unwrap();
    assert!(!sm.has_non_finite().unwrap());
    assert!((smv[2] - 1.0).abs() < 1e-6);
    assert!((smv[3] - 1.0 / 3.0).abs() < 1e-5);

    let lsm = ops::log_softmax_last_dim(&x).unwrap();
    assert!(!lsm.has_non_finite().unwrap());
    assert!((lsm.as_f32_slice().unwrap()[2] - 0.0).abs() < 1e-6);
}

#[test]
fn dtype_mismatch_and_shape_overflow_errors() {
    let q = Tensor::zeros([32], DType::Q8_0).unwrap();
    let f = Tensor::zeros([32], DType::F32).unwrap();
    assert!(matches!(
        ops::add(&q, &f),
        Err(TensorError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        q.as_f32_slice(),
        Err(TensorError::DTypeMismatch { .. })
    ));
    assert!(Shape::new([usize::MAX, 2]).numel().is_err());
}
