use ns_autograd::{AutogradError, GradCheckConfig, GradTensor, Graph, check_gradients};

fn check_equal_scores(qv: f32, kv: f32, values: [f32; 2], causal: bool) {
    let g = Graph::new();
    let dims = vec![1, 1, 2, 1];
    let q = g.tensor(dims.clone(), vec![qv; 2], true).unwrap();
    let k = g.tensor(dims.clone(), vec![kv; 2], true).unwrap();
    let v = g.tensor(dims, values.to_vec(), true).unwrap();
    let out = GradTensor::causal_gqa_attention(&q, &k, &v, causal).unwrap();
    let mean = (f64::from(values[0]) + f64::from(values[1])) * 0.5;
    let row = usize::from(causal);
    assert_eq!(out.data_vec()[row], mean as f32);
    let mut dy = [0.0, 0.0];
    dy[row] = 1.0;
    let grads = g.backward_with_grad(&out, &dy, false).unwrap();
    // Two equal logits give p=(1/2,1/2), dS=[(v0-v1)/4,(v1-v0)/4].
    let dk0 = ((f64::from(values[0]) - f64::from(values[1])) * 0.25 * f64::from(qv)) as f32;
    assert_eq!(grads.get(v.id).unwrap(), &[0.5, 0.5]);
    assert_eq!(grads.get(q.id).unwrap(), &[0.0, 0.0]);
    assert_eq!(grads.get(k.id).unwrap(), &[dk0, -dk0]);
}

#[test]
fn gqa_backward_normalizes_large_common_logit_offsets() {
    for causal in [false, true] {
        for kv in [10_000.0, -10_000.0, 2.0_f32.powi(74), -2.0_f32.powi(74)] {
            check_equal_scores(kv.abs(), kv, [2.0, 4.0], causal);
        }
    }
}

#[test]
fn gqa_backward_does_not_center_gradients_on_rounded_fp32_output() {
    // At 1e8 the exact mean 100000004 lies halfway between representable floats.
    for causal in [false, true] {
        check_equal_scores(1.0, 1.0, [100_000_000.0, 100_000_008.0], causal);
    }
}

#[test]
fn gqa_retains_unequal_logit_gap_on_large_common_score() {
    // In FP64 the common component is 1e8 and the two logits differ by 1/sqrt(2).
    // Casting either score or their normalizer to FP32 erases this distinction.
    let g = Graph::new();
    let dims = vec![1, 1, 2, 2];
    let q = g
        .tensor(dims.clone(), vec![10_000.0, 1.0, 10_000.0, 1.0], true)
        .unwrap();
    let k = g
        .tensor(dims.clone(), vec![10_000.0, 0.0, 10_000.0, 1.0], true)
        .unwrap();
    let v = g.tensor(dims, vec![-1.0, 0.0, 1.0, 0.0], true).unwrap();
    let out = GradTensor::causal_gqa_attention(&q, &k, &v, true).unwrap();
    let grads = g
        .backward_with_grad(&out, &[0.0, 0.0, 1.0, 0.0], false)
        .unwrap();
    let p0 = 1.0 / (1.0 + std::f64::consts::FRAC_1_SQRT_2.exp());
    let p1 = 1.0 - p0;
    let expected_dq1 = 2.0 * p0 * p1 * std::f64::consts::FRAC_1_SQRT_2;
    let near = |observed: f32, expected: f64| {
        assert!(
            (f64::from(observed) - expected).abs() < 1e-6,
            "{observed} vs {expected}"
        );
    };
    near(out.data_vec()[2], p1 - p0);
    near(grads.get(v.id).unwrap()[0], p0);
    near(grads.get(v.id).unwrap()[2], p1);
    near(grads.get(q.id).unwrap()[3], expected_dq1);
}

#[test]
fn gqa_negligible_key_cannot_induce_centering_cancellation() {
    let g = Graph::new();
    let dims = vec![1, 1, 3, 1];
    let q = g.tensor(dims.clone(), vec![1.0; 3], true).unwrap();
    let k = g
        .tensor(dims.clone(), vec![-1000.0, 0.0, 0.0], true)
        .unwrap();
    let v = g.tensor(dims, vec![1e30, 2.0, 4.0], true).unwrap();
    let out = GradTensor::causal_gqa_attention(&q, &k, &v, true).unwrap();
    let grads = g.backward_with_grad(&out, &[0.0, 0.0, 1.0], false).unwrap();
    assert_eq!(out.data_vec()[2], 3.0);
    assert_eq!(grads.get(v.id).unwrap(), &[0.0, 0.5, 0.5]);
    assert_eq!(grads.get(k.id).unwrap(), &[0.0, -0.5, 0.5]);
}

#[test]
fn gqa_still_rejects_mutated_forward_output() {
    let g = Graph::new();
    let q = g.tensor(vec![1, 1, 1, 1], vec![1.0], true).unwrap();
    let out = GradTensor::causal_gqa_attention(&q, &q, &q, true).unwrap();
    out.add_inplace_mut(&[1.0]).unwrap();
    assert!(matches!(
        g.backward(&out, false),
        Err(AutogradError::InPlaceMutationDetected { .. })
    ));
}

#[test]
fn checked_leaf_geometry_rejects_product_overflow() {
    let g = Graph::new();
    assert!(matches!(
        g.tensor(vec![usize::MAX, 2], Vec::new(), true),
        Err(AutogradError::ShapeMismatch(_))
    ));
    assert!(matches!(
        g.tensor(vec![1usize << (usize::BITS - 1), 2], Vec::new(), true),
        Err(AutogradError::ShapeMismatch(_))
    ));
    assert!(g.tensor(vec![2, 0, 3], Vec::new(), true).is_ok());
}

#[test]
fn gqa_rejects_zero_head_geometry_before_division() {
    let g = Graph::new();
    let no_heads = g.tensor(vec![1, 0, 1, 1], Vec::new(), true).unwrap();
    let one_head = g.tensor(vec![1, 1, 1, 1], vec![1.0], true).unwrap();
    let no_hd = g.tensor(vec![1, 1, 1, 0], Vec::new(), true).unwrap();
    for (q, k) in [
        (&no_heads, &no_heads),
        (&one_head, &no_heads),
        (&no_heads, &one_head),
        (&no_hd, &no_hd),
    ] {
        assert!(matches!(
            GradTensor::causal_gqa_attention(q, k, k, true),
            Err(AutogradError::ShapeMismatch(_))
        ));
    }
}

#[test]
fn gradcheck_rejects_bad_config_and_unrepresentable_perturbations() {
    let base = GradCheckConfig::default();
    for cfg in [
        GradCheckConfig { eps: 0.0, ..base },
        GradCheckConfig { eps: -1.0, ..base },
        GradCheckConfig {
            eps: f32::NAN,
            ..base
        },
        GradCheckConfig {
            atol: f32::INFINITY,
            ..base
        },
        GradCheckConfig {
            rtol: f32::NAN,
            ..base
        },
        GradCheckConfig { rtol: -1.0, ..base },
    ] {
        let result = check_gradients(&[(vec![1], vec![1.0])], cfg, |_, xs| Ok(xs[0].clone()));
        assert!(
            matches!(result, Err(AutogradError::InvalidArgument(_))),
            "{cfg:?}"
        );
    }
    let result = check_gradients(&[(vec![1], vec![1e20])], base, |_, xs| Ok(xs[0].clone()));
    assert!(matches!(result, Err(AutogradError::InvalidArgument(_))));
}

#[test]
fn gradcheck_rejects_nonfinite_inputs_outputs_gradients_and_perturbed_loss() {
    let cfg = GradCheckConfig::default();
    let result = check_gradients(&[(vec![1], vec![f32::INFINITY])], cfg, |_, xs| {
        Ok(xs[0].clone())
    });
    assert!(matches!(result, Err(AutogradError::InvalidArgument(_))));
    // Finite input, invalid analytical loss.
    let result = check_gradients(&[(vec![1], vec![-1.0])], cfg, |_, xs| Ok(xs[0].sqrt()));
    assert!(matches!(result, Err(AutogradError::InvalidArgument(_))));
    // Finite analytical loss but a singular analytical derivative.
    let result = check_gradients(&[(vec![1], vec![0.0])], cfg, |_, xs| Ok(xs[0].sqrt()));
    assert!(matches!(result, Err(AutogradError::InvalidArgument(_))));
    // Finite analytical loss and derivative; negative perturbation exits the domain.
    let result = check_gradients(&[(vec![1], vec![0.0005])], cfg, |_, xs| Ok(xs[0].sqrt()));
    assert!(matches!(result, Err(AutogradError::InvalidArgument(_))));
}

#[test]
fn gradcheck_uses_representable_endpoint_spacing_for_finite_inputs() {
    // ULP is 1 near 1e7. Requested +/-0.6 rounds to +/-1: identity still has derivative 1.
    let cfg = GradCheckConfig {
        eps: 0.6,
        atol: 0.0,
        rtol: 0.0,
    };
    let report = check_gradients(&[(vec![1], vec![1e7])], cfg, |_, xs| Ok(xs[0].clone())).unwrap();
    assert!(report.passed);
    assert_eq!(report.elements_checked, 1);
    assert_eq!(report.max_abs_err, 0.0);
}
