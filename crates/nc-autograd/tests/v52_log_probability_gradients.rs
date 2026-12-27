use nc_autograd::Graph;

// This is the log_softmax -> target gather operation sequence used by the
// native policy trainer, including a masked class which must not receive grad.
#[test]
fn gathered_policy_logps_and_gradients_respect_uniform_categorical_mass() {
    let graph = Graph::new();
    let x = graph
        .tensor(
            vec![1, 2, 3],
            vec![1e30, 1e30, 1e30, -1e30, f32::NEG_INFINITY, -1e30],
            true,
        )
        .unwrap();
    let logps = x.log_softmax(2).unwrap();
    let selected = logps.gather(2, &[1, 2, 1], &[1, 2]).unwrap();
    let actual = selected.data_vec();
    for (&found, expected) in actual.iter().zip([-(3.0_f64).ln(), -(2.0_f64).ln()]) {
        assert!(
            (f64::from(found) - expected).abs() < 2e-7,
            "{found} vs {expected}"
        );
    }
    let grads = selected.sum_all().backward().unwrap();
    let dx = grads.get(x.id).unwrap();
    // d log p(target)/d x_j = 1{j=target} - p(j).
    let expected = [-1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0, -0.5, 0.0, 0.5];
    for (&found, expected) in dx.iter().zip(expected) {
        assert!(
            (f64::from(found) - expected).abs() < 2e-7,
            "{found} vs {expected}"
        );
    }
    for row in dx.as_chunks::<3>().0 {
        let residual: f64 = row.iter().map(|&v| f64::from(v)).sum();
        assert!(
            residual.abs() < 2e-7,
            "gradient under a uniform logit shift: {residual}"
        );
    }
}
