use nc_autograd::{AutogradError, GradTensor, Graph};
use nc_loss::FusedChunkedLinearCrossEntropy;

fn close(actual: f32, expected: f64) {
    let tolerance = 2e-7 * expected.abs().max(1.0);
    assert!(
        (f64::from(actual) - expected).abs() <= tolerance,
        "{actual} vs {expected}"
    );
}

#[test]
fn categorical_cross_entropy_preserves_uniform_loss_and_refuses_empty_vocab() {
    for smoothing in [0.0, 0.25] {
        for sum in [false, true] {
            let g = Graph::new();
            let x = g
                .tensor(
                    vec![2, 4],
                    vec![1e30, 1e30, 1e30, 1e30, -1e30, -1e30, -1e30, -1e30],
                    true,
                )
                .unwrap();
            let loss = GradTensor::cross_entropy(&x, &[0, 3], -100, smoothing, sum).unwrap();
            close(
                loss.item().unwrap(),
                (4.0_f64).ln() * if sum { 2.0 } else { 1.0 },
            );
            let grads = loss.backward().unwrap();
            let dx = grads.get(x.id).unwrap();
            let scale = (1.0 - f64::from(smoothing)) * if sum { 1.0 } else { 0.5 };
            for (row, target) in dx.as_chunks::<4>().0.iter().zip([0, 3]) {
                for (j, &v) in row.iter().enumerate() {
                    close(v, scale * if j == target { -0.75 } else { 0.25 });
                }
            }
        }
    }
    let g = Graph::new();
    let empty = g.tensor(vec![2, 0], vec![], true).unwrap();
    assert!(matches!(
        GradTensor::cross_entropy(&empty, &[-100, -100], -100, 0.0, false),
        Err(AutogradError::ShapeMismatch(_))
    ));
}

#[test]
fn fused_linear_cross_entropy_projected_gradients_match_categorical_oracle() {
    // All four logits tie on both scored tokens, but the second column of
    // the head differs between classes, giving nontrivial hidden gradients.
    let magnitude = 1e30_f32;
    let h = [magnitude, 0.0, f32::NAN, f32::NAN, -magnitude, 0.0];
    let w = [1.0, -2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 4.0];
    for smoothing in [0.0, 0.25] {
        for sum in [false, true] {
            let op = FusedChunkedLinearCrossEntropy::new(1, -100, smoothing, sum);
            let result = op
                .forward_and_backward(&h, &w, 3, 2, 4, &[0, -100, 3], 2.0)
                .unwrap();
            assert_eq!(result.valid_tokens, 2);
            close(result.loss, (4.0_f64).ln() * if sum { 2.0 } else { 1.0 });
            let a = (1.0 - f64::from(smoothing)) * if sum { 2.0 } else { 1.0 };
            // W^T (u-e_target), u=(1/4,...): mean column slope is 1.
            for (&actual, expected) in
                result
                    .grad_hidden
                    .iter()
                    .zip([0.0, 3.0 * a, 0.0, 0.0, 0.0, -3.0 * a])
            {
                close(actual, expected);
            }
            // The common class probabilities cancel for opposite input signs.
            // Only the two target rows have nonzero weight gradients.
            let step = a * f64::from(magnitude);
            for (&actual, expected) in result
                .grad_weight
                .iter()
                .zip([-step, 0.0, 0.0, 0.0, 0.0, 0.0, step, 0.0])
            {
                close(actual, expected);
            }
        }
    }
}
