use ns_autograd::Graph;
use ns_loss::{BceWithLogitsLoss, FusedChunkedLinearCrossEntropy, NllLoss, Reduction};

#[test]
fn bce_signed_zero_and_saturated_finite_logits_match_independent_logistic_derivative() {
    let graph = Graph::new();
    let xs = [0.0f32, -0.0, 0.0, -0.0, -30.0, 30.0, 1.25, -2.0];
    let ys = [0.0f32, 1.0, 0.25, 0.75, 1.0, 0.0, 0.2, 0.8];
    let logits = graph.tensor(vec![xs.len()], xs.to_vec(), true).unwrap();
    let targets = graph.tensor(vec![ys.len()], ys.to_vec(), false).unwrap();
    let criterion = BceWithLogitsLoss {
        reduction: Reduction::Sum,
    };
    let loss = criterion.forward(&logits, &targets).unwrap();
    let actual = loss.backward().unwrap();
    let gradients = actual.get(logits.id).unwrap();
    let mut expected_loss = 0.0;
    for (i, (&x, &y)) in xs.iter().zip(&ys).enumerate() {
        let x = f64::from(x);
        let y = f64::from(y);
        let expected = 1.0 / (1.0 + (-x).exp()) - y;
        // Independent sigmoid derivative of Bernoulli log likelihood.
        assert!(
            (f64::from(gradients[i]) - expected).abs() < 2e-6,
            "logit {x} y {y}: {} vs {expected}",
            gradients[i]
        );
        expected_loss += x.max(0.0) - x * y + (-x.abs()).exp().ln_1p();
    }
    assert!((f64::from(loss.item().unwrap()) - expected_loss).abs() < 1e-5);
    assert_eq!(&gradients[..4], &[0.5, -0.5, 0.25, -0.25]);
}

#[test]
fn direct_zero_chunk_and_overflowing_extents_return_typed_errors() {
    // Public field construction bypasses the legacy constructor's clamp.
    let zero = FusedChunkedLinearCrossEntropy {
        chunk_size: 0,
        ..Default::default()
    };
    assert!(
        zero.forward_and_backward(&[0.0], &[0.0], 1, 1, 1, &[0], 1.0)
            .is_err()
    );
    let valid = FusedChunkedLinearCrossEntropy::default();
    assert!(
        valid
            .forward_and_backward(&[], &[], usize::MAX, 2, 1, &[], 1.0)
            .is_err()
    );
    assert!(
        valid
            .forward_and_backward(&[], &[], 0, 2, usize::MAX, &[], 1.0)
            .is_err()
    );
    assert!(
        valid
            .forward_and_backward(&[], &[], 1, 0, 1, &[0], 1.0)
            .is_err()
    );
    assert!(
        valid
            .forward_and_backward(&[0.0], &[], 1, 1, 0, &[0], 1.0)
            .is_err()
    );
    assert!(
        valid
            .forward_and_backward(&[1.0], &[1.0], 1, 1, 1, &[1], 1.0)
            .is_err()
    );
    let zero_targets = valid
        .forward_and_backward(&[f32::NAN], &[0.0], 1, 1, 1, &[-100], 1.0)
        .unwrap();
    assert_eq!(zero_targets.valid_tokens, 0);
    assert_eq!(zero_targets.loss, 0.0);
    assert_eq!(zero_targets.grad_hidden, [0.0]);
    assert_eq!(zero_targets.grad_weight, [0.0]);
}

#[test]
fn nll_gathers_only_scored_targets_and_all_ignored_has_zero_gradient() {
    let graph = Graph::new();
    let x = graph
        .tensor(
            vec![2, 3],
            vec![
                -0.25,
                f32::NEG_INFINITY,
                -1.0,
                f32::NAN,
                f32::NEG_INFINITY,
                f32::NAN,
            ],
            true,
        )
        .unwrap();
    let (loss, n) = NllLoss::default().forward(&x, &[0, -100]).unwrap();
    assert_eq!(n, 1);
    assert_eq!(loss.item().unwrap(), 0.25);
    assert_eq!(
        loss.backward().unwrap().get(x.id).unwrap(),
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    let graph = Graph::new();
    let invalid = graph
        .tensor(vec![2, 2], vec![f32::NEG_INFINITY; 4], true)
        .unwrap();
    let (loss, n) = NllLoss::default().forward(&invalid, &[-100, -100]).unwrap();
    assert_eq!(n, 0);
    assert_eq!(loss.item().unwrap(), 0.0);
    assert_eq!(loss.backward().unwrap().get(invalid.id).unwrap(), [0.0; 4]);
    let empty = graph.tensor(vec![2, 0], vec![], true).unwrap();
    assert!(NllLoss::default().forward(&empty, &[-100, -100]).is_err());
}
