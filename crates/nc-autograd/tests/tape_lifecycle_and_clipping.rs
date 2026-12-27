use nc_autograd::{AutogradError, Graph, Parameter, ParameterStore};

#[test]
fn rejected_targets_do_not_consume_the_live_tape() {
    let g = Graph::new();
    let x = g.tensor(vec![1], vec![3.0], true).unwrap();
    let consumed = x.mul(&x).unwrap();
    let grads = consumed.backward().unwrap();
    assert_eq!(grads.get(x.id), Some([6.0].as_slice()));
    assert!(matches!(
        g.backward(&consumed, true),
        Err(AutogradError::GraphDetached(_))
    ));

    // Both graphs now have a live node at the same arena index as the consumed one.
    let other = Graph::new();
    let y = other.tensor(vec![1], vec![7.0], true).unwrap();
    let foreign = y.mul(&y).unwrap();
    let live = x.scale(3.0);
    for rejected in [&foreign, &consumed] {
        assert_eq!(g.build_execution_plan(rejected).total_nodes, 0);
        for retain in [true, false] {
            assert!(matches!(
                g.backward(rejected, retain),
                Err(AutogradError::GraphDetached(_))
            ));
            assert_eq!(g.node_count(), 1);
        }
    }
    assert_eq!(live.backward().unwrap().get(x.id), Some([3.0].as_slice()));
    assert_eq!(
        foreign.backward().unwrap().get(y.id),
        Some([14.0].as_slice())
    );
}

#[test]
fn reachable_orphaned_inputs_fail_not_silent_leaf_gradients() {
    let g = Graph::new();
    let x = g.tensor(vec![1], vec![2.0], true).unwrap();
    let stale = x.mul(&x).unwrap();
    g.clear();
    let reusing_stale = stale.scale(3.0);
    let other = Graph::new();
    let y = other.tensor(vec![1], vec![4.0], true).unwrap();
    let foreign = y.mul(&y).unwrap();
    let mixed = x.mul(&foreign).unwrap();
    for orphan in [&reusing_stale, &mixed] {
        assert!(matches!(
            g.backward(orphan, true),
            Err(AutogradError::GraphDetached(_))
        ));
    }
    // Unrelated branches are skipped. A detached foreign input is an ordinary constant.
    let valid = x.mul(&foreign.detach()).unwrap();
    assert_eq!(valid.backward().unwrap().get(x.id), Some([16.0].as_slice()));
}

#[test]
fn retained_and_consuming_backward_match_independent_tied_weight_difference() {
    let g = Graph::new();
    let vals = [-1.25, 0.125, 3.75];
    let p = Parameter::new("shared", vec![3], vals.to_vec()).unwrap();
    let a = g.param(&p);
    let b = g.param(&p);
    let square = a.mul(&b).unwrap();
    let loss = square.mul(&a).unwrap().add(&square).unwrap().sum_all();
    let objective = |v: f64| v * v * (v + 1.0);
    let h = 1e-5;
    for retain in [true, false] {
        let grads = g.backward(&loss, retain).unwrap();
        assert_eq!(grads.len(), 1);
        for (&value, &grad) in vals.iter().zip(grads.get(p.id).unwrap()) {
            let v = f64::from(value);
            let reference = (objective(v + h) - objective(v - h)) / (2.0 * h);
            assert!((f64::from(grad) - reference).abs() < 1e-6);
        }
    }
    assert_eq!(g.node_count(), 0);
}

#[test]
fn finite_gradients_still_clip_when_the_global_norm_exceeds_f32() {
    let p = Parameter::new("wide", vec![2], vec![0.0; 2]).unwrap();
    p.accumulate_grad(&[f32::MAX, -f32::MAX]);
    let mut store = ParameterStore::new();
    store.register(p.clone());
    assert!(store.clip_grad_norm(1.0).is_infinite()); // pre-clip norm cannot fit f32
    let c = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(p.grad_vec().unwrap(), [c, -c]);
}
