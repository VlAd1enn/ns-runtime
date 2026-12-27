use nc_nn::presets::{rustai_5m, rustai_25m, rustai_100m};
use nc_train::{policy_trainer::Dpo25Admission, prelude::*};

#[test]
fn explicit_geometry_and_checked_resource_budget_are_fail_closed() {
    let c = rustai_25m();
    let plan = Dpo25Admission::new(&c, 2152).unwrap();
    assert_eq!(plan.weight_bytes(), 100_707_840);
    assert_eq!(plan.activation_reserve_bytes(), 376_700_928);
    assert_eq!(plan.required_bytes(), 2_256_461_824);
    for mib in [0, 1, 2151, 4097, u64::MAX] {
        assert!(Dpo25Admission::new(&c, mib).is_err());
    }
    for mut bad in [rustai_5m(), rustai_100m(), c.clone()] {
        if bad == c {
            // Same number of parameters: refuse unknown context allocation.
            bad.max_seq_len += 1;
            assert_eq!(bad.param_count(), c.param_count());
        }
        assert!(Dpo25Admission::new(&bad, 4096).is_err());
    }
}

fn trainer() -> CpuTransformerTrainer {
    let c = ModelConfig {
        vocab_size: 8,
        d_model: 8,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 16,
        max_seq_len: 12,
        ..Default::default()
    };
    let m = CausalLanguageModel::new(c.clone(), 0.1, 7).unwrap();
    CpuTransformerTrainer::new(
        m,
        TrainingConfig {
            model_config: c,
            max_lr: 0.01,
            min_lr: 0.01,
            lr_schedule: "constant".into(),
            warmup_steps: 0,
            grad_clip: 0.,
            weight_decay: 0.,
            precision: Precision::Fp32,
            ..Default::default()
        },
        3,
    )
    .unwrap()
}

#[test]
fn detached_initial_scores_match_independent_frozen_reference_across_updates() {
    let mut cached = trainer();
    let mut old = trainer();
    let mut reference = trainer().model;
    let (prompt, a, b) = ([1, 2], [3, 0], [4, 0]);
    let plan = Dpo25Admission::new(&rustai_25m(), 3072).unwrap();
    assert!(
        cached
            .prepare_initial_dpo_pair(&prompt, &a, &b, Some(plan))
            .is_err()
    );
    assert!(
        cached
            .prepare_initial_dpo_pair(&prompt, &a, &a, None)
            .is_err()
    );
    let initial = cached.model.state_dict();
    let x = cached
        .prepare_initial_dpo_pair(&prompt, &a, &b, None)
        .unwrap();
    let y = old
        .prepare_dpo_pair(&mut reference, &prompt, &a, &b)
        .unwrap();
    assert_eq!(initial, cached.model.state_dict());
    assert!(cached.model.is_training());
    for i in 0..2 {
        let c = cached.dpo_step(std::slice::from_ref(&x), 1.).unwrap();
        let f = old.dpo_step(std::slice::from_ref(&y), 1.).unwrap();
        assert!(c.applied && f.applied);
        assert!((c.loss - f.loss).abs() < 1e-7);
        assert!((c.grad_norm - f.grad_norm).abs() < 1e-6);
        if i == 0 {
            assert!((c.loss - std::f64::consts::LN_2).abs() < 1e-7);
        }
        assert!(
            cached
                .prepare_initial_dpo_pair(&prompt, &a, &b, None)
                .is_err()
        );
    }
    assert_eq!(initial, reference.state_dict());
    let final_old = old.model.state_dict();
    for (name, (_, v)) in cached.model.state_dict() {
        let (shape, w) = &final_old[&name];
        assert_eq!(shape.iter().product::<usize>(), v.len());
        assert!(v.iter().zip(w).all(|(a, b)| (a - b).abs() <= 1e-6));
    }
}
