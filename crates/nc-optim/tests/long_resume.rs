use nc_autograd::{Parameter, ParameterStore};
use nc_optim::{
    AdamW, AdamW8, AdamW8Config, AdamWConfig, Optimizer, OptimizerStateDict, ParamOptimState,
};

#[test]
fn adam_bias_correction_survives_the_signed_step_boundary_on_resume() {
    let standard = AdamWConfig {
        lr: 0.1,
        beta1: 0.5,
        beta2: 0.5,
        eps: 1e-8,
        weight_decay: 0.0,
        ..AdamWConfig::default()
    };
    let quant = |min_8bit_numel| AdamW8Config {
        lr: 0.1,
        beta1: 0.5,
        beta2: 0.5,
        eps: 1e-8,
        weight_decay: 0.0,
        min_8bit_numel,
        block_size: 64,
    };
    let opts: [Box<dyn Optimizer>; 3] = [
        Box::new(AdamW::new(standard)),
        Box::new(AdamW8::new(quant(256))), // exact small-parameter path
        Box::new(AdamW8::new(quant(64))),  // real quantized moment path
    ];
    for mut opt in opts {
        let p = Parameter::new("w", vec![8, 8], vec![1.0; 64]).unwrap();
        let mut store = ParameterStore::new();
        store.register(p.clone());
        let step = i32::MAX as u64;
        let mut state = OptimizerStateDict {
            global_step: step,
            ..opt.state_dict(&store)
        };
        state.params.push(ParamOptimState {
            name: "w".into(),
            step,
            exp_avg: vec![0.25; 64],
            exp_avg_sq: vec![0.25; 64],
        });
        opt.load_state_dict(&state, &store);
        p.accumulate_grad(&[1.0; 64]);
        opt.step(&store);
        // beta^step vanishes; m' = v' = (0.25 + 1)/2.
        let expect = 1.0 - 0.1 * 0.625 / (0.625_f64.sqrt() + 1e-8);
        for w in p.data_vec() {
            assert!((f64::from(w) - expect).abs() < 1e-6);
        }
        assert_eq!(opt.global_step(), step + 1);
        assert_eq!(opt.state_dict(&store).params[0].step, step + 1);
    }
}
