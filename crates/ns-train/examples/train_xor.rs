//! Stage A Example 2: Training a non-linear 2-layer MLP on XOR (`ns-nn::Sequential`).

use ns_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng::seed_from_u64(1337);
    let net = Sequential::new()
        .with(Linear::new(
            "fc1",
            2,
            16,
            true,
            InitScheme::KaimingUniform,
            &mut rng,
        )?)
        .with(Activation::Silu)
        .with(Linear::new(
            "fc2",
            16,
            1,
            true,
            InitScheme::XavierUniform,
            &mut rng,
        )?);

    let store = net.param_store();
    let loss_fn = MseLoss::new(Reduction::Mean);
    let mut opt = AdamW::new(AdamWConfig {
        lr: 0.05,
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });

    let x_data = vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let y_data = vec![0.0f32, 1.0, 1.0, 0.0];

    let mut final_loss = f32::INFINITY;
    for step in 1..=300 {
        let g = Graph::new();
        let x = g.tensor(vec![4, 2], x_data.clone(), false)?;
        let y = g.tensor(vec![4, 1], y_data.clone(), false)?;
        let out = net.forward(&x)?;
        let loss = loss_fn.forward(&out, &y)?;
        final_loss = loss.data_vec()[0];

        opt.zero_grad(&store);
        let grads = loss.backward()?;
        store.accumulate_from(&grads, 1.0);
        opt.step(&store);

        if step == 1 || step % 60 == 0 {
            println!("step {step:>3} | xor_mse = {final_loss:.6}");
        }
    }

    let g = Graph::new();
    let x = g.tensor(vec![4, 2], x_data, false)?;
    let preds = net.forward(&x)?.data_vec();
    println!("Predictions: {preds:?} (expected [0, 1, 1, 0])");
    assert!(final_loss < 1e-3, "XOR did not converge: {final_loss}");
    Ok(())
}
