//! Stage A Example 1: Linear Regression with `nc-autograd` + `nc-nn` + `nc-loss` + `nc-optim`.
//! Fits `y = 2.5 * x1 - 1.5 * x2 + 0.7` in pure Rust with zero external dependencies.

use nc_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng::seed_from_u64(42);
    let model = Linear::new("lin", 2, 1, true, InitScheme::XavierUniform, &mut rng)?;
    let store = model.param_store();
    let loss_fn = MseLoss::new(Reduction::Mean);
    let mut opt = AdamW::new(AdamWConfig {
        lr: 0.08,
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });

    // Synthetic dataset: 64 samples of (x1, x2) -> y = 2.5*x1 - 1.5*x2 + 0.7
    let n = 64usize;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_data = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = ((i as f32) * 0.13).sin();
        let x2 = ((i as f32) * 0.29).cos();
        x_data.push(x1);
        x_data.push(x2);
        y_data.push(2.5 * x1 - 1.5 * x2 + 0.7);
    }

    let mut last_loss = f32::INFINITY;
    for step in 1..=250 {
        let g = Graph::new();
        let x = g.tensor(vec![n, 2], x_data.clone(), false)?;
        let y = g.tensor(vec![n, 1], y_data.clone(), false)?;
        let pred = model.forward(&x)?;
        let loss = loss_fn.forward(&pred, &y)?;
        last_loss = loss.data_vec()[0];

        opt.zero_grad(&store);
        let grads = loss.backward()?;
        store.accumulate_from(&grads, 1.0);
        opt.step(&store);

        if step == 1 || step % 50 == 0 {
            println!("step {step:>3} | mse_loss = {last_loss:.6}");
        }
    }

    let w = model.weight.data_vec();
    let b = model
        .bias
        .as_ref()
        .map(|p| p.data_vec())
        .unwrap_or_default();
    println!(
        "Learned: w = [{:.4}, {:.4}] (target [2.5000, -1.5000]), b = {:.4} (target 0.7000)",
        w[0], w[1], b[0]
    );
    assert!(last_loss < 1e-4, "expected MSE < 1e-4, got {last_loss}");
    Ok(())
}
