//! Stage A Example 3: 3-Layer MLP Classifier with `LayerNorm`, `GELU`, `CrossEntropyLoss`,
//! `AdamW`, and `CosineWithWarmup` learning rate scheduling.

use nc_train::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng::seed_from_u64(777);
    let net = Sequential::new()
        .with(Linear::new(
            "l1",
            4,
            32,
            true,
            InitScheme::KaimingUniform,
            &mut rng,
        )?)
        .with(LayerNorm::new("ln1", 32, 1e-5, true)?)
        .with(Activation::Gelu)
        .with(Linear::new(
            "l2",
            32,
            16,
            true,
            InitScheme::KaimingUniform,
            &mut rng,
        )?)
        .with(Activation::Gelu)
        .with(Linear::new(
            "head",
            16,
            4,
            true,
            InitScheme::XavierUniform,
            &mut rng,
        )?);

    let store = net.param_store();
    let ce = CrossEntropyLoss::default();
    let total_steps = 120u64;
    let sched = CosineWithWarmup::new(0.03, 0.002, 15, total_steps);
    let mut opt = AdamW::new(AdamWConfig {
        lr: sched.lr_at(0),
        weight_decay: 0.01,
        ..AdamWConfig::default()
    });

    // 4 linearly-separable + nonlinear quadrant clusters in R^4
    let n = 64usize;
    let mut x_data = Vec::with_capacity(n * 4);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        let cls = i % 4;
        let sx = if cls & 1 == 0 { 1.0f32 } else { -1.0 };
        let sy = if cls & 2 == 0 { 1.0f32 } else { -1.0 };
        let jitter = ((i as f32) * 0.37).sin() * 0.25;
        x_data.extend_from_slice(&[
            sx + jitter,
            sy - jitter,
            sx * sy,
            (i as f32 * 0.1).cos() * 0.2,
        ]);
        targets.push(cls as i64);
    }

    let mut final_loss = f32::INFINITY;
    for step in 0..total_steps {
        let lr = sched.lr_at(step);
        opt.set_lr(lr);

        let g = Graph::new();
        let x = g.tensor(vec![n, 4], x_data.clone(), false)?;
        let logits = net.forward(&x)?;
        let (loss, _) = ce.forward(&logits, &targets)?;
        final_loss = loss.data_vec()[0];

        opt.zero_grad(&store);
        let grads = loss.backward()?;
        store.accumulate_from(&grads, 1.0);
        let _ = store.clip_grad_norm(1.0);
        opt.step(&store);

        if step == 0 || (step + 1) % 30 == 0 {
            println!(
                "step {:>3} | lr={lr:.5} | ce_loss={final_loss:.6}",
                step + 1
            );
        }
    }

    assert!(
        final_loss < 0.05,
        "MLP CE loss did not converge: {final_loss}"
    );
    println!("3-layer MLP converged cleanly (final CE loss = {final_loss:.6}).");
    Ok(())
}
