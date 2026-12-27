//! Deterministic two-choice DPO integration experiment; not an LLM benchmark.
//! Run: cargo run --locked -j 1 -p nc-loss --example phase_v_preference_probe
use nc_loss::preference::{PreferencePair, dpo_loss};

const SEED: u64 = 20_261_224;
const STEPS: usize = 96;
type Pair = (i32, i32);

// Each class is equally represented; swapped inputs form distinct examples.
fn pairs(offset: i32) -> Vec<Pair> {
    let mut state = SEED.wrapping_add(offset as u64);
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        offset + ((state >> 32) % 32) as i32
    };
    let mut out = Vec::new();
    while out.len() < 64 {
        let (a, b) = (draw(), draw());
        if a != b && !out.contains(&(a, b)) {
            out.extend([(a, b), (b, a)]);
        }
    }
    out
}

fn features((a, b): Pair) -> [f64; 2] {
    [a as f64 / 16., b as f64 / 16.]
}

fn logit(w: [f64; 2], ab: Pair) -> f64 {
    let x = features(ab);
    w[0] * x[0] + w[1] * x[1]
}

fn log_sigmoid(x: f64) -> f32 {
    (-(-x).max(0.) - (-x.abs()).exp().ln_1p()) as f32
}

// Oracle preference: answer YES if and only if a>b; never used as feature.
fn objective(w: [f64; 2], rows: &[Pair], reverse: bool) -> (f64, [f64; 2]) {
    let mut batch = Vec::new();
    let mut signs = Vec::new();
    for &ab in rows {
        let s = if (ab.0 > ab.1) ^ reverse { 1. } else { -1. };
        let z = logit(w, ab);
        batch.push(PreferencePair {
            policy_preferred: log_sigmoid(s * z),
            policy_rejected: log_sigmoid(-s * z),
            reference_preferred: -std::f32::consts::LN_2,
            reference_rejected: -std::f32::consts::LN_2,
        });
        signs.push(s);
    }
    let out = dpo_loss(1., &batch).expect("fixed probe inputs are valid");
    let mut grad = [0.; 2];
    for ((&ab, &s), g) in rows.iter().zip(&signs).zip(&out.policy_gradients) {
        // d(log p_pref - log p_rej)/dz = s for the binary logistic policy.
        debug_assert_eq!(g[0], -g[1]);
        for (d, x) in grad.iter_mut().zip(features(ab)) {
            *d += f64::from(g[0]) * s * x;
        }
    }
    (out.loss, grad)
}

fn fit(train: &[Pair], reverse: bool) -> [f64; 2] {
    let mut w = [0.; 2];
    for _ in 0..STEPS {
        let (_, g) = objective(w, train, reverse);
        for (wi, gi) in w.iter_mut().zip(g) {
            *wi -= 0.5 * gi;
        }
    }
    w
}

fn evaluate(w: [f64; 2], test: &[Pair]) -> (usize, f64) {
    let correct = test
        .iter()
        .filter(|&&ab| (logit(w, ab) > 0.) == (ab.0 > ab.1))
        .count();
    (correct, objective(w, test, false).0)
}

fn main() {
    let train = pairs(1);
    let test = pairs(65);
    let baseline = evaluate([0.; 2], &test);
    let fitted = evaluate(fit(&train, false), &test);
    let reversed = evaluate(fit(&train, true), &test);
    println!(
        "task=synthetic_integer_comparison policy=two_scalar_logistic seed={SEED} steps={STEPS} train_pairs={} heldout_pairs={}",
        train.len(),
        test.len()
    );
    println!("condition,correct,total,heldout_dpo_nll");
    for (name, (correct, loss)) in [
        ("uniform", baseline),
        ("dpo", fitted),
        ("reversed_labels", reversed),
    ] {
        println!("{name},{correct},{},{loss:.6}", test.len());
    }
    assert!(fitted.0 > baseline.0 && fitted.1 < baseline.1);
    assert!(reversed.0 < baseline.0 && reversed.1 > baseline.1);
}
