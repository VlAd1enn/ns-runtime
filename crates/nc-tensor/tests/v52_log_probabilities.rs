use nc_tensor::{Tensor, ops};

// A transposed view gives one normalization row per column in the source.
// Listed probabilities follow directly from the ratios of unnormalized weights;
// no call to another softmax implementation is used as the reference.
#[test]
fn log_softmax_normalizes_tied_and_shifted_finite_rows() {
    let a = 16_777_216.0_f32;
    let x = Tensor::from_f32(
        &[
            1e30,
            -1e30,
            a,
            f32::MAX,
            1e30,
            -1e30,
            a - 1.0,
            f32::NEG_INFINITY,
            1e30,
            -1e30,
            a - 2.0,
            f32::MAX,
        ],
        [3, 4],
    )
    .unwrap()
    .transpose(0, 1)
    .unwrap();
    let tail = (-1.0_f64).exp();
    let z = 1.0 + tail + tail * tail;
    let probabilities = [
        [1.0 / 3.0; 3],
        [1.0 / 3.0; 3],
        [1.0 / z, tail / z, tail * tail / z],
        [0.5, 0.0, 0.5],
    ];
    let result = ops::log_softmax_last_dim(&x).unwrap().to_vec_f32().unwrap();
    for (row, expected) in result.as_chunks::<3>().0.iter().zip(probabilities) {
        for (&logp, p) in row.iter().zip(expected) {
            if p == 0.0 {
                assert_eq!(logp, f32::NEG_INFINITY);
            } else {
                assert!((f64::from(logp) - p.ln()).abs() < 2e-7, "{logp} vs ln({p})");
            }
        }
        let mass: f64 = row.iter().map(|&v| f64::from(v).exp()).sum();
        assert!((mass - 1.0).abs() < 2e-7, "total probability {mass}");
    }
}
