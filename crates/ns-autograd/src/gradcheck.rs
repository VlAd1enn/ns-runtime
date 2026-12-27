//! Central finite-difference numerical gradient checker (`ns-autograd::gradcheck`).
//!
//! Verifies analytical reverse-mode gradients against numerical central differences
//! across arbitrary multi-input differentiable graphs using the actual representable FP32
//! perturbation endpoints. Invalid or nonfinite probes return an error, never a passing report.

use crate::tape::{AutogradError, GradTensor, Graph};

/// Configuration for numerical gradient checking.
#[derive(Debug, Clone, Copy)]
pub struct GradCheckConfig {
    /// Perturbation step size (default `1e-3` for FP32 forward passes).
    pub eps: f32,
    /// Absolute error tolerance.
    pub atol: f32,
    /// Relative error tolerance.
    pub rtol: f32,
}

impl Default for GradCheckConfig {
    fn default() -> Self {
        Self {
            eps: 1e-3,
            atol: 2e-3,
            rtol: 2e-2,
        }
    }
}

/// Summary report returned by [`check_gradients`].
#[derive(Debug, Clone)]
pub struct GradCheckReport {
    pub passed: bool,
    pub inputs_checked: usize,
    pub elements_checked: usize,
    pub max_abs_err: f32,
    pub max_rel_err: f32,
    pub worst_detail: String,
}

/// Checks analytical gradients of scalar loss `loss_fn(graph, inputs)` against central finite differences.
pub fn check_gradients<F>(
    input_specs: &[(Vec<usize>, Vec<f32>)],
    cfg: GradCheckConfig,
    loss_fn: F,
) -> Result<GradCheckReport, AutogradError>
where
    F: Fn(&Graph, &[GradTensor]) -> Result<GradTensor, AutogradError>,
{
    if !cfg.eps.is_finite()
        || cfg.eps <= 0.0
        || !cfg.atol.is_finite()
        || cfg.atol < 0.0
        || !cfg.rtol.is_finite()
        || cfg.rtol < 0.0
    {
        return Err(AutogradError::InvalidArgument(
            "gradcheck requires finite eps > 0 and finite tolerances >= 0".into(),
        ));
    }
    // 1. Analytical forward + backward
    let g_ana = Graph::new();
    let mut t_in = Vec::with_capacity(input_specs.len());
    for (i, (shape, data)) in input_specs.iter().enumerate() {
        if let Some(j) = data.iter().position(|v| !v.is_finite()) {
            return Err(AutogradError::InvalidArgument(format!(
                "gradcheck input[{i}] elem[{j}] is not finite"
            )));
        }
        t_in.push(g_ana.tensor(shape.clone(), data.clone(), true)?);
    }
    let loss = loss_fn(&g_ana, &t_in)?;
    if !loss.item()?.is_finite() {
        return Err(AutogradError::InvalidArgument(
            "gradcheck analytical scalar loss is not finite".into(),
        ));
    }
    let store = g_ana.backward(&loss, false)?;

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut passed = true;
    let mut worst_detail = String::from("ok");
    let mut elements_checked = 0usize;

    // 2. Central finite differences on every element of every input
    for (in_idx, (shape, base_data)) in input_specs.iter().enumerate() {
        let ana_grad = store
            .get(t_in[in_idx].id)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0.0f32; base_data.len()]);

        if ana_grad.len() != base_data.len() {
            return Err(AutogradError::ShapeMismatch(format!(
                "gradcheck input[{in_idx}]: analytical gradient length mismatch"
            )));
        }
        for (elem_idx, (&base, &analytical)) in base_data.iter().zip(&ana_grad).enumerate() {
            if !analytical.is_finite() {
                return Err(AutogradError::InvalidArgument(format!(
                    "gradcheck input[{in_idx}] elem[{elem_idx}]: nonfinite analytical derivative"
                )));
            }
            let plus = base + cfg.eps;
            let minus = base - cfg.eps;
            if !plus.is_finite() || !minus.is_finite() || plus <= base || minus >= base {
                return Err(AutogradError::InvalidArgument(format!(
                    "gradcheck input[{in_idx}] elem[{elem_idx}]: no finite two-sided perturbation"
                )));
            }
            let mut plus_specs = input_specs.to_vec();
            let mut minus_specs = input_specs.to_vec();
            plus_specs[in_idx].1[elem_idx] = plus;
            minus_specs[in_idx].1[elem_idx] = minus;

            let gp = Graph::inference_mode();
            let tp: Vec<GradTensor> = plus_specs
                .iter()
                .map(|(s, d)| gp.tensor(s.clone(), d.clone(), false))
                .collect::<Result<_, _>>()?;
            let lp = loss_fn(&gp, &tp)?.item()?;

            let gm = Graph::inference_mode();
            let tm: Vec<GradTensor> = minus_specs
                .iter()
                .map(|(s, d)| gm.tensor(s.clone(), d.clone(), false))
                .collect::<Result<_, _>>()?;
            let lm = loss_fn(&gm, &tm)?.item()?;

            if !lp.is_finite() || !lm.is_finite() {
                return Err(AutogradError::InvalidArgument(format!(
                    "gradcheck input[{in_idx}] elem[{elem_idx}]: nonfinite perturbed loss"
                )));
            }
            let num_g = (f64::from(lp) - f64::from(lm)) / (f64::from(plus) - f64::from(minus));
            let ana_g = f64::from(analytical);
            let abs_err = (ana_g - num_g).abs();
            let denom = ana_g.abs().max(num_g.abs()).max(1e-7);
            let rel_err = ((ana_g - num_g).abs() / denom) as f32;

            if abs_err > f64::from(max_abs) {
                max_abs = abs_err as f32;
            }
            if rel_err > max_rel {
                max_rel = rel_err;
            }
            if abs_err > f64::from(cfg.atol) + f64::from(cfg.rtol) * num_g.abs() {
                passed = false;
                worst_detail = format!(
                    "input[{in_idx}] shape={shape:?} elem[{elem_idx}]: analytical={ana_g:.6} numerical={num_g:.6} abs_err={abs_err:.6}"
                );
            }
            elements_checked += 1;
        }
    }

    Ok(GradCheckReport {
        passed,
        inputs_checked: input_specs.len(),
        elements_checked,
        max_abs_err: max_abs,
        max_rel_err: max_rel,
        worst_detail,
    })
}
