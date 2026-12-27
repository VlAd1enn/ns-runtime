//! Comprehensive reverse-mode autograd test suite (`ns-autograd`):
//! 1. Central finite-difference `gradcheck` across ALL 35+ Section 10 operators.
//! 2. Edge cases: N-D broadcasting, duplicate embedding token IDs, tied/shared weights,
//!    in-place mutation version detection, `no_grad` / `inference_mode` / `detach`,
//!    tape memory release after backward, all-masked cross-entropy sequences.
//! 3. Stage A real training convergence: Linear Regression, XOR 2-layer MLP, and 3-layer MLP.

use ns_autograd::{
    AutogradError, GradCheckConfig, GradTensor, Graph, Parameter, ParameterStore, check_gradients,
};
use ns_core::RopeStyle;

fn deterministic_vec(len: usize, seed: u64, scale: f32, offset: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32); // [0, 1)
            (u * 2.0 - 1.0) * scale + offset
        })
        .collect()
}

fn weighted_scalar(g: &Graph, t: &GradTensor, seed: u64) -> Result<GradTensor, AutogradError> {
    let w_data = deterministic_vec(t.numel(), seed, 0.8, 0.1);
    let w = g.tensor(t.shape(), w_data, false)?;
    Ok(t.mul(&w)?.sum_all())
}

fn assert_gradcheck<F>(name: &str, specs: &[(Vec<usize>, Vec<f32>)], cfg: GradCheckConfig, f: F)
where
    F: Fn(&Graph, &[GradTensor]) -> Result<GradTensor, AutogradError>,
{
    let rep = check_gradients(specs, cfg, f).unwrap_or_else(|e| panic!("{name} failed: {e}"));
    assert!(
        rep.passed,
        "{name} gradcheck FAILED: {} (max_abs={:.6}, max_rel={:.6})",
        rep.worst_detail, rep.max_abs_err, rep.max_rel_err
    );
}

#[test]
fn gradcheck_arithmetic_and_broadcasting() {
    let cfg = GradCheckConfig::default();
    let a = deterministic_vec(2 * 3 * 4, 101, 1.0, 0.0);
    let b = deterministic_vec(3, 102, 0.8, 1.5); // strictly positive for safe div
    let c = deterministic_vec(4, 103, 0.7, 0.2);

    assert_gradcheck(
        "add/sub/mul/div N-D broadcast",
        &[(vec![2, 3, 4], a), (vec![1, 3, 1], b), (vec![4], c)],
        cfg,
        |g, ins| {
            let x = ins[0].add(&ins[1])?;
            let y = x.mul(&ins[2])?;
            let z = y.sub(&ins[1])?.div(&ins[1])?;
            weighted_scalar(g, &z, 109)
        },
    );
}

#[test]
fn gradcheck_unary_math_ops() {
    let cfg = GradCheckConfig::default();
    let pos = deterministic_vec(12, 201, 0.4, 1.8); // in [1.4, 2.2] safe for log/sqrt/rsqrt/pow
    assert_gradcheck(
        "neg/scale/add_scalar/exp/log/pow/sqrt/rsqrt",
        &[(vec![3, 4], pos)],
        cfg,
        |g, ins| {
            let x = &ins[0];
            let t1 = x.neg().scale(0.3).add_scalar(2.0);
            let t2 = x.exp().scale(0.1).add(&x.log())?;
            let t3 = x.pow_scalar(1.7).add(&x.sqrt())?.add(&x.rsqrt())?;
            let out = t1.add(&t2)?.add(&t3)?;
            weighted_scalar(g, &out, 205)
        },
    );
}

#[test]
fn gradcheck_reductions_sum_mean_var_max() {
    let cfg = GradCheckConfig::default();
    // Spread distinct values so max_dim has no ties near eps perturbation
    let x: Vec<f32> = (0..24)
        .map(|i| -1.1 + 0.13 * (i as f32) + ((i * 7) % 5) as f32 * 0.17)
        .collect();

    assert_gradcheck(
        "sum_all + mean_all",
        &[(vec![2, 3, 4], x.clone())],
        cfg,
        |_g, ins| {
            ins[0]
                .sum_all()
                .scale(0.4)
                .add(&ins[0].mean_all().scale(1.3))
        },
    );

    assert_gradcheck(
        "sum_dim + mean_dim",
        &[(vec![2, 3, 4], x.clone())],
        cfg,
        |g, ins| {
            let s1 = ins[0].sum_dim(1, true)?;
            let m1 = ins[0].mean_dim(1, true)?;
            let combined = s1.add(&m1)?;
            weighted_scalar(g, &combined, 301)
        },
    );

    assert_gradcheck(
        "var_dim unbiased & biased",
        &[(vec![2, 3, 4], x.clone())],
        cfg,
        |g, ins| {
            let v1 = ins[0].var_dim(2, true, false)?;
            let v2 = ins[0].var_dim(2, false, false)?;
            let combined = v1.add(&v2)?;
            weighted_scalar(g, &combined, 302)
        },
    );

    assert_gradcheck("max_dim", &[(vec![2, 3, 4], x)], cfg, |g, ins| {
        let m = ins[0].max_dim(2, false)?;
        weighted_scalar(g, &m, 303)
    });
}

#[test]
fn gradcheck_shape_and_structural_ops() {
    let cfg = GradCheckConfig::default();
    let a = deterministic_vec(2 * 3 * 4, 401, 1.0, 0.0);
    let b = deterministic_vec(2 * 2 * 4, 402, 1.0, 0.0);
    let c = deterministic_vec(4, 403, 1.0, 0.0);

    assert_gradcheck(
        "reshape/view/transpose/permute/slice/narrow/split/concat/broadcast",
        &[(vec![2, 3, 4], a), (vec![2, 2, 4], b), (vec![1, 4], c)],
        cfg,
        |g, ins| {
            let cat = GradTensor::concat(&[&ins[0], &ins[1]], 1)?; // [2, 5, 4]
            let parts = cat.split(&[2, 3], 1)?;
            let sl = parts[1].narrow(1, 1, 2)?; // [2, 2, 4]
            let p = sl.permute(vec![0, 2, 1])?.transpose(1, 2)?; // [2, 2, 4]
            let r = p.reshape(vec![4, 4])?.view(vec![2, 2, 4])?.contiguous();
            let bc = ins[2].broadcast_to(vec![2, 2, 4])?;
            let out = r.add(&bc)?;
            weighted_scalar(g, &out, 409)
        },
    );
}

#[test]
fn gradcheck_linalg_dot_matmul_batched_linear() {
    let cfg = GradCheckConfig::default();
    let u = deterministic_vec(7, 501, 1.0, 0.0);
    let v = deterministic_vec(7, 502, 1.0, 0.0);
    assert_gradcheck("dot", &[(vec![7], u), (vec![7], v)], cfg, |_g, ins| {
        ins[0].dot(&ins[1])
    });

    // Batched MatMul with batch broadcasting: [2, 3, 4] @ [1, 4, 5] -> [2, 3, 5]
    let ma = deterministic_vec(2 * 3 * 4, 503, 0.7, 0.0);
    let mb = deterministic_vec(4 * 5, 504, 0.7, 0.0);
    assert_gradcheck(
        "batched matmul with broadcast",
        &[(vec![2, 3, 4], ma), (vec![1, 4, 5], mb)],
        cfg,
        |g, ins| {
            let y = ins[0].matmul(&ins[1])?;
            weighted_scalar(g, &y, 505)
        },
    );

    // 3D Linear with bias: [2, 3, 5] @ [6, 5]^T + [6]
    let lx = deterministic_vec(2 * 3 * 5, 506, 0.7, 0.0);
    let lw = deterministic_vec(6 * 5, 507, 0.5, 0.0);
    let lb = deterministic_vec(6, 508, 0.5, 0.0);
    assert_gradcheck(
        "linear with bias",
        &[(vec![2, 3, 5], lx), (vec![6, 5], lw), (vec![6], lb)],
        cfg,
        |g, ins| {
            let y = ins[0].linear(&ins[1], Some(&ins[2]))?;
            weighted_scalar(g, &y, 509)
        },
    );
}

#[test]
fn gradcheck_embedding_duplicate_ids_gather_scatter_add() {
    let cfg = GradCheckConfig::default();
    let table = deterministic_vec(6 * 4, 601, 0.8, 0.0);
    // Repeated token IDs: token 2 appears 3 times, token 0 appears 2 times, token 4 never appears!
    let ids = vec![2usize, 0, 2, 5, 2, 0];
    assert_gradcheck(
        "embedding with duplicate token IDs",
        &[(vec![6, 4], table)],
        cfg,
        |g, ins| {
            let emb = GradTensor::embedding(&ins[0], &[2, 3], &ids)?;
            weighted_scalar(g, &emb, 602)
        },
    );

    let src = deterministic_vec(3 * 4, 603, 0.8, 0.0);
    let g_idx = vec![2usize, 0, 2, 1, 1, 3];
    assert_gradcheck("gather dim=1", &[(vec![3, 4], src)], cfg, |g, ins| {
        let out = ins[0].gather(1, &[3, 2], &g_idx)?;
        weighted_scalar(g, &out, 604)
    });

    let base = deterministic_vec(3 * 4, 605, 0.5, 0.0);
    let upd = deterministic_vec(3 * 2, 606, 0.7, 0.0);
    // Duplicate scatter indices along dim=1
    let s_idx = vec![1usize, 1, 0, 3, 2, 2];
    assert_gradcheck(
        "scatter_add dim=1 duplicate indices",
        &[(vec![3, 4], base), (vec![3, 2], upd)],
        cfg,
        |g, ins| {
            let out = ins[0].scatter_add(1, &s_idx, &ins[1])?;
            weighted_scalar(g, &out, 607)
        },
    );
}

#[test]
fn gradcheck_nn_ops_softmax_norms_activations_swiglu() {
    let cfg = GradCheckConfig::default();
    let x = deterministic_vec(2 * 3 * 5, 701, 1.0, 0.0);
    let w = deterministic_vec(5, 702, 0.5, 1.0);
    let b = deterministic_vec(5, 703, 0.4, 0.0);

    assert_gradcheck(
        "softmax + log_softmax",
        &[(vec![2, 3, 5], x.clone())],
        cfg,
        |g, ins| {
            let s = ins[0].softmax(2)?;
            let ls = ins[0].log_softmax(2)?;
            weighted_scalar(g, &s.add(&ls)?, 704)
        },
    );

    assert_gradcheck(
        "rmsnorm",
        &[(vec![2, 3, 5], x.clone()), (vec![5], w.clone())],
        cfg,
        |g, ins| {
            let y = ins[0].rmsnorm(&ins[1], 1e-5)?;
            weighted_scalar(g, &y, 705)
        },
    );

    assert_gradcheck(
        "layernorm",
        &[(vec![2, 3, 5], x.clone()), (vec![5], w), (vec![5], b)],
        cfg,
        |g, ins| {
            let y = ins[0].layernorm(&ins[1], Some(&ins[2]), 1e-5)?;
            weighted_scalar(g, &y, 706)
        },
    );

    // Avoid exact 0.0 for ReLU kink
    let xr: Vec<f32> = x
        .iter()
        .map(|&v| if v.abs() < 0.05 { 0.25 } else { v })
        .collect();
    let up = deterministic_vec(2 * 3 * 5, 707, 0.8, 0.0);
    assert_gradcheck(
        "relu/silu/gelu/swiglu",
        &[(vec![2, 3, 5], xr), (vec![2, 3, 5], up)],
        cfg,
        |g, ins| {
            let a = ins[0].relu().add(&ins[0].silu())?.add(&ins[0].gelu())?;
            let sg = GradTensor::swiglu(&ins[0], &ins[1])?;
            weighted_scalar(g, &a.add(&sg)?, 708)
        },
    );
}

#[test]
fn gradcheck_rope_dropout_causal_gqa_attention_and_cross_entropy() {
    let cfg = GradCheckConfig::default();

    // RoPE (HalfSplit and Interleaved)
    let q_data = deterministic_vec(2 * 4 * 5 * 8, 801, 0.7, 0.0);
    let mut cos = vec![0.0f32; 5 * 4];
    let mut sin = vec![0.0f32; 5 * 4];
    for t in 0..5 {
        for i in 0..4 {
            let freq = 1.0f32 / 10000.0f32.powf((2 * i) as f32 / 8.0);
            let ang = (t as f32) * freq;
            cos[t * 4 + i] = ang.cos();
            sin[t * 4 + i] = ang.sin();
        }
    }
    for style in [RopeStyle::HalfSplit, RopeStyle::Interleaved] {
        assert_gradcheck(
            &format!("apply_rope {style:?}"),
            &[(vec![2, 4, 5, 8], q_data.clone())],
            cfg,
            |g, ins| {
                let y = ins[0].apply_rope(&cos, &sin, style)?;
                weighted_scalar(g, &y, 802)
            },
        );
    }

    // Dropout with explicit mask
    let d_in = deterministic_vec(3 * 4, 803, 1.0, 0.0);
    let mask = vec![1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1];
    assert_gradcheck("dropout_with_mask", &[(vec![3, 4], d_in)], cfg, |g, ins| {
        let y = ins[0].dropout_with_mask(0.25, mask.clone())?;
        weighted_scalar(g, &y, 804)
    });

    // Causal GQA Attention (n_heads=4, n_kv_heads=2, seq=5, hd=6 — exercises GQA group reduction!)
    let aq = deterministic_vec(2 * 4 * 5 * 6, 805, 0.6, 0.0);
    let ak = deterministic_vec(2 * 2 * 5 * 6, 806, 0.6, 0.0);
    let av = deterministic_vec(2 * 2 * 5 * 6, 807, 0.6, 0.0);
    for is_causal in [true, false] {
        assert_gradcheck(
            &format!("causal_gqa_attention causal={is_causal}"),
            &[
                (vec![2, 4, 5, 6], aq.clone()),
                (vec![2, 2, 5, 6], ak.clone()),
                (vec![2, 2, 5, 6], av.clone()),
            ],
            cfg,
            |g, ins| {
                let y = GradTensor::causal_gqa_attention(&ins[0], &ins[1], &ins[2], is_causal)?;
                weighted_scalar(g, &y, 808)
            },
        );
    }

    // CrossEntropy with ignore_index=-100 and label smoothing (mean and sum)
    let logits = deterministic_vec(6 * 7, 809, 1.0, 0.0);
    let targets = vec![3i64, -100, 0, 6, -100, 2];
    for (ls, sum_red) in [(0.0f32, false), (0.1f32, false), (0.0f32, true)] {
        assert_gradcheck(
            &format!("cross_entropy ls={ls} sum={sum_red}"),
            &[(vec![6, 7], logits.clone())],
            cfg,
            |_g, ins| GradTensor::cross_entropy(&ins[0], &targets, -100, ls, sum_red),
        );
    }

    // All-masked CrossEntropy must safely return 0.0 loss and 0.0 gradients (no NaN!)
    let g = Graph::new();
    let l = g
        .tensor(vec![3, 5], deterministic_vec(15, 810, 1.0, 0.0), true)
        .unwrap();
    let loss = GradTensor::cross_entropy(&l, &[-100, -100, -100], -100, 0.0, false).unwrap();
    assert_eq!(loss.item().unwrap(), 0.0);
    let store = loss.backward().unwrap();
    let gl = store.get(l.id).unwrap();
    assert!(gl.iter().all(|&v| v == 0.0 && v.is_finite()));
}

#[test]
fn autograd_inplace_detection_nograd_detach_tied_weights_and_tape_cleanup() {
    // 1. In-place mutation detection on tensor saved for backward
    let g = Graph::new();
    let x = g.tensor(vec![4], vec![1.0, 2.0, 3.0, 4.0], true).unwrap();
    let y = x.mul(&x).unwrap().sum_all();
    assert_eq!(x.version(), 0);
    x.add_inplace_mut(&[0.5, 0.5, 0.5, 0.5]).unwrap();
    assert_eq!(x.version(), 1);
    let err = y.backward().unwrap_err();
    assert!(matches!(
        err,
        AutogradError::InPlaceMutationDetected {
            saved_version: 0,
            current_version: 1,
            ..
        }
    ));

    // 2. no_grad & inference_mode & detach
    let g2 = Graph::new();
    let p = Parameter::new("w", vec![3], vec![1.0, 2.0, 3.0]).unwrap();
    {
        let _ng = g2.no_grad();
        assert!(!g2.is_grad_enabled());
        let t = g2.param(&p);
        assert!(!t.requires_grad);
        let out = t.mul(&t).unwrap().sum_all();
        assert_eq!(g2.node_count(), 0);
        assert!(out.backward().unwrap().is_empty());
    }
    assert!(g2.is_grad_enabled());

    let gi = Graph::inference_mode();
    let ti = gi.tensor(vec![2], vec![1.0, 2.0], true).unwrap();
    assert!(!ti.requires_grad);

    // 3. Tied embedding & LM head parameter sharing + automatic ParameterStore deduplication + tape clear
    let g3 = Graph::new();
    let shared = Parameter::new(
        "embed_lm_tied",
        vec![4, 3],
        deterministic_vec(12, 901, 0.5, 0.0),
    )
    .unwrap();
    let mut store = ParameterStore::new();
    store.register(shared.clone());
    store.register(shared.clone()); // duplicate registration must deduplicate!
    assert_eq!(store.params().len(), 1);
    assert_eq!(store.trainable_param_count(), 12);

    let w_emb = g3.param(&shared);
    let w_lm = g3.param(&shared); // exact same TensorId!
    let h = GradTensor::embedding(&w_emb, &[2], &[1, 3]).unwrap(); // [2, 3]
    let logits = h.linear(&w_lm, None).unwrap(); // [2, 4]
    let loss = GradTensor::cross_entropy(&logits, &[2, 0], -100, 0.0, false).unwrap();
    assert!(g3.node_count() >= 3);
    let grads = loss.backward().unwrap();
    assert_eq!(
        g3.node_count(),
        0,
        "tape must auto-clear after backward(retain_graph=false)"
    );

    // Verify tied grad matches numerical finite difference
    let rep = check_gradients(
        &[(vec![4, 3], shared.data_vec())],
        GradCheckConfig::default(),
        |_g, ins| {
            let hh = GradTensor::embedding(&ins[0], &[2], &[1, 3])?;
            let ll = hh.linear(&ins[0], None)?;
            GradTensor::cross_entropy(&ll, &[2, 0], -100, 0.0, false)
        },
    )
    .unwrap();
    assert!(
        rep.passed,
        "tied weight gradcheck failed: {}",
        rep.worst_detail
    );
    store.accumulate_from(&grads, 1.0);
    let g_acc = shared.grad_vec().unwrap();
    assert!(g_acc.iter().any(|&v| v.abs() > 1e-4));

    // Detach stops gradient flow
    let g4 = Graph::new();
    let a = g4.tensor(vec![3], vec![1.0, 2.0, 3.0], true).unwrap();
    let d = a.mul(&a).unwrap().detach();
    let out = d.scale(2.0).sum_all();
    assert!(out.backward().unwrap().get(a.id).is_none());
}

/// Stage A.1: Linear Regression `y = 2.5 * x - 1.2` converges to `< 1e-5` MSE.
#[test]
fn stage_a_linear_regression_convergence() {
    let w = Parameter::new("w", vec![1, 1], vec![0.1]).unwrap();
    let b = Parameter::new("b", vec![1], vec![0.0]).unwrap();
    let xs = vec![-2.0f32, -1.0, 0.0, 1.0, 2.0, 3.0];
    let ys: Vec<f32> = xs.iter().map(|&x| 2.5 * x - 1.2).collect();

    let lr = 0.08f32;
    let mut final_loss = f32::INFINITY;
    for _step in 0..200 {
        let g = Graph::new();
        let tx = g.tensor(vec![6, 1], xs.clone(), false).unwrap();
        let ty = g.tensor(vec![6, 1], ys.clone(), false).unwrap();
        let tw = g.param(&w);
        let tb = g.param(&b);
        let pred = tx.linear(&tw, Some(&tb)).unwrap();
        let diff = pred.sub(&ty).unwrap();
        let loss = diff.mul(&diff).unwrap().mean_all();
        final_loss = loss.item().unwrap();
        let grads = loss.backward().unwrap();
        w.with_data_mut(|d| d[0] -= lr * grads.get(w.id).unwrap()[0]);
        b.with_data_mut(|d| d[0] -= lr * grads.get(b.id).unwrap()[0]);
    }
    assert!(
        final_loss < 1e-5,
        "linear reg did not converge: loss={final_loss}"
    );
    assert!((w.data_vec()[0] - 2.5).abs() < 1e-2);
    assert!((b.data_vec()[0] - (-1.2)).abs() < 1e-2);
}

/// Stage A.2: Non-linear XOR solved by a 2-layer MLP with GELU activation & momentum SGD.
#[test]
fn stage_a_xor_mlp_convergence() {
    let w1 = Parameter::new("w1", vec![8, 2], deterministic_vec(16, 11, 0.8, 0.0)).unwrap();
    let b1 = Parameter::new("b1", vec![8], vec![0.0; 8]).unwrap();
    let w2 = Parameter::new("w2", vec![2, 8], deterministic_vec(16, 12, 0.6, 0.0)).unwrap();
    let b2 = Parameter::new("b2", vec![2], vec![0.0; 2]).unwrap();
    let params = [w1.clone(), b1.clone(), w2.clone(), b2.clone()];

    let x_data = vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let targets = vec![0i64, 1, 1, 0];
    let mut vel: Vec<Vec<f32>> = params.iter().map(|p| vec![0.0; p.numel()]).collect();
    let lr = 0.2f32;
    let mom = 0.85f32;

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    for step in 0..350 {
        let g = Graph::new();
        let tx = g.tensor(vec![4, 2], x_data.clone(), false).unwrap();
        let h = tx
            .linear(&g.param(&w1), Some(&g.param(&b1)))
            .unwrap()
            .gelu();
        let logits = h.linear(&g.param(&w2), Some(&g.param(&b2))).unwrap();
        let loss = GradTensor::cross_entropy(&logits, &targets, -100, 0.0, false).unwrap();
        let lv = loss.item().unwrap();
        if step == 0 {
            initial_loss = lv;
        }
        final_loss = lv;
        let grads = loss.backward().unwrap();
        for (p, v) in params.iter().zip(vel.iter_mut()) {
            let gp = grads.get(p.id).unwrap();
            p.with_data_mut(|d| {
                for i in 0..d.len() {
                    v[i] = mom * v[i] + gp[i];
                    d[i] -= lr * v[i];
                }
            });
        }
    }
    assert!(
        final_loss < 0.01 && final_loss < initial_loss * 0.02,
        "XOR failed: {initial_loss} -> {final_loss}"
    );

    // Verify 4/4 exact predictions
    let gi = Graph::inference_mode();
    let tx = gi.tensor(vec![4, 2], x_data, false).unwrap();
    let logits = tx
        .linear(&gi.param(&w1), Some(&gi.param(&b1)))
        .unwrap()
        .gelu()
        .linear(&gi.param(&w2), Some(&gi.param(&b2)))
        .unwrap()
        .data_vec();
    for i in 0..4 {
        let pred = if logits[2 * i + 1] > logits[2 * i] {
            1
        } else {
            0
        };
        assert_eq!(pred, targets[i], "XOR misclassified sample {i}");
    }
}

/// Stage A.3: 3-layer MLP with LayerNorm + SiLU on 4-class synthetic dataset.
#[test]
fn stage_a_three_layer_mlp_convergence() {
    let w1 = Parameter::new("w1", vec![16, 4], deterministic_vec(64, 21, 0.5, 0.0)).unwrap();
    let b1 = Parameter::new("b1", vec![16], vec![0.0; 16]).unwrap();
    let ln1_w = Parameter::new("ln1_w", vec![16], vec![1.0; 16]).unwrap();
    let ln1_b = Parameter::new("ln1_b", vec![16], vec![0.0; 16]).unwrap();
    let w2 = Parameter::new("w2", vec![16, 16], deterministic_vec(256, 22, 0.35, 0.0)).unwrap();
    let b2 = Parameter::new("b2", vec![16], vec![0.0; 16]).unwrap();
    let w3 = Parameter::new("w3", vec![4, 16], deterministic_vec(64, 23, 0.35, 0.0)).unwrap();
    let b3 = Parameter::new("b3", vec![4], vec![0.0; 4]).unwrap();
    let params = [
        w1.clone(),
        b1.clone(),
        ln1_w.clone(),
        ln1_b.clone(),
        w2.clone(),
        b2.clone(),
        w3.clone(),
        b3.clone(),
    ];

    // 16 samples across 4 separable clusters in R^4
    let mut x_data = Vec::new();
    let mut targets = Vec::new();
    for cls in 0..4usize {
        for s in 0..4usize {
            let noise = deterministic_vec(4, (cls * 100 + s) as u64, 0.15, 0.0);
            for (d, &nv) in noise.iter().enumerate().take(4) {
                let center = if d == cls { 1.5 } else { -0.5 };
                x_data.push(center + nv);
            }
            targets.push(cls as i64);
        }
    }

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    for step in 0..160 {
        let g = Graph::new();
        let tx = g.tensor(vec![16, 4], x_data.clone(), false).unwrap();
        let h1 = tx
            .linear(&g.param(&w1), Some(&g.param(&b1)))
            .unwrap()
            .layernorm(&g.param(&ln1_w), Some(&g.param(&ln1_b)), 1e-5)
            .unwrap()
            .silu();
        let h2 = h1
            .linear(&g.param(&w2), Some(&g.param(&b2)))
            .unwrap()
            .silu();
        let logits = h2.linear(&g.param(&w3), Some(&g.param(&b3))).unwrap();
        let loss = GradTensor::cross_entropy(&logits, &targets, -100, 0.0, false).unwrap();
        let lv = loss.item().unwrap();
        if step == 0 {
            initial_loss = lv;
        }
        final_loss = lv;
        let grads = loss.backward().unwrap();
        for p in &params {
            if let Some(gp) = grads.get(p.id) {
                p.with_data_mut(|d| {
                    for (w, &gw) in d.iter_mut().zip(gp) {
                        *w -= 0.12 * gw;
                    }
                });
            }
        }
    }
    assert!(
        final_loss < 0.05 && final_loss < initial_loss * 0.05,
        "3-layer MLP failed: {initial_loss} -> {final_loss}"
    );
}
