//! Comprehensive unit & boundary tests for `nc-sampling`:
//! greedy, temperature, Top-K, Top-P, Min-P, repetition/frequency/presence penalties,
//! no-repeat n-gram, extreme/non-finite logits, RNG determinism, and streaming stop filter.

use nc_core::GenerationConfig;
use nc_sampling::{SamplerRng, SamplingWorkspace, StopSequenceFilter};

#[test]
fn top_k_one_matches_greedy() {
    let logits = [0.2f32, -1.5, 4.7, 4.6, 0.0, -10.0];
    let mut ws = SamplingWorkspace::new(logits.len());
    let mut rng = SamplerRng::new(999);
    let mut cfg = GenerationConfig::chat();
    cfg.temperature = 1.5;
    cfg.top_k = 1;
    cfg.top_p = 1.0;
    cfg.min_p = 0.0;
    for _ in 0..20 {
        let out = ws.sample(&logits, &[], &[], &cfg, &mut rng);
        assert_eq!(out.token_id, 2);
    }
}

#[test]
fn top_p_and_min_p_restrict_tail_candidates() {
    // Token 0 has overwhelming probability (>0.98)
    let logits = [10.0f32, 5.0, 0.0, -5.0, -10.0];
    let mut ws = SamplingWorkspace::new(logits.len());
    let mut rng = SamplerRng::new(7);

    let mut cfg = GenerationConfig::chat();
    cfg.temperature = 1.0;
    cfg.top_k = 0;
    cfg.top_p = 0.5;
    cfg.min_p = 0.0;
    for _ in 0..30 {
        assert_eq!(ws.sample(&logits, &[], &[], &cfg, &mut rng).token_id, 0);
    }

    // Min-P = 0.2 should exclude tokens with prob < 0.2 * p_max (token 1 has exp(-5) ~= 0.0067)
    cfg.top_p = 1.0;
    cfg.min_p = 0.2;
    for _ in 0..30 {
        assert_eq!(ws.sample(&logits, &[], &[], &cfg, &mut rng).token_id, 0);
    }
}

#[test]
fn repetition_penalty_handles_positive_and_negative_logits() {
    let mut ws = SamplingWorkspace::new(4);
    let mut rng = SamplerRng::new(1);
    let mut cfg = GenerationConfig::greedy(10);
    cfg.repetition_penalty = 2.0;

    // Positive logit 4.0 penalized -> 2.0, so token 1 (3.0) wins
    let logits_pos = [4.0f32, 3.0, 1.0, 0.0];
    let out = ws.sample(&logits_pos, &[0], &[], &cfg, &mut rng);
    assert_eq!(out.token_id, 1);

    // Negative logit -1.0 penalized -> -2.0 (more negative!), so token 1 (-1.5) wins
    let logits_neg = [-1.0f32, -1.5, -5.0, -6.0];
    let out2 = ws.sample(&logits_neg, &[0], &[], &cfg, &mut rng);
    assert_eq!(out2.token_id, 1);
}

#[test]
fn frequency_and_presence_penalties_demote_repeated_tokens() {
    let logits = [5.0f32, 4.0, 3.5, 0.0];
    let mut ws = SamplingWorkspace::new(4);
    let mut rng = SamplerRng::new(1);

    let mut cfg = GenerationConfig::greedy(10);
    cfg.presence_penalty = 1.5;
    cfg.frequency_penalty = 0.5;
    // Token 0 seen 3 times: penalty = 1.5 + 3 * 0.5 = 3.0 -> 5.0 - 3.0 = 2.0
    // Token 1 seen 1 time: penalty = 1.5 + 1 * 0.5 = 2.0 -> 4.0 - 2.0 = 2.0
    // Token 2 unseen: 3.5 -> must win!
    let out = ws.sample(&logits, &[], &[0, 0, 0, 1], &cfg, &mut rng);
    assert_eq!(out.token_id, 2);
}

#[test]
fn extreme_empty_and_non_finite_logits_do_not_panic() {
    let mut ws = SamplingWorkspace::new(8);
    let mut rng = SamplerRng::new(42);
    let mut cfg = GenerationConfig::chat();
    cfg.return_logprobs = true;

    // Empty vocab
    let e = ws.sample(&[], &[], &[], &cfg, &mut rng);
    assert_eq!(e.token_id, 0);

    // All -inf / NaN -> graceful fallback token 0
    let bad = [f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY];
    let b = ws.sample(&bad, &[], &[], &cfg, &mut rng);
    assert_eq!(b.token_id, 0);

    // Single finite value amidst -inf / NaN
    let one = [f32::NAN, f32::NEG_INFINITY, 3.25, f32::INFINITY];
    let o = ws.sample(&one, &[], &[], &cfg, &mut rng);
    assert_eq!(o.token_id, 2);

    // Greedy on huge logits gives valid finite logprob <= 0
    let greedy = GenerationConfig {
        return_logprobs: true,
        ..GenerationConfig::greedy(5)
    };
    let g = ws.sample(&[10_000.0, 10_001.0, 9_999.0], &[], &[], &greedy, &mut rng);
    assert_eq!(g.token_id, 1);
    let lp = g.logprob.unwrap();
    assert!(lp.is_finite() && lp <= 0.0);
}

#[test]
fn rng_seed_zero_is_non_degenerate_and_deterministic() {
    let mut r1 = SamplerRng::new(0);
    let mut r2 = SamplerRng::new(0);
    let mut seen_nonzero = false;
    for _ in 0..100 {
        let a = r1.next_u64();
        let b = r2.next_u64();
        assert_eq!(a, b);
        if a != 0 {
            seen_nonzero = true;
        }
        let f = r1.next_f32();
        let f2 = r2.next_f32();
        assert_eq!(f, f2);
        assert!((0.0..1.0).contains(&f));
    }
    assert!(seen_nonzero);
}

#[test]
fn stop_sequence_filter_multiple_sequences_emoji_and_finish() {
    let mut f = StopSequenceFilter::new(vec!["</s>".into(), "\nUser:".into(), "🚀END".into()]);
    let mut out = String::new();
    for ch in ["Hello ", "мир ", "🚀", "EN", "D trailing"] {
        let (d, hit) = f.push(ch);
        out.push_str(&d);
        if hit {
            break;
        }
    }
    assert_eq!(out, "Hello мир ");
    assert_eq!(f.text(), "Hello мир ");

    // No stop sequence hit -> finish flushes tail completely
    let mut f2 = StopSequenceFilter::new(vec!["STOP_SEQ".into()]);
    let mut out2 = String::new();
    let (d1, h1) = f2.push("abc");
    assert!(!h1);
    out2.push_str(&d1);
    let (d2, h2) = f2.push("def");
    assert!(!h2);
    out2.push_str(&d2);
    out2.push_str(&f2.finish());
    assert_eq!(out2, "abcdef");

    // Empty stop sequences emits immediately
    let mut f3 = StopSequenceFilter::new(vec![]);
    assert_eq!(f3.push("instant"), ("instant".to_string(), false));
}

#[test]
fn greedy_logprob_is_invariant_to_a_large_common_offset() {
    let mut ws = SamplingWorkspace::new(4);
    let mut rng = SamplerRng::new(1);
    let mut cfg = GenerationConfig::greedy(1);
    cfg.return_logprobs = true;
    for offset in [0.0, 1.0e30, -1.0e30] {
        let out = ws
            .try_sample(
                &[offset, f32::NAN, offset, f32::NEG_INFINITY],
                &[],
                &[],
                &cfg,
                &mut rng,
            )
            .unwrap();
        assert_eq!(out.token_id, 0);
        assert!((out.logprob.unwrap() + std::f32::consts::LN_2).abs() < 2e-7);
    }
}

#[test]
fn positive_temperature_is_stable_across_f32_extremes() {
    let mut cfg = GenerationConfig::greedy(1);
    cfg.return_logprobs = true;
    cfg.temperature = f32::from_bits(1); // smallest positive subnormal
    let mut rng = SamplerRng::new(1);
    let mut ws = SamplingWorkspace::new(3);
    let out = ws
        .try_sample(&[1.0, 0.0, -1.0], &[], &[], &cfg, &mut rng)
        .unwrap();
    assert_eq!(out.token_id, 0);
    assert_eq!(out.logprob, Some(0.0));

    // The true score gap is 2 temperatures. f32 subtraction before scaling
    // produces -infinity here; unshifted multiplication overflows on the
    // previous case. Independently compute the log probabilities in f64.
    cfg.temperature = f32::MAX;
    let norm = (-2.0_f64).exp().ln_1p();
    let mut seen = [false; 2];
    for _ in 0..128 {
        let out = ws
            .try_sample(&[f32::MAX, -f32::MAX], &[], &[], &cfg, &mut rng)
            .unwrap();
        let id = out.token_id as usize;
        let expected = [0.0, -2.0][id] - norm;
        assert!((f64::from(out.logprob.unwrap()) - expected).abs() < 3e-7);
        seen[id] = true;
    }
    assert_eq!(seen, [true; 2]);
}

#[test]
fn min_p_one_retains_only_tied_maxima_and_top_k_one_matches_greedy_signed_zero() {
    let mut ws = SamplingWorkspace::new(3);
    let mut rng = SamplerRng::new(11);
    let mut cfg = GenerationConfig::greedy(1);
    cfg.return_logprobs = true;
    cfg.temperature = 1.0;
    cfg.min_p = 1.0;
    let mut seen = [false; 2];
    for _ in 0..64 {
        let out = ws
            .try_sample(&[-0.0, 0.0, -0.01], &[], &[], &cfg, &mut rng)
            .unwrap();
        assert!(out.token_id < 2);
        seen[out.token_id as usize] = true;
        assert!((out.logprob.unwrap() + std::f32::consts::LN_2).abs() < 2e-7);
    }
    assert_eq!(seen, [true; 2]);
    cfg.top_k = 1;
    let out = ws
        .try_sample(&[-0.0, 0.0, -0.01], &[], &[], &cfg, &mut rng)
        .unwrap();
    assert_eq!(out.token_id, 0);
    assert_eq!(out.logprob, Some(0.0));
}

#[test]
fn min_p_one_excludes_near_maxima_even_if_probabilities_round_equal() {
    let mut ws = SamplingWorkspace::new(4);
    let mut cfg = GenerationConfig::greedy(1);
    cfg.return_logprobs = true;
    cfg.min_p = 1.0;
    for temperature in [1.0, f32::MAX] {
        cfg.temperature = temperature;
        for seed in 0..64 {
            let mut rng = SamplerRng::new(seed);
            let out = ws
                .try_sample(&[-1e-8, 0.0, -1e-8], &[], &[], &cfg, &mut rng)
                .unwrap();
            assert_eq!(out.token_id, 1);
            assert_eq!(out.logprob, Some(0.0));
        }
    }
}
