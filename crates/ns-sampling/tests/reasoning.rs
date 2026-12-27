use ns_sampling::reasoning::{
    Finish, MAX_CANDIDATES, MAX_TOKENS_PER_CANDIDATE, SearchError, SearchLimits, best_of_n,
};

fn two(n: usize) -> SearchLimits {
    SearchLimits {
        candidates: 2,
        tokens_per_candidate: n,
    }
}

#[test]
fn rejects_budgets_before_callbacks() {
    for limits in [
        two(0),
        two(usize::MAX),
        SearchLimits {
            candidates: 0,
            tokens_per_candidate: 1,
        },
        SearchLimits {
            candidates: usize::MAX,
            tokens_per_candidate: 1,
        },
        SearchLimits {
            candidates: MAX_CANDIDATES,
            tokens_per_candidate: MAX_TOKENS_PER_CANDIDATE,
        },
    ] {
        assert_eq!(
            best_of_n::<()>(limits, 0, |_, _, _| panic!(), |_, _, _| panic!()),
            Err(SearchError::InvalidLimits)
        );
    }
}

#[test]
fn budget_and_eos_are_visible_to_verifier() {
    let win = best_of_n::<()>(
        two(3),
        9,
        |i, p, _| {
            Ok(if i == 0 || p.len() == 1 {
                None
            } else {
                Some(7)
            })
        },
        |i, p, finish| {
            assert_eq!(finish, Finish::EndOfSequence);
            assert_eq!(i, p.len());
            Ok((i == 1).then_some(-10.0))
        },
    )
    .unwrap();
    assert_eq!(win.tokens, vec![7]);
    assert_eq!(win.candidate, 1);
    assert_eq!((win.proposal_calls, win.scored_candidates), (3, 2));
    let win = best_of_n::<()>(
        two(2),
        42,
        |_, _, _| Ok(Some(2)),
        |_, _, f| {
            assert_eq!(f, Finish::TokenLimit);
            Ok(Some(0.0))
        },
    )
    .unwrap();
    assert_eq!(win.candidate, 0);
    assert_eq!(win.proposal_calls, 4);
}

#[test]
fn branch_rng_is_replayable_and_independent_of_previous_branch_length() {
    let run = |first_len: usize| {
        best_of_n::<()>(
            two(4),
            19,
            |i, p, rng| {
                Ok(if i == 0 && p.len() >= first_len {
                    None
                } else {
                    Some(rng.next_u64() as u32)
                })
            },
            |i, _, _| Ok(Some(i as f64)),
        )
        .unwrap()
    };
    assert_eq!(run(1), run(1));
    assert_eq!(run(0).tokens, run(4).tokens);
}

#[test]
fn errors_and_nonfinite_scores_fail_closed() {
    assert_eq!(
        best_of_n(two(1), 1, |_, _, _| Err("decode"), |_, _, _| Ok(None)),
        Err(SearchError::Propose {
            candidate: 0,
            source: "decode"
        })
    );
    assert_eq!(
        best_of_n(two(1), 1, |_, _, _| Ok(None), |_, _, _| Err("verify")),
        Err(SearchError::Score {
            candidate: 0,
            source: "verify"
        })
    );
    assert_eq!(
        best_of_n::<()>(two(1), 1, |_, _, _| Ok(None), |_, _, _| Ok(None)),
        Err(SearchError::AllRejected)
    );
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            best_of_n::<()>(two(1), 1, |_, _, _| Ok(None), |_, _, _| Ok(Some(v))),
            Err(SearchError::NonFiniteScore { candidate: 0 })
        );
    }
}
