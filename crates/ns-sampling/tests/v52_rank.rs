use ns_sampling::reasoning::*;

#[test]
fn votes_and_scores_are_distinct_bounded_and_deterministic() {
    let limits = SearchLimits {
        candidates: 6,
        tokens_per_candidate: 3,
    };
    let tokens = [9, 8, 8, 7, 7, 9];
    let run = |rank| {
        let mut calls = vec![];
        let (chosen, counts) = rank_distinct::<()>(
            limits,
            7,
            rank,
            |i, prefix, _| Ok(prefix.is_empty().then_some(tokens[i])),
            |seq, finish| {
                assert_eq!(finish, Finish::EndOfSequence);
                calls.push(seq[0]);
                Ok(match seq[0] {
                    9 => None,
                    8 => Some(1.),
                    _ => Some(2.),
                })
            },
        )
        .unwrap();
        assert_eq!(calls, [9, 8, 7]);
        assert_eq!(
            (
                counts.generated,
                counts.unique,
                counts.accepted,
                counts.selected_votes
            ),
            (6, 3, 4, 2)
        );
        assert_eq!((chosen.candidate, chosen.scored_candidates), (3, 3));
    };
    run(Ranking::BestScore);
    run(Ranking::SelfConsistency);

    let run = |rank| {
        rank_distinct::<()>(
            SearchLimits {
                candidates: 3,
                ..limits
            },
            1,
            rank,
            |i, p, _| Ok(p.is_empty().then_some(if i == 0 { 1 } else { 2 })),
            |s, _| Ok(Some(if s[0] == 1 { 10. } else { 1. })),
        )
        .unwrap()
    };
    assert_eq!(run(Ranking::BestScore).0.candidate, 0);
    assert_eq!(run(Ranking::SelfConsistency).0.candidate, 1);
    assert_eq!(run(Ranking::SelfConsistency).1.selected_votes, 2);
}

#[test]
fn effectful_callbacks_never_run_outside_budget() {
    let impossible = SearchLimits {
        candidates: 128,
        tokens_per_candidate: 8192,
    };
    let result = rank_distinct::<()>(
        impossible,
        1,
        Ranking::BestScore,
        |_, _, _| panic!("proposal before budget admission"),
        |_, _| panic!("score before admission"),
    );
    assert!(matches!(result, Err(SearchError::InvalidLimits)));
}

#[test]
fn locked_consensus_proves_winner_and_charges_observed_prefix_only() {
    // At branch 5 (0-based): A=4, B=1, rejected=1, two unused slots.
    // Even if B wins both remaining slots, it cannot tie A.
    let proposals = [1, 2, 0, 1, 1, 1, 2, 2];
    let mut scores = vec![];
    let (winner, counts) = rank_distinct::<()>(
        SearchLimits {
            candidates: 8,
            tokens_per_candidate: 2,
        },
        17,
        Ranking::LockedConsensus,
        |i, p, _| {
            assert!(i < 6, "a locked search must not dispatch another branch");
            Ok(p.is_empty().then_some(proposals[i]))
        },
        |s, _| {
            scores.push(s[0]);
            Ok((s[0] != 0).then_some(f64::from(s[0])))
        },
    )
    .unwrap();
    assert_eq!(
        (
            winner.tokens.as_slice(),
            winner.candidate,
            winner.proposal_calls
        ),
        (&[1][..], 0, 12)
    );
    assert_eq!(scores, [1, 2, 0]);
    assert_eq!(
        counts,
        SearchAgreement {
            generated: 6,
            unique: 3,
            accepted: 5,
            selected_votes: 4
        }
    );
}

#[test]
fn locked_consensus_matches_full_winner_on_all_six_slot_vote_patterns() {
    // Zero = rejected, 1..3 = accepted. Tied frequencies can switch the winner
    // on the final branch via verifier score OR earliest-branch tiebreak.
    for pattern in 0..4_u32.pow(6) {
        let run = |rank| {
            rank_distinct::<()>(
                SearchLimits {
                    candidates: 6,
                    tokens_per_candidate: 1,
                },
                91,
                rank,
                |i, _, _| Ok(Some((pattern >> (2 * i)) & 3)),
                |seq, _| Ok((seq[0] != 0).then_some(f64::from(seq[0] % 2))),
            )
        };
        match (run(Ranking::SelfConsistency), run(Ranking::LockedConsensus)) {
            (Ok((full, _)), Ok((early, observed))) => {
                assert_eq!(
                    (early.candidate, early.tokens, early.score, early.finish),
                    (full.candidate, full.tokens, full.score, full.finish),
                    "pattern {pattern}"
                );
                assert!(observed.generated <= 6);
                assert_eq!(early.proposal_calls, observed.generated);
            }
            (Err(SearchError::AllRejected), Err(SearchError::AllRejected)) => {
                assert_eq!(pattern, 0)
            }
            other => panic!("inconsistent search: {other:?}"),
        }
    }
}

#[test]
fn unresolved_tie_cannot_hide_a_later_verifier_failure() {
    let result = rank_distinct(
        SearchLimits {
            candidates: 4,
            tokens_per_candidate: 1,
        },
        42,
        Ranking::LockedConsensus,
        |i, _, _| Ok(Some([1, 1, 2, 3][i])),
        |seq, _| {
            if seq == [3] {
                Err("verifier offline")
            } else {
                Ok(Some(2.0))
            }
        },
    );
    assert_eq!(
        result,
        Err(SearchError::Score {
            candidate: 3,
            source: "verifier offline"
        })
    );
}
