use nc_tokenizer::context::{ContextBudget, ContextError};

#[test]
fn pins_framing_keeps_newest_complete_turns_and_reserves_output() {
    let history: &[&[u32]] = &[&[2, 3], &[4, 5], &[6]];
    let fit = ContextBudget::new(9, 3)
        .unwrap()
        .fit(&[0, 1], history, &[7])
        .unwrap();
    assert_eq!(fit.tokens, [0, 1, 4, 5, 6, 7]);
    assert_eq!(fit.first_retained_turn, 1);
}

#[test]
fn does_not_skip_oversized_recent_turn_to_reinsert_an_older_turn() {
    let history: &[&[u32]] = &[&[1], &[2, 2, 2, 2], &[3]];
    let fit = ContextBudget::new(4, 0)
        .unwrap()
        .fit(&[0], history, &[9])
        .unwrap();
    assert_eq!(fit.tokens, [0, 3, 9]);
    assert_eq!(fit.first_retained_turn, 2);
}

#[test]
fn invalid_reserve_and_required_overflow_have_explicit_errors() {
    assert_eq!(
        ContextBudget::new(3, 4),
        Err(ContextError::ReserveExceedsWindow {
            window: 3,
            reserve: 4
        })
    );
    let budget = ContextBudget::new(4, 1).unwrap();
    assert_eq!(
        budget.fit(&[1, 2], &[], &[3, 4]),
        Err(ContextError::PinnedTooLong {
            required: 4,
            prompt_limit: 3
        })
    );
}

#[test]
fn empty_and_extreme_budgets_allocate_only_selected_tokens() {
    assert_eq!(
        ContextBudget::new(8, 8)
            .unwrap()
            .fit(&[], &[&[1]], &[])
            .unwrap()
            .first_retained_turn,
        1
    );
    let fit = ContextBudget::new(usize::MAX, 0)
        .unwrap()
        .fit(&[1], &[&[2]], &[3])
        .unwrap();
    assert_eq!(fit.tokens, [1, 2, 3]);
    assert_eq!(fit.first_retained_turn, 0);
}
