use nc_sampling::reasoning::{
    Finish, MAX_TOKENS_PER_CANDIDATE, SearchError, SearchLimits, best_of_n,
};
use nc_sampling::verification::{MAX_INTEGER_ANSWER_BYTES, Verdict, exact_integer, exact_tokens};

#[test]
fn exact_tokens_require_sound_reference_and_complete_answer() {
    let eos = Finish::EndOfSequence;
    assert_eq!(exact_tokens(&[1, 2], &[1, 2], eos), Verdict::Accepted);
    assert_eq!(
        exact_tokens(&[1, 2], &[1, 2], Finish::TokenLimit),
        Verdict::Incomplete
    );
    assert_eq!(exact_tokens(&[1, 2], &[1], eos), Verdict::Incorrect);
    assert_eq!(exact_tokens(&[1], &[1, 2], eos), Verdict::Incorrect);
    assert_eq!(exact_tokens(&[], &[], eos), Verdict::InvalidReference);
    let oversize = vec![1; MAX_TOKENS_PER_CANDIDATE + 1];
    assert_eq!(exact_tokens(&oversize, &[], eos), Verdict::InvalidReference);
    assert_eq!(exact_tokens(&[1], &oversize, eos), Verdict::TooLong);
}

#[test]
fn integer_requires_whole_bounded_ascii_answer() {
    let eos = Finish::EndOfSequence;
    assert_eq!(exact_integer(42, " \t+0042\r\n", eos), Verdict::Accepted);
    assert_eq!(exact_integer(0, "-0", eos), Verdict::Accepted);
    assert_eq!(
        exact_integer(i64::MIN, "-9223372036854775808", eos),
        Verdict::Accepted
    );
    assert_eq!(
        exact_integer(i64::MAX, "9223372036854775807", eos),
        Verdict::Accepted
    );
    assert_eq!(exact_integer(42, "41", eos), Verdict::Incorrect);
    assert_eq!(
        exact_integer(42, "42", Finish::TokenLimit),
        Verdict::Incomplete
    );
    for invalid in [
        "",
        "+",
        "--1",
        "4 2",
        "42!",
        "4.2e1",
        "6*7",
        "４２",
        "\u{a0}42",
        "9223372036854775808",
        "-9223372036854775809",
    ] {
        assert_eq!(
            exact_integer(42, invalid, eos),
            Verdict::Malformed,
            "{invalid:?}"
        );
    }
    assert_eq!(
        exact_integer(0, &"0".repeat(MAX_INTEGER_ANSWER_BYTES), eos),
        Verdict::Accepted
    );
    assert_eq!(
        exact_integer(0, &"0".repeat(MAX_INTEGER_ANSWER_BYTES + 1), eos),
        Verdict::TooLong
    );
}

#[test]
fn verification_drives_actual_bounded_selection() {
    let limits = SearchLimits {
        candidates: 3,
        tokens_per_candidate: 2,
    };
    let run = |expected| {
        best_of_n(
            limits,
            42,
            |idx, prefix, _| {
                Ok::<_, ()>(prefix.is_empty().then_some(if idx == 0 { 41 } else { 42 }))
            },
            |_, tokens, finish| Ok(exact_tokens(&[expected], tokens, finish).selection_score()),
        )
    };
    let choice = run(42).unwrap();
    assert_eq!(
        (choice.candidate, choice.tokens, choice.score),
        (1, vec![42], 1.0)
    );
    assert_eq!(run(43), Err(SearchError::AllRejected));
    assert_eq!(Verdict::Accepted.reward(), 1.0);
    for rejected in [
        Verdict::Incomplete,
        Verdict::Incorrect,
        Verdict::Malformed,
        Verdict::TooLong,
        Verdict::InvalidReference,
    ] {
        assert_eq!(rejected.reward(), 0.0);
        assert_eq!(rejected.selection_score(), None);
    }
}
