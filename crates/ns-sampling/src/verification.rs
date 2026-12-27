//! Small, deterministic verifiers for tasks with a known answer.
//!
//! The reference comes from the task, not the generated candidate. Inputs must
//! contain only the answer (no prompt, scratch work, or EOS token). A truncated
//! sequence is never accepted, even when its prefix equals the reference.
//! Neither verifier allocates, evaluates expressions, nor invokes tools.
//! These rules do not establish correctness for open-ended tasks.

use crate::reasoning::{Finish, MAX_TOKENS_PER_CANDIDATE};

/// Limit on the complete decoded integer answer, including surrounding whitespace.
pub const MAX_INTEGER_ANSWER_BYTES: usize = 128;

/// Only `Accepted` receives positive reward or survives best-of-N filtering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verdict {
    Accepted,
    Incorrect,
    Incomplete,
    Malformed,
    TooLong,
    InvalidReference,
}

impl Verdict {
    /// Score adapter for `reasoning::best_of_n`; rejections are not zero-score winners.
    #[must_use]
    pub const fn selection_score(self) -> Option<f64> {
        match self {
            Self::Accepted => Some(1.0),
            _ => None,
        }
    }

    /// Binary, verifiable reward; inspect the verdict to distinguish rejection causes.
    #[must_use]
    pub const fn reward(self) -> f32 {
        match self {
            Self::Accepted => 1.0,
            _ => 0.0,
        }
    }
}

/// Check the entire candidate against a nonempty reference token sequence.
/// Both sides must use the same tokenizer and omit EOS. Work is bounded by the
/// search's maximum candidate length. In a search scorer, return
/// `Ok(exact_tokens(expected, tokens, finish).selection_score())`.
#[must_use]
pub fn exact_tokens(expected: &[u32], candidate: &[u32], finish: Finish) -> Verdict {
    if expected.is_empty() || expected.len() > MAX_TOKENS_PER_CANDIDATE {
        return Verdict::InvalidReference;
    }
    if finish != Finish::EndOfSequence {
        return Verdict::Incomplete;
    }
    if candidate.len() > MAX_TOKENS_PER_CANDIDATE {
        return Verdict::TooLong;
    }
    if candidate == expected {
        Verdict::Accepted
    } else {
        Verdict::Incorrect
    }
}

/// Check an already-decoded answer as one base-10 signed 64-bit integer.
/// Leading/trailing ASCII whitespace, one optional sign, and leading zeros are
/// allowed. Reject overflow, Unicode digits, embedded whitespace, prose,
/// operators, separators, exponents, and values with a decimal point. Length
/// is checked before trimming or scanning; the caller owns bounded decoding.
#[must_use]
pub fn exact_integer(expected: i64, candidate: &str, finish: Finish) -> Verdict {
    if finish != Finish::EndOfSequence {
        return Verdict::Incomplete;
    }
    if candidate.len() > MAX_INTEGER_ANSWER_BYTES {
        return Verdict::TooLong;
    }
    let text = candidate.trim_ascii();
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Verdict::Malformed;
    }
    match text.parse::<i64>() {
        Ok(value) if value == expected => Verdict::Accepted,
        Ok(_) => Verdict::Incorrect,
        Err(_) => Verdict::Malformed,
    }
}
