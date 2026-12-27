//! Deterministic token-window selection. Budgets describe a real model context
//! window, not a way to increase it. Counts include template framing tokens.

use std::{error::Error, fmt};

use crate::Tokenizer;

/// Input capacity after reserving generation tokens in the caller's model window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextBudget {
    prompt_limit: usize,
}

/// Why the context could not fit. Required tokens are never silently truncated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContextError {
    ReserveExceedsWindow {
        window: usize,
        reserve: usize,
    },
    PinnedTooLong {
        required: usize,
        prompt_limit: usize,
    },
    TokenCountOverflow,
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReserveExceedsWindow { window, reserve } => write!(
                f,
                "generation reserve {reserve} exceeds model context window {window}"
            ),
            Self::PinnedTooLong {
                required,
                prompt_limit,
            } => write!(
                f,
                "required prompt needs {required} tokens, only {prompt_limit} fit"
            ),
            Self::TokenCountOverflow => f.write_str("required token count overflows usize"),
        }
    }
}

impl Error for ContextError {}

/// Selected prompt in its original token order. No partial turn is returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FittedContext {
    pub tokens: Vec<u32>,
    /// Input history before this index was omitted (chronological input order).
    pub first_retained_turn: usize,
}

impl ContextBudget {
    pub fn new(model_context: usize, reserved_output: usize) -> Result<Self, ContextError> {
        let prompt_limit = model_context.checked_sub(reserved_output).ok_or(
            ContextError::ReserveExceedsWindow {
                window: model_context,
                reserve: reserved_output,
            },
        )?;
        Ok(Self { prompt_limit })
    }

    #[must_use]
    pub const fn prompt_limit(self) -> usize {
        self.prompt_limit
    }

    /// Keep the entire system prefix and current request (including markers),
    /// then take the longest contiguous suffix of whole history turns that fits.
    /// Input history must be oldest first. Post-tokenization only: no re-encoding
    /// or extra allocation proportional to discarded history. For templates
    /// whose tokenization spans segment boundaries, use `try_build_chat_prompt`.
    pub fn fit(
        self,
        pinned_prefix: &[u32],
        history: &[&[u32]],
        current_request: &[u32],
    ) -> Result<FittedContext, ContextError> {
        let required = pinned_prefix
            .len()
            .checked_add(current_request.len())
            .ok_or(ContextError::TokenCountOverflow)?;
        let mut left =
            self.prompt_limit
                .checked_sub(required)
                .ok_or(ContextError::PinnedTooLong {
                    required,
                    prompt_limit: self.prompt_limit,
                })?;
        let mut first = history.len();
        for turn in history.iter().rev() {
            let Some(remainder) = left.checked_sub(turn.len()) else {
                break;
            };
            left = remainder;
            first -= 1;
        }
        let mut tokens = Vec::with_capacity(self.prompt_limit - left);
        tokens.extend_from_slice(pinned_prefix);
        for turn in &history[first..] {
            tokens.extend_from_slice(turn);
        }
        tokens.extend_from_slice(current_request);
        Ok(FittedContext {
            tokens,
            first_retained_turn: first,
        })
    }
}

impl Tokenizer {
    /// Build a chat prompt with the native template and stop IDs, keeping whole
    /// recent turns. Return an error, not a malformed or over-budget prompt, if
    /// the mandatory formatted prompt alone exceeds the input allowance.
    pub fn try_build_chat_prompt(
        &self,
        system_override: Option<&str>,
        turns: &[(String, String)],
        current_user: &str,
        budget: ContextBudget,
    ) -> Result<(Vec<u32>, Vec<u32>), ContextError> {
        let (ids, stops) =
            self.build_chat_prompt(system_override, turns, current_user, budget.prompt_limit);
        if ids.len() > budget.prompt_limit {
            return Err(ContextError::PinnedTooLong {
                required: ids.len(),
                prompt_limit: budget.prompt_limit,
            });
        }
        Ok((ids, stops))
    }
}
