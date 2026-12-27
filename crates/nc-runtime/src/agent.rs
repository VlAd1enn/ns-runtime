//! A bounded, sequential workflow for local inference. A plan is caller-supplied, not
//! model-generated. Steps may consume the previous output, but cannot create steps,
//! invoke tools, access the filesystem, or make network requests. Cancellation is cooperative.
//!
//! The runner retains only the previous result. Limits apply to generated tokens and
//! UTF-8 bytes, not CPU time, the size of the loaded model, or a backend's internal memory.

use std::{error::Error as StdError, fmt};

use crate::{CancellationToken, Error, GenerationConfig, PromptMode, Session};

pub mod task_graph;

/// A generation step. If requested, the preceding output follows the instruction after two newlines.
#[derive(Debug, Clone, Copy)]
pub struct TaskStep<'a> {
    pub instruction: &'a str,
    pub include_previous: bool,
    pub max_tokens: usize,
}

/// Per-task ceilings. The sum of requested token budgets must fit before any inference starts.
/// Hard ceilings are 1,024 steps, 65,536 tokens, and 16 MiB per text field.
#[derive(Debug, Clone, Copy)]
pub struct TaskLimits {
    pub max_steps: usize,
    pub max_total_tokens: usize,
    /// Maximum UTF-8 bytes in any assembled prompt or any single step output.
    pub max_text_bytes: usize,
}

impl Default for TaskLimits {
    fn default() -> Self {
        Self {
            max_steps: 16,
            max_total_tokens: 1024,
            max_text_bytes: 65_536,
        }
    }
}

/// One backend result. `tokens` counts generated token IDs, not bytes or characters.
#[derive(Debug)]
pub struct StepOutput {
    pub text: String,
    pub tokens: usize,
}

#[derive(Debug)]
pub struct TaskResult {
    pub text: String,
    pub steps_completed: usize,
    pub generated_tokens: usize,
}

/// Step indices are zero-based. A failed or cancelled run never executes later steps.
#[derive(Debug)]
pub enum TaskError {
    EmptyPlan,
    StepLimit,
    TokenBudget { step: usize },
    MissingPrevious,
    TextLimit { step: usize },
    Cancelled { step: usize },
    Backend { step: usize, source: Error },
}

impl fmt::Display for TaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPlan => f.write_str("task has no steps"),
            Self::StepLimit => f.write_str("task exceeds step limit"),
            Self::TokenBudget { step } => {
                write!(f, "invalid or exceeded token budget at step {step}")
            }
            Self::MissingPrevious => f.write_str("first step cannot use a previous output"),
            Self::TextLimit { step } => write!(f, "task text limit exceeded at step {step}"),
            Self::Cancelled { step } => write!(f, "task cancelled at step {step}"),
            Self::Backend { step, source } => {
                write!(f, "inference failed at step {step}: {source}")
            }
        }
    }
}

impl StdError for TaskError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Backend { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Run a fixed plan using greedy generation in completion mode. No chat history is appended.
/// The session's normal context-window policy and model-level generation limits also apply.
pub fn run_task(
    session: &mut Session,
    steps: &[TaskStep<'_>],
    limits: TaskLimits,
    cancel: &CancellationToken,
) -> Result<TaskResult, TaskError> {
    run_task_with(steps, limits, cancel, |step, prompt, max_tokens, cancel| {
        let cfg = GenerationConfig::greedy(max_tokens);
        let mut bytes = 0usize;
        let mut too_long = false;
        let result = session
            .generate_with_options(
                prompt,
                PromptMode::Complete,
                None,
                "",
                &cfg,
                Some(cancel),
                |chunk| match bytes
                    .checked_add(chunk.len())
                    .filter(|n| *n <= limits.max_text_bytes.min(16 * 1024 * 1024))
                {
                    Some(n) => {
                        bytes = n;
                        true
                    }
                    None => {
                        too_long = true;
                        false
                    }
                },
            )
            .map_err(|source| TaskError::Backend { step, source })?;
        if too_long {
            return Err(TaskError::TextLimit { step });
        }
        if result.cancelled {
            return Err(TaskError::Cancelled { step });
        }
        Ok(StepOutput {
            text: result.text,
            tokens: result.token_ids.len(),
        })
    })
}

/// Host adapter for a trusted inference implementation. The callback receives the
/// zero-based step index, fully assembled prompt, maximum output tokens and cancellation
/// token. Custom backends must honor limits while generating and check cancellation;
/// returned byte and token counts are checked again before the next step.
pub fn run_task_with(
    steps: &[TaskStep<'_>],
    limits: TaskLimits,
    cancel: &CancellationToken,
    mut infer: impl FnMut(usize, &str, usize, &CancellationToken) -> Result<StepOutput, TaskError>,
) -> Result<TaskResult, TaskError> {
    // Keep requests bounded even when a host passes unvalidated per-request limits.
    let limits = TaskLimits {
        max_steps: limits.max_steps.min(1024),
        max_total_tokens: limits.max_total_tokens.min(65_536),
        max_text_bytes: limits.max_text_bytes.min(16 * 1024 * 1024),
    };
    if steps.is_empty() {
        return Err(TaskError::EmptyPlan);
    }
    if steps.len() > limits.max_steps {
        return Err(TaskError::StepLimit);
    }
    if steps[0].include_previous {
        return Err(TaskError::MissingPrevious);
    }
    let mut budget = limits.max_total_tokens;
    for (i, s) in steps.iter().enumerate() {
        if s.max_tokens == 0 {
            return Err(TaskError::TokenBudget { step: i });
        }
        budget = budget
            .checked_sub(s.max_tokens)
            .ok_or(TaskError::TokenBudget { step: i })?;
        if s.instruction.len() > limits.max_text_bytes {
            return Err(TaskError::TextLimit { step: i });
        }
    }
    let mut text = String::new();
    let mut generated_tokens = 0usize;
    for (i, s) in steps.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(TaskError::Cancelled { step: i });
        }
        let joined;
        let prompt = if s.include_previous {
            let len = s
                .instruction
                .len()
                .checked_add(2)
                .and_then(|n| n.checked_add(text.len()))
                .filter(|n| *n <= limits.max_text_bytes.min(16 * 1024 * 1024))
                .ok_or(TaskError::TextLimit { step: i })?;
            let mut buf = String::with_capacity(len);
            buf.push_str(s.instruction);
            buf.push_str("\n\n");
            buf.push_str(&text);
            joined = buf;
            joined.as_str()
        } else {
            s.instruction
        };
        let result = infer(i, prompt, s.max_tokens, cancel)?;
        if cancel.is_cancelled() {
            return Err(TaskError::Cancelled { step: i });
        }
        if result.tokens > s.max_tokens {
            return Err(TaskError::TokenBudget { step: i });
        }
        if result.text.len() > limits.max_text_bytes {
            return Err(TaskError::TextLimit { step: i });
        }
        // Each result fits its reservation and the sum of reservations was checked above.
        generated_tokens += result.tokens;
        text = result.text;
    }
    Ok(TaskResult {
        text,
        generated_tokens,
        steps_completed: steps.len(),
    })
}
