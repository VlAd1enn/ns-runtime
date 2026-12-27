//! Local, bounded model-backed workflows. Every generation/verification/read is
//! admitted by the caller's capability policy; the workflow never loads arbitrary
//! paths, starts processes, or performs network I/O. This is not an OS sandbox.
pub mod reasoning;
use reasoning::WorkflowMode;
use std::{cell::RefCell, fmt, io};

use ns_sampling::{
    reasoning::{
        MAX_CANDIDATES, MAX_PROPOSALS, MAX_TOKENS_PER_CANDIDATE, SearchError, SearchLimits,
    },
    verification::{exact_integer, exact_tokens},
};
use ns_tokenizer::context::ContextBudget;

use crate::{
    CancellationToken, Error, GenerationConfig, Session,
    agent::TaskLimits,
    permissions::{Capability, PermissionError, ResourceId, Scope, TaskPermissions},
    retrieval::{LocalMemory, MAX_HITS, MAX_QUERY_BYTES},
    sandbox::{SandboxError, SandboxLimits, Value, verify_integer_candidate},
    verification::{
        MAX_VERIFICATION_BYTES, VerificationCheck, VerificationDetail, VerificationLimits,
        VerificationOutcome, VerificationReport, verify_candidate,
    },
};

/// Trusted reference for a bounded, deterministic answer check. It is not
/// appended to the prompt. Truncation does not satisfy a reference.
#[derive(Debug, Clone, Copy)]
pub enum Verification<'a> {
    Integer(i64),
    Tokens(&'a [u32]),
    /// Exact complete decoded bytes; charges input plus trusted reference bytes.
    ExpectedOutput(&'a str),
    /// JSON syntax only, not a correctness/schema assertion. Charges input bytes.
    JsonSyntax,
    /// Structural equality against trusted JSON with unique names and i64 integer lexemes.
    JsonIntegralValue(&'a str),
}

/// Host-supplied pure bytecode check for an integer model candidate. The
/// candidate is input zero; the remaining inputs are trusted constants.
#[derive(Debug, Clone, Copy)]
pub struct SandboxVerification<'a> {
    pub resource: ResourceId,
    pub program: &'a [u8],
    pub trusted_inputs: &'a [Value],
    pub limits: SandboxLimits,
}

#[derive(Debug, Clone, Copy)]
pub struct WorkflowStep<'a> {
    pub instruction: &'a str,
    pub include_previous: bool,
    pub max_tokens: usize,
    pub candidates: usize,
    pub verification: Option<Verification<'a>>,
}

#[derive(Debug, Clone, Copy)]
pub struct WorkflowConfig {
    pub limits: TaskLimits,
    pub seed: u64,
    pub temperature: f32,
    pub model_resource: ResourceId,
}

impl Default for WorkflowConfig {
    fn default() -> Self {
        Self {
            limits: TaskLimits::default(),
            seed: 42,
            temperature: 0.0,
            model_resource: ResourceId(0),
        }
    }
}

/// Caller-provided, already-loaded local memory. No paths or external services
/// can be chosen by the generated text. Only whole hits that fit are included.
#[derive(Debug, Clone, Copy)]
pub struct MemoryContext<'a> {
    pub memory: &'a LocalMemory,
    pub resource: ResourceId,
    pub max_hits: usize,
}

#[derive(Debug)]
pub struct WorkflowResult {
    pub text: String,
    pub steps_completed: usize,
    /// All returned non-EOS tokens generated across all attempted candidates.
    pub generated_tokens: usize,
    /// Total tokens from winning candidates, one per completed step.
    pub selected_tokens: usize,
    pub candidates_generated: usize,
    pub verified_steps: usize,
    /// In order of inclusion in model prompts; an ID may appear in multiple steps.
    pub retrieved_ids: Vec<u64>,
}

#[derive(Debug)]
pub enum WorkflowError {
    InvalidPlan(&'static str),
    Context {
        step: usize,
        message: String,
    },
    Permission {
        step: usize,
        source: PermissionError,
    },
    Backend {
        step: usize,
        source: Error,
    },
    Memory {
        step: usize,
        source: io::Error,
    },
    Cancelled {
        step: usize,
    },
    NoVerifiedCandidate {
        step: usize,
    },
    InvalidCandidate {
        step: usize,
    },
    StructuredVerification {
        step: usize,
        report: VerificationReport,
    },
}

impl fmt::Display for WorkflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlan(message) => write!(f, "invalid workflow: {message}"),
            Self::Context { step, message } => write!(f, "step {step} context: {message}"),
            Self::Permission { step, source } => write!(f, "step {step}: {source}"),
            Self::Backend { step, source } => write!(f, "step {step} inference: {source}"),
            Self::Memory { step, source } => write!(f, "step {step} memory: {source}"),
            Self::Cancelled { step } => write!(f, "workflow cancelled at step {step}"),
            Self::NoVerifiedCandidate { step } => write!(f, "no candidate verified at step {step}"),
            Self::InvalidCandidate { step } => write!(f, "invalid candidate at step {step}"),
            Self::StructuredVerification { step, report } => write!(f, "step {step}: {report}"),
        }
    }
}
impl std::error::Error for WorkflowError {}

fn check_cancel(cancel: &CancellationToken, step: usize) -> Result<(), WorkflowError> {
    if cancel.is_cancelled() {
        return Err(WorkflowError::Cancelled { step });
    }
    Ok(())
}

fn preflight(
    steps: &[WorkflowStep<'_>],
    config: WorkflowConfig,
    memory: Option<MemoryContext<'_>>,
) -> Result<usize, WorkflowError> {
    let bad = WorkflowError::InvalidPlan;
    let text_limit = config.limits.max_text_bytes.min(16 * 1024 * 1024);
    if steps.is_empty()
        || steps.len() > config.limits.max_steps.min(1024)
        || steps[0].include_previous
    {
        return Err(bad("invalid step count or first-step handoff"));
    }
    if !config.temperature.is_finite() || config.temperature < 0.0 {
        return Err(bad("temperature must be finite and nonnegative"));
    }
    if let Some(mem) = memory
        && (mem.max_hits == 0 || mem.max_hits > MAX_HITS)
    {
        return Err(bad("memory hit count outside permitted bounds"));
    }
    let mut remaining = config.limits.max_total_tokens.min(65_536);
    for step in steps {
        if step.instruction.trim().is_empty() || step.instruction.len() > text_limit {
            return Err(bad("step text empty or exceeds byte limit"));
        }
        if memory.is_some() && step.instruction.len() > MAX_QUERY_BYTES {
            return Err(bad("memory query exceeds byte limit"));
        }
        if step.candidates == 0
            || step.candidates > MAX_CANDIDATES
            || step.max_tokens == 0
            || step.max_tokens > MAX_TOKENS_PER_CANDIDATE
            || step.candidates > MAX_PROPOSALS / step.max_tokens
        {
            return Err(bad("candidate count or per-candidate token limit invalid"));
        }
        if let Some(Verification::Tokens(expected)) = step.verification
            && (expected.is_empty() || expected.len() >= step.max_tokens)
        {
            return Err(bad("trusted reference needs room for a terminating EOS"));
        }
        if let Some(
            Verification::ExpectedOutput(expected) | Verification::JsonIntegralValue(expected),
        ) = step.verification
            && expected.len() > text_limit.min(MAX_VERIFICATION_BYTES)
        {
            return Err(bad(
                "trusted text reference exceeds verification byte limit",
            ));
        }
        remaining = remaining
            .checked_sub(step.candidates * step.max_tokens)
            .ok_or_else(|| bad("total candidate token budget exceeded"))?;
    }
    Ok(text_limit)
}

/// Execute a fixed, host-supplied plan with model-backed best-of-N generation.
/// Unverified branches are ranked by mean sampled-token log probability (not
/// truth). Verified branches are accepted only by the explicit reference.
/// Every candidate reserves a full max_tokens capability allowance in advance,
/// including candidates which terminate early. Actual generated work is also
/// reported separately. Cancellation is cooperative, not a wall-clock deadline.
pub fn run_workflow(
    session: &mut Session,
    steps: &[WorkflowStep<'_>],
    config: WorkflowConfig,
    memory: Option<MemoryContext<'_>>,
    permissions: &mut TaskPermissions,
    cancel: &CancellationToken,
) -> Result<WorkflowResult, WorkflowError> {
    run_workflow_impl(
        session,
        steps,
        config,
        memory,
        WorkflowMode::Standard,
        permissions,
        cancel,
    )
}

/// Opt-in workflow with independently resource-scoped pure integer verifiers.
/// The host supplies one entry per step; ordinary and sandbox verification
/// cannot both apply to the same step. The ordinary workflow API is unchanged.
/// Sandbox admission reserves its own code-byte + declared-step allowance.
/// This is only an in-process interpreter; no native code or host tools execute.
pub fn run_workflow_with_sandbox(
    session: &mut Session,
    steps: &[WorkflowStep<'_>],
    config: WorkflowConfig,
    memory: Option<MemoryContext<'_>>,
    verifiers: &[Option<SandboxVerification<'_>>],
    permissions: &mut TaskPermissions,
    cancel: &CancellationToken,
) -> Result<WorkflowResult, WorkflowError> {
    if steps.len() != verifiers.len()
        || steps
            .iter()
            .zip(verifiers)
            .any(|(step, sandbox)| step.verification.is_some() && sandbox.is_some())
    {
        return Err(WorkflowError::InvalidPlan(
            "one verification kind per step; sidecar length must match steps",
        ));
    }
    run_workflow_impl(
        session,
        steps,
        config,
        memory,
        WorkflowMode::Sandbox(verifiers),
        permissions,
        cancel,
    )
}

fn run_workflow_impl(
    session: &mut Session,
    steps: &[WorkflowStep<'_>],
    config: WorkflowConfig,
    memory: Option<MemoryContext<'_>>,
    mut mode: WorkflowMode<'_>,
    permissions: &mut TaskPermissions,
    cancel: &CancellationToken,
) -> Result<WorkflowResult, WorkflowError> {
    let text_limit = preflight(steps, config, memory)?;
    let model = session.model().clone();
    let tokenizer = model.tokenizer();
    let mut result = WorkflowResult {
        text: String::new(),
        steps_completed: 0,
        generated_tokens: 0,
        selected_tokens: 0,
        candidates_generated: 0,
        verified_steps: 0,
        retrieved_ids: Vec::new(),
    };
    for (index, step) in steps.iter().enumerate() {
        check_cancel(cancel, index)?;
        let sandbox_reference = mode.sandbox(index);
        let ctx_err = |message: String| WorkflowError::Context {
            step: index,
            message,
        };
        let budget = ContextBudget::new(session.max_context(), step.max_tokens)
            .map_err(|e| ctx_err(e.to_string()))?;
        let mut prompt = step.instruction.to_owned();
        if step.include_previous {
            let bytes = prompt
                .len()
                .checked_add(2)
                .and_then(|n| n.checked_add(result.text.len()));
            if !bytes.is_some_and(|n| n <= text_limit) {
                return Err(ctx_err(
                    "combined step and previous answer exceed byte limit".into(),
                ));
            }
            prompt.push_str("\n\n");
            prompt.push_str(&result.text);
        }
        let mut encoded = tokenizer.build_complete_prompt(&prompt);
        if encoded.0.is_empty() || encoded.0.len() > budget.prompt_limit() {
            return Err(ctx_err(
                "mandatory formatted prompt does not fit reserved context".into(),
            ));
        }
        if let Some(mem) = memory {
            let scope = Scope {
                capability: Capability::ReadMemory,
                resource: mem.resource,
            };
            let hits = permissions
                .invoke(scope, mem.max_hits as u64, || {
                    mem.memory.search(step.instruction, mem.max_hits)
                })
                .map_err(|source| WorkflowError::Permission {
                    step: index,
                    source,
                })?
                .map_err(|source| WorkflowError::Memory {
                    step: index,
                    source,
                })?;
            // Mandatory prompt is preserved; only whole optional reference records
            // are included. Re-encode joined text (BPE boundaries may differ).
            for hit in hits {
                check_cancel(cancel, index)?;
                let marker = "\n\n[Local reference data]\n";
                let end = prompt
                    .len()
                    .checked_add(marker.len())
                    .and_then(|n| n.checked_add(hit.text.len()));
                if !end.is_some_and(|n| n <= text_limit) {
                    continue;
                }
                let old_len = prompt.len();
                prompt.push_str(marker);
                prompt.push_str(hit.text);
                let next = tokenizer.build_complete_prompt(&prompt);
                if next.0.len() <= budget.prompt_limit() {
                    encoded = next;
                    result.retrieved_ids.push(hit.id);
                } else {
                    prompt.truncate(old_len);
                }
            }
        }

        // Reuse Session's optimized inference loop once per branch. The small
        // best_of_n adapter replays each real generated token to the scorer.
        // No prompt/header or EOS is counted as a returned candidate token.
        #[derive(Default)]
        struct Branch {
            tokens: Vec<u32>,
            score: f64,
            complete: bool,
        }
        let branch = RefCell::new(Branch::default());
        let policy = RefCell::new(&mut *permissions);
        let gen_scope = Scope {
            capability: Capability::Generate,
            resource: config.model_resource,
        };
        let verify_scope = Scope {
            capability: Capability::Verify,
            resource: config.model_resource,
        };
        let search = mode.select(
            index + 1 == steps.len(),
            SearchLimits {
                candidates: step.candidates,
                tokens_per_candidate: step.max_tokens,
            },
            config.seed.wrapping_add(index as u64),
            |_, prefix, rng| {
                check_cancel(cancel, index)?;
                if prefix.is_empty() {
                    let mut cfg = GenerationConfig::greedy(step.max_tokens);
                    cfg.temperature = config.temperature;
                    cfg.seed = rng.next_u64();
                    cfg.return_logprobs = true;
                    let mut bytes = 0usize;
                    let mut text_overrun = false;
                    let generated = policy
                        .borrow_mut()
                        .invoke(gen_scope, step.max_tokens as u64, || {
                            session.generate_from_token_ids(
                                &encoded.0,
                                &encoded.1,
                                Vec::new(),
                                &cfg,
                                Some(cancel),
                                &mut |chunk| {
                                    if cancel.is_cancelled() {
                                        return false;
                                    }
                                    match bytes
                                        .checked_add(chunk.len())
                                        .filter(|&n| n <= text_limit)
                                    {
                                        Some(n) => {
                                            bytes = n;
                                            true
                                        }
                                        None => {
                                            text_overrun = true;
                                            false
                                        }
                                    }
                                },
                            )
                        })
                        .map_err(|source| WorkflowError::Permission {
                            step: index,
                            source,
                        })?
                        .map_err(|source| WorkflowError::Backend {
                            step: index,
                            source,
                        })?;
                    check_cancel(cancel, index)?;
                    if text_overrun || generated.text.len() > text_limit {
                        return Err(ctx_err("candidate output exceeds byte limit".into()));
                    }
                    if generated.cancelled {
                        return Err(WorkflowError::Cancelled { step: index });
                    }
                    if generated.token_ids.len() > step.max_tokens
                        || generated.logprobs.len() != generated.token_ids.len()
                        || (!generated.eos_stopped && generated.token_ids.len() < step.max_tokens)
                    {
                        return Err(WorkflowError::InvalidCandidate { step: index });
                    }
                    let score = if generated.logprobs.is_empty() {
                        f64::MIN // prefer any nonempty finite-scored answer
                    } else {
                        generated
                            .logprobs
                            .iter()
                            .map(|&x| f64::from(x))
                            .sum::<f64>()
                            / generated.logprobs.len() as f64
                    };
                    if !score.is_finite() {
                        return Err(WorkflowError::InvalidCandidate { step: index });
                    }
                    result.generated_tokens += generated.token_ids.len();
                    result.candidates_generated += 1;
                    *branch.borrow_mut() = Branch {
                        tokens: generated.token_ids,
                        score,
                        complete: generated.eos_stopped,
                    };
                }
                let b = branch.borrow();
                match b.tokens.get(prefix.len()).copied() {
                    Some(token) => Ok(Some(token)),
                    None if b.complete => Ok(None),
                    None => Err(WorkflowError::InvalidCandidate { step: index }),
                }
            },
            |tokens, finish| {
                check_cancel(cancel, index)?;
                let score = branch.borrow().score;
                if let Some(reference) = sandbox_reference {
                    let verified = verify_integer_candidate(
                        &mut policy.borrow_mut(),
                        reference.resource,
                        reference.program,
                        reference.trusted_inputs,
                        reference.limits,
                        &tokenizer.decode(tokens, true),
                        finish,
                    )
                    .map_err(|error| match error {
                        SandboxError::Permission(source) => WorkflowError::Permission {
                            step: index,
                            source,
                        },
                        _ => WorkflowError::InvalidCandidate { step: index },
                    })?;
                    return Ok(verified.then_some(score));
                }
                let Some(reference) = step.verification else {
                    return Ok(Some(score));
                };
                // Keep the existing integer/token paths' legacy one-unit
                // accounting. New textual verifiers reserve actual bounded
                // byte work exactly once through the structured verifier API.
                let check = match reference {
                    Verification::ExpectedOutput(expected) => {
                        VerificationCheck::ExpectedOutput(expected)
                    }
                    Verification::JsonSyntax => VerificationCheck::JsonSyntax,
                    Verification::JsonIntegralValue(expected) => {
                        VerificationCheck::JsonIntegralValue(expected)
                    }
                    Verification::Integer(expected) => {
                        let verdict = policy
                            .borrow_mut()
                            .invoke(verify_scope, 1, || {
                                exact_integer(expected, &tokenizer.decode(tokens, true), finish)
                            })
                            .map_err(|source| WorkflowError::Permission {
                                step: index,
                                source,
                            })?;
                        return Ok(verdict.selection_score().map(|_| score));
                    }
                    Verification::Tokens(expected) => {
                        let verdict = policy
                            .borrow_mut()
                            .invoke(verify_scope, 1, || exact_tokens(expected, tokens, finish))
                            .map_err(|source| WorkflowError::Permission {
                                step: index,
                                source,
                            })?;
                        return Ok(verdict.selection_score().map(|_| score));
                    }
                };
                let decoded = tokenizer.decode(tokens, true);
                let limits = VerificationLimits {
                    max_bytes: text_limit.min(MAX_VERIFICATION_BYTES),
                    ..VerificationLimits::default()
                };
                let report = verify_candidate(
                    &mut policy.borrow_mut(),
                    verify_scope.resource,
                    check,
                    &decoded,
                    finish,
                    limits,
                );
                if let VerificationDetail::Permission(source) = report.detail {
                    return Err(WorkflowError::Permission {
                        step: index,
                        source,
                    });
                }
                match report.outcome {
                    VerificationOutcome::Verified => Ok(Some(score)),
                    VerificationOutcome::Failed | VerificationOutcome::Inconclusive => Ok(None),
                    _ => Err(WorkflowError::StructuredVerification {
                        step: index,
                        report,
                    }),
                }
            },
        );
        let chosen = match search {
            Ok(choice) => choice,
            Err(SearchError::Propose { source, .. } | SearchError::Score { source, .. }) => {
                return Err(source);
            }
            Err(SearchError::AllRejected) => {
                return Err(WorkflowError::NoVerifiedCandidate { step: index });
            }
            Err(_) => return Err(WorkflowError::InvalidCandidate { step: index }),
        };
        result.selected_tokens += chosen.tokens.len();
        result.text = tokenizer.decode(&chosen.tokens, true);
        if result.text.len() > text_limit {
            return Err(ctx_err("selected output exceeds byte limit".into()));
        }
        result.steps_completed += 1;
        result.verified_steps +=
            usize::from(step.verification.is_some() || sandbox_reference.is_some());
    }
    Ok(result)
}
