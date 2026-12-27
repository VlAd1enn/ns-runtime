//! Opt-in exact candidate accounting for the final model-backed workflow step.
//! Other steps and existing workflows retain their original per-branch scoring.
use super::{
    MemoryContext, SandboxVerification, WorkflowConfig, WorkflowError, WorkflowResult,
    WorkflowStep, run_workflow_impl,
};
use crate::{CancellationToken, Session, permissions::TaskPermissions};
pub use nc_sampling::reasoning::{Ranking, ReasoningEffort, SearchAgreement};
use nc_sampling::{
    SamplerRng,
    reasoning::{Finish, SearchError, SearchLimits, Selection, best_of_n, rank_distinct},
};

#[derive(Debug, Clone, Copy)]
pub struct ReasoningOptions {
    pub effort: ReasoningEffort,
    pub ranking: Ranking,
}

/// Run the existing capability-scoped workflow and rank the final step's
/// actual model generations. The declared final branch count must match
/// the requested effort. A token budget shortfall is an error, not a clamp.
pub fn run_reasoning_workflow(
    session: &mut Session,
    steps: &[WorkflowStep<'_>],
    config: WorkflowConfig,
    memory: Option<MemoryContext<'_>>,
    permissions: &mut TaskPermissions,
    cancel: &CancellationToken,
    options: ReasoningOptions,
) -> Result<(WorkflowResult, SearchAgreement), WorkflowError> {
    let candidates = options
        .effort
        .candidates()
        .map_err(WorkflowError::InvalidPlan)?;
    if steps
        .last()
        .is_none_or(|step| step.candidates != candidates)
    {
        return Err(WorkflowError::InvalidPlan(
            "final candidate count must match explicit effort",
        ));
    }
    let mut agreement = None;
    let result = run_workflow_impl(
        session,
        steps,
        config,
        memory,
        WorkflowMode::Ranked(options.ranking, &mut agreement),
        permissions,
        cancel,
    )?;
    let agreement =
        agreement.ok_or(WorkflowError::InvalidPlan("missing final candidate counts"))?;
    Ok((result, agreement))
}

pub(super) enum WorkflowMode<'a> {
    Standard,
    Sandbox(&'a [Option<SandboxVerification<'a>>]),
    Ranked(Ranking, &'a mut Option<SearchAgreement>),
}

impl<'a> WorkflowMode<'a> {
    pub(super) fn sandbox(&self, step: usize) -> Option<SandboxVerification<'a>> {
        match self {
            Self::Sandbox(checks) => checks[step],
            _ => None,
        }
    }

    pub(super) fn select<E>(
        &mut self,
        final_step: bool,
        limits: SearchLimits,
        seed: u64,
        propose: impl FnMut(usize, &[u32], &mut SamplerRng) -> Result<Option<u32>, E>,
        mut score: impl FnMut(&[u32], Finish) -> Result<Option<f64>, E>,
    ) -> Result<Selection, SearchError<E>> {
        if final_step && let Self::Ranked(ranking, stats) = self {
            // The workflow scorer reads only the current decoded branch,
            // finish and trusted verifier, never the numerical branch index.
            let (winner, agreement) = rank_distinct(limits, seed, *ranking, propose, score)?;
            **stats = Some(agreement);
            return Ok(winner);
        }
        best_of_n(limits, seed, propose, |_, tokens, finish| {
            score(tokens, finish)
        })
    }
}
