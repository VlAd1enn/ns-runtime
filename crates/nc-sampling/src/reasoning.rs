//! Deterministic, bounded best-of-N decoding. The caller owns model inference and
//! scoring. The legacy selector streams branches; opt-in deduplication retains
//! bounded distinct token sequences. Neither loads a model or executes tools.
use crate::SamplerRng;

/// Hard ceilings on an invocation (not a wall-clock limit on the callbacks).
pub const MAX_CANDIDATES: usize = 128;
pub const MAX_TOKENS_PER_CANDIDATE: usize = 8_192;
pub const MAX_PROPOSALS: usize = 262_144;

/// Limits are checked before either callback runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SearchLimits {
    pub candidates: usize,
    pub tokens_per_candidate: usize,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Finish {
    /// Proposal callback signaled end-of-sequence (the EOS token is not appended).
    EndOfSequence,
    /// All token positions were consumed, with no extra lookahead call.
    TokenLimit,
}

/// Explicit branch budgets. Research is never an unbounded search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Instant,
    Low,
    Medium,
    High,
    ExtraHigh,
    Research(usize),
}

impl ReasoningEffort {
    pub fn parse(label: &str, research_candidates: Option<usize>) -> Result<Self, &'static str> {
        if label != "research" && research_candidates.is_some() {
            return Err("only research effort accepts an explicit candidate count");
        }
        let level = match label {
            "instant" => Self::Instant,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "extra-high" => Self::ExtraHigh,
            "research" => Self::Research(
                research_candidates.ok_or("research requires an explicit candidate count")?,
            ),
            _ => return Err("unknown reasoning effort"),
        };
        level.candidates()?;
        Ok(level)
    }

    pub fn candidates(self) -> Result<usize, &'static str> {
        Ok(match self {
            Self::Instant => 1,
            Self::Low => 2,
            Self::Medium => 4,
            Self::High => 8,
            Self::ExtraHigh => 16,
            Self::Research(n) if (1..=MAX_CANDIDATES).contains(&n) => n,
            Self::Research(_) => return Err("research candidates outside 1..=128"),
        })
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Ranking {
    BestScore,
    /// Most frequent exact (token sequence, finish reason) among accepted
    /// candidates, then highest score, then earliest branch. This is sample
    /// agreement, not semantic equivalence or calibrated truth confidence.
    SelfConsistency,
    /// Same accepted exact-token winner as full self-consistency when the
    /// remaining branches would score successfully. Stop only when even all
    /// remaining votes together cannot tie the leader. Counts are observed
    /// work, not projected full-budget agreement; skipped callbacks never run.
    LockedConsensus,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct SearchAgreement {
    pub generated: usize,
    pub unique: usize,
    pub accepted: usize,
    pub selected_votes: usize,
}

/// Only the voted group can gain a vote between calls. Track the top two
/// accepted counts without sorting or traversing every distinct sequence.
#[derive(Default)]
struct VoteLead {
    first: Option<usize>,
    votes: usize,
    runner_up: usize,
}

impl VoteLead {
    fn observe(&mut self, first: usize, votes: usize) {
        if self.first == Some(first) {
            self.votes = votes;
        } else if votes > self.votes {
            self.runner_up = self.votes;
            self.first = Some(first);
            self.votes = votes;
        } else {
            self.runner_up = self.runner_up.max(votes);
        }
    }

    fn locked(&self, remaining: usize) -> bool {
        // An unseen candidate starts at zero. Never stop on a possible tie:
        // a higher verifier score or earlier branch could still win it.
        self.votes > self.runner_up + remaining
    }
}

/// Token/finish-dependent scorer: unlike the legacy per-branch scorer it
/// runs once per distinct (sequence, finish), including rejected candidates.
/// It must not depend on branch identity. Only LockedConsensus may skip branches.
/// At most MAX_PROPOSALS token IDs plus O(MAX_CANDIDATES) records are kept.
pub fn rank_distinct<E>(
    limits: SearchLimits,
    seed: u64,
    ranking: Ranking,
    propose: impl FnMut(usize, &[u32], &mut SamplerRng) -> Result<Option<u32>, E>,
    mut score: impl FnMut(&[u32], Finish) -> Result<Option<f64>, E>,
) -> Result<(Selection, SearchAgreement), SearchError<E>> {
    use std::collections::BTreeMap;
    struct Record {
        first: usize,
        votes: usize,
        score: Option<f64>,
    }
    let mut groups = BTreeMap::<Finish, BTreeMap<Vec<u32>, Record>>::new();
    let mut unique = 0;
    let mut accepted = 0;
    let mut generated = 0;
    let mut lead = VoteLead::default();
    let proposal_calls = visit_branches(limits, seed, propose, |i, seq, finish| {
        let entries = groups.entry(finish).or_default();
        let (first, votes, is_accepted) = if let Some(record) = entries.get_mut(seq) {
            record.votes += 1;
            (record.first, record.votes, record.score.is_some())
        } else {
            let value = score(seq, finish).map_err(|source| SearchError::Score {
                candidate: i,
                source,
            })?;
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(SearchError::NonFiniteScore { candidate: i });
            }
            entries.insert(
                seq.to_vec(),
                Record {
                    first: i,
                    votes: 1,
                    score: value,
                },
            );
            unique += 1;
            (i, 1, value.is_some())
        };
        generated += 1;
        accepted += usize::from(is_accepted);
        if ranking == Ranking::LockedConsensus {
            if is_accepted {
                lead.observe(first, votes);
            }
            if lead.locked(limits.candidates - generated) {
                return Ok(std::ops::ControlFlow::Break(()));
            }
        }
        Ok(std::ops::ControlFlow::Continue(()))
    })?;
    let (tokens, finish, record, score) = groups
        .into_iter()
        .flat_map(|(finish, records)| {
            records.into_iter().filter_map(move |(seq, record)| {
                let score = record.score?;
                Some((seq, finish, record, score))
            })
        })
        .max_by(|a, b| {
            let votes = if ranking != Ranking::BestScore {
                a.2.votes.cmp(&b.2.votes)
            } else {
                std::cmp::Ordering::Equal
            };
            // Non-finite scores have already been rejected. Treat +/-0
            // as an equal score for the deterministic earliest-branch tie.
            votes
                .then_with(|| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.2.first.cmp(&a.2.first))
        })
        .ok_or(SearchError::AllRejected)?;
    Ok((
        Selection {
            candidate: record.first,
            tokens,
            score,
            finish,
            proposal_calls,
            scored_candidates: unique,
        },
        SearchAgreement {
            generated,
            unique,
            accepted,
            selected_votes: record.votes,
        },
    ))
}

/// The winning token sequence and actual work of the entire search.
#[derive(Debug, PartialEq)]
pub struct Selection {
    pub candidate: usize,
    pub tokens: Vec<u32>,
    pub score: f64,
    pub finish: Finish,
    pub proposal_calls: usize,
    pub scored_candidates: usize,
}

#[derive(Debug, PartialEq)]
pub enum SearchError<E> {
    InvalidLimits,
    Propose { candidate: usize, source: E },
    Score { candidate: usize, source: E },
    NonFiniteScore { candidate: usize },
    AllRejected,
}

/// Stream up to `candidates` token sequences through a scorer, keeping only the
/// current sequence and best result. The proposal callback receives the candidate
/// number, its generated prefix (excluding any shared prompt), and a seeded RNG
/// suitable for [crate::SamplingWorkspace::sample]. The first call for each branch
/// has an empty prefix; callers using model caches must restore the prompt there.
/// Return `Ok(None)` from propose for EOS, or from score to reject a candidate.
/// Empty and truncated branches are passed to score with their finish reason.
/// Finite scores are maximized; ties keep the earliest branch. Callback failures
/// and non-finite scores fail closed. For deterministic callbacks, a fixed seed
/// and limits reproduce the result; each branch gets an independent RNG stream.
pub fn best_of_n<E>(
    limits: SearchLimits,
    seed: u64,
    propose: impl FnMut(usize, &[u32], &mut SamplerRng) -> Result<Option<u32>, E>,
    mut score: impl FnMut(usize, &[u32], Finish) -> Result<Option<f64>, E>,
) -> Result<Selection, SearchError<E>> {
    let mut best: Option<Selection> = None;
    let proposal_calls = visit_branches(limits, seed, propose, |candidate, tokens, finish| {
        let Some(value) = score(candidate, tokens, finish)
            .map_err(|source| SearchError::Score { candidate, source })?
        else {
            return Ok(std::ops::ControlFlow::Continue(()));
        };
        if !value.is_finite() {
            return Err(SearchError::NonFiniteScore { candidate });
        }
        if let Some(winner) = best.as_mut() {
            if value > winner.score {
                winner.candidate = candidate;
                winner.score = value;
                winner.finish = finish;
                winner.tokens.clear();
                winner.tokens.extend_from_slice(tokens);
            }
        } else {
            best = Some(Selection {
                candidate,
                tokens: tokens.to_vec(),
                score: value,
                finish,
                proposal_calls: 0,
                scored_candidates: 0,
            });
        }
        Ok(std::ops::ControlFlow::Continue(()))
    })?;
    let mut best = best.ok_or(SearchError::AllRejected)?;
    best.proposal_calls = proposal_calls;
    best.scored_candidates = limits.candidates;
    Ok(best)
}

/// Centralize admission and independent branch RNG streams for both selectors.
/// No more proposal/scoring callbacks occur after the visitor returns Break.
fn visit_branches<E>(
    limits: SearchLimits,
    seed: u64,
    mut propose: impl FnMut(usize, &[u32], &mut SamplerRng) -> Result<Option<u32>, E>,
    mut visit: impl FnMut(usize, &[u32], Finish) -> Result<std::ops::ControlFlow<()>, SearchError<E>>,
) -> Result<usize, SearchError<E>> {
    if limits.candidates == 0
        || limits.candidates > MAX_CANDIDATES
        || limits.tokens_per_candidate == 0
        || limits.tokens_per_candidate > MAX_TOKENS_PER_CANDIDATE
        || limits.candidates > MAX_PROPOSALS / limits.tokens_per_candidate
    {
        return Err(SearchError::InvalidLimits);
    }
    let mut seeds = SamplerRng::new(seed);
    let mut tokens = Vec::with_capacity(limits.tokens_per_candidate);
    let mut proposal_calls = 0;
    for candidate in 0..limits.candidates {
        tokens.clear();
        let mut rng = SamplerRng::new(seeds.next_u64());
        let mut finish = Finish::TokenLimit;
        for _ in 0..limits.tokens_per_candidate {
            proposal_calls += 1;
            match propose(candidate, &tokens, &mut rng)
                .map_err(|source| SearchError::Propose { candidate, source })?
            {
                Some(token) => tokens.push(token),
                None => {
                    finish = Finish::EndOfSequence;
                    break;
                }
            }
        }
        if visit(candidate, &tokens, finish)?.is_break() {
            break;
        }
    }
    Ok(proposal_calls)
}
