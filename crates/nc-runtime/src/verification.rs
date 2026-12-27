//! Bounded, capability-scoped answer verification for local workflows.
//! This is not a native-code sandbox. All inputs are data, never shell commands.
//! No filesystem, network, process, or credential access is performed.

use std::{
    fmt,
    time::{Duration, Instant},
};

use nc_core::JsonValue;
use nc_sampling::{
    reasoning::Finish,
    verification::{MAX_INTEGER_ANSWER_BYTES, Verdict, exact_integer},
};

use crate::{
    permissions::{Capability, PermissionError, ResourceId, Scope, TaskPermissions},
    sandbox::{SandboxError, SandboxLimits, Value, verify_integer_candidate},
};

pub const MAX_VERIFICATION_BYTES: usize = 64 * 1024;
pub const MAX_VERIFICATION_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerificationOutcome {
    Verified,
    Failed,
    Inconclusive,
    Timeout,
    ResourceLimit,
    InfrastructureError,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerificationDetail {
    ExactMatch,
    DifferentOutput,
    CorrectInteger,
    IncorrectInteger,
    MalformedInteger,
    JsonSyntaxAccepted,
    InvalidJson { offset: usize },
    JsonValueMatch,
    InvalidIntegralJson { offset: usize },
    InvalidIntegralJsonReference { offset: usize },
    JsonDepthLimit,
    PredicateTrue,
    PredicateFalse,
    IncompleteCandidate,
    InputLimit,
    ReferenceLimit,
    DeadlineExceeded,
    InvalidLimits,
    InvalidReference,
    Permission(PermissionError),
    Interpreter(SandboxError),
    UnsupportedGeneralToml,
    OsIsolationUnavailable,
    MissingAlgorithmVerifier,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerificationReport {
    pub outcome: VerificationOutcome,
    pub detail: VerificationDetail,
}

impl VerificationReport {
    const fn new(outcome: VerificationOutcome, detail: VerificationDetail) -> Self {
        Self { outcome, detail }
    }

    /// Only actual verification receives a positive selection score. A syntax
    /// check scores syntax only, never factual correctness or schema adherence.
    #[must_use]
    pub const fn selection_score(self) -> Option<f64> {
        match self.outcome {
            VerificationOutcome::Verified => Some(1.0),
            _ => None,
        }
    }
}

impl fmt::Display for VerificationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "verification {:?}: {:?}", self.outcome, self.detail)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerificationLimits {
    /// Maximum bytes in each candidate and trusted reference, checked before scans.
    pub max_bytes: usize,
    /// Cooperative wall time checked before and after bounded local computation.
    /// This does not preempt a parser or bytecode instruction. Zero is expired.
    pub timeout: Duration,
}

impl Default for VerificationLimits {
    fn default() -> Self {
        Self {
            max_bytes: MAX_VERIFICATION_BYTES,
            timeout: MAX_VERIFICATION_TIMEOUT,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum VerificationCheck<'a> {
    /// Exact UTF-8 bytes; no trimming or normalization. Empty output is allowed.
    ExpectedOutput(&'a str),
    Integer(i64),
    /// Syntax accepted by the native JSON parser only. Not a JSON schema check
    /// or semantic value comparison, including duplicate-key and numeric rules.
    JsonSyntax,
    /// Compare a complete document to a trusted reference. Objects have
    /// unique decoded names, arrays are ordered, and only i64 integer number
    /// lexemes are admitted. No float coercion or duplicate-key overwrite.
    JsonIntegralValue(&'a str),
    /// Trusted host bytecode, never interpreted from candidate text.
    PureIntegerPredicate {
        program: &'a [u8],
        trusted_inputs: &'a [Value],
        limits: SandboxLimits,
    },
    /// The training-config parser is not general TOML. Do not silently use it.
    GeneralTomlSyntax,
    /// Arbitrary generated-code execution is disabled without effective OS isolation.
    RustCompile,
    RustUnitTests,
    PropertyTests,
    AlgorithmCorrectness,
}

fn permission(error: PermissionError) -> VerificationReport {
    use VerificationOutcome::*;
    let outcome = match error {
        PermissionError::CallLimit | PermissionError::PerCallLimit | PermissionError::UnitLimit => {
            ResourceLimit
        }
        PermissionError::NotGranted => Inconclusive,
        _ => InfrastructureError,
    };
    VerificationReport::new(outcome, VerificationDetail::Permission(error))
}

fn interpreter_error(error: SandboxError) -> VerificationReport {
    use VerificationOutcome::*;
    match error {
        SandboxError::Permission(e) => permission(e),
        _ => {
            let outcome = match error {
                SandboxError::ProgramLimit
                | SandboxError::InstructionLimit
                | SandboxError::InputLimit
                | SandboxError::StepLimit
                | SandboxError::StackLimit { .. }
                | SandboxError::OutputLimit { .. } => ResourceLimit,
                SandboxError::Overflow { .. } | SandboxError::DivideByZero { .. } => Inconclusive,
                _ => InfrastructureError,
            };
            VerificationReport::new(outcome, VerificationDetail::Interpreter(error))
        }
    }
}

fn verify_integral_json(expected: &str, candidate: &str) -> VerificationReport {
    use VerificationDetail::*;
    use VerificationOutcome::*;
    let parse = |text, reference| {
        JsonValue::parse_integral_unique(text).map_err(|error| {
            if error.message == "JSON nesting depth exceeded" {
                VerificationReport::new(ResourceLimit, JsonDepthLimit)
            } else if reference {
                VerificationReport::new(
                    InfrastructureError,
                    InvalidIntegralJsonReference {
                        offset: error.offset,
                    },
                )
            } else {
                VerificationReport::new(
                    Failed,
                    InvalidIntegralJson {
                        offset: error.offset,
                    },
                )
            }
        })
    };
    let expected = match parse(expected, true) {
        Ok(expected) => expected,
        Err(report) => return report,
    };
    match parse(candidate, false) {
        Ok(value) if value == expected => VerificationReport::new(Verified, JsonValueMatch),
        Ok(_) => VerificationReport::new(Failed, DifferentOutput),
        Err(report) => report,
    }
}

fn verify_text(
    check: VerificationCheck<'_>,
    candidate: &str,
    finish: Finish,
) -> VerificationReport {
    use VerificationDetail::*;
    use VerificationOutcome::*;
    if finish != Finish::EndOfSequence {
        return VerificationReport::new(Inconclusive, IncompleteCandidate);
    }
    let report = match check {
        VerificationCheck::ExpectedOutput(expected) => {
            if candidate == expected {
                (Verified, ExactMatch)
            } else {
                (Failed, DifferentOutput)
            }
        }
        VerificationCheck::Integer(expected) => match exact_integer(expected, candidate, finish) {
            Verdict::Accepted => (Verified, CorrectInteger),
            Verdict::Incorrect => (Failed, IncorrectInteger),
            Verdict::Malformed => (Failed, MalformedInteger),
            Verdict::Incomplete => (Inconclusive, IncompleteCandidate),
            Verdict::TooLong => (ResourceLimit, InputLimit),
            Verdict::InvalidReference => (InfrastructureError, InvalidReference),
        },
        VerificationCheck::JsonSyntax => match JsonValue::parse(candidate) {
            Ok(_) => (Verified, JsonSyntaxAccepted),
            Err(error) if error.message == "JSON nesting depth exceeded" => {
                (ResourceLimit, JsonDepthLimit)
            }
            Err(error) => (
                Failed,
                InvalidJson {
                    offset: error.offset,
                },
            ),
        },
        VerificationCheck::JsonIntegralValue(expected) => {
            return verify_integral_json(expected, candidate);
        }
        // Only plain-text modes are sent here by the public dispatcher.
        _ => (InfrastructureError, InvalidReference),
    };
    VerificationReport::new(report.0, report.1)
}

/// Verify complete untrusted candidate data using a trusted request and exact
/// capability grant. Plain checks reserve 1 + candidate bytes + trusted reference
/// bytes (8 for an integer), including failed admitted attempts. Pure predicate
/// uses its existing bytecode-length + declared-step reservation, never both.
/// Oversized inputs and unavailable/disabled domains perform no verifier work.
/// Deadline checks are cooperative; every supported operation also has hard
/// length/depth/step limits. No arbitrary code execution is available.
pub fn verify_candidate(
    permissions: &mut TaskPermissions,
    resource: ResourceId,
    check: VerificationCheck<'_>,
    candidate: &str,
    finish: Finish,
    limits: VerificationLimits,
) -> VerificationReport {
    use VerificationDetail::*;
    use VerificationOutcome::*;
    let start = Instant::now();
    if limits.max_bytes == 0
        || limits.max_bytes > MAX_VERIFICATION_BYTES
        || limits.timeout > MAX_VERIFICATION_TIMEOUT
    {
        return VerificationReport::new(InfrastructureError, InvalidLimits);
    }
    if limits.timeout.is_zero() {
        return VerificationReport::new(Timeout, DeadlineExceeded);
    }
    if candidate.len() > limits.max_bytes {
        return VerificationReport::new(ResourceLimit, InputLimit);
    }
    let report = match check {
        VerificationCheck::GeneralTomlSyntax => {
            VerificationReport::new(Inconclusive, UnsupportedGeneralToml)
        }
        VerificationCheck::RustCompile
        | VerificationCheck::RustUnitTests
        | VerificationCheck::PropertyTests => {
            VerificationReport::new(Inconclusive, OsIsolationUnavailable)
        }
        VerificationCheck::AlgorithmCorrectness => {
            VerificationReport::new(Inconclusive, MissingAlgorithmVerifier)
        }
        VerificationCheck::PureIntegerPredicate {
            program,
            trusted_inputs,
            limits,
        } => {
            match verify_integer_candidate(
                permissions,
                resource,
                program,
                trusted_inputs,
                limits,
                candidate,
                finish,
            ) {
                Ok(_) if candidate.len() > MAX_INTEGER_ANSWER_BYTES => {
                    VerificationReport::new(ResourceLimit, InputLimit)
                }
                Ok(_) if finish != Finish::EndOfSequence => {
                    VerificationReport::new(Inconclusive, IncompleteCandidate)
                }
                Ok(true) => VerificationReport::new(Verified, PredicateTrue),
                Ok(false) => VerificationReport::new(Failed, PredicateFalse),
                Err(error) => interpreter_error(error),
            }
        }
        _ => {
            let reference_bytes = match check {
                VerificationCheck::ExpectedOutput(expected)
                | VerificationCheck::JsonIntegralValue(expected) => expected.len(),
                VerificationCheck::Integer(_) => 8,
                _ => 0,
            };
            if reference_bytes > limits.max_bytes {
                return VerificationReport::new(ResourceLimit, ReferenceLimit);
            }
            // Both byte counts are bounded before conversion or addition.
            let units = 1 + candidate.len() as u64 + reference_bytes as u64;
            permissions
                .invoke(
                    Scope {
                        capability: Capability::Verify,
                        resource,
                    },
                    units,
                    || verify_text(check, candidate, finish),
                )
                .unwrap_or_else(permission)
        }
    };
    if matches!(report.detail, Permission(_)) {
        return report;
    }
    if start.elapsed() >= limits.timeout {
        VerificationReport::new(Timeout, DeadlineExceeded)
    } else {
        report
    }
}
