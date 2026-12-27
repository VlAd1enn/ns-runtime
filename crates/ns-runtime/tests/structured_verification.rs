//! Independent verification API checks, including explicit non-execution cases.
use std::time::Duration;

use ns_runtime::{
    permissions::{
        Allowance, Capability, Grant, PermissionError, ResourceId, Scope, TaskPermissions,
    },
    sandbox::{SandboxError, SandboxLimits, Value, opcode::*},
    verification::{
        MAX_VERIFICATION_BYTES, VerificationCheck as Check, VerificationDetail as Detail,
        VerificationLimits as Limits, VerificationOutcome as Outcome, VerificationReport,
        verify_candidate,
    },
};
use ns_sampling::reasoning::Finish;

const RESOURCE: ResourceId = ResourceId(7);
const SCOPE: Scope = Scope {
    capability: Capability::Verify,
    resource: RESOURCE,
};

fn policy(calls: u32, units: u64, per: u64) -> TaskPermissions {
    TaskPermissions::from_grants(&[Grant {
        scope: SCOPE,
        allowance: Allowance {
            calls,
            units,
            max_units_per_call: per,
        },
    }])
    .unwrap()
}

fn run(
    p: &mut TaskPermissions,
    check: Check<'_>,
    candidate: &str,
    finish: Finish,
    limits: Limits,
) -> VerificationReport {
    verify_candidate(p, RESOURCE, check, candidate, finish, limits)
}

fn assert_report(report: VerificationReport, outcome: Outcome, detail: Detail) {
    assert_eq!((report.outcome, report.detail), (outcome, detail));
    assert_eq!(
        report.selection_score(),
        (outcome == Outcome::Verified).then_some(1.0)
    );
}

#[test]
fn exact_output_is_byte_exact_and_never_accepts_truncation() {
    let mut p = policy(3, 21, 7);
    let check = Check::ExpectedOutput("abc");
    assert_report(
        run(
            &mut p,
            check,
            "abc",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Verified,
        Detail::ExactMatch,
    );
    assert_report(
        run(&mut p, check, "abc", Finish::TokenLimit, Limits::default()),
        Outcome::Inconclusive,
        Detail::IncompleteCandidate,
    );
    assert_report(
        run(
            &mut p,
            check,
            "ab ",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Failed,
        Detail::DifferentOutput,
    );
    assert_eq!(p.remaining(SCOPE).unwrap().calls, 0);
    assert_eq!(p.remaining(SCOPE).unwrap().units, 0);
}

#[test]
fn permission_scope_and_byte_budgets_are_admitted_once() {
    let mut p = policy(1, 5, 5);
    let before = p.remaining(SCOPE);
    let check = Check::ExpectedOutput("ab");
    assert_report(
        verify_candidate(
            &mut p,
            ResourceId(8),
            check,
            "ab",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Inconclusive,
        Detail::Permission(PermissionError::NotGranted),
    );
    assert_report(
        run(
            &mut p,
            check,
            "abc",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::ResourceLimit,
        Detail::Permission(PermissionError::PerCallLimit),
    );
    assert_eq!(p.remaining(SCOPE), before);
    assert_report(
        run(
            &mut p,
            check,
            "ac",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Failed,
        Detail::DifferentOutput,
    );
    assert_report(
        run(
            &mut p,
            check,
            "ab",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::ResourceLimit,
        Detail::Permission(PermissionError::CallLimit),
    );
}

#[test]
fn json_syntax_uses_native_parser_without_semantic_claims() {
    let mut p = policy(5, 4096, 4096);
    let check = Check::JsonSyntax;
    for valid in [
        r#"{"a":[1,true,null],"b":"\uD83E\uDD80"}"#,
        "7",
        r#"{"a":1,"a":2}"#,
    ] {
        assert_report(
            run(
                &mut p,
                check,
                valid,
                Finish::EndOfSequence,
                Limits::default(),
            ),
            Outcome::Verified,
            Detail::JsonSyntaxAccepted,
        );
    }
    let report = run(
        &mut p,
        check,
        "[1,]",
        Finish::EndOfSequence,
        Limits::default(),
    );
    assert_eq!(report.outcome, Outcome::Failed);
    assert!(matches!(report.detail, Detail::InvalidJson { .. }));
    let deep = "[".repeat(129) + &"]".repeat(129);
    assert_report(
        run(
            &mut p,
            check,
            &deep,
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::ResourceLimit,
        Detail::JsonDepthLimit,
    );
}

#[test]
fn byte_admission_and_expired_deadline_never_run_a_verifier() {
    let mut p = policy(1, 100, 100);
    let before = p.remaining(SCOPE);
    let limited = Limits {
        max_bytes: 2,
        ..Limits::default()
    };
    assert_report(
        run(
            &mut p,
            Check::JsonSyntax,
            "123",
            Finish::EndOfSequence,
            limited,
        ),
        Outcome::ResourceLimit,
        Detail::InputLimit,
    );
    assert_report(
        run(
            &mut p,
            Check::ExpectedOutput("abc"),
            "ab",
            Finish::EndOfSequence,
            limited,
        ),
        Outcome::ResourceLimit,
        Detail::ReferenceLimit,
    );
    assert_report(
        run(
            &mut p,
            Check::JsonSyntax,
            "1",
            Finish::EndOfSequence,
            Limits {
                timeout: Duration::ZERO,
                ..Limits::default()
            },
        ),
        Outcome::Timeout,
        Detail::DeadlineExceeded,
    );
    assert_report(
        run(
            &mut p,
            Check::JsonSyntax,
            "1",
            Finish::EndOfSequence,
            Limits {
                max_bytes: MAX_VERIFICATION_BYTES + 1,
                ..Limits::default()
            },
        ),
        Outcome::InfrastructureError,
        Detail::InvalidLimits,
    );
    assert_eq!(p.remaining(SCOPE), before);
}

#[test]
fn semantic_integer_json_compares_decoded_values_without_float_rounding() {
    let pairs = [
        // Object order and escaping are immaterial; array order and JSON types are not.
        (
            r#"{"a":[true,null,"x:y"],"b":-0}"#,
            r#" { "b":0,"\u0061":[true,null,"x\u003ay"] } "#,
            true,
        ),
        (r#"[1,2]"#, "[2,1]", false),
        (r#""7""#, "7", false),
        (r#"{"a":1}"#, r#"{"a":1,"b":0}"#, false),
        ("9007199254740992", "9007199254740993", false),
        ("-9223372036854775808", "-9223372036854775808", true),
        ("9223372036854775807", "9223372036854775807", true),
    ];
    for (reference, answer, same) in pairs {
        let cost = (1 + reference.len() + answer.len()) as u64;
        let mut p = policy(1, cost, cost);
        assert_report(
            run(
                &mut p,
                Check::JsonIntegralValue(reference),
                answer,
                Finish::EndOfSequence,
                Limits::default(),
            ),
            if same {
                Outcome::Verified
            } else {
                Outcome::Failed
            },
            if same {
                Detail::JsonValueMatch
            } else {
                Detail::DifferentOutput
            },
        );
        assert_eq!(p.remaining(SCOPE).unwrap().units, 0);
    }
}

#[test]
fn unsupported_or_malformed_integral_json_never_becomes_a_match() {
    for bad in [
        r#"{"a":1,"\u0061":1}"#,
        r#"[{"x":0,"x":1}]"#,
        "1.0",
        "1e0",
        "9223372036854775808",
        "1e9999",
        "[1,]",
    ] {
        for (reference, answer, expected) in [
            ("1", bad, Outcome::Failed),
            (bad, "1", Outcome::InfrastructureError),
            (bad, bad, Outcome::InfrastructureError),
        ] {
            let mut p = policy(1, 512, 512);
            let report = run(
                &mut p,
                Check::JsonIntegralValue(reference),
                answer,
                Finish::EndOfSequence,
                Limits::default(),
            );
            assert_eq!(report.outcome, expected, "{reference:?} vs {answer:?}");
            assert_eq!(report.selection_score(), None);
        }
    }
}

#[test]
fn integral_json_honors_depth_byte_scope_and_completion_limits() {
    let mut p = policy(4, 4096, 4096);
    let deep = "[".repeat(129) + &"]".repeat(129);
    for (reference, answer) in [(deep.as_str(), "1"), ("1", deep.as_str())] {
        assert_report(
            run(
                &mut p,
                Check::JsonIntegralValue(reference),
                answer,
                Finish::EndOfSequence,
                Limits::default(),
            ),
            Outcome::ResourceLimit,
            Detail::JsonDepthLimit,
        );
    }
    assert_report(
        run(
            &mut p,
            Check::JsonIntegralValue("1"),
            "1",
            Finish::TokenLimit,
            Limits::default(),
        ),
        Outcome::Inconclusive,
        Detail::IncompleteCandidate,
    );
    let before = p.remaining(SCOPE);
    assert_report(
        run(
            &mut p,
            Check::JsonIntegralValue("[1]"),
            "1",
            Finish::EndOfSequence,
            Limits {
                max_bytes: 2,
                ..Limits::default()
            },
        ),
        Outcome::ResourceLimit,
        Detail::ReferenceLimit,
    );
    assert_eq!(p.remaining(SCOPE), before);
    assert_report(
        run(
            &mut TaskPermissions::default(),
            Check::JsonIntegralValue("1"),
            "1",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Inconclusive,
        Detail::Permission(PermissionError::NotGranted),
    );
}

#[test]
fn trusted_pure_predicate_reuses_existing_reservation_and_typed_failure() {
    let code = [LOAD_INPUT, 0, LOAD_INPUT, 1, EQ, EMIT, HALT];
    let predicate_limits = SandboxLimits {
        max_steps: 8,
        ..SandboxLimits::default()
    };
    let check = Check::PureIntegerPredicate {
        program: &code,
        trusted_inputs: &[Value::Int(7)],
        limits: predicate_limits,
    };
    let per = (code.len() + predicate_limits.max_steps) as u64;
    let mut p = policy(2, 2 * per, per);
    assert_report(
        run(&mut p, check, "7", Finish::EndOfSequence, Limits::default()),
        Outcome::Verified,
        Detail::PredicateTrue,
    );
    assert_report(
        run(&mut p, check, "8", Finish::EndOfSequence, Limits::default()),
        Outcome::Failed,
        Detail::PredicateFalse,
    );
    assert_eq!(p.remaining(SCOPE).unwrap().units, 0);

    let invalid = Check::PureIntegerPredicate {
        program: &[0xff, HALT],
        trusted_inputs: &[],
        limits: predicate_limits,
    };
    let mut p = policy(1, 10, 10);
    let report = run(
        &mut p,
        invalid,
        "7",
        Finish::EndOfSequence,
        Limits::default(),
    );
    assert_eq!(report.outcome, Outcome::InfrastructureError);
    assert!(matches!(
        report.detail,
        Detail::Interpreter(SandboxError::InvalidOpcode { .. })
    ));

    let limited = Check::PureIntegerPredicate {
        program: &code,
        trusted_inputs: &[Value::Int(7)],
        limits: SandboxLimits {
            max_steps: 1,
            ..predicate_limits
        },
    };
    let mut p = policy(1, 8, 8);
    assert_report(
        run(
            &mut p,
            limited,
            "7",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::ResourceLimit,
        Detail::Interpreter(SandboxError::StepLimit),
    );
}

#[test]
fn unsupported_domains_are_explicit_and_never_execute_model_text() {
    let mut p = TaskPermissions::default();
    for check in [
        Check::RustCompile,
        Check::RustUnitTests,
        Check::PropertyTests,
    ] {
        assert_report(
            run(
                &mut p,
                check,
                "fn main() {}",
                Finish::EndOfSequence,
                Limits::default(),
            ),
            Outcome::Inconclusive,
            Detail::OsIsolationUnavailable,
        );
    }
    assert_report(
        run(
            &mut p,
            Check::GeneralTomlSyntax,
            "x = 1",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Inconclusive,
        Detail::UnsupportedGeneralToml,
    );
    assert_report(
        run(
            &mut p,
            Check::AlgorithmCorrectness,
            "42",
            Finish::EndOfSequence,
            Limits::default(),
        ),
        Outcome::Inconclusive,
        Detail::MissingAlgorithmVerifier,
    );
}

#[test]
fn complete_integer_verification_rejects_prose_overflow_and_incorrect_values() {
    let mut p = policy(4, 512, 512);
    for (answer, outcome, detail) in [
        ("+007", Outcome::Verified, Detail::CorrectInteger),
        ("8", Outcome::Failed, Detail::IncorrectInteger),
        ("7+0", Outcome::Failed, Detail::MalformedInteger),
        (
            "9223372036854775808",
            Outcome::Failed,
            Detail::MalformedInteger,
        ),
    ] {
        assert_report(
            run(
                &mut p,
                Check::Integer(7),
                answer,
                Finish::EndOfSequence,
                Limits::default(),
            ),
            outcome,
            detail,
        );
    }
}
