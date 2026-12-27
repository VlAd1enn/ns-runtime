use nc_runtime::{
    permissions::{
        Allowance, Capability, Grant, PermissionError, ResourceId, Scope, TaskPermissions,
    },
    sandbox::{
        MAX_INPUTS, MAX_INSTRUCTIONS, MAX_PROGRAM_BYTES, MAX_STACK, MAX_STEPS, SandboxError as E,
        SandboxLimits as Limits, Value as V, execute, opcode::*, verify_integer_candidate,
    },
};
use nc_sampling::reasoning::{Finish, SearchLimits, best_of_n};

const RESOURCE: ResourceId = ResourceId(47);
const SCOPE: Scope = Scope {
    capability: Capability::Verify,
    resource: RESOURCE,
};
const PREDICATE: &[u8] = &[LOAD_INPUT, 0, LOAD_INPUT, 1, EQ, EMIT, HALT];

fn budget(code: &[u8], limits: Limits, calls: u32) -> TaskPermissions {
    let per = (code.len() + limits.max_steps) as u64;
    TaskPermissions::from_grants(&[Grant {
        scope: SCOPE,
        allowance: Allowance {
            calls,
            units: per * u64::from(calls),
            max_units_per_call: per,
        },
    }])
    .unwrap()
}

fn run(code: &[u8], inputs: &[V], limits: Limits) -> Result<Vec<V>, E> {
    execute(&mut budget(code, limits, 1), RESOURCE, code, inputs, limits).map(|r| r.outputs)
}

fn binary(op: u8, a: i64, b: i64) -> Result<V, E> {
    let code = [LOAD_INPUT, 0, LOAD_INPUT, 1, op, EMIT, HALT];
    run(&code, &[V::Int(a), V::Int(b)], Limits::default()).map(|result| result[0])
}

#[test]
fn permissions_deny_unlisted_resource_and_operation_without_spending() {
    let limits = Limits {
        max_steps: 8,
        ..Limits::default()
    };
    let inputs = [V::Int(7), V::Int(7)];
    let bytes = (PREDICATE.len() + limits.max_steps) as u64;
    let wrong = Scope {
        capability: Capability::Generate,
        resource: RESOURCE,
    };
    let initial = Allowance {
        calls: 1,
        units: bytes,
        max_units_per_call: bytes,
    };
    let mut deny = TaskPermissions::from_grants(&[Grant {
        scope: wrong,
        allowance: initial,
    }])
    .unwrap();
    assert_eq!(
        execute(&mut deny, RESOURCE, PREDICATE, &inputs, limits),
        Err(E::Permission(PermissionError::NotGranted))
    );
    assert_eq!(deny.remaining(wrong), Some(initial));

    let mut policy = budget(PREDICATE, limits, 1);
    let unchanged = policy.remaining(SCOPE);
    assert_eq!(
        execute(&mut policy, ResourceId(48), PREDICATE, &inputs, limits),
        Err(E::Permission(PermissionError::NotGranted))
    );
    assert_eq!(policy.remaining(SCOPE), unchanged);
    let too_large = Limits {
        max_steps: 9,
        ..limits
    };
    assert_eq!(
        execute(&mut policy, RESOURCE, PREDICATE, &inputs, too_large),
        Err(E::Permission(PermissionError::PerCallLimit))
    );
    assert_eq!(policy.remaining(SCOPE), unchanged);
    assert_eq!(
        execute(&mut policy, RESOURCE, PREDICATE, &inputs, limits)
            .unwrap()
            .outputs,
        [V::Bool(true)]
    );
    assert_eq!(policy.remaining(SCOPE).unwrap().units, 0);
    assert_eq!(
        execute(&mut policy, RESOURCE, PREDICATE, &inputs, limits),
        Err(E::Permission(PermissionError::CallLimit))
    );
}

#[test]
fn deterministic_operations_have_no_external_effects() {
    let mut code = vec![PUSH_I64];
    code.extend_from_slice(&6i64.to_le_bytes());
    code.extend_from_slice(&[LOAD_INPUT, 0, MUL, DUP, PUSH_I64]);
    code.extend_from_slice(&30i64.to_le_bytes());
    code.extend_from_slice(&[EQ, NOT, EMIT, EMIT, HALT]);
    let input = [V::Int(5)];
    let original = code.clone();
    let mut policy = budget(&code, Limits::default(), 2);
    let a = execute(&mut policy, RESOURCE, &code, &input, Limits::default()).unwrap();
    let b = execute(&mut policy, RESOURCE, &code, &input, Limits::default()).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.outputs, [V::Bool(false), V::Int(30)]);
    assert_eq!(a.steps, 10);
    assert_eq!(code, original);
    assert_eq!(input, [V::Int(5)]);
    assert_eq!(policy.remaining(SCOPE).unwrap().calls, 0);
    assert_eq!(binary(SUB, 2, 5), Ok(V::Int(-3)));
    assert_eq!(binary(DIV, -7, 2), Ok(V::Int(-3)));
    assert_eq!(binary(REM, -7, 2), Ok(V::Int(-1)));
    assert_eq!(binary(LT, -1, 0), Ok(V::Bool(true)));
    assert_eq!(binary(GE, 1, 1), Ok(V::Bool(true)));
}

#[test]
fn forward_branches_work_but_loops_and_unknown_opcodes_fail_closed() {
    let branch = [
        LOAD_INPUT,
        0,
        JUMP_IF_FALSE,
        9,
        0,
        PUSH_BOOL,
        1,
        EMIT,
        HALT,
        PUSH_BOOL,
        0,
        EMIT,
        HALT,
    ];
    for flag in [true, false] {
        assert_eq!(
            run(&branch, &[V::Bool(flag)], Limits::default()),
            Ok(vec![V::Bool(flag)])
        );
    }
    for (code, offset, target) in [
        (vec![JUMP, 0, 0, HALT], 0, 0),
        (vec![HALT, JUMP, 0, 0, HALT], 1, 0),
        (vec![JUMP, 4, 0, PUSH_BOOL, 1, HALT], 0, 4),
        (vec![JUMP, 99, 0, HALT], 0, 99),
    ] {
        assert_eq!(
            run(&code, &[], Limits::default()),
            Err(E::InvalidJump { offset, target })
        );
    }
    // Even unreachable bytes after an early HALT must be decoded, not ignored.
    assert_eq!(
        run(&[HALT, 0xff, HALT], &[], Limits::default()),
        Err(E::InvalidOpcode {
            offset: 1,
            opcode: 0xff
        })
    );
    assert_eq!(
        run(&[PUSH_I64, 0], &[], Limits::default()),
        Err(E::TruncatedOperand { offset: 0 })
    );
    assert_eq!(
        run(&[PUSH_BOOL, 2, HALT], &[], Limits::default()),
        Err(E::InvalidBoolean { offset: 0 })
    );
    assert_eq!(
        run(&[LOAD_INPUT, 1, HALT], &[], Limits::default()),
        Err(E::InvalidInput {
            offset: 0,
            index: 1
        })
    );
    assert_eq!(run(&[DROP], &[], Limits::default()), Err(E::MissingHalt));
}

#[test]
fn checked_arithmetic_and_types_reject_overflow_zero_and_underflow() {
    for (op, a, b) in [
        (ADD, i64::MAX, 1),
        (SUB, i64::MIN, 1),
        (MUL, i64::MAX, 2),
        (DIV, i64::MIN, -1),
        (REM, i64::MIN, -1),
    ] {
        assert_eq!(binary(op, a, b), Err(E::Overflow { offset: 4 }));
    }
    for op in [DIV, REM] {
        assert_eq!(binary(op, 17, 0), Err(E::DivideByZero { offset: 4 }));
    }
    let code = [LOAD_INPUT, 0, NEG, EMIT, HALT];
    assert_eq!(
        run(&code, &[V::Int(i64::MIN)], Limits::default()),
        Err(E::Overflow { offset: 2 })
    );
    assert_eq!(
        run(&[ADD, HALT], &[], Limits::default()),
        Err(E::StackUnderflow { offset: 0 })
    );
    assert_eq!(
        run(PREDICATE, &[V::Bool(true), V::Int(1)], Limits::default()),
        Err(E::TypeMismatch { offset: 4 })
    );
    assert_eq!(
        run(&[PUSH_BOOL, 1, HALT], &[], Limits::default()),
        Err(E::NonEmptyStack { offset: 2 })
    );
}

#[test]
fn every_resource_ceiling_is_enforced_and_failed_execution_is_charged() {
    let limits = Limits::default();
    let inputs = [V::Int(7), V::Int(7)];
    for invalid in [
        Limits {
            max_program_bytes: MAX_PROGRAM_BYTES + 1,
            ..limits
        },
        Limits {
            max_instructions: MAX_INSTRUCTIONS + 1,
            ..limits
        },
        Limits {
            max_steps: MAX_STEPS + 1,
            ..limits
        },
        Limits {
            max_stack: MAX_STACK + 1,
            ..limits
        },
        Limits {
            max_inputs: MAX_INPUTS + 1,
            ..limits
        },
        Limits {
            max_outputs: 0,
            ..limits
        },
    ] {
        assert_eq!(run(PREDICATE, &inputs, invalid), Err(E::InvalidLimits));
    }
    assert_eq!(
        run(&[HALT; MAX_PROGRAM_BYTES + 1], &[], limits),
        Err(E::ProgramLimit)
    );
    assert_eq!(
        run(&[HALT; MAX_INSTRUCTIONS + 1], &[], limits),
        Err(E::InstructionLimit)
    );
    assert_eq!(
        run(
            PREDICATE,
            &inputs,
            Limits {
                max_inputs: 1,
                ..limits
            }
        ),
        Err(E::InputLimit)
    );
    assert_eq!(
        run(
            PREDICATE,
            &inputs,
            Limits {
                max_stack: 1,
                ..limits
            }
        ),
        Err(E::StackLimit { offset: 2 })
    );
    assert_eq!(
        run(
            PREDICATE,
            &inputs,
            Limits {
                max_steps: 4,
                ..limits
            }
        ),
        Err(E::StepLimit)
    );
    let emit = [PUSH_BOOL, 0, EMIT, PUSH_BOOL, 1, EMIT, HALT];
    let narrow = Limits {
        max_outputs: 1,
        ..limits
    };
    let mut policy = budget(&emit, narrow, 1);
    assert_eq!(
        execute(&mut policy, RESOURCE, &emit, &[], narrow),
        Err(E::OutputLimit { offset: 5 })
    );
    assert_eq!(policy.remaining(SCOPE).unwrap().units, 0);
}

#[test]
fn strict_integer_verification_and_best_of_n_integration() {
    let limits = Limits {
        max_steps: 8,
        ..Limits::default()
    };
    let trusted = [V::Int(7)];
    let mut policy = budget(PREDICATE, limits, 7);
    for (candidate, finish) in [
        ("7+0", Finish::EndOfSequence),
        ("7.0", Finish::EndOfSequence),
        ("9223372036854775808", Finish::EndOfSequence),
        ("7", Finish::TokenLimit),
    ] {
        assert!(
            !verify_integer_candidate(
                &mut policy,
                RESOURCE,
                PREDICATE,
                &trusted,
                limits,
                candidate,
                finish
            )
            .unwrap()
        );
    }
    let candidates: [&[u8]; 3] = [b"8", b"7", b"07"];
    let result = best_of_n::<E>(
        SearchLimits {
            candidates: 3,
            tokens_per_candidate: 2,
        },
        39,
        |index, prefix, _| Ok(candidates[index].get(prefix.len()).map(|b| u32::from(*b))),
        |index, tokens, finish| {
            let text: String = tokens.iter().map(|&t| char::from_u32(t).unwrap()).collect();
            let verified = verify_integer_candidate(
                &mut policy,
                RESOURCE,
                PREDICATE,
                &trusted,
                limits,
                &text,
                finish,
            )?;
            Ok(verified.then_some(index as f64))
        },
    )
    .unwrap();
    assert_eq!(result.candidate, 1);
    assert_eq!(result.tokens, [u32::from(b'7')]);
    assert_eq!(result.finish, Finish::EndOfSequence);
    assert_eq!(policy.remaining(SCOPE).unwrap().calls, 0);

    let invalid = [LOAD_INPUT, 0, EMIT, HALT];
    assert_eq!(
        verify_integer_candidate(
            &mut budget(&invalid, limits, 1),
            RESOURCE,
            &invalid,
            &[],
            limits,
            "7",
            Finish::EndOfSequence
        ),
        Err(E::InvalidVerificationOutput)
    );
}
