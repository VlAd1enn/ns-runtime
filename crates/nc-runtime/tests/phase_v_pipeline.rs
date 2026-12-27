//! Cross-crate host contracts, exercised without model loading or external services.
use nc_runtime::{
    CancellationToken,
    agent::{StepOutput, TaskError, TaskLimits, TaskStep, run_task_with},
    permissions::{
        Allowance, Capability, Grant, PermissionError, ResourceId, Scope, TaskPermissions,
    },
    retrieval::LocalMemory,
};
use nc_sampling::{
    reasoning::{SearchLimits, best_of_n},
    verification::exact_tokens,
};
use nc_tokenizer::context::ContextBudget;

#[test]
fn scoped_retrieval_and_verified_search_fit_bounded_two_step_task() {
    let scope = Scope {
        capability: Capability::ReadMemory,
        resource: ResourceId(7),
    };
    let grant = Grant {
        scope,
        allowance: Allowance {
            calls: 1,
            units: 1,
            max_units_per_call: 1,
        },
    };
    let mut permissions = TaskPermissions::from_grants(&[grant]).unwrap();
    let mut memory = LocalMemory::default();
    memory.insert(42, "blue star").unwrap();
    memory.insert(99, "red star").unwrap();
    let mut bytes = Vec::new();
    memory.write_to(&mut bytes).unwrap();
    let snapshot = LocalMemory::read_from(bytes.as_slice()).unwrap();
    let steps = [
        TaskStep {
            instruction: "blue star",
            include_previous: false,
            max_tokens: 1,
        },
        TaskStep {
            instruction: "verify",
            include_previous: true,
            max_tokens: 2,
        },
    ];
    let result = run_task_with(
        &steps,
        TaskLimits {
            max_steps: 2,
            max_total_tokens: 3,
            max_text_bytes: 32,
        },
        &CancellationToken::new(),
        |i, prompt, max, _| {
            if i == 0 {
                let hits = permissions
                    .invoke(scope, 1, || snapshot.search(prompt, 1))
                    .unwrap()
                    .unwrap();
                assert_eq!(hits.len(), 1);
                return Ok(StepOutput {
                    text: hits[0].id.to_string(),
                    tokens: 1,
                });
            }
            assert_eq!(prompt, "verify\n\n42");
            let reference: u32 = prompt.rsplit('\n').next().unwrap().parse().unwrap();
            let fit = ContextBudget::new(4, max)
                .unwrap()
                .fit(&[1], &[&[0, 0, 0]], &[reference])
                .unwrap();
            assert_eq!(fit.tokens, [1, 42]);
            let chosen = best_of_n(
                SearchLimits {
                    candidates: 3,
                    tokens_per_candidate: max,
                },
                1337,
                |branch, prefix, _| {
                    Ok::<_, ()>(prefix.is_empty().then_some(if branch == 0 {
                        0
                    } else {
                        reference
                    }))
                },
                |_, candidate, finish| {
                    Ok(exact_tokens(&fit.tokens[1..], candidate, finish).selection_score())
                },
            )
            .unwrap();
            assert_eq!((chosen.candidate, chosen.proposal_calls), (1, 6));
            Ok(StepOutput {
                text: chosen.tokens[0].to_string(),
                tokens: chosen.tokens.len(),
            })
        },
    )
    .unwrap();
    assert_eq!(
        (
            result.text.as_str(),
            result.steps_completed,
            result.generated_tokens
        ),
        ("42", 2, 2)
    );
    assert_eq!(
        permissions.invoke(scope, 1, || panic!("unexpected second read")),
        Err::<(), _>(PermissionError::CallLimit)
    );
}

#[test]
fn cancelled_batch_never_spends_fresh_verification_grants() {
    let scope = Scope {
        capability: Capability::Verify,
        resource: ResourceId(1),
    };
    let grant = Grant {
        scope,
        allowance: Allowance {
            calls: 128,
            units: 128,
            max_units_per_call: 1,
        },
    };
    let mut perms = TaskPermissions::from_grants(&[grant]).unwrap();
    let cancel = CancellationToken::new();
    let steps = [TaskStep {
        instruction: "verify",
        include_previous: false,
        max_tokens: 1,
    }; 128];
    let result = run_task_with(
        &steps,
        TaskLimits {
            max_steps: 128,
            max_total_tokens: 128,
            max_text_bytes: 10,
        },
        &cancel,
        |idx, _, _, token| {
            perms.invoke(scope, 1, || ()).unwrap();
            if idx == 7 {
                token.cancel();
            }
            Ok(StepOutput {
                text: String::new(),
                tokens: 0,
            })
        },
    );
    assert!(matches!(result, Err(TaskError::Cancelled { step: 7 })));
    assert_eq!(perms.remaining(scope).unwrap().calls, 120);
    assert_eq!(perms.remaining(scope).unwrap().units, 120);
}
