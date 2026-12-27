use nc_runtime::{
    CancellationToken,
    agent::{StepOutput, TaskError, TaskLimits, TaskStep, run_task_with},
};

fn step(instruction: &str, include_previous: bool, max_tokens: usize) -> TaskStep<'_> {
    TaskStep {
        instruction,
        include_previous,
        max_tokens,
    }
}

#[test]
fn threads_previous_result_and_counts_actual_tokens() {
    let steps = [step("plan", false, 4), step("review", true, 3)];
    let mut prompts = Vec::new();
    let out = run_task_with(
        &steps,
        TaskLimits::default(),
        &CancellationToken::new(),
        |i, p, b, _| {
            prompts.push((p.to_owned(), b));
            Ok(StepOutput {
                text: ["idea", "done"][i].to_owned(),
                tokens: i + 1,
            })
        },
    )
    .unwrap();
    assert_eq!(
        prompts,
        [("plan".to_string(), 4), ("review\n\nidea".to_string(), 3)]
    );
    assert_eq!(
        (out.text.as_str(), out.steps_completed, out.generated_tokens),
        ("done", 2, 3)
    );
}

#[test]
fn rejects_impossible_plan_before_first_callback() {
    let plan = [step("a", false, 1), step("b", false, usize::MAX)];
    let limits = TaskLimits {
        max_total_tokens: usize::MAX,
        ..TaskLimits::default()
    };
    let result = run_task_with(&plan, limits, &CancellationToken::new(), |_, _, _, _| {
        panic!("called")
    });
    assert!(matches!(result, Err(TaskError::TokenBudget { step: 1 })));
    let result = run_task_with(
        &[step("first", true, 1)],
        limits,
        &CancellationToken::new(),
        |_, _, _, _| panic!("called"),
    );
    assert!(matches!(result, Err(TaskError::MissingPrevious)));
}

#[test]
fn checks_combined_utf8_prompt_and_backend_output() {
    let limits = TaskLimits {
        max_text_bytes: 4,
        ..TaskLimits::default()
    };
    let result = run_task_with(
        &[step("a", false, 1), step("b", true, 1)],
        limits,
        &CancellationToken::new(),
        |i, _, _, _| {
            assert_eq!(i, 0);
            Ok(StepOutput {
                text: "é".into(),
                tokens: 1,
            })
        },
    );
    assert!(matches!(result, Err(TaskError::TextLimit { step: 1 })));
    let result = run_task_with(
        &[step("a", false, 1)],
        limits,
        &CancellationToken::new(),
        |_, _, _, _| {
            Ok(StepOutput {
                text: "large".into(),
                tokens: 1,
            })
        },
    );
    assert!(matches!(result, Err(TaskError::TextLimit { step: 0 })));
}

#[test]
fn cancellation_and_backend_overrun_stop_before_next_step() {
    let p = [step("a", false, 2), step("b", false, 2)];
    let token = CancellationToken::new();
    let result = run_task_with(&p, TaskLimits::default(), &token, |i, _, _, t| {
        assert_eq!(i, 0);
        t.cancel();
        Ok(StepOutput {
            text: "".into(),
            tokens: 0,
        })
    });
    assert!(matches!(result, Err(TaskError::Cancelled { step: 0 })));
    assert!(matches!(
        run_task_with(&p, TaskLimits::default(), &token, |_, _, _, _| panic!(
            "called"
        )),
        Err(TaskError::Cancelled { step: 0 })
    ));
    let result = run_task_with(
        &p,
        TaskLimits::default(),
        &CancellationToken::new(),
        |i, _, _, _| {
            assert_eq!(i, 0);
            Ok(StepOutput {
                text: "".into(),
                tokens: 3,
            })
        },
    );
    assert!(matches!(result, Err(TaskError::TokenBudget { step: 0 })));
}

#[test]
fn rejects_empty_and_overlong_plans_without_dispatch() {
    let token = CancellationToken::new();
    assert!(matches!(
        run_task_with(&[], TaskLimits::default(), &token, |_, _, _, _| panic!(
            "called"
        )),
        Err(TaskError::EmptyPlan)
    ));
    let plan = [step("x", false, 1); 17];
    assert!(matches!(
        run_task_with(&plan, TaskLimits::default(), &token, |_, _, _, _| panic!(
            "called"
        )),
        Err(TaskError::StepLimit)
    ));
    let limits = TaskLimits {
        max_total_tokens: usize::MAX,
        ..TaskLimits::default()
    };
    assert!(matches!(
        run_task_with(
            &[step("x", false, 65_537)],
            limits,
            &token,
            |_, _, _, _| panic!("called")
        ),
        Err(TaskError::TokenBudget { step: 0 })
    ));
}
