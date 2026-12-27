//! Real inference integration for the capability-guarded workflow.
use nc_core::{ModelArchitecture, ModelConfig, RuntimeConfig};
use nc_runtime::{
    CancellationToken, Model, Session,
    agent::TaskLimits,
    permissions::{
        Allowance, Capability, Grant, PermissionError, ResourceId, Scope, TaskPermissions,
    },
    retrieval::LocalMemory,
    workflow::{
        MemoryContext, Verification, WorkflowConfig, WorkflowError, WorkflowStep, run_workflow,
    },
};
use std::{fs::File, io::Write, path::PathBuf};
const R5M1_HEADER_BYTES: usize = 44;

fn write_workflow_fixture(tag: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "nc_workflow_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let weights_path = dir.join("tiny_model.bin");
    let tok_path = dir.join("tokenizer.bin");

    let cfg = ModelConfig {
        architecture: ModelArchitecture::RustAi,
        vocab_size: 280,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 128,
        rope_theta: 50000.0,
        rms_norm_eps: 1e-6,
        tie_embeddings: true,
        ..ModelConfig::default()
    };

    // Write valid R5M1 v1 file
    {
        let mut f = File::create(&weights_path).unwrap();
        let mut hdr = Vec::with_capacity(R5M1_HEADER_BYTES);
        hdr.extend_from_slice(b"R5M1");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(cfg.vocab_size as u32).to_le_bytes());
        hdr.extend_from_slice(&(cfg.d_model as u32).to_le_bytes());
        hdr.extend_from_slice(&(cfg.n_layers as u32).to_le_bytes());
        hdr.extend_from_slice(&(cfg.n_heads as u32).to_le_bytes());
        hdr.extend_from_slice(&(cfg.n_kv_heads as u32).to_le_bytes());
        hdr.extend_from_slice(&(cfg.d_ff as u32).to_le_bytes());
        hdr.extend_from_slice(&(cfg.max_seq_len as u32).to_le_bytes());
        hdr.extend_from_slice(&cfg.rope_theta.to_le_bytes());
        hdr.extend_from_slice(&cfg.rms_norm_eps.to_le_bytes());
        f.write_all(&hdr).unwrap();

        let total_params = cfg.param_count().unwrap();
        // A tiny deliberately constructed transition graph in the real model.
        // Zero transformer blocks preserve token embeddings. With tied output
        // weights and unit final RMS normalization, ordinary input [1,0] scores
        // answer "7" [2,2] highest; that answer then scores EOS [1,5] highest.
        // No model training or hidden answer injected into the workflow.
        let mut values = vec![0.0_f32; total_params];
        let width = cfg.d_model;
        let eos = 2usize;
        let seven = 10 + usize::from(b'7');
        for id in 0..cfg.vocab_size {
            let row = &mut values[id * width..(id + 1) * width];
            match id {
                id if id == eos => row[..2].copy_from_slice(&[1.0, 5.0]),
                id if id == seven => row[..2].copy_from_slice(&[2.0, 2.0]),
                _ => row[..2].copy_from_slice(&[1.0, 0.0]),
            }
        }
        values[total_params - width..].fill(1.0);
        for value in values {
            f.write_all(&value.to_le_bytes()).unwrap();
        }
    }

    // Write valid R5TK v1 byte-level tokenizer matching vocab_size = 280
    {
        let mut f = File::create(&tok_path).unwrap();
        f.write_all(b"R5TK").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&280u32.to_le_bytes()).unwrap();
        f.write_all(&10u32.to_le_bytes()).unwrap();
        f.write_all(&0u32.to_le_bytes()).unwrap(); // 0 merges
        // byte_to_id[0..256] -> ids 10..266
        for b in 0u32..256 {
            f.write_all(&(10 + b).to_le_bytes()).unwrap();
        }
        let specials = [
            "<|pad|>",
            "<|bos|>",
            "<|eos|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "<|fim_prefix|>",
            "<|fim_suffix|>",
            "<|fim_middle|>",
        ];
        for sp in specials {
            f.write_all(&[1u8]).unwrap();
            f.write_all(&(sp.len() as u16).to_le_bytes()).unwrap();
            f.write_all(sp.as_bytes()).unwrap();
        }
        for b in 0u8..=255 {
            f.write_all(&[0u8]).unwrap();
            f.write_all(&1u16.to_le_bytes()).unwrap();
            f.write_all(&[b]).unwrap();
        }
        for _ in 266..280 {
            f.write_all(&[0u8]).unwrap();
            f.write_all(&0u16.to_le_bytes()).unwrap();
        }
    }

    (weights_path, tok_path)
}

fn load(tag: &str, window: usize) -> Model {
    let (path, _) = write_workflow_fixture(tag);
    Model::load(
        path,
        RuntimeConfig {
            max_context_override: Some(window),
            ..RuntimeConfig::default()
        },
    )
    .unwrap()
}

fn grant(capability: Capability, resource: u32, calls: u32, units: u64, max: u64) -> Grant {
    Grant {
        scope: Scope {
            capability,
            resource: ResourceId(resource),
        },
        allowance: Allowance {
            calls,
            units,
            max_units_per_call: max,
        },
    }
}

fn one_step<'a>(instruction: &'a str, expected: i64, candidates: usize) -> WorkflowStep<'a> {
    WorkflowStep {
        instruction,
        include_previous: false,
        max_tokens: 3,
        candidates,
        verification: Some(Verification::Integer(expected)),
    }
}

#[test]
fn actual_best_of_n_uses_context_memory_and_independent_grants() {
    let model = load("verified", 128);
    let mut session = Session::new(&model).unwrap();
    let mut memory = LocalMemory::default();
    memory.insert(42, "compute fact").unwrap();
    memory.insert(11, "unrelated").unwrap();
    let mut serialized = Vec::new();
    memory.write_to(&mut serialized).unwrap();
    let memory = LocalMemory::read_from(serialized.as_slice()).unwrap();
    let grants = [
        grant(Capability::Generate, 0, 3, 9, 3),
        grant(Capability::Verify, 0, 3, 3, 1),
        grant(Capability::ReadMemory, 1, 1, 2, 2),
    ];
    let mut policy = TaskPermissions::from_grants(&grants).unwrap();
    let result = run_workflow(
        &mut session,
        &[one_step("compute", 7, 3)],
        WorkflowConfig::default(),
        Some(MemoryContext {
            memory: &memory,
            resource: ResourceId(1),
            max_hits: 2,
        }),
        &mut policy,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(result.text, "7");
    assert_eq!(result.steps_completed, 1);
    assert_eq!(result.generated_tokens, 3);
    assert_eq!(result.selected_tokens, 1);
    assert_eq!(result.candidates_generated, 3);
    assert_eq!(result.verified_steps, 1);
    assert_eq!(result.retrieved_ids, [42]);
    for g in grants {
        let remain = policy.remaining(g.scope).unwrap();
        assert_eq!((remain.calls, remain.units), (0, 0));
    }
}

#[test]
fn rejects_false_reference_and_missing_verification_grant() {
    let model = load("reject", 64);
    let mut session = Session::new(&model).unwrap();
    let generate = grant(Capability::Generate, 0, 2, 6, 3);
    let verify = grant(Capability::Verify, 0, 2, 2, 1);
    let mut policy = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    let rejected = run_workflow(
        &mut session,
        &[one_step("compute", 8, 2)],
        WorkflowConfig::default(),
        None,
        &mut policy,
        &CancellationToken::new(),
    );
    assert!(matches!(
        rejected,
        Err(WorkflowError::NoVerifiedCandidate { step: 0 })
    ));
    let mut denied = TaskPermissions::from_grants(&[generate]).unwrap();
    let rejected = run_workflow(
        &mut session,
        &[one_step("compute", 7, 2)],
        WorkflowConfig::default(),
        None,
        &mut denied,
        &CancellationToken::new(),
    );
    assert!(matches!(
        rejected,
        Err(WorkflowError::Permission {
            step: 0,
            source: PermissionError::NotGranted
        })
    ));
    assert_eq!(denied.remaining(generate.scope).unwrap().calls, 1);
}

#[test]
fn invalid_budget_context_and_cancel_are_checked_before_dispatch() {
    let model = load("bounds", 16);
    let mut session = Session::new(&model).unwrap();
    let grant = grant(Capability::Generate, 0, 2, 6, 3);
    let mut policy = TaskPermissions::from_grants(&[grant]).unwrap();
    let config = WorkflowConfig {
        limits: TaskLimits {
            max_total_tokens: 5,
            ..TaskLimits::default()
        },
        ..WorkflowConfig::default()
    };
    assert!(matches!(
        run_workflow(
            &mut session,
            &[one_step("compute", 7, 2)],
            config,
            None,
            &mut policy,
            &CancellationToken::new()
        ),
        Err(WorkflowError::InvalidPlan(_))
    ));
    assert!(matches!(
        run_workflow(
            &mut session,
            &[one_step("this prompt does not fit", 7, 1)],
            WorkflowConfig::default(),
            None,
            &mut policy,
            &CancellationToken::new()
        ),
        Err(WorkflowError::Context { step: 0, .. })
    ));
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(matches!(
        run_workflow(
            &mut session,
            &[one_step("compute", 7, 1)],
            WorkflowConfig::default(),
            None,
            &mut policy,
            &cancel
        ),
        Err(WorkflowError::Cancelled { step: 0 })
    ));
    assert_eq!(policy.remaining(grant.scope).unwrap(), grant.allowance);
}

#[test]
fn optional_memory_dropped_whole_when_oversized_and_deny_is_real() {
    let model = load("memory", 24);
    let mut session = Session::new(&model).unwrap();
    let mut memory = LocalMemory::default();
    memory.insert(1, &"compute ".repeat(20)).unwrap();
    let mem = Some(MemoryContext {
        memory: &memory,
        resource: ResourceId(1),
        max_hits: 1,
    });
    let generate = grant(Capability::Generate, 0, 1, 3, 3);
    let verify = grant(Capability::Verify, 0, 1, 1, 1);
    let read = grant(Capability::ReadMemory, 1, 1, 1, 1);
    let mut denied = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    assert!(matches!(
        run_workflow(
            &mut session,
            &[one_step("compute", 7, 1)],
            WorkflowConfig::default(),
            mem,
            &mut denied,
            &CancellationToken::new()
        ),
        Err(WorkflowError::Permission {
            step: 0,
            source: PermissionError::NotGranted
        })
    ));
    assert_eq!(
        denied.remaining(generate.scope).unwrap(),
        generate.allowance
    );
    let mut policy = TaskPermissions::from_grants(&[generate, verify, read]).unwrap();
    let result = run_workflow(
        &mut session,
        &[one_step("compute", 7, 1)],
        WorkflowConfig::default(),
        mem,
        &mut policy,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(result.text, "7");
    assert!(result.retrieved_ids.is_empty());
    assert_eq!(policy.remaining(read.scope).unwrap().calls, 0);
}

#[test]
fn actual_workflow_uses_resource_scoped_pure_sandbox_verifier() {
    use nc_runtime::{
        sandbox::{SandboxLimits, Value, opcode::*},
        workflow::{SandboxVerification, run_workflow_with_sandbox},
    };
    let model = load("sandbox", 64);
    let mut session = Session::new(&model).unwrap();
    // Generated integer x must satisfy x * 2 == 14; the bytecode and constants
    // are selected by the host, not synthesized or executed from model text.
    let code = [
        LOAD_INPUT, 0, LOAD_INPUT, 1, MUL, LOAD_INPUT, 2, EQ, EMIT, HALT,
    ];
    let limits = SandboxLimits {
        max_steps: 8,
        ..SandboxLimits::default()
    };
    let trusted = [Value::Int(2), Value::Int(14)];
    let spec = SandboxVerification {
        resource: ResourceId(69),
        program: &code,
        trusted_inputs: &trusted,
        limits,
    };
    let step = WorkflowStep {
        verification: None,
        ..one_step("compute", 7, 2)
    };
    let cost = (code.len() + limits.max_steps) as u64;
    let generate = grant(Capability::Generate, 0, 2, 6, 3);
    let verify = grant(Capability::Verify, 69, 2, 2 * cost, cost);
    let mut policy = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    let result = run_workflow_with_sandbox(
        &mut session,
        &[step],
        WorkflowConfig::default(),
        None,
        &[Some(spec)],
        &mut policy,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(result.text, "7");
    assert_eq!(result.verified_steps, 1);
    assert_eq!(result.candidates_generated, 2);
    for g in [generate, verify] {
        let remain = policy.remaining(g.scope).unwrap();
        assert_eq!((remain.calls, remain.units), (0, 0));
    }

    let wrong = grant(Capability::Verify, 0, 2, 2 * cost, cost);
    let mut denied = TaskPermissions::from_grants(&[generate, wrong]).unwrap();
    assert!(matches!(
        run_workflow_with_sandbox(
            &mut session,
            &[step],
            WorkflowConfig::default(),
            None,
            &[Some(spec)],
            &mut denied,
            &CancellationToken::new(),
        ),
        Err(WorkflowError::Permission {
            step: 0,
            source: PermissionError::NotGranted
        })
    ));
    assert_eq!(denied.remaining(wrong.scope), Some(wrong.allowance));

    let mut conflict = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    assert!(matches!(
        run_workflow_with_sandbox(
            &mut session,
            &[one_step("compute", 7, 2)],
            WorkflowConfig::default(),
            None,
            &[Some(spec)],
            &mut conflict,
            &CancellationToken::new(),
        ),
        Err(WorkflowError::InvalidPlan(_))
    ));
    assert_eq!(conflict.remaining(generate.scope), Some(generate.allowance));
    assert_eq!(conflict.remaining(verify.scope), Some(verify.allowance));
}

#[test]
fn opt_in_ranked_workflow_charges_every_generation_but_only_unique_verification() {
    use nc_runtime::workflow::reasoning::{
        Ranking, ReasoningEffort, ReasoningOptions, run_reasoning_workflow,
    };
    let model = load("ranked", 64);
    let mut session = Session::new(&model).unwrap();
    let generate = grant(Capability::Generate, 0, 4, 12, 3);
    let verify = grant(Capability::Verify, 0, 1, 1, 1);
    let mut permissions = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    let opts = ReasoningOptions {
        effort: ReasoningEffort::Medium,
        ranking: Ranking::SelfConsistency,
    };
    let cancel = CancellationToken::new();
    assert!(matches!(
        run_reasoning_workflow(
            &mut session,
            &[one_step("compute", 7, 3)],
            WorkflowConfig::default(),
            None,
            &mut permissions,
            &cancel,
            opts
        ),
        Err(WorkflowError::InvalidPlan(_))
    ));
    assert_eq!(
        permissions.remaining(generate.scope),
        Some(generate.allowance)
    );
    let (result, stats) = run_reasoning_workflow(
        &mut session,
        &[one_step("compute", 7, 4)],
        WorkflowConfig::default(),
        None,
        &mut permissions,
        &cancel,
        opts,
    )
    .unwrap();
    assert_eq!(result.text, "7");
    assert_eq!(
        (
            stats.generated,
            stats.unique,
            stats.accepted,
            stats.selected_votes
        ),
        (4, 1, 4, 4)
    );
    assert_eq!(permissions.remaining(generate.scope).unwrap().calls, 0);
    assert_eq!(permissions.remaining(verify.scope).unwrap().calls, 0);
}

#[test]
fn actual_workflow_checks_exact_output_and_json_syntax() {
    // Existing deterministic real-model fixture produces one token "7" + EOS.
    // Syntax accepts that JSON number; exact output accepts only the reference.
    let model = load("structured_verify", 128);
    for (verification, units, accepted) in [
        (Verification::ExpectedOutput("7"), 3, true),
        (Verification::ExpectedOutput("8"), 3, false),
        (Verification::JsonSyntax, 2, true),
        // Model returned "7"; whitespace is insignificant but the JSON type is not.
        (Verification::JsonIntegralValue(" 7 "), 5, true),
        (Verification::JsonIntegralValue(r#""7""#), 5, false),
    ] {
        let mut session = Session::new(&model).unwrap();
        let generate = grant(Capability::Generate, 0, 1, 3, 3);
        let verify = grant(Capability::Verify, 0, 1, units, units);
        let mut policy = TaskPermissions::from_grants(&[generate, verify]).unwrap();
        let result = run_workflow(
            &mut session,
            &[WorkflowStep {
                instruction: "compute",
                include_previous: false,
                max_tokens: 3,
                candidates: 1,
                verification: Some(verification),
            }],
            WorkflowConfig::default(),
            None,
            &mut policy,
            &CancellationToken::new(),
        );
        if accepted {
            let result = result.unwrap();
            assert_eq!(result.text, "7");
            assert_eq!(result.verified_steps, 1);
            assert_eq!(result.candidates_generated, 1);
        } else {
            assert!(matches!(
                result,
                Err(WorkflowError::NoVerifiedCandidate { step: 0 })
            ));
        }
        assert_eq!(policy.remaining(verify.scope).unwrap().calls, 0);
        assert_eq!(policy.remaining(verify.scope).unwrap().units, 0);
    }

    // Expected output needs 3 units. An undersized grant cannot perform the check.
    let mut session = Session::new(&model).unwrap();
    let generate = grant(Capability::Generate, 0, 1, 3, 3);
    let verify = grant(Capability::Verify, 0, 1, 2, 2);
    let mut policy = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    let result = run_workflow(
        &mut session,
        &[WorkflowStep {
            instruction: "compute",
            include_previous: false,
            max_tokens: 3,
            candidates: 1,
            verification: Some(Verification::ExpectedOutput("7")),
        }],
        WorkflowConfig::default(),
        None,
        &mut policy,
        &CancellationToken::new(),
    );
    assert!(matches!(
        result,
        Err(WorkflowError::Permission {
            step: 0,
            source: PermissionError::PerCallLimit
        })
    ));
    assert_eq!(policy.remaining(verify.scope), Some(verify.allowance));
}

#[test]
fn locked_consensus_uses_real_branches_and_leaves_unused_grants_intact() {
    use nc_runtime::workflow::reasoning::{
        Ranking, ReasoningEffort, ReasoningOptions, run_reasoning_workflow,
    };
    let model = load("locked_consensus", 64);
    let mut session = Session::new(&model).unwrap();
    let gen_grant = grant(Capability::Generate, 0, 8, 24, 3);
    let verify = grant(Capability::Verify, 0, 1, 1, 1);
    let mut policy = TaskPermissions::from_grants(&[gen_grant, verify]).unwrap();
    let step = one_step("compute", 7, 8);
    let opts = ReasoningOptions {
        effort: ReasoningEffort::High,
        ranking: Ranking::LockedConsensus,
    };
    let cancel = CancellationToken::new();
    // Admission may not assume consensus will be reached after five branches.
    let undersized = WorkflowConfig {
        limits: TaskLimits {
            max_total_tokens: 15,
            ..TaskLimits::default()
        },
        ..WorkflowConfig::default()
    };
    assert!(matches!(
        run_reasoning_workflow(
            &mut session,
            &[step],
            undersized,
            None,
            &mut policy,
            &cancel,
            opts
        ),
        Err(WorkflowError::InvalidPlan(_))
    ));
    assert_eq!(policy.remaining(gen_grant.scope), Some(gen_grant.allowance));

    let (answer, counts) = run_reasoning_workflow(
        &mut session,
        &[step],
        WorkflowConfig::default(),
        None,
        &mut policy,
        &cancel,
        opts,
    )
    .unwrap();
    assert_eq!(
        (
            answer.text.as_str(),
            answer.verified_steps,
            answer.candidates_generated,
            answer.generated_tokens
        ),
        ("7", 1, 5, 5)
    );
    assert_eq!(
        (
            counts.generated,
            counts.unique,
            counts.accepted,
            counts.selected_votes
        ),
        (5, 1, 5, 5)
    );
    let residual = policy.remaining(gen_grant.scope).unwrap();
    assert_eq!((residual.calls, residual.units), (3, 9));
    assert_eq!(policy.remaining(verify.scope).unwrap().calls, 0);
}

#[test]
fn malformed_integral_json_reference_is_not_a_model_rejection() {
    use nc_runtime::verification::{VerificationDetail, VerificationOutcome};
    let model = load("integral_json_reference", 64);
    let mut session = Session::new(&model).unwrap();
    let generate = grant(Capability::Generate, 0, 1, 3, 3);
    let verify = grant(Capability::Verify, 0, 1, 5, 5);
    let mut policy = TaskPermissions::from_grants(&[generate, verify]).unwrap();
    let step = WorkflowStep {
        verification: Some(Verification::JsonIntegralValue("7.0")),
        ..one_step("compute", 7, 1)
    };
    let result = run_workflow(
        &mut session,
        &[step],
        WorkflowConfig::default(),
        None,
        &mut policy,
        &CancellationToken::new(),
    );
    assert!(
        matches!(result, Err(WorkflowError::StructuredVerification {step: 0, report})
        if report.outcome == VerificationOutcome::InfrastructureError &&
        matches!(report.detail, VerificationDetail::InvalidIntegralJsonReference { .. }))
    );
    assert_eq!(policy.remaining(verify.scope).unwrap().units, 0);
}
