// Share the existing on-disk native model fixture, avoiding duplicate
// hand-constructed weights and without touching real user checkpoints.
#[path = "../../ns-cli/tests/fixtures/phase_v.rs"]
mod fixture;

use ns_runtime::{
    CancellationToken, Model, RuntimeConfig, Session,
    agent::task_graph::{GraphError, GraphNode, GraphRun, NodeOutcome, TaskGraph},
    permissions::{Allowance, Capability, Grant, ResourceId, Scope, TaskPermissions},
    workflow::WorkflowConfig,
};
use std::{fs, path::PathBuf};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "ns_dag_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        // Only this test's newly and exclusively created scratch directory.
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn node(id: u32, deps: &[u32]) -> GraphNode<'_> {
    GraphNode {
        id,
        instruction: "answer one digit",
        depends_on: deps,
        max_tokens: 4,
        candidates: 1,
        attempts: 2,
        expected_integer: Some(7),
    }
}

fn perms(calls: u32) -> TaskPermissions {
    TaskPermissions::from_grants(&[
        Grant {
            scope: Scope {
                capability: Capability::Generate,
                resource: ResourceId(0),
            },
            allowance: Allowance {
                calls,
                units: u64::from(calls) * 4,
                max_units_per_call: 4,
            },
        },
        Grant {
            scope: Scope {
                capability: Capability::Verify,
                resource: ResourceId(0),
            },
            allowance: Allowance {
                calls,
                units: u64::from(calls),
                max_units_per_call: 1,
            },
        },
    ])
    .unwrap()
}
fn scope(capability: Capability) -> Scope {
    Scope {
        capability,
        resource: ResourceId(0),
    }
}

#[test]
fn malformed_dependencies_and_retry_budget_fail_before_creating_directory() {
    let tmp = Scratch::new();
    let target = tmp.0.join("not-created");
    let cfg = WorkflowConfig::default();
    for nodes in [
        vec![node(1, &[2]), node(2, &[1])],
        vec![node(1, &[1])],
        vec![node(1, &[]), node(1, &[])],
        vec![node(1, &[99])],
        vec![node(1, &[]), node(2, &[1, 1])],
        vec![GraphNode {
            attempts: 5,
            ..node(1, &[])
        }],
        vec![GraphNode {
            expected_integer: None,
            ..node(1, &[])
        }],
        vec![GraphNode {
            max_tokens: 1024,
            ..node(1, &[])
        }],
    ] {
        assert!(matches!(
            TaskGraph::create(&target, &nodes, cfg, "identity"),
            Err(GraphError::Plan(_))
        ));
        assert!(!target.exists());
    }
}

#[test]
fn actual_native_dag_resumes_after_completed_dependency_without_new_generation() {
    let f = fixture::Fixture::new();
    assert!(f.tokenizer.is_file());
    let model = Model::load(&f.model, RuntimeConfig::default()).unwrap();
    let mut session = Session::new(&model).unwrap();
    let tmp = Scratch::new();
    let dir = tmp.0.join("state");
    let nodes = [node(20, &[10, 15]), node(15, &[]), node(10, &[])];
    let cfg = WorkflowConfig::default();
    let mut graph = TaskGraph::create(&dir, &nodes, cfg, "fixture-weights-tokenizer-v1").unwrap();
    assert_eq!(graph.planned_tokens(), 24);
    assert!(TaskGraph::create(&dir, &nodes, cfg, "fixture-weights-tokenizer-v1").is_err());
    assert!(TaskGraph::resume(&dir, &nodes, cfg, "fixture-weights-tokenizer-v1").is_err());
    let cancel = CancellationToken::new();
    let mut permissions = perms(1);
    let mut ids = Vec::new();
    assert_eq!(
        graph
            .run(&mut session, &mut permissions, &cancel, |p| {
                if p.outcome == NodeOutcome::Completed {
                    ids.push(p.id);
                    cancel.cancel();
                }
            })
            .unwrap(),
        GraphRun::Cancelled
    );
    assert_eq!(ids, [10]);
    drop(graph);
    // Same exact plan required, not just an equal set of IDs.
    let wrong = [node(20, &[15, 10]), node(15, &[]), node(10, &[])];
    assert!(matches!(
        TaskGraph::resume(&dir, &wrong, cfg, "fixture-weights-tokenizer-v1"),
        Err(GraphError::Corrupt)
    ));
    assert!(matches!(
        TaskGraph::resume(&dir, &nodes, cfg, "other-model"),
        Err(GraphError::Corrupt)
    ));
    let mut graph = TaskGraph::resume(&dir, &nodes, cfg, "fixture-weights-tokenizer-v1").unwrap();
    let mut remaining = perms(2);
    let status = graph
        .run(
            &mut session,
            &mut remaining,
            &CancellationToken::new(),
            |p| {
                if p.outcome == NodeOutcome::Completed {
                    ids.push(p.id);
                }
            },
        )
        .unwrap();
    assert_eq!(status, GraphRun::Complete);
    assert_eq!(ids, [10, 15, 20]);
    assert_eq!(
        remaining
            .remaining(scope(Capability::Generate))
            .unwrap()
            .calls,
        0
    );
    for p in graph.progress() {
        assert_eq!(p.outcome, NodeOutcome::Completed);
        assert_eq!(p.attempts_used, 1);
        assert_eq!(p.reserved_tokens, 4);
        assert_eq!(p.successful_generated_tokens, Some(1));
        assert_eq!(p.output.as_deref(), Some("7"));
    }
    drop(graph);
    let mut resumed = TaskGraph::resume(&dir, &nodes, cfg, "fixture-weights-tokenizer-v1").unwrap();
    assert_eq!(
        resumed
            .run(
                &mut session,
                &mut TaskPermissions::default(),
                &CancellationToken::new(),
                |_| panic!("already completed")
            )
            .unwrap(),
        GraphRun::Complete
    );
}

#[test]
fn incorrect_native_model_answers_exhaust_bounded_retries_and_corruption_fails_closed() {
    let f = fixture::Fixture::new();
    let model = Model::load(&f.model, RuntimeConfig::default()).unwrap();
    let mut session = Session::new(&model).unwrap();
    let tmp = Scratch::new();
    let dir = tmp.0.join("state");
    let nodes = [
        GraphNode {
            expected_integer: Some(8),
            ..node(3, &[])
        },
        node(4, &[3]),
    ];
    let cfg = WorkflowConfig::default();
    let mut graph = TaskGraph::create(&dir, &nodes, cfg, "fixed-fixture").unwrap();
    let mut permissions = perms(2);
    assert_eq!(
        graph
            .run(
                &mut session,
                &mut permissions,
                &CancellationToken::new(),
                |_| {}
            )
            .unwrap(),
        GraphRun::Exhausted { id: 3 }
    );
    assert_eq!(graph.progress()[0].attempts_used, 2);
    assert_eq!(graph.progress()[0].reserved_tokens, 8);
    assert_eq!(graph.progress()[1].outcome, NodeOutcome::Pending);
    assert_eq!(
        permissions
            .remaining(scope(Capability::Generate))
            .unwrap()
            .calls,
        0
    );
    drop(graph);
    let mut graph = TaskGraph::resume(&dir, &nodes, cfg, "fixed-fixture").unwrap();
    assert_eq!(
        graph
            .run(
                &mut session,
                &mut perms(2),
                &CancellationToken::new(),
                |_| panic!("retry budget was exhausted")
            )
            .unwrap(),
        GraphRun::Exhausted { id: 3 }
    );
    drop(graph);
    let result = dir.join("00000003-02.done");
    let mut bytes = fs::read(&result).unwrap();
    bytes[13] ^= 1;
    fs::write(result, bytes).unwrap();
    assert!(matches!(
        TaskGraph::resume(&dir, &nodes, cfg, "fixed-fixture"),
        Err(GraphError::Corrupt)
    ));
}

#[test]
fn interrupted_reservation_counts_even_without_result_and_permission_failure_is_terminal() {
    let f = fixture::Fixture::new();
    let model = Model::load(&f.model, RuntimeConfig::default()).unwrap();
    let mut session = Session::new(&model).unwrap();
    let tmp = Scratch::new();
    let dir = tmp.0.join("state");
    let nodes = [node(3, &[])];
    let cfg = WorkflowConfig::default();
    let graph = TaskGraph::create(&dir, &nodes, cfg, "fixed-fixture").unwrap();
    drop(graph);
    // Reproduce a crash after a durable start reservation, before the result.
    let mut record = b"NSDAG002".to_vec();
    record.extend_from_slice(&3u32.to_le_bytes());
    record.push(1);
    fs::write(dir.join("00000003-01.start"), record).unwrap();
    let mut graph = TaskGraph::resume(&dir, &nodes, cfg, "fixed-fixture").unwrap();
    assert_eq!(graph.progress()[0].outcome, NodeOutcome::Interrupted);
    assert_eq!(graph.progress()[0].reserved_tokens, 4);
    assert!(matches!(
        graph.run(
            &mut session,
            &mut TaskPermissions::default(),
            &CancellationToken::new(),
            |_| {}
        ),
        Err(GraphError::Workflow { id: 3, .. })
    ));
    assert_eq!(graph.progress()[0].attempts_used, 2);
    assert_eq!(graph.progress()[0].outcome, NodeOutcome::Failed);
    drop(graph);
    let mut graph = TaskGraph::resume(&dir, &nodes, cfg, "fixed-fixture").unwrap();
    assert_eq!(
        graph
            .run(
                &mut session,
                &mut perms(4),
                &CancellationToken::new(),
                |_| panic!("permission error is terminal")
            )
            .unwrap(),
        GraphRun::TerminalFailure { id: 3 }
    );
}

#[test]
fn live_reservation_and_durable_cancellation_are_distinct_from_interruption() {
    let f = fixture::Fixture::new();
    let model = Model::load(&f.model, RuntimeConfig::default()).unwrap();
    let mut session = Session::new(&model).unwrap();
    let tmp = Scratch::new();
    let dir = tmp.0.join("state");
    let nodes = [node(3, &[])];
    let cfg = WorkflowConfig::default();
    let mut graph = TaskGraph::create(&dir, &nodes, cfg, "fixture").unwrap();
    let mut permissions = perms(1);

    // Prior cancellation never reserves an attempt or dispatches work.
    let stopped = CancellationToken::new();
    stopped.cancel();
    assert_eq!(
        graph
            .run(&mut session, &mut permissions, &stopped, |_| panic!(
                "unexpected event"
            ))
            .unwrap(),
        GraphRun::Cancelled
    );
    assert_eq!(graph.progress()[0].outcome, NodeOutcome::Pending);
    assert_eq!(graph.progress()[0].attempts_used, 0);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1); // manifest only

    // Host cancels in response to a durable reservation, before dispatch.
    // The attempt is spent, but Generate/Verify have not yet been invoked.
    let cancel = CancellationToken::new();
    let mut events = Vec::new();
    assert_eq!(
        graph
            .run(&mut session, &mut permissions, &cancel, |p| {
                events.push((p.outcome, p.attempts_used, p.reserved_tokens));
                if p.outcome == NodeOutcome::Reserved {
                    cancel.cancel();
                }
            })
            .unwrap(),
        GraphRun::Cancelled
    );
    assert_eq!(
        events,
        [
            (NodeOutcome::Reserved, 1, 4),
            (NodeOutcome::Cancelled, 1, 4)
        ]
    );
    assert_eq!(graph.progress()[0].outcome, NodeOutcome::Cancelled);
    for cap in [Capability::Generate, Capability::Verify] {
        assert_eq!(permissions.remaining(scope(cap)).unwrap().calls, 1);
    }
    drop(graph);

    // Reopening retains the reason; the last allowed attempt runs the model.
    let mut graph = TaskGraph::resume(&dir, &nodes, cfg, "fixture").unwrap();
    let prior = &graph.progress()[0];
    assert_eq!(
        (prior.outcome, prior.attempts_used),
        (NodeOutcome::Cancelled, 1)
    );
    assert!(prior.output.is_none());
    assert_eq!(prior.successful_generated_tokens, None);
    events.clear();
    assert_eq!(
        graph
            .run(
                &mut session,
                &mut permissions,
                &CancellationToken::new(),
                |p| {
                    events.push((p.outcome, p.attempts_used, p.reserved_tokens));
                }
            )
            .unwrap(),
        GraphRun::Complete
    );
    assert_eq!(
        events,
        [
            (NodeOutcome::Reserved, 2, 8),
            (NodeOutcome::Completed, 2, 8)
        ]
    );
    assert_eq!(graph.progress()[0].output.as_deref(), Some("7"));
    for cap in [Capability::Generate, Capability::Verify] {
        assert_eq!(permissions.remaining(scope(cap)).unwrap().calls, 0);
    }
}

#[test]
fn unwinding_reservation_callback_never_leaves_a_phantom_live_task() {
    let f = fixture::Fixture::new();
    let model = Model::load(&f.model, RuntimeConfig::default()).unwrap();
    let mut session = Session::new(&model).unwrap();
    let tmp = Scratch::new();
    let dir = tmp.0.join("state");
    let nodes = [node(3, &[])];
    let cfg = WorkflowConfig::default();
    let mut graph = TaskGraph::create(&dir, &nodes, cfg, "fixture").unwrap();
    let mut permissions = perms(1);
    let mut observed = None;
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        graph.run(
            &mut session,
            &mut permissions,
            &CancellationToken::new(),
            |p| {
                observed = Some(p.outcome);
                panic!("simulated host callback unwind before dispatch");
            },
        )
    }));
    assert!(unwind.is_err());
    assert_eq!(observed, Some(NodeOutcome::Reserved));
    let before = graph.progress()[0].clone();
    assert_eq!(before.outcome, NodeOutcome::Interrupted);
    assert_eq!(before.attempts_used, 1);
    assert_eq!(before.reserved_tokens, 4);
    assert_eq!(
        permissions
            .remaining(scope(Capability::Generate))
            .unwrap()
            .calls,
        1
    );
    assert!(dir.join("00000003-01.start").is_file());
    assert!(!dir.join("00000003-01.done").exists());
    drop(graph);
    let resumed = TaskGraph::resume(&dir, &nodes, cfg, "fixture").unwrap();
    assert_eq!(resumed.progress()[0], before);
}
