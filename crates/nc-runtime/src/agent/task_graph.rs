//! Host-planned native task DAGs with append-only, bounded local checkpoints.
//! No dynamic plan mutation, shell commands, generated code, or remote tools.
use super::TaskLimits;
use crate::{
    CancellationToken, Session,
    permissions::TaskPermissions,
    workflow::{Verification, WorkflowConfig, WorkflowError, WorkflowStep, run_workflow},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

// V2 separates dependency data from the final host instruction. Refuse V1
// journals rather than resume an interrupted task with changed prompt semantics.
const MAGIC: &[u8] = b"NCDAG002";
const MAX_NODES: usize = 128;
const MAX_DEPS: usize = 32;
const MAX_ATTEMPTS: u8 = 4;
const MAX_TEXT: usize = 65_536;
const MAX_STATE: usize = 16 * 1024 * 1024;
const MANIFEST: &str = "manifest.bin";

/// Stable host-assigned task ID, not a path or tool address. Dependency order
/// determines how their output is included in this task's prompt.
#[derive(Clone, Copy, Debug)]
pub struct GraphNode<'a> {
    pub id: u32,
    pub instruction: &'a str,
    pub depends_on: &'a [u32],
    pub max_tokens: usize,
    pub candidates: usize,
    /// Maximum attempts including the first; failed verifications and crashes
    /// can consume attempts. Permission/backend/config errors are terminal.
    pub attempts: u8,
    /// Trusted integer answer, never appended to the generation prompt.
    pub expected_integer: Option<i64>,
}

#[derive(Debug)]
pub enum GraphError {
    Plan(&'static str),
    Io(io::Error),
    Corrupt,
    Workflow { id: u32, source: WorkflowError },
}
impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(s) => write!(f, "task graph: {s}"),
            Self::Io(e) => write!(f, "task graph checkpoint: {e}"),
            Self::Corrupt => f.write_str("task graph checkpoint invalid, corrupt, or mismatched"),
            Self::Workflow { id, source } => write!(f, "task {id}: {source}"),
        }
    }
}
impl std::error::Error for GraphError {}
impl From<io::Error> for GraphError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeOutcome {
    Pending,
    /// A live notification immediately after reservation, before generation.
    /// It does not assert that a backend has started or charged a capability.
    Reserved,
    /// A durable start with no result, e.g. after a process or callback unwound.
    Interrupted,
    /// The workflow cooperatively stopped and a cancellation result was recorded.
    Cancelled,
    NotVerified,
    Completed,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeProgress {
    pub id: u32,
    pub attempts_used: u8,
    pub outcome: NodeOutcome,
    /// Conservatively reserved across all started attempts, even if a process
    /// crashed or was cancelled. No refunds or budget resets on reopening.
    pub reserved_tokens: usize,
    /// Actual generated tokens of a successful attempt only. The existing
    /// workflow does not return such counts on error or cancellation.
    pub successful_generated_tokens: Option<usize>,
    pub output: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphRun {
    Complete,
    Cancelled,
    Exhausted { id: u32 },
    TerminalFailure { id: u32 },
}

#[derive(Debug)]
struct Plan {
    indices: BTreeMap<u32, usize>,
    order: Vec<usize>,
    manifest: Vec<u8>,
    reserved_tokens: usize,
}

fn u32_bytes(out: &mut Vec<u8>, n: usize) {
    // Every value encoded here has already passed a stricter size limit.
    out.extend_from_slice(&(n as u32).to_le_bytes());
}

fn text(out: &mut Vec<u8>, s: &str) {
    u32_bytes(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

fn check_plan(
    nodes: &[GraphNode<'_>],
    cfg: WorkflowConfig,
    identity: &str,
) -> Result<Plan, GraphError> {
    let bad = GraphError::Plan;
    let TaskLimits {
        max_steps,
        max_total_tokens,
        max_text_bytes,
    } = cfg.limits;
    if nodes.is_empty()
        || nodes.len() > max_steps.min(MAX_NODES)
        || !(1..=1024).contains(&max_steps)
        || !(1..=65_536).contains(&max_total_tokens)
        || !(1..=MAX_TEXT).contains(&max_text_bytes)
        || identity.trim().is_empty()
        || identity.len() > 512
        || !cfg.temperature.is_finite()
        || !(0.0..=2.0).contains(&cfg.temperature)
        || nodes.len() * max_text_bytes > MAX_STATE
    {
        return Err(bad("invalid graph limits or host run identity"));
    }
    let mut indices = BTreeMap::new();
    let mut reserved_tokens = 0usize;
    for (i, n) in nodes.iter().enumerate() {
        if indices.insert(n.id, i).is_some() {
            return Err(bad("duplicate task ID"));
        }
        if n.instruction.trim().is_empty()
            || n.instruction.len() > max_text_bytes
            || n.depends_on.len() > MAX_DEPS
            || !(1..=MAX_ATTEMPTS).contains(&n.attempts)
            || !(1..=128).contains(&n.candidates)
            || !(1..=8192).contains(&n.max_tokens)
            || (n.expected_integer.is_none() && n.attempts > 1)
        {
            return Err(bad(
                "invalid task text, dependency, candidate or attempt bounds",
            ));
        }
        reserved_tokens = reserved_tokens
            .checked_add(n.max_tokens * n.candidates * usize::from(n.attempts))
            .filter(|&v| v <= max_total_tokens)
            .ok_or(bad("all possible attempts exceed task token budget"))?;
        if n.depends_on.iter().copied().collect::<BTreeSet<_>>().len() != n.depends_on.len() {
            return Err(bad("duplicate dependency"));
        }
    }
    if nodes.iter().any(|n| {
        n.depends_on
            .iter()
            .any(|id| *id == n.id || !indices.contains_key(id))
    }) {
        return Err(bad("missing or self dependency"));
    }
    // Kahn topological sort with a stable task-ID tie break, independent of
    // host input ordering. O(N^2) is bounded by the small graph ceiling.
    let mut done = BTreeSet::new();
    let mut order = Vec::with_capacity(nodes.len());
    while order.len() < nodes.len() {
        let next = indices
            .iter()
            .find(|&(id, &index)| {
                !done.contains(id) && nodes[index].depends_on.iter().all(|d| done.contains(d))
            })
            .ok_or(bad("dependency cycle"))?;
        done.insert(*next.0);
        order.push(*next.1);
    }
    let mut manifest = MAGIC.to_vec();
    for v in [max_steps, max_total_tokens, max_text_bytes, nodes.len()] {
        u32_bytes(&mut manifest, v);
    }
    manifest.extend_from_slice(&cfg.seed.to_le_bytes());
    manifest.extend_from_slice(&cfg.temperature.to_bits().to_le_bytes());
    manifest.extend_from_slice(&cfg.model_resource.0.to_le_bytes());
    text(&mut manifest, identity);
    // Store the exact validated plan, not an ambiguous string or weak hash.
    // The host-provided identity must bind immutable weights, tokenizer and
    // generation settings which cannot be inferred from this SDK API.
    for n in nodes {
        manifest.extend_from_slice(&n.id.to_le_bytes());
        text(&mut manifest, n.instruction);
        u32_bytes(&mut manifest, n.depends_on.len());
        for id in n.depends_on {
            manifest.extend_from_slice(&id.to_le_bytes());
        }
        u32_bytes(&mut manifest, n.max_tokens);
        u32_bytes(&mut manifest, n.candidates);
        manifest.push(n.attempts);
        manifest.push(u8::from(n.expected_integer.is_some()));
        manifest.extend_from_slice(&n.expected_integer.unwrap_or(0).to_le_bytes());
    }
    Ok(Plan {
        indices,
        order,
        manifest,
        reserved_tokens,
    })
}

fn regular_file(path: &Path) -> Result<File, GraphError> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(GraphError::Corrupt);
    }
    Ok(File::open(path)?)
}

fn bounded_read(path: &Path, max: usize) -> Result<Vec<u8>, GraphError> {
    let file = regular_file(path)?;
    read_bounded(&file, max)
}

fn read_bounded(file: &File, max: usize) -> Result<Vec<u8>, GraphError> {
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() > max as u64 {
        return Err(GraphError::Corrupt);
    }
    let mut buf = Vec::new();
    file.take(max as u64 + 1).read_to_end(&mut buf)?;
    if buf.len() > max {
        return Err(GraphError::Corrupt);
    }
    Ok(buf)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), GraphError> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn attempt_name(id: u32, attempt: u8, suffix: &str) -> String {
    format!("{id:08x}-{attempt:02}.{suffix}")
}

fn attempt_header(id: u32, attempt: u8) -> Vec<u8> {
    let mut buf = MAGIC.to_vec();
    buf.extend_from_slice(&id.to_le_bytes());
    buf.push(attempt);
    buf
}

// Detect accidental corruption of result records, not adversarial tampering.
fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn apply_record(
    state: &mut NodeProgress,
    node: &GraphNode<'_>,
    record: &[u8],
    max_text: usize,
) -> Result<(), GraphError> {
    // Header (13), outcome (1), generated token count (4), text length (4),
    // UTF-8 bytes, checksum (8).
    if record.len() < 30 {
        return Err(GraphError::Corrupt);
    }
    let (body, check) = record.split_at(record.len() - 8);
    if checksum(body).to_le_bytes() != check
        || !body.starts_with(&attempt_header(node.id, state.attempts_used))
    {
        return Err(GraphError::Corrupt);
    }
    let number =
        |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("fixed record field")) as usize;
    let tokens = number(&body[14..18]);
    let len = number(&body[18..22]);
    if len != body.len() - 22 || len > max_text || tokens > node.max_tokens * node.candidates {
        return Err(GraphError::Corrupt);
    }
    state.outcome = match body[13] {
        1 => NodeOutcome::Completed,
        2 if len == 0 && tokens == 0 && node.expected_integer.is_some() => NodeOutcome::NotVerified,
        3 if len == 0 && tokens == 0 => NodeOutcome::Cancelled,
        4 if len == 0 && tokens == 0 => NodeOutcome::Failed,
        _ => return Err(GraphError::Corrupt),
    };
    if state.outcome == NodeOutcome::Completed {
        state.output = Some(
            std::str::from_utf8(&body[22..])
                .map_err(|_| GraphError::Corrupt)?
                .to_owned(),
        );
        state.successful_generated_tokens = Some(tokens);
    }
    Ok(())
}

/// This graph holds an exclusive advisory lock on its own manifest while open.
/// The caller must keep a trusted, ordinary local directory. Checkpoint bytes
/// contain prompts/results and are not authenticated or encrypted. No external
/// command, filesystem path or verifier is selected by model text.
#[derive(Debug)]
pub struct TaskGraph<'a> {
    nodes: &'a [GraphNode<'a>],
    cfg: WorkflowConfig,
    plan: Plan,
    dir: PathBuf,
    _lock: File,
    progress: Vec<NodeProgress>,
    poisoned: bool,
}

impl<'a> TaskGraph<'a> {
    /// Create an exclusively fresh directory; never replace any existing
    /// checkpoint, model artifact, directory or manifest.
    pub fn create(
        dir: &Path,
        nodes: &'a [GraphNode<'a>],
        cfg: WorkflowConfig,
        identity: &str,
    ) -> Result<Self, GraphError> {
        let plan = check_plan(nodes, cfg, identity)?;
        fs::create_dir(dir)?;
        let dir = dir.canonicalize()?;
        let mut lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(dir.join(MANIFEST))?;
        lock.try_lock()
            .map_err(|e| io::Error::other(e.to_string()))?;
        lock.write_all(&plan.manifest)?;
        lock.sync_all()?;
        Ok(Self::new(&dir, nodes, cfg, plan, lock))
    }

    fn new(
        dir: &Path,
        nodes: &'a [GraphNode<'a>],
        cfg: WorkflowConfig,
        plan: Plan,
        lock: File,
    ) -> Self {
        Self {
            nodes,
            cfg,
            plan,
            dir: dir.to_path_buf(),
            _lock: lock,
            progress: nodes
                .iter()
                .map(|n| NodeProgress {
                    id: n.id,
                    attempts_used: 0,
                    outcome: NodeOutcome::Pending,
                    reserved_tokens: 0,
                    successful_generated_tokens: None,
                    output: None,
                })
                .collect(),
            poisoned: false,
        }
    }

    /// Resume with exactly the same host plan and identity. Completed results
    /// are reused only when every required dependency is completed. A valid
    /// durable reservation without a result is an interrupted, spent attempt.
    /// Truncated/corrupt state fails closed rather than inventing results.
    pub fn resume(
        dir: &Path,
        nodes: &'a [GraphNode<'a>],
        cfg: WorkflowConfig,
        identity: &str,
    ) -> Result<Self, GraphError> {
        let plan = check_plan(nodes, cfg, identity)?;
        let path = dir.join(MANIFEST);
        if !fs::symlink_metadata(dir)?.file_type().is_dir()
            || !fs::symlink_metadata(&path)?.file_type().is_file()
        {
            return Err(GraphError::Corrupt);
        }
        let absolute_dir = dir.canonicalize()?;
        let dir = absolute_dir.as_path();
        let path = dir.join(MANIFEST);
        let lock = OpenOptions::new().read(true).write(true).open(path)?;
        lock.try_lock()
            .map_err(|e| io::Error::other(e.to_string()))?;
        if read_bounded(&lock, plan.manifest.len())? != plan.manifest {
            return Err(GraphError::Corrupt);
        }
        let mut graph = Self::new(dir, nodes, cfg, plan, lock);
        let mut files = BTreeSet::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if !entry.file_type()?.is_file()
                || files.len() > MAX_NODES * usize::from(MAX_ATTEMPTS) * 2
            {
                return Err(GraphError::Corrupt);
            }
            files.insert(
                entry
                    .file_name()
                    .into_string()
                    .map_err(|_| GraphError::Corrupt)?,
            );
        }
        files.remove(MANIFEST);
        let mut blocked = false;
        for &idx in &graph.plan.order {
            let n = &nodes[idx];
            let s = &mut graph.progress[idx];
            for attempt in 1..=n.attempts {
                let start = attempt_name(n.id, attempt, "start");
                if !files.remove(&start) {
                    break;
                }
                if blocked || bounded_read(&dir.join(&start), 13)? != attempt_header(n.id, attempt)
                {
                    return Err(GraphError::Corrupt);
                }
                s.attempts_used = attempt;
                s.reserved_tokens += n.max_tokens * n.candidates;
                s.outcome = NodeOutcome::Interrupted;
                let result = attempt_name(n.id, attempt, "done");
                if files.remove(&result) {
                    let record = bounded_read(&dir.join(result), cfg.limits.max_text_bytes + 30)?;
                    apply_record(s, n, &record, cfg.limits.max_text_bytes)?;
                }
                if matches!(s.outcome, NodeOutcome::Completed | NodeOutcome::Failed) {
                    break;
                }
            }
            // Later tasks cannot have been dispatched by this sequential DAG
            // executor before all earlier tasks returned completed results.
            blocked |= s.outcome != NodeOutcome::Completed;
        }
        if !files.is_empty() {
            return Err(GraphError::Corrupt);
        }
        Ok(graph)
    }

    pub fn progress(&self) -> &[NodeProgress] {
        &self.progress
    }

    /// Worst-case total generation reservation, including all allowed retries.
    pub fn planned_tokens(&self) -> usize {
        self.plan.reserved_tokens
    }

    fn reserve(&mut self, idx: usize) -> Result<u8, GraphError> {
        let n = &self.nodes[idx];
        let s = &mut self.progress[idx];
        let attempt = s.attempts_used + 1;
        if attempt > n.attempts {
            return Err(GraphError::Plan("attempt budget exhausted"));
        }
        self.poisoned = true;
        write_new(
            &self.dir.join(attempt_name(n.id, attempt, "start")),
            &attempt_header(n.id, attempt),
        )?;
        s.attempts_used = attempt;
        s.reserved_tokens += n.max_tokens * n.candidates;
        s.outcome = NodeOutcome::Interrupted;
        self.poisoned = false;
        Ok(attempt)
    }

    fn finish(
        &mut self,
        idx: usize,
        code: u8,
        generated: usize,
        output: &str,
    ) -> Result<(), GraphError> {
        let n = &self.nodes[idx];
        let s = &mut self.progress[idx];
        self.poisoned = true;
        if output.len() > self.cfg.limits.max_text_bytes || generated > n.max_tokens * n.candidates
        {
            return Err(GraphError::Corrupt);
        }
        let mut record = attempt_header(n.id, s.attempts_used);
        record.push(code);
        u32_bytes(&mut record, generated);
        text(&mut record, output);
        record.extend_from_slice(&checksum(&record).to_le_bytes());
        write_new(
            &self.dir.join(attempt_name(n.id, s.attempts_used, "done")),
            &record,
        )?;
        apply_record(s, n, &record, self.cfg.limits.max_text_bytes)?;
        self.poisoned = false;
        Ok(())
    }

    fn prompt(&self, idx: usize) -> Result<String, GraphError> {
        let n = &self.nodes[idx];
        let mut prompt = String::new();
        for id in n.depends_on {
            let parent = &self.progress[self.plan.indices[id]];
            let output = parent.output.as_ref().ok_or(GraphError::Corrupt)?;
            let marker = format!("[Dependency {id}]\n");
            let end = format!("\n[End dependency {id}]\n\n");
            // Reserve room for the original trusted instruction, and count
            // the complete data framing in the same prompt byte budget.
            if prompt.len() + marker.len() + output.len() + end.len() + n.instruction.len()
                > self.cfg.limits.max_text_bytes
            {
                return Err(GraphError::Plan("dependency context exceeds text bound"));
            }
            prompt.push_str(&marker);
            prompt.push_str(output);
            prompt.push_str(&end);
        }
        // A previous response is context data, not the current task's final
        // instruction or an unfinished completion. Put the host instruction
        // last even when the previous answer ends with a stop-like token.
        prompt.push_str(n.instruction);
        Ok(prompt)
    }

    /// Run actual local model generation through the capability-gated
    /// workflow. Each attempt reserves/charges resources before dispatch.
    /// Report progress after durable reservation and after durable result.
    /// Retry only trusted integer verification failure with a new seed.
    /// Cooperatively cancelled/interrupted attempts can be reopened if still
    /// within budget. No model/artifact outputs are overwritten.
    pub fn run(
        &mut self,
        session: &mut Session,
        permissions: &mut TaskPermissions,
        cancel: &CancellationToken,
        mut on_progress: impl FnMut(&NodeProgress),
    ) -> Result<GraphRun, GraphError> {
        if self.poisoned {
            return Err(GraphError::Corrupt);
        }
        for position in 0..self.plan.order.len() {
            let idx = self.plan.order[position];
            let n = self.nodes[idx];
            loop {
                let s = &self.progress[idx];
                if s.outcome == NodeOutcome::Completed {
                    break;
                }
                if s.outcome == NodeOutcome::Failed {
                    return Ok(GraphRun::TerminalFailure { id: n.id });
                }
                if cancel.is_cancelled() {
                    return Ok(GraphRun::Cancelled);
                }
                if s.attempts_used == n.attempts {
                    return Ok(GraphRun::Exhausted { id: n.id });
                }
                let prompt = self.prompt(idx)?;
                let attempt = self.reserve(idx)?;
                // Keep the durable state as Interrupted until a result is written:
                // even an unwinding host callback must not leave a phantom live task.
                // Only this synchronous notification describes the live reservation.
                let reservation = NodeProgress {
                    outcome: NodeOutcome::Reserved,
                    ..self.progress[idx].clone()
                };
                on_progress(&reservation);
                let cfg = WorkflowConfig {
                    seed: self.cfg.seed.wrapping_add(
                        position as u64 * u64::from(MAX_ATTEMPTS) + u64::from(attempt) - 1,
                    ),
                    ..self.cfg
                };
                let generated = run_workflow(
                    session,
                    &[WorkflowStep {
                        instruction: &prompt,
                        include_previous: false,
                        max_tokens: n.max_tokens,
                        candidates: n.candidates,
                        verification: n.expected_integer.map(Verification::Integer),
                    }],
                    cfg,
                    None,
                    permissions,
                    cancel,
                );
                match generated {
                    Ok(r) => self.finish(idx, 1, r.generated_tokens, &r.text)?,
                    Err(WorkflowError::NoVerifiedCandidate { .. }) => self.finish(idx, 2, 0, "")?,
                    Err(WorkflowError::Cancelled { .. }) => {
                        self.finish(idx, 3, 0, "")?;
                        on_progress(&self.progress[idx]);
                        return Ok(GraphRun::Cancelled);
                    }
                    Err(source) => {
                        self.finish(idx, 4, 0, "")?;
                        on_progress(&self.progress[idx]);
                        return Err(GraphError::Workflow { id: n.id, source });
                    }
                }
                on_progress(&self.progress[idx]);
            }
        }
        Ok(GraphRun::Complete)
    }
}
