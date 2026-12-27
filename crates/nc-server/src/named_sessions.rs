//! Bounded process-local conversations with private, parkable runtime leases.
//! Lifecycle lock order: table -> no *blocking* context lock. The idle sweep
//! uses try_lock; cancel/delete never wait for model computation or socket writes.
use super::*;
use std::collections::BTreeMap;

const MAX_PROMPT: usize = 16 * 1024;
const MAX_TURNS: usize = 8;
const MAX_HISTORY_BYTES: usize = 128 * 1024;
// Parked text history is bounded independently of expensive resident leases.
// At capacity, refuse another ID rather than discard another session's history.
const MAX_NAMED_SESSIONS: usize = 64;

#[derive(Debug)]
struct Context {
    lease: Option<SessionLease>,
    turns: Vec<(String, String)>,
}

#[derive(Debug)]
struct Entry {
    ctx: Arc<Mutex<Context>>,
    running: Option<CancellationToken>,
    last_use: Instant,
}

#[derive(Default, Debug)]
pub(super) struct Registry {
    next_id: u64,
    entries: BTreeMap<u64, Entry>,
}
impl Registry {
    pub(super) fn close_all(&mut self) {
        for entry in self.entries.values() {
            if let Some(token) = &entry.running {
                token.cancel();
            }
        }
        self.entries.clear();
    }

    /// Take expired leases out of inactive contexts; keep every committed
    /// transcript. No blocking context lock under the lifecycle lock.
    pub(super) fn park_idle(&mut self, now: Instant, timeout: Duration) -> Vec<SessionLease> {
        let mut leases = Vec::new();
        for entry in self.entries.values_mut() {
            if entry.running.is_none()
                && now.saturating_duration_since(entry.last_use) >= timeout
                && let Ok(mut ctx) = entry.ctx.try_lock()
                && let Some(lease) = ctx.lease.take()
            {
                leases.push(lease);
            }
        }
        leases
    }
}

struct Work<'a> {
    state: &'a ModelManagerState,
    id: u64,
    ctx: Arc<Mutex<Context>>,
    token: CancellationToken,
    finalized: bool,
}
impl Work<'_> {
    fn begin(state: &ModelManagerState, id: u64) -> Result<Work<'_>, Failure> {
        let mut life = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let entry = life.named.entries.get_mut(&id).ok_or(Failure::Missing)?;
        if entry.running.is_some() {
            return Err(Failure::Busy);
        }
        let token = CancellationToken::new();
        entry.running = Some(token.clone());
        Ok(Work {
            state,
            id,
            ctx: entry.ctx.clone(),
            token,
            finalized: false,
        })
    }

    /// Linearize completion against delete/cancel. No late cancellation can
    /// alter an already committed turn or poison the next request.
    fn finish(&mut self, commit: impl FnOnce()) -> bool {
        let mut life = self
            .state
            .lifecycle
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.finalized = true;
        let Some(entry) = life.named.entries.get_mut(&self.id) else {
            return false;
        };
        entry.running.take();
        entry.last_use = Instant::now();
        if self.token.is_cancelled() || life.shutdown {
            return false;
        }
        commit();
        true
    }
}
impl Drop for Work<'_> {
    fn drop(&mut self) {
        if !self.finalized {
            self.finish(|| {});
        }
    }
}

#[derive(Debug)]
enum Failure {
    Invalid,
    Busy,
    Missing,
    Cancelled,
    Failed,
    LocalOnly,
    Unavailable,
    Overloaded,
    ModelBusy,
    SessionLimit,
}
impl Failure {
    fn send(self, stream: &mut TcpStream) -> Result<(), ()> {
        let (code, status, tag, msg) = match self {
            Self::Invalid => (
                400,
                "Bad Request",
                "invalid_session_request",
                "invalid session request fields or bounds",
            ),
            Self::Busy => (
                409,
                "Conflict",
                "session_busy",
                "a turn is already running on this session",
            ),
            Self::Missing => (
                404,
                "Not Found",
                "session_not_found",
                "unknown session or endpoint",
            ),
            Self::Cancelled => (
                409,
                "Conflict",
                "session_cancelled",
                "turn cancelled; no history committed",
            ),
            Self::Failed => (
                500,
                "Internal Server Error",
                "session_failed",
                "could not complete session operation",
            ),
            Self::LocalOnly => (
                403,
                "Forbidden",
                "local_only",
                "named sessions require a loopback listener and peer",
            ),
            Self::Unavailable => (
                503,
                "Service Unavailable",
                "model_unloaded",
                "model is draining or unloaded",
            ),
            Self::Overloaded => (
                503,
                "Service Unavailable",
                "queue_full",
                "inference admission limit reached",
            ),
            Self::ModelBusy => (
                503,
                "Service Unavailable",
                "model_busy",
                "all model session leases are in use; retry later",
            ),
            Self::SessionLimit => (
                503,
                "Service Unavailable",
                "session_limit",
                "named session history limit reached; export/delete unused sessions",
            ),
        };
        let kind = if code >= 500 {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let _ = write_error_response(stream, code, status, msg, kind, tag);
        Err(())
    }
}

fn object(id: u64) -> String {
    format!(r#"{{"id":"s-{id}","object":"session"}}"#)
}
fn empty_object(body: &str) -> bool {
    body.is_empty()
        || JsonValue::parse(body).is_ok_and(|v| v.as_object().is_some_and(|o| o.is_empty()))
}
fn parse_id(raw: &str) -> Option<u64> {
    let digits = raw.strip_prefix("s-")?;
    if digits.starts_with('0') || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn route(
    stream: &mut TcpStream,
    state: &ModelManagerState,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    shutdown: &AtomicBool,
    method: &str,
    path: &str,
    body: &str,
) -> Result<(), ()> {
    if !matches!(
        cfg.host.as_str(),
        "127.0.0.1" | "localhost" | "::1" | "[::1]"
    ) || !stream.local_addr().is_ok_and(|a| a.ip().is_loopback())
        || !stream.peer_addr().is_ok_and(|a| a.ip().is_loopback())
    {
        return Failure::LocalOnly.send(stream);
    }
    let rest = path.strip_prefix("/v1/sessions").unwrap_or(path);
    if method == "POST" && (rest.is_empty() || rest == "/restore") {
        let turns = if rest == "/restore" {
            match parse_snapshot(body) {
                Ok(turns) => turns,
                Err(e) => return e.send(stream),
            }
        } else {
            if !empty_object(body) {
                return Failure::Invalid.send(stream);
            }
            Vec::new()
        };
        // Check before allocating model state; repeat under the insertion lock
        // because another client may create a session during admission.
        let full = state
            .lifecycle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .named
            .entries
            .len()
            >= MAX_NAMED_SESSIONS;
        if full {
            return Failure::SessionLimit.send(stream);
        }
        let (_guard, mut admission) = admit_model(
            stream,
            state,
            cfg,
            metrics,
            shutdown,
            QueueOptions::default(),
            SessionPriority::InteractiveChat,
        )?;
        let result = {
            let mut life = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
            if life.shutdown || !matches!(life.state, LifecycleState::Ready(_)) {
                Err(Failure::Unavailable)
            } else if life.named.entries.len() >= MAX_NAMED_SESSIONS {
                Err(Failure::SessionLimit)
            } else if let Some(id) = life.named.next_id.checked_add(1) {
                life.named.next_id = id;
                let lease = admission.lease.take().expect("admitted model lease");
                life.named.entries.insert(
                    id,
                    Entry {
                        ctx: Arc::new(Mutex::new(Context {
                            lease: Some(lease),
                            turns,
                        })),
                        running: None,
                        last_use: Instant::now(),
                    },
                );
                Ok(id)
            } else {
                Err(Failure::Failed)
            }
        };
        drop(admission);
        return match result {
            Ok(id) => {
                if write_json_response(stream, 201, "Created", &object(id)).is_err() {
                    remove(state, id);
                    return Err(());
                }
                Ok(())
            }
            Err(e) => e.send(stream),
        };
    }
    if rest.is_empty() && method == "GET" && body.is_empty() {
        let data = state
            .lifecycle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .named
            .entries
            .keys()
            .copied()
            .map(object)
            .collect::<Vec<_>>()
            .join(",");
        return write_json_response(
            stream,
            200,
            "OK",
            &format!(r#"{{"object":"list","data":[{data}]}}"#),
        )
        .map_err(|_| ());
    }
    let Some(rest) = rest.strip_prefix('/') else {
        return Failure::Missing.send(stream);
    };
    let (id, action) = rest
        .split_once('/')
        .map_or((rest, None), |(id, action)| (id, Some(action)));
    let Some(id) = parse_id(id) else {
        return Failure::Missing.send(stream);
    };
    match (method, action) {
        ("GET", Some("snapshot")) if body.is_empty() => match snapshot(state, id) {
            Ok(payload) => write_json_response(stream, 200, "OK", &payload).map_err(|_| ()),
            Err(e) => e.send(stream),
        },
        ("DELETE", None) if empty_object(body) => {
            if !remove(state, id) {
                return Failure::Missing.send(stream);
            }
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"id":"s-{id}","deleted":true}}"#),
            )
            .map_err(|_| ())
        }
        ("POST", Some("cancel")) if empty_object(body) => {
            let cancelled = {
                let life = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
                life.named.entries.get(&id).map(|entry| {
                    entry.running.as_ref().is_some_and(|t| {
                        t.cancel();
                        true
                    })
                })
            };
            let Some(cancelled) = cancelled else {
                return Failure::Missing.send(stream);
            };
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"id":"s-{id}","cancelled":{cancelled}}}"#),
            )
            .map_err(|_| ())
        }
        ("POST", Some(action @ ("turn" | "stream"))) => {
            let Some(_guard) = AtomicCounterGuard::try_acquire(
                &metrics.queued_inference,
                cfg.max_queued_inference,
            ) else {
                metrics
                    .requests_rejected_backpressure
                    .fetch_add(1, Ordering::Relaxed);
                return Failure::Overloaded.send(stream);
            };
            if action == "turn" {
                match turn(state, id, body, metrics, shutdown, |_| true) {
                    Ok(payload) => write_json_response(stream, 200, "OK", &payload).map_err(|_| ()),
                    Err(e) => e.send(stream),
                }
            } else {
                // The header is sent only after request validation and private
                // session admission. No socket writes occur under lifecycle lock.
                let mut started = false;
                let outcome = turn(state, id, body, metrics, shutdown, |event| {
                    match event {
                    TurnEvent::Start => {
                        started = true;
                        stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n").and_then(|_| stream.flush()).is_ok()
                    }
                    TurnEvent::Chunk(text) => sse_frame(stream, &format!(r#"{{"id":"s-{id}","object":"session.turn.chunk","choices":[{{"delta":{{"content":"{}"}}}}]}}"#,json_escape(text))).is_ok(),
                }
                });
                match outcome {
                    Ok(payload) => sse_frame(
                        stream,
                        &format!(
                            r#"{{"object":"session.turn.result","choices":[],"result":{payload}}}"#
                        ),
                    )
                    .and_then(|_| sse_frame(stream, "[DONE]"))
                    .map_err(|_| ()),
                    Err(e) if !started => e.send(stream),
                    Err(e) => {
                        let (code, message) = match e {
                            Failure::Cancelled => {
                                ("session_cancelled", "turn cancelled; no history committed")
                            }
                            _ => ("session_failed", "could not complete session turn"),
                        };
                        let _ = sse_frame(
                            stream,
                            &format!(r#"{{"error":{{"message":"{message}","code":"{code}"}}}}"#),
                        );
                        Err(())
                    }
                }
            }
        }
        ("DELETE", None) | ("POST", Some("cancel")) => Failure::Invalid.send(stream),
        _ => Failure::Missing.send(stream),
    }
}
const SNAPSHOT_FORMAT: &str = "nc-session-history-v1";
const MAX_SNAPSHOT_BYTES: usize = 1024 * 1024;
fn parse_snapshot(body: &str) -> Result<Vec<(String, String)>, Failure> {
    if body.len() > MAX_SNAPSHOT_BYTES {
        return Err(Failure::Invalid);
    }
    let value = JsonValue::parse_integral_unique(body).map_err(|_| Failure::Invalid)?;
    object_fields(&value, &["format", "turns"]).map_err(|_| Failure::Invalid)?;
    if value.get("format").and_then(JsonValue::as_str) != Some(SNAPSHOT_FORMAT) {
        return Err(Failure::Invalid);
    }
    let rows = value
        .get("turns")
        .and_then(JsonValue::as_array)
        .filter(|r| r.len() <= MAX_TURNS)
        .ok_or(Failure::Invalid)?;
    let mut total = 0usize;
    let mut turns = Vec::with_capacity(rows.len());
    for row in rows {
        object_fields(row, &["user", "assistant"]).map_err(|_| Failure::Invalid)?;
        let user = row
            .get("user")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= MAX_PROMPT)
            .ok_or(Failure::Invalid)?;
        let answer = row
            .get("assistant")
            .and_then(JsonValue::as_str)
            .ok_or(Failure::Invalid)?;
        total = total
            .checked_add(user.len())
            .and_then(|n| n.checked_add(answer.len()))
            .filter(|n| *n <= MAX_HISTORY_BYTES)
            .ok_or(Failure::Invalid)?;
        turns.push((user.to_owned(), answer.to_owned()));
    }
    Ok(turns)
}
fn snapshot(state: &ModelManagerState, id: u64) -> Result<String, Failure> {
    // Declared before `work`/`ctx_ref` so its Drop runs AFTER the detached
    // SessionLease is released, immediately reaping a model drained by unload.
    let _reap = ReapOnDrop(state);
    let mut work = Work::begin(state, id)?;
    let ctx = work.ctx.clone();
    let rows = ctx
        .lock()
        .map_err(|_| Failure::Failed)?
        .turns
        .iter()
        .map(|(p, r)| {
            format!(
                r#"{{"user":"{}","assistant":"{}"}}"#,
                json_escape(p),
                json_escape(r)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    if !work.finish(|| {}) {
        return Err(Failure::Cancelled);
    }
    Ok(format!(
        r#"{{"format":"{SNAPSHOT_FORMAT}","turns":[{rows}]}}"#
    ))
}
fn remove(state: &ModelManagerState, id: u64) -> bool {
    let removed = {
        let mut life = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = life.named.entries.remove(&id) else {
            return false;
        };
        if let Some(t) = &entry.running {
            t.cancel();
        }
        life.last_use = Instant::now();
        entry
    };
    drop(removed);
    state.reap();
    true
}

struct ReapOnDrop<'a>(&'a ModelManagerState);
impl Drop for ReapOnDrop<'_> {
    fn drop(&mut self) {
        self.0.reap();
    }
}

enum TurnEvent<'a> {
    Start,
    Chunk(&'a str),
}

fn turn(
    state: &ModelManagerState,
    id: u64,
    body: &str,
    metrics: &ServerMetrics,
    shutdown: &AtomicBool,
    mut emit: impl FnMut(TurnEvent<'_>) -> bool,
) -> Result<String, Failure> {
    let json = JsonValue::parse(body).map_err(|_| Failure::Invalid)?;
    object_fields(&json, &["prompt", "max_tokens", "reuse_prefix"])
        .map_err(|_| Failure::Invalid)?;
    let reuse_prefix = match json.get("reuse_prefix") {
        None => true,
        Some(v) => v.as_bool().ok_or(Failure::Invalid)?,
    };
    let prompt = json
        .get("prompt")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= MAX_PROMPT)
        .ok_or(Failure::Invalid)?;
    let limit = match json.get("max_tokens") {
        None => 64,
        Some(v) => strict_usize(v)
            .filter(|n| (1..=512).contains(n))
            .ok_or(Failure::Invalid)?,
    };
    // Declared before `work`/`ctx_ref` so its Drop runs AFTER the detached
    // SessionLease is released, immediately reaping a model drained by unload.
    let _reap = ReapOnDrop(state);
    let mut work = Work::begin(state, id)?;
    let ctx_ref = work.ctx.clone();
    let mut ctx = ctx_ref.lock().map_err(|_| Failure::Failed)?;
    let Context { lease, turns } = &mut *ctx;
    if lease.is_none() {
        // Parked sessions retain only committed text. Reacquire through the same
        // bounded nonblocking admission path; never replace the transcript on
        // failure or borrow another session's KV cache. The route has already
        // reserved a queue slot, so do not acquire a second queue guard here.
        let mut admission = state.open_session().map_err(|error| match error {
            ModelAdmissionError::Busy => Failure::ModelBusy,
            ModelAdmissionError::QueueFull | ModelAdmissionError::TimedOut => Failure::Overloaded,
            ModelAdmissionError::Unavailable => Failure::Unavailable,
            ModelAdmissionError::Cancelled => Failure::Cancelled,
            ModelAdmissionError::Initialize(_) => Failure::Failed,
        })?;
        *lease = admission.lease.take();
    }
    let lease = lease.as_mut().expect("admitted named lease");
    if work.token.is_cancelled() {
        return Err(Failure::Cancelled);
    }
    if !emit(TurnEvent::Start) {
        lease.invalidate_private_prefix_cache();
        work.token.cancel();
        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        return Err(Failure::Cancelled);
    }
    if reuse_prefix {
        // Only this pinned private lease can reuse its own earlier prompt.
        // Unsupported backends and exhausted metadata budgets remain full prefill.
        let _ = lease.enable_private_prefix_cache();
    } else {
        lease.invalidate_private_prefix_cache();
    }
    lease.set_turns(turns.clone());
    let result = run_with_shutdown_monitor(shutdown, &work.token, || {
        lease.generate_with_options(
            prompt,
            PromptMode::Chat,
            None,
            "",
            &GenerationConfig::greedy(limit),
            Some(&work.token),
            |text| {
                if !emit(TurnEvent::Chunk(text)) {
                    work.token.cancel();
                    return false;
                }
                true
            },
        )
    });
    let result = match result {
        Ok(result) => result,
        Err(_) if work.token.is_cancelled() => {
            lease.invalidate_private_prefix_cache();
            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            return Err(Failure::Cancelled);
        }
        Err(_) => {
            lease.invalidate_private_prefix_cache();
            return Err(Failure::Failed);
        }
    };
    let bytes = prompt.len().saturating_add(result.text.len());
    if bytes > MAX_HISTORY_BYTES {
        lease.invalidate_private_prefix_cache();
        return Err(Failure::Failed);
    }
    let accepted = !result.cancelled
        && work.finish(|| {
            turns.push((prompt.to_string(), result.text.clone()));
            while turns.len() > MAX_TURNS
                || turns.iter().map(|(p, r)| p.len() + r.len()).sum::<usize>() > MAX_HISTORY_BYTES
            {
                turns.remove(0);
            }
        });
    if !accepted {
        // Includes a cancellation arriving after runtime generation returned
        // but before Work::finish committed history. No rejected turn's
        // speculative metadata can seed the next request.
        lease.invalidate_private_prefix_cache();
        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        return Err(Failure::Cancelled);
    }
    metrics
        .tokens_generated_total
        .fetch_add(result.stats.generated_tokens as u64, Ordering::Relaxed);
    let reused = lease.last_reused_prefix_tokens();
    Ok(format!(
        r#"{{"id":"s-{id}","text":"{}","turns":{},"usage":{{"prompt_tokens":{},"completion_tokens":{},"reused_prefix_tokens":{},"prefilled_suffix_tokens":{}}},"timings":{{"prefill_ms":{},"decode_ms":{},"ttft_ms":{},"total_ms":{}}}}}"#,
        json_escape(&result.text),
        turns.len(),
        result.stats.prompt_tokens,
        result.stats.generated_tokens,
        reused,
        result.stats.prompt_tokens - reused,
        result.stats.prefill_ms,
        result.stats.decode_ms,
        result.stats.ttft_ms,
        result.stats.total_ms
    ))
}

#[cfg(test)]
mod tests;
