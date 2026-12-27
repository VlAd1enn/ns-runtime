//! Local-first HTTP/1.1 & SSE streaming inference server (`ns-server` 2.0).
//!
//! Endpoints:
//! - `GET  /health` (liveness)
//! - `GET  /ready` (model admission readiness)
//! - `GET  /version`
//! - `GET  /v1/models`
//! - `GET  /v1/models/{id}`
//! - `POST /v1/models/unload`
//! - `POST /v1/models/reload`
//! - `POST /v1/completions` (JSON and `stream: true` SSE)
//! - `POST /v1/chat/completions` (JSON and `stream: true` SSE)
//! - Local named sessions: `GET|POST /v1/sessions`, delete, turn and cancel (see daemon docs).
//! - `POST /v1/tasks` (bounded local workflow, nonstreaming)
//! - `POST /api/generate` (RustAI Studio compatibility)
//! - `GET  /metrics` (Prometheus exposition format)
//!
//! Production guarantees:
//! - Nonblocking default, explicit bounded priority waiting, and capped HTTP concurrency returning `503 Service Unavailable`
//! - OpenAI-compatible structured error responses (`{"error":{"message":...,"type":...,"code":...}}`)
//! - Cooperative cancellation on SSE client disconnect or graceful server shutdown
//! - Stateless routes have fresh private model sessions; named sessions pin a private bounded lease.
//! - Security defaults: bind `127.0.0.1`, require `--api-key` for non-localhost, deny foreign browser origins, zero telemetry, zero prompt/completion logging

mod named_sessions;
mod structured_output;
mod tokenization;
mod tool_protocol;

use structured_output::ResponseFormat;
use tool_protocol::ToolRequest;

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ns_core::config::ContextExtensionPolicy;
use ns_core::{
    ArchitectureRegistry, GenerationConfig, JsonValue, RuntimeConfig, RuntimeError, json_escape,
};
use ns_memory::process_memory_info;
use ns_runtime::registry::{
    ModelService, OpenSessionError, SessionLease, SessionPriority, WaitingSessionError,
};
use ns_runtime::{
    CancellationToken, Model, ModelInfo, PromptMode,
    agent::TaskLimits,
    permissions::{Allowance, Capability, Grant, ResourceId, Scope, TaskPermissions},
    workflow::{Verification, WorkflowConfig, WorkflowError, WorkflowStep, run_workflow},
};

/// HTTP server configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub read_timeout: Duration,
    pub write_timeout: Duration,
    pub model_alias: String,
    /// Maximum concurrent HTTP connections accepted before returning `503`.
    pub max_concurrent_connections: usize,
    /// Maximum admitted inference requests (including session initialization).
    /// Includes active and explicitly queued inference; default remains nonblocking.
    pub max_queued_inference: usize,
    /// Maximum private session leases per shared model, default 1. Valid range: 1..=16.
    /// Additional sessions require their own KV/cache resources.
    pub max_model_sessions: usize,
    /// Optionally unload weights after this much time without an admitted session.
    /// Resident named leases prevent eviction; parked transcripts do not.
    pub model_idle_timeout: Option<Duration>,
    /// Release a named session's idle model lease without discarding its bounded
    /// transcript. Must be positive. The next turn lazily opens a new lease.
    pub named_session_idle_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: None,
            max_body_bytes: 2 * 1024 * 1024,
            read_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(120),
            model_alias: "rustai-100m".to_string(),
            max_concurrent_connections: 32,
            max_queued_inference: 8,
            max_model_sessions: 1,
            model_idle_timeout: None,
            named_session_idle_timeout: Duration::from_secs(60),
        }
    }
}

/// Live server metrics exposed on `GET /metrics`.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_failed: AtomicU64,
    pub requests_rejected_backpressure: AtomicU64,
    pub requests_cancelled: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub active_requests: AtomicUsize,
    pub queued_inference: AtomicUsize,
}

/// RAII decrement guard ensuring counters never leak on panic or early exit.
struct AtomicCounterGuard<'a>(&'a AtomicUsize);

impl<'a> AtomicCounterGuard<'a> {
    fn try_acquire(counter: &'a AtomicUsize, limit: usize) -> Option<Self> {
        Self::try_increment(counter, limit).then(|| Self(counter))
    }

    fn try_increment(counter: &AtomicUsize, limit: usize) -> bool {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return false;
            }
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for AtomicCounterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ConnectionPermit(Arc<ServerMetrics>);

impl ConnectionPermit {
    fn try_acquire(metrics: &Arc<ServerMetrics>, limit: usize) -> Option<Self> {
        AtomicCounterGuard::try_increment(&metrics.active_requests, limit)
            .then(|| Self(Arc::clone(metrics)))
    }
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        self.0.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug)]
struct LoadedSlot {
    model: Model,
    info: ModelInfo,
    service: ModelService,
}

impl LoadedSlot {
    fn new(model: Model, capacity: NonZeroUsize) -> Self {
        let info = model.info();
        let service = ModelService::new(model.clone(), capacity);
        Self {
            model,
            info,
            service,
        }
    }
}

#[derive(Debug)]
enum LifecycleState {
    Ready(Arc<LoadedSlot>),
    Draining(Arc<LoadedSlot>),
    Unloaded,
    Loading,
}

#[derive(Debug)]
struct Lifecycle {
    state: LifecycleState,
    shutdown: bool,
    named: named_sessions::Registry,
    last_use: Instant,
}

impl Lifecycle {
    fn reap(&mut self) {
        if let LifecycleState::Draining(slot) = &self.state
            && slot.service.stats().active == 0
            && Arc::strong_count(slot) == 1
        {
            self.state = LifecycleState::Unloaded;
        }
    }

    fn close_model(&mut self, preserve_named: bool) -> bool {
        if let LifecycleState::Ready(slot) = &self.state {
            slot.service.close();
            if !preserve_named {
                self.named.close_all();
            }
            self.state = LifecycleState::Draining(Arc::clone(slot));
            self.reap();
            true
        } else {
            if !preserve_named {
                self.named.close_all();
            }
            false
        }
    }
}

#[derive(Debug)]
struct ModelManagerState {
    weights_path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    runtime_config: RuntimeConfig,
    architecture_registry: ArchitectureRegistry,
    context_extension: Option<ContextExtensionPolicy>,
    // The local configured catalog entry survives unloading/reloading weights.
    // This is registration time, not the upstream model's creation date.
    catalog_created: u64,
    capacity: NonZeroUsize,
    lifecycle: Mutex<Lifecycle>,
    loads: AtomicU64,
    sessions_opened: AtomicU64,
}

#[derive(Debug)]
struct ModelStatus {
    name: &'static str,
    backend: &'static str,
    loaded: bool,
    active: usize,
    capacity: usize,
    vram_peak: u64,
    ready: bool,
    waiting: usize,
    loads: u64,
    sessions_opened: u64,
}

#[derive(Debug)]
enum ReloadError {
    Busy,
    Closed,
    Load(RuntimeError),
}

#[derive(Debug)]
enum ModelAdmissionError {
    Unavailable,
    Busy,
    QueueFull,
    TimedOut,
    Cancelled,
    Initialize(RuntimeError),
}

/// Drops the private session before reaping a drained model.
struct InferenceLease<'a> {
    lease: Option<SessionLease>,
    manager: &'a ModelManagerState,
}

impl std::ops::Deref for InferenceLease<'_> {
    type Target = ns_runtime::Session;
    fn deref(&self) -> &Self::Target {
        self.lease.as_ref().expect("live inference lease")
    }
}

impl std::ops::DerefMut for InferenceLease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.lease.as_mut().expect("live inference lease")
    }
}

impl Drop for InferenceLease<'_> {
    fn drop(&mut self) {
        drop(self.lease.take());
        self.manager.finish_use();
    }
}

impl ModelManagerState {
    fn new(model: Model, capacity: NonZeroUsize) -> Self {
        let info = model.info();
        let weights_path = info.path.clone();
        let tokenizer_path = if info.tokenizer_path != info.path {
            Some(info.tokenizer_path.clone())
        } else {
            None
        };
        let runtime_config = model.runtime_config().clone();
        let architecture_registry = model.architecture_registry().clone();
        let context_extension = model.context_extension_policy();
        Self {
            weights_path,
            tokenizer_path,
            runtime_config,
            architecture_registry,
            context_extension,
            catalog_created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |time| time.as_secs()),
            capacity,
            lifecycle: Mutex::new(Lifecycle {
                state: LifecycleState::Ready(Arc::new(LoadedSlot::new(model, capacity))),
                shutdown: false,
                named: named_sessions::Registry::default(),
                last_use: Instant::now(),
            }),
            loads: AtomicU64::new(1),
            sessions_opened: AtomicU64::new(0),
        }
    }

    fn reap(&self) {
        self.lifecycle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reap();
    }

    fn finish_use(&self) {
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.last_use = Instant::now();
        lifecycle.reap();
    }

    fn park_idle_named_sessions(&self, now: Instant, timeout: Duration) {
        let leases = {
            let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
            let leases = life.named.park_idle(now, timeout);
            if !leases.is_empty() {
                life.last_use = Instant::now();
            }
            leases
        };
        // Release potentially large CPU/GPU allocations outside the lifecycle
        // lock. A concurrent admission may briefly see Busy until release ends.
        drop(leases);
        // Reap any drained slot whose final named-session lease has finished.
        self.reap();
    }

    fn evict_if_idle(&self, timeout: Duration) {
        let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if life.last_use.elapsed() >= timeout
            && let LifecycleState::Ready(slot) = &life.state
            && Arc::strong_count(slot) == 1
            && slot.service.stats().active == 0
            && slot.service.waiting_count() == 0
        {
            // Parked transcripts contain no model lease; keep them accessible
            // after automatic weights eviction so users can resume after reload.
            life.close_model(true);
        }
    }

    fn current(&self) -> Option<Arc<LoadedSlot>> {
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.reap();
        match &lifecycle.state {
            LifecycleState::Ready(slot) if !lifecycle.shutdown => Some(Arc::clone(slot)),
            _ => None,
        }
    }

    fn current_info(&self) -> Option<ModelInfo> {
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.reap();
        match &lifecycle.state {
            LifecycleState::Ready(slot) if !lifecycle.shutdown => Some(slot.info.clone()),
            _ => None,
        }
    }

    fn status(&self) -> ModelStatus {
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.reap();
        let mut status = ModelStatus {
            name: "unloaded",
            backend: "none",
            loaded: false,
            active: 0,
            capacity: self.capacity.get(),
            vram_peak: 0,
            ready: false,
            waiting: 0,
            loads: self.loads.load(Ordering::Relaxed),
            sessions_opened: self.sessions_opened.load(Ordering::Relaxed),
        };
        match &lifecycle.state {
            LifecycleState::Ready(slot) | LifecycleState::Draining(slot) => {
                let stats = slot.service.stats();
                status.name = if stats.closed { "draining" } else { "ok" };
                status.backend = slot.info.backend_name;
                status.loaded = true;
                status.active = stats.active;
                status.waiting = slot.service.waiting_count();
                status.vram_peak = slot.model.peak_vram_bytes();
                status.ready = !stats.closed
                    && !lifecycle.shutdown
                    && stats.active < stats.capacity
                    && status.waiting == 0;
            }
            LifecycleState::Loading => status.name = "loading",
            LifecycleState::Unloaded => {}
        }
        status
    }

    fn open_session(&self) -> Result<InferenceLease<'_>, ModelAdmissionError> {
        let slot = self.current().ok_or(ModelAdmissionError::Unavailable)?;
        let result = slot
            .service
            .try_open_session()
            .map_err(|error| match error {
                OpenSessionError::Busy => ModelAdmissionError::Busy,
                OpenSessionError::Closed => ModelAdmissionError::Unavailable,
                OpenSessionError::Initialize(error) => ModelAdmissionError::Initialize(error),
            });
        drop(slot);
        self.finish_admission(result)
    }

    fn open_waiting_session(
        &self,
        priority: SessionPriority,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<InferenceLease<'_>, ModelAdmissionError> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or(ModelAdmissionError::TimedOut)?;
        let slot = self.current().ok_or(ModelAdmissionError::Unavailable)?;
        let result = slot
            .service
            .open_session_until(priority, deadline, cancel)
            .map_err(|error| match error {
                WaitingSessionError::QueueFull => ModelAdmissionError::QueueFull,
                WaitingSessionError::Closed => ModelAdmissionError::Unavailable,
                WaitingSessionError::TimedOut => ModelAdmissionError::TimedOut,
                WaitingSessionError::Cancelled => ModelAdmissionError::Cancelled,
                WaitingSessionError::Initialize(error) => ModelAdmissionError::Initialize(error),
            });
        drop(slot);
        self.finish_admission(result)
    }

    fn finish_admission(
        &self,
        result: Result<SessionLease, ModelAdmissionError>,
    ) -> Result<InferenceLease<'_>, ModelAdmissionError> {
        match result {
            Ok(lease) => {
                self.sessions_opened.fetch_add(1, Ordering::Relaxed);
                Ok(InferenceLease {
                    lease: Some(lease),
                    manager: self,
                })
            }
            Err(error) => {
                self.reap();
                Err(error)
            }
        }
    }

    fn unload(&self) -> Result<(bool, usize, &'static str), ReloadError> {
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.reap();
        if matches!(lifecycle.state, LifecycleState::Loading) {
            return Err(ReloadError::Busy);
        }
        let unloaded = lifecycle.close_model(false);
        let (active, status) = match &lifecycle.state {
            LifecycleState::Draining(slot) => (slot.service.stats().active, "draining"),
            _ => (0, "unloaded"),
        };
        Ok((unloaded, active, status))
    }

    fn shutdown(&self) {
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.shutdown = true;
        lifecycle.close_model(false);
    }

    fn reload(&self) -> Result<ModelInfo, ReloadError> {
        {
            let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
            if lifecycle.shutdown {
                return Err(ReloadError::Closed);
            }
            // Reject overlapping transitions before touching named histories.
            // In particular, a second reload during a load from idle eviction
            // must not erase the first request's parked conversations.
            lifecycle.reap();
            if matches!(
                lifecycle.state,
                LifecycleState::Loading | LifecycleState::Draining(_)
            ) {
                return Err(ReloadError::Busy);
            }
            // Reload after automatic idle eviction can resume parked histories.
            // Explicit replacement of a resident model closes its sessions as before.
            let preserve_named = matches!(lifecycle.state, LifecycleState::Unloaded);
            lifecycle.close_model(preserve_named);
            lifecycle.reap();
            match &lifecycle.state {
                LifecycleState::Unloaded => lifecycle.state = LifecycleState::Loading,
                _ => return Err(ReloadError::Busy),
            }
        }
        // Loading is outside the lifecycle mutex; no old active sessions survive.
        let loaded = if let Some(policy) = self.context_extension {
            Model::load_with_context_extension(
                &self.weights_path,
                self.tokenizer_path.as_deref(),
                self.runtime_config.clone(),
                policy,
            )
        } else {
            match &self.tokenizer_path {
                Some(tp) => Model::load_with_tokenizer_and_registry(
                    &self.weights_path,
                    tp,
                    self.runtime_config.clone(),
                    &self.architecture_registry,
                ),
                None => Model::load_with_registry(
                    &self.weights_path,
                    self.runtime_config.clone(),
                    &self.architecture_registry,
                ),
            }
        };
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.state = LifecycleState::Unloaded;
        if lifecycle.shutdown {
            return Err(ReloadError::Closed);
        }
        let model = loaded.map_err(ReloadError::Load)?;
        let slot = Arc::new(LoadedSlot::new(model, self.capacity));
        let info = slot.info.clone();
        lifecycle.last_use = Instant::now();
        lifecycle.state = LifecycleState::Ready(slot);
        self.loads.fetch_add(1, Ordering::Relaxed);
        Ok(info)
    }
}

/// Bound, runnable HTTP inference server handle supporting graceful shutdown,
/// bounded concurrency, backpressure, cancellation, and hot model unload/reload.
#[derive(Debug)]
pub struct InferenceServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    state: Arc<ModelManagerState>,
    config: ServerConfig,
    metrics: Arc<ServerMetrics>,
    shutdown: Arc<AtomicBool>,
}

impl InferenceServer {
    /// Binds the server socket with a shared resident model and bounded private session leases.
    pub fn bind(model: Model, config: ServerConfig) -> Result<Self, RuntimeError> {
        let is_loopback = matches!(
            config.host.as_str(),
            "127.0.0.1" | "localhost" | "::1" | "[::1]"
        );
        if !is_loopback
            && config
                .api_key
                .as_deref()
                .is_none_or(|key| key.trim().is_empty())
        {
            return Err(RuntimeError::InvalidConfig(
                "binding to a non-localhost interface requires --api-key authentication".into(),
            ));
        }

        if let Some(ref key) = config.api_key
            && (key.is_empty() || key.len() > 4096 || !key.bytes().all(|b| (33..=126).contains(&b)))
        {
            return Err(RuntimeError::InvalidConfig(
                "api_key must be 1..4096 visible ASCII characters".into(),
            ));
        }

        let capacity = NonZeroUsize::new(config.max_model_sessions)
            .filter(|n| n.get() <= 16)
            .ok_or_else(|| {
                RuntimeError::InvalidConfig("max_model_sessions must be 1..=16".into())
            })?;
        if config.named_session_idle_timeout.is_zero() {
            return Err(RuntimeError::InvalidConfig(
                "named_session_idle_timeout must be positive".into(),
            ));
        }
        if config.model_idle_timeout.is_some_and(|t| t.is_zero()) {
            return Err(RuntimeError::InvalidConfig(
                "model_idle_timeout must be positive".into(),
            ));
        }
        if config.max_concurrent_connections == 0 || config.max_queued_inference == 0 {
            return Err(RuntimeError::InvalidConfig(
                "server admission limits must be nonzero".into(),
            ));
        }
        if config.read_timeout.is_zero()
            || config.write_timeout.is_zero()
            || Instant::now().checked_add(config.read_timeout).is_none()
            || Instant::now().checked_add(config.write_timeout).is_none()
        {
            return Err(RuntimeError::InvalidConfig(
                "server I/O timeouts must be positive and the read deadline representable".into(),
            ));
        }
        let addr_str = if config.host.contains(':') && !config.host.starts_with('[') {
            format!("[{}]:{}", config.host, config.port)
        } else {
            format!("{}:{}", config.host, config.port)
        };
        let listener = TcpListener::bind(&addr_str)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        if !local_addr.ip().is_loopback()
            && config
                .api_key
                .as_deref()
                .is_none_or(|key| key.trim().is_empty())
        {
            return Err(RuntimeError::InvalidConfig(
                "non-loopback listener requires API key".into(),
            ));
        }
        let state = Arc::new(ModelManagerState::new(model, capacity));

        Ok(Self {
            listener,
            local_addr,
            state,
            config,
            metrics: Arc::new(ServerMetrics::default()),
            shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Returns bound local socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns a shutdown handle that stops the accept loop gracefully and cancels active generations.
    #[must_use]
    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    /// Runs the accept loop until `shutdown` is signaled.
    pub fn serve_forever(&self) -> Result<(), RuntimeError> {
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
        let mut last_named_sweep = Instant::now();
        while !self.shutdown.load(Ordering::Acquire) {
            let now = Instant::now();
            if now.duration_since(last_named_sweep) >= Duration::from_millis(250) {
                self.state
                    .park_idle_named_sessions(now, self.config.named_session_idle_timeout);
                last_named_sweep = now;
            }
            if let Some(timeout) = self.config.model_idle_timeout {
                self.state.evict_if_idle(timeout);
            }
            let mut index = 0;
            while index < workers.len() {
                if workers[index].is_finished() {
                    let _ = workers.swap_remove(index).join();
                } else {
                    index += 1;
                }
            }
            match self.listener.accept() {
                Ok((mut stream, _peer)) => {
                    if stream.set_nonblocking(false).is_err()
                        || stream
                            .set_read_timeout(Some(self.config.read_timeout))
                            .is_err()
                        || stream
                            .set_write_timeout(Some(self.config.write_timeout))
                            .is_err()
                    {
                        // Do not admit a worker without its socket bounds.
                        continue;
                    }

                    // Reserve before spawning; a burst cannot create unbounded workers.
                    let Some(permit) = ConnectionPermit::try_acquire(
                        &self.metrics,
                        self.config.max_concurrent_connections,
                    ) else {
                        self.metrics
                            .requests_rejected_backpressure
                            .fetch_add(1, Ordering::Relaxed);
                        let _ = write_error_response(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "server busy: maximum concurrent connection limit reached",
                            "server_error",
                            "server_overloaded",
                        );
                        continue;
                    };

                    let state = Arc::clone(&self.state);
                    let cfg = self.config.clone();
                    let metrics = Arc::clone(&self.metrics);
                    let shutdown = Arc::clone(&self.shutdown);
                    workers.push(std::thread::spawn(move || {
                        let _permit = permit;
                        handle_connection(stream, &state, &cfg, &metrics, &shutdown);
                    }));
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        self.state.shutdown();
        // Existing workers have bounded socket timeouts and cooperative cancellation.
        // Do not return until their session leases and connection permits have dropped.
        for worker in workers {
            let _ = worker.join();
        }
        Ok(())
    }
}

fn handle_connection(
    mut stream: TcpStream,
    state: &ModelManagerState,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    shutdown: &AtomicBool,
) {
    metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    let result = process_http_request(&mut stream, state, cfg, metrics, shutdown);
    if result.is_err() {
        metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
    }
}

/// Explicit local protocol extension; OpenAI-compatible requests without
/// either header retain immediate admission and the existing schema.
#[derive(Clone, Copy, Debug, Default)]
struct QueueOptions {
    priority: Option<SessionPriority>,
    timeout: Option<Duration>,
}

impl QueueOptions {
    fn header(&mut self, name: &str, value: &str) -> bool {
        match name {
            "x-ns-priority" if self.priority.is_none() => {
                self.priority = match value {
                    "ide" => Some(SessionPriority::IdeAutocomplete),
                    "chat" => Some(SessionPriority::InteractiveChat),
                    "agent" => Some(SessionPriority::Agent),
                    "background" => Some(SessionPriority::Background),
                    "batch" => Some(SessionPriority::Batch),
                    _ => return false,
                };
                true
            }
            "x-ns-queue-timeout-ms" if self.timeout.is_none() => {
                let Ok(ms) = value.parse::<u64>() else {
                    return false;
                };
                if !(1..=30_000).contains(&ms) {
                    return false;
                }
                self.timeout = Some(Duration::from_millis(ms));
                true
            }
            _ => false,
        }
    }
}

// A local HTTP/1.1 endpoint, not a forward proxy. The framing rules are
// intentionally strict; see RFC 9112 sections 3, 5 and 6.
const HTTP_LINE_LIMIT: usize = 8192;
const HTTP_HEADER_LIMIT: usize = 65_536;
const HTTP_HEADER_COUNT: usize = 128;

#[derive(Clone, Copy)]
struct HttpInputError {
    status: u16,
    reason: &'static str,
    message: &'static str,
    code: &'static str,
}

impl HttpInputError {
    const fn new(
        status: u16,
        reason: &'static str,
        message: &'static str,
        code: &'static str,
    ) -> Self {
        Self {
            status,
            reason,
            message,
            code,
        }
    }

    const fn malformed_request(message: &'static str) -> Self {
        Self::new(400, "Bad Request", message, "malformed_request")
    }

    const fn malformed_headers(message: &'static str) -> Self {
        Self::new(400, "Bad Request", message, "malformed_headers")
    }

    const fn timeout() -> Self {
        Self::new(
            408,
            "Request Timeout",
            "HTTP request read deadline expired",
            "request_timeout",
        )
    }

    const fn too_large() -> Self {
        Self::new(
            413,
            "Payload Too Large",
            "request body exceeds max_body_bytes",
            "payload_too_large",
        )
    }

    fn read_failure(error: &std::io::Error, malformed: Self) -> Self {
        if matches!(
            error.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ) {
            Self::timeout()
        } else {
            malformed
        }
    }

    fn send(self, stream: &mut TcpStream) -> Result<(), ()> {
        let kind = if self.code == "origin_forbidden" || self.code == "host_forbidden" {
            "authentication_error"
        } else {
            "invalid_request_error"
        };
        let sent = write_error_response(
            stream,
            self.status,
            self.reason,
            self.message,
            kind,
            self.code,
        );
        if self.status == 408 && sent.is_ok() {
            close_timed_out_http(stream);
        }
        Err(())
    }
}

/// Queue FIN after the complete timeout response, then briefly discard in-flight
/// input. Immediately dropping a socket with unread bytes can cause a TCP reset
/// and truncate even a successfully written response. The expired request is
/// never parsed or resumed; this is a separately bounded transport cleanup.
fn close_timed_out_http(stream: &mut TcpStream) {
    if stream.shutdown(std::net::Shutdown::Write).is_err() {
        return;
    }
    let deadline = Instant::now() + Duration::from_millis(250);
    let mut budget = 64 * 1024;
    let mut scratch = [0u8; 4096];
    while budget > 0 {
        let left = deadline.saturating_duration_since(Instant::now());
        if left < Duration::from_millis(1) || stream.set_read_timeout(Some(left)).is_err() {
            break;
        }
        let limit = budget.min(scratch.len());
        match stream.read(&mut scratch[..limit]) {
            Ok(0) => break,
            Ok(n) => budget -= n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// One monotonic deadline for the complete request head and declared body.
/// A client cannot renew it by delivering a byte just before each socket timeout.
struct HttpDeadlineReader {
    socket: TcpStream,
    deadline: Instant,
}

impl HttpDeadlineReader {
    fn remaining(&self) -> std::io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|left| !left.is_zero())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::TimedOut, "HTTP read deadline"))
    }
}

impl Read for HttpDeadlineReader {
    fn read(&mut self, data: &mut [u8]) -> std::io::Result<usize> {
        let left = self.remaining()?;
        self.socket
            .set_read_timeout(Some(left.max(Duration::from_millis(1))))?;
        let n = self.socket.read(data)?;
        self.remaining()?;
        Ok(n)
    }
}

fn http_line(
    reader: &mut BufReader<HttpDeadlineReader>,
    malformed: HttpInputError,
) -> Result<(String, usize), HttpInputError> {
    reader
        .get_ref()
        .remaining()
        .map_err(|_| HttpInputError::timeout())?;
    let mut line = String::new();
    let n = (&mut *reader)
        .take((HTTP_LINE_LIMIT + 1) as u64)
        .read_line(&mut line)
        .map_err(|e| HttpInputError::read_failure(&e, malformed))?;
    // BufReader can serve already-buffered data without an underlying read.
    reader
        .get_ref()
        .remaining()
        .map_err(|_| HttpInputError::timeout())?;
    Ok((line, n))
}

fn http_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

struct HttpRequestHead {
    method: String,
    target: String,
    host: String,
    content_length: usize,
    auth_header: Option<String>,
    origin: Option<String>,
    queue_options: QueueOptions,
}

fn read_http_head(
    reader: &mut BufReader<HttpDeadlineReader>,
    max_body_bytes: usize,
) -> Result<Option<HttpRequestHead>, HttpInputError> {
    let bad_line = HttpInputError::malformed_request("malformed HTTP request line");
    let (line, n) = http_line(reader, bad_line)?;
    if n == 0 {
        return Ok(None); // clean disconnect before any request
    }
    if n > HTTP_LINE_LIMIT {
        return Err(HttpInputError::new(
            414,
            "URI Too Long",
            "request line exceeds 8 KiB",
            "request_line_too_long",
        ));
    }
    let line = line.strip_suffix("\r\n").ok_or(bad_line)?;
    let mut fields = line.split(' ');
    let method = fields
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(http_token))
        .ok_or(bad_line)?;
    let target = fields
        .next()
        .filter(|s| {
            s.starts_with('/')
                && !s.starts_with("//")
                && s.bytes()
                    .all(|b| (0x21..=0x7e).contains(&b) && !matches!(b, b'#' | b'\\'))
        })
        .ok_or(bad_line)?;
    let version = fields
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_graphic()))
        .ok_or(bad_line)?;
    if fields.next().is_some() {
        return Err(bad_line);
    }
    if version != "HTTP/1.1" {
        return Err(if version.starts_with("HTTP/") {
            HttpInputError::new(
                505,
                "HTTP Version Not Supported",
                "only HTTP/1.1 is supported",
                "http_version_not_supported",
            )
        } else {
            bad_line
        });
    }

    let mut host = None;
    let mut length = None;
    let mut auth_header = None;
    let mut origin = None;
    let mut queue_options = QueueOptions::default();
    let mut content_type_seen = false;
    let mut content_encoding_seen = false;
    let mut header_count = 0usize;
    let mut header_bytes = 0usize;
    let bad_header = HttpInputError::malformed_headers("malformed HTTP header");
    loop {
        let (line, n) = http_line(reader, bad_header)?;
        if n == 0 {
            return Err(HttpInputError::malformed_headers("incomplete HTTP headers"));
        }
        if line == "\r\n" {
            break;
        }
        header_count += 1;
        header_bytes += n;
        if n > HTTP_LINE_LIMIT
            || header_count > HTTP_HEADER_COUNT
            || header_bytes > HTTP_HEADER_LIMIT
        {
            return Err(HttpInputError::new(
                431,
                "Headers Too Large",
                "HTTP header limits exceeded",
                "headers_too_large",
            ));
        }
        let line = line.strip_suffix("\r\n").ok_or(bad_header)?;
        let (k, v) = line.split_once(':').ok_or(bad_header)?;
        if k.is_empty()
            || !k.bytes().all(http_token)
            || v.chars().any(|c| c.is_control() && c != '\t')
        {
            return Err(bad_header);
        }
        let name = k.to_ascii_lowercase();
        let value = v.trim_matches([' ', '\t']);
        match name.as_str() {
            "host" if host.is_none() => host = Some(value.to_owned()),
            "authorization" if auth_header.is_none() => auth_header = Some(value.to_owned()),
            "content-length" if length.is_none() => {
                if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(HttpInputError::malformed_headers("invalid Content-Length"));
                }
                let n = value
                    .parse::<usize>()
                    .map_err(|_| HttpInputError::too_large())?;
                if n > max_body_bytes {
                    return Err(HttpInputError::too_large());
                }
                length = Some(n);
            }
            "content-type" if !content_type_seen => content_type_seen = true,
            "content-encoding" if !content_encoding_seen => {
                if !value.eq_ignore_ascii_case("identity") {
                    return Err(HttpInputError::new(
                        415,
                        "Unsupported Media Type",
                        "compressed request bodies are not supported",
                        "unsupported_content_encoding",
                    ));
                }
                content_encoding_seen = true;
            }
            "host" | "authorization" | "content-length" | "content-type" | "content-encoding" => {
                return Err(HttpInputError::malformed_headers(
                    "duplicate singleton HTTP header",
                ));
            }
            "origin" if origin.is_none() => origin = Some(value.to_owned()),
            "origin" => {
                return Err(HttpInputError::new(
                    403,
                    "Forbidden",
                    "multiple browser origins",
                    "origin_forbidden",
                ));
            }
            "transfer-encoding" => {
                return Err(HttpInputError::new(
                    400,
                    "Bad Request",
                    "Transfer-Encoding is not supported",
                    "unsupported_transfer_encoding",
                ));
            }
            "expect" => {
                return Err(HttpInputError::new(
                    417,
                    "Expectation Failed",
                    "request expectations are not supported",
                    "unsupported_expectation",
                ));
            }
            "upgrade" => {
                return Err(HttpInputError::new(
                    400,
                    "Bad Request",
                    "protocol upgrades are not supported",
                    "unsupported_upgrade",
                ));
            }
            "x-ns-priority" | "x-ns-queue-timeout-ms" if !queue_options.header(&name, value) => {
                return Err(HttpInputError::new(
                    400,
                    "Bad Request",
                    "invalid or repeated queue header",
                    "invalid_queue_options",
                ));
            }
            _ => {}
        }
    }
    let host = host.ok_or(HttpInputError::malformed_headers("missing Host"))?;
    Ok(Some(HttpRequestHead {
        method: method.to_owned(),
        target: target.to_owned(),
        host,
        content_length: length.unwrap_or_default(),
        auth_header,
        origin,
        queue_options,
    }))
}

fn process_http_request(
    stream: &mut TcpStream,
    state: &ModelManagerState,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    shutdown: &AtomicBool,
) -> Result<(), ()> {
    let deadline = Instant::now().checked_add(cfg.read_timeout).ok_or(())?;
    let mut reader = BufReader::new(HttpDeadlineReader {
        socket: stream.try_clone().map_err(|_| ())?,
        deadline,
    });
    let head = match read_http_head(&mut reader, cfg.max_body_bytes) {
        Ok(Some(head)) => head,
        Ok(None) => return Ok(()),
        Err(error) => return error.send(stream),
    };
    let HttpRequestHead {
        method,
        target,
        host,
        content_length,
        auth_header,
        origin,
        queue_options,
    } = head;
    let method = method.as_str();
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));
    let local = stream.local_addr().map_err(|_| ())?;
    let peer = stream.peer_addr().map_err(|_| ())?;
    let Some(authority) = parse_http_authority(&host) else {
        return HttpInputError::malformed_headers("invalid Host authority").send(stream);
    };
    if !allowed_http_authority(authority, cfg, local) {
        return HttpInputError::new(
            403,
            "Forbidden",
            "Host does not name this listener",
            "host_forbidden",
        )
        .send(stream);
    }

    if queue_options.priority.is_some() && queue_options.timeout.is_none() {
        let _ = write_error_response(
            stream,
            400,
            "Bad Request",
            "X-NS-Priority requires X-NS-Queue-Timeout-Ms",
            "invalid_request_error",
            "invalid_queue_options",
        );
        return Err(());
    }

    if queue_options.timeout.is_some()
        && !matches!(
            (method, path),
            (
                "POST",
                "/v1/tasks" | "/v1/completions" | "/v1/chat/completions" | "/api/generate"
            )
        )
    {
        let _ = write_error_response(
            stream,
            400,
            "Bad Request",
            "queue headers require an inference endpoint",
            "invalid_request_error",
            "invalid_queue_options",
        );
        return Err(());
    }

    // Reject browser cross-origin access to local resources, including simple
    // POST requests. CLI and native clients normally do not send Origin.
    if let Some(origin) = origin.as_deref()
        && !allowed_origin(origin, cfg, local)
    {
        let _ = write_error_response(
            stream,
            403,
            "Forbidden",
            "foreign browser origin is not allowed",
            "authentication_error",
            "origin_forbidden",
        );
        return Err(());
    }

    // The local liveness/readiness/version exemption is not exported to
    // explicitly configured non-loopback clients.
    let local_monitor = local.ip().is_loopback()
        && peer.ip().is_loopback()
        && matches!(path, "/health" | "/ready" | "/version");
    if !local_monitor && let Some(ref expected) = cfg.api_key {
        let authorized = auth_header
            .as_deref()
            .and_then(|h| h.strip_prefix("Bearer "))
            .is_some_and(|tok| tok == expected.as_str());
        if !authorized {
            let _ = write_error_response(
                stream,
                401,
                "Unauthorized",
                "invalid or missing Bearer API key",
                "authentication_error",
                "unauthorized",
            );
            return Err(());
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0
        && let Err(error) = reader.read_exact(&mut body)
    {
        return HttpInputError::read_failure(
            &error,
            HttpInputError::new(
                400,
                "Bad Request",
                "incomplete HTTP request body",
                "incomplete_body",
            ),
        )
        .send(stream);
    }
    if reader.get_ref().remaining().is_err() {
        return HttpInputError::timeout().send(stream);
    }
    let body_str = match std::str::from_utf8(&body) {
        Ok(body) => body,
        Err(_) => {
            let _ = write_error_response(
                stream,
                400,
                "Bad Request",
                "request body is not UTF-8",
                "invalid_request_error",
                "invalid_utf8",
            );
            return Err(());
        }
    };

    match (method, path) {
        ("POST", "/v1/tokenize" | "/v1/detokenize") => {
            if !query.is_empty() {
                let _ = write_error_response(
                    stream,
                    400,
                    "Bad Request",
                    "tokenizer routes do not accept query parameters",
                    "invalid_request_error",
                    "invalid_tokenizer_request",
                );
                return Err(());
            }
            tokenization::route(stream, state, cfg, path, body_str)
        }
        (_, p)
            if method != "OPTIONS" && (p == "/v1/sessions" || p.starts_with("/v1/sessions/")) =>
        {
            named_sessions::route(stream, state, cfg, metrics, shutdown, method, p, body_str)
        }
        ("GET", "/health") | ("GET", "/ready") => {
            let pm = process_memory_info();
            let status = state.status();
            let ready = status.ready
                && !shutdown.load(Ordering::Acquire)
                && metrics.queued_inference.load(Ordering::Acquire) < cfg.max_queued_inference;
            let payload = format!(
                r#"{{"status":"{}","runtime":"neural_systems","version":"{}","model":"{}","model_loaded":{},"backend":"{}","ready":{},"active_model_sessions":{},"max_model_sessions":{},"active_requests":{},"queued_inference":{},"rss_bytes":{},"vram_bytes":{},"waiting_model_sessions":{},"model_loads_total":{},"model_sessions_opened_total":{}}}"#,
                status.name,
                env!("CARGO_PKG_VERSION"),
                json_escape(&cfg.model_alias),
                status.loaded,
                status.backend,
                ready,
                status.active,
                status.capacity,
                metrics.active_requests.load(Ordering::Relaxed),
                metrics.queued_inference.load(Ordering::Relaxed),
                pm.current_rss_bytes,
                status.vram_peak,
                status.waiting,
                status.loads,
                status.sessions_opened
            );
            let (code, reason) = if path == "/ready" && !ready {
                (503, "Service Unavailable")
            } else {
                (200, "OK")
            };
            let _ = write_json_response(stream, code, reason, &payload);
            Ok(())
        }
        ("GET", "/version") => {
            let payload = format!(
                "{{\"runtime\":\"neural_systems\",\"version\":\"{}\",\"api_version\":\"v1\",\"arch\":\"{}\",\"os\":\"{}\"}}",
                env!("CARGO_PKG_VERSION"),
                std::env::consts::ARCH,
                std::env::consts::OS,
            );
            let _ = write_json_response(stream, 200, "OK", &payload);
            Ok(())
        }
        ("GET", "/v1/models") => {
            let after = match parse_model_list_query(query) {
                Ok(after) => after,
                Err(message) => return model_query_error(stream, message),
            };
            // Read a single lifecycle-consistent snapshot. The catalog has at
            // most one visible model, so order and a valid positive limit do
            // not change the first page. A current cursor can only end it.
            let info = state.current_info();
            if after
                .as_deref()
                .is_some_and(|id| info.is_none() || id != cfg.model_alias.as_str())
            {
                return model_query_error(stream, "catalog cursor is not a visible model");
            }
            let payload = if let Some(info) = info.filter(|_| after.is_none()) {
                let id = json_escape(&cfg.model_alias);
                format!(
                    r#"{{"object":"list","data":[{}],"first_id":"{id}","last_id":"{id}","has_more":false}}"#,
                    format_model_object(&cfg.model_alias, &info, state.catalog_created)
                )
            } else {
                r#"{"object":"list","data":[],"first_id":null,"last_id":null,"has_more":false}"#
                    .to_string()
            };
            let _ = write_json_response(stream, 200, "OK", &payload);
            Ok(())
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            if !query.is_empty() {
                return model_query_error(
                    stream,
                    "model retrieval does not accept query parameters",
                );
            }
            let requested_id = p.strip_prefix("/v1/models/").unwrap_or_default();
            // Preserve existing exact raw aliases; also allow URI-escaped IDs
            // used by SDKs. Unlike query values, '+' in a path is literal.
            let matches_alias = requested_id == cfg.model_alias
                || decode_catalog_component(requested_id, false)
                    .is_ok_and(|id| id == cfg.model_alias);
            if let Some(info) = state.current_info()
                && matches_alias
            {
                let payload = format_model_object(&cfg.model_alias, &info, state.catalog_created);
                let _ = write_json_response(stream, 200, "OK", &payload);
                Ok(())
            } else {
                let _ = write_error_response(
                    stream,
                    404,
                    "Not Found",
                    &format!("model '{requested_id}' not found"),
                    "invalid_request_error",
                    "model_not_found",
                );
                Err(())
            }
        }
        ("POST", "/v1/models/unload") => match state.unload() {
            Ok((unloaded, active, status)) => {
                let payload = format!(
                    r#"{{"status":"{status}","model":"{}","was_loaded":{unloaded},"active_model_sessions":{active}}}"#,
                    json_escape(&cfg.model_alias)
                );
                let _ = write_json_response(stream, 200, "OK", &payload);
                Ok(())
            }
            Err(error) => lifecycle_error(stream, error),
        },
        ("POST", "/v1/models/reload") => match state.reload() {
            Ok(info) => {
                let payload = format!(
                    "{{\"status\":\"reloaded\",\"model\":{}}}",
                    format_model_object(&cfg.model_alias, &info, state.catalog_created)
                );
                let _ = write_json_response(stream, 200, "OK", &payload);
                Ok(())
            }
            Err(error) => lifecycle_error(stream, error),
        },
        ("GET", "/metrics") => {
            let pm = process_memory_info();
            let status = state.status();
            let model_loaded = usize::from(status.loaded);
            let vram_peak = status.vram_peak;
            let mut out = String::new();
            let _ = writeln!(out, "# TYPE ns_requests_total counter");
            let _ = writeln!(
                out,
                "ns_requests_total {}",
                metrics.requests_total.load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_requests_failed counter");
            let _ = writeln!(
                out,
                "ns_requests_failed {}",
                metrics.requests_failed.load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_requests_rejected_backpressure counter");
            let _ = writeln!(
                out,
                "ns_requests_rejected_backpressure {}",
                metrics
                    .requests_rejected_backpressure
                    .load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_requests_cancelled counter");
            let _ = writeln!(
                out,
                "ns_requests_cancelled {}",
                metrics.requests_cancelled.load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_tokens_generated_total counter");
            let _ = writeln!(
                out,
                "ns_tokens_generated_total {}",
                metrics.tokens_generated_total.load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_active_requests gauge");
            let _ = writeln!(
                out,
                "ns_active_requests {}",
                metrics.active_requests.load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_queued_inference gauge");
            let _ = writeln!(
                out,
                "ns_queued_inference {}",
                metrics.queued_inference.load(Ordering::Relaxed)
            );
            let _ = writeln!(out, "# TYPE ns_active_model_sessions gauge");
            let _ = writeln!(out, "ns_active_model_sessions {}", status.active);
            let _ = writeln!(out, "# TYPE ns_max_model_sessions gauge");
            let _ = writeln!(out, "ns_max_model_sessions {}", status.capacity);
            let _ = writeln!(out, "# TYPE ns_waiting_model_sessions gauge");
            let _ = writeln!(out, "ns_waiting_model_sessions {}", status.waiting);
            let _ = writeln!(out, "# TYPE ns_model_loads_total counter");
            let _ = writeln!(out, "ns_model_loads_total {}", status.loads);
            let _ = writeln!(out, "# TYPE ns_model_sessions_opened_total counter");
            let _ = writeln!(
                out,
                "ns_model_sessions_opened_total {}",
                status.sessions_opened
            );
            let _ = writeln!(out, "# TYPE ns_model_loaded gauge");
            let _ = writeln!(out, "ns_model_loaded {model_loaded}");
            let _ = writeln!(out, "# TYPE ns_process_rss_bytes gauge");
            let _ = writeln!(out, "ns_process_rss_bytes {}", pm.current_rss_bytes);
            let _ = writeln!(out, "# TYPE ns_process_peak_rss_bytes gauge");
            let _ = writeln!(out, "ns_process_peak_rss_bytes {}", pm.peak_rss_bytes);
            let _ = writeln!(out, "# TYPE ns_gpu_vram_peak_bytes gauge");
            let _ = writeln!(out, "ns_gpu_vram_peak_bytes {vram_peak}");
            let _ = write_text_response(stream, 200, "OK", "text/plain; version=0.0.4", &out);
            Ok(())
        }
        ("POST", "/v1/tasks") => {
            let Ok(json) = JsonValue::parse(body_str) else {
                let _ = write_error_response(
                    stream,
                    400,
                    "Bad Request",
                    "invalid JSON request body",
                    "invalid_request_error",
                    "invalid_json",
                );
                return Err(());
            };
            let task = match TaskInput::parse(&json) {
                Ok(task) => task,
                Err(message) => {
                    let _ = write_error_response(
                        stream,
                        400,
                        "Bad Request",
                        message,
                        "invalid_request_error",
                        "invalid_task",
                    );
                    return Err(());
                }
            };
            if !validate_requested_model(stream, &json, &cfg.model_alias) {
                return Err(());
            }
            serve_task(stream, state, cfg, metrics, shutdown, task, queue_options)
        }
        ("POST", "/v1/completions") | ("POST", "/api/generate") => {
            let Ok(json) = JsonValue::parse(body_str) else {
                let _ = write_error_response(
                    stream,
                    400,
                    "Bad Request",
                    "invalid JSON request body",
                    "invalid_request_error",
                    "invalid_json",
                );
                return Err(());
            };
            if !validate_requested_model(stream, &json, &cfg.model_alias) {
                return Err(());
            }
            let prompt = json
                .get("prompt")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_string();
            let stream_mode = request_stream_options(stream, &json)?;
            let gen_cfg = parse_generation_config(&json, 128);
            let mode = if path == "/api/generate" {
                PromptMode::Chat
            } else {
                PromptMode::Complete
            };
            serve_generation(
                stream,
                state,
                cfg,
                metrics,
                shutdown,
                &prompt,
                &[],
                mode,
                None,
                &gen_cfg,
                stream_mode,
                false,
                queue_options,
                &ResponseFormat::Text,
                &ToolRequest::None,
            )
        }
        ("POST", "/v1/chat/completions") => {
            let Ok(json) = JsonValue::parse(body_str) else {
                let _ = write_error_response(
                    stream,
                    400,
                    "Bad Request",
                    "invalid JSON request body",
                    "invalid_request_error",
                    "invalid_json",
                );
                return Err(());
            };
            if !structured_output::unique_request_names(body_str) {
                let _ = write_error_response(
                    stream,
                    400,
                    "Bad Request",
                    "duplicate or invalid JSON object names",
                    "invalid_request_error",
                    "invalid_json",
                );
                return Err(());
            }
            let (conversation, gen_cfg) = match parse_chat_request(&json) {
                Ok(request) => request,
                Err(error) => {
                    let _ = write_error_response(
                        stream,
                        400,
                        "Bad Request",
                        &error.message,
                        "invalid_request_error",
                        error.code,
                    );
                    return Err(());
                }
            };
            if !validate_requested_model(stream, &json, &cfg.model_alias) {
                return Err(());
            }
            let stream_mode = request_stream_options(stream, &json)?;
            serve_generation(
                stream,
                state,
                cfg,
                metrics,
                shutdown,
                &conversation.prompt,
                &conversation.prior_turns,
                PromptMode::Chat,
                conversation.system.as_deref(),
                &gen_cfg,
                stream_mode,
                true,
                queue_options,
                &conversation.response_format,
                &conversation.tool_request,
            )
        }
        ("OPTIONS", _) => {
            let resp = "HTTP/1.1 204 No Content\r\nAllow: GET, POST, DELETE, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
            Ok(())
        }
        _ => {
            let _ = write_error_response(
                stream,
                404,
                "Not Found",
                &format!("endpoint '{method} {path}' not found"),
                "invalid_request_error",
                "not_found",
            );
            Err(())
        }
    }
}

#[derive(Clone, Copy)]
enum HttpHost<'a> {
    Ip(std::net::IpAddr),
    Name(&'a str),
}

#[derive(Clone, Copy)]
struct HttpAuthority<'a> {
    host: HttpHost<'a>,
    port: Option<u16>,
}

fn parse_http_authority(value: &str) -> Option<HttpAuthority<'_>> {
    fn port(value: &str) -> Option<u16> {
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        value.parse::<u16>().ok().filter(|n| *n > 0)
    }
    let (host, explicit_port) = if let Some(rest) = value.strip_prefix('[') {
        let (ip, suffix) = rest.split_once(']')?;
        let ip = ip.parse::<std::net::Ipv6Addr>().ok()?;
        let explicit_port = if suffix.is_empty() {
            None
        } else {
            Some(port(suffix.strip_prefix(':')?)?)
        };
        (HttpHost::Ip(ip.into()), explicit_port)
    } else {
        let (name, explicit_port) = match value.split_once(':') {
            Some((name, raw)) => (name, Some(port(raw)?)),
            None => (value, None),
        };
        let host = if let Ok(ip) = name.parse::<std::net::Ipv4Addr>() {
            HttpHost::Ip(ip.into())
        } else {
            // Only literal DNS labels, without userinfo, URI escapes,
            // path/query delimiters, comma lists, or ambiguous whitespace.
            if name.is_empty()
                || name.len() > 253
                || !name.split('.').all(|label| {
                    !label.is_empty()
                        && label.len() <= 63
                        && !label.starts_with('-')
                        && !label.ends_with('-')
                        && label
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                })
            {
                return None;
            }
            HttpHost::Name(name)
        };
        (host, explicit_port)
    };
    Some(HttpAuthority {
        host,
        port: explicit_port,
    })
}

fn allowed_http_authority(
    authority: HttpAuthority<'_>,
    cfg: &ServerConfig,
    local: SocketAddr,
) -> bool {
    if authority.port.is_some_and(|port| port != local.port()) {
        return false;
    }
    if local.ip().is_loopback() {
        // A DNS-rebinding target does not become an authorized loopback
        // authority merely by resolving to the listener. Preserve the
        // explicit localhost form used by private IPC bridges and tests.
        match authority.host {
            HttpHost::Ip(ip) => ip.is_loopback(),
            HttpHost::Name(name) => name.eq_ignore_ascii_case("localhost"),
        }
    } else {
        // For an explicitly keyed remote bind, accept the actual destination
        // IP or the exact configured hostname. A wildcard is not an
        // authorization to accept arbitrary DNS authorities.
        match authority.host {
            HttpHost::Ip(ip) => ip == local.ip(),
            HttpHost::Name(name) => name.eq_ignore_ascii_case(&cfg.host),
        }
    }
}

// Existing named-session regressions also exercise the authority policy
// directly. Keep their helper tied to the same all-route implementation.
#[cfg(test)]
fn allowed_named_host(host: &str, local: SocketAddr) -> bool {
    local.ip().is_loopback()
        && parse_http_authority(host).is_some_and(|authority| {
            allowed_http_authority(authority, &ServerConfig::default(), local)
        })
}

// Origin is compared against our own configured interface and actual listener
// port, never the untrusted HTTP Host header. Wildcard binds permit non-browser
// API clients with the configured key but do not grant any foreign origin.
fn allowed_origin(origin: &str, cfg: &ServerConfig, local: SocketAddr) -> bool {
    let port = local.port();
    let host = &cfg.host;
    let origin_for = |host: &str| {
        if host.contains(':') && !host.starts_with('[') {
            format!("http://[{host}]:{port}")
        } else {
            format!("http://{host}:{port}")
        }
    };
    origin.eq_ignore_ascii_case(&origin_for(host))
        && !matches!(host.as_str(), "0.0.0.0" | "::" | "[::]")
        || local.ip().is_loopback()
            && ["127.0.0.1", "localhost", "::1"]
                .iter()
                .any(|host| origin.eq_ignore_ascii_case(&origin_for(host)))
}

fn lifecycle_error(stream: &mut TcpStream, error: ReloadError) -> Result<(), ()> {
    let (code, reason, message, tag) = match error {
        ReloadError::Busy => (
            503,
            "Service Unavailable",
            "model lifecycle transition in progress; retry after drain".to_owned(),
            "model_busy",
        ),
        ReloadError::Closed => (
            503,
            "Service Unavailable",
            "server is closing".to_owned(),
            "server_closed",
        ),
        ReloadError::Load(error) => {
            // Keep local model paths private instead of returning loader errors over HTTP.
            let _ = error;
            (
                500,
                "Internal Server Error",
                "configured model could not be reloaded".to_owned(),
                "reload_failed",
            )
        }
    };
    let _ = write_error_response(stream, code, reason, &message, "server_error", tag);
    Err(())
}

fn admit_model<'a>(
    stream: &mut TcpStream,
    state: &'a ModelManagerState,
    cfg: &ServerConfig,
    metrics: &'a ServerMetrics,
    shutdown: &AtomicBool,
    queue: QueueOptions,
    default_priority: SessionPriority,
) -> Result<(AtomicCounterGuard<'a>, InferenceLease<'a>), ()> {
    let reject = |stream: &mut TcpStream, message: &str, tag: &str| {
        metrics
            .requests_rejected_backpressure
            .fetch_add(1, Ordering::Relaxed);
        let _ = write_error_response(
            stream,
            503,
            "Service Unavailable",
            message,
            "server_error",
            tag,
        );
    };
    if shutdown.load(Ordering::Acquire) {
        reject(stream, "server is closing", "server_closed");
        return Err(());
    }
    let Some(queue_guard) =
        AtomicCounterGuard::try_acquire(&metrics.queued_inference, cfg.max_queued_inference)
    else {
        reject(
            stream,
            "inference admission limit reached; retry later",
            "queue_full",
        );
        return Err(());
    };
    let admission = if let Some(timeout) = queue.timeout {
        state.open_waiting_session(
            queue.priority.unwrap_or(default_priority),
            timeout,
            shutdown,
        )
    } else {
        state.open_session()
    };
    match admission {
        Ok(session) => Ok((queue_guard, session)),
        Err(ModelAdmissionError::Busy) => {
            reject(
                stream,
                "all model session leases are in use; retry later",
                "model_busy",
            );
            Err(())
        }
        Err(ModelAdmissionError::QueueFull) => {
            reject(stream, "model wait queue is full", "queue_full");
            Err(())
        }
        Err(ModelAdmissionError::TimedOut) => {
            reject(
                stream,
                "model session admission deadline expired",
                "queue_timeout",
            );
            Err(())
        }
        Err(ModelAdmissionError::Cancelled) => {
            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            reject(
                stream,
                "model session admission cancelled",
                "queue_cancelled",
            );
            Err(())
        }
        Err(ModelAdmissionError::Unavailable) => {
            reject(
                stream,
                "model is unloaded or draining; retry after reload",
                "model_unloaded",
            );
            Err(())
        }
        Err(ModelAdmissionError::Initialize(error)) => {
            let _ = error;
            let _ = write_error_response(
                stream,
                500,
                "Internal Server Error",
                "could not initialize a private model session",
                "server_error",
                "session_initialize_failed",
            );
            Err(())
        }
    }
}

const MAX_TASK_STEPS: usize = 16;
const MAX_TASK_CANDIDATES: usize = 8;
const MAX_TASK_STEP_TOKENS: usize = 256;
const MAX_TASK_TOTAL_TOKENS: usize = 1024;
const MAX_TASK_TEXT_BYTES: usize = 16 * 1024;
const TASK_MODEL_RESOURCE: ResourceId = ResourceId(0);

enum ExpectedAnswer {
    Integer(i64),
    Tokens(Vec<u32>),
}

struct StepInput<'a> {
    instruction: &'a str,
    include_previous: bool,
    max_tokens: usize,
    candidates: usize,
    verification: Option<ExpectedAnswer>,
}

struct TaskInput<'a> {
    steps: Vec<StepInput<'a>>,
    seed: u64,
    temperature: f32,
}

fn strict_usize(value: &JsonValue) -> Option<usize> {
    match value {
        JsonValue::Int(value) => usize::try_from(*value).ok(),
        _ => None,
    }
}

fn object_fields(value: &JsonValue, allowed: &[&str]) -> Result<(), &'static str> {
    let fields = value.as_object().ok_or("expected object")?;
    if fields.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err("unsupported task field");
    }
    Ok(())
}

impl<'a> TaskInput<'a> {
    fn parse(json: &'a JsonValue) -> Result<Self, &'static str> {
        object_fields(json, &["model", "steps", "seed", "temperature", "stream"])?;
        if json.get("model").is_some_and(|v| v.as_str().is_none()) {
            return Err("model must be an alias string");
        }
        if json
            .get("stream")
            .is_some_and(|v| v.as_bool() != Some(false))
        {
            return Err("tasks are nonstreaming");
        }
        let seed = match json.get("seed") {
            Some(JsonValue::Int(seed)) if *seed >= 0 => *seed as u64,
            Some(_) => return Err("seed must be a nonnegative integer"),
            None => 42,
        };
        let temperature = match json.get("temperature") {
            Some(v) => v
                .as_f64()
                .filter(|v| (0.0..=2.0).contains(v))
                .ok_or("temperature must be between 0 and 2")? as f32,
            None => 0.0,
        };
        let raw_steps = json
            .get("steps")
            .and_then(JsonValue::as_array)
            .filter(|steps| !steps.is_empty() && steps.len() <= MAX_TASK_STEPS)
            .ok_or("steps must contain 1..=16 objects")?;
        let mut steps = Vec::with_capacity(raw_steps.len());
        let mut reserved = 0usize;
        for (index, step) in raw_steps.iter().enumerate() {
            object_fields(
                step,
                &[
                    "instruction",
                    "include_previous",
                    "max_tokens",
                    "candidates",
                    "verification",
                ],
            )?;
            let instruction = step
                .get("instruction")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty() && s.len() <= MAX_TASK_TEXT_BYTES)
                .ok_or("instruction must be nonempty text of at most 16 KiB")?;
            let include_previous = match step.get("include_previous") {
                Some(v) => v.as_bool().ok_or("include_previous must be boolean")?,
                None => false,
            };
            if index == 0 && include_previous {
                return Err("first step cannot use previous output");
            }
            let max_tokens = step
                .get("max_tokens")
                .and_then(strict_usize)
                .filter(|n| (1..=MAX_TASK_STEP_TOKENS).contains(n))
                .ok_or("max_tokens must be integer in 1..=256")?;
            let candidates = match step.get("candidates") {
                Some(v) => strict_usize(v)
                    .filter(|n| (1..=MAX_TASK_CANDIDATES).contains(n))
                    .ok_or("candidates must be integer in 1..=8")?,
                None => 1,
            };
            reserved += max_tokens * candidates;
            if reserved > MAX_TASK_TOTAL_TOKENS {
                return Err("total candidate token budget exceeds 1024");
            }
            let verification = match step.get("verification") {
                None => None,
                Some(v) => {
                    object_fields(v, &["integer", "tokens"])?;
                    match (v.get("integer"), v.get("tokens")) {
                        (Some(JsonValue::Int(value)), None) => {
                            Some(ExpectedAnswer::Integer(*value))
                        }
                        (None, Some(v)) => {
                            let raw = v
                                .as_array()
                                .filter(|tokens| !tokens.is_empty() && tokens.len() < max_tokens)
                                .ok_or(
                                    "reference tokens must be nonempty and leave room for EOS",
                                )?;
                            let tokens = raw
                                .iter()
                                .map(|v| match v {
                                    JsonValue::Int(n) => u32::try_from(*n).ok(),
                                    _ => None,
                                })
                                .collect::<Option<Vec<_>>>()
                                .ok_or("reference token IDs must be u32 integers")?;
                            Some(ExpectedAnswer::Tokens(tokens))
                        }
                        _ => {
                            return Err(
                                "verification requires exactly one integer or tokens reference",
                            );
                        }
                    }
                }
            };
            steps.push(StepInput {
                instruction,
                include_previous,
                max_tokens,
                candidates,
                verification,
            });
        }
        Ok(Self {
            steps,
            seed,
            temperature,
        })
    }

    fn workflow(&self) -> Vec<WorkflowStep<'_>> {
        self.steps
            .iter()
            .map(|step| WorkflowStep {
                instruction: step.instruction,
                include_previous: step.include_previous,
                max_tokens: step.max_tokens,
                candidates: step.candidates,
                verification: match &step.verification {
                    Some(ExpectedAnswer::Integer(expected)) => {
                        Some(Verification::Integer(*expected))
                    }
                    Some(ExpectedAnswer::Tokens(expected)) => Some(Verification::Tokens(expected)),
                    None => None,
                },
            })
            .collect()
    }

    fn config(&self) -> WorkflowConfig {
        WorkflowConfig {
            limits: TaskLimits {
                max_steps: MAX_TASK_STEPS,
                max_total_tokens: MAX_TASK_TOTAL_TOKENS,
                max_text_bytes: MAX_TASK_TEXT_BYTES,
            },
            seed: self.seed,
            temperature: self.temperature,
            model_resource: TASK_MODEL_RESOURCE,
        }
    }

    fn permissions(&self) -> TaskPermissions {
        // Only local model generation and explicitly requested literal verification.
        // No memory, file, process, or network capability is admitted by this endpoint.
        let calls = self.steps.iter().map(|step| step.candidates as u32).sum();
        let units = self
            .steps
            .iter()
            .map(|step| (step.candidates * step.max_tokens) as u64)
            .sum();
        let max_units_per_call = self
            .steps
            .iter()
            .map(|step| step.max_tokens as u64)
            .max()
            .unwrap_or(0);
        let verified_calls = self
            .steps
            .iter()
            .filter(|step| step.verification.is_some())
            .map(|step| step.candidates as u32)
            .sum::<u32>();
        let mut grants = vec![Grant {
            scope: Scope {
                capability: Capability::Generate,
                resource: TASK_MODEL_RESOURCE,
            },
            allowance: Allowance {
                calls,
                units,
                max_units_per_call,
            },
        }];
        if verified_calls > 0 {
            grants.push(Grant {
                scope: Scope {
                    capability: Capability::Verify,
                    resource: TASK_MODEL_RESOURCE,
                },
                allowance: Allowance {
                    calls: verified_calls,
                    units: u64::from(verified_calls),
                    max_units_per_call: 1,
                },
            });
        }
        TaskPermissions::from_grants(&grants).expect("two distinct host-controlled scopes")
    }
}

// Link the runtime's cooperative cancellation token to shutdown without
// changing the public shutdown-handle type. The monitor is joined per task.
fn run_with_shutdown_monitor<T>(
    shutdown: &AtomicBool,
    cancel: &CancellationToken,
    action: impl FnOnce() -> T,
) -> T {
    struct Done<'a>(&'a AtomicBool);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let finished = AtomicBool::new(false);
    if shutdown.load(Ordering::Acquire) {
        cancel.cancel();
    }
    std::thread::scope(|scope| {
        let finished_ref = &finished;
        scope.spawn(move || {
            while !finished_ref.load(Ordering::Acquire) {
                if shutdown.load(Ordering::Acquire) {
                    cancel.cancel();
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        let _done = Done(&finished);
        action()
    })
}

fn serve_task(
    stream: &mut TcpStream,
    state: &ModelManagerState,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    shutdown: &AtomicBool,
    task: TaskInput<'_>,
    queue: QueueOptions,
) -> Result<(), ()> {
    let (_queue_guard, mut session) = admit_model(
        stream,
        state,
        cfg,
        metrics,
        shutdown,
        queue,
        SessionPriority::Agent,
    )?;
    let steps = task.workflow();
    let mut permissions = task.permissions();
    let cancel = CancellationToken::new();
    let result = run_with_shutdown_monitor(shutdown, &cancel, || {
        run_workflow(
            &mut session,
            &steps,
            task.config(),
            None,
            &mut permissions,
            &cancel,
        )
    });
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => {
            let (code, reason, message, tag) = match error {
                WorkflowError::InvalidPlan(_) | WorkflowError::Context { .. } => (
                    400,
                    "Bad Request",
                    "workflow exceeds the allowed plan or model context",
                    "invalid_task",
                ),
                WorkflowError::NoVerifiedCandidate { .. } => (
                    422,
                    "Unprocessable Entity",
                    "no generated candidate passed the requested verification",
                    "verification_failed",
                ),
                WorkflowError::Permission { .. } => (
                    403,
                    "Forbidden",
                    "workflow capability or budget denied",
                    "task_permission_denied",
                ),
                WorkflowError::Cancelled { .. } => {
                    metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                    (
                        503,
                        "Service Unavailable",
                        "workflow cancelled",
                        "task_cancelled",
                    )
                }
                _ => (
                    500,
                    "Internal Server Error",
                    "local workflow failed",
                    "task_failed",
                ),
            };
            let error_type = if code < 500 {
                "invalid_request_error"
            } else {
                "server_error"
            };
            let _ = write_error_response(stream, code, reason, message, error_type, tag);
            return Err(());
        }
    };
    metrics
        .tokens_generated_total
        .fetch_add(outcome.generated_tokens as u64, Ordering::Relaxed);
    let id = NEXT_COMPLETION_ID.fetch_add(1, Ordering::Relaxed);
    let payload = format!(
        r#"{{"id":"ns-task-{id}","object":"task","model":"{}","text":"{}","steps_completed":{},"generated_tokens":{},"selected_tokens":{},"candidates_generated":{},"verified_steps":{}}}"#,
        json_escape(&cfg.model_alias),
        json_escape(&outcome.text),
        outcome.steps_completed,
        outcome.generated_tokens,
        outcome.selected_tokens,
        outcome.candidates_generated,
        outcome.verified_steps
    );
    let _ = write_json_response(stream, 200, "OK", &payload);
    Ok(())
}

fn model_query_error(stream: &mut TcpStream, message: &str) -> Result<(), ()> {
    let _ = write_error_response(
        stream,
        400,
        "Bad Request",
        message,
        "invalid_request_error",
        "invalid_model_query",
    );
    Err(())
}

fn decode_catalog_component(value: &str, query: bool) -> Result<String, &'static str> {
    fn hex(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    let mut decoded = Vec::with_capacity(value.len());
    let mut input = value.bytes();
    while let Some(b) = input.next() {
        match b {
            b'%' => {
                let hi = input.next().and_then(hex).ok_or("invalid URI escape")?;
                let lo = input.next().and_then(hex).ok_or("invalid URI escape")?;
                decoded.push(hi * 16 + lo);
            }
            b'+' if query => decoded.push(b' '),
            _ => decoded.push(b),
        }
    }
    let value = String::from_utf8(decoded).map_err(|_| "invalid URI UTF-8")?;
    if value.chars().any(char::is_control) {
        return Err("invalid control character in URI");
    }
    Ok(value)
}

/// Validates the documented list parameters for a one-entry catalog.
/// The request-line length is already bounded by the HTTP parser.
fn parse_model_list_query(query: &str) -> Result<Option<String>, &'static str> {
    if query.is_empty() {
        return Ok(None);
    }
    let mut seen_limit = false;
    let mut seen_order = false;
    let mut after = None;
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').ok_or("expected catalog key=value")?;
        let value = decode_catalog_component(value, true)?;
        match key {
            "limit" if !seen_limit => {
                if value.is_empty()
                    || !value.bytes().all(|b| b.is_ascii_digit())
                    || !value
                        .parse::<u32>()
                        .is_ok_and(|n| (1..=10_000).contains(&n))
                {
                    return Err("catalog limit must be an integer from 1 to 10000");
                }
                seen_limit = true;
            }
            "order" if !seen_order => {
                if !matches!(value.as_str(), "asc" | "desc") {
                    return Err("catalog order must be asc or desc");
                }
                seen_order = true;
            }
            "after" if after.is_none() => {
                if value.is_empty() {
                    return Err("catalog cursor must not be empty");
                }
                after = Some(value);
            }
            _ => return Err("unknown or repeated catalog parameter"),
        }
    }
    Ok(after)
}

fn format_model_object(alias: &str, info: &ModelInfo, created: u64) -> String {
    format!(
        "{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"neural_systems\",\"created\":{created},\"shutdown_date\":null,\"architecture\":\"{}\",\"format\":\"{}\",\"params\":{},\"dtype\":\"{}\",\"context_length\":{},\"backend\":\"{}\",\"gpu_layers\":{}}}",
        json_escape(alias),
        info.config.architecture,
        json_escape(info.format),
        info.param_count,
        info.weight_dtype,
        info.config.max_seq_len,
        json_escape(info.backend_name),
        info.gpu_layers_offloaded,
    )
}

fn validate_requested_model(stream: &mut TcpStream, json: &JsonValue, loaded_alias: &str) -> bool {
    if let Some(req_model) = json.get("model").and_then(JsonValue::as_str)
        && !req_model.is_empty()
        && req_model != loaded_alias
    {
        let _ = write_error_response(
            stream,
            404,
            "Not Found",
            &format!("requested model '{req_model}' is not loaded (active: '{loaded_alias}')"),
            "invalid_request_error",
            "model_not_found",
        );
        return false;
    }
    true
}

fn parse_generation_config(json: &JsonValue, default_max_tokens: usize) -> GenerationConfig {
    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(default_max_tokens)
        .min(4096);
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f32)
        .unwrap_or(0.35);
    let seed = json.get("seed").and_then(JsonValue::as_u64).unwrap_or(42);

    let mut gen_cfg = if temperature <= 0.0 {
        GenerationConfig::greedy(max_tokens)
    } else {
        let mut g = GenerationConfig::chat();
        g.max_tokens = max_tokens;
        g.temperature = temperature;
        g
    };
    if let Some(top_k) = json.get("top_k").and_then(JsonValue::as_usize) {
        gen_cfg.top_k = top_k;
    }
    if let Some(top_p) = json.get("top_p").and_then(JsonValue::as_f32) {
        gen_cfg.top_p = top_p;
    }
    if let Some(min_p) = json.get("min_p").and_then(JsonValue::as_f32) {
        gen_cfg.min_p = min_p;
    }
    if let Some(rp) = json.get("repetition_penalty").and_then(JsonValue::as_f32) {
        gen_cfg.repetition_penalty = rp;
    }
    if let Some(fp) = json.get("frequency_penalty").and_then(JsonValue::as_f32) {
        gen_cfg.frequency_penalty = fp;
    }
    if let Some(pp) = json.get("presence_penalty").and_then(JsonValue::as_f32) {
        gen_cfg.presence_penalty = pp;
    }
    if let Some(stop_val) = json.get("stop") {
        gen_cfg.stop_sequences.clear();
        if let Some(s) = stop_val.as_str() {
            if !s.is_empty() {
                gen_cfg.stop_sequences.push(s.to_string());
            }
        } else if let Some(arr) = stop_val.as_array() {
            for item in arr {
                if let Some(s) = item.as_str()
                    && !s.is_empty()
                {
                    gen_cfg.stop_sequences.push(s.to_string());
                }
            }
        }
    }
    gen_cfg.seed = seed;
    gen_cfg
}

#[derive(Clone, Copy, Default)]
struct StreamOptions {
    enabled: bool,
    include_usage: bool,
}

impl StreamOptions {
    fn parse(json: &JsonValue) -> Result<Self, &'static str> {
        let enabled = match json.get("stream") {
            None | Some(JsonValue::Null) => false,
            Some(JsonValue::Bool(b)) => *b,
            _ => return Err("stream must be a boolean"),
        };
        let include_usage = match json.get("stream_options") {
            None | Some(JsonValue::Null) => false,
            Some(JsonValue::Object(opts)) if enabled => match opts.get("include_usage") {
                None => false,
                Some(JsonValue::Bool(b)) => *b,
                _ => return Err("stream_options.include_usage must be a boolean"),
            },
            Some(JsonValue::Object(_)) => return Err("stream_options requires stream=true"),
            _ => return Err("stream_options must be an object"),
        };
        Ok(Self {
            enabled,
            include_usage,
        })
    }
}

fn request_stream_options(stream: &mut TcpStream, json: &JsonValue) -> Result<StreamOptions, ()> {
    StreamOptions::parse(json).map_err(|message| {
        let _ = write_error_response(
            stream,
            400,
            "Bad Request",
            message,
            "invalid_request_error",
            "invalid_stream_options",
        );
    })
}

/// One SSE message. Any model text in the caller's payload is JSON-escaped.
fn sse_frame(writer: &mut impl Write, payload: &str) -> std::io::Result<()> {
    write!(writer, "data: {payload}\n\n")?;
    writer.flush()
}

static NEXT_COMPLETION_ID: AtomicU64 = AtomicU64::new(1);

#[allow(clippy::too_many_arguments)]
fn serve_generation(
    stream: &mut TcpStream,
    state: &ModelManagerState,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    shutdown: &AtomicBool,
    prompt: &str,
    prior_turns: &[(String, String)],
    mode: PromptMode,
    system: Option<&str>,
    gen_cfg: &GenerationConfig,
    stream_options: StreamOptions,
    is_chat: bool,
    queue: QueueOptions,
    response_format: &ResponseFormat,
    tool_request: &ToolRequest,
) -> Result<(), ()> {
    if (response_format.structured() || tool_request.active()) && stream_options.enabled {
        let _ = write_error_response(
            stream,
            400,
            "Bad Request",
            "structured output post-validation requires non-stream generation",
            "invalid_request_error",
            "unsupported_feature",
        );
        return Err(());
    }
    let priority = match mode {
        PromptMode::Complete => SessionPriority::IdeAutocomplete,
        _ => SessionPriority::InteractiveChat,
    };
    let (_queue_guard, mut session) =
        admit_model(stream, state, cfg, metrics, shutdown, queue, priority)?;
    if tool_request.active() {
        // The entire supplied tool history and result must fit the actual
        // tokenizer/context alongside the output reserve. Never silently trim
        // the prior validated call or its explanation in a continuation.
        let (full, _) =
            session
                .model()
                .tokenizer()
                .build_chat_prompt(system, prior_turns, prompt, usize::MAX);
        if full
            .len()
            .checked_add(gen_cfg.max_tokens)
            .is_none_or(|n| n > session.max_context())
        {
            let _ = write_error_response(
                stream,
                400,
                "Bad Request",
                "tool transcript and completion reserve exceed active model context",
                "invalid_request_error",
                "context_length_exceeded",
            );
            return Err(());
        }
    }
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let sequence = NEXT_COMPLETION_ID.fetch_add(1, Ordering::Relaxed);
    let id = format!("ns-{created}-{sequence}");
    let cancel = CancellationToken::new();

    if !prior_turns.is_empty() {
        session.set_turns(prior_turns.to_vec());
    }

    if stream_options.enabled {
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
            return Err(());
        }
        let _ = stream.flush();

        let object = if is_chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        let prefix = format!(
            r#"{{"id":"{id}","object":"{object}","created":{created},"model":"{}","#,
            json_escape(&cfg.model_alias),
        );
        let usage_null = if stream_options.include_usage {
            r#","usage":null"#
        } else {
            ""
        };
        if is_chat {
            let role = format!(
                r#"{prefix}"choices":[{{"index":0,"delta":{{"role":"assistant","content":""}},"finish_reason":null}}]{usage_null}}}"#
            );
            if sse_frame(stream, &role).is_err() {
                metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                return Err(());
            }
        }

        let mut disconnected = false;
        let res = session.generate_with_options(
            prompt,
            mode,
            system,
            "",
            gen_cfg,
            Some(&cancel),
            |chunk| {
                if shutdown.load(Ordering::Acquire) {
                    cancel.cancel();
                    return false;
                }
                let chunk = json_escape(chunk);
                let choice = if is_chat {
                    format!(r#"{{"index":0,"delta":{{"content":"{chunk}"}},"finish_reason":null}}"#)
                } else {
                    format!(r#"{{"index":0,"text":"{chunk}","finish_reason":null}}"#)
                };
                let data = format!(r#"{prefix}"choices":[{choice}]{usage_null}}}"#);
                if sse_frame(stream, &data).is_err() {
                    disconnected = true;
                    cancel.cancel();
                    return false;
                }
                true
            },
        );

        if disconnected || cancel.is_cancelled() {
            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }

        match res {
            Ok(out) => {
                metrics
                    .tokens_generated_total
                    .fetch_add(out.stats.generated_tokens as u64, Ordering::Relaxed);
                if !disconnected {
                    let finish_reason = if out.eos_stopped {
                        "stop"
                    } else if out.cancelled {
                        "cancelled"
                    } else {
                        "length"
                    };
                    let field = if is_chat {
                        r#""delta":{}"#
                    } else {
                        r#""text":"""#
                    };
                    let end = format!(
                        r#"{prefix}"choices":[{{"index":0,{field},"finish_reason":"{finish_reason}"}}]{usage_null}}}"#
                    );
                    let mut send_tail = || -> std::io::Result<()> {
                        sse_frame(stream, &end)?;
                        if stream_options.include_usage {
                            let p = out.stats.prompt_tokens;
                            let c = out.stats.generated_tokens;
                            let usage = format!(
                                r#"{prefix}"choices":[],"usage":{{"prompt_tokens":{p},"completion_tokens":{c},"total_tokens":{}}}}}"#,
                                p.saturating_add(c)
                            );
                            sse_frame(stream, &usage)?;
                        }
                        sse_frame(stream, "[DONE]")
                    };
                    if send_tail().is_err() {
                        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
                        return Err(());
                    }
                }
                Ok(())
            }
            Err(error) => {
                if !disconnected {
                    // HTTP status is already committed: send a structured error on the stream.
                    let message = json_escape(&error.to_string());
                    let event = format!(
                        r#"{{"error":{{"message":"{message}","type":"server_error","code":"generation_failed"}}}}"#
                    );
                    if sse_frame(stream, &event).is_ok() {
                        let _ = sse_frame(stream, "[DONE]");
                    }
                }
                Err(())
            }
        }
    } else {
        let res =
            session.generate_with_options(prompt, mode, system, "", gen_cfg, Some(&cancel), |_| {
                if shutdown.load(Ordering::Acquire) {
                    cancel.cancel();
                    return false;
                }
                true
            });
        let res = match res {
            Ok(r) => r,
            Err(e) => {
                let _ = write_error_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("generation error: {e}"),
                    "server_error",
                    "generation_failed",
                );
                return Err(());
            }
        };
        if res.cancelled {
            metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }
        metrics
            .tokens_generated_total
            .fetch_add(res.stats.generated_tokens as u64, Ordering::Relaxed);
        if response_format.structured() && (res.cancelled || !response_format.accepts(&res.text)) {
            // Validate the actual entire native output before writing a
            // successful JSON envelope. Invalid/cancelled text is never
            // returned, rewritten, repaired or silently substituted.
            let _ = write_error_response(
                stream,
                422,
                "Unprocessable Content",
                "generated output did not satisfy the requested structured response format",
                "invalid_response_error",
                "structured_output_invalid",
            );
            return Err(());
        }
        if matches!(tool_request, ToolRequest::Propose(_)) {
            let proposal = if res.cancelled {
                None
            } else {
                tool_request.proposal(&res.text).ok().flatten()
            };
            let Some(proposal) = proposal else {
                let _ = write_error_response(
                    stream,
                    422,
                    "Unprocessable Content",
                    "generated output did not satisfy the requested typed tool proposal",
                    "invalid_response_error",
                    "tool_proposal_invalid",
                );
                return Err(());
            };
            // The ID correlates the client's subsequent tool result; it is
            // not an authorization token. No function is executed here.
            let payload = format!(
                r#"{{"id":"{id}","object":"chat.completion","created":{created},"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":null,"tool_calls":[{{"id":"call_{id}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}]}},"finish_reason":"tool_calls"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}},"ns_stats":{{"ttft_ms":{:.2},"prefill_tok_per_sec":{:.2},"decode_tok_per_sec":{:.2},"peak_vram_bytes":{}}}}}"#,
                json_escape(&cfg.model_alias),
                json_escape(&proposal.name),
                json_escape(&proposal.arguments),
                res.stats.prompt_tokens,
                res.stats.generated_tokens,
                res.stats.prompt_tokens + res.stats.generated_tokens,
                res.stats.ttft_ms,
                res.stats.prefill_tok_per_sec,
                res.stats.decode_tok_per_sec,
                res.stats.peak_vram_bytes,
            );
            return write_json_response(stream, 200, "OK", &payload).map_err(|_| ());
        }
        let finish_reason = if res.eos_stopped {
            "stop"
        } else if res.cancelled {
            "cancelled"
        } else {
            "length"
        };
        let payload = if is_chat {
            format!(
                "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"ns_stats\":{{\"ttft_ms\":{:.2},\"prefill_tok_per_sec\":{:.2},\"decode_tok_per_sec\":{:.2},\"peak_vram_bytes\":{}}}}}",
                json_escape(&cfg.model_alias),
                json_escape(&res.text),
                res.stats.prompt_tokens,
                res.stats.generated_tokens,
                res.stats.prompt_tokens + res.stats.generated_tokens,
                res.stats.ttft_ms,
                res.stats.prefill_tok_per_sec,
                res.stats.decode_tok_per_sec,
                res.stats.peak_vram_bytes,
            )
        } else {
            format!(
                "{{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"ns_stats\":{{\"ttft_ms\":{:.2},\"prefill_tok_per_sec\":{:.2},\"decode_tok_per_sec\":{:.2},\"peak_vram_bytes\":{}}}}}",
                json_escape(&cfg.model_alias),
                json_escape(&res.text),
                res.stats.prompt_tokens,
                res.stats.generated_tokens,
                res.stats.prompt_tokens + res.stats.generated_tokens,
                res.stats.ttft_ms,
                res.stats.prefill_tok_per_sec,
                res.stats.decode_tok_per_sec,
                res.stats.peak_vram_bytes,
            )
        };
        let _ = write_json_response(stream, 200, "OK", &payload);
        Ok(())
    }
}

fn write_error_response(
    stream: &mut TcpStream,
    code: u16,
    status: &str,
    message: &str,
    err_type: &str,
    err_code: &str,
) -> std::io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":\"{}\"}}}}",
        json_escape(message),
        json_escape(err_type),
        json_escape(err_code),
    );
    write_json_response(stream, code, status, &body)
}

fn write_json_response(
    stream: &mut TcpStream,
    code: u16,
    status: &str,
    body: &str,
) -> std::io::Result<()> {
    write_text_response(stream, code, status, "application/json", body)
}

fn write_text_response(
    stream: &mut TcpStream,
    code: u16,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {code} {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

const MAX_CHAT_MESSAGES: usize = 128;
const MAX_CHAT_CONTENT_BYTES: usize = 64 * 1024;
const MAX_CHAT_TEXT_BYTES: usize = 256 * 1024;
const MAX_CHAT_TOKENS: i64 = 4096;

#[derive(Debug)]
struct ChatValidationError {
    message: String,
    code: &'static str,
}

impl ChatValidationError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: "invalid_chat_request",
        }
    }
    fn unsupported(field: &str) -> Self {
        // Bound and JSON-escape request-controlled field names in the error writer.
        let field: String = field.chars().take(64).collect();
        Self {
            message: format!("unsupported chat parameter or feature: {field}"),
            code: "unsupported_chat_parameter",
        }
    }
}

#[derive(Debug)]
struct ChatConversation {
    system: Option<String>,
    prior_turns: Vec<(String, String)>,
    prompt: String,
    response_format: ResponseFormat,
    tool_request: ToolRequest,
}

fn optional_chat_number(
    json: &JsonValue,
    key: &str,
    min: f64,
    max: f64,
) -> Result<Option<f64>, ChatValidationError> {
    match json.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite() && *v >= min && *v <= max)
            .map(Some)
            .ok_or_else(|| {
                ChatValidationError::invalid(format!(
                    "{key} must be a finite number in {min}..={max}"
                ))
            }),
    }
}

fn optional_chat_int(
    json: &JsonValue,
    key: &str,
    min: i64,
    max: i64,
) -> Result<Option<i64>, ChatValidationError> {
    match json.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Int(i)) if *i >= min && *i <= max => Ok(Some(*i)),
        _ => Err(ChatValidationError::invalid(format!(
            "{key} must be an integer in {min}..={max}"
        ))),
    }
}

/// Validate text-only Chat Completions before allocating a model session. Native
/// completion/generate/task contracts retain their own existing parsing.
fn parse_chat_request(
    json: &JsonValue,
) -> Result<(ChatConversation, GenerationConfig), ChatValidationError> {
    let map = json
        .as_object()
        .ok_or_else(|| ChatValidationError::invalid("chat body must be an object"))?;
    // Omitted model retains the native single-resident-model convenience.
    // A specified model must be a valid alias string, later checked for existence.
    if let Some(model) = map.get("model")
        && !model
            .as_str()
            .is_some_and(|s| !s.trim().is_empty() && s.len() <= 1024)
    {
        return Err(ChatValidationError::invalid(
            "model must be a nonempty string, at most 1024 bytes",
        ));
    }
    for (field, value) in map {
        match field.as_str() {
            "model"
            | "messages"
            | "max_tokens"
            | "max_completion_tokens"
            | "temperature"
            | "top_k"
            | "top_p"
            | "min_p"
            | "repetition_penalty"
            | "frequency_penalty"
            | "presence_penalty"
            | "seed"
            | "stop"
            | "stream" => {}
            "n" if matches!(value, JsonValue::Null | JsonValue::Int(1)) => {}
            "tools" | "tool_choice" => {} // bounded typed protocol validated below
            "logprobs" | "store" | "parallel_tool_calls"
                if matches!(value, JsonValue::Null | JsonValue::Bool(false)) => {}
            "top_logprobs" if matches!(value, JsonValue::Null | JsonValue::Int(0)) => {}
            "response_format" => {} // bounded structured policy validated below
            "stream_options" => {
                if let Some(options) = value.as_object() {
                    for (key, option) in options {
                        match key.as_str() {
                            "include_usage" => {} // existing StreamOptions checks boolean
                            "include_obfuscation" if matches!(option, JsonValue::Bool(false)) => {}
                            _ => {
                                return Err(ChatValidationError::unsupported(&format!(
                                    "stream_options.{key}"
                                )));
                            }
                        }
                    }
                }
            }
            _ => return Err(ChatValidationError::unsupported(field)),
        }
    }

    let legacy = optional_chat_int(json, "max_tokens", 1, MAX_CHAT_TOKENS)?;
    let modern = optional_chat_int(json, "max_completion_tokens", 1, MAX_CHAT_TOKENS)?;
    if let (Some(a), Some(b)) = (legacy, modern)
        && a != b
    {
        return Err(ChatValidationError::invalid(
            "max_tokens and max_completion_tokens conflict",
        ));
    }
    optional_chat_number(json, "temperature", 0.0, 2.0)?;
    optional_chat_number(json, "top_p", 0.0, 1.0)?;
    optional_chat_number(json, "min_p", 0.0, 1.0)?;
    optional_chat_number(json, "repetition_penalty", 0.1, 10.0)?;
    optional_chat_number(json, "frequency_penalty", -2.0, 2.0)?;
    optional_chat_number(json, "presence_penalty", -2.0, 2.0)?;
    optional_chat_int(json, "top_k", 0, 1_000_000)?;
    optional_chat_int(json, "seed", 0, i64::MAX)?;

    if let Some(stop) = json.get("stop") {
        let valid = |v: &JsonValue| v.as_str().is_some_and(|s| !s.is_empty() && s.len() <= 256);
        if !matches!(stop, JsonValue::Null)
            && !valid(stop)
            && !stop
                .as_array()
                .is_some_and(|items| items.len() <= 4 && items.iter().all(valid))
        {
            return Err(ChatValidationError::invalid(
                "stop must be a nonempty string or up to four strings, each at most 256 bytes",
            ));
        }
    }

    let tool_request = ToolRequest::parse(json).map_err(ChatValidationError::invalid)?;
    let response_format =
        ResponseFormat::parse(json.get("response_format")).map_err(ChatValidationError::invalid)?;
    if tool_request.active() && response_format.structured() {
        return Err(ChatValidationError::unsupported(
            "combined structured output and tool protocol",
        ));
    }
    let mut conversation = if let ToolRequest::Continue(c) = &tool_request {
        // Prefix must still meet the ordinary text chat role ordering and
        // content bounds, with the original user request as its last message.
        // Exactly one terminal assistant tool-call/result pair is supported.
        let original = json
            .get("messages")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| ChatValidationError::invalid("missing tool transcript"))?;
        let prefix = JsonValue::Object(std::collections::BTreeMap::from([(
            "messages".into(),
            JsonValue::Array(original[..c.prefix_len].to_vec()),
        )]));
        let mut conversation = extract_chat_conversation(&prefix)?;
        let bytes = conversation.system.as_ref().map_or(0, String::len)
            + conversation
                .prior_turns
                .iter()
                .map(|(u, a)| u.len() + a.len())
                .sum::<usize>()
            + conversation.prompt.len()
            + c.assistant_text.len()
            + c.user_data.len();
        if bytes > MAX_CHAT_TEXT_BYTES
            || c.assistant_text.len() > MAX_CHAT_CONTENT_BYTES
            || c.user_data.len() > MAX_CHAT_CONTENT_BYTES
        {
            return Err(ChatValidationError::invalid(
                "framed tool transcript exceeds chat byte budget",
            ));
        }
        conversation.prior_turns.push((
            std::mem::take(&mut conversation.prompt),
            c.assistant_text.clone(),
        ));
        conversation.prompt = c.user_data.clone();
        conversation
    } else {
        extract_chat_conversation(json)?
    };
    if response_format.structured() || tool_request.active() {
        if matches!(json.get("stream"), Some(JsonValue::Bool(true))) {
            return Err(ChatValidationError::unsupported(
                "streaming structured output or tools",
            ));
        }
        if modern.or(legacy).unwrap_or(224) > 1024 {
            return Err(ChatValidationError::invalid(
                "structured output and tools support at most 1024 completion tokens",
            ));
        }
        // Caller explicitly supplies the JSON task instruction. No injected
        // prompt/schema/default answer or constrained-decoding claim.
        if response_format.structured() || matches!(tool_request, ToolRequest::Propose(_)) {
            let mentions_json = |s: &str| {
                s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .any(|word| word.eq_ignore_ascii_case("JSON"))
            };
            if !mentions_json(&conversation.prompt)
                && !conversation.system.as_deref().is_some_and(mentions_json)
            {
                return Err(ChatValidationError::invalid(
                    "structured output or tool proposal requires an explicit JSON instruction in the current prompt or system messages",
                ));
            }
        }
    }
    conversation.response_format = response_format;
    conversation.tool_request = tool_request;
    let mut generation = parse_generation_config(json, 224);
    generation.max_tokens = modern.or(legacy).unwrap_or(224) as usize;
    if matches!(json.get("stop"), Some(JsonValue::Null)) && generation.temperature > 0.0 {
        generation.stop_sequences = GenerationConfig::chat().stop_sequences;
    }
    Ok((conversation, generation))
}

fn chat_content(message: &JsonValue) -> Result<String, ChatValidationError> {
    let content = message
        .get("content")
        .ok_or_else(|| ChatValidationError::invalid("message content is required"))?;
    if let Some(s) = content.as_str() {
        if s.len() > MAX_CHAT_CONTENT_BYTES {
            return Err(ChatValidationError::invalid(
                "message content exceeds 64 KiB",
            ));
        }
        return Ok(s.to_owned());
    }
    let parts = content
        .as_array()
        .filter(|parts| !parts.is_empty() && parts.len() <= MAX_CHAT_MESSAGES)
        .ok_or_else(|| {
            ChatValidationError::invalid(
                "message content must be a string or a nonempty text-part array",
            )
        })?;
    let mut text = String::new();
    for part in parts {
        let map = part
            .as_object()
            .ok_or_else(|| ChatValidationError::invalid("content part must be an object"))?;
        if map.len() != 2 || map.get("type").and_then(JsonValue::as_str) != Some("text") {
            return Err(ChatValidationError::unsupported("non-text content part"));
        }
        let chunk = map
            .get("text")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| ChatValidationError::invalid("text part must contain a string"))?;
        if chunk.len() > MAX_CHAT_CONTENT_BYTES - text.len() {
            return Err(ChatValidationError::invalid(
                "message content exceeds 64 KiB",
            ));
        }
        text.push_str(chunk);
    }
    Ok(text)
}

/// Preserve accepted textual instructions and turns; reject role sequences that
/// the local pairwise chat renderer cannot represent without silently altering them.
fn extract_chat_conversation(json: &JsonValue) -> Result<ChatConversation, ChatValidationError> {
    let messages = json
        .get("messages")
        .and_then(JsonValue::as_array)
        .filter(|v| !v.is_empty() && v.len() <= MAX_CHAT_MESSAGES)
        .ok_or_else(|| {
            ChatValidationError::invalid("messages must contain 1..=128 message objects")
        })?;
    let mut system: Option<String> = None;
    let mut prior_turns = Vec::new();
    let mut pending_user = None;
    let mut text_bytes = 0usize;

    for msg in messages {
        let fields = msg
            .as_object()
            .ok_or_else(|| ChatValidationError::invalid("message must be an object"))?;
        for (field, value) in fields {
            match field.as_str() {
                "role" | "content" => {}
                "name" | "refusal" | "audio" | "function_call" | "tool_calls"
                    if matches!(value, JsonValue::Null) => {}
                "tool_calls" if value.as_array().is_some_and(|v| v.is_empty()) => {}
                _ => {
                    return Err(ChatValidationError::unsupported(&format!(
                        "message.{field}"
                    )));
                }
            }
        }
        let role = msg
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| ChatValidationError::invalid("message role must be a string"))?;
        let content = chat_content(msg)?;
        text_bytes += content.len();
        if text_bytes > MAX_CHAT_TEXT_BYTES {
            return Err(ChatValidationError::invalid(
                "conversation exceeds 256 KiB of text",
            ));
        }
        match role {
            "system" | "developer" if pending_user.is_none() && prior_turns.is_empty() => {
                // Both leading instruction roles map to the model's single local system prompt.
                if let Some(prompt) = &mut system {
                    prompt.push_str("\n\n");
                    prompt.push_str(&content);
                } else {
                    system = Some(content);
                }
            }
            "user" if pending_user.is_none() => {
                pending_user = Some(content);
            }
            "assistant" => {
                let user = pending_user.take().ok_or_else(|| {
                    ChatValidationError::invalid("assistant message requires preceding user")
                })?;
                prior_turns.push((user, content));
            }
            "system" | "developer" | "user" => {
                return Err(ChatValidationError::invalid(
                    "unsupported ordering: leading instructions, alternating user/assistant turns, final user",
                ));
            }
            _ => return Err(ChatValidationError::unsupported("message.role")),
        }
    }
    let prompt = pending_user
        .ok_or_else(|| ChatValidationError::invalid("conversation must end with a user message"))?;
    Ok(ChatConversation {
        system,
        prior_turns,
        prompt,
        response_format: ResponseFormat::Text,
        tool_request: ToolRequest::None,
    })
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_fixture;

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_http_fixture(addr: SocketAddr, request: &[u8]) -> String {
        let mut socket = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        socket
            .set_write_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        socket.write_all(request).unwrap();
        socket.shutdown(std::net::Shutdown::Write).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn http_strict_ingress_rejects_bad_authority_and_ambiguous_frames_before_inference() {
        let path = crate::test_fixture::create_tiny_model("strict_http");
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: ns_core::BackendKind::CpuScalar,
                num_threads: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            InferenceServer::bind(
                model.clone(),
                ServerConfig {
                    port: 0,
                    read_timeout: Duration::ZERO,
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            InferenceServer::bind(
                model.clone(),
                ServerConfig {
                    port: 0,
                    write_timeout: Duration::ZERO,
                    ..Default::default()
                },
            )
            .is_err()
        );
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    api_key: Some("strict-fixture-key".into()),
                    model_alias: "strict-fixture".into(),
                    read_timeout: Duration::from_secs(3),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        let reject = |request: &[u8], status, code| {
            let response = raw_http_fixture(addr, request);
            let value = lifecycle_json(&response, status);
            assert_eq!(
                value.get("error").unwrap().get("code").unwrap().as_str(),
                Some(code)
            );
        };
        // Even endpoints that intentionally expose local liveness require
        // a permitted authority; valid credentials cannot override it.
        for (method, target) in [
            ("GET", "/health"),
            ("GET", "/ready"),
            ("GET", "/version"),
            ("GET", "/metrics"),
            ("GET", "/v1/models"),
            ("POST", "/v1/models/unload"),
            ("POST", "/v1/models/reload"),
            ("POST", "/v1/chat/completions"),
            ("GET", "/v1/sessions"),
            ("OPTIONS", "/v1/models"),
        ] {
            let request = format!(
                "{method} {target} HTTP/1.1\r\nHost: rebind.invalid\r\nAuthorization: Bearer strict-fixture-key\r\nContent-Length: 0\r\n\r\n"
            );
            reject(request.as_bytes(), 403, "host_forbidden");
        }
        let wrong_port = if addr.port() == 1 { 2 } else { 1 };
        reject(
            format!("GET /health HTTP/1.1\r\nHost: localhost:{wrong_port}\r\n\r\n").as_bytes(),
            403,
            "host_forbidden",
        );
        for (request, status, code) in [
            ("GET /health HTTP/1.1\r\n\r\n", 400, "malformed_headers"),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nhOsT: localhost\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost@evil.invalid\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost:0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost,localhost\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1 extra\r\nHost: localhost\r\n\r\n",
                400,
                "malformed_request",
            ),
            (
                "GET\t/health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                400,
                "malformed_request",
            ),
            (
                "GET  /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                400,
                "malformed_request",
            ),
            (
                "GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n",
                505,
                "http_version_not_supported",
            ),
            (
                "GET http://localhost/health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                400,
                "malformed_request",
            ),
            (
                "GET //health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                400,
                "malformed_request",
            ),
            (
                "GET /health#fragment HTTP/1.1\r\nHost: localhost\r\n\r\n",
                400,
                "malformed_request",
            ),
            (
                "GET /health HTTP/1.1\nHost: localhost\n\n",
                400,
                "malformed_request",
            ),
            (
                "GET /health HTTP/1.1\r\nHost : localhost\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\ninvalid\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\n\tcontinued\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nBad Name: x\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Bad: \0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\n",
                400,
                "malformed_headers",
            ),
            (
                "POST /v1/models/unload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\nauthorization: Bearer strict-fixture-key\r\nContent-Length: 0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "POST /v1/models/unload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer strict-fixture-key\r\nAuthorization: Bearer wrong\r\nContent-Length: 0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\ncontent-length: 0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: +0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0,0\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2097153\r\n\r\n",
                413,
                "payload_too_large",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999999999999999\r\n\r\n",
                413,
                "payload_too_large",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\ncontent-type: application/json\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Encoding: identity\r\nContent-Encoding: identity\r\n\r\n",
                400,
                "malformed_headers",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Encoding: gzip\r\n\r\n",
                415,
                "unsupported_content_encoding",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: null\r\nOrigin: null\r\n\r\n",
                403,
                "origin_forbidden",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n",
                400,
                "unsupported_transfer_encoding",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\n\r\n",
                417,
                "unsupported_expectation",
            ),
            (
                "GET /health HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\r\n",
                400,
                "unsupported_upgrade",
            ),
        ] {
            reject(request.as_bytes(), status, code);
        }
        let mut invalid_utf8 = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer strict-fixture-key\r\nContent-Length: 1\r\n\r\n".to_vec();
        invalid_utf8.push(0xff);
        reject(&invalid_utf8, 400, "invalid_utf8");
        assert_eq!(server.state.status().sessions_opened, 0);
        assert_eq!(server.state.status().loads, 1);
        assert!(server.state.status().loaded);
        assert_eq!(server.metrics.queued_inference.load(Ordering::Acquire), 0);

        for host in [
            "localhost".to_owned(),
            "LOCALHOST".to_owned(),
            addr.to_string(),
            "127.0.0.1".to_owned(),
            format!("[::1]:{}", addr.port()),
        ] {
            let request =
                format!("GET /health HTTP/1.1\r\nHost: {host}\r\nX_Example: valid\r\n\r\n");
            let response = raw_http_fixture(addr, request.as_bytes());
            assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
        }
        let body = r#"{"model":"strict-fixture","messages":[{"role":"user","content":"A"}],"max_tokens":2,"temperature":0}"#;
        let reply = lifecycle_json(
            &lifecycle_http(
                addr,
                "POST",
                "/v1/chat/completions",
                Some("strict-fixture-key"),
                None,
                body,
            ),
            200,
        );
        assert!(lifecycle_number(reply.get("usage").unwrap(), "prompt_tokens") > 0);
        let streaming = body.strip_suffix('}').unwrap().to_owned() + r#","stream":true}"#;
        let reply = lifecycle_http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some("strict-fixture-key"),
            None,
            &streaming,
        );
        assert!(
            reply.starts_with("HTTP/1.1 200 OK") && reply.contains("data: [DONE]"),
            "{reply}"
        );
        assert_eq!(server.state.status().sessions_opened, 2);
        assert_eq!(server.state.status().loads, 1);
        assert_eq!(server.state.status().active, 0);
        println!(
            "strict HTTP ingress: all-route Host validation; malformed framing/singletons/encoding rejected before admission, valid loopback JSON/SSE; one load, two admissions, zero active"
        );
        stop.store(true, Ordering::Release);
        join.join().unwrap();
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn http_absolute_deadline_bounds_trickling_head_and_body() {
        let path = crate::test_fixture::create_tiny_model("deadline_http");
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: ns_core::BackendKind::CpuScalar,
                num_threads: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    read_timeout: Duration::from_millis(1500),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        for prefix in [
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Slow:",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 64\r\n\r\n",
        ] {
            let mut socket = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            socket.write_all(prefix.as_bytes()).unwrap();
            let mut writer_socket = socket.try_clone().unwrap();
            let done = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&done);
            let writer = std::thread::spawn(move || {
                let mut sent = 0;
                for _ in 0..30 {
                    if flag.load(Ordering::Acquire) || writer_socket.write_all(b"x").is_err() {
                        break;
                    }
                    sent += 1;
                    std::thread::sleep(Duration::from_millis(100));
                }
                let _ = writer_socket.shutdown(std::net::Shutdown::Write);
                sent
            });
            let start = Instant::now();
            let mut response = String::new();
            let read = socket.read_to_string(&mut response);
            done.store(true, Ordering::Release);
            let sent = writer.join().unwrap();
            // Closing with bytes already in flight can yield a TCP reset
            // after the full error response. Validate the received JSON.
            if let Err(error) = read {
                assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset, "{error}");
            }
            let (head, body) = response
                .split_once("\r\n\r\n")
                .unwrap_or_else(|| panic!("truncated timeout response head: {response:?}"));
            let body_len: usize = head
                .lines()
                .find_map(|line| line.strip_prefix("Content-Length: "))
                .expect("timeout response must declare Content-Length")
                .parse()
                .unwrap();
            assert_eq!(body.len(), body_len, "truncated timeout response body");
            let value = lifecycle_json(&response, 408);
            assert_eq!(
                value.get("error").unwrap().get("code").unwrap().as_str(),
                Some("request_timeout")
            );
            assert!(
                (2..30).contains(&sent),
                "fixture did not demonstrate ongoing progress: {sent}"
            );
            assert!(start.elapsed() < Duration::from_secs(4));
            println!(
                "absolute HTTP deadline: {sent} fragmented bytes, {} ms, typed 408",
                start.elapsed().as_millis()
            );
            drop(socket);
        }
        let response = lifecycle_http(addr, "GET", "/health", None, None, "");
        assert!(response.starts_with("HTTP/1.1 200 OK"));
        assert_eq!(server.state.status().sessions_opened, 0);
        assert_eq!(server.state.status().loads, 1);
        stop.store(true, Ordering::Release);
        join.join().unwrap();
        assert_eq!(server.metrics.active_requests.load(Ordering::Acquire), 0);
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn http_authority_policy_remote_config_is_explicit_without_binding() {
        let remote: SocketAddr = "192.0.2.10:8080".parse().unwrap();
        let mut config = ServerConfig {
            host: "0.0.0.0".into(),
            api_key: Some("fixture".into()),
            ..Default::default()
        };
        let allowed = |host, cfg: &ServerConfig| {
            parse_http_authority(host)
                .is_some_and(|authority| allowed_http_authority(authority, cfg, remote))
        };
        assert!(allowed("192.0.2.10:8080", &config));
        assert!(!allowed("192.0.2.11:8080", &config));
        assert!(!allowed("rebind.invalid:8080", &config));
        assert!(!allowed("localhost:8080", &config));
        config.host = "configured.invalid".into();
        assert!(allowed("configured.invalid:8080", &config));
        assert!(!allowed("configured.invalid:8081", &config));
        assert!(!allowed("configured.invalid@other.invalid", &config));
        assert!(!allowed("other.invalid:8080", &config));
    }

    fn lifecycle_http(
        addr: SocketAddr,
        method: &str,
        target: &str,
        key: Option<&str>,
        origin: Option<&str>,
        body: &str,
    ) -> String {
        let auth = key.map_or_else(String::new, |key| {
            format!("Authorization: Bearer {key}\r\n")
        });
        let origin = origin.map_or_else(String::new, |origin| format!("Origin: {origin}\r\n"));
        crate::test_fixture::http_request(
            addr,
            &format!(
                "{method} {target} HTTP/1.1\r\nHost: localhost\r\n{auth}{origin}Content-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    }

    fn lifecycle_json(response: &str, status: u16) -> JsonValue {
        assert!(
            response.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        JsonValue::parse(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn lifecycle_number(value: &JsonValue, key: &str) -> u64 {
        value.get(key).unwrap().as_u64().unwrap()
    }

    #[test]
    fn daemon_http_reload_failure_recovers_registration_and_health() {
        let path = crate::test_fixture::create_tiny_model("lifecycle_failure")
            .canonicalize()
            .unwrap();
        let parent = path.parent().unwrap();
        let tmp = std::env::temp_dir().canonicalize().unwrap();
        assert_eq!(parent.parent(), Some(tmp.as_path()));
        assert_eq!(path.file_name().unwrap(), "tiny.bin");
        assert!(
            parent
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("ns_srv_lifecycle_failure_")
        );
        let hidden = parent.join("tiny.bin.fixture-held");
        assert!(
            std::fs::symlink_metadata(&hidden)
                .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
        );
        let tokenizer = parent.join("tokenizer.bin");
        let original_weights = std::fs::read(&path).unwrap();
        let original_tokenizer = std::fs::read(&tokenizer).unwrap();
        // Only ever rename the fixture just created by this test, restoring
        // it even if a later HTTP assertion unwinds.
        struct Restore {
            original: PathBuf,
            hidden: PathBuf,
            held: bool,
        }
        impl Restore {
            fn restore(&mut self) {
                assert!(self.held);
                assert!(!self.original.exists());
                std::fs::rename(&self.hidden, &self.original).unwrap();
                self.held = false;
            }
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                if self.held && !self.original.exists() {
                    let _ = std::fs::rename(&self.hidden, &self.original);
                }
            }
        }
        let mut restore = Restore {
            original: path.clone(),
            hidden,
            held: false,
        };
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: ns_core::BackendKind::CpuScalar,
                num_threads: Some(1),
                use_mmap: false,
                ..Default::default()
            },
        )
        .unwrap();
        let key = "lifecycle-fixture-key";
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    api_key: Some(key.into()),
                    model_alias: "lifecycle-fixture".into(),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        let request =
            |method, target, body| lifecycle_http(addr, method, target, Some(key), None, body);
        let health = |ready_status| {
            let ready = lifecycle_http(addr, "GET", "/ready", None, None, "");
            lifecycle_json(&ready, ready_status)
        };
        let check_health = |status, loaded, active, is_ready, loads, opened| {
            let h = lifecycle_json(&lifecycle_http(addr, "GET", "/health", None, None, ""), 200);
            assert_eq!(h.get("status").unwrap().as_str(), Some(status));
            assert_eq!(h.get("model_loaded").unwrap().as_bool(), Some(loaded));
            assert_eq!(h.get("ready").unwrap().as_bool(), Some(is_ready));
            assert_eq!(lifecycle_number(&h, "active_model_sessions"), active);
            assert_eq!(lifecycle_number(&h, "waiting_model_sessions"), 0);
            assert_eq!(lifecycle_number(&h, "queued_inference"), 0);
            assert_eq!(lifecycle_number(&h, "model_loads_total"), loads);
            assert_eq!(lifecycle_number(&h, "model_sessions_opened_total"), opened);
            assert_eq!(
                health(if is_ready { 200 } else { 503 })
                    .get("ready")
                    .unwrap()
                    .as_bool(),
                Some(is_ready)
            );
        };
        check_health("ok", true, 0, true, 1, 0);
        let initial = lifecycle_json(&request("GET", "/v1/models/lifecycle-fixture", ""), 200);

        for route in ["/v1/models/unload", "/v1/models/reload"] {
            let bad = lifecycle_http(addr, "POST", route, None, None, "");
            assert!(bad.starts_with("HTTP/1.1 401 Unauthorized"));
            let foreign = lifecycle_http(
                addr,
                "POST",
                route,
                Some(key),
                Some("https://foreign.invalid"),
                "",
            );
            assert!(foreign.starts_with("HTTP/1.1 403 Forbidden"));
        }
        check_health("ok", true, 0, true, 1, 0);
        let session = lifecycle_json(&request("POST", "/v1/sessions", "{}"), 201);
        let sid = session.get("id").unwrap().as_str().unwrap();
        let turn = format!("/v1/sessions/{sid}/turn");
        let first = lifecycle_json(
            &request("POST", &turn, r#"{"prompt":"A","max_tokens":1}"#),
            200,
        );
        assert!(lifecycle_number(first.get("usage").unwrap(), "prompt_tokens") > 0);
        check_health("ok", true, 1, false, 1, 1);
        let unloaded = lifecycle_json(&request("POST", "/v1/models/unload", ""), 200);
        assert_eq!(unloaded.get("was_loaded").unwrap().as_bool(), Some(true));
        assert_eq!(lifecycle_number(&unloaded, "active_model_sessions"), 0);
        check_health("unloaded", false, 0, false, 1, 1);
        assert!(
            request("POST", &turn, r#"{"prompt":"old","max_tokens":1}"#)
                .starts_with("HTTP/1.1 404 Not Found")
        );
        let repeated = lifecycle_json(&request("POST", "/v1/models/unload", ""), 200);
        assert_eq!(repeated.get("was_loaded").unwrap().as_bool(), Some(false));
        let empty = lifecycle_json(&request("GET", "/v1/models", ""), 200);
        assert!(empty.get("data").unwrap().as_array().unwrap().is_empty());

        std::fs::rename(&restore.original, &restore.hidden).unwrap();
        restore.held = true;
        let failed_response = request("POST", "/v1/models/reload", "");
        let failed = lifecycle_json(&failed_response, 500);
        let error = failed.get("error").unwrap();
        assert_eq!(error.get("code").unwrap().as_str(), Some("reload_failed"));
        assert!(!failed_response.contains("tiny.bin"));
        assert!(!failed_response.contains("ns_srv_lifecycle_failure_"));
        check_health("unloaded", false, 0, false, 1, 1);
        assert!(
            request("GET", "/v1/models/lifecycle-fixture", "")
                .starts_with("HTTP/1.1 404 Not Found")
        );
        restore.restore();
        assert_eq!(std::fs::read(&path).unwrap(), original_weights);
        assert_eq!(std::fs::read(&tokenizer).unwrap(), original_tokenizer);
        let reloaded = lifecycle_json(&request("POST", "/v1/models/reload", ""), 200);
        assert_eq!(reloaded.get("model"), Some(&initial));
        assert_eq!(
            lifecycle_json(&request("GET", "/v1/models/lifecycle-fixture", ""), 200),
            initial
        );
        check_health("ok", true, 0, true, 2, 1);
        let generated = lifecycle_json(
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"model":"lifecycle-fixture","messages":[{"role":"user","content":"A"}],"max_tokens":2,"temperature":0}"#,
            ),
            200,
        );
        let usage = generated.get("usage").unwrap();
        assert!(lifecycle_number(usage, "prompt_tokens") > 0);
        assert!(lifecycle_number(usage, "completion_tokens") <= 2);
        check_health("ok", true, 0, true, 2, 2);
        lifecycle_json(&request("POST", "/v1/models/unload", ""), 200);
        check_health("unloaded", false, 0, false, 2, 2);
        println!(
            "HTTP lifecycle fixture: denied unauthenticated/foreign lifecycle, loads=1 after failed reload, loads=2 after restore; valid model inference; health ready/busy/unloaded/recovered; leases=0"
        );
        stop.store(true, Ordering::Release);
        join.join().unwrap();
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&tokenizer).unwrap();
        std::fs::remove_dir(parent).unwrap();
    }

    #[test]
    fn daemon_http_shutdown_cancels_waiters_and_drains_accepted_worker() {
        let path = crate::test_fixture::create_tiny_model("shutdown_http");
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: ns_core::BackendKind::CpuScalar,
                num_threads: Some(1),
                use_mmap: false,
                ..Default::default()
            },
        )
        .unwrap();
        let key = "shutdown-fixture-key";
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    api_key: Some(key.into()),
                    model_alias: "shutdown-fixture".into(),
                    max_model_sessions: 1,
                    read_timeout: Duration::from_secs(10),
                    write_timeout: Duration::from_secs(5),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || {
            let _ = done_tx.send(running.serve_forever());
        });
        let named = lifecycle_json(
            &lifecycle_http(addr, "POST", "/v1/sessions", Some(key), None, "{}"),
            201,
        );
        let sid = named.get("id").unwrap().as_str().unwrap();
        let turn = format!("/v1/sessions/{sid}/turn");
        let generated = lifecycle_json(
            &lifecycle_http(
                addr,
                "POST",
                &turn,
                Some(key),
                None,
                r#"{"prompt":"A","max_tokens":1}"#,
            ),
            200,
        );
        assert!(lifecycle_number(generated.get("usage").unwrap(), "prompt_tokens") > 0);
        let wait_for = |expected| {
            let deadline = Instant::now() + Duration::from_secs(3);
            while server.state.status().waiting != expected
                || server.metrics.queued_inference.load(Ordering::Acquire) != expected
            {
                assert!(Instant::now() < deadline, "queue did not reach {expected}");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let mut waiters = Vec::new();
        for (i, priority) in ["chat", "background"].into_iter().enumerate() {
            waiters.push(std::thread::spawn(move || {
                let body = r#"{"model":"shutdown-fixture","messages":[{"role":"user","content":"queued"}],"max_tokens":1,"temperature":0}"#;
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nX-NS-Priority: {priority}\r\nX-NS-Queue-Timeout-Ms: 30000\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                crate::test_fixture::http_request(addr, &req)
            }));
            wait_for(i + 1);
        }
        let before = lifecycle_json(&lifecycle_http(addr, "GET", "/health", None, None, ""), 200);
        assert_eq!(lifecycle_number(&before, "model_loads_total"), 1);
        assert_eq!(lifecycle_number(&before, "model_sessions_opened_total"), 1);
        assert_eq!(lifecycle_number(&before, "active_model_sessions"), 1);
        assert_eq!(lifecycle_number(&before, "waiting_model_sessions"), 2);
        assert_eq!(lifecycle_number(&before, "queued_inference"), 2);
        assert_eq!(before.get("ready").unwrap().as_bool(), Some(false));
        // Account for the health request's own brief connection before
        // identifying the next accepted worker by its permit.
        let deadline = Instant::now() + Duration::from_secs(3);
        while server.metrics.active_requests.load(Ordering::Acquire) != 2 {
            assert!(Instant::now() < deadline, "health worker did not retire");
            std::thread::sleep(Duration::from_millis(5));
        }

        // The third real connection presents an incomplete request body.
        // It must remain an accepted worker (no inference admission) until
        // explicitly given EOF, even as the shutdown loop cancels waiters.
        let mut partial = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).unwrap();
        partial
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        partial
            .set_write_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        partial
            .write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nContent-Length: 64\r\n\r\n{{"
                )
                .as_bytes(),
            )
            .unwrap();
        partial.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while server.metrics.active_requests.load(Ordering::Acquire) != 3 {
            assert!(Instant::now() < deadline, "partial worker not accepted");
            std::thread::sleep(Duration::from_millis(5));
        }
        wait_for(2);
        stop.store(true, Ordering::Release);
        for waiter in waiters {
            let response = waiter.join().unwrap();
            let value = lifecycle_json(&response, 503);
            let code = value
                .get("error")
                .unwrap()
                .get("code")
                .unwrap()
                .as_str()
                .unwrap();
            // Cancellation and close can race in the queue, but neither
            // can admit a new session or report a successful completion.
            assert!(
                matches!(code, "queue_cancelled" | "model_unloaded" | "server_closed"),
                "{response}"
            );
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while server.metrics.active_requests.load(Ordering::Acquire) != 1
            || server.metrics.queued_inference.load(Ordering::Acquire) != 0
            || server.state.status().loaded
        {
            assert!(
                Instant::now() < deadline,
                "shutdown did not retire model/waiters"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(
            done_rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        partial.shutdown(std::net::Shutdown::Write).unwrap();
        let mut response = String::new();
        partial.read_to_string(&mut response).unwrap();
        let error = lifecycle_json(&response, 400);
        assert_eq!(
            error.get("error").unwrap().get("code").unwrap().as_str(),
            Some("incomplete_body")
        );
        drop(partial);
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("shutdown did not join all accepted workers")
            .unwrap();
        join.join().unwrap();
        let final_status = server.state.status();
        assert!(!final_status.loaded);
        assert!(!final_status.ready);
        assert_eq!(final_status.active, 0);
        assert_eq!(final_status.waiting, 0);
        assert_eq!(final_status.loads, 1);
        assert_eq!(final_status.sessions_opened, 1);
        assert_eq!(server.metrics.active_requests.load(Ordering::Acquire), 0);
        assert_eq!(server.metrics.queued_inference.load(Ordering::Acquire), 0);
        assert!(
            server
                .metrics
                .requests_rejected_backpressure
                .load(Ordering::Acquire)
                >= 2
        );
        assert!(matches!(server.state.reload(), Err(ReloadError::Closed)));
        assert!(matches!(
            server.state.open_session(),
            Err(ModelAdmissionError::Unavailable)
        ));
        println!(
            "HTTP shutdown fixture: pinned named lease closed, two real waiters rejected, partial accepted worker joined after EOF; loads=1 opened=1 waiting=0 active=0 connections=0"
        );
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn model_catalog_http_registration_and_single_entry_queries() {
        let path = crate::test_fixture::create_tiny_model("catalog_http");
        let model = Model::load(&path, RuntimeConfig::default()).unwrap();
        let alias = "catalog+local";
        let unix_seconds = || {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs()
        };
        let before = unix_seconds();
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    api_key: Some("catalog-test-key".into()),
                    model_alias: alias.into(),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let after = unix_seconds();
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        let request = |method: &str, target: &str| {
            crate::test_fixture::http_request(
                addr,
                &format!(
                    "{method} {target} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer catalog-test-key\r\nContent-Length: 0\r\n\r\n"
                ),
            )
        };
        let get = |target: &str| request("GET", target);
        let payload = |response: &str| {
            assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
            JsonValue::parse(response.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        let check_empty = |response: &str| {
            let list = payload(response);
            assert_eq!(list.get("object").and_then(JsonValue::as_str), Some("list"));
            assert!(list.get("data").unwrap().as_array().unwrap().is_empty());
            assert_eq!(list.get("first_id"), Some(&JsonValue::Null));
            assert_eq!(list.get("last_id"), Some(&JsonValue::Null));
            assert_eq!(
                list.get("has_more").and_then(JsonValue::as_bool),
                Some(false)
            );
        };
        let check_bad_query = |target: &str| {
            let response = get(target);
            assert!(
                response.starts_with("HTTP/1.1 400 Bad Request"),
                "{response}"
            );
            assert!(response.contains("\"invalid_model_query\""), "{response}");
        };
        let unauth = crate::test_fixture::http_request(
            addr,
            "GET /v1/models?unknown=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));
        let list = payload(&get("/v1/models"));
        assert_eq!(list.get("object").and_then(JsonValue::as_str), Some("list"));
        assert_eq!(
            list.get("first_id").and_then(JsonValue::as_str),
            Some(alias)
        );
        assert_eq!(list.get("last_id").and_then(JsonValue::as_str), Some(alias));
        assert_eq!(
            list.get("has_more").and_then(JsonValue::as_bool),
            Some(false)
        );
        let models = list.get("data").unwrap().as_array().unwrap();
        assert_eq!(models.len(), 1);
        let record = &models[0];
        assert_eq!(record.get("id").and_then(JsonValue::as_str), Some(alias));
        assert_eq!(
            record.get("object").and_then(JsonValue::as_str),
            Some("model")
        );
        assert_eq!(
            record.get("owned_by").and_then(JsonValue::as_str),
            Some("neural_systems")
        );
        assert_eq!(record.get("shutdown_date"), Some(&JsonValue::Null));
        let created = record.get("created").unwrap().as_u64().unwrap();
        assert!((before..=after).contains(&created));
        assert_eq!(created, server.state.catalog_created);
        assert_eq!(&payload(&get("/v1/models/catalog+local")), record);
        assert_eq!(&payload(&get("/v1/models/catalog%2blocal")), record);
        assert_eq!(payload(&get("/v1/models?limit=1&order=asc")), list);
        assert_eq!(payload(&get("/v1/models?order=desc&limit=10000")), list);
        check_empty(&get("/v1/models?after=catalog%2Blocal"));
        assert!(get("/v1/models/other").starts_with("HTTP/1.1 404 Not Found"));
        for target in [
            "/v1/models?limit=0",
            "/v1/models?limit=10001",
            "/v1/models?limit=1.5",
            "/v1/models?limit=1&limit=2",
            "/v1/models?order=up",
            "/v1/models?order=asc&order=desc",
            "/v1/models?after=",
            "/v1/models?after=other",
            "/v1/models?after=catalog%2Blocal&after=catalog%2Blocal",
            "/v1/models?after=%",
            "/v1/models?after=%FF",
            "/v1/models?after=%00",
            "/v1/models?unknown=x",
            "/v1/models?limit",
            "/v1/models?limit=1&",
            "/v1/models/catalog+local?limit=1",
        ] {
            check_bad_query(target);
        }
        assert_eq!(server.state.status().sessions_opened, 0);

        // A draining model still has an active lease but must not be visible
        // in either endpoint. Once reloaded the same configured registration
        // is restored, even after the wall clock crosses a second boundary.
        let lease = server.state.open_session().unwrap();
        let unload = payload(&request("POST", "/v1/models/unload"));
        assert_eq!(
            unload.get("status").and_then(JsonValue::as_str),
            Some("draining")
        );
        check_empty(&get("/v1/models"));
        assert!(get("/v1/models/catalog+local").starts_with("HTTP/1.1 404 Not Found"));
        check_bad_query("/v1/models?after=catalog%2Blocal");
        drop(lease);
        check_empty(&get("/v1/models"));
        std::thread::sleep(Duration::from_millis(1100));
        let reload = payload(&request("POST", "/v1/models/reload"));
        assert_eq!(reload.get("model"), Some(record));
        assert_eq!(payload(&get("/v1/models")), list);
        assert_eq!(&payload(&get("/v1/models/catalog%2Blocal")), record);
        assert_eq!(server.state.status().loads, 2);
        assert_eq!(server.state.status().sessions_opened, 1);
        assert_eq!(server.state.status().active, 0);

        stop.store(true, Ordering::Release);
        join.join().unwrap();
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn priority_waiting_http_five_classes_fifo_and_timeout() {
        let path = crate::test_fixture::create_tiny_model("priority_five_http");
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: ns_core::BackendKind::CpuScalar,
                num_threads: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    max_model_sessions: 1,
                    max_queued_inference: 8,
                    model_alias: "priority-fixture".into(),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        fn post(addr: SocketAddr, priority: &str, wait_ms: u32) -> String {
            let body = r#"{"model":"priority-fixture","messages":[{"role":"user","content":"A"}],"max_tokens":2,"temperature":0}"#;
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-NS-Priority: {priority}\r\nX-NS-Queue-Timeout-Ms: {wait_ms}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let mut socket = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(35)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            socket.write_all(request.as_bytes()).unwrap();
            socket.flush().unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            response
        }
        let health = || {
            let response = crate::test_fixture::http_request(
                addr,
                "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
            );
            assert!(response.starts_with("HTTP/1.1 200 OK"));
            JsonValue::parse(response.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        let number = |json: &JsonValue, key: &str| json.get(key).unwrap().as_u64().unwrap();
        let wait_behind_held_lease = |expected: usize| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.state.status().waiting != expected
                || server.metrics.queued_inference.load(Ordering::Acquire) != expected
            {
                assert!(Instant::now() < deadline, "queue did not reach {expected}");
                std::thread::sleep(Duration::from_millis(5));
            }
            // Confirm the public observation while the fixture still owns the
            // only model lease. No actual waiter can be admitted yet.
            let snapshot = health();
            assert_eq!(number(&snapshot, "active_model_sessions"), 1);
            assert_eq!(number(&snapshot, "waiting_model_sessions"), expected as u64);
            assert_eq!(number(&snapshot, "queued_inference"), expected as u64);
            assert_eq!(number(&snapshot, "model_loads_total"), 1);
            assert_eq!(number(&snapshot, "model_sessions_opened_total"), 1);
        };

        let held = server.state.open_session().unwrap();
        // Observe an actual short-deadline waiter queued, then let its
        // admission deadline expire without making the occupied slot free.
        let timeout = std::thread::spawn(move || post(addr, "batch", 2_000));
        wait_behind_held_lease(1);
        let response = timeout.join().unwrap();
        assert!(response.starts_with("HTTP/1.1 503 Service Unavailable"));
        let error = JsonValue::parse(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(
            error.get("error").unwrap().get("code").unwrap().as_str(),
            Some("queue_timeout")
        );
        wait_behind_held_lease(0);

        // Deliberately submit low-priority clients first. Wait for the
        // queue's actual count after each request to establish ticket order.
        // Seven waiters stay below the eight-overtake anti-starvation limit.
        let arrivals = [
            ("batch-1", "batch"),
            ("background-1", "background"),
            ("agent-1", "agent"),
            ("chat-1", "chat"),
            ("ide-1", "ide"),
            ("chat-2", "chat"),
            ("ide-2", "ide"),
        ];
        let mut clients = Vec::new();
        for (i, (label, priority)) in arrivals.into_iter().enumerate() {
            clients.push((
                label,
                std::thread::spawn(move || post(addr, priority, 30_000)),
            ));
            wait_behind_held_lease(i + 1);
        }
        drop(held);

        // Capacity is exactly one: the first admitted request must return
        // its private lease before the second can be admitted, and so on.
        // serve_generation allocates its monotonic completion sequence while
        // holding the lease, BEFORE it runs model generation. Thus sorting
        // these actual wire IDs observes admissions, not OS socket-receipt
        // timing or the order in which the test joins client threads.
        let mut admitted = Vec::new();
        for (label, client) in clients {
            let response = client.join().unwrap();
            assert!(
                response.starts_with("HTTP/1.1 200 OK"),
                "{label}: {response}"
            );
            let completion = JsonValue::parse(response.split_once("\r\n\r\n").unwrap().1).unwrap();
            let id = completion.get("id").unwrap().as_str().unwrap();
            let sequence = id.rsplit_once('-').unwrap().1.parse::<u64>().unwrap();
            let usage = completion.get("usage").unwrap();
            assert!(number(usage, "prompt_tokens") > 0);
            assert!(number(usage, "completion_tokens") <= 2);
            admitted.push((sequence, label));
        }
        admitted.sort_unstable_by_key(|&(sequence, _)| sequence);
        assert!(admitted.windows(2).all(|pair| pair[0].0 < pair[1].0));
        let observed = admitted.iter().map(|&(_, label)| label).collect::<Vec<_>>();
        assert_eq!(
            observed,
            [
                "ide-1",
                "ide-2",
                "chat-1",
                "chat-2",
                "agent-1",
                "background-1",
                "batch-1"
            ],
            "admission priority or equal-priority FIFO mismatch"
        );

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let status = server.state.status();
            if status.waiting == 0
                && status.active == 0
                && server.metrics.queued_inference.load(Ordering::Acquire) == 0
                && server.metrics.active_requests.load(Ordering::Acquire) == 0
            {
                break;
            }
            assert!(Instant::now() < deadline, "queue/lease/connection leaked");
            std::thread::sleep(Duration::from_millis(5));
        }
        let final_health = health();
        assert_eq!(number(&final_health, "active_model_sessions"), 0);
        assert_eq!(number(&final_health, "waiting_model_sessions"), 0);
        assert_eq!(number(&final_health, "queued_inference"), 0);
        assert_eq!(number(&final_health, "model_loads_total"), 1);
        assert_eq!(number(&final_health, "model_sessions_opened_total"), 8);
        assert_eq!(final_health.get("ready").unwrap().as_bool(), Some(true));
        println!(
            "five-priority HTTP fixture: admission sequence {admitted:?}; timeout cleaned; model loads=1; opened=8 (including held lease); waiting=0; active=0"
        );
        stop.store(true, Ordering::Release);
        join.join().unwrap();
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn priority_waiting_http_clients_share_resident_model_and_release_slots() {
        let path = crate::test_fixture::create_tiny_model("priority_waiting");
        let model = Model::load(&path, RuntimeConfig::default()).unwrap();
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    max_model_sessions: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        let first = server.state.open_session().unwrap();
        let second = server.state.open_session().unwrap();
        let request = |headers: &str| {
            let body = r#"{"steps":[{"instruction":"A","max_tokens":3}]}"#;
            format!(
                "POST /v1/tasks HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n{headers}\r\n{body}",
                body.len()
            )
        };
        let send = |headers: &str| crate::test_fixture::http_request(addr, &request(headers));
        let wait_for = |expected| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while server.state.status().waiting != expected {
                assert!(
                    Instant::now() < deadline,
                    "waiter count did not reach {expected}"
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        assert!(send("").contains("model_busy"));
        assert!(send("X-NS-Priority: ide\r\n").contains("invalid_queue_options"));
        assert!(send("X-NS-Queue-Timeout-Ms: 60000\r\n").contains("invalid_queue_options"));
        assert!(send("X-NS-Queue-Timeout-Ms: 50\r\n").contains("queue_timeout"));
        wait_for(0);

        // Cancel a genuinely queued SDK admission, not merely a pre-cancelled call.
        let slot = server.state.current().unwrap();
        let service = slot.service.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&cancel);
        let queued = std::thread::spawn(move || {
            matches!(
                service.open_session_until(
                    SessionPriority::Background,
                    Instant::now() + Duration::from_secs(5),
                    &signal
                ),
                Err(WaitingSessionError::Cancelled)
            )
        });
        wait_for(1);
        cancel.store(true, Ordering::Release);
        assert!(queued.join().unwrap());
        wait_for(0);
        drop(slot);

        // Two independent real TCP clients can block concurrently without either
        // allocating a new model. Holding the slots makes admission deterministic.
        let b = request("X-NS-Priority: batch\r\nX-NS-Queue-Timeout-Ms: 8000\r\n");
        let a = request("X-NS-Priority: ide\r\nX-NS-Queue-Timeout-Ms: 8000\r\n");
        let low = std::thread::spawn(move || crate::test_fixture::http_request(addr, &b));
        wait_for(1);
        let high = std::thread::spawn(move || crate::test_fixture::http_request(addr, &a));
        wait_for(2);
        let pending = crate::test_fixture::http_request(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(pending.contains(r#""waiting_model_sessions":2"#));
        assert!(pending.contains(r#""model_loads_total":1"#));
        drop(first);
        drop(second);
        assert!(high.join().unwrap().contains("200 OK"));
        assert!(low.join().unwrap().contains("200 OK"));
        wait_for(0);
        let status = server.state.status();
        assert_eq!(status.loads, 1);
        assert_eq!(status.sessions_opened, 4);
        assert_eq!(status.active, 0);
        let metrics = crate::test_fixture::http_request(
            addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(metrics.contains("ns_model_loads_total 1"));
        assert!(metrics.contains("ns_model_sessions_opened_total 4"));
        assert!(metrics.contains("ns_waiting_model_sessions 0"));

        stop.store(true, Ordering::Release);
        join.join().unwrap();
        drop(server);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn daemon_http_admission_and_graceful_drain() {
        let path = crate::test_fixture::create_tiny_model("daemon");
        let mut registry = ArchitectureRegistry::default();
        registry
            .register_alias("local-rust-compatible", ns_core::ModelArchitecture::RustAi)
            .unwrap();
        let model = Model::load_with_registry(&path, RuntimeConfig::default(), &registry).unwrap();
        let server = Arc::new(
            InferenceServer::bind(
                model,
                ServerConfig {
                    port: 0,
                    max_model_sessions: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let stop = server.shutdown_handle();
        struct Stop(Arc<AtomicBool>);
        impl Drop for Stop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _stop = Stop(Arc::clone(&stop));
        let running = Arc::clone(&server);
        let join = std::thread::spawn(move || running.serve_forever().unwrap());
        // Hold actual private runtime leases while testing real TCP endpoints.
        // This is deterministic and doesn't depend on a model being slow.
        let first = server.state.open_session().unwrap();
        let second = server.state.open_session().unwrap();
        let request = |req: &str| crate::test_fixture::http_request(addr, req);
        let get_ready = "GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let unload =
            "POST /v1/models/unload HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n";
        let reload =
            "POST /v1/models/reload HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n";
        let body = r#"{"steps":[{"instruction":"A","max_tokens":3}]}"#;
        let task = format!(
            "POST /v1/tasks HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let busy = request(get_ready);
        assert!(
            busy.contains("503 Service Unavailable")
                && busy.contains(r#""active_model_sessions":2"#),
            "{busy}"
        );
        let denied = request(&task);
        assert!(
            denied.contains("503 Service Unavailable") && denied.contains("model_busy"),
            "{denied}"
        );
        drop(first);
        assert!(request(get_ready).contains("200 OK"));
        let admitted = request(&task);
        assert!(admitted.contains("200 OK"), "{admitted}");
        let draining = request(unload);
        assert!(
            draining.contains(r#""status":"draining""#)
                && draining.contains(r#""active_model_sessions":1"#),
            "{draining}"
        );
        assert!(request(get_ready).contains("503 Service Unavailable"));
        assert!(request(&task).contains("model_unloaded"));
        assert!(request(reload).contains("model_busy"));
        drop(second);
        let drained = request(get_ready);
        assert!(
            drained.contains("503 Service Unavailable")
                && drained.contains(r#""model_loaded":false"#),
            "{drained}"
        );
        assert!(request(reload).contains("200 OK"));
        assert!(
            server
                .state
                .current()
                .unwrap()
                .model
                .architecture_registry()
                .resolve("local-rust-compatible")
                .is_some()
        );
        assert!(request(get_ready).contains("200 OK"));
        stop.store(true, Ordering::Release);
        join.join().unwrap();
        assert_eq!(server.state.status().active, 0);
        assert!(!server.state.status().loaded);
        assert_eq!(server.metrics.active_requests.load(Ordering::Acquire), 0);
        assert_eq!(server.metrics.queued_inference.load(Ordering::Acquire), 0);
        drop(server);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin"));
        let _ = std::fs::remove_dir(path.parent().unwrap());
    }

    #[test]
    fn daemon_reload_preserves_original_opt_in_context_policy() {
        let path = crate::test_fixture::create_tiny_model("linear_reload");
        let runtime = RuntimeConfig {
            backend: ns_core::BackendKind::CpuScalar,
            num_threads: Some(1),
            kv_cache_dtype: ns_core::DType::F32,
            ..Default::default()
        };
        let budget = 1 << 20;
        let model = Model::load_with_linear_context(&path, None, runtime, 192, budget).unwrap();
        assert_eq!(model.linear_context_policy(), Some((192, budget)));
        let manager = ModelManagerState::new(model, NonZeroUsize::new(1).unwrap());
        manager.unload().unwrap();
        let info = manager.reload().unwrap();
        assert_eq!(info.config.max_seq_len, 192);
        let slot = manager.current().unwrap();
        assert_eq!(slot.model.declared_config().max_seq_len, 128);
        assert_eq!(slot.model.linear_context_policy(), Some((192, budget)));
        drop(slot);
        manager.shutdown();
        drop(manager);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin"));
        let _ = std::fs::remove_dir(path.parent().unwrap());
    }

    #[test]
    fn daemon_reload_preserves_unscaled_context_extension_policy() {
        let path = crate::test_fixture::create_tiny_model("unscaled_reload");
        let runtime = RuntimeConfig {
            backend: ns_core::BackendKind::CpuScalar,
            num_threads: Some(1),
            kv_cache_dtype: ns_core::DType::F32,
            ..Default::default()
        };
        let policy = ContextExtensionPolicy {
            mode: ns_core::config::ContextExtensionMode::UnscaledExtrapolation,
            target: 192,
            storage_budget_bytes: 1 << 20,
        };
        let model = Model::load_with_context_extension(&path, None, runtime, policy).unwrap();
        assert_eq!(model.context_extension_policy(), Some(policy));
        assert_eq!(model.linear_context_policy(), None);
        assert_eq!(model.declared_config().max_seq_len, 128);
        let manager = ModelManagerState::new(model, NonZeroUsize::new(1).unwrap());
        manager.unload().unwrap();
        let info = manager.reload().unwrap();
        assert_eq!(info.config.max_seq_len, 192);
        let slot = manager.current().unwrap();
        assert_eq!(slot.model.declared_config().max_seq_len, 128);
        assert_eq!(slot.model.context_extension_policy(), Some(policy));
        assert_eq!(slot.model.linear_context_policy(), None);
        drop(slot);
        let lease = manager.open_session().unwrap();
        assert_eq!(lease.max_context(), 192);
        drop(lease);
        manager.shutdown();
        drop(manager);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.parent().unwrap().join("tokenizer.bin")).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn browser_origin_control_and_strict_task_bounds() {
        let config = ServerConfig::default();
        let local = "127.0.0.1:8080".parse().unwrap();
        assert!(allowed_origin("http://127.0.0.1:8080", &config, local));
        assert!(allowed_origin("http://localhost:8080", &config, local));
        assert!(!allowed_origin("http://localhost:80", &config, local));
        assert!(!allowed_origin("https://example.invalid", &config, local));
        assert!(!allowed_origin("null", &config, local));
        let json = JsonValue::parse(r#"{"steps":[{"instruction":"A","max_tokens":4,"candidates":2,"verification":{"tokens":[1,2]}}]}"#).unwrap();
        let task = TaskInput::parse(&json).unwrap();
        let policy = task.permissions();
        assert_eq!(
            policy.remaining(Scope {
                capability: Capability::Generate,
                resource: TASK_MODEL_RESOURCE
            }),
            Some(Allowance {
                calls: 2,
                units: 8,
                max_units_per_call: 4
            })
        );
        assert_eq!(
            policy.remaining(Scope {
                capability: Capability::Verify,
                resource: TASK_MODEL_RESOURCE
            }),
            Some(Allowance {
                calls: 2,
                units: 2,
                max_units_per_call: 1
            })
        );
        assert!(
            policy
                .remaining(Scope {
                    capability: Capability::ReadMemory,
                    resource: TASK_MODEL_RESOURCE
                })
                .is_none()
        );
    }

    #[test]
    fn chat_conversation_extracts_unicode_escapes_and_multiturn() {
        let body = r#"{
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "\u041f\u0440\u0438\u0432\u0435\u0442"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Mention \"role\": \"system\" inside text"}
            ]
        }"#;
        let json = JsonValue::parse(body).unwrap();
        let ChatConversation {
            system: sys,
            prior_turns: turns,
            prompt,
            ..
        } = extract_chat_conversation(&json).unwrap();
        assert_eq!(sys.as_deref(), Some("You are helpful."));
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0], ("Привет".to_string(), "Hello!".to_string()));
        assert_eq!(prompt, "Mention \"role\": \"system\" inside text");
    }

    #[test]
    fn chat_validation_preserves_text_parts_and_modern_token_cap() {
        let body = r#"{"model":"tiny","messages":[{"role":"system","content":"one"},{"role":"developer","content":[{"type":"text","text":"two"}]},{"role":"user","content":"first"},{"role":"assistant","content":"reply"},{"role":"user","content":[{"type":"text","text":"last "},{"type":"text","text":"part"}]}],"max_completion_tokens":2,"max_tokens":2,"n":1,"temperature":0,"tools":[],"tool_choice":"none","response_format":{"type":"text"},"logprobs":false,"store":false}"#;
        let (conversation, generation) =
            parse_chat_request(&JsonValue::parse(body).unwrap()).unwrap();
        assert_eq!(conversation.system.as_deref(), Some("one\n\ntwo"));
        assert_eq!(
            conversation.prior_turns,
            [("first".to_owned(), "reply".to_owned())]
        );
        assert_eq!(conversation.prompt, "last part");
        assert_eq!(generation.max_tokens, 2);
    }

    #[test]
    fn chat_validation_rejects_bad_token_caps_and_unsupported_features() {
        let prefix = r#"{"messages":[{"role":"user","content":"hello"}]"#;
        for suffix in [
            r#","max_completion_tokens":0}"#,
            r#","max_completion_tokens":2.5}"#,
            r#","max_completion_tokens":4097}"#,
            r#","max_completion_tokens":2,"max_tokens":3}"#,
            r#","max_tokens":"3"}"#,
            r#","temperature":1e300}"#,
            r#","top_p":-1}"#,
            r#","repetition_penalty":0}"#,
            r#","stop":["1","2","3","4","5"]}"#,
            r#","model":42}"#,
            r#","model":null}"#,
            r#","n":2}"#,
            r#","tools":[{}]}"#,
            r#","tool_choice":"required"}"#,
            r#","response_format":{"type":"json_object"}}"#,
            r#","logprobs":true}"#,
            r#","stream":true,"stream_options":{"include_obfuscation":true}}"#,
            r#","unexpected":true}"#,
        ] {
            let input = format!("{prefix}{suffix}");
            assert!(
                parse_chat_request(&JsonValue::parse(&input).unwrap()).is_err(),
                "{input}"
            );
        }
        for body in [
            "[]",
            "{}",
            r#"{"messages":[]}"#,
            r#"{"messages":[{"role":"user","content":null}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"not-used"}}]}]}"#,
            r#"{"messages":[{"role":"tool","content":"ignored"}]}"#,
            r#"{"messages":[{"role":"assistant","content":"no leading user"}]}"#,
            r#"{"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"}]}"#,
        ] {
            assert!(
                parse_chat_request(&JsonValue::parse(body).unwrap()).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn parse_generation_config_handles_stop_sequences_and_penalties() {
        let body = r#"{
            "max_tokens": 64,
            "temperature": 0.7,
            "top_k": 32,
            "top_p": 0.9,
            "min_p": 0.05,
            "repetition_penalty": 1.15,
            "frequency_penalty": 0.2,
            "presence_penalty": 0.1,
            "stop": ["<|end|>", "\nUser:"]
        }"#;
        let json = JsonValue::parse(body).unwrap();
        let cfg = parse_generation_config(&json, 128);
        assert_eq!(cfg.max_tokens, 64);
        assert_eq!(cfg.top_k, 32);
        assert_eq!(
            cfg.stop_sequences,
            vec!["<|end|>".to_string(), "\nUser:".to_string()]
        );
        assert!((cfg.frequency_penalty - 0.2).abs() < 1e-6);
    }

    #[test]
    fn atomic_counter_guard_enforces_limit_and_releases_on_drop() {
        let c = AtomicUsize::new(0);
        let g1 = AtomicCounterGuard::try_acquire(&c, 2).unwrap();
        let g2 = AtomicCounterGuard::try_acquire(&c, 2).unwrap();
        assert!(AtomicCounterGuard::try_acquire(&c, 2).is_none());
        drop(g1);
        assert!(AtomicCounterGuard::try_acquire(&c, 2).is_some());
        drop(g2);
        assert_eq!(c.load(Ordering::Acquire), 0);
    }
}
