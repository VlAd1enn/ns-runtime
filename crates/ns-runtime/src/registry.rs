//! Persistent local Model Manager & Registry (`ns-runtime::registry`).
//!
//! Provides model discovery (`scan_dir`), metadata & compatibility inspection across
//! `R5M1`, `NSM1`, `GGUF`, and HuggingFace `SafeTensors`, RAM/VRAM resource estimation,
//! alias resolution, and safe JSON persistence (`models.json`).
//!
//! Safety guarantee: `unregister` strictly removes the entry from the registry catalog
//! and NEVER deletes or modifies model weight files on disk.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Write as _};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ns_core::{DType, JsonValue, ModelConfig, RuntimeError, json_escape};
use ns_formats::{GgufFile, NsmFile, R5m1File, SafeTensorsBundle, ggml_type_to_dtype};

/// Registered local model entry with architecture, quantization, and resource metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredModel {
    pub id: String,
    pub weights_path: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub format: String,
    pub architecture: String,
    pub primary_dtype: String,
    pub param_count: usize,
    pub file_bytes: u64,
    pub context_length: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_model: usize,
    pub head_dim: usize,
    pub estimated_ram_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub compatible: bool,
    pub compatibility_note: String,
}

/// Detailed RAM/VRAM and backend recommendation estimate for a model at a chosen context length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceEstimate {
    pub model_id: String,
    pub context_length: usize,
    pub kv_dtype: DType,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub workspace_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub estimated_vram_bytes: u64,
    pub recommended_backend: &'static str,
    pub recommended_gpu_layers: usize,
    pub total_layers: usize,
    pub vram_budget_bytes: u64,
    pub notes: String,
}

/// Persistent local catalog of models for CLI (`nsr models ...`), Server, and NS Studio.
#[derive(Debug, Default, Clone)]
pub struct ModelRegistry {
    entries: BTreeMap<String, RegisteredModel>,
}

impl ModelRegistry {
    /// Creates an empty in-memory registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolves the default persistent registry path (`NS_REGISTRY_PATH` override supported).
    #[must_use]
    pub fn default_path() -> PathBuf {
        if let Ok(p) = env::var("NS_REGISTRY_PATH")
            && !p.trim().is_empty()
        {
            return PathBuf::from(p);
        }
        #[cfg(target_os = "windows")]
        {
            if let Ok(base) = env::var("LOCALAPPDATA") {
                return PathBuf::from(base)
                    .join("Neural Systems")
                    .join("models.json");
            }
        }
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            return PathBuf::from(xdg)
                .join("neural_systems")
                .join("models.json");
        }
        if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("neural_systems")
                .join("models.json");
        }
        PathBuf::from("ns_models.json")
    }

    /// Loads the registry from the default location (returns empty registry if file does not exist).
    pub fn load_default() -> Result<Self, RuntimeError> {
        Self::load_from(Self::default_path())
    }

    /// Saves the registry to the default location atomically.
    pub fn save_default(&self) -> Result<PathBuf, RuntimeError> {
        let p = Self::default_path();
        self.save_to(&p)?;
        Ok(p)
    }

    /// Loads a registry JSON file from `path` (empty registry if missing).
    pub fn load_from<P: AsRef<Path>>(path: P) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::new());
        }
        let raw = fs::read_to_string(path)?;
        if raw.trim().is_empty() {
            return Ok(Self::new());
        }
        let json = JsonValue::parse(&raw)
            .map_err(|e| RuntimeError::InvalidConfig(format!("invalid registry JSON: {e}")))?;
        let mut reg = Self::new();
        if let Some(arr) = json.get("models").and_then(JsonValue::as_array) {
            for item in arr {
                let id = item
                    .get("id")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let wp = item
                    .get("weights_path")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                if id.is_empty() || wp.is_empty() {
                    continue;
                }
                let entry = RegisteredModel {
                    id: id.clone(),
                    weights_path: PathBuf::from(wp),
                    tokenizer_path: item
                        .get("tokenizer_path")
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from),
                    format: item
                        .get("format")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Unknown")
                        .to_string(),
                    architecture: item
                        .get("architecture")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("Unknown")
                        .to_string(),
                    primary_dtype: item
                        .get("primary_dtype")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown")
                        .to_string(),
                    param_count: item
                        .get("param_count")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    file_bytes: item
                        .get("file_bytes")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                    context_length: item
                        .get("context_length")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    n_layers: item
                        .get("n_layers")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    n_heads: item
                        .get("n_heads")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    n_kv_heads: item
                        .get("n_kv_heads")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    d_model: item
                        .get("d_model")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    head_dim: item
                        .get("head_dim")
                        .and_then(JsonValue::as_usize)
                        .unwrap_or(0),
                    estimated_ram_bytes: item
                        .get("estimated_ram_bytes")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                    estimated_vram_bytes: item
                        .get("estimated_vram_bytes")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(0),
                    compatible: item
                        .get("compatible")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true),
                    compatibility_note: item
                        .get("compatibility_note")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string(),
                };
                reg.entries.insert(id, entry);
            }
        }
        Ok(reg)
    }

    /// Serializes the registry as pretty JSON and writes atomically via a temporary sibling file.
    pub fn save_to<P: AsRef<Path>>(&self, path: P) -> Result<(), RuntimeError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut out = String::from("{\n  \"version\": 1,\n  \"models\": [\n");
        let list: Vec<&RegisteredModel> = self.entries.values().collect();
        for (idx, m) in list.iter().enumerate() {
            let tok_json = match &m.tokenizer_path {
                Some(tp) => format!("\"{}\"", json_escape(&tp.to_string_lossy())),
                None => "null".to_string(),
            };
            let comma = if idx + 1 < list.len() { "," } else { "" };
            let _ = writeln!(
                out,
                "    {{\n\
                 \x20     \"id\": \"{}\",\n\
                 \x20     \"weights_path\": \"{}\",\n\
                 \x20     \"tokenizer_path\": {},\n\
                 \x20     \"format\": \"{}\",\n\
                 \x20     \"architecture\": \"{}\",\n\
                 \x20     \"primary_dtype\": \"{}\",\n\
                 \x20     \"param_count\": {},\n\
                 \x20     \"file_bytes\": {},\n\
                 \x20     \"context_length\": {},\n\
                 \x20     \"n_layers\": {},\n\
                 \x20     \"n_heads\": {},\n\
                 \x20     \"n_kv_heads\": {},\n\
                 \x20     \"d_model\": {},\n\
                 \x20     \"head_dim\": {},\n\
                 \x20     \"estimated_ram_bytes\": {},\n\
                 \x20     \"estimated_vram_bytes\": {},\n\
                 \x20     \"compatible\": {},\n\
                 \x20     \"compatibility_note\": \"{}\"\n\
                 \x20   }}{}",
                json_escape(&m.id),
                json_escape(&m.weights_path.to_string_lossy()),
                tok_json,
                json_escape(&m.format),
                json_escape(&m.architecture),
                json_escape(&m.primary_dtype),
                m.param_count,
                m.file_bytes,
                m.context_length,
                m.n_layers,
                m.n_heads,
                m.n_kv_heads,
                m.d_model,
                m.head_dim,
                m.estimated_ram_bytes,
                m.estimated_vram_bytes,
                m.compatible,
                json_escape(&m.compatibility_note),
                comma
            );
        }
        out.push_str("  ]\n}\n");

        // A per-call exclusive sibling avoids collisions between saves in one daemon.
        // Never unlink the old catalog first: failed replacement must preserve it.
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let (tmp, mut file) = loop {
            let suffix = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let name = path.file_name().ok_or_else(|| {
                RuntimeError::InvalidConfig("registry target must have a filename".into())
            })?;
            let mut temp_name = name.to_os_string();
            temp_name.push(format!(".tmp.{}.{suffix}", std::process::id()));
            let tmp = path.with_file_name(temp_name);
            match File::options().write(true).create_new(true).open(&tmp) {
                Ok(f) => break (tmp, f),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        };
        let write = file
            .write_all(out.as_bytes())
            .and_then(|()| file.sync_all());
        drop(file);
        if let Err(err) = write.and_then(|()| fs::rename(&tmp, path)) {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
        Ok(())
    }

    /// Registers a model manually with minimal metadata (backward-compatible helper).
    pub fn register(
        &mut self,
        id: impl Into<String>,
        weights_path: impl Into<PathBuf>,
        tokenizer_path: Option<PathBuf>,
    ) {
        let id = id.into();
        let wp = weights_path.into();
        if let Ok(mut inspected) = inspect_model_path(&wp) {
            inspected.id = id.clone();
            if tokenizer_path.is_some() {
                inspected.tokenizer_path = tokenizer_path;
            }
            self.entries.insert(id, inspected);
        } else {
            self.entries.insert(
                id.clone(),
                RegisteredModel {
                    id,
                    weights_path: wp,
                    tokenizer_path,
                    format: "Unknown".into(),
                    architecture: "Unknown".into(),
                    primary_dtype: "unknown".into(),
                    param_count: 0,
                    file_bytes: 0,
                    context_length: 0,
                    n_layers: 0,
                    n_heads: 0,
                    n_kv_heads: 0,
                    d_model: 0,
                    head_dim: 0,
                    estimated_ram_bytes: 0,
                    estimated_vram_bytes: 0,
                    compatible: false,
                    compatibility_note: "uninspected path".into(),
                },
            );
        }
    }

    /// Inspects `path`, validates format metadata, and registers it under `alias` (or derived stem).
    pub fn register_path<P: AsRef<Path>>(
        &mut self,
        path: P,
        alias: Option<&str>,
    ) -> Result<RegisteredModel, RuntimeError> {
        let mut entry = inspect_model_path(path.as_ref())?;
        if let Some(a) = alias
            && !a.trim().is_empty()
        {
            entry.id = a.trim().to_string();
        }
        self.entries.insert(entry.id.clone(), entry.clone());
        Ok(entry)
    }

    /// Inserts an already-inspected entry.
    pub fn insert_entry(&mut self, entry: RegisteredModel) {
        self.entries.insert(entry.id.clone(), entry);
    }

    /// Removes `id` from the registry ONLY — never touches or deletes model files on disk!
    pub fn unregister(&mut self, id: &str) -> Option<RegisteredModel> {
        self.entries.remove(id)
    }

    /// Scans `dir` (up to depth 3) for `R5M1 (.bin)`, `NSM1 (.nsm)`, `GGUF (.gguf)`,
    /// and HuggingFace SafeTensors directories (`config.json` + `*.safetensors`).
    /// Returns all newly discovered entries (and registers them in `self`).
    pub fn scan_dir<P: AsRef<Path>>(&mut self, dir: P) -> Vec<RegisteredModel> {
        let mut found = Vec::new();
        self.scan_recursive(dir.as_ref(), 0, &mut found);
        found
    }

    fn scan_recursive(&mut self, dir: &Path, depth: usize, found: &mut Vec<RegisteredModel>) {
        if depth > 3 || !dir.is_dir() {
            return;
        }
        // Check if `dir` itself is a HuggingFace SafeTensors model directory
        if is_hf_safetensors_dir(dir) {
            if let Ok(entry) = inspect_model_path(dir) {
                self.entries.insert(entry.id.clone(), entry.clone());
                found.push(entry);
            }
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        children.sort();
        for p in children {
            if p.is_dir() {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if matches!(name, ".git" | "target" | "node_modules" | "__pycache__") {
                    continue;
                }
                self.scan_recursive(&p, depth + 1, found);
            } else if p.is_file() {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(ext.as_str(), "bin" | "nsm" | "gguf")
                    && let Ok(entry) = inspect_model_path(&p)
                {
                    self.entries.insert(entry.id.clone(), entry.clone());
                    found.push(entry);
                }
            }
        }
    }

    /// Looks up a registered model by alias.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&RegisteredModel> {
        self.entries.get(id)
    }

    /// Resolves an alias from the registry or treats `spec` directly as a filesystem path.
    #[must_use]
    pub fn resolve_path(&self, spec: &str) -> PathBuf {
        if let Some(entry) = self.entries.get(spec) {
            return entry.weights_path.clone();
        }
        PathBuf::from(spec)
    }

    /// Lists all registered models sorted alphabetically by alias.
    #[must_use]
    pub fn list(&self) -> Vec<&RegisteredModel> {
        self.entries.values().collect()
    }
}

/// A shared loaded model with bounded independent inference sessions. Clones refer
/// to the same weights and admission state. This is a process-local SDK building
/// block, not a network listener or a byte-level memory limit.
#[derive(Clone, Debug)]
pub struct ModelService {
    inner: Arc<ServiceInner>,
}

#[derive(Debug)]
struct ServiceInner {
    model: crate::Model,
    capacity: NonZeroUsize,
    state: Mutex<ServiceState>,
    ready: Condvar,
}

/// Explicit, non-preemptive inference classes (highest to lowest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SessionPriority {
    IdeAutocomplete,
    InteractiveChat,
    Agent,
    Background,
    Batch,
}

/// Waiters are bounded independently of live model session capacity.
pub const MAX_SESSION_WAITERS: usize = 64;
/// After this many later tickets overtake a waiter, its next turn is protected.
pub const MAX_SESSION_OVERTAKES: u8 = 8;

#[derive(Debug)]
struct SessionWaiter {
    ticket: u64,
    priority: SessionPriority,
    overtakes: u8,
}

#[derive(Debug, Default)]
struct ServiceState {
    active: usize,
    closed: bool,
    waiting: Vec<SessionWaiter>,
    next_ticket: u64,
}

impl ServiceState {
    fn enqueue(&mut self, priority: SessionPriority) -> Option<u64> {
        if self.waiting.len() >= MAX_SESSION_WAITERS {
            return None;
        }
        // No ticket is used after removal; an empty queue can reuse numbers.
        if self.waiting.is_empty() {
            self.next_ticket = 0;
        }
        let ticket = self.next_ticket;
        self.next_ticket = self.next_ticket.checked_add(1)?;
        self.waiting.push(SessionWaiter {
            ticket,
            priority,
            overtakes: 0,
        });
        Some(ticket)
    }

    fn selected(&self) -> Option<usize> {
        self.waiting
            .iter()
            .position(|w| w.overtakes >= MAX_SESSION_OVERTAKES)
            .or_else(|| {
                self.waiting
                    .iter()
                    .enumerate()
                    .min_by_key(|(i, w)| (w.priority, *i))
                    .map(|(i, _)| i)
            })
    }

    fn admit(&mut self, index: usize) {
        for older in &mut self.waiting[..index] {
            older.overtakes = older.overtakes.saturating_add(1);
        }
        self.waiting.remove(index);
        self.active += 1;
    }

    fn remove(&mut self, ticket: u64) {
        if let Some(i) = self.waiting.iter().position(|w| w.ticket == ticket) {
            self.waiting.remove(i);
        }
    }
}

/// Observed at a single instant; a subsequent open may race this observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelServiceStats {
    pub capacity: usize,
    /// Includes sessions currently being initialized as well as live leases.
    pub active: usize,
    pub closed: bool,
}

/// Whether admission failed due to backpressure, shutdown, or session setup.
#[derive(Debug)]
pub enum OpenSessionError {
    Busy,
    Closed,
    Initialize(RuntimeError),
}

impl std::fmt::Display for OpenSessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => f.write_str("all model service sessions are in use"),
            Self::Closed => f.write_str("model service is closed"),
            Self::Initialize(e) => write!(f, "could not initialize inference session: {e}"),
        }
    }
}

impl std::error::Error for OpenSessionError {}

/// Errors specific to explicit bounded waiting (the legacy nonblocking API is unchanged).
#[derive(Debug)]
pub enum WaitingSessionError {
    QueueFull,
    Closed,
    TimedOut,
    Cancelled,
    Initialize(RuntimeError),
}

impl std::fmt::Display for WaitingSessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull => f.write_str("model session wait queue is full"),
            Self::Closed => f.write_str("model service is closed"),
            Self::TimedOut => f.write_str("model session admission deadline expired"),
            Self::Cancelled => f.write_str("model session admission cancelled"),
            Self::Initialize(e) => write!(f, "could not initialize inference session: {e}"),
        }
    }
}
impl std::error::Error for WaitingSessionError {}

#[derive(Debug)]
struct SessionPermit(Arc<ServiceInner>);

impl Drop for SessionPermit {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active -= 1;
        self.0.ready.notify_all();
    }
}

/// One private session with independent KV cache and conversation history. The
/// session is dropped before its capacity is returned, even during unwinding.
#[derive(Debug)]
pub struct SessionLease {
    session: crate::Session,
    _permit: SessionPermit,
}

impl std::ops::Deref for SessionLease {
    type Target = crate::Session;
    fn deref(&self) -> &Self::Target {
        &self.session
    }
}

impl std::ops::DerefMut for SessionLease {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.session
    }
}

impl ModelService {
    /// Takes an already-loaded model; opening further sessions never reloads its weights.
    pub fn new(model: crate::Model, capacity: NonZeroUsize) -> Self {
        Self {
            inner: Arc::new(ServiceInner {
                model,
                capacity,
                state: Mutex::default(),
                ready: Condvar::new(),
            }),
        }
    }

    /// Reserves a slot before allocating a fresh session. Returns Busy immediately
    /// on exhaustion; expensive backend initialization occurs outside the state lock.
    pub fn try_open_session(&self) -> Result<SessionLease, OpenSessionError> {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return Err(OpenSessionError::Closed);
            }
            if state.active >= self.inner.capacity.get() || !state.waiting.is_empty() {
                return Err(OpenSessionError::Busy);
            }
            state.active += 1;
        }
        let permit = SessionPermit(Arc::clone(&self.inner));
        let session =
            crate::Session::new(&self.inner.model).map_err(OpenSessionError::Initialize)?;
        Ok(SessionLease {
            session,
            _permit: permit,
        })
    }

    /// Wait for a private session slot until a monotonic admission deadline.
    /// Queued cancellation uses a 10 ms polling interval and is checked before
    /// reserving a slot. Initialization is outside the lock and not preempted;
    /// a cancellation during initialization releases the completed lease.
    pub fn open_session_until(
        &self,
        priority: SessionPriority,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> Result<SessionLease, WaitingSessionError> {
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return Err(WaitingSessionError::Closed);
        }
        if cancel.load(Ordering::Acquire) {
            return Err(WaitingSessionError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(WaitingSessionError::TimedOut);
        }
        let ticket = state
            .enqueue(priority)
            .ok_or(WaitingSessionError::QueueFull)?;
        self.inner.ready.notify_all();
        loop {
            let now = Instant::now();
            let error = if state.closed {
                Some(WaitingSessionError::Closed)
            } else if cancel.load(Ordering::Acquire) {
                Some(WaitingSessionError::Cancelled)
            } else if now >= deadline {
                Some(WaitingSessionError::TimedOut)
            } else {
                None
            };
            if let Some(err) = error {
                state.remove(ticket);
                self.inner.ready.notify_all();
                return Err(err);
            }
            if state.active < self.inner.capacity.get()
                && let Some(i) = state.selected()
                && state.waiting[i].ticket == ticket
            {
                state.admit(i);
                self.inner.ready.notify_all();
                break;
            }
            let wait = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(10));
            let (next, _) = self
                .inner
                .ready
                .wait_timeout(state, wait)
                .unwrap_or_else(|e| e.into_inner());
            state = next;
        }
        drop(state);
        let permit = SessionPermit(Arc::clone(&self.inner));
        let session =
            crate::Session::new(&self.inner.model).map_err(WaitingSessionError::Initialize)?;
        let lease = SessionLease {
            session,
            _permit: permit,
        };
        if cancel.load(Ordering::Acquire) {
            return Err(WaitingSessionError::Cancelled);
        }
        Ok(lease)
    }

    /// Does not count admitted session initialization or active generation.
    #[must_use]
    pub fn waiting_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .waiting
            .len()
    }

    /// Denies all future admissions without cancelling currently admitted sessions.
    pub fn close(&self) {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .closed = true;
        self.inner.ready.notify_all();
    }

    #[must_use]
    pub fn stats(&self) -> ModelServiceStats {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        ModelServiceStats {
            capacity: self.inner.capacity.get(),
            active: state.active,
            closed: state.closed,
        }
    }
}

fn is_hf_safetensors_dir(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors").is_file() || dir.join("model.safetensors.index.json").is_file()
    {
        return true;
    }
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| x.eq_ignore_ascii_case("safetensors"))
            {
                return true;
            }
        }
    }
    false
}

fn derive_alias(path: &Path) -> String {
    let raw = if path.is_dir() {
        path.file_name().and_then(|s| s.to_str())
    } else {
        path.file_stem().and_then(|s| s.to_str())
    };
    raw.filter(|s| !s.is_empty()).unwrap_or("model").to_string()
}

fn compute_base_estimates(cfg: &ModelConfig, weights_bytes: u64, kv_dtype: DType) -> (u64, u64) {
    let ctx = cfg.max_seq_len.min(4096) as u64;
    let kv_elem = if kv_dtype == DType::F16 { 2u64 } else { 4u64 };
    let kv_bytes = 2u64
        .saturating_mul(cfg.n_layers as u64)
        .saturating_mul(ctx)
        .saturating_mul(cfg.kv_dim() as u64)
        .saturating_mul(kv_elem);
    let ws_bytes = (cfg.d_model as u64)
        .saturating_mul(32)
        .saturating_add((cfg.vocab_size as u64).saturating_mul(8))
        .max(16 * 1024 * 1024);
    let ram = weights_bytes
        .saturating_add(kv_bytes)
        .saturating_add(ws_bytes);
    let vram = weights_bytes
        .saturating_add(kv_bytes)
        .saturating_add(32 * 1024 * 1024);
    (ram, vram)
}

/// Inspects any supported local model path (`R5M1`, `NSM1`, `GGUF`, or HuggingFace `SafeTensors`)
/// without loading full weights into RAM.
pub fn inspect_model_path(path: &Path) -> Result<RegisteredModel, RuntimeError> {
    if !path.exists() {
        return Err(RuntimeError::InvalidConfig(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }
    let abs_path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let alias = derive_alias(&abs_path);

    // 1. HuggingFace SafeTensors directory or single .safetensors file
    let is_st = abs_path.is_dir()
        || abs_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    if is_st {
        let bundle = SafeTensorsBundle::open(&abs_path)?;
        let cfg = bundle.config().clone();
        let tensors = bundle.all_entries();
        let primary_dtype = tensors
            .iter()
            .find(|t| t.shape.len() == 2)
            .map(|t| t.dtype.to_ascii_lowercase())
            .unwrap_or_else(|| "f16".to_string());
        let file_bytes = bundle.total_bytes() as u64;
        let (est_ram, est_vram) = compute_base_estimates(&cfg, file_bytes, DType::F32);
        let tok_dir = if abs_path.is_dir() {
            abs_path.as_path()
        } else {
            abs_path.parent().unwrap_or(&abs_path)
        };
        let tok = tok_dir.join("tokenizer.json");
        let compatible = cfg.validate().is_ok();
        let note = if compatible {
            format!(
                "SafeTensors ({} shard(s), {} tensors)",
                bundle.shard_count(),
                tensors.len()
            )
        } else {
            "unsupported SafeTensors model config".into()
        };
        return Ok(RegisteredModel {
            id: alias,
            weights_path: abs_path,
            tokenizer_path: tok.exists().then_some(tok),
            format: "SafeTensors".into(),
            architecture: format!("{}", cfg.architecture),
            primary_dtype,
            param_count: cfg.param_count().unwrap_or(0),
            file_bytes,
            context_length: cfg.max_seq_len,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            d_model: cfg.d_model,
            head_dim: cfg.head_dim(),
            estimated_ram_bytes: est_ram,
            estimated_vram_bytes: est_vram,
            compatible,
            compatibility_note: note,
        });
    }

    // Read 4-byte magic for binary containers
    let mut magic = [0u8; 4];
    {
        let mut f = File::open(&abs_path)?;
        f.read_exact(&mut magic).map_err(|e| {
            RuntimeError::InvalidConfig(format!(
                "cannot read header of {}: {e}",
                abs_path.display()
            ))
        })?;
    }

    // 2. RustAI R5M1 (.bin)
    if &magic == b"R5M1" {
        let (cfg, file_bytes, _tensors) = R5m1File::inspect_header(&abs_path)?;
        let (est_ram, est_vram) = compute_base_estimates(&cfg, file_bytes as u64, DType::F32);
        let tok = abs_path
            .parent()
            .map(|p| p.join("tokenizer.bin"))
            .filter(|p| p.exists());
        return Ok(RegisteredModel {
            id: alias,
            weights_path: abs_path,
            tokenizer_path: tok,
            format: "R5M1".into(),
            architecture: format!("{}", cfg.architecture),
            primary_dtype: "f32".into(),
            param_count: cfg.param_count().unwrap_or(0),
            file_bytes: file_bytes as u64,
            context_length: cfg.max_seq_len,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            d_model: cfg.d_model,
            head_dim: cfg.head_dim(),
            estimated_ram_bytes: est_ram,
            estimated_vram_bytes: est_vram,
            compatible: true,
            compatibility_note: "RustAI R5M1 FP32 native format".into(),
        });
    }

    // 3. Neural Systems NSM1 (.nsm)
    if &magic == b"NSM1" {
        let nsm = NsmFile::open(&abs_path, true)?;
        let cfg = nsm.config().clone();
        let primary_dtype = nsm
            .tensors()
            .iter()
            .find(|t| t.name.contains("wq") || t.name.contains("attn_q"))
            .or_else(|| nsm.tensors().iter().find(|t| t.shape.len() == 2))
            .map(|t| t.dtype.name().to_string())
            .unwrap_or_else(|| "f32".to_string());
        let file_bytes = nsm.file_bytes() as u64;
        let (est_ram, est_vram) = compute_base_estimates(&cfg, file_bytes, DType::F32);
        let tok = abs_path.parent().and_then(|p| {
            let j = p.join("tokenizer.json");
            if j.exists() {
                return Some(j);
            }
            let b = p.join("tokenizer.bin");
            b.exists().then_some(b)
        });
        return Ok(RegisteredModel {
            id: alias,
            weights_path: abs_path,
            tokenizer_path: tok,
            format: "NSM1".into(),
            architecture: format!("{}", cfg.architecture),
            primary_dtype,
            param_count: cfg.param_count().unwrap_or(0),
            file_bytes,
            context_length: cfg.max_seq_len,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            d_model: cfg.d_model,
            head_dim: cfg.head_dim(),
            estimated_ram_bytes: est_ram,
            estimated_vram_bytes: est_vram,
            compatible: true,
            compatibility_note: format!("NSM1 64B-aligned ({} tensors)", nsm.tensors().len()),
        });
    }

    // 4. GGUF v2/v3 (.gguf)
    if &magic == b"GGUF" {
        let gguf = GgufFile::open(&abs_path)?;
        let file_bytes = gguf.file_bytes() as u64;
        let arch_str = gguf.arch_name().to_string();
        let primary_dtype = gguf
            .tensors()
            .iter()
            .find(|t| t.name.contains("attn_q.weight") || t.name.contains("ffn_gate.weight"))
            .or_else(|| gguf.tensors().iter().find(|t| t.shape.len() == 2))
            .and_then(|t| ggml_type_to_dtype(t.ggml_type).map(|d| d.name().to_string()))
            .unwrap_or_else(|| "mixed".to_string());
        match gguf.extract_model_config() {
            Ok(cfg) => {
                let (est_ram, est_vram) = compute_base_estimates(&cfg, file_bytes, DType::F32);
                return Ok(RegisteredModel {
                    id: alias,
                    weights_path: abs_path.clone(),
                    tokenizer_path: Some(abs_path), // embedded GGUF tokenizer
                    format: format!("GGUF v{}", gguf.version()),
                    architecture: format!("{}", cfg.architecture),
                    primary_dtype,
                    param_count: cfg.param_count().unwrap_or(0),
                    file_bytes,
                    context_length: cfg.max_seq_len,
                    n_layers: cfg.n_layers,
                    n_heads: cfg.n_heads,
                    n_kv_heads: cfg.n_kv_heads,
                    d_model: cfg.d_model,
                    head_dim: cfg.head_dim(),
                    estimated_ram_bytes: est_ram,
                    estimated_vram_bytes: est_vram,
                    compatible: true,
                    compatibility_note: format!(
                        "GGUF v{} ({}, embedded tokenizer)",
                        gguf.version(),
                        arch_str
                    ),
                });
            }
            Err(e) => {
                return Ok(RegisteredModel {
                    id: alias,
                    weights_path: abs_path,
                    tokenizer_path: None,
                    format: format!("GGUF v{}", gguf.version()),
                    architecture: arch_str,
                    primary_dtype,
                    param_count: 0,
                    file_bytes,
                    context_length: 0,
                    n_layers: 0,
                    n_heads: 0,
                    n_kv_heads: 0,
                    d_model: 0,
                    head_dim: 0,
                    estimated_ram_bytes: file_bytes,
                    estimated_vram_bytes: file_bytes,
                    compatible: false,
                    compatibility_note: format!("incompatible GGUF config: {e}"),
                });
            }
        }
    }

    Err(RuntimeError::InvalidConfig(format!(
        "unrecognized model file format at {} (expected R5M1, NSM1, GGUF, or SafeTensors)",
        abs_path.display()
    )))
}

/// Estimate the payload of ONE all-layer K/V cache without a recent-window copy.
fn estimate_kv_bytes(
    entry: &RegisteredModel,
    ctx: usize,
    dtype: DType,
) -> Result<u64, RuntimeError> {
    let overflow = || RuntimeError::InvalidConfig("KV estimate exceeds u64".into());
    if ctx == 0
        || entry.context_length == 0
        || entry.n_layers == 0
        || entry.n_kv_heads == 0
        || entry.head_dim == 0
    {
        return Err(RuntimeError::InvalidConfig(
            "KV estimate requires positive context, layer count, KV head count and head dimension"
                .into(),
        ));
    }
    let hd = entry.head_dim as u64;
    let per_head = match dtype {
        DType::F32 => hd.checked_mul(4),
        DType::F16 | DType::BF16 => hd.checked_mul(2),
        DType::Q8_0 => hd.checked_add(4),
        DType::Q4_0 if hd.is_multiple_of(2) => (hd / 2).checked_add(4),
        DType::Q4_0 => {
            return Err(RuntimeError::InvalidConfig(
                "Q4 KV-cache requires even head_dim".into(),
            ));
        }
        _ => {
            return Err(RuntimeError::InvalidConfig(format!(
                "unsupported KV-cache dtype {dtype}"
            )));
        }
    };
    [
        2,
        entry.n_layers as u64,
        ctx as u64,
        entry.n_kv_heads as u64,
    ]
    .into_iter()
    .try_fold(per_head.ok_or_else(overflow)?, |n, factor| {
        n.checked_mul(factor)
    })
    .ok_or_else(overflow)
}

/// Infallible compatibility wrapper. For unsupported layouts the recommended
/// backend is "unavailable" and unknown byte estimates are u64::MAX, not
/// zero-cost allocations. Prefer the checked try_estimate_resources API.
#[must_use]
pub fn estimate_resources(
    entry: &RegisteredModel,
    ctx_override: Option<usize>,
    kv_dtype: DType,
    vram_budget_override: Option<u64>,
) -> ResourceEstimate {
    try_estimate_resources(entry, ctx_override, kv_dtype, vram_budget_override).unwrap_or_else(
        |e| ResourceEstimate {
            model_id: entry.id.clone(),
            context_length: ctx_override
                .unwrap_or(entry.context_length.min(4096))
                .min(entry.context_length),
            kv_dtype,
            weights_bytes: entry.file_bytes,
            kv_cache_bytes: u64::MAX,
            workspace_bytes: u64::MAX,
            estimated_ram_bytes: u64::MAX,
            estimated_vram_bytes: u64::MAX,
            recommended_backend: "unavailable",
            recommended_gpu_layers: 0,
            total_layers: entry.n_layers,
            vram_budget_bytes: vram_budget_override.unwrap_or(0),
            notes: e.to_string(),
        },
    )
}

/// Returns a layout-aware estimate, not a memory admission decision.
/// The KV payload is one full all-layer cache with no recent window.
/// Host and full-device estimates each include this payload; a GPU session
/// also has a host cache, so its aggregate K/V payload can be larger.
pub fn try_estimate_resources(
    entry: &RegisteredModel,
    ctx_override: Option<usize>,
    kv_dtype: DType,
    vram_budget_override: Option<u64>,
) -> Result<ResourceEstimate, RuntimeError> {
    if !entry.compatible || entry.d_model == 0 || entry.file_bytes == 0 {
        return Err(RuntimeError::InvalidConfig(
            "resource estimate requires compatible model metadata".into(),
        ));
    }
    let ctx = ctx_override
        .unwrap_or_else(|| entry.context_length.clamp(256, 4096))
        .min(entry.context_length);
    let kv_cache_bytes = estimate_kv_bytes(entry, ctx, kv_dtype)?;
    let overflow = || RuntimeError::InvalidConfig("resource estimate exceeds u64".into());
    let workspace_bytes = (entry.d_model as u64)
        .checked_mul(64)
        .ok_or_else(overflow)?
        .max(24 * 1024 * 1024);
    let weights_bytes = entry.file_bytes;
    let payload = weights_bytes
        .checked_add(kv_cache_bytes)
        .ok_or_else(overflow)?;
    let estimated_ram_bytes = payload.checked_add(workspace_bytes).ok_or_else(overflow)?;
    let estimated_vram_bytes = payload.checked_add(32 * 1024 * 1024).ok_or_else(overflow)?;

    // An override is hypothetical, even on CPU-only builds. Otherwise use
    // detected total GPU memory as a rough heuristic, not currently free VRAM.
    #[cfg(feature = "cuda")]
    let budget = vram_budget_override.unwrap_or_else(|| {
        ns_cuda::discover_cuda_devices()
            .ok()
            .and_then(|devs| devs.into_iter().next())
            .map_or(0, |d| (d.total_vram_bytes as f64 * 0.85) as u64)
    });
    #[cfg(not(feature = "cuda"))]
    let budget = vram_budget_override.unwrap_or(0);
    let (recommended_backend, recommended_gpu_layers, mut notes) = if budget == 0 {
        (
            "cpu",
            0,
            "No positive VRAM estimate budget; CPU candidate".to_string(),
        )
    } else if entry.param_count > 0 && entry.param_count < 25_000_000 {
        (
            "cpu",
            0,
            "Compact model (<25M params): CPU avoids PCIe/kernel-launch overhead".to_string(),
        )
    } else if estimated_vram_bytes <= budget {
        (
            "cuda",
            entry.n_layers,
            format!(
                "Full GPU offload candidate ({}/{} layers) within estimated {:.2} GiB VRAM budget",
                entry.n_layers,
                entry.n_layers,
                budget as f64 / (1024.0 * 1024.0 * 1024.0)
            ),
        )
    } else {
        // Approximate average layer cost from encoded file bytes; real uploads
        // can differ due to mixed dtypes, placement and backend workspaces.
        let per_layer = payload.div_ceil(entry.n_layers as u64).max(1);
        let usable = budget.saturating_sub(64 * 1024 * 1024);
        let layers = (usable / per_layer).min(entry.n_layers as u64) as usize;
        if layers > 0 {
            (
                "hybrid",
                layers,
                format!(
                    "Hybrid CPU/GPU candidate: approximately {layers}/{} layers within {:.2} GiB VRAM budget",
                    entry.n_layers,
                    budget as f64 / (1024.0 * 1024.0 * 1024.0)
                ),
            )
        } else {
            (
                "cpu",
                0,
                "Estimated VRAM budget insufficient for one layer; CPU candidate".to_string(),
            )
        }
    };
    notes.push_str(
        "; encoded weights and approximate workspace, KV is one full cache (GPU sessions also allocate host KV); live free RAM/VRAM and physical fit not checked",
    );

    Ok(ResourceEstimate {
        model_id: entry.id.clone(),
        context_length: ctx,
        kv_dtype,
        weights_bytes,
        kv_cache_bytes,
        workspace_bytes,
        estimated_ram_bytes,
        estimated_vram_bytes,
        recommended_backend,
        recommended_gpu_layers,
        total_layers: entry.n_layers,
        vram_budget_bytes: budget,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ns_core::ModelArchitecture;
    use std::io::Write;

    fn make_dummy_r5m1(dir: &Path, name: &str) -> PathBuf {
        fs::create_dir_all(dir).unwrap();
        let wp = dir.join(name);
        let cfg = ModelConfig {
            architecture: ModelArchitecture::RustAi,
            vocab_size: 64,
            d_model: 16,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 2,
            d_ff: 32,
            max_seq_len: 128,
            rope_theta: 50000.0,
            rms_norm_eps: 1e-6,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let mut f = File::create(&wp).unwrap();
        f.write_all(b"R5M1").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        for v in [
            cfg.vocab_size,
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.d_ff,
            cfg.max_seq_len,
        ] {
            f.write_all(&(v as u32).to_le_bytes()).unwrap();
        }
        f.write_all(&cfg.rope_theta.to_le_bytes()).unwrap();
        f.write_all(&cfg.rms_norm_eps.to_le_bytes()).unwrap();
        let n = cfg.param_count().unwrap();
        f.write_all(&vec![0u8; n * 4]).unwrap();
        wp
    }

    #[test]
    fn registry_estimate_matches_allocated_kv_for_every_supported_dtype() {
        let cfg = ModelConfig {
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 64,
            vocab_size: 64,
            max_seq_len: 32,
            ..ModelConfig::default()
        };
        let mut entry = RegisteredModel {
            id: "layout".into(),
            weights_path: PathBuf::new(),
            tokenizer_path: None,
            format: String::new(),
            architecture: String::new(),
            primary_dtype: String::new(),
            param_count: 128,
            file_bytes: 4096,
            context_length: cfg.max_seq_len,
            n_layers: cfg.n_layers,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            d_model: cfg.d_model,
            head_dim: cfg.head_dim(),
            estimated_ram_bytes: 0,
            estimated_vram_bytes: 0,
            compatible: true,
            compatibility_note: String::new(),
        };
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
        ] {
            let cache = ns_attention::KvCache::new(&cfg, 7, dtype).unwrap();
            let est = try_estimate_resources(&entry, Some(7), dtype, Some(0)).unwrap();
            assert_eq!(est.kv_cache_bytes, cache.memory_bytes() as u64, "{dtype}");
            assert!(est.notes.contains("physical fit not checked"));
        }
        // Independent expected bytes for one Qwen2.5 7B cache (28 layers,
        // four 128-element KV heads, 2048 tokens): both K and V are stored.
        entry.n_layers = 28;
        entry.n_kv_heads = 4;
        entry.head_dim = 128;
        entry.context_length = 2048;
        let mib = 1024 * 1024;
        for (dtype, expected) in [
            (DType::F32, 224 * mib),
            (DType::F16, 112 * mib),
            (DType::BF16, 112 * mib),
            (DType::Q8_0, 60_555_264),
            (DType::Q4_0, 31_195_136),
        ] {
            assert_eq!(
                estimate_kv_bytes(&entry, 2048, dtype).unwrap(),
                expected,
                "{dtype}"
            );
        }
        assert!(try_estimate_resources(&entry, Some(0), DType::F32, Some(0)).is_err());
        assert!(try_estimate_resources(&entry, Some(4), DType::Q6_0, Some(0)).is_err());
        let unavailable = estimate_resources(&entry, Some(4), DType::Q6_0, Some(0));
        assert_eq!(unavailable.recommended_backend, "unavailable");
        assert_eq!(unavailable.kv_cache_bytes, u64::MAX);
        entry.file_bytes = u64::MAX;
        assert!(try_estimate_resources(&entry, Some(4), DType::F32, Some(0)).is_err());
        entry.file_bytes = 4096;
        entry.head_dim = 127;
        assert!(try_estimate_resources(&entry, Some(4), DType::Q4_0, Some(0)).is_err());
        entry.n_layers = usize::MAX;
        entry.n_kv_heads = usize::MAX;
        assert!(try_estimate_resources(&entry, Some(4), DType::F32, Some(0)).is_err());
    }

    #[test]
    fn priority_queue_orders_equal_classes_and_protects_overtaken_waiters() {
        let mut state = ServiceState::default();
        let oldest = state.enqueue(SessionPriority::Batch).unwrap();
        for _ in 0..MAX_SESSION_OVERTAKES {
            let later = state.enqueue(SessionPriority::IdeAutocomplete).unwrap();
            let index = state.selected().unwrap();
            assert_eq!(state.waiting[index].ticket, later);
            state.admit(index);
            state.active -= 1;
        }
        let high = state.enqueue(SessionPriority::IdeAutocomplete).unwrap();
        let index = state.selected().unwrap();
        assert_eq!(state.waiting[index].ticket, oldest);
        state.admit(index);
        state.active -= 1;
        assert_eq!(state.waiting[state.selected().unwrap()].ticket, high);
        let same = state.enqueue(SessionPriority::IdeAutocomplete).unwrap();
        assert_ne!(same, high);
        assert_eq!(state.waiting[state.selected().unwrap()].ticket, high);
        state.remove(high);
        assert_eq!(state.waiting[state.selected().unwrap()].ticket, same);
        while state.waiting.len() < MAX_SESSION_WAITERS {
            assert!(state.enqueue(SessionPriority::Agent).is_some());
        }
        assert!(state.enqueue(SessionPriority::InteractiveChat).is_none());
    }

    #[test]
    fn registry_scan_persist_estimate_and_safe_unregister() {
        let tmp = env::temp_dir().join(format!("ns_reg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let model_path = make_dummy_r5m1(&tmp.join("models"), "tiny_test.bin");
        let reg_file = tmp.join("models.json");

        let mut reg = ModelRegistry::new();
        let discovered = reg.scan_dir(tmp.join("models"));
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].id, "tiny_test");
        assert_eq!(discovered[0].format, "R5M1");
        assert!(discovered[0].compatible);

        // Save and reload from JSON
        reg.save_to(&reg_file).unwrap();
        let mut reloaded = ModelRegistry::load_from(&reg_file).unwrap();
        assert_eq!(reloaded.list().len(), 1);
        let entry = reloaded.get("tiny_test").unwrap().clone();
        assert_eq!(entry.n_layers, 2);
        assert!(entry.estimated_ram_bytes > entry.file_bytes);

        // Resource estimate with explicit VRAM budget
        let est = estimate_resources(&entry, Some(128), DType::F16, Some(4 * 1024 * 1024 * 1024));
        assert_eq!(est.recommended_backend, "cpu"); // <25M compact policy!

        // Unregister MUST remove entry while preserving the actual model file on disk!
        let removed = reloaded.unregister("tiny_test");
        assert!(removed.is_some());
        assert!(reloaded.get("tiny_test").is_none());
        assert!(
            model_path.exists(),
            "unregister MUST NEVER delete model files on disk"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
